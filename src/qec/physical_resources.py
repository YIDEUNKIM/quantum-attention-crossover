"""Phase 4: physical qubits and time of the logical resources, with Qualtran's magic state and data block models.

For each hardware: the factory is the cheapest CCZ2TFactory of Qualtran's grid whose error fits half of the budget. The
data distance is then the smallest that fits the rest, by SimpleDataBlock's error, tiles times cycles times p_L(d).

Two schedules: one factory, as in Qualtran's SimpleDataBlock, where the time is that of producing the magic states; and
enough parallel factories (MultiFactory) that the time is the depth of the algorithm, one layer per data distance in
cycles. If no factory fits, which is the floor of two-level distillation, the row keeps lower bounds on the time and the
data qubits. The formulas equal those of qualtran.surface_code, which tests/test_qec.py checks against PhysicalCostModel,
and are in log10 for the large counts.
"""
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from qualtran.surface_code import CCZ2TFactory, LogicalErrorModel, QECScheme, iter_ccz2t_factories

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
ASSUMPTIONS = yaml.safe_load((ROOT / "configs/assumptions.yaml").read_text())
SETTINGS, HARDWARE = ASSUMPTIONS["qec"], ASSUMPTIONS["hardware"]
CCZ_DEPTH = 5.5  # CCZ2TFactory.n_cycles
FIT = "plan_grid_and_2e-3"


def log10_add(a, b):
    return np.logaddexp(a * math.log(10), b * math.log(10)) / math.log(10)


def scheme_from_fit(name=FIT):
    row = pd.read_csv(RESULTS / "qec_fit.csv").set_index("fit").loc[name]
    return QECScheme(error_rate_scaler=float(row.scaler), error_rate_threshold=float(row.threshold))


def gidney_fowler_scheme():
    rate = SETTINGS["gidney_fowler"]
    return QECScheme(error_rate_scaler=rate["scaler"], error_rate_threshold=rate["threshold"])


def hardware_error(entry):
    """The plan's p, or the p at which this project's rate reaches the device's. The device averages the bases, ours sums them."""
    if entry["p"] != "from_error_per_cycle":
        return float(entry["p"])
    points = pd.read_csv(RESULTS / "qec_fit_points.csv")
    line = points[(points.d == entry["distance"]) & (points.errors >= 20)].sort_values("p")
    return float(10 ** np.interp(math.log10(2 * entry["error_per_cycle"]), np.log10(line.per_cycle), np.log10(line.p)))


@lru_cache(maxsize=None)
def factory_table(p, scheme):
    """Qualtran's factories by cost, with their error per CCZ state, physical qubits and cycles per state."""
    model = LogicalErrorModel(qec_scheme=scheme, physical_error=p)
    grid = SETTINGS["factory_grid"]
    rows = []
    for factory in iter_ccz2t_factories(grid["l1_start"], grid["l1_stop"], grid["l2_stop"]):
        rows.append(
            {
                "l1": factory.distillation_l1_d, "l2": factory.distillation_l2_d,
                "log10_error_per_ccz": math.log10(factory.l2_error(model)),
                "qubits": factory.n_physical_qubits(),
                "distillation_d": max(2 * factory.distillation_l1_d + 1, factory.distillation_l2_d),
            }
        )  # fmt: skip
    table = pd.DataFrame(rows)
    table["cost"] = table.qubits * table.distillation_d
    return table.sort_values("cost").reset_index(drop=True)


def cheapest_fitting(errors, allowed):
    """The first index of each allowed error in factories sorted by cost, or len(errors) if none fits."""
    return np.searchsorted(-np.minimum.accumulate(errors), -allowed, side="left")


def log10_rate(scheme, p, distances):
    return math.log10(scheme.error_rate_scaler) + (distances + 1) / 2 * math.log10(p / scheme.error_rate_threshold)


def smallest_distance(log10_tiles, log10_cycles, log10_budget, scheme, p, per_distance):
    """The smallest odd distance with tiles cycles p_L(d) within the budget, row by row. Infinite if none is in range."""
    distances = np.arange(3, SETTINGS["data_distance_max"] + 1, 2, dtype=float)
    volume = log10_tiles[:, None] + log10_cycles[:, None] + log10_rate(scheme, p, distances)[None, :]
    if per_distance:
        volume = volume + np.log10(distances)[None, :]
    fits = volume <= log10_budget[:, None]
    chosen = np.where(fits.any(axis=1), distances[fits.argmax(axis=1)], np.inf)
    return chosen


def physical_table(table, name, entry, scheme):
    """One hardware over all rows of the logical table. Every count is in log10."""
    p, cycle = hardware_error(entry), float(entry["cycle_s"])
    budget = SETTINGS["target_failure_probability"]
    log10_ccz = table.log10_toffoli.to_numpy()
    log10_half_t = table.log10_t.to_numpy() - math.log10(2)
    log10_states = log10_add(log10_ccz, log10_half_t)  # CCZ2TFactory: n_ccz + n_t / 2 states
    # CCZ2TFactory.n_cycles without the distance: 5.5 states + n_t / 2 catalyzations
    log10_work = log10_add(log10_states + math.log10(CCZ_DEPTH), log10_half_t)
    log10_tiles = np.log10(np.ceil((1 + SETTINGS["data_routing_overhead"]) * table.active_logical_qubits.to_numpy(float)))
    log10_depth = table.log10_depth.to_numpy()

    factories = factory_table(p, scheme)
    allowed = math.log10(budget / 2) - log10_states
    index = cheapest_fitting(factories.log10_error_per_ccz.to_numpy(), allowed)
    feasible = index < len(factories)
    chosen = factories.iloc[np.minimum(index, len(factories) - 1)]
    distillation = chosen.distillation_d.to_numpy(float)
    factory_qubits = chosen.qubits.to_numpy(float)
    log10_factory_error = chosen.log10_error_per_ccz.to_numpy() + log10_states
    remaining = np.where(feasible, budget - 10.0 ** np.minimum(log10_factory_error, 0), budget / 2)
    log10_remaining = np.log10(remaining)

    # One factory: the time is that of making the states.
    log10_cycles_sequential = log10_work + np.log10(distillation)
    d_sequential = smallest_distance(log10_tiles, log10_cycles_sequential, log10_remaining, scheme, p, False)
    # Parallel factories: the time is the depth, one layer per data distance in cycles.
    d_parallel = smallest_distance(log10_tiles, log10_depth, log10_remaining, scheme, p, True)
    log10_cycles_parallel = log10_depth + np.log10(d_parallel)
    log10_factories = np.maximum(log10_cycles_sequential - log10_cycles_parallel, 0.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        qubits_sequential = log10_add(log10_tiles + np.log10(2 * d_sequential**2), np.log10(factory_qubits))
        data_qubits_parallel = log10_tiles + np.log10(2 * d_parallel**2)
        qubits_parallel = log10_add(data_qubits_parallel, log10_factories + np.log10(factory_qubits))
    log10_cycle = math.log10(cycle)
    time_parallel = log10_cycles_parallel + log10_cycle
    result = table[
        ["data", "d", "scale", "spread", "mode", "alpha0_kind", "route", "epsilon", "N", "log2_N", "source", "scenario", "access", "readout", "input_bits", "active_logical_qubits", "log10_toffoli", "log10_t", "log10_depth"]
    ].copy()
    result["hardware"], result["p"], result["cycle_s"] = name, p, cycle
    result["status"] = np.where(feasible, "ok", "no_factory_in_grid_fits")
    result["d_data_parallel"], result["d_data_sequential"] = d_parallel, np.where(feasible, d_sequential, np.nan)
    result["factory_l1"], result["factory_l2"] = np.where(feasible, chosen.l1, np.nan), np.where(feasible, chosen.l2, np.nan)
    result["log10_p_L_parallel"] = log10_rate(scheme, p, d_parallel)
    result["log10_data_qubits_parallel"] = data_qubits_parallel
    result["log10_factories_parallel"] = np.where(feasible, log10_factories, np.nan)
    result["log10_time_s_parallel"] = time_parallel
    result["log10_time_s_sequential"] = np.where(feasible, log10_cycles_sequential + log10_cycle, np.nan)
    result["log10_physical_qubits_parallel"] = np.where(feasible, qubits_parallel, np.nan)
    result["log10_physical_qubits_sequential"] = np.where(feasible, qubits_sequential, np.nan)
    return result


def selected_rows():
    table = pd.read_csv(RESULTS / "logical_resources.csv", low_memory=False)
    keep = SETTINGS["physical_table"]
    mask = (table.status == "ok") & table.alpha0_kind.isin(keep["alpha0_kinds"])
    mask &= (table.data == "gpt2") | ((table.data == "random") & table.d.isin(keep["random_d"]) & (table.scale == 1))
    return table[mask]


def scheme_sensitivity(table):
    """The rows of the summary under every fit and the plan's formula, every hardware."""
    rows = table[(table.data == "gpt2") & (table["mode"] == "T_classical") & (table.N == 1024) & (table.scenario == "S2") & (table.readout == "R3") & (table.epsilon == 0.01)]
    fits = pd.read_csv(RESULTS / "qec_fit.csv").fit
    schemes = {name: scheme_from_fit(name) for name in fits} | {"gidney_fowler": gidney_fowler_scheme()}
    frames = [physical_table(rows, name, entry, scheme).assign(scheme=label) for label, scheme in schemes.items() for name, entry in HARDWARE.items()]
    pd.concat(frames, ignore_index=True).to_csv(RESULTS / "qec_scheme_sensitivity.csv", index=False, float_format="%.6g")


def main():
    table = selected_rows()
    scheme = scheme_from_fit()
    print("rows", len(table), "scheme", scheme, flush=True)
    frames = [physical_table(table, name, entry, scheme) for name, entry in HARDWARE.items()]
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(RESULTS / "qec_physical_resources.csv.gz", index=False, float_format="%.6g")
    factories = []
    for name, entry in HARDWARE.items():
        p = hardware_error(entry)
        factories.append(factory_table(p, scheme).assign(hardware=name, p=p))
    pd.concat(factories).to_csv(RESULTS / "qec_factories.csv", index=False)
    scheme_sensitivity(table)
    print(result.groupby(["hardware", "status"]).size().to_string())


if __name__ == "__main__":
    main()
