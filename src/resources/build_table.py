"""Phase 3: logical resources of every route, data access, readout and scenario. Writes results/logical_resources.csv.

Inputs are the L1 medians (degree and amplification), the measured input bits, and the oracle and structure models.
Sizes above the measured range take power-law fits of those L1 medians and are marked as extrapolated. Costs combine
medians of the factors, so a measured row can differ from the median of the products, which the tests bound.
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/emulator"))
import query_costs as queries  # noqa: E402
import structure  # noqa: E402
from routes import log_amplification  # noqa: E402

ASSUMPTIONS = yaml.safe_load((ROOT / "configs/assumptions.yaml").read_text())
SETTINGS = ASSUMPTIONS["resources"]
GPT2 = ASSUMPTIONS["emulator"]["gpt2"]
D_MODEL_BITS = math.ceil(math.log2(GPT2["d_model"]))
LN10 = math.log(10)
ROUTES = ("A1", "A2", "B", "B_s16", "B_window", "C", "C_window")
READOUTS = ("R1", "R2_l2", "R2_linf", "R3")
FIELDS = (
    "data d scale spread mode alpha0_kind route epsilon N log2_N source extrapolation_factor scenario access readout k "
    "input_bits input_bits_paper_bound log10_state_amp log10_output_amp log10_oracle_uses log10_readout_runs log10_toffoli "
    "log10_t log10_rotations log10_depth t_per_rotation active_logical_qubits route_qubits memory_bits routing_qubits "
    "s1_row_ratio_source status"
).split()


def log_factor(log10_amplitude_inverse):
    """log10(2r + 1) of the amplification that L1 assumes."""
    return log_amplification(-log10_amplitude_inverse * LN10) / LN10


def readout_log10_runs(readout, epsilon, d, log10_output_amp):
    """log10 of the state preparations that a readout multiplies. Formulas and sources are in configs/assumptions.yaml."""
    if readout == "R1":
        # Brassard et al. Theorem 12 at k = 1, amplitude a = ||G|| / alpha: M = pi / (epsilon / A_out) Grover iterations.
        return math.log10(2 * math.pi / epsilon) + log10_output_amp
    if readout == "R2_l2":
        delta = epsilon / 7  # Kerenidis and Prakash: error below 7 delta from 2 N runs, N = 36 d ln d / delta^2
        return math.log10(2 * 36 * d * math.log(d) / delta**2)
    if readout == "R2_linf":
        return math.log10(math.log(d) / epsilon**2)
    return 0.0


def readout_total(readout, log10_runs, final, prepare, output_reflection):
    """R1 repeats the unamplified output with its reflection. The others repeat the amplified output."""
    if readout != "R1":
        return {field: log10_runs + final[field] for field in structure.FIELDS}
    half_reflection = {field: structure.log10_of(getattr(output_reflection, field)) - math.log10(2) for field in structure.FIELDS}
    return {field: log10_runs + structure.add_log10(prepare[field], half_reflection[field]) for field in structure.FIELDS}


def rotation_t(log10_rotations, epsilon):
    """T gates per rotation from Qualtran's formula, with all rotation errors summing to a fixed fraction of epsilon."""
    if log10_rotations == -math.inf:
        return 0
    log2_inverse = math.log2(1 / (SETTINGS["rotation_failure_budget"] * epsilon)) + log10_rotations * math.log2(10)
    return math.ceil(1.149 * log2_inverse + 9.2)


def bits_table():
    frame = pd.read_csv(ROOT / "results/input_bits.csv")
    return {
        key: group.sort_values("N")[["N", "bits_max"]].to_numpy()
        for key, group in frame.groupby(["data", "family", "mode", "d", "scale", "spread", "epsilon"])
    }


def input_bits_at(table, data, family, mode, d, scale, spread, epsilon, n):
    """The largest measured width at this size. Above the range, a line in log2 N through the measured widths."""
    points = table.get((data, family, mode, d, scale, spread, epsilon))
    if points is None or not np.isfinite(points[:, 1]).all():
        return None
    match = points[points[:, 0] == n]
    if len(match):
        return int(match[0, 1])
    slope, _ = np.polyfit(np.log2(points[:, 0]), points[:, 1], 1)
    return int(math.ceil(points[-1, 1] + max(slope, 0.0) * (math.log2(n) - math.log2(points[-1, 0]))))


def s1_ratios():
    """log10 of the mean row cost over the S2 row cost per condition and N, from the rows that L1 sampled.

    L1 ran the windowed routes on the S2 row only, so they have no ratio.
    """
    frame = pd.read_csv(ROOT / "results/emulator_min_degree.csv", low_memory=False)
    frame = frame[frame.row_kind.isin(["S1_sample", "S2"]) & ~frame.route.isin(["B_window", "C_window"]) & frame.log10_uses_A.notna()]
    frame = frame.fillna({"scale": -1, "spread": -1})
    identity = ["subject", "layer", "head", "seed", "scale", "spread", "N", "d", "data", "mode", "alpha0_kind", "route", "epsilon"]
    frame = frame.fillna({"subject": "", "layer": -1, "head": -1, "seed": -1})
    frame["uses"] = 10.0 ** frame.log10_uses_A.clip(upper=280)
    mean_row = frame.groupby(identity).uses.mean()
    last_row = frame[frame.row_kind == "S2"].set_index(identity).uses
    ratio = np.log10(mean_row / last_row).dropna().reset_index(name="ratio")
    return ratio.groupby(["data", "d", "scale", "spread", "mode", "alpha0_kind", "route", "epsilon", "N"]).ratio.median().to_dict()


def selected_conditions():
    summary = pd.read_csv(ROOT / "results/emulator_summary.csv")
    conditions, norm = SETTINGS["input_bits"]["random_conditions"], SETTINGS["input_bits"]["norm_sensitivity"]
    shared = summary.spread.isin(conditions["spread"]) & summary.d.isin(conditions["d"])
    keep = (summary.data == "gpt2") | (shared & summary.scale.isin(conditions["scale"]))
    keep |= shared & summary.scale.isin(norm["scale"]) & summary.alpha0_kind.isin(norm["alpha0_kinds"])
    return summary[keep & summary.route.isin(ROUTES)]


def sizes_and_factors(group):
    """Yield (N, k, log10 state amplification, log10 output amplification, source, factor) for one condition."""
    usable = group[np.isfinite(group.k) & np.isfinite(group.log10_state_amp) & np.isfinite(group.log10_output_amp)].sort_values("N")
    for row in usable.itertuples():
        yield row.N, int(math.ceil(row.k)), row.log10_state_amp, row.log10_output_amp, "measured", 1.0
    if len(usable) < 3:
        return
    log_n = np.log10(usable.N.to_numpy(float))
    fits = [np.polyfit(log_n, values, 1) for values in (np.log10(usable.k.to_numpy(float)), usable.log10_state_amp.to_numpy(), usable.log10_output_amp.to_numpy())]
    largest = usable.N.max()
    for log2_n in SETTINGS["extrapolate_log2_N"]:
        n = 2**log2_n
        if n <= largest:
            continue
        x = math.log10(n)
        degree = max(1, int(math.ceil(10 ** np.polyval(fits[0], x))))
        yield n, degree, max(0.0, float(np.polyval(fits[1], x))), max(0.0, float(np.polyval(fits[2], x))), "extrapolated", n / largest


def memory_and_routing(route, kind, n, m, bits):
    words = queries.stored_words(route, kind, n, m, D_MODEL_BITS if kind == "paper_product" else None)
    memory = words * bits
    return memory, 2 * (memory - 1)


def condition_rows(name, group, bits, ratios):
    """All rows of one condition, over size, scenario, data access and readout."""
    data, d, scale, spread, mode, kind, route, epsilon = name
    m = int(math.log2(d))
    family = "row" if route.startswith("C") else "direct"
    accesses = ("D1_passive", "D1_active") if route.startswith("C") else queries.ACCESS_MODELS
    model_bits = D_MODEL_BITS if kind == "paper_product" else None
    for n_value, degree, state_amp, output_amp, source, factor in sizes_and_factors(group):
        n = int(math.log2(n_value))
        width = input_bits_at(bits, data, family, mode, d, scale, spread, epsilon, n_value)
        base = {
            "data": data, "d": d, "scale": scale, "spread": spread, "mode": mode, "alpha0_kind": kind, "route": route,
            "epsilon": epsilon, "N": n_value, "log2_N": n, "source": source, "extrapolation_factor": factor, "k": degree,
            "log10_state_amp": state_amp, "log10_output_amp": output_amp,
        }  # fmt: skip
        if width is None:
            yield base | {"status": "input_bits_not_found"}
            continue
        state_factor, output_factor = log_factor(state_amp), log_factor(output_amp)
        rounds = (state_factor > 0, output_factor > 0)
        a = n + 2 if not route.startswith("C") else 1
        for access in accesses:
            oracle = queries.route_oracle(route, kind, access, n, m, width, False, model_bits)
            controlled = queries.route_oracle(route, kind, access, n, m, width, True, model_bits)
            value = queries.value_oracle(route, kind, access, n, m, width, model_bits)
            final, prepare, reflection = structure.total_for_output(
                route, n, m, degree, a, rounds[0], rounds[1], state_factor, output_factor, oracle, controlled, value
            )
            per_unit = structure.ladder_uses(degree) if route in ("A1", "A2") else degree
            uses = output_factor + math.log10(structure.COPIES[route]) + state_factor + math.log10(per_unit)
            route_qubits = structure.logical_qubits(route, n, m, degree, a, rounds[0], rounds[1])
            memory, routing = memory_and_routing(route, kind, n, m, width)
            work = queries.work_qubits(access, n, m, width)
            active = route_qubits + work + (memory + routing if access == "D1_active" else 0)
            for readout in READOUTS:
                runs = readout_log10_runs(readout, epsilon, d, output_amp)
                totals = readout_total(readout, runs, final, prepare, reflection)
                for scenario in ("S2", "S1"):
                    extra, ratio_source = 0.0, ""
                    if scenario == "S1":
                        ratio, ratio_source = s1_ratio(ratios, name, n_value)
                        extra = math.log10(n_value) + ratio
                    log_rotations = totals["rotations"] + extra
                    per_rotation = rotation_t(log_rotations, epsilon)
                    log_t = structure.add_log10(totals["t"] + extra, log_rotations + (math.log10(per_rotation) if per_rotation else -math.inf))
                    log_depth = structure.add_log10(totals["depth"] + extra, log_rotations + (math.log10(per_rotation) if per_rotation else -math.inf))
                    valid = readout != "R2_linf" or epsilon < 1 / math.sqrt(d)  # D-05
                    yield base | {
                        "scenario": scenario, "access": access, "readout": readout, "input_bits": width,
                        "input_bits_paper_bound": paper_bound(route, group, n_value, epsilon),
                        "log10_oracle_uses": uses + extra, "log10_readout_runs": runs, "log10_toffoli": totals["toffoli"] + extra,
                        "log10_t": log_t, "log10_rotations": log_rotations, "log10_depth": log_depth, "t_per_rotation": per_rotation,
                        "active_logical_qubits": active, "route_qubits": route_qubits, "memory_bits": memory, "routing_qubits": routing,
                        "s1_row_ratio_source": ratio_source, "status": "ok" if valid else "R2_linf_epsilon_above_1_over_sqrt_d",
                    }  # fmt: skip


def s1_ratio(ratios, name, n_value):
    """The ratio at this size, or at the largest measured size above the range. Windowed routes use the S2 row."""
    data, d, scale, spread, mode, kind, route, epsilon = name
    known = {key[-1]: value for key, value in ratios.items() if key[:-1] == (data, d, scale, spread, mode, kind, route, epsilon)}
    if n_value in known:
        return known[n_value], "sampled rows"
    if known:
        return known[max(known)], "sampled rows at the largest measured N"
    return 0.0, "S2 row"


def paper_bound(route, group, n_value, epsilon):
    """Input bits by the error bound of Theorem S9, alpha_g (N / Z)^(1/4) sqrt(error) with its constant taken as 1."""
    if route.startswith("C"):
        return ""
    row = group[group.N == n_value]
    if row.empty or not np.isfinite(row.log10_output_amp.iloc[0]):
        return ""
    alpha = 10.0 ** row.log10_output_amp.iloc[0]  # alpha_g / ||G||, the output is normalized
    n_over_z = n_value / 10.0 ** row.log10_Z.iloc[0]
    return int(math.ceil(2 * math.log2(alpha * n_over_z**0.25 / epsilon)))


def main():
    summary = selected_conditions()
    bits = bits_table()
    ratios = s1_ratios()
    keys = ["data", "d", "scale", "spread", "mode", "alpha0_kind", "route", "epsilon"]
    count = 0
    with open(ROOT / "results/logical_resources.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        for name, group in summary.groupby(keys):
            for row in condition_rows(name, group, bits, ratios):
                writer.writerow({key: (float(f"{value:.6g}") if isinstance(value, float) else value) for key, value in row.items()})
                count += 1
    print("rows", count)


if __name__ == "__main__":
    main()
