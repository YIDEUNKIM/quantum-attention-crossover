"""Phase 4: fit the per-cycle logical error of the surface code simulation, and compare it with Gidney-Fowler.

A shot runs d rounds and an error in either basis destroys the logical qubit, so the per-cycle rate adds the two bases.
Qualtran multiplies the rate by tiles times cycles, so per cycle is the unit that its model needs. The model is
p_L = A (p / p_th)^((d + 1) / 2). Writes results/qec_fit_points.csv, qec_fit.csv and qec_logical_error.png.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sinter
import yaml

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
SETTINGS = yaml.safe_load((ROOT / "configs/assumptions.yaml").read_text())["qec"]
MIN_ERRORS_FOR_FIT = 20


def load_points(path=RESULTS / "qec_memory_stats.csv"):
    """Per-cycle rates, with the Wilson-style likelihood interval of sinter at a likelihood ratio of 1000."""
    rows = []
    for stat in sinter.read_stats_from_csv_files(path):
        metadata = stat.json_metadata
        shot_rate = stat.errors / stat.shots
        fit = sinter.fit_binomial(num_shots=stat.shots, num_hits=stat.errors, max_likelihood_factor=1000)
        rows.append(
            {
                "basis": metadata["basis"], "d": metadata["d"], "p": metadata["p"], "shots": stat.shots, "errors": stat.errors,
                "per_cycle": sinter.shot_error_rate_to_piece_error_rate(shot_rate, pieces=metadata["d"]),
                "per_cycle_low": sinter.shot_error_rate_to_piece_error_rate(fit.low, pieces=metadata["d"]),
                "per_cycle_high": sinter.shot_error_rate_to_piece_error_rate(fit.high, pieces=metadata["d"]),
            }
        )  # fmt: skip
    return pd.DataFrame(rows)


def add_bases(points):
    grouped = points.groupby(["d", "p"])
    table = grouped[["per_cycle", "per_cycle_low", "per_cycle_high"]].sum()
    table["shots"], table["errors"], table["bases"] = grouped.shots.sum(), grouped.errors.sum(), grouped.size()
    return table[table.bases == len(SETTINGS["bases"])].drop(columns="bases").reset_index()


def gidney_fowler(d, p):
    rate = SETTINGS["gidney_fowler"]
    return rate["scaler"] * (p / rate["threshold"]) ** ((d + 1) / 2)


def fit_scheme(table):
    """Weighted least squares of log10 p_L - e log10 p = log10 A - e log10 p_th, with e = (d + 1) / 2."""
    used = table[table.errors >= MIN_ERRORS_FOR_FIT]
    exponent = (used.d + 1) / 2
    y = np.log10(used.per_cycle) - exponent * np.log10(used.p)
    design = np.column_stack((np.ones(len(used)), -exponent))
    weights = np.sqrt(used.errors)
    (log_a, log_threshold), *_ = np.linalg.lstsq(design * weights.to_numpy()[:, None], y * weights, rcond=None)
    residual = np.log10(used.per_cycle) - (log_a + exponent * (np.log10(used.p) - log_threshold))
    return {
        "scaler": 10.0**log_a, "threshold": 10.0**log_threshold, "points": len(used),
        "max_abs_log10_residual": float(np.abs(residual).max()), "rms_log10_residual": float(np.sqrt((residual**2).mean())),
    }  # fmt: skip


def plot(table, scheme, path):
    figure, axis = plt.subplots(figsize=(7.5, 5))
    colors = plt.get_cmap("viridis")(np.linspace(0, 0.9, len(SETTINGS["rotated_surface_code_distances"])))
    grid_p = np.geomspace(table.p.min(), table.p.max(), 40)
    for color, distance in zip(colors, SETTINGS["rotated_surface_code_distances"]):
        line = table[(table.d == distance) & (table.errors > 0)].sort_values("p")
        low, high = line.per_cycle - line.per_cycle_low, line.per_cycle_high - line.per_cycle
        axis.errorbar(line.p, line.per_cycle, yerr=(low.clip(lower=0), high.clip(lower=0)), fmt="o", color=color, ms=4, capsize=2, label=f"d = {distance}")
        exponent = (distance + 1) / 2
        axis.plot(grid_p, scheme["scaler"] * (grid_p / scheme["threshold"]) ** exponent, "-", color=color, lw=1)
        axis.plot(grid_p, gidney_fowler(distance, grid_p), ":", color=color, lw=1)
    axis.set(xscale="log", yscale="log", xlabel="physical error p", ylabel="logical error per cycle, both bases")
    axis.set_ylim(bottom=max(1e-13, table[table.errors > 0].per_cycle.min() / 10))
    axis.set_title("Markers: Stim and PyMatching. Solid: fit. Dotted: 0.1 (p / 0.01)^((d + 1) / 2)")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=160)


def main():
    table = add_bases(load_points())
    table["gidney_fowler"] = gidney_fowler(table.d, table.p)
    table["ratio_to_gidney_fowler"] = table.per_cycle / table.gidney_fowler
    table.to_csv(RESULTS / "qec_fit_points.csv", index=False)
    plan = table[table.p.isin(SETTINGS["physical_error"])]
    fits = {"plan_grid": fit_scheme(plan), "plan_grid_and_2e-3": fit_scheme(table[table.p <= 2e-3]), "all": fit_scheme(table)}
    frame = pd.DataFrame(fits).T.rename_axis("fit").reset_index()
    frame.to_csv(RESULTS / "qec_fit.csv", index=False)
    plot(table, fits["plan_grid_and_2e-3"], RESULTS / "qec_logical_error.png")
    print(frame.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print(json.dumps({"gidney_fowler": SETTINGS["gidney_fowler"]}))


if __name__ == "__main__":
    main()
