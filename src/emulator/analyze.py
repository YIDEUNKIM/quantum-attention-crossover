"""Phase 2-L1 analysis: medians, power-law fits inside the measured range, and figures. Run after run_grid.py.

Query counts are oracle uses, not time. The Nd line only gives the scale of the classical operation count.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
CONDITION = ["data", "mode", "alpha0_kind", "route", "d", "scale", "spread", "epsilon"]
METRICS = ["k", "t", "B", "log10_Z", "log10_state_amp", "log10_output_amp", "log10_P_output", "log10_uses_A", "log10_uses_V", "error_l2"]
FITTED = {"log10_uses_A": "uses_A", "log10_state_amp": "state_amp", "log10_output_amp": "output_amp"}
SHOWN = {
    "A1": ("frobenius_direct", "tab:blue"),
    "A2": ("frobenius_direct", "tab:cyan"),
    "B_window": ("frobenius_direct", "tab:orange"),
    "C": ("row", "tab:red"),
    "C_window": ("row", "tab:green"),
}


def summarize(frame):
    """Median and quartiles per condition and N, on the S2 row. A blank scale or spread means GPT-2 data.

    An instance without a degree is the most expensive kind, so it counts as infinite cost. Dropping it would bias the
    median down. A median of infinity means that more than half of the instances did not finish.
    """
    s2 = frame[frame.row_kind == "S2"].fillna({"scale": -1, "spread": -1, "k": np.inf, "log10_uses_A": np.inf})
    grouped = s2.groupby(CONDITION + ["N"])
    table = grouped[METRICS].median()
    for metric in ("log10_uses_A", "k"):
        table[f"{metric}_q1"] = grouped[metric].quantile(0.25)
        table[f"{metric}_q3"] = grouped[metric].quantile(0.75)
    table["instances"] = grouped.size()
    table["unfinished"] = grouped.k.apply(lambda k: int(np.isinf(k).sum()))
    return table.reset_index()


def power_law_fits(table):
    """log10(metric) = slope log10(N) + intercept over the measured sizes. These fits are not extrapolations."""
    rows = []
    for condition, group in table.groupby(CONDITION):
        for column, name in FITTED.items():
            valid = group[np.isfinite(group[column]) & (group.unfinished == 0)].sort_values("N")
            if len(valid) < 3:
                continue
            x, y = np.log10(valid.N), valid[column].to_numpy()
            slope, intercept = np.polyfit(x, y, 1)
            residual = y - (slope * x + intercept)
            total = ((y - y.mean()) ** 2).sum()
            rows.append(
                dict(zip(CONDITION, condition)) | {
                    "metric": name, "slope": slope, "intercept": intercept, "r2": 1 - (residual**2).sum() / total if total else 1.0,
                    "max_abs_residual": np.abs(residual).max(), "N_min": valid.N.min(), "N_max": valid.N.max(), "points": len(valid),
                }
            )  # fmt: skip
    return pd.DataFrame(rows)


def plot_queries(table, path):
    conditions = {
        "GPT-2, d=64": table[(table.data == "gpt2") & (table.d == 64)],
        "Random, d=64, unit scale, equal norms": table[(table.data == "random") & (table.d == 64) & (table.scale == 1) & (table.spread == 0)],
        "Random, d=64, unit scale, spread norms": table[(table.data == "random") & (table.d == 64) & (table.scale == 1) & (table.spread == 1)],
    }
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for axis, (title, data) in zip(axes, conditions.items()):
        chosen = data[(data["mode"] == "T_classical") & (data.epsilon == 0.01)]
        for route, (kind, color) in SHOWN.items():
            line = chosen[(chosen.route == route) & (chosen.alpha0_kind == kind)].sort_values("N")
            line = line[np.isfinite(line.log10_uses_A)]  # a missing point means that most instances did not finish
            axis.plot(line.N, line.log10_uses_A, "o-", color=color, ms=4, lw=1.2, label=f"{route} ({kind})")
        sizes = np.array(sorted(chosen.N.unique()), float)
        axis.plot(sizes, np.log10(sizes * 64), "k--", lw=1, label="log10 N d")
        axis.set_xscale("log", base=2)
        axis.set(title=title, xlabel="N")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("log10 uses of the input oracle, S2, epsilon = 1e-2")
    axes[0].legend(fontsize=7)
    figure.suptitle("Oracle uses at the classical temperature, medians over instances. Not a time comparison.")
    figure.tight_layout()
    figure.savefig(path, dpi=160)


def plot_degree_against_t(frame, path):
    s2 = frame[(frame.row_kind == "S2") & (frame["mode"] == "T_classical") & frame.k.notna()]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True, sharex=True)
    for axis, epsilon in zip(axes, (0.1, 0.01, 0.001)):
        chosen = s2[s2.epsilon == epsilon]
        for route, color in (("C", "tab:red"), ("C_window", "tab:green"), ("B_window", "tab:orange")):
            points = chosen[chosen.route == route]
            axis.loglog(points.t, points.k, ".", color=color, ms=2, alpha=0.4, label=route)
        axis.set(title=f"epsilon = {epsilon}", xlabel="t, the exponent scale of the route")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("smallest degree k")
    axes[0].legend(markerscale=6)
    figure.tight_layout()
    figure.savefig(path, dpi=160)


def plot_paper_temperature(frame, path):
    s2 = frame[(frame.row_kind == "S2") & (frame["mode"] == "T_paper") & (frame.route == "A1") & (frame.epsilon == 0.01)]
    figure, axis = plt.subplots(figsize=(6.5, 4.2))
    labels = {"gpt2": "GPT-2", "random": "Random"}
    for (data, kind), group in s2.groupby(["data", "alpha0_kind"]):
        summary = group.groupby("N").systematic_error.quantile([0.25, 0.5, 0.75]).unstack()
        axis.errorbar(summary.index, summary[0.5], yerr=(summary[0.5] - summary[0.25], summary[0.75] - summary[0.5]),
                      marker="o", ms=4, capsize=2, label=f"{labels[data]}, {kind}")  # fmt: skip
    axis.axhline(0.01, color="k", ls=":", lw=1, label="epsilon = 1e-2")
    axis.set_xscale("log", base=2)
    axis.set(xlabel="N", ylabel="L2 distance to softmax(QK^T / sqrt(d)) V", title="Systematic error of the paper's temperature")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=160)


def plot_convergence(path):
    grid = pd.read_csv(RESULTS / "emulator_grid.csv", low_memory=False)
    chosen = grid[(grid.data == "gpt2") & (grid.N == 1024)]
    figure, axis = plt.subplots(figsize=(6.5, 4.2))
    lines = {
        ("A1", "frobenius_direct", "T_classical"): "tab:blue", ("A2", "frobenius_direct", "T_classical"): "tab:cyan",
        ("C", "row", "T_classical"): "tab:red", ("A1", "frobenius_direct", "T_paper"): "tab:gray",
    }  # fmt: skip
    for (route, kind, mode), color in lines.items():
        group = chosen[(chosen.route == route) & (chosen.alpha0_kind == kind) & (chosen["mode"] == mode)]
        quartiles = group.groupby("k").error_l2.quantile([0.25, 0.5, 0.75]).unstack()
        axis.semilogy(quartiles.index, quartiles[0.5], "o-", color=color, ms=3, lw=1, label=f"{route}, {mode}")
        axis.fill_between(quartiles.index, quartiles[0.25], quartiles[0.75], color=color, alpha=0.15)
    axis.set(xlabel="degree k", ylabel="output error, each mode against its own truth", title="GPT-2, N = 1024, quartiles over instances")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=160)


def main():
    frame = pd.read_csv(RESULTS / "emulator_min_degree.csv", low_memory=False)
    table = summarize(frame)
    table.to_csv(RESULTS / "emulator_summary.csv", index=False)
    fits = power_law_fits(table)
    fits.to_csv(RESULTS / "emulator_fits.csv", index=False)
    plot_queries(table, RESULTS / "emulator_queries_vs_N.png")
    plot_degree_against_t(frame, RESULTS / "emulator_degree_vs_t.png")
    plot_paper_temperature(frame, RESULTS / "emulator_paper_temperature.png")
    plot_convergence(RESULTS / "emulator_convergence.png")
    print(frame.status.value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
