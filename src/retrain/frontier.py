"""The break-even map: for each softmax budget, what the model keeps, what the quantum run costs, and where it would cross the GPU (D-25)."""
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as lines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
sys.path[:0] = [str(ROOT / "src/retrain"), str(ROOT / "src/crossover")]
import analyze as crossover  # noqa: E402
from retrain_data import CACHE, SETTINGS  # noqa: E402

HIGHER_IS_BETTER = {"promoter": True, "stories": False}
TOLERANCE = {"promoter": SETTINGS["tolerance"]["promoter_accuracy"], "stories": SETTINGS["tolerance"]["stories_cross_entropy"]}
METRIC = {"promoter": "test accuracy", "stories": "test cross entropy, nats"}
TITLE = {"promoter": "Promoter classification, single layer", "stories": "TinyStories next token, four layers"}
FAMILY_COLOR = {"row": "#2a78d6", "frobenius": "#eb6834", "paper_product": "#1baf7a"}
FAMILY_LABEL = {"row": "row-normalized budget t", "frobenius": "Frobenius-normalized budget t", "paper_product": "paper's alpha_0 as written"}
INK, MUTED, GRID = crossover.INK, crossover.MUTED, crossover.GRID
BASE = {"readout": "R3", "epsilon": 0.01, "access": "D1_passive", "hardware": "superconducting_optimistic"}
CHANGES = [("readout", "R1"), ("readout", "R2_linf"), ("readout", "R2_l2"), ("access", "D1_active"), ("epsilon", 0.1), ("epsilon", 0.001), ("hardware", "superconducting_current"), ("hardware", "superconducting_willow"), ("hardware", "trapped_ion_helios")]
STANDARD_ACCESS = ("D2_select_swap", "D2_qrom")  # only the direct routes have these, so only the standard model does at the scale that keeps the score
CYCLES = (1e-9, 1e-3)


def run_table():
    rows = []
    for path in sorted((CACHE / "runs").glob("*.json")):
        record = json.loads(path.read_text())
        rows.append({key: record[key] for key in ("task", "family", "t", "seed", "metric", "valid", "test", "seconds", "peak_MiB")} | {"last_valid": record["history"][-1]["valid"]})
    table = pd.DataFrame(rows).sort_values(["task", "family", "t", "seed"])
    table.to_csv(RESULTS / "retrain_runs.csv", index=False, float_format="%.6g")
    return table


def score_table(runs):
    """Mean and spread over seeds, signed so that a positive difference means better than the reference."""
    grouped = runs.groupby(["task", "family", "t"]).test.agg(mean="mean", std="std", seeds="size", low="min", high="max").reset_index()
    rows = []
    for task, group in grouped.groupby("task"):
        sign = 1.0 if HIGHER_IS_BETTER[task] else -1.0
        standard = group[group.family == "standard"].iloc[0]
        uniform = group[group.family == "uniform"].iloc[0]
        gain = sign * (standard["mean"] - uniform["mean"])
        for row in group.itertuples():
            against_uniform = sign * (row.mean - uniform["mean"])
            noise = 2 * math.hypot(row.std / math.sqrt(row.seeds), uniform["std"] / math.sqrt(uniform["seeds"]))
            rows.append(row._asdict() | {
                "above_standard": sign * (row.mean - standard["mean"]), "above_uniform": against_uniform,
                "gain_share": against_uniform / gain if gain > 0 else math.nan,
                "keeps_score": sign * (row.mean - standard["mean"]) >= -TOLERANCE[task],
                "distinct_from_uniform": row.family != "uniform" and against_uniform > noise,
            })  # fmt: skip
    table = pd.DataFrame(rows).drop(columns="Index")
    table.to_csv(RESULTS / "retrain_scores.csv", index=False, float_format="%.6g")
    return table


def at(frame, **change):
    """The rows at the favorable baseline, with the given conditions changed."""
    return frame[np.logical_and.reduce([frame[key] == value for key, value in (BASE | change).items()])]


def priced_table(scores):
    """Every condition with the score of its model and its cost at the largest measured size."""
    crossing = pd.read_csv(RESULTS / "retrain_crossing.csv", low_memory=False)
    curves = pd.read_csv(RESULTS / "retrain_curves.csv.gz", low_memory=False)
    summary = pd.read_csv(RESULTS / "retrain_emulator_summary.csv")
    mean_time = pd.read_csv(RESULTS / "crossover_moving_average.csv").query("scenario == 'S2' and d == 64").median_s.min()
    measured = curves[curves.source == "measured"].sort_values("N").groupby(crossover.CONDITION).tail(1)
    measured = measured[crossover.CONDITION + ["N", "log10_time_s_parallel", "log10_t_gpu", "status", "cycle_s"]].rename(columns={"N": "N_measured", "log10_time_s_parallel": "log10_t_q_measured", "log10_t_gpu": "log10_t_gpu_measured", "status": "status_measured"})
    table = crossing.merge(measured, on=crossover.CONDITION, how="left")
    table[["family", "t"]] = table["mode"].str.extract(r"^(.*)_t([\d.e+-]+)$")
    table["t"] = table.t.astype(float)
    table = table.rename(columns={"data": "task"}).merge(scores[["task", "family", "t", "mean", "above_standard", "above_uniform", "gain_share", "keeps_score", "distinct_from_uniform"]], on=["task", "family", "t"], how="left")
    distance = summary[summary.epsilon == 0.01].sort_values("N").groupby(["task", "family", "t"]).tail(1).groupby(["task", "family", "t"])[["distance_to_mean", "contrast"]].first().reset_index()
    table = table.merge(distance, on=["task", "family", "t"], how="left")
    table["log10_gap_measured"] = table.log10_t_q_measured - table.log10_t_gpu_measured
    table["log10_gap_to_mean_measured"] = table.log10_t_q_measured - math.log10(mean_time)
    table["log10_required_cycle_s"] = np.log10(table.cycle_s) - table.log10_gap_measured
    return table


def cost_map(priced):
    """The cheapest route of each model on each access and hardware, at one sample and epsilon 1e-2."""
    table = priced[(priced.readout == BASE["readout"]) & (priced.epsilon == BASE["epsilon"])]
    best = table.sort_values("log2_N_star_lower", na_position="last").drop_duplicates(["task", "family", "t", "access", "hardware"])
    columns = ["task", "family", "t", "access", "hardware", "route", "mean", "above_standard", "above_uniform", "gain_share", "keeps_score", "distinct_from_uniform", "distance_to_mean", "contrast", "N_measured", "status_measured", "log10_t_q_measured", "log10_gap_measured", "log10_gap_to_mean_measured", "log10_required_cycle_s", "log2_N_star_lower"]
    best = best[columns].sort_values(["task", "hardware", "access", "family", "t"])
    best.to_csv(RESULTS / "retrain_map.csv", index=False, float_format="%.6g")
    return best


def gpu_grid(classical, epsilon=BASE["epsilon"]):
    grid = classical[(classical.classical_scenario == "S2") & (classical["dtype"] == crossover.DTYPE_BY_EPSILON[epsilon]) & (classical.d == 64)].sort_values("log2_N")
    return grid.log2_N.to_numpy(float), grid.log10_t_gpu.to_numpy()


def conditions_table(priced, classical):
    """One change at a time from the most favorable row of the cheapest model that keeps the score and differs from the mean."""
    useful = priced[priced.keeps_score & priced.distinct_from_uniform]
    focus = at(useful).sort_values("log2_N_star_lower").iloc[0]
    model = useful[(useful.task == focus.task) & (useful.family == focus.family) & (useful.t == focus.t)]
    fields = ["route", "log10_t_q_measured", "log10_gap_measured", "log10_required_cycle_s", "log2_N_star_lower"]

    def entry(change, value, frame):
        return {"model": f"{frame.family.iloc[0]} t={frame.t.iloc[0]:g}", "change": change, "value": value} | frame.sort_values("log2_N_star_lower").iloc[0][fields].to_dict()

    rows = [entry("baseline", "", at(model))]
    rows += [entry(key, value, at(model, **{key: value})) for key, value in CHANGES]
    for cycle in CYCLES:
        top = focus.log10_t_q_measured + math.log10(cycle / focus.cycle_s)
        rows.append({"model": rows[0]["model"], "change": "cycle_s", "value": cycle, "route": focus.route, "log10_t_q_measured": top, "log10_gap_measured": top - focus.log10_t_gpu_measured, "log10_required_cycle_s": focus.log10_required_cycle_s, "log2_N_star_lower": crossover.lower_bound(top, gpu_grid(classical))})
    standard = priced[(priced.task == focus.task) & (priced.family == "standard")]
    rows += [entry("access", value, at(standard, access=value)) for value in STANDARD_ACCESS]
    rows.append(entry("smallest over all settings", "", useful))
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "retrain_conditions.csv", index=False, float_format="%.6g")
    return table


def budget_axis(axis, values):
    axis.set_xscale("log", base=2)
    axis.set_xticks(values, [f"{value:g}" for value in values])
    axis.minorticks_off()
    axis.grid(color=GRID, linewidth=0.6)


def plot(scores, costs):
    figure, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True, layout="constrained")
    budgets = sorted({t for values in SETTINGS["conditions"].values() for t in values if t > 0})
    hardware, access = "superconducting_optimistic", "D1_passive"
    for row, task in enumerate(("promoter", "stories")):
        left, right = axes[row]
        frame = scores[scores.task == task]
        standard, uniform = frame[frame.family == "standard"].iloc[0], frame[frame.family == "uniform"].iloc[0]
        edge = standard["mean"] + (-1 if HIGHER_IS_BETTER[task] else 1) * TOLERANCE[task]
        left.axhspan(*sorted((standard["mean"], edge)), color=GRID, zorder=0)
        left.axhline(standard["mean"], color=INK, lw=1.5)
        left.axhline(uniform["mean"], color=INK, lw=1.5, ls="--")
        for family, color in FAMILY_COLOR.items():
            line = frame[frame.family == family].sort_values("t")
            left.errorbar(line.t, line["mean"], yerr=[line["mean"] - line.low, line.high - line["mean"]], color=color, lw=2, marker="o", ms=5, capsize=2)
        left.set_ylabel(METRIC[task])
        left.set_title(TITLE[task], loc="left")
        budget_axis(left, budgets)
        selected = costs[(costs.task == task) & (costs.hardware == hardware) & (costs.access == access)]
        reference = selected[selected.family == "standard"]
        if len(reference):
            right.axhline(reference.log2_N_star_lower.iloc[0], color=INK, lw=1.5)
        right.axhline(30, color=MUTED, lw=1, ls=":")
        for family, color in FAMILY_COLOR.items():
            line = selected[selected.family == family].sort_values("t")
            right.plot(line.t, line.log2_N_star_lower, color=color, lw=2, marker="o", ms=5)
        right.set_ylabel("lower bound on log2 N*")
        right.set_title("Where it could cross the GPU: D1_passive, R3, p = 1e-4, 1 µs", loc="left")
        budget_axis(right, budgets)
    for axis in axes[1]:
        axis.set_xlabel("softmax budget t, larger means sharper attention and more quantum cost")
    handles = [lines.Line2D([], [], color=color, marker="o", ms=5, lw=2, label=FAMILY_LABEL[family]) for family, color in FAMILY_COLOR.items()]
    handles += [lines.Line2D([], [], color=INK, lw=1.5, label="standard, sqrt(d)"), lines.Line2D([], [], color=INK, lw=1.5, ls="--", label="uniform, the mean of V"), lines.Line2D([], [], color=MUTED, lw=1, ls=":", label="N = 2^30")]
    figure.legend(handles=handles, loc="outside lower center", ncols=6, frameon=False, fontsize=7.5)
    figure.savefig(RESULTS / "retrain_frontier.png", dpi=200)
    plt.close(figure)


def powers(axis, name, values, base):
    getattr(axis, f"set_{name}ticks")(values, [f"${base}^{{{value}}}$" for value in values])


def plot_breakeven(priced, scores, classical, task="stories"):
    """Left, what each model keeps against what it costs. Right, the size and cycle time where the GPU could lose."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.7), layout="constrained")
    chosen = at(priced[priced.task == task]).sort_values("log2_N_star_lower").drop_duplicates(["family", "t"])
    frame = scores[scores.task == task]
    standard, uniform = frame[frame.family == "standard"].iloc[0], frame[frame.family == "uniform"].iloc[0]
    left.axhspan(standard["mean"], standard["mean"] + TOLERANCE[task], color=GRID, zorder=0)
    left.axhline(uniform["mean"], color=INK, lw=1.5, ls="--")
    left.axhline(standard["mean"], color=INK, lw=1.5)
    offsets = {("row", 1): (6, 4), ("row", 4): (-26, -3), ("row", 16): (-14, 7), ("row", 64): (-22, 9), ("row", 256): (6, 2), ("frobenius", 1): (6, -9), ("frobenius", 16): (6, 3), ("frobenius", 256): (-2, -12), ("frobenius", 4096): (-12, 7), ("paper_product", 1): (6, 4)}
    for family, color in FAMILY_COLOR.items():
        line = chosen[chosen.family == family].sort_values("t")
        left.plot(line.log10_t_q_measured, line["mean"], color=color, lw=2, marker="o", ms=5.5, mec=crossover.SURFACE, mew=1, zorder=3)
        for row in line.itertuples():
            left.annotate("alpha_0" if family == "paper_product" else f"t = {row.t:g}", (row.log10_t_q_measured, row.mean), xytext=offsets[(family, int(row.t))], textcoords="offset points", fontsize=7.5, color=INK)
    reference = chosen[chosen.family == "standard"].iloc[0]
    left.plot(reference.log10_t_q_measured, standard["mean"], color=INK, marker="s", ms=5.5, mec=crossover.SURFACE, mew=1, zorder=4)
    left.annotate("standard", (reference.log10_t_q_measured, standard["mean"]), xytext=(4, -11), textcoords="offset points", fontsize=7.5, color=INK)
    left.set_xlabel(f"quantum time for one row at N = {int(reference.N_measured)}, seconds")
    left.set_ylabel("test cross entropy in nats, lower is better")
    left.set_title("What a model keeps against what it costs", loc="left")
    powers(left, "x", range(-1, 7), "10")
    left.grid(color=GRID, linewidth=0.6)

    log2_n, log10_gpu = gpu_grid(classical)
    top = classical[(classical.classical_scenario == "S2") & (classical["dtype"] == crossover.DTYPE_BY_EPSILON[BASE["epsilon"]]) & (classical.d == 64) & (classical.classical_source == "measured")].log2_N.max()
    sizes = np.r_[log2_n, np.arange(log2_n[-1] + 2, 62, 2)]
    gpu = np.r_[log10_gpu, log10_gpu[-1] + (sizes[len(log2_n) :] - log2_n[-1]) * math.log10(2)]
    curves = [("row", 16, FAMILY_COLOR["row"], "row t = 16 (keeps the score)"), ("row", 4, "#86b6ef", ""), ("paper_product", 1, FAMILY_COLOR["paper_product"], "alpha_0 and row t = 4"), ("frobenius", 1, FAMILY_COLOR["frobenius"], "Frobenius t = 1")]
    label_y = {("row", 16): -0.75, ("paper_product", 1): 0.35, ("frobenius", 1): 0.35}
    for family, t, color, label in curves:
        row = chosen[(chosen.family == family) & (chosen.t == t)].iloc[0]
        allowed = gpu + math.log10(row.cycle_s) - row.log10_t_q_measured
        solid = sizes <= top
        right.plot(sizes[solid], allowed[solid], color=color, lw=2)
        right.plot(sizes[sizes >= top], allowed[sizes >= top], color=color, lw=2, ls=(0, (4, 2)))
        if label:
            right.text(5, allowed[0] + label_y[(family, t)], label, fontsize=7.5, color=INK)
    for cycle, name in ((1e-6, "1 µs, superconducting"), (0.22, "0.22 s, Helios")):
        right.axhline(math.log10(cycle), color=MUTED, lw=1, ls=":")
        right.text(5, math.log10(cycle) + 0.15, name, fontsize=7.5, color=MUTED)
    right.axvline(30, color=MUTED, lw=1, ls=":")
    right.text(30.5, -14.4, "N = $2^{30}$", fontsize=7.5, color=MUTED)
    right.text(5, -4.2, "Quantum time held at N = 256.\nAbove a curve the GPU is faster,\nif that time does not fall with N.", fontsize=7.5, color=MUTED)
    right.text(60.5, -13.2, "Below a curve quantum may win,\nif its cost does not grow with N.", fontsize=7.5, color=MUTED, ha="right")
    right.set(xlim=(4, 61), ylim=(-15, 1))
    powers(right, "x", range(10, 61, 10), "2")
    powers(right, "y", range(-14, 1, 2), "10")
    right.set_xlabel("tokens N in one context")
    right.set_ylabel("cycle time at break-even, seconds")
    right.set_title("Break-even: D1_passive, R3, epsilon 1e-2, p = 1e-4", loc="left")
    right.grid(color=GRID, linewidth=0.6)
    handles = [lines.Line2D([], [], color=color, marker="o", ms=5, lw=2, label=FAMILY_LABEL[family]) for family, color in FAMILY_COLOR.items()]
    handles += [lines.Line2D([], [], color=INK, lw=1.5, marker="s", ms=5, label="standard, sqrt(d)"), lines.Line2D([], [], color=INK, lw=1.5, ls="--", label="uniform, the mean of V"), lines.Line2D([], [], color=MUTED, lw=2, ls=(0, (4, 2)), label="GPU extrapolated above $2^{25}$")]
    figure.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False, fontsize=7.5)
    figure.savefig(RESULTS / "retrain_breakeven.png", dpi=200)
    plt.close(figure)


def main():
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)
    number = lambda value: f"{value:.4g}"
    runs = run_table()
    scores = score_table(runs)
    print(scores.to_string(index=False, float_format=number))
    classical = crossover.classical_table()
    priced = priced_table(scores)
    costs = cost_map(priced)
    shown = ["family", "t", "route", "above_standard", "gain_share", "keeps_score", "distinct_from_uniform", "distance_to_mean", "contrast", "N_measured", "log10_t_q_measured", "log10_gap_measured", "log10_gap_to_mean_measured", "log10_required_cycle_s", "log2_N_star_lower"]
    for (task, hardware, access), group in costs[(costs.access == "D1_passive") & costs.hardware.isin(["superconducting_optimistic", "superconducting_current"])].groupby(["task", "hardware", "access"]):
        print(task, hardware, access)
        print(group[shown].to_string(index=False, float_format=number))
    print(conditions_table(priced, classical).to_string(index=False, float_format=number))
    plot(scores, costs)
    plot_breakeven(priced, scores, classical)


if __name__ == "__main__":
    main()
