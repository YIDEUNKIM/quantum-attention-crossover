"""Phase 5: the quantum time against the classical time, the size N* where they cross, and how N* moves (D-23).

T_q is the parallel schedule of results/qec_physical_resources.csv.gz. T_cl is the GPU baseline of D-16, and two more
comparators apply where they were decided: a running mean of V for the paper's temperature (D-18), and parallel classical
hardware for active QRAM (D-04). Every row keeps whether its quantum and classical times are measured or extrapolated.
"""
import itertools
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as lines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "src/qec"))
import physical_resources as physical  # noqa: E402

ASSUMPTIONS = yaml.safe_load((ROOT / "configs/assumptions.yaml").read_text())
SETTINGS, BASELINE = ASSUMPTIONS["crossover"], ASSUMPTIONS["classical_baseline"]
LOG2_N = range(SETTINGS["log2_N"][0], SETTINGS["log2_N"][1] + 1)
DTYPE_BY_EPSILON = {float(epsilon): name for epsilon, name in BASELINE["dtype_by_epsilon"].items()}
CONDITION = ["data", "d", "scale", "spread", "mode", "alpha0_kind", "route", "epsilon", "scenario", "access", "readout", "hardware"]
COMPARATORS = {"gpu": "log10_t_gpu", "moving_average": "log10_t_moving_average", "parallel_best_for_classical": "log10_t_parallel_best_for_classical", "parallel_best_for_quantum": "log10_t_parallel_best_for_quantum"}
FACT_COLUMNS = ["log10_toffoli", "log10_depth", "active_logical_qubits", "p", "cycle_s", "status", "source", "d_data_parallel", "log10_time_s_parallel", "log10_physical_qubits_parallel", "log10_data_qubits_parallel"]
FIXED_SIZE_FACTS = {"status": "status", "source": "quantum_source", "classical_source": "classical_source", "log10_time_s_parallel": "log10_t_q", "log10_physical_qubits_parallel": "log10_qubits", "log10_qubit_seconds": "log10_qubit_seconds", "log10_required_cycle_s": "log10_required_cycle_s"}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e5e4e0", "#fcfcfb"
SERIES = {"C_window, D1_passive": "#2a78d6", "C_window, D1_active": "#eb6834", "B_window, D2_select_swap": "#1baf7a"}
RAMP = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
HARDWARE_LABELS = {"superconducting_current": "Superconducting, plan current", "superconducting_optimistic": "Superconducting, plan optimistic", "superconducting_willow": "Willow, measured", "trapped_ion_helios": "Helios, measured"}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.titlesize": 8.5, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def work(scenario, log2_n, d):
    """N d for one query, N^2 d for all rows, as a float."""
    return 2.0 ** (log2_n * (1 if scenario == "S2" else 2)) * d


def classical_table():
    """log10 seconds of the GPU baseline per scenario, dtype, d and log2 N: measured, held below the range, or a_anchor above it."""
    measured = pd.read_csv(RESULTS / "classical_baseline.csv")
    measured = measured[measured.status == "ok"]
    fits = pd.read_csv(RESULTS / "classical_baseline_fit.csv")
    rows = []
    for fit in fits[fits.fastest_at_N_max].itertuples():
        same = measured[(measured.scenario == fit.scenario) & (measured["dtype"] == fit.dtype) & (measured.d == fit.d) & (measured.backend == fit.backend)]
        times = same.groupby("log2_N").median_s.median()
        for log2_n in LOG2_N:
            if log2_n in times.index:
                seconds, source = times[log2_n], "measured"
            elif log2_n < times.index.min():
                seconds, source = times.iloc[0], "held_below_range"
            else:
                seconds, source = fit.a_anchor_s * work(fit.scenario, log2_n, fit.d), "extrapolated"
            rows.append({"classical_scenario": fit.scenario, "dtype": fit.dtype, "d": fit.d, "log2_N": log2_n, "log10_t_gpu": math.log10(seconds), "classical_source": source})
    return pd.DataFrame(rows)


def moving_average_table():
    """log10 seconds of the running mean per scenario, d and log2 N, on the faster device. S1 scales as N d above its range."""
    timing = pd.read_csv(RESULTS / "crossover_moving_average.csv")
    rows = []
    for (scenario, device, d), group in timing.groupby(["scenario", "device", "d"]):
        times = group.set_index("log2_N").median_s
        for log2_n in LOG2_N:
            if scenario == "S2":
                seconds = times.iloc[0]
            elif log2_n < times.index.min():
                seconds = times.iloc[0]
            elif log2_n <= times.index.max():
                seconds = 10 ** np.interp(log2_n, times.index, np.log10(times))  # sizes are measured every second power
            else:
                seconds = times.iloc[-1] * 2.0 ** (log2_n - times.index.max())  # N d at fixed d
            rows.append({"scenario": scenario, "d": d, "log2_N": log2_n, "seconds": seconds})
    fastest = pd.DataFrame(rows).groupby(["scenario", "d", "log2_N"]).seconds.min().reset_index()
    fastest["log10_t_mean"] = np.log10(fastest.seconds)
    return fastest.drop(columns="seconds")


def mean_distance_table():
    """Distance of the paper-temperature output from the mean per condition and N, with the largest measured N kept for larger N."""
    frame = pd.read_csv(RESULTS / "crossover_paper_to_mean.csv").melt(["data", "d", "scale", "spread", "alpha0_kind", "N"], ["S2", "S1"], "scenario", "distance")
    return frame.sort_values("N")


def parallel_log10_s(frame, processors_per_logical_qubit, seconds_per_operation):
    """Work shared over processors in proportion to the logical qubits, then joined in a tree (Jaques and Rattew Section 4.3)."""
    settings = SETTINGS["parallel_classical"]
    rows_factor = np.where(frame.scenario == "S2", 0.0, frame.log2_N.to_numpy(float))
    log2_work = math.log2(settings["operations_per_element"]) + rows_factor + frame.log2_N.to_numpy(float) + np.log2(frame.d.to_numpy(float))
    log2_processors = np.log2(np.maximum(processors_per_logical_qubit * frame.active_logical_qubits.to_numpy(float), 1.0))
    return np.log10((2.0 ** (log2_work - log2_processors) + log2_processors) * seconds_per_operation)


def with_classical(frame, classical):
    """Attach the GPU time. GPT-2 compares against the causal mask and random data against the full matrix (D-16)."""
    frame = frame.copy()
    frame["classical_scenario"] = np.where(frame.scenario == "S2", "S2", np.where(frame.data == "gpt2", "S1_causal", "S1_full"))
    frame["dtype"] = frame.epsilon.map(DTYPE_BY_EPSILON)
    return frame.merge(classical, on=["classical_scenario", "dtype", "d", "log2_N"], how="left", validate="m:1")


def with_moving_average(frame, means, distances):
    """The faster of the GPU and the mean wherever the mean is within epsilon of the paper-temperature output (D-18)."""
    frame = frame.merge(means, on=["scenario", "d", "log2_N"], how="left", validate="m:1").sort_values("N")
    by = ["data", "d", "scale", "spread", "alpha0_kind", "scenario"]
    floats = {"scale": float, "spread": float}
    aligned = pd.merge_asof(frame[by + ["N"]].astype(floats).reset_index(), distances.astype(floats), on="N", by=by).set_index("index")
    valid = (frame["mode"] == "T_paper") & (aligned.distance.reindex(frame.index) <= frame.epsilon)
    frame["mean_within_epsilon"] = valid
    frame["log10_t_moving_average"] = np.where(valid, np.minimum(frame.log10_t_mean, frame.log10_t_gpu), np.where(frame["mode"] == "T_paper", frame.log10_t_gpu, np.nan))
    return frame.drop(columns="log10_t_mean")


def add_quantum_columns(frame):
    settings = SETTINGS["parallel_classical"]
    cycles = frame.log10_depth + np.log10(frame.d_data_parallel)
    volume = np.log10(np.ceil(1.5 * frame.active_logical_qubits)) + cycles
    budget = math.log10(ASSUMPTIONS["qec"]["target_failure_probability"] / 2)
    frame["log10_required_cycle_s"] = frame.log10_t_gpu - cycles
    frame["within_p_L_floor"] = volume + math.log10(SETTINGS["p_L_floor"]) <= budget
    frame["log10_qubit_seconds"] = frame.log10_physical_qubits_parallel + frame.log10_time_s_parallel
    active = frame.access == "D1_active"
    for name in ("best_for_classical", "best_for_quantum"):
        frame[f"log10_t_parallel_{name}"] = np.where(active, parallel_log10_s(frame, **settings[name]), np.nan)
    return frame


def crossing(log2_n, gap, exact, points=SETTINGS["extrapolation_points"]):
    """The category and log2 N* from the gap in log10 seconds, T_q over T_cl, on a grid of log2 N.

    A win that rests on a lower bound of T_q does not count as a crossing. Above the grid, N* is a line through the last
    points and is not a prediction of anything measured.
    """
    won = gap <= 0
    if won.any():
        first = int(won.argmax())
        star = log2_n[first]
        if first and np.isfinite(gap[first - 1]):
            star = log2_n[first - 1] + (log2_n[first] - log2_n[first - 1]) * gap[first - 1] / (gap[first - 1] - gap[first])
        return ("within_range" if exact[first] else "within_range_bound_only"), float(star)
    if len(gap) < points:
        return "too_few_sizes", math.nan
    if not np.isfinite(gap[-points:]).all():
        return "no_code_distance", math.nan
    slope, intercept = np.polyfit(log2_n[-points:], gap[-points:], 1)
    return ("beyond_range", float(-intercept / slope)) if slope < -1e-9 else ("diverging", math.nan)


def lower_bound(top_quantum, classical_grid, s1_from_log2_n=None):
    """The size where the GPU reaches T_q at the largest measured N, in which no extrapolated quantum cost enters.

    If the cost per row does not fall with N, N* is at least this. S1 keeps its factor N, which is its definition (D-06).
    """
    log2_n, classical = classical_grid
    growth = 0.0 if s1_from_log2_n is None else (log2_n - s1_from_log2_n) * math.log10(2)
    return crossing(log2_n, top_quantum + growth - classical, np.ones(len(classical), bool), points=2)[1]


def summarize(curves, classical, comparators=COMPARATORS):
    """One row per condition and comparator: the crossing, the gap at fixed sizes, and what would have to hold there."""
    grids = {key: (group.log2_N.to_numpy(float), group.log10_t_gpu.to_numpy()) for key, group in classical.sort_values("log2_N").groupby(["classical_scenario", "dtype", "d"])}
    rows = []
    for keys, group in curves.sort_values("log2_N").groupby(CONDITION, sort=False, observed=True):
        log2_n, quantum = group.log2_N.to_numpy(float), group.log10_time_s_parallel.to_numpy()
        exact = (group.status == "ok").to_numpy()
        within_floor = log2_n[group.within_p_L_floor.to_numpy()]
        is_measured = (group.source == "measured").to_numpy()
        measured = quantum[is_measured]
        grid = grids[(group.classical_scenario.iloc[0], group["dtype"].iloc[0], group.d.iloc[0])]
        s1_from = log2_n[is_measured][-1] if keys[CONDITION.index("scenario")] == "S1" and is_measured.any() else None
        base = dict(zip(CONDITION, keys)) | {
            "log2_N_max_within_p_L_floor": within_floor.max() if within_floor.size else math.nan,
            "log2_N_star_lower": lower_bound(measured[-1], grid, s1_from) if measured.size and np.isfinite(measured[-1]) else math.nan,
        }
        facts = {label: group[column].to_numpy() for column, label in FIXED_SIZE_FACTS.items()}
        for name, column in comparators.items():
            classical = group[column].to_numpy()
            if np.isnan(classical).all():
                continue
            gap = quantum - classical
            category, star = crossing(log2_n, gap, exact)
            row = base | {"comparator": name, "category": category, "log2_N_star": star}
            for size in SETTINGS["fixed_sizes_log2"]:
                at = log2_n == size
                row[f"log10_gap_N{size}"] = gap[at][0] if at.any() else math.nan
                row |= {f"{label}_N{size}": values[at][0] if at.any() else math.nan for label, values in facts.items()}
            rows.append(row)
    return pd.DataFrame(rows)


def focus_rows(logical):
    """The rows of the sensitivity maps: real input scales, the plan's T_classical, one sample, one query, unless a map varies them."""
    mask = logical.alpha0_kind.isin(["frobenius_direct", "row"]) & (logical["mode"] == "T_classical") & (logical.status == "ok")
    pairs = [tuple(pair) for pair in SETTINGS["focus_routes"]]
    return logical[mask & pd.Series(list(zip(logical.route, logical.access)), index=logical.index).isin(pairs)]


def sensitivity(logical, classical, scheme, name, query, entries):
    """N* of the focus routes over a selection of logical rows and a set of hardware entries."""
    rows = focus_rows(logical).query(query)
    frames = [physical.physical_table(rows, label, entry, scheme) for label, entry in entries.items()]
    curves = add_quantum_columns(with_classical(pd.concat(frames, ignore_index=True), classical))
    table = summarize(curves, classical, {"gpu": "log10_t_gpu"})
    table.to_csv(RESULTS / f"crossover_{name}.csv", index=False, float_format="%.6g")
    return table


def cell_text(row):
    beyond = f"{row.log2_N_star:.0f}*" if row.log2_N_star <= 300 else ">300*"
    star = {"within_range": f"{row.log2_N_star:.0f}", "within_range_bound_only": f"{row.log2_N_star:.0f}?", "beyond_range": beyond, "diverging": "none", "no_code_distance": "no d", "too_few_sizes": "few N"}[row.category]
    return f">={row.log2_N_star_lower:.0f}\n{star}"


def readable_ink(position):
    red, green, blue, _ = RAMP(position)
    return "white" if 0.2126 * red**2.2 + 0.7152 * green**2.2 + 0.0722 * blue**2.2 < 0.18 else INK


def draw_map(axis, table, x, y, x_order, y_order, limits=(30, 62), x_labels=None):
    """Cells coloured by the lower bound on log2 N*. The text gives the numbers, so that colour alone never carries them."""
    table = table.set_index([y, x])
    values = np.full((len(y_order), len(x_order)), np.nan)
    for (i, row_key), (j, column_key) in itertools.product(enumerate(y_order), enumerate(x_order)):
        if (row_key, column_key) not in table.index:
            continue
        row = table.loc[(row_key, column_key)]
        values[i, j] = np.clip(row.log2_N_star_lower, *limits)
        axis.text(j, i, cell_text(row), ha="center", va="center", fontsize=6.8, linespacing=1.05, color=readable_ink((values[i, j] - limits[0]) / (limits[1] - limits[0])))
    axis.imshow(values, cmap=RAMP, vmin=limits[0], vmax=limits[1], aspect="auto")
    axis.set_xticks(range(len(x_order)), x_labels or [str(label) for label in x_order])
    axis.set_yticks(range(len(y_order)), [str(label) for label in y_order])
    axis.tick_params(length=0)
    axis.set_xticks(np.arange(-0.5, len(x_order)), minor=True)
    axis.set_yticks(np.arange(-0.5, len(y_order)), minor=True)
    axis.grid(which="minor", color=SURFACE, linewidth=2)
    axis.tick_params(which="minor", length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)


MAP_NOTE = (
    "Top line: lower bound on log2 N*, from T_q at the largest measured N. It sets the colour, darker is larger.\n"
    "Bottom line: log2 N*. Star: outside the grid N <= 2^30, on a line through 2^20 to 2^30, not measured. none: that line never crosses."
)


def save(figure, name, note=MAP_NOTE):
    figure.get_layout_engine().set(rect=(0, 0.3 / figure.get_figheight(), 1, 1 - 0.3 / figure.get_figheight()))
    figure.text(0.01, 0.01, note, fontsize=7, color=MUTED, ha="left", va="bottom")
    figure.savefig(RESULTS / name, dpi=200)
    plt.close(figure)


def plot_curves(curves):
    focus = SETTINGS["focus"]
    frame = curves[(curves.data == focus["data"]) & (curves["mode"] == focus["mode"]) & (curves.readout == focus["readout"]) & (curves.epsilon == focus["epsilon"])]
    figure, axes = plt.subplots(2, 4, figsize=(11, 5.6), sharex=True, sharey="row", layout="constrained")
    for row, scenario in enumerate(("S2", "S1")):
        for column, (hardware, label) in enumerate(HARDWARE_LABELS.items()):
            axis = axes[row, column]
            subset = frame[(frame.scenario == scenario) & (frame.hardware == hardware)]
            classical = subset.drop_duplicates("log2_N").sort_values("log2_N")
            draw_line(axis, classical.log2_N, classical.log10_t_gpu, classical.classical_source != "extrapolated", INK, np.ones(len(classical), bool))
            for name, color in SERIES.items():
                route, access = name.split(", ")
                line = subset[(subset.route == route) & (subset.access == access) & subset.alpha0_kind.isin(["row", "frobenius_direct"])].sort_values("log2_N")
                draw_line(axis, line.log2_N, line.log10_time_s_parallel, line.source == "measured", color, line.status == "ok")
            axis.grid(color=GRID, linewidth=0.6)
            axis.set_title(f"{scenario}, {label}", loc="left")
            axis.set_xticks(range(4, 31, 6))
            if row:
                axis.set_xlabel("log2 N")
            if not column:
                axis.set_ylabel("log10 seconds")
    handles = [lines.Line2D([], [], color=INK, label="GPU baseline")] + [lines.Line2D([], [], color=color, label=name) for name, color in SERIES.items()]
    handles += [lines.Line2D([], [], color=MUTED, label="measured"), lines.Line2D([], [], color=MUTED, ls="--", label="extrapolated"), lines.Line2D([], [], color=MUTED, marker="o", mfc=SURFACE, ls="", label="lower bound, no factory")]
    figure.legend(handles=handles, loc="outside lower center", ncols=7, frameon=False)
    figure.savefig(RESULTS / "crossover_curves.png", dpi=200)
    plt.close(figure)


def draw_line(axis, x, y, measured, color, exact):
    x, y, measured, exact = map(np.asarray, (x, y, measured, exact))
    finite = np.isfinite(y)
    x, y, measured, exact = x[finite], y[finite], measured[finite], exact[finite]
    if not x.size:
        return
    last = int(np.flatnonzero(measured)[-1]) if measured.any() else 0
    axis.plot(x[: last + 1], y[: last + 1], color=color, lw=1.5)
    axis.plot(x[last:], y[last:], color=color, lw=1.5, ls="--")
    axis.plot(x[~exact], y[~exact], "o", color=color, mfc=SURFACE, ms=3.2, mew=0.9)


def plot_paper_temperature(curves):
    focus = SETTINGS["focus"]
    frame = curves[(curves.data == "gpt2") & (curves["mode"] == "T_paper") & (curves.readout == focus["readout"]) & (curves.epsilon == focus["epsilon"]) & (curves.access == "D1_passive") & (curves.alpha0_kind == "frobenius_direct")]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True, layout="constrained")
    for axis, scenario in zip(axes, ("S2", "S1")):
        subset = frame[(frame.scenario == scenario) & (frame.hardware == "superconducting_current")]
        for route, color in (("A2", "#2a78d6"), ("A1", "#eb6834")):
            line = subset[subset.route == route].sort_values("log2_N")
            draw_line(axis, line.log2_N, line.log10_time_s_parallel, line.source == "measured", color, line.status == "ok")
        reference = subset.drop_duplicates("log2_N").sort_values("log2_N")
        draw_line(axis, reference.log2_N, reference.log10_t_gpu, reference.classical_source != "extrapolated", INK, np.ones(len(reference), bool))
        means = reference[reference.mean_within_epsilon]
        axis.plot(means.log2_N, means.log10_t_moving_average, color="#1baf7a", lw=1.5, marker="o", ms=2.5)
        axis.grid(color=GRID, linewidth=0.6)
        axis.set_ylim(top=12)
        axis.set_title(f"{scenario}, T_paper, D1_passive, R3, p = 1e-3, 1 µs", loc="left")
        axis.set_xlabel("log2 N")
    axes[0].set_ylabel("log10 seconds")
    handles = [lines.Line2D([], [], color=color, label=label) for label, color in (("A2, one row", "#2a78d6"), ("A1, paper's main route", "#eb6834"), ("GPU baseline", INK), ("faster of GPU and running mean, where the mean is within epsilon", "#1baf7a"))]
    handles += [lines.Line2D([], [], color=MUTED, ls="--", label="extrapolated")]
    figure.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False)
    figure.savefig(RESULTS / "crossover_paper_temperature.png", dpi=200)
    plt.close(figure)


ROUTE_ORDER = ["C_window, D1_passive", "C, D1_passive", "B_window, D1_passive", "A1, D1_passive", "C_window, D1_active", "C, D1_active", "B_window, D1_active", "B_window, D2_select_swap", "B_window, D2_qrom", "A1, D2_select_swap"]
READOUT_ORDER = ["R3", "R1", "R2_linf", "R2_l2"]


def plot_route_readout(summary):
    focus = SETTINGS["focus"]
    frame = summary[(summary.comparator == "gpu") & (summary.data == focus["data"]) & (summary["mode"] == focus["mode"]) & (summary.epsilon == focus["epsilon"]) & summary.alpha0_kind.isin(["frobenius_direct", "row"])].copy()
    frame["pair"] = frame.route + ", " + frame.access
    figure, axes = plt.subplots(2, 2, figsize=(9.5, 6.4), sharex=True, sharey=True, layout="constrained")
    for (i, hardware), (j, scenario) in itertools.product(enumerate(["superconducting_current", "superconducting_optimistic"]), enumerate(["S2", "S1"])):
        subset = frame[(frame.hardware == hardware) & (frame.scenario == scenario)]
        draw_map(axes[i, j], subset, "readout", "pair", READOUT_ORDER, ROUTE_ORDER)
        axes[i, j].set_title(f"{scenario}, {HARDWARE_LABELS[hardware]}", loc="left")
    save(figure, "crossover_route_readout.png")


def plot_grid_map(table, x, y, x_order, y_order, name, figsize=(10, 3.6), x_label="", y_label="", x_labels=None):
    pairs = list(SERIES)
    figure, axes = plt.subplots(1, len(pairs), figsize=figsize, sharey=True, layout="constrained")
    frame = table.assign(pair=table.route + ", " + table.access)
    for axis, pair in zip(np.atleast_1d(axes), pairs):
        draw_map(axis, frame[frame.pair == pair], x, y, x_order, y_order, x_labels=x_labels)
        axis.set_title(pair, loc="left")
        axis.set_xlabel(x_label)
    np.atleast_1d(axes)[0].set_ylabel(y_label)
    save(figure, name)


def decomposition(logical, curves, fits):
    """Why the focus row loses: the queries against N d, and the time per query against the GPU's time per element."""
    focus = SETTINGS["focus"]
    select = lambda frame: frame[(frame.data == focus["data"]) & (frame["mode"] == focus["mode"]) & (frame.readout == focus["readout"]) & (frame.epsilon == focus["epsilon"]) & (frame.scenario == "S2") & (frame.route == "C_window") & (frame.access == "D1_passive") & (frame.alpha0_kind == "row")]
    anchor = fits[fits.fastest_at_N_max & (fits.scenario == "S2") & (fits["dtype"] == DTYPE_BY_EPSILON[focus["epsilon"]]) & (fits.d == 64)].a_anchor_s.iloc[0]
    times = select(curves)
    times = times[times.hardware == "superconducting_current"].set_index("N").log10_time_s_parallel
    rows = []
    for row in select(logical).sort_values("N").itertuples():
        rows.append({"log2_N": row.log2_N, "source": row.source, "log10_oracle_uses": row.log10_oracle_uses, "log10_Nd": math.log10(row.N * 64), "log10_depth_per_use": row.log10_depth - row.log10_oracle_uses, "log10_s_per_use": times[row.N] - row.log10_oracle_uses, "log10_gpu_s_per_element": math.log10(anchor)})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "crossover_decomposition.csv", index=False, float_format="%.6g")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.3g}"))


def report(curves, summary):
    """The numbers of docs/report.md, in one place."""
    gpu = summary[summary.comparator == "gpu"]
    print("category counts by mode and hardware, GPU comparator")
    print(gpu.groupby(["mode", "hardware", "category"]).size().unstack(fill_value=0).to_string())
    real = gpu[(gpu["mode"] == "T_classical") & gpu.alpha0_kind.isin(["frobenius_direct", "row"])]
    print("T_classical wins inside the grid, by route, access, readout, scenario")
    print(real[real.category.isin(["within_range", "within_range_bound_only"])].groupby(["category", "route", "access", "scenario", "readout"]).size().to_string())
    print("smallest gap in log10 at each fixed size, T_classical, real input scales")
    print(real.groupby("data")[[f"log10_gap_N{size}" for size in SETTINGS["fixed_sizes_log2"]]].min().to_string(float_format=lambda value: f"{value:.3g}"))
    print("lower bound on log2 N*, T_classical, real input scales")
    print(real.groupby(["data", "hardware"]).log2_N_star_lower.describe()[["count", "min", "50%", "max"]].to_string(float_format=lambda value: f"{value:.3g}"))
    print("the smallest lower bounds"); print(real.sort_values("log2_N_star_lower").head(8)[["data", "d", "spread", "route", "access", "epsilon", "scenario", "readout", "hardware", "category", "log2_N_star_lower", "log2_N_star"]].to_string(index=False, float_format=lambda value: f"{value:.3g}"))
    print("wins inside the grid, any mode and comparator"); print(summary[summary.category.str.startswith("within")].to_string(index=False, float_format=lambda value: f"{value:.3g}", max_cols=20))
    columns = ["route", "access", "alpha0_kind", "category", "log2_N_star_lower", "log2_N_star", "log10_gap_N10", "log10_gap_N20", "log10_gap_N30", "log10_required_cycle_s_N10", "log10_required_cycle_s_N20", "log10_required_cycle_s_N30", "log2_N_max_within_p_L_floor"]
    focus = (gpu.data == "gpt2") & (gpu.epsilon == 0.01) & (gpu.readout == "R3") & (gpu.scenario == "S2")
    print(gpu[focus & (gpu["mode"] == "T_classical") & (gpu.hardware == "superconducting_current") & gpu.alpha0_kind.isin(["frobenius_direct", "row"])].sort_values("log10_gap_N20")[columns].to_string(index=False, float_format=lambda value: f"{value:.3g}"))
    for name, kinds in (("gpu", ["frobenius_direct"]), ("moving_average", ["frobenius_direct"])):
        selected = summary[(summary.comparator == name) & (summary.data == "gpt2") & (summary["mode"] == "T_paper") & (summary.epsilon == 0.01) & (summary.readout == "R3") & (summary.hardware == "superconducting_current") & summary.alpha0_kind.isin(kinds) & (summary.access == "D1_passive")]
        print("T_paper against", name)
        print(selected[["route", "scenario", "category", "log2_N_star", "log10_gap_N10", "log10_gap_N20", "log10_gap_N30"]].sort_values(["scenario", "log10_gap_N20"]).to_string(index=False, float_format=lambda value: f"{value:.3g}"))
    active = summary[summary.comparator.str.startswith("parallel") & (summary.data == "gpt2") & (summary.epsilon == 0.01) & (summary.readout == "R3") & (summary["mode"] == "T_classical") & (summary.route == "C_window") & (summary.hardware == "superconducting_current")]
    gpt2 = gpu[(gpu.data == "gpt2") & gpu.alpha0_kind.isin(["frobenius_direct", "row"])]
    print("rows that fit the p_L floor at some N, by mode and route"); print(gpt2[gpt2.log2_N_max_within_p_L_floor.notna()].groupby(["mode", "route", "hardware"]).log2_N_max_within_p_L_floor.agg(["size", "min", "max"]).to_string(float_format=lambda value: f"{value:.3g}"))
    print("D1_active against parallel classical")
    print(active[["scenario", "comparator", "category", "log2_N_star", "log10_gap_N10", "log10_gap_N20", "log10_gap_N30"]].to_string(index=False, float_format=lambda value: f"{value:.3g}"))


def best_table(summary):
    """The plan's table over S, D, R and hardware for GPT-2: in each cell, the route with the smallest bound on N*."""
    frame = summary[(summary.comparator == "gpu") & (summary.data == "gpt2") & summary.alpha0_kind.isin(["frobenius_direct", "row"])]
    cell = ["mode", "epsilon", "scenario", "access", "readout", "hardware"]
    best = frame.sort_values("log2_N_star_lower", na_position="last").drop_duplicates(cell).sort_values(cell)
    best.to_csv(RESULTS / "crossover_best.csv", index=False, float_format="%.6g")
    return best


def main():
    classical = classical_table()
    table = pd.read_csv(RESULTS / "qec_physical_resources.csv.gz", low_memory=False)
    print("physical rows", len(table), flush=True)
    frame = add_quantum_columns(with_moving_average(with_classical(table, classical), moving_average_table(), mean_distance_table()))
    keep = CONDITION + ["N", "log2_N", "classical_scenario", "dtype", "classical_source", "mean_within_epsilon", "within_p_L_floor", "log10_required_cycle_s", "log10_qubit_seconds"] + list(COMPARATORS.values()) + FACT_COLUMNS
    frame = frame[keep]
    frame.to_csv(RESULTS / "crossover_curves.csv.gz", index=False, float_format="%.6g")
    summary = summarize(frame, classical)
    summary.to_csv(RESULTS / "crossover_summary.csv.gz", index=False, float_format="%.6g")
    best_table(summary)
    report(frame, summary)

    scheme = physical.scheme_from_fit()
    logical = pd.read_csv(RESULTS / "logical_resources.csv", low_memory=False)
    decomposition(logical, frame, pd.read_csv(RESULTS / "classical_baseline_fit.csv"))
    focus = SETTINGS["focus"]
    base = "scenario == 'S2' and readout == 'R3'"
    hardware = {f"{p:g}|{cycle:g}": {"p": p, "cycle_s": cycle} for p, cycle in itertools.product(SETTINGS["hardware_grid"]["p"], SETTINGS["hardware_grid"]["cycle_s"])}
    grid = sensitivity(logical, classical, scheme, "hardware_grid", f"data == 'gpt2' and epsilon == {focus['epsilon']} and {base}", hardware)
    grid[["p", "cycle"]] = grid.hardware.str.split("|", expand=True).astype(float)
    plot_grid_map(grid, "cycle", "p", SETTINGS["hardware_grid"]["cycle_s"], SETTINGS["hardware_grid"]["p"], "crossover_hardware_map.png", figsize=(11, 4.2), x_label="code cycle, s", y_label="physical error p", x_labels=[f"1e{round(math.log10(value))}" for value in SETTINGS["hardware_grid"]["cycle_s"]])

    current = {"superconducting_current": physical.HARDWARE["superconducting_current"]}
    norm = sensitivity(logical, classical, scheme, "norm_map", f"((data == 'random' and d == 64) or data == 'gpt2') and epsilon == {focus['epsilon']} and {base}", current)
    norm["input"] = np.where(norm.data == "gpt2", "GPT-2", "spread " + norm.spread.astype(str))
    norm["entry"] = np.where(norm.data == "gpt2", 1.0, norm.scale)
    plot_grid_map(norm, "entry", "input", [0.5, 1.0, 2.0, 4.0], ["GPT-2", "spread 0.0", "spread 1.0"], "crossover_norm_map.png", figsize=(10, 3.0), x_label="entry scale of Q and K", y_label="input")

    size = sensitivity(logical, classical, scheme, "epsilon_d_map", f"data == 'random' and scale == 1 and spread == 0 and {base}", current)
    plot_grid_map(size, "d", "epsilon", [8, 16, 64], [0.1, 0.01, 0.001], "crossover_epsilon_d_map.png", figsize=(10, 3.0), x_label="head dimension d", y_label="epsilon")
    for name, map_table in (("hardware", grid), ("norm", norm), ("epsilon_d", size)):
        print(name, "categories", map_table.groupby(["route", "access", "category"]).size().to_dict())

    plot_curves(frame)
    plot_route_readout(summary)
    plot_paper_temperature(frame)


if __name__ == "__main__":
    main()
