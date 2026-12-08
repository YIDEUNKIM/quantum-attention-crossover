"""Phase 1: GPU attention baseline. Run with CUDA_VISIBLE_DEVICES set to one physical GPU index.

Times torch scaled_dot_product_attention for prefill (S1, without and with a causal mask) and decode (S2, one query
against a preallocated KV cache). Every backend PyTorch accepts is measured, because FlashAttention has no FP32 kernel
and the automatic choice is not always the fastest. Q, K and V are given, so their projections are not timed.
Fits T = a N^2 d + b (S1) and T = a N d + b (S2) on the plan's sizes. --extend appends larger sizes, because the plan's
range does not reach the large-N regime. Values beyond N_max_measured in the fit table are extrapolations, and
a_anchor_s, not a_s, is the coefficient for them (docs/decisions.md D-16). --accuracy records the error of each kernel.
"""
import argparse
import csv
import itertools
import json
import math
import os
import random
import statistics
import subprocess
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
ASSUMPTIONS = yaml.safe_load((ROOT / "configs/assumptions.yaml").read_text())
CONFIG = ASSUMPTIONS["classical_baseline"]
DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}
FIELDS = (
    "pass scenario dtype d backend log2_N N status estimated_GiB peak_allocated_MiB calls_per_sample samples "
    "median_s q1_s q3_s min_s single_call_s clock_MHz temp_C power_W"
).split()
GROUP = ["scenario", "dtype", "d", "backend"]
KERNELS = [
    ("bfloat16", "FLASH_ATTENTION"),
    ("bfloat16", "CUDNN_ATTENTION"),
    ("bfloat16", "EFFICIENT_ATTENTION"),
    ("bfloat16", "MATH"),
    ("float32", "EFFICIENT_ATTENTION"),
    ("float32", "MATH"),
]


def decode(query, keys, values, new_key, new_value):
    """Append to a preallocated KV cache, which costs O(d), and attend from the last token."""
    keys[..., -1:, :] = new_key
    values[..., -1:, :] = new_value
    return F.scaled_dot_product_attention(query, keys, values)


def make_step(scenario, n, d, dtype):
    """Return a function that runs one attention call on random Q, K and V."""

    def tensor(rows):
        return torch.randn(1, 1, rows, d, dtype=dtype, device="cuda")

    keys, values = tensor(n), tensor(n)
    if scenario == "S2":
        query, new_key, new_value = tensor(1), tensor(1), tensor(1)
        return lambda: decode(query, keys, values, new_key, new_value)
    query, causal = tensor(n), scenario == "S1_causal"
    return lambda: F.scaled_dot_product_attention(query, keys, values, is_causal=causal)


def estimated_gib(scenario, backend, n, d, dtype):
    """Q, K, V and one output. The math backend needs more, with bytes per element taken from its measured peaks."""
    rows = 1 if scenario == "S2" else n
    size = (2 * rows + 2 * n) * d * torch.finfo(dtype).bits // 8
    if backend == "MATH":
        size += rows * n * (13 if scenario == "S1_causal" else 9) + n * d * (12 if dtype == torch.bfloat16 else 4)
    return size / 2**30


def timed_batch(step, calls):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(calls):
        step()
    torch.cuda.synchronize()
    return time.perf_counter() - start


def measure(step):
    """Return per-call samples in seconds, calls per sample, and the median latency of one synchronized call."""
    single, warmup_end = [], time.perf_counter() + CONFIG["warmup_s"]
    while len(single) < CONFIG["min_warmup_calls"] or time.perf_counter() < warmup_end:
        single.append(timed_batch(step, 1))
    calls = max(1, math.ceil(CONFIG["batch_s"] / single[-1]))
    samples, deadline = [], time.perf_counter() + CONFIG["max_condition_s"]
    while len(samples) < CONFIG["repeats"] and (
        len(samples) < CONFIG["min_repeats"] or time.perf_counter() < deadline
    ):
        samples.append(timed_batch(step, calls) / calls)
    return samples, calls, statistics.median(single)


def gpu_query(index, fields):
    query = ["nvidia-smi", f"--id={index}", f"--query-gpu={fields}", "--format=csv,noheader,nounits"]
    return [value.strip() for value in subprocess.run(query, capture_output=True, text=True).stdout.split(",")]


def run_condition(case, gpu_index):
    pass_index, scenario, dtype_name, d, backend, log2_n = case
    n, dtype = 2**log2_n, DTYPES[dtype_name]
    gib = estimated_gib(scenario, backend, n, d, dtype)
    row = dict.fromkeys(FIELDS, "") | {
        "pass": pass_index, "scenario": scenario, "dtype": dtype_name, "d": d, "backend": backend,
        "log2_N": log2_n, "N": n, "estimated_GiB": round(gib, 6),
    }  # fmt: skip
    if gib > ASSUMPTIONS["memory"]["max_statevector_gib"]:
        return row | {"status": "skipped_memory"}
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        with torch.inference_mode(), sdpa_kernel(getattr(SDPBackend, backend)):
            samples, calls, single = measure(make_step(scenario, n, d, dtype))
    except torch.cuda.OutOfMemoryError:
        return row | {"status": "oom"}
    except RuntimeError as error:
        for message, status in (("No available kernel", "no_kernel"), ("stride(2) overflows", "kernel_limit")):
            if message in str(error):
                return row | {"status": status}
        raise
    clock, temperature, power = gpu_query(gpu_index, "clocks.sm,temperature.gpu,power.draw")
    q1, _, q3 = statistics.quantiles(samples, n=4)
    return row | {
        "status": "ok", "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20, "calls_per_sample": calls,
        "samples": len(samples), "median_s": statistics.median(samples), "q1_s": q1, "q3_s": q3,
        "min_s": min(samples), "single_call_s": single, "clock_MHz": clock, "temp_C": temperature, "power_W": power,
    }  # fmt: skip


def write_meta(output, gpu_index):
    """Record versions, the assumptions used, and the backend PyTorch chooses by itself."""
    automatic = {}
    for scenario, dtype_name, d in itertools.product(CONFIG["scenarios"], CONFIG["dtypes"], CONFIG["d"]):
        query = torch.zeros(1, 1, 1 if scenario == "S2" else 128, d, dtype=DTYPES[dtype_name], device="cuda")
        other = torch.zeros(1, 1, 128, d, dtype=DTYPES[dtype_name], device="cuda")
        choice = torch._fused_sdp_choice(query, other, other, None, 0.0, scenario == "S1_causal")
        automatic[f"{scenario} {dtype_name} d={d}"] = SDPBackend(choice).name
    name, driver, power_limit, max_clock = gpu_query(gpu_index, "name,driver_version,power.limit,clocks.max.sm")
    start = time.perf_counter()
    torch.cuda.synchronize()
    meta = {
        "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": name, "driver": driver,
        "power_limit_W": power_limit, "max_clock_MHz": max_clock, "cpu_count": os.cpu_count(),
        "idle_synchronize_s": time.perf_counter() - start, "automatic_backend": automatic,
        "seed": ASSUMPTIONS["seed"], "classical_baseline": CONFIG,
    }  # fmt: skip
    (output / "classical_baseline_meta.json").write_text(json.dumps(meta, indent=2))


def sizes_log2(scenario, extend):
    extension = CONFIG["extension"]
    low, high = extension["S2_log2" if scenario == "S2" else "S1_log2"] if extend else CONFIG["N_log2"]
    return range(low, high + 1)


def run(output, extend, extra_d=False):
    gpu_index = int(os.environ["CUDA_VISIBLE_DEVICES"])
    torch.manual_seed(ASSUMPTIONS["seed"] + extend + 2 * extra_d)
    write_meta(output, gpu_index)
    conditions = itertools.product(
        range(CONFIG["passes"]), CONFIG["scenarios"], CONFIG["dtypes"], CONFIG["extra_d"] if extra_d else CONFIG["d"], CONFIG["backends"]
    )
    choices = (False, True) if extra_d else (extend,)
    cases = [(*case, log2_n) for case in conditions for choice in choices for log2_n in sizes_log2(case[1], choice)]
    random.Random(ASSUMPTIONS["seed"]).shuffle(cases)  # decouples size from thermal drift
    with open(output / "classical_baseline.csv", "a" if extend or extra_d else "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if not extend and not extra_d:
            writer.writeheader()
        for number, case in enumerate(cases, 1):
            row = run_condition(case, gpu_index)
            writer.writerow(row)
            file.flush()
            print(number, len(cases), case, row["status"], row["median_s"], row["clock_MHz"], flush=True)


def exact(query, keys, values, causal=False, rows=None):
    """Attention in double precision, for all rows or only the given rows of Q, so that large N stays cheap."""
    query, keys, values = (x.double().cpu() for x in (query, keys, values))
    rows = torch.arange(query.shape[-2]) if rows is None else rows
    scores = query[..., rows, :] @ keys.transpose(-2, -1) / math.sqrt(keys.shape[-1])
    if causal:
        scores = scores.masked_fill(torch.arange(keys.shape[-2]) > rows[:, None], -math.inf)
    return scores.softmax(-1) @ values


def relative_error(output, reference):
    """Largest relative error over the rows."""
    difference = (output.double().cpu() - reference).norm(dim=-1)
    return (difference / reference.norm(dim=-1)).max().item()


def write_accuracy(output):
    """Record each kernel's error against double precision, which limits the epsilon a dtype can serve as ground truth."""
    torch.manual_seed(ASSUMPTIONS["seed"])
    d, results = CONFIG["d"][0], []
    for scenario, (dtype_name, backend) in itertools.product(CONFIG["scenarios"], KERNELS):
        dtype = DTYPES[dtype_name]
        for log2_n in CONFIG["accuracy_log2"]["S2" if scenario == "S2" else "S1"]:
            n = 2**log2_n
            if estimated_gib(scenario, backend, n, d, dtype) > ASSUMPTIONS["memory"]["max_statevector_gib"]:
                continue
            total_rows = 1 if scenario == "S2" else n
            query, keys, values = (
                torch.randn(1, 1, rows, d, dtype=dtype, device="cuda") for rows in (total_rows, n, n)
            )
            causal = scenario == "S1_causal"
            with torch.inference_mode(), sdpa_kernel(getattr(SDPBackend, backend)):
                result = F.scaled_dot_product_attention(query, keys, values, is_causal=causal)
            sample = torch.linspace(0, total_rows - 1, min(CONFIG["accuracy_rows"], total_rows)).long()
            error = relative_error(result[..., sample.to(result.device), :], exact(query, keys, values, causal, sample))
            results.append(
                {
                    "scenario": scenario, "dtype": dtype_name, "backend": backend, "d": d, "log2_N": log2_n,
                    "max_row_relative_error": error, "error_over_eps": error / torch.finfo(dtype).eps,
                }
            )  # fmt: skip
            print(results[-1], flush=True)
            del query, keys, values, result
            torch.cuda.empty_cache()
    pd.DataFrame(results).to_csv(output / "classical_baseline_accuracy.csv", index=False)


def complexity(scenario, n, d):
    return n * d * (1 if scenario == "S2" else n)


def fit_line(x, t):
    """Least squares on relative error for t = a x + b, so that small sizes still constrain b."""
    design = np.column_stack((x, np.ones_like(x))) / t[:, None]
    return np.linalg.lstsq(design, np.ones_like(t), rcond=None)[0]


def fit_table(measured):
    """Return one row per scenario, dtype, d and backend, from the median over passes at each N.

    a_s and b_s are the plan's model on the plan's sizes. a_anchor_s scales the last measured point. Its error is
    tested by predicting the last point from the point two sizes earlier.
    """
    rows = []
    for (scenario, dtype, d, backend), group in measured.groupby(GROUP):
        sizes = group.groupby("N").median_s.agg(["median", "min", "max"]).sort_index()
        n, t = sizes.index.to_numpy(float), sizes["median"].to_numpy()
        x = complexity(scenario, n, d)
        in_plan = n <= 2.0 ** CONFIG["N_log2"][1]
        a, b = fit_line(x[in_plan], t[in_plan])
        rows.append(
            {
                "scenario": scenario, "dtype": dtype, "d": d, "backend": backend, "a_s": a, "b_s": b,
                "plan_fit_max_abs_rel_residual": np.abs((a * x[in_plan] + b) / t[in_plan] - 1).max(),
                "plan_fit_error_at_N_max": (a * x[-1] + b) / t[-1] - 1,
                "N_max_measured": int(n[-1]), "T_at_N_max_s": t[-1], "a_anchor_s": t[-1] / x[-1],
                "anchor_error_from_N_max_over_4": t[-3] / x[-3] * x[-1] / t[-1] - 1,
                "log_slope_top3": np.polyfit(np.log2(n[-3:]), np.log2(t[-3:]), 1)[0],
                "max_pass_ratio": (sizes["max"] / sizes["min"]).max(),
            }
        )  # fmt: skip
    table = pd.DataFrame(rows)
    largest = table.groupby(["scenario", "dtype", "d"]).N_max_measured.transform("max")
    reached = table[table.N_max_measured == largest]
    fastest = reached.groupby(["scenario", "dtype", "d"]).T_at_N_max_s.idxmin()
    table["fastest_at_N_max"] = table.index.isin(fastest)
    return table


def plot(measured, table, path):
    scenarios = CONFIG["scenarios"]
    figure, axes = plt.subplots(1, len(scenarios), figsize=(5 * len(scenarios), 4.5), sharex=True)
    colors = dict(zip(itertools.product(CONFIG["dtypes"], CONFIG["d"]), plt.get_cmap("tab10").colors))
    for axis, scenario in zip(axes, scenarios):
        for fit in table[(table.scenario == scenario) & table.fastest_at_N_max & table.d.isin(CONFIG["d"])].itertuples():
            color = colors[fit.dtype, fit.d]
            label = f"{fit.dtype}, d={fit.d}, {fit.backend}"
            selected = (measured[GROUP] == [scenario, fit.dtype, fit.d, fit.backend]).all(axis=1)
            points = measured[selected].groupby("N").median_s.median()
            axis.loglog(points.index, points, "o", color=color, ms=4, label=label)
            inside = np.array(points.index, float)
            beyond = 2.0 ** np.arange(np.log2(inside[-1]), CONFIG["plot_extrapolate_log2"] + 1)
            axis.loglog(inside, fit.a_s * complexity(scenario, inside, fit.d) + fit.b_s, "-", color=color, lw=0.8)
            axis.loglog(beyond, fit.a_anchor_s * complexity(scenario, beyond, fit.d), "--", color=color, lw=1)
        axis.axvline(2.0 ** CONFIG["N_log2"][1], color="gray", lw=0.8, ls=":")
        axis.set(title=f"{scenario}, fastest backend at N_max", xlabel="N", ylabel="seconds per call")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=7)
    figure.suptitle(
        "Markers: measured. Solid: plan's model fitted on N up to the dotted line. "
        "Dashed: extrapolated from the last measured point, not measured."
    )
    figure.tight_layout()
    figure.savefig(path, dpi=160)


def analyze(output):
    raw = pd.read_csv(output / "classical_baseline.csv")
    print(raw.groupby(["dtype", "backend", "status"]).size().to_string())
    measured = raw[raw.status == "ok"]
    table = fit_table(measured)
    table.to_csv(output / "classical_baseline_fit.csv", index=False)
    plot(measured, table, output / "classical_baseline.png")
    print(table.to_string(float_format=lambda value: f"{value:.4g}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--extend", action="store_true", help="append the sizes beyond the plan's range")
    parser.add_argument("--extra-d", action="store_true", help="append all sizes for the head dimensions of the L1 grid")
    parser.add_argument("--accuracy", action="store_true", help="only record the error of each kernel")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    arguments = parser.parse_args()
    if arguments.accuracy:
        write_accuracy(arguments.output)
    else:
        if not arguments.analyze_only:
            run(arguments.output, arguments.extend, arguments.extra_d)
        analyze(arguments.output)
