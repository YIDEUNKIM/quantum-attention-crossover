"""Phase 5: the classical comparator of the paper's temperature, a running mean of V (D-18).

"timing" measures the mean on the GPU and on one CPU thread, in double precision so that rounding cannot limit the error.
S2 adds one row to a stored sum, and S1 takes a cumulative sum over the rows. "validity" measures how far the
paper-temperature output is from that mean on the instances of L1, because the comparator only counts within epsilon.
"""
import argparse
import itertools
import statistics
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/emulator")]
from classical_baseline import ASSUMPTIONS, CONFIG, measure  # noqa: E402
from data import alpha_scales, capture_gpt2, gpt2_instance, random_instance  # noqa: E402

EMULATOR = ASSUMPTIONS["emulator"]
SIZES = range(7, ASSUMPTIONS["classical_baseline"]["extension"]["S1_log2"][1] + 1, 2)


def s2_step(d, device):
    total, new, count = torch.zeros(d, dtype=torch.float64, device=device), torch.randn(d, dtype=torch.float64, device=device), [0]

    def step():
        count[0] += 1
        return total.add_(new) / count[0]

    return step


def s1_step(n, d, device):
    values = torch.randn(n, d, dtype=torch.float64, device=device)
    counts = torch.arange(1, n + 1, dtype=torch.float64, device=device)[:, None]
    return lambda: values.cumsum(0) / counts


def timing():
    torch.set_num_threads(1)
    rows = []
    for device, d in itertools.product(("cuda", "cpu"), EMULATOR["d"]):
        cases = [("S2", 0, s2_step(d, device))] + [("S1", size, None) for size in SIZES]
        for scenario, log2_n, step in cases:
            with torch.inference_mode():
                samples, calls, _ = measure(step or s1_step(2**log2_n, d, device))
            q1, median, q3 = statistics.quantiles(samples, n=4)
            rows.append({"scenario": scenario, "device": device, "d": d, "log2_N": log2_n, "median_s": median, "q1_s": q1, "q3_s": q3, "calls_per_sample": calls, "samples": len(samples)})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results/crossover_moving_average.csv", index=False)


def unit_rows(matrix):
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def distances(instance, alpha0, causal):
    """Per row, the distance from the paper-temperature output to the mean of the rows that this row sees."""
    scores, values = instance["Q"] @ instance["K"].T / alpha0, instance["V"]
    if causal:
        scores[np.triu_indices_from(scores, 1)] = -np.inf
    means = np.cumsum(values, axis=0) if causal else np.broadcast_to(values.sum(axis=0), values.shape)
    return np.linalg.norm(unit_rows(softmax(scores, axis=1) @ values) - unit_rows(means), axis=1)


def validity():
    gpt2, random_grid, rows = EMULATOR["gpt2"], EMULATOR["random"], []

    def record(instance, condition, causal):
        for kind, alpha0 in alpha_scales(instance)[0].items():
            per_row = distances(instance, alpha0, causal)
            rows.append(condition | {"alpha0_kind": kind, "S2": per_row[-1], "S1": per_row.max()})

    with tempfile.TemporaryDirectory() as directory:
        for subject in gpt2["subjects"]:
            capture_gpt2(gpt2, subject, directory)
        for subject, layer, head, n in itertools.product(gpt2["subjects"], gpt2["layers"], range(gpt2["heads"]), gpt2["N"]):
            record(gpt2_instance(directory, subject, layer, head, n), {"data": "gpt2", "d": gpt2["d_head"], "scale": -1, "spread": -1, "N": n}, True)
    for n, d, scale, spread, seed in itertools.product(EMULATOR["N"], EMULATOR["d"], random_grid["entry_scale"], random_grid["row_norm_spread"], range(random_grid["seeds"])):
        record(random_instance(n, d, scale, spread, seed), {"data": "random", "d": d, "scale": scale, "spread": spread, "N": n}, False)
    table = pd.DataFrame(rows).groupby(["data", "d", "scale", "spread", "alpha0_kind", "N"])[["S2", "S1"]].max().reset_index()
    table.to_csv(ROOT / "results/crossover_paper_to_mean.csv", index=False)
    print(table.groupby(["data", "alpha0_kind", "N"])[["S2", "S1"]].max().to_string(float_format=lambda value: f"{value:.3g}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["timing", "validity"])
    {"timing": timing, "validity": validity}[parser.parse_args().task]()
