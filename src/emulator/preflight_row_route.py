"""Preflight for route C (docs/spec.md 5.4): per-row attention costs on real GPT-2 data.

Preliminary only, on the data of preflight_temperature.py. Route C is this project's construction (D-14), not a
published result, and no circuit has been run. Costs exclude constant factors, see docs/spec.md 6.5.
"""
import csv
import math

import numpy as np
import pandas as pd
from numpy.polynomial.chebyshev import chebval
from scipy.special import ive, softmax

from preflight_temperature import (
    D_HEAD,
    EPS,
    MAX_DEGREE,
    MODEL,
    N_HEADS,
    ROOT,
    SIZES,
    GPT2Model,
    capture_layer,
    load_tokens,
    norm,
    output_error,
)

PARITY_LCU_FACTOR = 2  # exp has both parities, and QSVT implements each one separately
PSI_USES = 2  # Theorem 1 uses the softmax state circuit and its inverse once each


def min_chebyshev_degree(y, half_t, p_ref, v):
    """Smallest degree of the Chebyshev series of exp(half_t y) / exp(half_t) that meets EPS on the output."""
    coefficients = 2 * ive(np.arange(MAX_DEGREE + 1), half_t)
    coefficients[0] /= 2
    for degree in range(1, MAX_DEGREE + 1):
        f = chebval(y, coefficients[: degree + 1])
        if output_error(f**2 / np.sum(f**2), p_ref, v) <= EPS:
            return degree, f
    raise RuntimeError(f"no Chebyshev degree up to {MAX_DEGREE} reaches {EPS}")


def head_row(qkv, head, size):
    j = size - 1
    q, k, v = (qkv[:, part, head, :] for part in range(3))
    x = k @ q[j] / math.sqrt(D_HEAD)
    p = softmax(x)
    g_norm = norm(p @ v)
    key_norm_max = np.linalg.norm(k, axis=1).max()
    t_row = norm(q[j]) * key_norm_max / math.sqrt(D_HEAD)
    degree, f = min_chebyshev_degree(x / t_row, t_row / 2, p, v)
    amp_soft = PARITY_LCU_FACTOR * math.sqrt(size) / norm(f)
    amp_out = np.linalg.norm(v, axis=1).max() / g_norm
    return {
        "N": size,
        "head": head,
        "B_row": float(np.abs(x).max()),
        "t_frobenius": norm(q) * norm(k) / math.sqrt(D_HEAD),
        "t_row": t_row,
        "degree_no_window": degree,
        "log10_amp_soft_no_window": math.log10(amp_soft),
        "amp_soft_ideal_window": PARITY_LCU_FACTOR * math.sqrt(size * p.max()),
        "amp_out_frobenius": norm(v) / g_norm,
        "amp_out_spectral": float(np.linalg.norm(v, 2)) / g_norm,
        "amp_out_max_row": amp_out,
        "log10_query_order_no_window": math.log10(degree * amp_soft * PSI_USES * amp_out),
        "log10_nd": math.log10(size * D_HEAD),
    }


def main():
    model = GPT2Model.from_pretrained(MODEL, attn_implementation="eager").eval()
    ids = load_tokens(max(SIZES))
    rows = []
    for size in SIZES:
        _, qkv, _, _ = capture_layer(model, ids[:, :size])
        rows += [head_row(qkv, head, size) for head in range(N_HEADS)]
    with open(ROOT / "results/preflight_row_route.csv", "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    frame = pd.DataFrame(rows)
    print(frame.groupby("N").median(numeric_only=True).drop(columns="head").T.to_string(float_format=lambda v: f"{v:.4g}"))
    columns = ["t_row", "degree_no_window", "log10_query_order_no_window", "amp_out_max_row"]
    print(frame.groupby("N")[columns].agg(["min", "max"]).T.to_string(float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
