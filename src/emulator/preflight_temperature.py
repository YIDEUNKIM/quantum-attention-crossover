"""Preflight for docs/spec.md: the paper's softmax scale versus the classical one on real GPT-2 data.

Preliminary only (one layer, MMLU text concatenated). Phase 2-L1 repeats this on the full grid.
"""
import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from scipy.special import logsumexp, softmax
from transformers import GPT2Model, GPT2TokenizerFast

ROOT = Path(__file__).resolve().parents[2]
MODEL, LAYER, D_MODEL, D_HEAD, N_HEADS = "gpt2", 0, 768, 64, 12
SIZES = (64, 256, 1024)
EPS = 1e-2
MAX_DEGREE = 400


def norm(x):
    return float(np.linalg.norm(x))


def load_tokens(n_max):
    path = hf_hub_download("cais/mmlu", "high_school_world_history/test-00000-of-00001.parquet", repo_type="dataset")
    text = " ".join(pd.read_parquet(path)["question"])
    return GPT2TokenizerFast.from_pretrained(MODEL)(text, return_tensors="pt").input_ids[:, :n_max]


def capture_layer(model, ids):
    """Return S (input of c_attn), Q/K/V per head (with the model's bias), W, and the model's attention weights."""
    grabbed = {}
    conv = model.h[LAYER].attn.c_attn
    handle = conv.register_forward_hook(lambda _, inp, out: grabbed.update(s=inp[0][0], qkv=out[0]))
    with torch.no_grad():
        attentions = model(ids, output_attentions=True).attentions[LAYER][0]
    handle.remove()
    qkv = grabbed["qkv"].double().numpy().reshape(ids.shape[1], 3, N_HEADS, D_HEAD)
    return grabbed["s"].double().numpy(), qkv, conv.weight.detach().double().numpy(), attentions.double().numpy()


def output_error(p, p_ref, v):
    """Plan's accuracy metric: L2 distance between the normalized attention outputs."""
    g, g_ref = p @ v, p_ref @ v
    return norm(g / norm(g) - g_ref / norm(g_ref))


def min_degree(x, p_ref, v):
    """Smallest Taylor degree of exp(x/2) whose square reproduces the classical output within EPS."""
    f, term = np.ones_like(x), np.ones_like(x)
    for degree in range(1, MAX_DEGREE + 1):
        term = term * (x / 2) / degree
        f = f + term
        if output_error(f**2 / np.sum(f**2), p_ref, v) <= EPS:
            return degree, f
    raise RuntimeError(f"no Taylor degree up to {MAX_DEGREE} reaches {EPS}")


def log10_amplification(size, half_t, degree, f):
    """log10 of C_f / sqrt(Z), with C_f = sqrt(N) + sum_{m=1..degree} half_t^m / m! as in Theorem S6 and Eq. (C.11)."""
    one_norm = logsumexp([m * math.log(half_t) - math.lgamma(m + 1) for m in range(1, degree + 1)])
    return (np.logaddexp(0.5 * math.log(size), one_norm) - 0.5 * math.log(np.sum(f**2))) / math.log(10)


def head_rows(s, qkv, w, attentions, head, size):
    j = size - 1  # decode scenario: the last token sees every earlier token
    q, k, v = (qkv[:, part, head, :] for part in range(3))
    qk = q @ k.T
    x = qk[j] / math.sqrt(D_HEAD)
    p = softmax(x)
    assert np.max(np.abs(p - attentions[head, j])) < 1e-4, "classical softmax must reproduce the model"

    columns = np.arange(head * D_HEAD, (head + 1) * D_HEAD)
    w_q, w_k = w[:, columns], w[:, D_MODEL + columns]
    scales = {
        "spectral_QKt": float(np.linalg.norm(qk, 2)),  # lower bound for any block encoding of QK^T
        "frobenius_direct": norm(q) * norm(k),  # Q and K loaded directly, Lemma S11
        "paper_product": norm(s) ** 2 * norm(w_q) * norm(w_k),  # alpha_0 = alpha_s^2 alpha_w^2, Problem 1
    }
    degree, f = min_degree(x, p, v)
    rows = []
    for name, alpha0 in scales.items():
        p0 = softmax(qk[j] / alpha0)
        t = alpha0 / math.sqrt(D_HEAD)
        rows.append(
            {
                "N": size,
                "head": head,
                "alpha0_kind": name,
                "alpha0": alpha0,
                "B_row": float(np.max(np.abs(x))),
                "t_alpha0_over_sqrt_d": t,
                "eff_tokens_classical": float(np.exp(-np.sum(p * np.log(p)))),
                "eff_tokens_alpha0": float(np.exp(-np.sum(p0 * np.log(p0)))),
                "max_p_classical": float(p.max()),
                "max_p_alpha0": float(p0.max()),
                "tv_distance": 0.5 * float(np.abs(p - p0).sum()),
                "output_error_at_alpha0": output_error(p0, p, v),
                "alpha_v_over_G_alpha0": norm(v) / norm(p0 @ v),
                "alpha_v_over_G_classical": norm(v) / norm(p @ v),
                "min_degree_classical": degree,
                "log10_amplification_classical": log10_amplification(size, t / 2, degree, f),
            }
        )
    return rows


def main():
    model = GPT2Model.from_pretrained(MODEL, attn_implementation="eager").eval()
    ids = load_tokens(max(SIZES))
    rows = []
    for size in SIZES:
        layer = capture_layer(model, ids[:, :size])
        for head in range(N_HEADS):
            rows += head_rows(*layer, head, size)
    with open(ROOT / "results/preflight_temperature.csv", "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    frame = pd.DataFrame(rows)
    median = frame.groupby(["N", "alpha0_kind"], sort=False).median(numeric_only=True).drop(columns="head")
    print(median.T.to_string(float_format=lambda v: f"{v:.4g}"))
    print(frame.groupby("N").max_p_classical.agg(["min", "max"]))
    print(frame.groupby("N").output_error_at_alpha0.agg(["min", "max"]))


if __name__ == "__main__":
    main()
