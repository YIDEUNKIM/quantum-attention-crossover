"""Phase 3 audit: the output error when the degree k and the input bits b of the table act together.

The table takes k from L1 (exact data) and b from input_bits.py (exact polynomial), each against the full epsilon. This
measures the combined error on GPT-2 for route C and C_window, and writes results/error_budget_check.csv.
"""
import itertools
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/emulator"))
sys.path.insert(0, str(ROOT / "src/resources"))
from data import capture_gpt2, gpt2_instance  # noqa: E402
from input_bits import direction, quantized_matrix  # noqa: E402
from polynomials import WindowPolynomial, chebyshev_exp  # noqa: E402

ASSUMPTIONS = yaml.safe_load((ROOT / "configs/assumptions.yaml").read_text())
EMULATOR, GPT2 = ASSUMPTIONS["emulator"], ASSUMPTIONS["emulator"]["gpt2"]
SIZES = (64, 256, 1024)


def polynomial_at(route, y, t, k, epsilon, y_max):
    exponent = t / 2
    if route == "C":  # the tail form, because the direct partial sum loses all digits when exp(-a) is small
        return next(state for degree, state, _ in chebyshev_exp(y, exponent, k) if degree == k)
    window = EMULATOR["window"]
    polynomial = WindowPolynomial(exponent, y_max, window["cut_times_a"], window["delta_over_epsilon"] * epsilon, window["max_degree"])
    return polynomial.values(y, k)


def combined_error(instance, route, k, bits, epsilon):
    """The output with the data rounded to b bits and the polynomial truncated at k, against the exact output."""
    query, keys, values = instance["Q"], instance["K"], instance["V"]
    d = keys.shape[1]
    truth = direction(softmax(keys @ query[-1] / math.sqrt(d)), values)
    norm = float(np.linalg.norm(query[-1]) * np.linalg.norm(keys, axis=1).max())
    t = norm / math.sqrt(d)
    y_true = keys @ query[-1] / norm
    new_y = quantized_matrix(keys, bits, "row") @ quantized_matrix(query, bits, "row")[-1] / norm
    new_values = quantized_matrix(values, bits, "row")
    state = polynomial_at(route, np.clip(new_y, -1, 1), t, k, epsilon, float(y_true.max()))
    psi = state / np.linalg.norm(state)
    data_only = direction(softmax(new_y * t), new_values)
    return (
        float(np.linalg.norm(direction(psi**2, new_values) - truth)),
        float(np.linalg.norm(data_only - truth)),
    )


def main():
    frame = pd.read_csv(ROOT / "results/emulator_min_degree.csv", low_memory=False)
    frame = frame[(frame.data == "gpt2") & (frame.row_kind == "S2") & frame.route.isin(["C", "C_window"]) & frame.k.notna()]
    bits = pd.read_csv(ROOT / "results/input_bits.csv")
    bits = bits[(bits.data == "gpt2") & (bits.family == "row")].set_index(["N", "epsilon"]).bits_max
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        for subject in GPT2["subjects"]:
            capture_gpt2(GPT2, subject, directory)
        for record in frame[frame.N.isin(SIZES)].itertuples():
            instance = gpt2_instance(directory, record.subject, int(record.layer), int(record.head), record.N)
            width = int(bits[(record.N, record.epsilon)])
            total, data = combined_error(instance, record.route, int(record.k), width, record.epsilon)
            rows.append(
                {
                    "route": record.route, "N": record.N, "epsilon": record.epsilon, "k": int(record.k), "bits": width,
                    "polynomial_error": record.error_l2, "data_error": data, "combined_error": total,
                    "combined_over_epsilon": total / record.epsilon,
                }
            )  # fmt: skip
    result = pd.DataFrame(rows)
    result.to_csv(ROOT / "results/error_budget_check.csv", index=False)
    summary = result.groupby(["route", "epsilon"]).combined_over_epsilon.describe(percentiles=[0.5, 0.95])[["count", "50%", "95%", "max"]]
    print(summary.to_string(float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
    main()
