"""Phase 3: the input bit width b that a given epsilon needs, measured on the output.

Each stored angle of the Grover-Rudolph state preparation is rounded to b bits, and the exact attention is computed on
the resulting Q, K and V. A bit width counts only if the next widths also meet epsilon. The polynomial and the
amplification are exact here, so this isolates the error of the stored data. A quantized oracle is exact on slightly
different data, so this error does not grow with the number of oracle uses.
"""
import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import itertools
import math
import multiprocessing
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/emulator"))
from data import alpha_scales, capture_gpt2, gpt2_instance, random_instance  # noqa: E402

ASSUMPTIONS = yaml.safe_load((ROOT / "configs/assumptions.yaml").read_text())
SETTINGS, EMULATOR = ASSUMPTIONS["resources"]["input_bits"], ASSUMPTIONS["emulator"]
EPSILONS = EMULATOR["epsilon"]
IDENTITY = ["data", "subject", "layer", "head", "seed", "N", "d", "scale", "spread"]


def round_angle(angle, bits):
    step = 2 * math.pi / 2**bits
    return np.round(angle / step) * step


def quantized_rows(matrix, bits):
    """Unit rows as prepared from b-bit tree angles, with the signs kept. Rows must have power of two length."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    probabilities = [(matrix / norms) ** 2]
    while probabilities[-1].shape[1] > 1:
        probabilities.append(probabilities[-1][:, ::2] + probabilities[-1][:, 1::2])
    amplitudes = np.ones((matrix.shape[0], 1))
    for level in reversed(probabilities[:-1]):
        left, whole = level[:, ::2], level[:, ::2] + level[:, 1::2]
        ratio = np.divide(left, whole, out=np.ones_like(left), where=whole > 0)
        half = round_angle(2 * np.arccos(np.sqrt(np.clip(ratio, 0, 1))), bits) / 2
        children = np.empty((matrix.shape[0], 2 * amplitudes.shape[1]))
        children[:, ::2] = amplitudes * np.cos(half)
        children[:, 1::2] = amplitudes * np.sin(half)
        amplitudes = children
    return np.where(matrix < 0, -1.0, 1.0) * amplitudes


def quantized_scale(values, bits):
    """Scales in [0, 1] stored as one rotation angle each."""
    return np.cos(round_angle(2 * np.arccos(np.clip(values, 0, 1)), bits) / 2)


def pad_power_of_two(vector):
    size = 2 ** math.ceil(math.log2(vector.size))
    return np.concatenate([vector, np.zeros(size - vector.size)])


def quantized_matrix(matrix, bits, family):
    """Rows of a matrix through the oracles of a route family, with the true overall scale restored."""
    norms = np.linalg.norm(matrix, axis=1)
    rows = quantized_rows(matrix, bits)
    if family == "row":  # route C: per-row states and one scale per row, relative to the largest row
        return rows * (quantized_scale(norms / norms.max(), bits) * norms.max())[:, None]
    # Lemma S11: per-row states and a state over the rows, relative to the Frobenius norm
    weights = quantized_rows(pad_power_of_two(norms)[None, :], bits)[0][: norms.size]
    return rows * (weights * np.linalg.norm(matrix))[:, None]


def direction(weights, values):
    output = weights @ values
    return output / np.linalg.norm(output)


def smallest_bits(instance, family, tau):
    """For each epsilon, the smallest b that meets it together with the next widths."""
    query, keys, values = instance["Q"], instance["K"], instance["V"]
    truth = direction(softmax(keys @ query[-1] / tau), values)
    low, high = SETTINGS["search"]
    errors = {}
    for bits in range(low, high + 1):
        new_query = quantized_matrix(query, bits, family)[-1]
        new_keys = quantized_matrix(keys, bits, family)
        new_values = quantized_matrix(values, bits, family)
        errors[bits] = float(np.linalg.norm(direction(softmax(new_keys @ new_query / tau), new_values) - truth))
    result = {}
    for epsilon in EPSILONS:
        result[epsilon] = next(
            (
                bits
                for bits in range(low, high + 1)
                if all(errors.get(bits + i, math.inf) <= epsilon for i in range(SETTINGS["stable_passes"]))
            ),
            math.inf,
        )
    return result


def tasks():
    gpt2, conditions = EMULATOR["gpt2"], SETTINGS["random_conditions"]
    scales = conditions["scale"] + SETTINGS["norm_sensitivity"]["scale"]
    for subject, layer, head, n in itertools.product(gpt2["subjects"], gpt2["layers"], range(gpt2["heads"]), gpt2["N"]):
        yield {"data": "gpt2", "subject": subject, "layer": layer, "head": head, "N": n, "d": gpt2["d_head"]}
    grid = itertools.product(EMULATOR["N"], conditions["d"], scales, conditions["spread"], range(EMULATOR["random"]["seeds"]))
    for n, d, scale, spread, seed in grid:
        yield {"data": "random", "N": n, "d": d, "scale": scale, "spread": spread, "seed": seed}


def process(task, directory):
    if task["data"] == "gpt2":
        instance = gpt2_instance(directory, task["subject"], task["layer"], task["head"], task["N"])
    else:
        instance = random_instance(task["N"], task["d"], task["scale"], task["spread"], task["seed"])
    alpha0 = alpha_scales(instance)[0]["frobenius_direct"]
    rows = []
    for family, mode, tau in (("row", "T_classical", math.sqrt(task["d"])), ("direct", "T_classical", math.sqrt(task["d"])), ("direct", "T_paper", alpha0)):
        for epsilon, bits in smallest_bits(instance, family, tau).items():
            rows.append(task | {"family": family, "mode": mode, "epsilon": epsilon, "bits": bits})
    return rows


def identity(task):
    return tuple(task.get(name) for name in IDENTITY)


def finished_instances(path):
    """The stored rows and the instances they cover, so that a larger grid only adds to them."""
    if not path.exists():
        return pd.DataFrame(), set()
    frame = pd.read_csv(path)
    keys = frame[IDENTITY].astype(object).where(frame[IDENTITY].notna(), None)
    return frame, set(keys.itertuples(index=False, name=None))


def main():
    path = ROOT / "results/input_bits_instances.csv"
    stored, finished = finished_instances(path)
    pending = [task for task in tasks() if identity(task) not in finished]
    print("instances to run", len(pending), flush=True)
    with tempfile.TemporaryDirectory() as directory:
        if any(task["data"] == "gpt2" for task in pending):
            for subject in EMULATOR["gpt2"]["subjects"]:
                capture_gpt2(EMULATOR["gpt2"], subject, directory)
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(os.cpu_count(), mp_context=context) as pool:
            jobs = [pool.submit(process, task, directory) for task in pending]
            rows = [row for job in jobs for row in job.result()]
    frame = pd.concat([stored, pd.DataFrame(rows)], ignore_index=True)
    frame.to_csv(path, index=False)
    keys =["data", "family", "mode", "N", "d", "scale", "spread", "epsilon"]
    table = frame.fillna({"scale": -1, "spread": -1}).groupby(keys).bits.agg(bits_median="median", bits_max="max", instances="size").reset_index()
    table.to_csv(ROOT / "results/input_bits.csv", index=False)
    print(table[table.data == "gpt2"].pivot_table(index=["family", "mode", "epsilon"], columns="N", values="bits_max").to_string())


if __name__ == "__main__":
    main()
