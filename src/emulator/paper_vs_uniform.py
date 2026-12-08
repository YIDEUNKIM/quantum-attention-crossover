"""How far the paper's temperature is from no attention at all, on the GPT-2 data of the grid.

Compares the normalized last-row output of softmax(QK^T / alpha_0) V with the plain mean of V, and with the classical
softmax(QK^T / sqrt(d)) V. A small first distance means that the attention at alpha_0 hardly depends on Q and K.
"""
import itertools
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import softmax

from data import alpha_scales, capture_gpt2, gpt2_instance

ROOT = Path(__file__).resolve().parents[2]


def unit(vector):
    return vector / np.linalg.norm(vector)


def main():
    settings = yaml.safe_load((ROOT / "configs/assumptions.yaml").read_text())["emulator"]["gpt2"]
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        for subject in settings["subjects"]:
            capture_gpt2(settings, subject, directory)
        grid = itertools.product(settings["subjects"], settings["layers"], range(settings["heads"]), settings["N"])
        for subject, layer, head, n in grid:
            instance = gpt2_instance(directory, subject, layer, head, n)
            scores, values = instance["K"] @ instance["Q"][-1], instance["V"]
            mean, classical = unit(values.mean(axis=0)), unit(softmax(scores / math.sqrt(settings["d_head"])) @ values)
            for kind, alpha0 in alpha_scales(instance)[0].items():
                paper = unit(softmax(scores / alpha0) @ values)
                rows.append(
                    {
                        "subject": subject, "layer": layer, "head": head, "N": n, "alpha0_kind": kind,
                        "paper_to_mean_of_V": np.linalg.norm(paper - mean),
                        "classical_to_mean_of_V": np.linalg.norm(classical - mean),
                        "paper_to_classical": np.linalg.norm(paper - classical),
                    }
                )  # fmt: skip
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / "results/emulator_paper_vs_uniform.csv", index=False)
    columns = ["paper_to_mean_of_V", "classical_to_mean_of_V", "paper_to_classical"]
    print(frame.groupby(["alpha0_kind", "N"])[columns].median().to_string(float_format=lambda value: f"{value:.3g}"))


if __name__ == "__main__":
    main()
