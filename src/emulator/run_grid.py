"""Phase 2-L1: run the emulator over the grid of the plan and write results/emulator_grid.csv and emulator_min_degree.csv.

S2 is the last row. S1 is sampled at fractions of N, and its total is N times the mean row (D-06). The windowed routes
run on the S2 row only, because they are expensive and the S2 row decides whether a window helps.
"""
import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import argparse
import csv
import itertools
import multiprocessing
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

from data import alpha_scales, capture_gpt2, gpt2_instance, make_row, random_instance
from routes import run_row

ROOT = Path(__file__).resolve().parents[2]
ASSUMPTIONS = yaml.safe_load((ROOT / "configs/assumptions.yaml").read_text())
SETTINGS = ASSUMPTIONS["emulator"]
IDENTITY = "data subject layer head seed scale spread N d row row_kind n_eff mode alpha0_kind route".split()
ROW_FIELDS = "B t log10_Z systematic_error".split()
RECORD = (
    "k error_l2 error_linf log10_state_constant log10_state_amp log10_alpha_total log10_output_amp log10_P_output "
    "log10_alpha_no_amp log10_P_no_amp log10_uses_A log10_uses_V status"
).split()
GRID_FIELDS = IDENTITY + ROW_FIELDS + RECORD
MIN_FIELDS = IDENTITY + ["epsilon"] + ROW_FIELDS + RECORD


def tasks(settings):
    random_settings, gpt2 = settings["random"], settings["gpt2"]
    random_tasks = itertools.product(
        settings["N"], settings["d"], random_settings["entry_scale"], random_settings["row_norm_spread"],
        range(random_settings["seeds"]),
    )  # fmt: skip
    for n, d, scale, spread, seed in random_tasks:
        yield {"data": "random", "N": n, "d": d, "scale": scale, "spread": spread, "seed": seed}
    for subject, layer, head, n in itertools.product(gpt2["subjects"], gpt2["layers"], range(gpt2["heads"]), gpt2["N"]):
        yield {"data": "gpt2", "subject": subject, "layer": layer, "head": head, "N": n, "d": gpt2["d_head"]}


def rounded(fields):
    return {key: float(f"{value:.7g}") if isinstance(value, float) else value for key, value in fields.items()}


def process(task, directory, settings):
    """Run every row, mode and route of one instance. Return the rows of both tables."""
    n, causal = task["N"], task["data"] == "gpt2"
    if causal:
        instance = gpt2_instance(directory, task["subject"], task["layer"], task["head"], n)
    else:
        instance = random_instance(n, task["d"], task["scale"], task["spread"], task["seed"])
    alpha0, alpha_v = alpha_scales(instance)
    rows = [(n - 1, "S2")] + [(int(n * fraction) - 1, "S1_sample") for fraction in settings["s1_row_fractions"]]
    grid_rows, min_rows = [], []
    for (j, row_kind), mode in itertools.product(rows, ("T_classical", "T_paper")):
        row = make_row(instance, j, causal)
        keep = set(settings["k_grid"]) if row_kind == "S2" else set()
        base = task | {"row": j, "row_kind": row_kind, "n_eff": row.n_eff, "mode": mode}
        for route, kind, fields, kept, smallest in run_row(row, mode, alpha0, alpha_v, settings, keep, row_kind == "S2"):
            shared = base | {"alpha0_kind": kind, "route": route} | fields
            grid_rows += [rounded(shared | record) for record in kept]
            min_rows += [rounded(shared | {"epsilon": epsilon} | record) for epsilon, record in smallest.items()]
            min_rows += [
                rounded(shared | {"epsilon": epsilon, "status": "not_reached_within_max_degree"})
                for epsilon in settings["epsilon"]
                if epsilon not in smallest
            ]
    return grid_rows, min_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    arguments = parser.parse_args()
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as directory:
        for subject in SETTINGS["gpt2"]["subjects"]:
            capture_gpt2(SETTINGS["gpt2"], subject, directory)
        print("captured", round(time.perf_counter() - start), "s", flush=True)
        grid_path, min_path = arguments.output / "emulator_grid.csv", arguments.output / "emulator_min_degree.csv"
        with open(grid_path, "w", newline="") as grid_file, open(min_path, "w", newline="") as min_file:
            grid_writer = csv.DictWriter(grid_file, GRID_FIELDS)
            min_writer = csv.DictWriter(min_file, MIN_FIELDS)
            grid_writer.writeheader()
            min_writer.writeheader()
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(arguments.workers, mp_context=context) as pool:
                jobs = [pool.submit(process, task, directory, SETTINGS) for task in tasks(SETTINGS)]
                for number, job in enumerate(as_completed(jobs), 1):
                    grid_rows, min_rows = job.result()
                    grid_writer.writerows(grid_rows)
                    min_writer.writerows(min_rows)
                    if number % 20 == 0 or number == len(jobs):
                        print(number, len(jobs), round(time.perf_counter() - start), "s", flush=True)


if __name__ == "__main__":
    main()
