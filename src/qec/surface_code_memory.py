"""Phase 4: logical error of the rotated surface code by circuit-level simulation with Stim, PyMatching and sinter.

Uniform depolarizing noise of strength p after Clifford gates, before each round on the data qubits, before measurement
and after reset. Each memory experiment runs d rounds, in the X and Z bases. Points that the Gidney-Fowler rate predicts
to show too few errors within max_shots are not simulated and are listed as such. Writes results/qec_memory_stats.csv,
which also serves to resume an interrupted run.
"""
import argparse
import os
from pathlib import Path

import pandas as pd
import sinter
import stim
import yaml

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = yaml.safe_load((ROOT / "configs/assumptions.yaml").read_text())["qec"]


def gidney_fowler_per_shot(distance, p):
    rate = SETTINGS["gidney_fowler"]
    return distance * rate["scaler"] * (p / rate["threshold"]) ** ((distance + 1) / 2)


def memory_circuit(basis, distance, p):
    return stim.Circuit.generated(
        f"surface_code:rotated_memory_{basis}",
        rounds=distance,
        distance=distance,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def grid():
    for basis in SETTINGS["bases"]:
        for distance in SETTINGS["rotated_surface_code_distances"]:
            for p in SETTINGS["physical_error"] + SETTINGS["support_error"]:
                yield basis, distance, p


def tasks():
    for basis, distance, p in grid():
        if gidney_fowler_per_shot(distance, p) * SETTINGS["max_shots"] >= SETTINGS["min_expected_errors"]:
            yield sinter.Task(
                circuit=memory_circuit(basis, distance, p),
                json_metadata={"basis": basis, "d": distance, "p": p},
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results/qec_memory_stats.csv")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--max-shots", type=int, default=SETTINGS["max_shots"])
    arguments = parser.parse_args()
    planned = list(tasks())
    print("points", len(planned), "of", len(list(grid())), flush=True)
    stats = sinter.collect(
        num_workers=arguments.workers,
        tasks=planned,
        decoders=["pymatching"],
        max_shots=arguments.max_shots,
        max_errors=SETTINGS["max_errors"],
        save_resume_filepath=arguments.output,
        existing_data_filepaths=[arguments.output] if arguments.output.exists() else [],
    )
    frame = pd.DataFrame(
        [{**stat.json_metadata, "shots": stat.shots, "errors": stat.errors, "seconds": stat.seconds, "decoder": stat.decoder} for stat in stats]
    )
    print(frame.sort_values(["basis", "d", "p"]).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
