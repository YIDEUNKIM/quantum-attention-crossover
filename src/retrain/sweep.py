"""Run every condition of configs/assumptions.yaml on the two GPUs. A finished run is kept, so the sweep can resume."""
import os
import queue
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from retrain_data import CACHE, SETTINGS  # noqa: E402
from train import run_name  # noqa: E402

GPUS = os.environ.get("RETRAIN_GPUS", "0,1").split(",")


def main():
    tasks = sys.argv[1:] or ["promoter", "stories"]
    jobs = [(task, family, t, seed) for task in tasks for family, values in SETTINGS["conditions"].items() for t in values for seed in SETTINGS["seeds"]]
    pending = [job for job in jobs if not (CACHE / "runs" / f"{run_name(*job)}.json").exists()]
    print("runs", len(jobs), "pending", len(pending), flush=True)
    slots = queue.Queue()
    for gpu in GPUS * SETTINGS["slots_per_gpu"]:
        slots.put(gpu)

    def run(job):
        task, family, t, seed = job
        gpu = slots.get()
        try:
            environment = os.environ | {"CUDA_VISIBLE_DEVICES": gpu, "OMP_NUM_THREADS": "2"}
            done = subprocess.run([sys.executable, str(HERE / "train.py"), task, family, "--t", str(t), "--seed", str(seed)], env=environment, capture_output=True, text=True)
            print(run_name(*job), "exit", done.returncode, done.stdout.strip()[-200:] if done.returncode == 0 else done.stderr[-600:], flush=True)
            return done.returncode
        finally:
            slots.put(gpu)

    with ThreadPoolExecutor(slots.qsize()) as pool:
        codes = list(pool.map(run, pending))
    print("failed", sum(code != 0 for code in codes), flush=True)


if __name__ == "__main__":
    main()
