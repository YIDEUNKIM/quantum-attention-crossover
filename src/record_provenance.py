"""Record what every result file was made with: versions, assumptions, code, and a hash of the file (rules 2 and 6).

Run after a phase finishes. It writes results/provenance.json, and tests/test_results_integrity.py checks the hashes.
"""
import hashlib
import importlib.metadata as metadata
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "provenance.json"
PRODUCERS = {  # the longest matching prefix decides
    "phase0_benchmark": "src/phase0_benchmark.py",
    "preflight_temperature": "src/emulator/preflight_temperature.py",
    "preflight_row_route": "src/emulator/preflight_row_route.py",
    "classical_baseline": "src/classical_baseline.py",
    "emulator_paper_vs_uniform": "src/emulator/paper_vs_uniform.py",
    "emulator_grid": "src/emulator/run_grid.py",
    "emulator_min_degree": "src/emulator/run_grid.py",
    "emulator_log": "src/emulator/run_grid.py",
    "emulator": "src/emulator/analyze.py",
    "l2_qubit_budget": "src/circuits/qubit_budget.py",
    "l2": "src/circuits/run_l2.py",
    "input_bits": "src/resources/input_bits.py",
    "logical_resources": "src/resources/build_table.py",
    "error_budget_check": "src/resources/error_budget_check.py",
    "qec_memory": "src/qec/surface_code_memory.py",
    "qec_fit": "src/qec/fit_logical_error.py",
    "qec_logical_error": "src/qec/fit_logical_error.py",
    "qec_factories": "src/qec/physical_resources.py",
    "qec_physical": "src/qec/physical_resources.py",
    "qec_scheme": "src/qec/physical_resources.py",
    "crossover_moving_average": "src/crossover/moving_average.py",
    "crossover_paper_to_mean": "src/crossover/moving_average.py",
    "crossover": "src/crossover/analyze.py",
    "retrain_sweep": "src/retrain/sweep.py",
    "retrain_runs": "src/retrain/frontier.py",
    "retrain_scores": "src/retrain/frontier.py",
    "retrain_map": "src/retrain/frontier.py",
    "retrain_conditions": "src/retrain/frontier.py",
    "retrain_frontier": "src/retrain/frontier.py",
    "retrain_breakeven": "src/retrain/frontier.py",
    "retrain": "src/retrain/costs.py",
}
NOTES = {  # what a re-run alone would not reveal
    "emulator_grid.csv": "Run with diagonal_uses 2. log10_uses_A of B, B_s16 and B_window was then lowered by log10(2) (D-19).",
    "emulator_min_degree.csv": "Run with diagonal_uses 2. log10_uses_A of B, B_s16 and B_window was then lowered by log10(2) (D-19).",
    "input_bits_instances.csv": "Appended in two runs: Phase 3, then the scales 0.5, 2 and 4 for the norm sensitivity of Phase 5, with the earlier rows unchanged.",
    "classical_baseline.csv": "Appended in three runs: the plan's sizes, --extend, and --extra-d. estimated_GiB was refreshed once.",
    "retrain_sweep_log.txt": "The first eight runs saved half-precision checkpoints and were repeated in full precision (retrain_sweep_rerun_log.txt), with equal scores (D-25).",
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def producer(name):
    matches = [prefix for prefix in PRODUCERS if name.startswith(prefix)]
    return PRODUCERS[max(matches, key=len)] if matches else None


def gpu_description():
    query = ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader"]
    try:
        return subprocess.run(query, capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return []


def main():
    assumptions = ROOT / "configs/assumptions.yaml"
    files = {}
    for path in sorted(RESULTS.iterdir()):
        if path == OUTPUT or not path.is_file():
            continue
        script = producer(path.name)
        files[path.name] = {
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
            "modified_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds"),
            "producer": script,
            "producer_sha256": sha256(ROOT / script) if script and (ROOT / script).exists() else None,
            "note": NOTES.get(path.name),
        }
    record = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "gpus": gpu_description(),
        "packages": {dist.metadata["Name"].lower(): dist.version for dist in sorted(metadata.distributions(), key=lambda d: d.metadata["Name"].lower())},
        "requirements_lock_sha256": sha256(ROOT / "requirements.lock"),
        "assumptions_sha256": sha256(assumptions),
        "assumptions": assumptions.read_text(),
        "files": files,
    }
    OUTPUT.write_text(json.dumps(record, indent=1))
    print("recorded", len(files), "files")


if __name__ == "__main__":
    main()
