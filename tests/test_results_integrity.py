"""Stored results must keep the invariants that the reports rely on, and match their recorded hashes."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


@pytest.fixture(scope="module")
def minimum():
    return pd.read_csv(RESULTS / "emulator_min_degree.csv", low_memory=False)


def test_emulator_has_every_instance_once(minimum):
    instances = minimum.drop_duplicates(["data", "subject", "layer", "head", "seed", "scale", "spread", "N", "d"])
    assert instances.data.value_counts().to_dict() == {"gpt2": 576, "random": 360}
    key = ["data", "subject", "layer", "head", "seed", "scale", "spread", "N", "d", "row", "mode", "alpha0_kind", "route", "epsilon"]
    assert not minimum.duplicated(key).any()


def test_every_finished_row_meets_its_epsilon(minimum):
    finished = minimum[minimum.status.isna() & minimum.k.notna()]
    assert (finished.error_l2 <= finished.epsilon).all()


def test_every_l2_circuit_passes_on_both_devices():
    circuits = pd.read_csv(RESULTS / "l2_comparison.csv")
    assert circuits.passes.all() and (circuits.final_status == "run").all()
    assert set(circuits.device) == {"lightning.qubit/complex64", "lightning.gpu/complex64"}


def test_classical_baseline_covers_the_head_dimensions_of_the_emulator(minimum):
    baseline = pd.read_csv(RESULTS / "classical_baseline.csv")
    assert set(minimum.d) <= set(baseline[baseline.status == "ok"].d)


def test_every_result_file_matches_its_recorded_hash():
    record = json.loads((RESULTS / "provenance.json").read_text())
    assert record["files"], "run src/record_provenance.py"
    for name, entry in record["files"].items():
        assert entry["producer"], f"{name} has no recorded producer"
        assert hashlib.sha256((RESULTS / name).read_bytes()).hexdigest() == entry["sha256"], name
    present = {path.name for path in RESULTS.iterdir() if path.is_file() and path.name != "provenance.json"}
    assert present == set(record["files"]), "a result file is not recorded"
    assert np.isfinite(len(record["packages"])) and record["assumptions"]
