"""The Phase 4 models must reproduce Stim on a small case and Qualtran's cost formulas."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pymatching
import pytest
from qualtran.resource_counting import GateCounts
from qualtran.surface_code import (
    AlgorithmSummary,
    CCZ2TFactory,
    MultiFactory,
    PhysicalCostModel,
    PhysicalParameters,
    QECScheme,
    SimpleDataBlock,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/qec"))
import fit_logical_error as fit  # noqa: E402
import physical_resources as physical  # noqa: E402
import surface_code_memory as memory  # noqa: E402

SCHEME = QECScheme(error_rate_scaler=0.1, error_rate_threshold=0.01)


def logical_rows(toffoli, t, qubits, depth):
    return pd.DataFrame(
        {
            "data": "x", "d": 64, "scale": 1, "spread": 0, "mode": "m", "alpha0_kind": "row", "route": "C", "epsilon": 0.01, "N": 1024,
            "log2_N": 10, "source": "measured", "scenario": "S2", "access": "D1_passive", "readout": "R3", "input_bits": 12,
            "active_logical_qubits": qubits, "log10_toffoli": [math.log10(toffoli)], "log10_t": [math.log10(t)], "log10_depth": [math.log10(depth)],
        }
    )  # fmt: skip


@pytest.mark.parametrize("toffoli, t, qubits", [(10**7, 3 * 10**7, 64), (10**9, 10**8, 500), (10**5, 2 * 10**5, 7000)])
@pytest.mark.parametrize("p", [1e-3, 1e-4])
def test_sequential_schedule_equals_qualtran(toffoli, t, qubits, p):
    entry = {"p": p, "cycle_s": 1e-6}
    row = physical.physical_table(logical_rows(toffoli, t, qubits, 10**6), "test", entry, SCHEME).iloc[0]
    assert row.status == "ok"
    factory = CCZ2TFactory(distillation_l1_d=int(row.factory_l1), distillation_l2_d=int(row.factory_l2))
    model = PhysicalCostModel(
        physical_params=PhysicalParameters(physical_error=p, cycle_time_us=1.0),
        data_block=SimpleDataBlock(data_d=int(row.d_data_sequential), routing_overhead=0.5),
        factory=factory,
        qec_scheme=SCHEME,
    )
    algorithm = AlgorithmSummary(n_algo_qubits=qubits, n_logical_gates=GateCounts(toffoli=toffoli, t=t))
    assert model.error(algorithm) <= 0.01 * (1 + 1e-9)
    assert row.log10_physical_qubits_sequential == pytest.approx(math.log10(model.n_phys_qubits(algorithm)), abs=1e-3)
    assert row.log10_time_s_sequential == pytest.approx(math.log10(model.duration_hr(algorithm) * 3600), abs=1e-3)
    smaller = PhysicalCostModel(
        physical_params=PhysicalParameters(physical_error=p, cycle_time_us=1.0),
        data_block=SimpleDataBlock(data_d=int(row.d_data_sequential) - 2, routing_overhead=0.5),
        factory=factory,
        qec_scheme=SCHEME,
    )
    assert row.d_data_sequential == 3 or smaller.error(algorithm) > 0.01  # the distance is the smallest that fits


def test_parallel_factories_match_the_cycles_of_the_multifactory():
    entry = {"p": 1e-3, "cycle_s": 1e-6}
    row = physical.physical_table(logical_rows(10**7, 3 * 10**7, 64, 10**6), "test", entry, SCHEME).iloc[0]
    base = CCZ2TFactory(distillation_l1_d=int(row.factory_l1), distillation_l2_d=int(row.factory_l2))
    count = math.ceil(10**row.log10_factories_parallel)
    gates = GateCounts(toffoli=10**7, t=3 * 10**7)
    model_error = physical.LogicalErrorModel(qec_scheme=SCHEME, physical_error=1e-3)
    cycles = MultiFactory(base_factory=base, n_factories=count).n_cycles(gates, model_error)
    assert cycles <= 10**6 * row.d_data_parallel * 1.01
    assert row.log10_time_s_parallel == pytest.approx(math.log10(10**6 * row.d_data_parallel * 1e-6), abs=1e-9)


def test_parallel_time_never_exceeds_sequential_time():
    entry = {"p": 1e-3, "cycle_s": 1e-6}
    rows = pd.concat([logical_rows(10**a, 10**a, 100, 10 ** (a - 2)) for a in (5, 7, 9)])
    table = physical.physical_table(rows, "test", entry, SCHEME)
    assert (table.log10_time_s_parallel <= table.log10_time_s_sequential + 1e-9).all()


def test_a_count_beyond_every_factory_is_marked_and_keeps_a_time_bound():
    row = physical.physical_table(logical_rows(10**40, 10**40, 64, 10**40), "test", {"p": 1e-3, "cycle_s": 1e-6}, SCHEME).iloc[0]
    assert row.status == "no_factory_in_grid_fits"
    assert math.isnan(row.log10_physical_qubits_parallel) and math.isfinite(row.log10_time_s_parallel)


def test_first_fit_is_the_cheapest_factory_within_the_allowed_error():
    errors = np.array([-3.0, -5.0, -4.0, -9.0])
    allowed = np.array([-2.0, -3.0, -4.5, -6.0, -9.0, -10.0])
    assert physical.cheapest_fitting(errors, allowed).tolist() == [0, 0, 1, 3, 3, 4]


@pytest.mark.parametrize("name", sorted(physical.HARDWARE))
def test_factory_grid_reaches_the_floor_of_two_level_distillation(name):
    p = physical.hardware_error(physical.HARDWARE[name])
    scheme = physical.scheme_from_fit()
    model = physical.LogicalErrorModel(qec_scheme=scheme, physical_error=p)
    floor = math.log10(CCZ2TFactory(distillation_l1_d=301, distillation_l2_d=601).l2_error(model))
    assert physical.factory_table(p, scheme).log10_error_per_ccz.min() == pytest.approx(floor, abs=0.01)


def test_willow_error_reproduces_the_device_on_both_measures():
    entry = physical.HARDWARE["superconducting_willow"]
    p, scheme = physical.hardware_error(entry), physical.scheme_from_fit()
    assert 10 ** physical.log10_rate(scheme, p, 7) == pytest.approx(2 * entry["error_per_cycle"], rel=0.15)  # the device averages two bases
    assert scheme.error_rate_threshold / p == pytest.approx(entry["measured_lambda"], rel=0.15)


def test_fit_recovers_a_known_scheme():
    rows = [
        {"d": d, "p": p, "per_cycle": 0.05 * (p / 0.008) ** ((d + 1) / 2), "errors": 1000, "shots": 10**6}
        for d in (3, 5, 7, 9)
        for p in (1e-3, 5e-4)
    ]
    result = fit.fit_scheme(pd.DataFrame(rows))
    assert result["scaler"] == pytest.approx(0.05) and result["threshold"] == pytest.approx(0.008)
    assert result["max_abs_log10_residual"] < 1e-9


def test_stim_circuit_decodes_below_threshold_and_distance_helps():
    def rate(distance, p, shots=20_000):
        circuit = memory.memory_circuit("z", distance, p)
        sampler = circuit.compile_detector_sampler(seed=0)
        detectors, observables = sampler.sample(shots, separate_observables=True)
        matching = pymatching.Matching.from_detector_error_model(circuit.detector_error_model(decompose_errors=True))
        return np.mean(np.any(matching.decode_batch(detectors) != observables, axis=1))

    assert rate(5, 3e-3) < rate(3, 3e-3) < 0.1
    assert rate(3, 3e-2) > rate(3, 3e-3)  # far above threshold, the error grows with p
