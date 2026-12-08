"""The Phase 3 resource model must reproduce the L2 circuits, Qualtran, and the formulas it cites."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/resources"))
sys.path.insert(0, str(ROOT / "src/emulator"))
import input_bits  # noqa: E402
import query_costs  # noqa: E402
import structure  # noqa: E402
from query_costs import Cost  # noqa: E402

L2 = pd.read_csv(ROOT / "results/l2_comparison.csv")
L2 = L2[L2.device == "lightning.qubit/complex64"]
NON_CLIFFORD_NAMES = ("MultiControlledX", "C(PauliZ)", "Toffoli")


def toffoli_in_histogram(histogram):
    """Toffoli count of the gates that L2 builds, without the dense oracles. A gate on w wires has w - 1 controls."""
    total = 0
    for key, count in histogram.items():
        name, _, wires = key.partition("/")
        if name in NON_CLIFFORD_NAMES:
            total += count * max(int(wires) - 2, 0)
    return total


def rotations_in_histogram(histogram):
    return histogram.get("RY/1", 0) + 2 * (histogram.get("C(RZ)/2", 0) + histogram.get("CRZ/2", 0))


def l2_rows(*routes):
    rows = L2[L2.route.isin(routes)]
    assert len(rows) > 0
    return rows.to_dict("records")


def model(row):
    n, m, k = int(math.log2(row["N"])), int(math.log2(row["d"])), int(row["k"])
    r, R = int(row["state_rounds"]), int(row["output_rounds"])
    final, _, _ = structure.total_for_output(
        row["route"], n, m, k, 1, r, R, math.log10(2 * r + 1), math.log10(2 * R + 1), Cost(), Cost(), Cost()
    )
    return final


@pytest.mark.parametrize("route", ["B", "C", "C_window"])
def test_qsvt_structure_reproduces_every_l2_circuit_exactly(route):
    for row in l2_rows(route):
        final = model(row)
        histogram = json.loads(row["gate_histogram"])
        assert 10 ** final["toffoli"] == pytest.approx(toffoli_in_histogram(histogram), rel=1e-9), row
        assert 10 ** final["rotations"] == pytest.approx(rotations_in_histogram(histogram), rel=1e-9), row


@pytest.mark.parametrize("route", ["A1", "A2"])
def test_taylor_rotations_reproduce_l2_and_toffoli_stays_close(route):
    for row in l2_rows(route):
        final = model(row)
        histogram = json.loads(row["gate_histogram"])
        assert 10 ** final["rotations"] == pytest.approx(rotations_in_histogram(histogram), rel=1e-9), row
        # L2 recomputes the slot conditions per CNOT and the model shares them, so the two stay close but not equal.
        assert 10 ** final["toffoli"] == pytest.approx(toffoli_in_histogram(histogram), rel=0.15), row


@pytest.mark.parametrize("route", ["A1", "A2", "B", "C", "C_window"])
def test_logical_qubits_reproduce_every_l2_circuit(route):
    for row in l2_rows(route):
        n, m, k = int(math.log2(row["N"])), int(math.log2(row["d"])), int(row["k"])
        r, R = int(row["state_rounds"]), int(row["output_rounds"])
        built = row["qubits"] - (row["amplification_qubits"] - ((r > 0) * structure.COPIES[route] if route[0] != "C" else (r > 0)) - (R > 0))
        assert structure.logical_qubits(route, n, m, k, 1, r, R) == built, row


def test_oracle_uses_of_the_structure_match_the_l1_formula():
    """(2R + 1) copies (2r + 1) k oracle uses, the count that L1 and L2 agree on."""
    for row in l2_rows("C"):
        k, r, R = int(row["k"]), int(row["state_rounds"]), int(row["output_rounds"])
        final, _, _ = structure.total_for_output(
            "C", int(math.log2(row["N"])), int(math.log2(row["d"])), k, 1, r, R, math.log10(2 * r + 1), math.log10(2 * R + 1),
            Cost(toffoli=1), Cost(toffoli=1), Cost(),
        )  # fmt: skip
        unit_only = (2 * R + 1) * 2 * (2 * r + 1) * k
        without_oracles = 10 ** model(row)["toffoli"]
        assert 10 ** final["toffoli"] - without_oracles == pytest.approx(unit_only, rel=1e-9)
        assert row["uses_A_circuit"] == unit_only


def test_log_combine_matches_direct_arithmetic():
    assert 10 ** structure.combine(math.log10(7), math.log10(5), math.log10(2)) == pytest.approx(7 * 5 + 3 * 2)
    assert structure.combine(40.0, math.log10(5), math.log10(2)) == pytest.approx(40 + math.log10(6))
    assert structure.combine(0.0, 1.5, 3.0) == 1.5
    assert 10 ** structure.add_log10(1.0, 2.0) == pytest.approx(110)
    assert structure.add_log10(-math.inf, 2.0) == pytest.approx(2)


@pytest.mark.parametrize("bits", [1, 2, 3, 5, 10, 16])
def test_bucket_brigade_count_is_the_sum_in_jaques_and_rattew(bits):
    route_in = 2 * sum((bits - i) * 2**i for i in range(bits))
    read = 2 * (2**bits - 1)
    assert query_costs.bucket_brigade_cswaps(bits) == 2 * (route_in + read)


@pytest.mark.parametrize("amplitudes, bits", [(8, 16), (16, 16), (16, 24), (32, 24)])
def test_real_state_preparation_stays_close_to_qualtran(amplitudes, bits):
    """Qualtran prepares complex amplitudes, one phase level above the sign bit of a real state, so it costs more."""
    from qualtran.bloqs.state_preparation.state_preparation_via_rotation import StatePreparationViaRotations
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    state = np.random.default_rng(0).standard_normal(amplitudes)
    state = tuple(complex(x) for x in state / np.linalg.norm(state))
    m = int(math.log2(amplitudes))
    for controlled, kwargs in ((False, {}), (True, {"control_bitsize": 1})):
        gates = get_cost_value(StatePreparationViaRotations(phase_bitsize=bits, state_coefficients=state, **kwargs), QECGatesCost())
        theirs = gates.toffoli + gates.and_bloq
        ours = query_costs.single_state("D2_qrom", m, bits, controlled).toffoli
        assert 0.6 * theirs <= ours <= 1.1 * theirs


def test_access_models_are_ordered_at_a_large_table():
    costs = {access: query_costs.lookup_and_unlookup(access, 2**20, 24) for access in query_costs.ACCESS_MODELS}
    assert costs["D1_passive"].toffoli == 0
    assert costs["D2_select_swap"].toffoli < costs["D2_qrom"].toffoli < costs["D1_active"].toffoli
    assert costs["D1_active"].depth < costs["D2_select_swap"].depth < costs["D2_qrom"].depth


@pytest.fixture(scope="module")
def table():
    return pd.read_csv(ROOT / "results/logical_resources.csv", low_memory=False)


def test_table_reproduces_the_oracle_uses_of_l1(table):
    """The table combines medians of the factors, so it must stay close to the median of the products in L1."""
    summary = pd.read_csv(ROOT / "results/emulator_summary.csv")
    keys = ["data", "d", "scale", "spread", "mode", "alpha0_kind", "route", "epsilon", "N"]
    rows = table[(table.source == "measured") & (table.scenario == "S2") & (table.readout == "R3") & (table.access == "D1_passive")]
    rows = rows[rows.status == "ok"]
    merged = rows.merge(summary, on=keys, suffixes=("", "_l1"))
    merged = merged[np.isfinite(merged.log10_uses_A)]
    assert len(merged) > 500
    route_c = merged[merged.route.isin(["C", "C_window"])]
    assert (route_c.log10_oracle_uses - route_c.log10_uses_A).abs().median() < 0.2
    assert (merged.log10_oracle_uses - merged.log10_uses_A).abs().median() < 0.5


def test_table_keeps_the_expected_order(table):
    ok = table[table.status == "ok"]
    keys = ["data", "d", "scale", "spread", "mode", "alpha0_kind", "route", "epsilon", "N", "access", "readout"]
    scenarios = ok.pivot_table(index=keys, columns="scenario", values="log10_toffoli")
    assert (scenarios["S1"] >= scenarios["S2"]).all()
    keys = ["data", "d", "scale", "spread", "mode", "alpha0_kind", "route", "epsilon", "N", "readout", "scenario"]
    access = ok.pivot_table(index=keys, columns="access", values="log10_toffoli")
    assert (access["D1_active"] >= access["D1_passive"]).all()
    qubits = ok.pivot_table(index=keys, columns="access", values="active_logical_qubits")
    assert (qubits["D1_active"] > qubits["D1_passive"]).all()
    keys = ["data", "d", "scale", "spread", "mode", "alpha0_kind", "route", "epsilon", "N", "access", "scenario"]
    readout = ok.pivot_table(index=keys, columns="readout", values="log10_toffoli")
    assert (readout["R2_l2"] >= readout["R3"]).all()


def test_s1_ratio_source_says_what_was_measured(table):
    s1 = table[table.scenario == "S1"]
    assert (s1[s1.route.isin(["B_window", "C_window"])].s1_row_ratio_source == "S2 row").all()
    measured = s1[s1.route.isin(["A1", "C"]) & (s1.source == "measured")]
    assert (measured.s1_row_ratio_source == "sampled rows").all()
    extrapolated = s1[s1.route.isin(["A1", "C"]) & (s1.source == "extrapolated")]
    assert (extrapolated.s1_row_ratio_source == "sampled rows at the largest measured N").all()


def test_route_c_is_absent_from_the_read_only_memory_models(table):
    assert not table[table.route.isin(["C", "C_window"])].access.isin(["D2_qrom", "D2_select_swap"]).any()  # D-14


def test_extrapolated_rows_are_marked(table):
    extrapolated = table[table.source == "extrapolated"]
    assert (extrapolated.extrapolation_factor > 1).all()
    measured = table[table.source == "measured"]
    assert (measured.extrapolation_factor == 1).all()
    assert measured[measured.data == "gpt2"].N.max() == 1024


def test_quantized_rows_converge_and_stay_unit():
    rows = np.random.default_rng(0).standard_normal((5, 8))
    unit = rows / np.linalg.norm(rows, axis=1, keepdims=True)
    errors = [np.abs(input_bits.quantized_rows(rows, bits) - unit).max() for bits in (4, 8, 16, 32)]
    assert errors == sorted(errors, reverse=True) and errors[-1] < 1e-8
    assert np.linalg.norm(input_bits.quantized_rows(rows, 6), axis=1) == pytest.approx(np.ones(5))
    assert np.array_equal(np.sign(input_bits.quantized_rows(rows, 12)), np.sign(rows))


def test_more_accuracy_never_needs_fewer_bits():
    instance = input_bits.random_instance(64, 8, 1, 1, 0)
    bits = input_bits.smallest_bits(instance, "row", math.sqrt(8))
    assert bits[0.1] <= bits[0.01] <= bits[0.001] < 60
