"""The gate circuits must reproduce the L1 emulator, in double precision, on the smallest grid points."""
import math
import sys
from pathlib import Path

import numpy as np
import pennylane as qml
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/circuits"))
import l2_circuits as circuits  # noqa: E402
import run_l2  # noqa: E402

DEVICE = ("lightning.qubit", "complex128")
TOLERANCE = 1e-9
CASES = [("A1", 1), ("A1f", 1), ("A1f", 3), ("A2", 1), ("A2", 3), ("B", 1), ("B", 3), ("C", 1), ("C", 3)]


@pytest.mark.parametrize("route, k", CASES)
@pytest.mark.parametrize("mode", ["T_classical", "T_paper"])
def test_route_reproduces_the_emulator(route, k, mode):
    if route == "C" and mode == "T_paper":
        pytest.skip("route C is defined at the classical temperature only")
    case = run_l2.make_case(route, 4, 2, k, mode, 0)
    fields = run_l2.run_case(case, DEVICE)
    assert fields["final_status"] == "run"
    assert run_l2.largest_error(fields) < TOLERANCE
    assert fields["uses_A_circuit"] == pytest.approx(10 ** case.record["log10_uses_A"], rel=1e-6)
    assert fields["uses_V_circuit"] == pytest.approx(10 ** case.record["log10_uses_V"], rel=1e-6)


@pytest.mark.parametrize("route", ["A1", "A2", "B", "C"])
def test_route_reproduces_the_emulator_at_the_larger_size(route):
    case = run_l2.make_case(route, 8, 4, 1, "T_classical", 1)
    assert run_l2.largest_error(run_l2.run_case(case, DEVICE)) < TOLERANCE


def test_the_circuit_rejects_the_alternative_alpha_of_d02():
    """D-02: the output amplitude is ||G|| / (alpha_s alpha_w), not the same divided by sqrt(N)."""
    case = run_l2.make_case("A1", 4, 2, 1, "T_paper", 2)
    fields = run_l2.run_case(case, DEVICE)
    measured = fields["output_amplitude_l1"] + fields["output_amplitude_error"]
    assert measured == pytest.approx(fields["output_amplitude_l1"], abs=TOLERANCE)
    assert abs(measured - fields["output_amplitude_l1"] / math.sqrt(4)) > 0.01


def test_a1f_equals_a1_where_a1_can_run():
    """D-03: two independent copies give the same output and uses as the full circuit."""
    direct = run_l2.make_case("A1", 4, 2, 1, "T_classical", 1)
    split = run_l2.make_case("A1f", 4, 2, 1, "T_classical", 1)
    a, b = run_l2.run_case(direct, DEVICE), run_l2.run_case(split, DEVICE)
    assert a["uses_A_circuit"] == b["uses_A_circuit"] and a["uses_V_circuit"] == b["uses_V_circuit"]
    assert run_l2.largest_error(a) < TOLERANCE and run_l2.largest_error(b) < TOLERANCE


def test_high_degree_window_polynomial_reproduces_the_emulator():
    window = run_l2.SETTINGS["window"]
    case = run_l2.make_case("C_window", window["N"], window["d"], 0, "T_classical", 0, window["entry_scale"])
    assert case.k >= 40  # a low degree would not test the window at all
    fields = run_l2.run_case(case, DEVICE)
    assert fields["final_status"] == "run" and run_l2.largest_error(fields) < 1e-7
    assert fields["uses_A_circuit"] == pytest.approx(10 ** case.record["log10_uses_A"], rel=1e-6)


def test_gpu_applies_every_large_dense_gate_of_a_circuit():
    """D-19: without full printing, lightning.gpu reapplies a cached 32 x 32 gate whose hash collides with its adjoint."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    case = run_l2.make_case("A2", 8, 2, 1, "T_paper", 0)
    allocator = circuits.Allocator()
    state = run_l2.build_state(case, allocator, allocator.take(3))
    amplified, _ = circuits.amplify(state, 10.0 ** -case.record["log10_state_amp"], allocator.take(1)[0])
    forward = next(op for op in amplified.ops if op.id == "U_K")
    assert forward.hash == circuits.dagger(forward).hash, "the library fixed the collision, the workaround may be removed"
    gpu = circuits.simulate(amplified.ops, allocator.count, ("lightning.gpu", "complex128"))
    cpu = circuits.simulate(amplified.ops, allocator.count, DEVICE)
    assert np.linalg.norm(gpu - cpu) < 1e-12


def test_comparison_detects_a_wrong_polynomial():
    """Negative control: changing the exponent must appear as an amplitude and a direction error."""
    case = run_l2.make_case("C", 4, 2, 3, "T_classical", 0)
    wrong = run_l2.Case(**{**case.__dict__, "coefficients": run_l2.chebyshev_exp_coefficients(case.scale, 3)})
    assert run_l2.largest_error(run_l2.run_case(wrong, DEVICE)) > 1e-3


@pytest.mark.parametrize("amplitude", [0.9, 0.5, 0.2, 0.07])
def test_exact_amplification_reaches_success_one(amplitude):
    # The marked wire ends in |0> with amplitude cos(angle / 2), which equals the target amplitude.
    prepared = circuits.Prepared([qml.RY(2 * math.acos(amplitude), wires=1)], [0], [1])
    final, _ = circuits.amplify(prepared, amplitude, 2)
    state = circuits.projected(circuits.simulate(final.ops, 3, DEVICE), 3, final)
    assert np.linalg.norm(state) ** 2 == pytest.approx(1, abs=1e-9)


@pytest.mark.parametrize("coefficients", [[0.3, 0.2], [0.1, 0.2, 0.1, 0.3], [0.05, 0.3, -0.2, 0.1, 0.1, 0.05]])
def test_qsvt_implements_half_of_a_mixed_parity_polynomial_on_a_real_diagonal(coefficients):
    """Includes negative values of y, where the block is not positive semidefinite and parity keeps the sign correct."""
    coefficients = np.array(coefficients)
    values = np.array([0.7, -0.4, 0.2, -0.9])
    allocator = circuits.Allocator()
    system, ancilla = allocator.take(2), allocator.take(1)[0]
    block = [qml.QubitUnitary(circuits.diagonal_dilation(values), wires=[*system, ancilla], id="D")]
    prepared = circuits.qsvt_state(allocator, system, block, [ancilla], coefficients)
    state = circuits.projected(circuits.simulate(prepared.ops, allocator.count, DEVICE), allocator.count, prepared)
    expected = np.polynomial.chebyshev.chebval(values, coefficients) / (2 * math.sqrt(4))
    assert state == pytest.approx(expected, abs=1e-9)


def test_state_preparation_oracle_writes_each_row():
    rows = np.array([[3.0, 4.0], [1.0, 0.0], [0.0, -2.0], [1.0, 1.0]])
    matrix = circuits.state_preparation_per_row(rows)
    assert matrix.T @ matrix == pytest.approx(np.eye(8))
    for k, row in enumerate(rows):
        assert matrix[k * 2 : k * 2 + 2, k * 2] == pytest.approx(row / np.linalg.norm(row))
