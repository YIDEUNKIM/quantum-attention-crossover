"""Phase 0 install check: every planned package imports and the GPU backend agrees with CPU."""
import importlib

import numpy as np
import pennylane as qml
import pytest
import torch

N_QUBITS = 20  # 2^20 * 8 bytes = 8 MiB, far below the memory limit


@pytest.mark.parametrize(
    "name", ["torch", "pennylane", "pyqsp", "qualtran", "stim", "pymatching", "sinter", "transformers"]
)
def test_import(name):
    importlib.import_module(name)


def test_torch_sees_cuda():
    assert torch.cuda.is_available()
    assert torch.version.cuda.startswith("12.8")
    a = torch.randn(8, 4, device="cuda", dtype=torch.float32)
    assert torch.nn.functional.scaled_dot_product_attention(a, a, a).shape == a.shape


def _ghz_qft_state(device_name, c_dtype):
    dev = qml.device(device_name, wires=N_QUBITS, c_dtype=c_dtype)

    @qml.qnode(dev)
    def circuit():
        qml.Hadamard(0)
        for w in range(N_QUBITS - 1):
            qml.CNOT([w, w + 1])
        qml.QFT(wires=range(N_QUBITS))
        return qml.state()

    return np.asarray(circuit())


def test_gpu_matches_cpu():
    gpu = _ghz_qft_state("lightning.gpu", np.complex64)
    cpu = _ghz_qft_state("lightning.qubit", np.complex128)
    assert np.linalg.norm(gpu - cpu) < 1e-5  # L2, since single amplitudes are too small to discriminate


def test_stim_pymatching_decode():
    import pymatching
    import stim

    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=3, rounds=3, after_clifford_depolarization=1e-3
    )
    matching = pymatching.Matching.from_detector_error_model(circuit.detector_error_model(decompose_errors=True))
    det, obs = circuit.compile_detector_sampler(seed=0).sample(1000, separate_observables=True)
    assert (matching.decode_batch(det) != obs).mean() < 0.05


def test_pyqsp_phases():
    from pyqsp.angle_sequence import QuantumSignalProcessingPhases

    phases = QuantumSignalProcessingPhases(np.array([0.0, 0.5]), signal_operator="Wx")
    assert len(phases) == 2


def test_qualtran_costs():
    from qualtran.bloqs.basic_gates import Toffoli
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    assert get_cost_value(Toffoli(), QECGatesCost()).toffoli == 1
