"""Check of the proposed fix: send provided matrices through the "Matrix" branch of the C++ layer, which has no cache."""
import numpy as np
import pennylane as qml
from pennylane_lightning.lightning_gpu._state_vector import LightningGPUStateVector

rng = np.random.default_rng(0)


def through_matrix_branch(matrices, wires, dtype):
    state = LightningGPUStateVector(num_wires=wires, dtype=dtype).state_vector
    for wire in range(wires):
        state.RY([wire], False, [0.3 + 0.2 * wire])
    for matrix in matrices:
        state.apply("Matrix", list(range(wires)), False, [], np.asarray(matrix, dtype=dtype).ravel(order="C"))
    output = np.zeros(2**wires, dtype=dtype)
    state.DeviceToHost(output, False)
    return output


def exact(matrices, wires):
    device = qml.device("lightning.qubit", wires=wires, c_dtype=np.complex128)
    layer = [qml.RY(0.3 + 0.2 * wire, wires=wire) for wire in range(wires)]
    gates = [qml.QubitUnitary(matrix, wires=range(wires)) for matrix in matrices]
    return np.asarray(qml.execute([qml.tape.QuantumScript(layer + gates, [qml.state()])], device)[0])


def rotation(angle):
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


u = np.eye(32)
u[3:-3, 3:-3] = np.linalg.qr(rng.standard_normal((26, 26)))[0]
cases = {
    "two different one-qubit gates, complex128": ([rotation(0.7), rotation(2.1)], 1, np.complex128),
    "U and U^T, five qubits, complex128": ([u, u.T], 5, np.complex128),
    "U and U^T, five qubits, complex64": ([u, u.T], 5, np.complex64),
    "two different one-qubit gates, complex64": ([rotation(0.7), rotation(2.1)], 1, np.complex64),
}
for label, (matrices, wires, dtype) in cases.items():
    print(f"{label:44s} distance {np.linalg.norm(through_matrix_branch(matrices, wires, dtype) - exact(matrices, wires)):.2e}")
