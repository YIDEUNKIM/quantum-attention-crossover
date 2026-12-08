"""Minimal reproductions of the gate hash problem. No other project file is needed.

lightning_gpu() needs one GPU and shows three ways in which lightning.gpu silently applies the wrong dense gate.
execution_cache() needs no GPU and shows the same hash collision returning the result of another circuit.
Every printed distance should be near zero. The expected output is in reproduce_output.txt next to this file.
"""
import numpy as np
import pennylane as qml

rng = np.random.default_rng(0)


def equal_corner_unitary(wires):
    """A unitary with identity in its first and last three rows and columns, so U and U^T print the same abbreviated."""
    size = 2**wires
    u = np.eye(size)
    u[3:-3, 3:-3] = np.linalg.qr(rng.standard_normal((size - 6, size - 6)))[0]
    return u


def rotation(angle):
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


def state(device_name, make_gates, wires, dtype=np.complex128):
    @qml.qnode(qml.device(device_name, wires=wires, c_dtype=dtype))
    def circuit():
        for wire in range(wires):
            qml.RY(0.3 + 0.2 * wire, wires=wire)
        make_gates()
        return qml.state()

    return np.asarray(circuit())


def gap(make_gates, wires, dtype=np.complex128):
    return np.linalg.norm(state("lightning.gpu", make_gates, wires, dtype) - state("lightning.qubit", make_gates, wires))


def find_float32_collision(samples=100_000):
    """Two different one-qubit rotations whose op.hash values round to the same float32."""
    seen = {}
    for angle in rng.uniform(0, 2 * np.pi, samples):
        value = qml.QubitUnitary(rotation(angle), wires=0).hash
        key = np.float32(value)
        if key in seen and seen[key][1] != value:
            return seen[key][0], angle
        seen[key] = (angle, value)
    raise RuntimeError("no collision found, try more samples")


def lightning_gpu():
    a, b = rotation(0.7), rotation(2.1)

    def two_adjoints():
        qml.adjoint(qml.QubitUnitary(a, wires=0))
        qml.adjoint(qml.QubitUnitary(b, wires=0))

    print("1. two different adjoints, one qubit, complex128:", gap(two_adjoints, 1))

    u = equal_corner_unitary(5)

    def colliding_hash():
        qml.QubitUnitary(u, wires=range(5))
        qml.QubitUnitary(u.T, wires=range(5))

    same_hash = qml.QubitUnitary(u, wires=range(5)).hash == qml.QubitUnitary(u.T, wires=range(5)).hash
    print("2. same op.hash for U and U^T:", same_hash, "matrix difference:", np.linalg.norm(u - u.T))
    print("   U then U^T, five qubits, complex128:", gap(colliding_hash, 5))

    first, second = find_float32_collision()

    def rounded_hash():
        qml.QubitUnitary(rotation(first), wires=0)
        qml.QubitUnitary(rotation(second), wires=0)

    print("3. two rotations with different hashes, one qubit, complex64:", gap(rounded_hash, 1, np.complex64))
    print("   the same two rotations, complex128:", gap(rounded_hash, 1))


def execution_cache():
    u = equal_corner_unitary(5)
    layer = [qml.RY(0.3 + 0.2 * wire, wires=wire) for wire in range(5)]
    tapes = [qml.tape.QuantumScript(layer + [qml.QubitUnitary(m, wires=range(5))], [qml.state()]) for m in (u, u.T)]
    device = qml.device("default.qubit", wires=5)
    correct = qml.execute(tapes[1:], device, cache=False)[0]
    gates = [tape.operations[-1] for tape in tapes]
    print("same tape hash:", tapes[0].hash == tapes[1].hash, "qml.equal of the two gates:", qml.equal(*gates))
    print("4. one batch with cache=True:", np.linalg.norm(qml.execute(tapes, device, cache=True)[1] - correct))
    cache = {}
    qml.execute(tapes[:1], device, cache=cache)
    print("   a shared cache dict:", np.linalg.norm(qml.execute(tapes[1:], device, cache=cache)[0] - correct))


if __name__ == "__main__":
    execution_cache()
    lightning_gpu()
