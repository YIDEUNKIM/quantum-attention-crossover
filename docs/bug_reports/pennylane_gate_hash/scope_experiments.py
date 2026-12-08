"""Scope of the gate hash problem in PennyLane and lightning.gpu. Run with one visible GPU and PYTHONHASHSEED fixed.

Every experiment compares a state with lightning.qubit in double precision, which has no gate cache. A distance near
zero is correct. Results go to scope_results.json next to this file.
"""
import importlib.metadata as metadata
import itertools
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import pennylane as qml

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(0)
KINDS = {"complex64": np.complex64, "complex128": np.complex128}


def orthogonal(size):
    return np.linalg.qr(rng.standard_normal((size, size)))[0]


def equal_corners(wires):
    """A unitary whose first and last three rows and columns are those of the identity."""
    size = 2**wires
    matrix = np.eye(size)
    matrix[3:-3, 3:-3] = orthogonal(size - 6)
    return matrix


def input_layer(wires):
    """Spread the state over all basis states, because a matrix with identity corners leaves |0...0> unchanged."""
    return [qml.RY(0.3 + 0.17 * wire, wires=wire) for wire in range(wires)]


def state(device_name, dtype, ops, wires):
    device = qml.device(device_name, wires=wires, c_dtype=KINDS[dtype])
    tape = qml.tape.QuantumScript(input_layer(wires) + ops, [qml.state()])
    return np.asarray(qml.execute([tape], device)[0])


def distance(ops, wires, dtype="complex128"):
    return float(np.linalg.norm(state("lightning.gpu", dtype, ops, wires) - state("lightning.qubit", "complex128", ops, wires)))


def size_threshold():
    """Dense gates with equal corners, against the number of wires."""
    rows = []
    for wires in range(3, 9):
        u = equal_corners(wires)
        first, second = qml.QubitUnitary(u, wires=range(wires)), qml.QubitUnitary(u.T, wires=range(wires))
        rows.append(
            {
                "wires": wires, "elements": u.size, "matrix_difference": float(np.linalg.norm(u - u.T)),
                "hash_equal": first.hash == second.hash, "gap_complex128": distance([first, second], wires),
                "gap_complex64": distance([first, second], wires, "complex64"),
            }
        )  # fmt: skip
    return rows


def random_matrices_do_not_collide():
    """Dense gates without shared corners: a large matrix alone is not enough."""
    u = orthogonal(2**6)
    first, second = qml.QubitUnitary(u, wires=range(6)), qml.QubitUnitary(u.T, wires=range(6))
    return {"hash_equal": first.hash == second.hash, "gap": distance([first, second], 6)}


def other_cached_operations():
    """The other classes in gate_cache_needs_hash that carry a large array."""
    rows = {}
    first_diagonal, second_diagonal = np.ones(2**11, dtype=complex), np.ones(2**11, dtype=complex)
    first_diagonal[3:-3] = np.exp(1j * rng.uniform(0, 6, 2**11 - 6))
    second_diagonal[3:-3] = np.exp(1j * rng.uniform(0, 6, 2**11 - 6))
    wires = list(range(11))
    a, b = qml.DiagonalQubitUnitary(first_diagonal, wires=wires), qml.DiagonalQubitUnitary(second_diagonal, wires=wires)
    rows["DiagonalQubitUnitary, 11 wires"] = {"hash_equal": a.hash == b.hash, "gap": distance([a, b], 11)}
    base = equal_corners(5)
    a = qml.ControlledQubitUnitary(base, wires=[0, 1, 2, 3, 4, 5])
    b = qml.ControlledQubitUnitary(base.T, wires=[0, 1, 2, 3, 4, 5])
    rows["ControlledQubitUnitary, 5 target wires"] = {"hash_equal": a.hash == b.hash, "gap": distance([a, b], 6)}
    block = np.zeros((32, 32))
    block[3:-3, 3:-3] = 0.5 * orthogonal(26)
    a, b = qml.BlockEncode(block, wires=range(6)), qml.BlockEncode(block.T, wires=range(6))
    rows["BlockEncode, 32 x 32 block"] = {"hash_equal": a.hash == b.hash, "gap": distance([a, b], 6)}
    return rows


def persistence_across_executions():
    """The cache belongs to the state vector of the device, so a collision can link separate circuits."""
    u = equal_corners(5)
    device = qml.device("lightning.gpu", wires=5, c_dtype=np.complex128)
    reference = qml.device("lightning.qubit", wires=5, c_dtype=np.complex128)
    tapes = [qml.tape.QuantumScript(input_layer(5) + [qml.QubitUnitary(m, wires=range(5))], [qml.state()]) for m in (u, u.T)]
    first = np.asarray(qml.execute(tapes[:1], device)[0])
    second = np.asarray(qml.execute(tapes[1:], device)[0])
    correct = np.asarray(qml.execute(tapes[1:], reference)[0])
    fresh = np.asarray(qml.execute(tapes[1:], qml.device("lightning.gpu", wires=5, c_dtype=np.complex128))[0])
    return {
        "second_circuit_gap": float(np.linalg.norm(second - correct)), "second_minus_first": float(np.linalg.norm(second - first)),
        "correct_minus_first": float(np.linalg.norm(correct - first)), "fresh_device_gap": float(np.linalg.norm(fresh - correct)),
    }  # fmt: skip


def adjoint_wrappers():
    """qml.adjoint gives an Adjoint class outside gate_cache_needs_hash, whose cache key has an empty parameter list."""
    rows = {}
    for wires in (1, 2, 3):
        u, w = orthogonal(2**wires), orthogonal(2**wires)
        ops = [qml.adjoint(qml.QubitUnitary(u, wires=range(wires))), qml.adjoint(qml.QubitUnitary(w, wires=range(wires)))]
        rows[f"QubitUnitary, {wires} wires"] = {"class": type(ops[0]).__name__, "gap": distance(ops, wires)}
    wires = 2
    rows["DiagonalQubitUnitary"] = {
        "gap": distance(
            [qml.adjoint(qml.DiagonalQubitUnitary(np.exp(1j * rng.uniform(0, 6, 4)), wires=range(2))) for _ in range(2)], wires
        )
    }
    rows["BlockEncode"] = {
        "gap": distance([qml.adjoint(qml.BlockEncode(0.4 * orthogonal(2), wires=range(2))) for _ in range(2)], wires)
    }
    u, w = orthogonal(2), orthogonal(2)
    for label, dtype in (("complex64", "complex64"), ("complex128", "complex128")):
        rows[f"one wire, one adjoint gate only, {label}"] = {"gap": distance([qml.adjoint(qml.QubitUnitary(u, wires=0))], 1, dtype)}
        rows[f"one wire, two adjoint gates, {label}"] = {
            "gap": distance([qml.adjoint(qml.QubitUnitary(u, wires=0)), qml.adjoint(qml.QubitUnitary(w, wires=0))], 1, dtype)
        }
    forward = qml.QubitUnitary(w, wires=0)
    rows["adjoint then plain QubitUnitary"] = {"gap": distance([qml.adjoint(qml.QubitUnitary(u, wires=0)), forward], 1)}
    rows["same matrix twice, adjoint"] = {"gap": distance([qml.adjoint(qml.QubitUnitary(u, wires=0))] * 2, 1)}

    # The same matrix adjoint on another wire: the cached matrix is correct, so only the matrix decides the result.
    rows["same matrix on two wires"] = {
        "gap": distance([qml.adjoint(qml.QubitUnitary(u, wires=0)), qml.adjoint(qml.QubitUnitary(u, wires=1))], 2)
    }

    # Through qml.adjoint of a function, which is how an inverse circuit is usually written, and through a QNode.
    def block(matrix):
        qml.QubitUnitary(matrix, wires=0)

    def qnode_state(name):
        @qml.qnode(qml.device(name, wires=1, c_dtype=np.complex128))
        def circuit():
            qml.RY(0.4, wires=0)
            qml.adjoint(block)(u)
            qml.adjoint(block)(w)
            return qml.state()

        return np.asarray(circuit())

    rows["qml.adjoint of a function, in a QNode"] = {"gap": float(np.linalg.norm(qnode_state("lightning.gpu") - qnode_state("lightning.qubit")))}

    # Across circuits on one device: the first adjoint gate of a process decides the later ones.
    device = qml.device("lightning.gpu", wires=1, c_dtype=np.complex128)
    reference = qml.device("lightning.qubit", wires=1, c_dtype=np.complex128)
    tapes = [qml.tape.QuantumScript([qml.RY(0.4, wires=0), qml.adjoint(qml.QubitUnitary(m, wires=0))], [qml.state()]) for m in (u, w)]
    qml.execute(tapes[:1], device)
    rows["second circuit on one device"] = {"gap": float(np.linalg.norm(np.asarray(qml.execute(tapes[1:], device)[0]) - np.asarray(qml.execute(tapes[1:], reference)[0])))}
    return rows


def other_matrix_fallbacks():
    """Other classes that reach the matrix path, with two different values on the same wires."""
    u, w = orthogonal(2), orthogonal(2)
    theta = rng.uniform(-1, 1, (2, 3))
    cases = {
        "qml.pow of QubitUnitary": [qml.pow(qml.QubitUnitary(u, wires=0), 2), qml.pow(qml.QubitUnitary(w, wires=0), 2)],
        "qml.exp of PauliX": [qml.exp(qml.X(0), 0.3j), qml.exp(qml.X(0), 1.1j)],
        "qml.SpecialUnitary": [qml.SpecialUnitary(theta[0], wires=0), qml.SpecialUnitary(theta[1], wires=0)],
        "adjoint of qml.SpecialUnitary": [qml.adjoint(qml.SpecialUnitary(theta[0], wires=0)), qml.adjoint(qml.SpecialUnitary(theta[1], wires=0))],
        "qml.prod of QubitUnitary and PauliZ": [qml.prod(qml.QubitUnitary(u, wires=0), qml.Z(0)), qml.prod(qml.QubitUnitary(w, wires=0), qml.Z(0))],
        "qml.ctrl of QubitUnitary": [qml.ctrl(qml.QubitUnitary(u, wires=1), 0), qml.ctrl(qml.QubitUnitary(w, wires=1), 0)],
        "adjoint of qml.ctrl of QubitUnitary": [qml.adjoint(qml.ctrl(qml.QubitUnitary(u, wires=1), 0)), qml.adjoint(qml.ctrl(qml.QubitUnitary(w, wires=1), 0))],
    }
    rows = {}
    for label, ops in cases.items():
        try:
            rows[label] = {"class": type(ops[0]).__name__, "gap": distance(ops, 2)}
        except Exception as error:  # a class the device refuses is a loud failure, which is not this bug
            rows[label] = {"class": type(ops[0]).__name__, "error": f"{type(error).__name__}: {str(error)[:90]}"}
    return rows


def parametric_sweep():
    """Two different parameters of the same class on the same wires, for classes with parameters."""
    classes = {
        qml.RX: 1, qml.RY: 1, qml.RZ: 1, qml.PhaseShift: 1, qml.U1: 1, qml.CRX: 2, qml.CRY: 2, qml.CRZ: 2, qml.CPhase: 2,
        qml.IsingXX: 2, qml.IsingYY: 2, qml.IsingZZ: 2, qml.IsingXY: 2, qml.PSWAP: 2, qml.SingleExcitation: 2,
        qml.SingleExcitationPlus: 2, qml.SingleExcitationMinus: 2, qml.DoubleExcitation: 4, qml.DoubleExcitationPlus: 4,
        qml.DoubleExcitationMinus: 4, qml.OrbitalRotation: 4, qml.FermionicSWAP: 2,
    }  # fmt: skip
    rows = {}
    for gate, wires in classes.items():
        ops = [gate(0.37, wires=range(wires)), gate(1.21, wires=range(wires))]
        rows[gate.__name__] = distance(ops, wires + 1)
    for gate, wires, count in ((qml.Rot, 1, 3), (qml.U2, 1, 2), (qml.U3, 1, 3), (qml.CRot, 2, 3)):
        ops = [gate(*[0.37] * count, wires=range(wires)), gate(*[1.21] * count, wires=range(wires))]
        rows[gate.__name__] = distance(ops, wires + 1)
    return {"largest_gap": max(rows.values()), "classes_above_1e-6": {k: v for k, v in rows.items() if v > 1e-6}, "classes": len(rows)}


def float_rounding(samples=200_000):
    """The cache key is float32(op.hash) on complex64, so different hashes can map to one key, even on one wire."""
    keys, pairs = defaultdict(list), []
    angles = rng.uniform(0, 2 * np.pi, samples)
    for index, angle in enumerate(angles):
        matrix = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        value = qml.QubitUnitary(matrix, wires=0).hash
        key = float(np.float32(value))
        for other, other_value in keys[key]:
            if other_value != value:
                pairs.append((other, index))
        keys[key].append((index, value))
    total_pairs = samples * (samples - 1) / 2
    probability = len(pairs) / total_pairs
    example = {}
    for first, second in pairs[:5]:
        ops = [
            qml.QubitUnitary(np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]), wires=0)
            for a in (angles[first], angles[second])
        ]
        example = {
            "angles": [float(angles[first]), float(angles[second])], "hash_equal": ops[0].hash == ops[1].hash,
            "gap_complex64": distance(ops, 1, "complex64"), "gap_complex128": distance(ops, 1),
        }  # fmt: skip
        if example["gap_complex64"] > 1e-3:
            break
    expected = {str(n): n * (n - 1) / 2 * probability for n in (100, 1_000, 10_000)}
    return {"samples": samples, "colliding_pairs": len(pairs), "probability_per_pair": probability, "expected_collisions": expected, "example": example}


def execution_cache():
    """QuantumScript.hash comes from op.hash, and the execution cache returns results by that hash, on any device."""
    u = equal_corners(5)
    layer = input_layer(5)
    tapes = [qml.tape.QuantumScript(layer + [qml.QubitUnitary(m, wires=range(5))], [qml.state()]) for m in (u, u.T)]
    rows = {"tape_hash_equal": tapes[0].hash == tapes[1].hash}
    for name in ("default.qubit", "lightning.qubit"):
        device = qml.device(name, wires=5)
        correct = np.asarray(qml.execute(tapes[1:], device, cache=False)[0])
        first = np.asarray(qml.execute(tapes[:1], device, cache=False)[0])
        cache = {}
        qml.execute(tapes[:1], device, cache=cache)
        cached = np.asarray(qml.execute(tapes[1:], device, cache=cache)[0])
        rows[name] = {"gap_with_cache": float(np.linalg.norm(cached - correct)), "correct_minus_first": float(np.linalg.norm(correct - first))}

    device = qml.device("default.qubit", wires=5)
    correct = np.asarray(qml.execute(tapes[1:], device, cache=False)[0])
    batch = qml.execute(tapes, device, cache=True)
    rows["execute one batch, cache=True"] = {"gap": float(np.linalg.norm(np.asarray(batch[1]) - correct))}

    def body(matrix):
        input_layer(5)  # the operations queue themselves inside a QNode
        qml.QubitUnitary(matrix, wires=range(5))
        return qml.state()

    settings = {
        "QNode with a shared cache dict": {"cache": {}}, "QNode cache=True": {"cache": True},
        "QNode with default settings": {}, "QNode max_diff=2": {"max_diff": 2},
    }  # fmt: skip
    for label, kwargs in settings.items():
        node = qml.QNode(body, device, **kwargs)
        node(u)
        rows[f"{label}, second call"] = {"gap": float(np.linalg.norm(np.asarray(node(u.T)) - correct))}
    return rows


def workaround():
    u = equal_corners(5)
    ops = [qml.QubitUnitary(u, wires=range(5)), qml.QubitUnitary(u.T, wires=range(5))]
    without = distance(ops, 5)
    with np.printoptions(threshold=2**31):
        with_full_printing = distance(ops, 5)
    return {"gap_without": without, "gap_with_full_printing": with_full_printing}


def environment():
    query = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader", f"--id={os.environ.get('CUDA_VISIBLE_DEVICES', '0')}"]
    packages = ("pennylane", "pennylane-lightning", "pennylane-lightning-gpu", "custatevec-cu12", "numpy")
    return {
        "packages": {package: metadata.version(package) for package in packages},
        "gpu": subprocess.run(query, capture_output=True, text=True).stdout.strip(),
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
        "numpy_print_threshold": np.get_printoptions()["threshold"],
    }


def main():
    results = {"environment": environment()}
    for experiment in (
        size_threshold, random_matrices_do_not_collide, other_cached_operations, persistence_across_executions,
        adjoint_wrappers, other_matrix_fallbacks, parametric_sweep, execution_cache, workaround, float_rounding,
    ):  # fmt: skip
        results[experiment.__name__] = experiment()
        print(experiment.__name__, json.dumps(results[experiment.__name__], indent=1, default=str), flush=True)
    (HERE / "scope_results.json").write_text(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
