"""Phase 2-L2: gate circuits of the routes in docs/spec.md 5.2.

The input oracles are dense unitaries, tagged so that their uses can be counted. Everything else is built from gates:
the CNOT layer of the Hadamard product, the LCU, QSVT and amplitude amplification. Each builder returns the operations
of a state preparation A, with A|0> = amplitude |good>|output> + ..., together with its output and marked wires.
"""
import math
import sys
from dataclasses import dataclass

import numpy as np
import pennylane as qml
from numpy.polynomial.chebyshev import cheb2poly


class Allocator:
    def __init__(self):
        self.count = 0

    def take(self, size):
        wires = list(range(self.count, self.count + size))
        self.count += size
        return wires


@dataclass(frozen=True)
class Prepared:
    """A state preparation. Success means that every marked wire is |0>, which leaves the output on the output wires."""

    ops: list
    output: list
    marked: list

    @property
    def wires(self):
        return self.output + self.marked


def dagger(op):
    """An explicit inverse. qml.adjoint of a QubitUnitary is not safe on lightning.gpu (docs/bug_reports)."""
    if isinstance(op, qml.QubitUnitary):
        return qml.QubitUnitary(op.matrix().conj().T, wires=op.wires, id=op.id)
    return op.adjoint()


def inverse(ops):
    return [dagger(op) for op in reversed(ops)]


def controlled_matrix(matrix, pattern):
    """Dense unitary that applies `matrix` when the leading control qubits equal the pattern."""
    size, index = matrix.shape[0], int("".join(map(str, pattern)), 2)
    total = np.eye(size * 2 ** len(pattern))
    total[index * size : (index + 1) * size, index * size : (index + 1) * size] = matrix
    return total


def controlled(op, wire, value):
    if isinstance(op, qml.QubitUnitary):
        return qml.QubitUnitary(controlled_matrix(op.matrix(), [value]), wires=[wire, *op.wires], id=op.id)
    return qml.ctrl(op, control=wire, control_values=value)


def halmos(matrix):
    """Unitary whose top-left block on the leading ancilla is the matrix, which needs spectral norm at most 1."""
    u, s, vh = np.linalg.svd(matrix)
    c = np.sqrt(np.clip(1 - s**2, 0, None))
    return np.block([[u @ np.diag(s) @ vh, u @ np.diag(c) @ vh], [u @ np.diag(c) @ vh, -u @ np.diag(s) @ vh]])


def pad(matrix, size):
    padded = np.zeros((size, size))
    padded[: matrix.shape[0], : matrix.shape[1]] = matrix
    return padded


def reflection_to(vector):
    """Householder reflection, a real unitary with first column equal to the unit vector."""
    start = np.zeros(vector.size)
    start[0] = 1
    difference = vector - start
    squared = difference @ difference
    if squared < 1e-30:
        return np.eye(vector.size)
    return np.eye(vector.size) - 2 * np.outer(difference, difference) / squared


def state_preparation_per_row(rows):
    """U|k>|0> = |k>|row_k / ||row_k||>, the oracle of Definition B.3 in Rattew et al. (ICLR 2026)."""
    size, dim = rows.shape
    matrix = np.zeros((size * dim, size * dim))
    for k, row in enumerate(rows):
        matrix[k * dim : (k + 1) * dim, k * dim : (k + 1) * dim] = reflection_to(row / np.linalg.norm(row))
    return matrix


def diagonal_dilation(values):
    """Sum_k |k><k| ⊗ [[v_k, -s_k], [s_k, v_k]] with the ancilla last, an encoding of diag(v) with |v_k| <= 1."""
    size = values.size
    matrix = np.zeros((2 * size, 2 * size))
    for k, value in enumerate(values):
        s = math.sqrt(max(0.0, 1 - value**2))
        matrix[2 * k : 2 * k + 2, 2 * k : 2 * k + 2] = [[value, -s], [s, value]]
    return matrix


def phase_on_zero(wires):
    """Flip the sign of |0...0> on the wires."""
    head, rest = wires[0], wires[1:]
    if not rest:
        return [qml.X(head), qml.Z(head), qml.X(head)]
    return [qml.X(head), qml.ctrl(qml.Z(head), control=rest, control_values=[0] * len(rest)), qml.X(head)]


def rounds_for(amplitude):
    return max(0, math.ceil(math.pi / (4 * math.asin(min(amplitude, 1.0))) - 0.5))


def amplify(prepared, amplitude, extra):
    """Exact amplitude amplification with a known amplitude (Brassard et al. 2002, Theorem 4).

    An extra qubit lowers the amplitude to sin(pi / (2 (2r + 1))), so that r rounds reach success 1. Return the new
    preparation and r. The overall sign of the output is not tracked.
    """
    rounds = rounds_for(amplitude)
    if rounds == 0:
        return prepared, 0
    lowered = math.sin(math.pi / (2 * (2 * rounds + 1)))
    start = prepared.ops + [qml.RY(2 * math.acos(lowered / amplitude), wires=extra)]
    marked = prepared.marked + [extra]
    grover = phase_on_zero(marked) + inverse(start) + phase_on_zero(prepared.output + marked) + start
    return Prepared(start + grover * rounds, prepared.output, marked), rounds


def taylor_copy(allocator, system, query, keys, j, exponent, degree):
    """Theorem S6 and S8 on the column |j> of K Q^T: amplitude f(y_k) / C_f on |k>, with f the Taylor series of exp(a y).

    Hadamard powers of the slots are selected by an index register. The slot s is active for m > s, so the circuit uses
    the oracle `degree` times. Only degrees 1 and 3 are used in L2, where this equals the ladder count of Theorem S6.
    """
    if degree not in (1, 3):
        raise ValueError("L2 runs degrees 1 and 3 only")
    n = len(system)
    index = allocator.take(1 if degree == 1 else 2)
    flag = allocator.take(1)[0]
    slots = [allocator.take(2) + [system if s == 0 else allocator.take(n)] for s in range(degree)]
    weights = np.array([math.sqrt(2**n)] + [exponent**m / math.factorial(m) for m in range(1, degree + 1)])
    prepare_index = qml.MottonenStatePreparation(np.sqrt(weights / weights.sum()), wires=index).decomposition()
    conditions = [[index[0]]] if degree == 1 else [[flag], [index[0]], [index[0], index[1]]]
    j_bits = [(j >> (n - 1 - i)) & 1 for i in range(n)]
    hadamards = np.array([[1.0]])
    for _ in range(n):
        hadamards = np.kron(hadamards, np.array([[1, 1], [1, -1]]) / math.sqrt(2))
    flips = np.array([[1.0]])
    for bit in j_bits:
        flips = np.kron(flips, np.array([[0, 1], [1, 0]]) if bit else np.eye(2))
    constant = qml.QubitUnitary(controlled_matrix(hadamards @ flips, [0] * len(index)), wires=index + system, id="row_of_ones")
    set_flag = [] if degree == 1 else [qml.MultiControlledX(wires=[*index, flag], control_values=[0, 0]), qml.X(flag)]
    copies = [
        qml.MultiControlledX(wires=[*conditions[s], system[i], slots[s][2][i]], control_values=[1] * (len(conditions[s]) + 1))
        for s in range(1, degree)
        for i in range(n)
    ]
    size = 2**n
    u_q = halmos(pad(query.T, size)).T  # the adjoint of U_Q, real
    u_k = halmos(pad(keys, size))
    oracles = []
    for s, (a_q, a_k, slot_system) in enumerate(slots):
        pattern = [1] * len(conditions[s])
        oracles.append(qml.QubitUnitary(controlled_matrix(u_q.T, pattern), wires=[*conditions[s], a_q, *slot_system], id="U_Q"))
        oracles.append(qml.QubitUnitary(controlled_matrix(u_k, pattern), wires=[*conditions[s], a_k, *slot_system], id="U_K"))
    ops = [qml.X(system[i]) for i in range(n) if j_bits[i]]
    ops += prepare_index + [constant] + set_flag + copies + oracles + copies + inverse(set_flag) + inverse(prepare_index)
    marked = index + [flag] + [wire for a_q, a_k, _ in slots for wire in (a_q, a_k)]
    marked += [wire for _, _, slot_system in slots[1:] for wire in slot_system]
    return Prepared(ops, list(system), marked), float(weights.sum())


def even_and_odd(coefficients):
    even, odd = coefficients.copy(), coefficients.copy()
    even[1::2] = 0
    odd[0::2] = 0
    return even, odd


def qsvt_angles(chebyshev, degree):
    """Phases of the real polynomial with these Chebyshev coefficients, in the convention of qml.poly_to_angles."""
    if degree == 0:
        return [math.acos(chebyshev[0])]
    return list(qml.poly_to_angles(cheb2poly(chebyshev[: degree + 1]), "QSVT"))


def qsvt(block, projector, signal, parity, coefficients):
    """Block encoding of P(block) / 2 for a real P of mixed parity, on success of the projector, signal and parity wires.

    The signal qubit in |+> runs the phases and their negatives, which keeps the real part (Gilyen et al. 2019, Cor. 18).
    The parity qubit selects the even or odd phases, which is the factor 1/2 of Theorem S4. The two branches share every
    use of the block except the last, so the block is used `degree` times.
    """
    degree = len(coefficients) - 1
    high_value = degree % 2
    parts = even_and_odd(coefficients)
    high, low = qsvt_angles(parts[high_value], degree), qsvt_angles(parts[1 - high_value], degree - 1)
    flip = qml.MultiControlledX(wires=[*projector, signal], control_values=[0] * len(projector))
    ops = [qml.Hadamard(signal), qml.Hadamard(parity)]
    backward = inverse(block)
    for position in range(degree + 1):
        ops += [flip, qml.ctrl(qml.RZ(2 * high[degree - position], signal), parity, control_values=high_value)]
        if position < degree:
            ops.append(qml.ctrl(qml.RZ(2 * low[degree - 1 - position], signal), parity, control_values=1 - high_value))
        ops.append(flip)
        if position < degree:
            current = block if position % 2 == 0 else backward
            ops += [controlled(op, parity, high_value) for op in current] if position == degree - 1 else current
    return ops + [qml.Hadamard(signal), qml.Hadamard(parity)]


def amplitude_block(allocator, system, query, keys, j):
    """Theorem S7 with one oracle use: COPY, then the adjoint of U_row on the copy. The block is diag(y_k), real."""
    n, size = len(system), 2 ** len(system)
    copy = allocator.take(n)
    a_q, a_k = allocator.take(2)
    u_q, u_k = halmos(pad(query.T, size)).T, halmos(pad(keys, size))
    ops = [qml.CNOT([system[i], copy[i]]) for i in range(n)]
    ops += [qml.QubitUnitary(u_k.T, wires=[a_k, *copy], id="U_K"), qml.QubitUnitary(u_q, wires=[a_q, *copy], id="U_Q")]
    ops += [qml.X(copy[i]) for i in range(n) if (j >> (n - 1 - i)) & 1]
    return ops, copy + [a_q, a_k]


def row_block(allocator, index, query_row, keys):
    """Docs/spec.md 5.4, step 1: diag(y_k), y_k = Q_j K_k / (||Q_j|| max ||K||), with one use of U_K and of U_q."""
    m = int(math.log2(keys.shape[1]))
    data = allocator.take(m)
    ancilla = allocator.take(1)[0]
    norms = np.linalg.norm(keys, axis=1)
    ops = [
        qml.QubitUnitary(diagonal_dilation(norms / norms.max()), wires=[*index, ancilla], id="D_b"),
        qml.QubitUnitary(state_preparation_per_row(keys), wires=[*index, *data], id="U_K"),
        qml.QubitUnitary(reflection_to(query_row / np.linalg.norm(query_row)).T, wires=data, id="U_Q"),
    ]
    return ops, data + [ancilla]


def qsvt_state(allocator, system, block, projector, coefficients):
    """Apply P(block) / 2 to |+...+>: amplitude P(y_k) / (2 sqrt(N)) on |k>."""
    signal, parity = allocator.take(2)
    ops = [qml.Hadamard(wire) for wire in system] + qsvt(block, projector, signal, parity, coefficients)
    return Prepared(ops, list(system), projector + [signal, parity])


def apply_values(prepared, allocator, values, alpha):
    """Apply V^T / alpha on the output wires of a one-copy state (routes A2 and B)."""
    size = 2 ** len(prepared.output)
    ancilla = allocator.take(1)[0]
    oracle = qml.QubitUnitary(halmos(pad(values.T / alpha, size)), wires=[ancilla, *prepared.output], id="U_V")
    return Prepared(prepared.ops + [oracle], prepared.output, prepared.marked + [ancilla])


def hadamard_square_and_values(first, second, allocator, values, alpha):
    """Theorem S5 and S9 on two copies (route A1): amplitude sum_k psi_k^2 on |k>, then V^T / alpha."""
    size = 2 ** len(first.output)
    ancilla = allocator.take(1)[0]
    layer = [qml.CNOT([a, b]) for a, b in zip(first.output, second.output)]
    oracle = qml.QubitUnitary(halmos(pad(values.T / alpha, size)), wires=[ancilla, *first.output], id="U_V")
    marked = first.marked + second.marked + second.output + [ancilla]
    return Prepared(first.ops + second.ops + layer + [oracle], first.output, marked)


def theorem_1_output(state, allocator, values):
    """Rattew et al. Theorem 1 with max-row scaling (D-14): sum_k psi_k^2 V_k / c on the output register.

    The state is amplified to success 1, so its ancillas return to |0> and its inverse can reuse them.
    """
    m = int(math.log2(values.shape[1]))
    output = allocator.take(m)
    ancilla = allocator.take(1)[0]
    norms = np.linalg.norm(values, axis=1)
    middle = [
        qml.QubitUnitary(state_preparation_per_row(values), wires=[*state.output, *output], id="U_V"),
        qml.QubitUnitary(diagonal_dilation(norms / norms.max()), wires=[*state.output, ancilla], id="D_a"),
    ]
    return Prepared(state.ops + middle + inverse(state.ops), output, state.output + state.marked + [ancilla])


def projected(state, wire_count, prepared):
    """The output amplitudes on the success branch of a prepared state. Unused wires must be |0> as well."""
    tensor = state.reshape([2] * wire_count)
    selector = tuple(slice(None) if wire in prepared.output else 0 for wire in range(wire_count))
    order = np.argsort(np.argsort(prepared.output))
    return np.asarray(tensor[selector]).transpose(order).reshape(-1)


def simulate(ops, wire_count, device):
    """Return the final state.

    lightning.gpu caches dense gates by op.hash, which comes from str(matrix). numpy abbreviates arrays above its print
    threshold, so two different matrices of 32 x 32 or more can share a hash, and the GPU then silently reapplies the
    first one. Printing in full makes the hash depend on every entry. On complex64 the key is also rounded to float32,
    which this does not prevent, so a GPU result needs a CPU cross-check (docs/bug_reports/pennylane_gate_hash).
    """
    name, dtype = device
    kind = {"complex64": np.complex64, "complex128": np.complex128}[dtype]
    backend = qml.device(name, wires=wire_count, c_dtype=kind)
    with np.printoptions(threshold=sys.maxsize):
        return np.asarray(qml.execute([qml.tape.QuantumScript(ops, [qml.state()])], backend)[0])
