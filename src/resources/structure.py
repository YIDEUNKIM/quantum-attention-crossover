"""Phase 3: the circuit structure of each route around its oracles, as built in src/circuits/l2_circuits.py.

The counts below reproduce the gate histograms of results/l2_comparison.csv, which tests/test_resources.py checks. Counts
are combined in log10, because the factors reach far beyond the float range. A CCZ-class gate counts as one Toffoli, and
a multi-controlled gate with c controls as c - 1, by the And ladder of Gidney 2018 as in Qualtran's MultiAnd.
"""
import math

from query_costs import Cost

COPIES = {"A1": 2, "A2": 1, "B": 1, "B_s16": 2, "C": 2, "B_window": 1, "C_window": 2}
QSVT_ROUTES = ("B", "B_s16", "B_window", "C", "C_window")
FIELDS = ("toffoli", "t", "rotations", "depth")


def ladder_uses(degree):
    return 2 ** (int(math.log2(degree)) + 1) - 1


def multi_control(controls):
    """One multi-controlled X or Z. The And ladder has a tree layout, so its depth is logarithmic."""
    if controls < 2:
        return Cost()
    return Cost(toffoli=controls - 1, depth=math.ceil(math.log2(controls)))


def log10_of(value):
    return math.log10(value) if value > 0 else -math.inf


def add_log10(*values):
    top = max(values)
    if top == -math.inf:
        return top
    return top + math.log10(sum(10.0 ** (value - top) for value in values if value - top > -300))


def combine(log_factor, log_unit, log_reflection):
    """log10 of F unit + (F - 1) / 2 reflection, with F = 2r + 1 given by its log10, and the terms given by theirs."""
    if log_factor <= 0:
        return log_unit
    log_half = math.log10((10.0**log_factor - 1) / 2) if log_factor < 15 else log_factor - math.log10(2)
    return add_log10(log_factor + log_unit, log_half + log_reflection)


def amplified(log_factor, unit, reflection):
    """Cost of an amplified preparation in log10, field by field. An extra rotation lowers the amplitude once per unit."""
    if log_factor > 0:
        unit = unit + Cost(rotations=1)
    return {field: combine(log_factor, log10_of(getattr(unit, field)), log10_of(getattr(reflection, field))) for field in FIELDS}


def register_sizes(route, n, m, k, a):
    """Qubits of the route: output wires, marked wires of the state, and of the whole output, without amplification.

    a is the ancilla count of one matrix encoding: 1 for the dense oracles of L2 and n + 2 for Lemma S11.
    """
    a0 = 2 * a
    if route in ("A1", "A2"):
        index = math.ceil(math.log2(k + 1))
        state_marked = index + 1 + k * a0 + (k - 1) * n
        return {"state_output": n, "state_marked": state_marked, "output": n, "extra_copy": state_marked + n, "value_ancillas": a}
    if route in ("B", "B_s16", "B_window"):
        state_marked = n + a0 + 2
        return {"state_output": n, "state_marked": state_marked, "output": n, "extra_copy": state_marked + n, "value_ancillas": a}
    state_marked = m + 3  # route C: data register, key norm dilation, signal, parity
    return {"state_output": n, "state_marked": state_marked, "output": m, "extra_copy": 0, "value_ancillas": 1}


def logical_qubits(route, n, m, k, a, state_rounds, output_rounds):
    """Qubits of the route without the work space of the oracles. Equals src/circuits/qubit_budget.py plus amplification."""
    sizes = register_sizes(route, n, m, k, a)
    amplification = (state_rounds > 0) * COPIES[route] + (output_rounds > 0) * 1
    if route.startswith("C"):  # the inverse of the state reuses its ancillas
        amplification = (state_rounds > 0) * 1 + (output_rounds > 0) * 1
        return sizes["state_output"] + sizes["output"] + sizes["state_marked"] + 1 + amplification
    return sizes["state_output"] + sizes["state_marked"] + sizes["extra_copy"] * (COPIES[route] - 1) + a + amplification


def unit_cost(route, n, m, k, a, oracle, controlled_oracle):
    """One use of the softmax state before amplification, with one Taylor LCU or QSVT of degree k, oracles included."""
    if route in ("A1", "A2"):
        index = math.ceil(math.log2(k + 1))
        conditions = Cost(toffoli=2 * ((k - 1) * n + (k if k > 1 else 0)), depth=2 * ((k - 1) + (k if k > 1 else 0)))
        constant_branch = Cost(toffoli=max(index - 1, 0), t=2 * n, depth=max(index - 1, 0) + 2 * n)
        return ladder_uses(k) * controlled_oracle + conditions + constant_branch + Cost(rotations=2 * (2**index - 1))
    if route in QSVT_ROUTES:
        projector = m + 1 if route.startswith("C") else n + 2 * a
        phases = Cost(rotations=2 * (2 * k + 1)) + 2 * (k + 1) * multi_control(projector)
        controlled_block = Cost(toffoli=n, depth=n) if route.startswith("B") else Cost()  # the COPY layer of Theorem S7
        return (k - 1) * oracle + controlled_oracle + phases + controlled_block
    raise ValueError(route)


def reflections(route, n, m, k, a, state_rounds, output_rounds):
    """Reflection costs: about the marked state and about all zeros, for the state and for the output."""
    sizes = register_sizes(route, n, m, k, a)
    state_extra = 1 if state_rounds > 0 else 0
    marked = sizes["state_marked"] + state_extra
    state = multi_control(marked - 1) + multi_control(marked + sizes["state_output"] - 1)
    if route.startswith("C"):
        output_marked = n + marked + 1  # index register, state ancillas, value norm dilation
    elif COPIES[route] == 2:
        output_marked = 2 * marked + n + sizes["value_ancillas"]  # both copies, the second system, V ancillas
    else:
        output_marked = marked + sizes["value_ancillas"]
    output_marked += 1 if output_rounds > 0 else 0
    output = multi_control(output_marked - 1) + multi_control(output_marked + sizes["output"] - 1)
    return state, output


def total_for_output(route, n, m, k, a, state_rounds, output_rounds, log10_state_factor, log10_output_factor, oracle, controlled_oracle, value):
    """Return log10 of the cost of one amplified output, of one output before its amplification, and the reflection."""
    unit = unit_cost(route, n, m, k, a, oracle, controlled_oracle)
    state_reflection, output_reflection = reflections(route, n, m, k, a, state_rounds, output_rounds)
    state = amplified(log10_state_factor, unit, state_reflection)
    prepare = {field: add_log10(math.log10(COPIES[route]) + state[field], log10_of(getattr(value, field))) for field in FIELDS}
    extra = Cost(rotations=1) if log10_output_factor > 0 else Cost()
    final = {
        field: combine(
            log10_output_factor,
            add_log10(prepare[field], log10_of(getattr(extra, field))),
            log10_of(getattr(output_reflection, field)),
        )
        for field in FIELDS
    }
    return final, prepare, output_reflection
