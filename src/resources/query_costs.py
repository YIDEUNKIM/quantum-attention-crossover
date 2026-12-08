"""Phase 3: logical cost of one oracle use, per data access model.

D2 comes from Qualtran bloqs. Qualtran has no bucket-brigade, so D1_active counts the controlled swaps of Jaques and
Rattew (Quantum 9, 1922, 2025), Section 5.3. D1_passive excludes the memory by definition and is an optimistic bound.
All counts are at the logical level. Toffoli counts every CCZ-class gate: And, Toffoli and controlled swap.
"""
import math
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import yaml
from qualtran.bloqs.data_loading.qroam_clean import QROAMClean
from qualtran.bloqs.data_loading.qrom import QROM
from qualtran.bloqs.rotations.phase_gradient import AddIntoPhaseGrad
from qualtran.resource_counting import QECGatesCost, QubitCount, get_cost_value

ROOT = Path(__file__).resolve().parents[2]
BRIGADE = yaml.safe_load((ROOT / "configs/assumptions.yaml").read_text())["resources"]["bucket_brigade"]
ACCESS_MODELS = ("D1_passive", "D1_active", "D2_qrom", "D2_select_swap")


@dataclass(frozen=True)
class Cost:
    """Toffoli-class gates, T gates, arbitrary rotations, and non-Clifford layers when run in sequence."""

    toffoli: float = 0.0
    t: float = 0.0
    rotations: float = 0.0
    depth: float = 0.0

    def __add__(self, other):
        return Cost(self.toffoli + other.toffoli, self.t + other.t, self.rotations + other.rotations, self.depth + other.depth)

    def __mul__(self, factor):
        return Cost(self.toffoli * factor, self.t * factor, self.rotations * factor, self.depth * factor)

    __rmul__ = __mul__


def address_bits(entries):
    return math.ceil(math.log2(entries)) if entries > 1 else 0


def from_bloq(bloq):
    gates = get_cost_value(bloq, QECGatesCost())
    return Cost(toffoli=gates.and_bloq + gates.toffoli + gates.cswap, t=gates.t, rotations=gates.rotation)


def bucket_brigade_cswaps(bits):
    """One bit of output: route in, read, and uncompute, on a tree of 2^bits leaves.

    Route in is 2 sum_{i=0}^{n-1} (n - i) 2^i = 2 (2^(n+1) - n - 2), the sum in Section 5.3, which is O(N) although the
    paper writes O(N log N). Reading applies the routing circuit once to every node.
    """
    per_node = BRIGADE["cswap_per_node"]
    route_in = per_node * (2 ** (bits + 1) - bits - 2)
    read = per_node * (2**bits - 1)
    return 2 * (route_in + read)


@lru_cache(maxsize=None)
def lookup_and_unlookup(access, entries, width):
    """Load `width` bits of a table with `entries` words and uncompute them."""
    bits = address_bits(entries)
    if bits == 0:
        return Cost()
    if access == "D1_passive":
        return Cost(depth=2 * bits)
    if access == "D1_active":  # one tree per output bit, which matches 2(M - 1) routing qubits for M stored bits
        return Cost(toffoli=2 * width * bucket_brigade_cswaps(bits), depth=2 * BRIGADE["layers_per_address_bit"] * bits)
    if access == "D2_qrom":
        forward = from_bloq(QROM.build_from_bitsize(entries, width))
        return 2 * replace(forward, depth=forward.toffoli)
    if access == "D2_select_swap":
        bloq = QROAMClean.build_from_bitsize(entries, width)
        forward, backward = from_bloq(bloq), from_bloq(bloq.adjoint())
        # The swaps run in parallel, so the sequential part is the unary lookup, as in Section 5.4 of the same paper.
        return replace(forward, depth=forward.toffoli) + replace(backward, depth=backward.toffoli)
    raise ValueError(access)


@lru_cache(maxsize=None)
def stored_rotation(bits, controlled):
    """A rotation by a stored angle: one addition into a phase gradient, b - 2 Toffoli, as in Qualtran's state preparation.

    The control adds 2 Toffoli per rotation, which matches Qualtran's StatePreparationViaRotations with control_bitsize=1.
    """
    adder = from_bloq(AddIntoPhaseGrad(bits, bits))
    adder = replace(adder, depth=adder.toffoli)
    return adder + Cost(toffoli=2, depth=2) if controlled else adder


def tree_state(access, level_entries, leaves, bits, controlled):
    """Grover-Rudolph state preparation: per level, a lookup and a rotation. A last lookup loads the signs."""
    cost = lookup_and_unlookup(access, leaves, 1)
    for entries in level_entries:
        cost = cost + lookup_and_unlookup(access, entries, bits) + stored_rotation(bits, controlled)
    return cost


def per_row_states(access, n, m, bits, controlled):
    """U|k>|0> = |k>|row_k>, levels of N 2^i entries (Rattew et al. Definition B.3)."""
    return tree_state(access, [2 ** (n + i) for i in range(m)], 2 ** (n + m), bits, controlled)


def single_state(access, m, bits, controlled):
    """U|0> = |row>, levels of 2^i entries."""
    return tree_state(access, [2**i for i in range(m)], 2**m, bits, controlled)


def row_scale(access, n, bits, controlled):
    """One rotation per index, the diagonal encoding of the row norms."""
    return lookup_and_unlookup(access, 2**n, bits) + stored_rotation(bits, controlled)


def matrix_encoding(access, n, m, bits, controlled):
    """Lemma S11: the per-row states and the state over the rows. n and m may be padded sizes."""
    return per_row_states(access, n, m, bits, controlled) + single_state(access, n, bits, controlled)


def route_oracle(route, kind, access, n, m, bits, controlled, d_model_bits=None):
    """One use of the oracle counted as A in L1: U_Q dagger and U_K, or one row diagonal encoding for route C."""
    if route.startswith("C"):
        return (
            per_row_states(access, n, m, bits, controlled)
            + single_state(access, m, bits, controlled)
            + row_scale(access, n, bits, controlled)
        )
    if kind == "paper_product":  # S twice, W_q and W_k
        s = matrix_encoding(access, n, d_model_bits, bits, controlled)
        w = matrix_encoding(access, d_model_bits, m, bits, controlled)
        return 2 * s + 2 * w
    return 2 * matrix_encoding(access, n, m, bits, controlled)


def value_oracle(route, kind, access, n, m, bits, d_model_bits=None):
    """One use of the V step: the encoding of V, or U_V and diag(a) for route C."""
    if route.startswith("C"):
        return per_row_states(access, n, m, bits, False) + row_scale(access, n, bits, False)
    if kind == "paper_product":
        return matrix_encoding(access, n, d_model_bits, bits, False) + matrix_encoding(access, d_model_bits, m, bits, False)
    return matrix_encoding(access, n, m, bits, False)


def stored_words(route, kind, n, m, d_model_bits=None):
    """Words of table memory: Q, K, V for the direct encodings and route C, S and three W for the paper's construction."""
    if kind == "paper_product":
        return 2**n * 2**d_model_bits + 3 * 2**d_model_bits * 2**m
    return 3 * 2**n * 2**m


def work_qubits(access, n, m, bits):
    """Qubits of one lookup at the largest table, besides the registers of the route: data, adder, gradient, routing."""
    data_and_gradient = 3 * bits  # data register, phase gradient, adder carry
    entries = 2 ** (n + m)
    if access == "D2_qrom":
        return get_cost_value(QROM.build_from_bitsize(entries, bits), QubitCount()) + 2 * bits
    if access == "D2_select_swap":
        return get_cost_value(QROAMClean.build_from_bitsize(entries, bits), QubitCount()) + 2 * bits
    return data_and_gradient
