"""Logical qubit budget of candidate L2 circuits, from the ancilla counts in arXiv:2402.16714v3 and Rattew et al. 2026.

Routes:
  A1  Theorem S8 + S5 + S2: sqrt-softmax state, Hadamard square, then V (the paper's main route).
  A2  One copy of exp(A/alpha), then V. The output direction is unchanged; only valid for a single row.
  A1f A1 simulated as two independent copies: the ancillas of the copies are disjoint, so each copy runs
      alone and the Hadamard square is applied to the two post-selected outputs afterwards.
  B   QSVT of exp(x) on the diagonal encoding of Theorem S7, one copy, then V. Theorem S16 targets exp(x/2) and needs
      the Hadamard square, which doubles the copy. That route is B_s16 in docs/spec.md and is not budgeted here.
  C   Per-row route of docs/spec.md 5.4: QSVT on a per-row diagonal encoding, then Theorem 1 of Rattew et al.
"""
import csv
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
A_INPUT = 1  # Halmos dilation of Q, K and V; qml.BlockEncode uses one ancilla
BYTES_PER_AMPLITUDE = 8  # complex64


def state_copy_qubits(n, degree):
    """System + ancillas of one element-wise polynomial encoding (Theorem S6, with the LCU index counted)."""
    a_qk = 2 * A_INPUT
    lcu_index = math.ceil(math.log2(degree + 1))
    constant_term = 1  # ancilla of the single-row-of-ones encoding, Eq. (C.11)
    return degree * (a_qk + n) + lcu_index + constant_term


def route_c_qubits(n, m):
    """Index and output registers, one softmax-state ancilla set, and the value-norm dilation.

    The inverse of the state reuses its ancillas, because they return to |0> after exact amplification. The two wires of
    the amplifications are not included. Confirmed by the circuits of src/circuits/run_l2.py.
    """
    state_ancillas = m + 1 + 1 + 1  # Gram data register, key-norm dilation, QSVT signal, parity LCU
    return n + m + state_ancillas + 1


def budget(n, m, degree):
    copy = state_copy_qubits(n, degree)
    a_qk = 2 * A_INPUT
    return {
        "A1": 2 * copy + A_INPUT,
        "A2": copy + A_INPUT,
        "A1f": copy + A_INPUT,
        "B": 2 * n + a_qk + 2 + A_INPUT,  # system, copy, input ancillas, QSVT signal, parity LCU, as built in L2
        "C": route_c_qubits(n, m),
    }


def main():
    limits = yaml.safe_load((ROOT / "configs/assumptions.yaml").read_text())["memory"]
    rows = []
    for n in (2, 3):
        for m in (1, 2):
            for degree in (1, 3):
                for route, qubits in budget(n, m, degree).items():
                    gib = 2**qubits * BYTES_PER_AMPLITUDE / 2**30
                    rows.append(
                        {
                            "N": 2**n,
                            "d": 2**m,
                            "k": degree,
                            "route": route,
                            "qubits": qubits,
                            "complex64_GiB": round(gib, 6),
                            "fits": qubits <= limits["max_qubits"] and gib <= limits["max_statevector_gib"],
                        }
                    )
    with open(ROOT / "results/l2_qubit_budget.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if not row["fits"] or row["route"] == "C":
            print(row)


if __name__ == "__main__":
    main()
