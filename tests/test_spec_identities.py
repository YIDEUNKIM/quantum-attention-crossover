"""Numerical checks of the arXiv:2402.16714v3 identities that docs/spec.md relies on."""
import math

import numpy as np
from numpy.linalg import norm

rng = np.random.default_rng(0)
N, n = 4, 2
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)


def kron_all(*ops):
    out = np.eye(1)
    for op in ops:
        out = np.kron(out, op)
    return out


def dilation(a):
    """Return (alpha, U), where U is an (alpha, 1, 0)-encoding of `a` with the ancilla as leading qubit."""
    alpha = 1.5 * norm(a, 2)
    u, s, vh = np.linalg.svd(a / alpha)
    c = np.diag(np.sqrt(1 - s**2))
    block = np.block([[u @ np.diag(s) @ vh, u @ c @ vh], [u @ c @ vh, -u @ np.diag(s) @ vh]])
    return alpha, block


def xor_permutation():
    """P = sum_ij |i><i| ⊗ |i xor j><j|, the n-CNOT layer of Theorem S5."""
    p = np.zeros((N**2, N**2))
    for i in range(N):
        for j in range(N):
            p[i * N + (i ^ j), i * N + j] = 1
    return p


def test_dilation_is_unitary_block_encoding():
    a = rng.normal(size=(N, N))
    alpha, u = dilation(a)
    assert norm(u @ u.T - np.eye(2 * N)) < 1e-12
    assert norm(alpha * u[:N, :N] - a) < 1e-12


def test_c4_hadamard_block():
    a1, a2 = rng.normal(size=(2, N, N))
    p = xor_permutation()
    block = (p @ np.kron(a1, a2) @ p.T)[:: N, :][:, :: N]  # <0^n| on the second register, both sides
    assert norm(block - a1 * a2) < 1e-12


def test_theorem_s5_alpha_multiplies():
    a1, a2 = rng.normal(size=(2, N, N))
    alpha1, u1 = dilation(a1)
    alpha2, u2 = dilation(a2)
    # Register order: anc1, sys1, anc2, sys2, then swap to anc1, anc2, sys1, sys2.
    swap = np.zeros((4 * N**2, 4 * N**2))
    for a in range(2):
        for s1 in range(N):
            for b in range(2):
                for s2 in range(N):
                    swap[(a * 2 + b) * N**2 + s1 * N + s2, (a * N + s1) * 2 * N + b * N + s2] = 1
    w = swap @ np.kron(u1, u2) @ swap.T
    p = np.kron(np.eye(4), xor_permutation())
    full = p @ w @ p.T
    # Project every ancilla and the second system register onto zero.
    block = full[: N**2, : N**2][:: N, :][:, :: N]
    assert norm(alpha1 * alpha2 * block - a1 * a2) < 1e-12


def test_c9_all_ones_matrix():
    hn = kron_all(H, H)
    reflect = np.eye(N) - 2 * np.outer(np.eye(N)[0], np.eye(N)[0])
    assert norm(N / 2 * (np.eye(N) - hn @ reflect @ hn) - np.ones((N, N))) < 1e-12


def test_c11_single_row_of_ones_has_alpha_sqrt_n():
    j = 2
    hn = kron_all(H, H)
    reflect = np.eye(N) - 2 * np.outer(np.eye(N)[0], np.eye(N)[0])
    u_j = np.eye(N)[[j, 1, 0, 3]].T  # any unitary mapping |0> to |j>
    target = np.zeros((N, N))
    target[j] = 1
    assert norm(np.sqrt(N) / 2 * (u_j @ hn - u_j @ reflect @ hn) - target) < 1e-12
    assert math.isclose(norm(target, 2), np.sqrt(N))


def test_theorem_s8_success_amplitude_is_constant():
    """At the paper's scale, exp(A/2alpha) stays within e^(+-1/2), so Z_j >= N/e and the amplitude never vanishes."""
    for size in (16, 256, 4096):
        z = np.exp(rng.uniform(-1, 1, size)).sum()
        c_f = np.sqrt(size) + (np.exp(0.5) - 1)
        assert z >= size / math.e
        assert np.sqrt(z) / c_f > 0.5


def unitary_with_first_column(v):
    q, _ = np.linalg.qr(np.column_stack([v, rng.normal(size=(len(v), len(v) - 1))]))
    return q * np.sign(q[:, 0] @ v)


def controlled_state_preparation(unit_rows):
    """U|k>|0> = |k>|w_k>, the oracle shape of Definition B.3 in Rattew et al. (ICLR 2026)."""
    size, dim = unit_rows.shape
    u = np.zeros((size * dim, size * dim))
    for k, row in enumerate(unit_rows):
        u[k * dim : (k + 1) * dim, k * dim : (k + 1) * dim] = unitary_with_first_column(row)
    return u


def test_rattew_theorem1_holds_with_max_row_scaling():
    """D-14: the proof uses ||W||_2 <= 1 only for column norms <= 1, so c = max_k ||V_k|| is enough."""
    size, dim = 8, 4
    v = rng.normal(size=(size, dim))
    norms = norm(v, axis=1)
    c = norms.max()
    psi = rng.normal(size=size)
    psi /= norm(psi)

    u_psi = unitary_with_first_column(psi)
    s = np.sqrt(1 - (norms / c) ** 2)
    u_a = np.block([[np.diag(norms / c), np.diag(s)], [np.diag(s), -np.diag(norms / c)]])
    assert norm(u_a @ u_a.T - np.eye(2 * size)) < 1e-12

    start = np.zeros(size * dim)
    start[0] = 1
    state = controlled_state_preparation(v / norms[:, None]) @ np.kron(u_psi, np.eye(dim)) @ start
    projected = (np.kron(u_a, np.eye(dim)) @ np.concatenate([state, np.zeros(size * dim)]))[: size * dim]
    final = np.kron(u_psi.T, np.eye(dim)) @ projected
    assert norm(final[:dim] - psi**2 @ v / c) < 1e-12


def test_row_diagonal_encoding_has_row_scale():
    """D-14: (1, m + 1, 0)-encoding of diag((QK^T)_jk) / (||Q_j|| max_k ||K_k||), with no sqrt(N) or Frobenius factor."""
    size, dim = 8, 4
    keys = rng.normal(size=(size, dim))
    query = rng.normal(size=dim)
    norms = norm(keys, axis=1)
    u_k = controlled_state_preparation(keys / norms[:, None])
    u_q = unitary_with_first_column(query / norm(query))
    gram = (np.kron(np.eye(size), u_q.T) @ u_k)[:: dim, :][:, :: dim]  # data register projected on |0> both sides
    encoded = np.diag(norms / norms.max()) @ gram
    assert norm(encoded - np.diag(keys @ query) / (norm(query) * norms.max())) < 1e-12
    assert norm(encoded, 2) <= 1 + 1e-12


def test_paper_constants_flagged_in_decisions():
    """D-07: C_f sums 1/j! although exp(x/2) has coefficients 1/(2^j j!); (1/e)exp(1/2) breaks |f| <= 1/2 of Thm S4."""
    paper_sum = sum(1 / math.factorial(j) for j in range(1, 30))
    exact_sum = sum(0.5**j / math.factorial(j) for j in range(1, 30))
    assert math.isclose(paper_sum, math.e - 1)
    assert math.isclose(exact_sum, math.exp(0.5) - 1)
    assert math.exp(0.5) / math.e > 0.5
