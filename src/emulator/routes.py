"""L1 emulator of the routes in docs/spec.md 5.2. No circuit is built.

Each step computes its output directly and tracks the subnormalization, ancillas and oracle uses by the rules of
docs/spec.md 7. Logarithms are used throughout, because the amplification factors reach far beyond the float range.
The oracle "A" is one use of U_A for routes A and B, and one row diagonal encoding for route C.
"""
import math
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp, softmax

from polynomials import MAX_EXPONENT, WindowPolynomial, chebyshev_exp, taylor_exp

LOG10 = math.log(10)
PARITY_FACTOR = 2  # Theorem S4 requires |f| <= 1/2, which pays for the LCU of the two parities (D-07)
COPIES = {"A1": 2, "A2": 1, "B": 1, "B_s16": 2, "C": 2, "B_window": 1, "C_window": 2}  # two is the Hadamard square


def ladder_uses(degree):
    """U_A uses of all Hadamard powers up to the degree, built from the powers 2^j as in the proof of Theorem S6."""
    return 2 ** (int(math.log2(degree)) + 1) - 1


def log_amplification(log_amplitude):
    """log(2r + 1) for r = ceil(pi / (4 asin a) - 1/2) rounds, which assumes that the amplitude a is known."""
    if log_amplitude >= 0:
        return 0.0
    if log_amplitude < -20:
        return math.log(math.pi / 2) - log_amplitude
    rounds = max(0, math.ceil(math.pi / (4 * math.asin(math.exp(log_amplitude))) - 0.5))
    return math.log(2 * rounds + 1)


@dataclass(frozen=True)
class Row:
    """One row of attention. The prefix holds the keys and values that the row attends to."""

    scores: np.ndarray  # Q_j K_k, unscaled
    values: np.ndarray  # V_k
    n_eff: int  # size of the row encoding, 2^ceil(log2(j + 1)) with a causal mask (Corollary S1)
    query_norm: float
    key_norm_max: float
    d: int


def normalized_output(weights, values):
    output = weights @ values
    weight = float(np.linalg.norm(output))
    return output / weight, weight


def evaluate(state, log_state_constant, degree, state_uses, copies, row, log_alpha_v, truth):
    """Record the costs of one state: amplify it, apply V to its copies, and amplify the output."""
    peak = float(np.abs(state).max())
    scaled_norm = float(np.linalg.norm(state / peak))  # the plain norm underflows when the peak is very small
    log_state_amplitude = math.log(peak) + math.log(scaled_norm) - log_state_constant
    psi = state / peak / scaled_norm
    direction, weight = normalized_output(psi if copies == 1 else psi**2, row.values)
    log_output_amplitude = math.log(weight) - log_alpha_v
    state_factor = log_amplification(log_state_amplitude)
    output_factor = log_amplification(log_output_amplitude)
    log_no_amplification = log_alpha_v - copies * log_state_amplitude
    difference = direction - truth
    return {
        "k": degree,
        "error_l2": float(np.linalg.norm(difference)),
        "error_linf": float(np.abs(difference).max()),
        "log10_state_constant": log_state_constant / LOG10,
        "log10_state_amp": -log_state_amplitude / LOG10,
        "log10_alpha_total": log_alpha_v / LOG10,
        "log10_output_amp": -log_output_amplitude / LOG10,
        "log10_P_output": 2 * log_output_amplitude / LOG10,
        "log10_alpha_no_amp": log_no_amplification / LOG10,
        "log10_P_no_amp": 2 * (math.log(weight) - log_no_amplification) / LOG10,
        "log10_uses_A": (output_factor + math.log(copies) + state_factor + math.log(state_uses)) / LOG10,
        "log10_uses_V": output_factor / LOG10,
    }


def beyond_numeric_range(y, exponent, copies, row, log_alpha_v, truth):
    """Costs of the exact function, for an exponent whose Chebyshev series is beyond the double range."""
    state = np.exp(exponent * (y - y.max()))
    log_constant = math.log(PARITY_FACTOR) + 0.5 * math.log(row.n_eff) + exponent * (1 - float(y.max()))
    record = evaluate(state, log_constant, 1, 1, copies, row, log_alpha_v, truth)
    return record | {"k": math.nan, "log10_uses_A": math.nan, "status": "degree_beyond_numeric_range"}


def run_direct(route, y, scale, row, log_alpha_v, truth, settings, keep):
    """Evaluate increasing degrees until every epsilon is met. Return the kept records and the smallest degrees."""
    copies = COPIES[route]
    exponent = scale / copies  # exp(scale y / 2) for the Hadamard square, exp(scale y) for one copy
    taylor = route.startswith("A")
    log_sqrt_n = 0.5 * math.log(row.n_eff)
    if not taylor and exponent > MAX_EXPONENT:
        record = beyond_numeric_range(y, exponent, copies, row, log_alpha_v, truth)
        return [], dict.fromkeys(settings["epsilon"], record)
    series = taylor_exp(y, exponent, settings["max_degree"]) if taylor else chebyshev_exp(y, exponent, settings["max_degree"])
    uses_per_degree = 1 if route == "C" else settings["diagonal_uses"]
    needed, kept, smallest = set(settings["epsilon"]), [], {}
    for degree, state, log_one_norm in series:
        if not np.any(state):
            continue
        if taylor:
            log_constant, uses = float(np.logaddexp(log_sqrt_n, log_one_norm)), ladder_uses(degree)
        else:
            log_constant, uses = math.log(PARITY_FACTOR) + log_sqrt_n, degree * uses_per_degree
        record = evaluate(state, log_constant, degree, uses, copies, row, log_alpha_v, truth)
        if degree in keep:
            kept.append(record)
        for epsilon in [e for e in needed if record["error_l2"] <= e]:
            smallest[epsilon] = record
            needed.discard(epsilon)
        if not needed and degree >= max(keep, default=0):
            break
    return kept, smallest


def run_window(route, y, scale, row, log_alpha_v, truth, epsilon, settings):
    """Find the smallest degree of the windowed polynomial by bisection on the real output error."""
    window = settings["window"]
    copies = COPIES[route]
    exponent = scale / copies
    limit = window["max_degree"]
    if exponent * 12 > limit:  # degree / a was at least 12 in the pilot at this cutoff
        return {"k": math.nan, "status": "degree_cap"}
    polynomial = WindowPolynomial(exponent, float(y.max()), window["cut_times_a"], window["delta_over_epsilon"] * epsilon, limit)
    per_entry = float(np.linalg.norm(polynomial.target(y))) / math.sqrt(y.size)
    uses_per_degree = 1 if route == "C_window" else settings["diagonal_uses"]
    log_constant = math.log(PARITY_FACTOR) + 0.5 * math.log(row.n_eff)

    def record_at(degree):
        state = polynomial.values(y, degree)
        return evaluate(state, log_constant, degree, degree * uses_per_degree, copies, row, log_alpha_v, truth)

    high = polynomial.degree_with_tail_at_most(1e-3 * epsilon * per_entry)
    if high > limit:
        return {"k": math.nan, "status": "degree_cap"}
    best = record_at(high)
    if best["error_l2"] > epsilon:
        return best | {"status": "window_error_above_epsilon"}
    low = high
    while low > 1:  # the tail bound is conservative, so step down until the real error exceeds epsilon
        low = max(1, low * 4 // 5)
        record = record_at(low)
        if record["error_l2"] > epsilon:
            break
        best, high = record, low
    while high - low > max(1, high // 50):
        middle = (low + high) // 2
        record = record_at(middle)
        if record["error_l2"] <= epsilon:
            best, high = record, middle
        else:
            low = middle
    # The error oscillates with the degree, and the polynomial cannot be chosen by the data, so one pass may be luck.
    step, probe, passes = max(1, high // 40), high, 0
    while passes < 4:
        probe += step
        record = record_at(probe)
        if record["error_l2"] > epsilon:
            best, passes = None, 0
        else:
            best, passes = best or record, passes + 1
    return best


def run_row(row, mode, alpha0_kinds, value_alphas, settings, keep, with_window=True):
    """Yield (route, input kind, row-level fields, grid records, smallest-degree records) for one row and mode."""
    sqrt_d = math.sqrt(row.d)
    classical_truth, _ = normalized_output(softmax(row.scores / sqrt_d), row.values)
    common = {"B": float(np.abs(row.scores).max()) / sqrt_d}
    for kind, alpha0 in alpha0_kinds.items():
        tau = sqrt_d if mode == "T_classical" else alpha0
        scale, y = alpha0 / tau, row.scores / alpha0
        truth, _ = normalized_output(softmax(row.scores / tau), row.values)
        fields = common | {"t": scale, "log10_Z": float(logsumexp(row.scores / tau)) / LOG10}
        if mode == "T_paper":
            fields["systematic_error"] = float(np.linalg.norm(truth - classical_truth))
        log_alpha_v = math.log(value_alphas[kind])
        for route in ("A1", "A2", "B", "B_s16"):
            yield route, kind, fields, *run_direct(route, y, scale, row, log_alpha_v, truth, settings, keep)
        if mode == "T_classical" and with_window:
            smallest = {e: run_window("B_window", y, scale, row, log_alpha_v, truth, e, settings) for e in settings["epsilon"]}
            yield "B_window", kind, fields, [], smallest
    if mode == "T_classical":  # route C is defined at the classical temperature only
        t_row = row.query_norm * row.key_norm_max / sqrt_d
        y = row.scores / (row.query_norm * row.key_norm_max)
        log_alpha_v = math.log(float(np.linalg.norm(row.values, axis=1).max()))
        fields = common | {"t": t_row, "log10_Z": float(logsumexp(row.scores / sqrt_d)) / LOG10}
        yield "C", "row", fields, *run_direct("C", y, t_row, row, log_alpha_v, classical_truth, settings, keep)
        if with_window:
            smallest = {e: run_window("C_window", y, t_row, row, log_alpha_v, classical_truth, e, settings) for e in settings["epsilon"]}
            yield "C_window", "row", fields, [], smallest
