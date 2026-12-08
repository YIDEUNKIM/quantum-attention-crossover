"""Polynomials of the softmax step, evaluated at the row values y in [-1, 1].

Taylor series are the LCU of Theorem S6. Chebyshev series are the QSVT polynomials of Theorems S4 and S16, bounded by 1
on [-1, 1] as QSVT requires. Windowed series are bounded polynomials that follow the exponential only below y_max.
"""
import math

import numpy as np
from scipy.fft import dct
from scipy.special import erfc, ive

MAX_EXPONENT = 280  # beyond this, e^-a underflows the terms that decide the error of the Chebyshev series of exp
CHUNK = 4096


def taylor_exp(y, a, max_degree):
    """Yield (degree, partial sum of exp(a y), log sum_{m=1..degree} a^m / m!).

    The last value is the LCU weight of the non-constant terms in the variable y (D-07).
    """
    x = a * y
    total, term, log_one_norm = 1 + x, x, math.log(a)
    yield 1, total, log_one_norm
    for degree in range(2, max_degree + 1):
        term = term * x / degree
        total = total + term
        if not np.all(np.isfinite(total)):
            return
        log_one_norm = np.logaddexp(log_one_norm, degree * math.log(a) - math.lgamma(degree + 1))
        yield degree, total, log_one_norm


def chebyshev_exp(y, a, max_degree):
    """Yield (degree, P_k(y), None) for the truncated Chebyshev series of exp(a y) / exp(a).

    P_k is the exact function minus the tail, so the cancellation of the leading terms does not limit the accuracy. All
    coefficients are positive, so |P_k| <= P_k(1) <= 1 on [-1, 1].
    """
    top = int(math.sqrt(2 * a * (a + 37))) + 32
    coefficients = 2 * ive(np.arange(top + 1), a)
    coefficients[0] /= 2
    theta = np.arccos(np.clip(y, -1, 1))
    terms = coefficients[:, None] * np.cos(np.outer(np.arange(top + 1), theta))
    tails = np.cumsum(terms[::-1], axis=0)[::-1]
    target = np.exp(a * (y - 1))
    for degree in range(1, min(top, max_degree) + 1):
        yield degree, target - tails[degree + 1] if degree < top else target, None


def chebyshev_coefficients(function, size):
    nodes = np.cos(np.pi * (np.arange(size) + 0.5) / size)
    coefficients = dct(function(nodes), type=2) / size
    coefficients[0] /= 2
    return coefficients


class WindowPolynomial:
    """Bounded polynomial that follows scale * exp(a (y - y_max)) for y <= y_max and decays above it."""

    def __init__(self, a, y_max, cut_times_a, delta, max_degree):
        self.a, self.y_max, self.max_degree = a, y_max, max_degree
        self.width = cut_times_a / a
        self.sharpness = math.sqrt(math.log(2 / delta)) / (self.width / 2)
        around_peak = np.minimum(1.0, y_max + self.width * np.linspace(-1, 3, 4001))
        self.scale = 1 / float(self._function(around_peak).max())
        self.tail_limit = delta * 1e-3
        # The window is narrow, so the nodes must resolve it or the series looks converged while it misses the window.
        size = 2 ** math.ceil(math.log2(max(1024, 64 * a / cut_times_a * math.pi)))
        while True:
            self.coefficients = chebyshev_coefficients(self._function, size) * self.scale
            if np.abs(self.coefficients[size // 2 :]).sum() < self.tail_limit or size > 4 * max_degree:
                break
            size *= 2
        self.tail_norms = np.cumsum(np.abs(self.coefficients[::-1]))[::-1]

    def _function(self, y):
        exponent = np.minimum(self.a * (y - self.y_max), 700)
        return np.exp(exponent) * 0.5 * erfc(self.sharpness * (y - self.y_max - self.width / 2))

    def target(self, y):
        return self.scale * self._function(y)

    def values(self, y, degree):
        """P_k(y), computed as the target minus the tail of the series."""
        theta = np.arccos(np.clip(y, -1, 1))
        last = int(np.searchsorted(-self.tail_norms, -self.tail_limit * 1e-3))
        tail = np.zeros_like(y)
        for start in range(degree + 1, last, CHUNK):
            orders = np.arange(start, min(start + CHUNK, last))
            tail += (self.coefficients[orders, None] * np.cos(np.outer(orders, theta))).sum(axis=0)
        return self.target(y) - tail

    def degree_with_tail_at_most(self, limit):
        return max(1, int(np.searchsorted(-self.tail_norms, -limit)) - 1)
