"""The L1 emulator must agree with direct computation, the paper's bounds, and the preflight results."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from numpy.polynomial.chebyshev import chebval
from scipy.special import ive, softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/emulator"))
from data import alpha_scales, capture_gpt2, gpt2_instance, make_row, random_instance  # noqa: E402
from polynomials import WindowPolynomial, chebyshev_exp, taylor_exp  # noqa: E402
from routes import ladder_uses, log_amplification, normalized_output, run_row, run_window  # noqa: E402

SETTINGS = yaml.safe_load((ROOT / "configs/assumptions.yaml").read_text())["emulator"]
EPSILONS = SETTINGS["epsilon"]


@pytest.mark.parametrize("amplitude", [1.0, 0.9, 0.5, 0.2, 0.05, 1e-3, 1e-6])
def test_amplification_rounds_are_the_fewest_that_allow_exact_amplification(amplitude):
    """Brassard et al. 2002, Theorem 4: with adjusted phases, success 1 needs (2r + 1) theta >= pi / 2."""
    factor = math.exp(log_amplification(math.log(amplitude)))
    assert factor == pytest.approx(round(factor)) and round(factor) % 2 == 1
    theta = math.asin(amplitude)
    assert factor * theta >= math.pi / 2 - 1e-9
    assert round(factor) == 1 or (factor - 2) * theta < math.pi / 2


def test_amplification_is_continuous_at_the_log_branch():
    below, above = log_amplification(-20.001), log_amplification(-19.999)
    assert below == pytest.approx(above, abs=1e-2)


@pytest.mark.parametrize("degree, uses", [(1, 1), (2, 3), (3, 3), (4, 7), (7, 7), (8, 15), (31, 31), (32, 63)])
def test_ladder_uses_of_theorem_s6(degree, uses):
    assert ladder_uses(degree) == uses


def test_taylor_series_and_one_norm():
    y = np.array([-0.5, 0.25, 1.0])
    for degree, total, log_one_norm in taylor_exp(y, 3.0, 12):
        direct = sum((3.0 * y) ** m / math.factorial(m) for m in range(degree + 1))
        assert total == pytest.approx(direct)
        assert math.exp(log_one_norm) == pytest.approx(sum(3.0**m / math.factorial(m) for m in range(1, degree + 1)))


@pytest.mark.parametrize("a", [0.5, 5.0, 20.0])
def test_chebyshev_tail_form_matches_the_direct_series(a):
    y = np.linspace(-0.9, 0.9, 41)
    coefficients = 2 * ive(np.arange(401), a)
    coefficients[0] /= 2
    for degree, values, _ in chebyshev_exp(y, a, 40):
        assert values == pytest.approx(chebval(y, coefficients[: degree + 1]), abs=1e-13)


def test_chebyshev_series_stays_bounded_and_accurate_where_the_direct_sum_cancels():
    a, y = 200.0, np.linspace(-1, 1, 2001)
    series = list(chebyshev_exp(y, a, 400))
    assert all(np.abs(values).max() <= 1 + 1e-12 for _, values, _ in series)
    assert series[-1][1] == pytest.approx(np.exp(a * (y - 1)), rel=1e-6)


@pytest.mark.parametrize("t, y_max", [(25, 0.5), (660, 0.02), (11600, 0.0012)])
def test_window_is_bounded_follows_the_exponential_and_resolves_narrow_windows(t, y_max):
    a = t / 2
    window = WindowPolynomial(a, y_max, 2, 1e-3, 2**19)
    y = y_max - np.linspace(0, 8 / a, 200)
    expected = window.scale * np.exp(a * (y - y_max))
    assert window.target(y) == pytest.approx(expected, abs=2e-3)
    dense = np.concatenate([np.linspace(-1, 1, 2001), y_max + window.width * np.linspace(-2, 4, 2001)])
    dense = np.clip(dense, -1, 1)
    assert np.abs(window.target(dense)).max() <= 1 + 1e-9
    degree = window.degree_with_tail_at_most(1e-4)
    assert 2 * t < degree < 30 * t  # false convergence at a narrow window would give a degree near 0
    assert np.abs(window.values(y, degree) - window.target(y)).max() < 2e-4


@pytest.mark.parametrize("mode", ["T_classical", "T_paper"])
def test_routes_converge_to_the_truth_and_report_the_matching_error(mode):
    instance = random_instance(64, 8, 1, 0, 0)
    alpha0, alpha_v = alpha_scales(instance)
    row = make_row(instance, 63, False)
    results = {
        (route, kind): (kept, smallest)
        for route, kind, _, kept, smallest in run_row(row, mode, alpha0, alpha_v, SETTINGS, set(SETTINGS["k_grid"]))
    }
    assert {route for route, _ in results} >= {"A1", "A2", "B", "B_s16"}
    assert ("C" in {route for route, _ in results}) == (mode == "T_classical")
    for (route, _), (_, smallest) in results.items():
        for epsilon, record in smallest.items():
            if record.get("status") is None and not math.isnan(record["k"]):
                assert record["error_l2"] <= epsilon


@pytest.mark.parametrize("route, scale", [("B_window", 300.0), ("C_window", 80.0), ("C_window", 400.0)])
@pytest.mark.parametrize("epsilon", EPSILONS)
def test_window_degree_is_near_the_degree_above_which_epsilon_always_holds(route, scale, epsilon):
    """The error oscillates with the degree, and isolated low degrees pass by chance, so the bound must be two-sided."""
    instance = random_instance(256, 16, 1, 1, 0)
    row = make_row(instance, 255, False)
    y = row.scores / np.abs(row.scores).max() / 2
    truth, _ = normalized_output(softmax(scale * y), row.values)
    found = run_window(route, y, scale, row, math.log(row.values.max()), truth, epsilon, SETTINGS)
    assert found["error_l2"] <= epsilon and "status" not in found
    window = SETTINGS["window"]
    copies = 1 if route == "B_window" else 2
    polynomial = WindowPolynomial(scale / copies, float(y.max()), window["cut_times_a"], window["delta_over_epsilon"] * epsilon, window["max_degree"])
    degrees = range(int(found["k"] * 0.5), int(found["k"] * 1.5))
    failing = []
    for degree in degrees:
        psi = polynomial.values(y, degree)
        output, _ = normalized_output(psi if copies == 1 else psi**2 / np.sum(psi**2), row.values)
        if np.linalg.norm(output - truth) > epsilon:
            failing.append(degree)
    always_passes_from = max(failing, default=degrees[0]) + 1
    assert 0.7 * always_passes_from <= found["k"] <= 1.1 * always_passes_from


def test_paper_scale_gives_the_flat_softmax_of_spec_section_6():
    instance = random_instance(256, 16, 2, 1, 0)
    alpha0, _ = alpha_scales(instance)
    scores = instance["K"] @ instance["Q"][-1]
    assert np.abs(scores / alpha0["spectral_QKt"]).max() <= 1
    p = softmax(scores / alpha0["spectral_QKt"])
    assert p.max() <= math.e**2 / 256
    assert np.exp(scores / alpha0["spectral_QKt"]).sum() >= 256 / math.e


def test_causal_row_attends_only_to_its_prefix():
    instance = random_instance(64, 8, 1, 0, 1)
    row = make_row(instance, 20, True)
    assert row.scores.size == 21 and row.n_eff == 32
    truth, _ = normalized_output(softmax(row.scores / math.sqrt(8)), row.values)
    direct = softmax(instance["K"][:21] @ instance["Q"][20] / math.sqrt(8)) @ instance["V"][:21]
    assert truth == pytest.approx(direct / np.linalg.norm(direct))


@pytest.fixture(scope="module")
def preflight_rows(tmp_path_factory):
    """Emulator rows of the preflight's data: GPT-2 layer 0, world history, last token, epsilon 1e-2."""
    directory = tmp_path_factory.mktemp("gpt2")
    gpt2 = SETTINGS["gpt2"] | {"layers": [0]}
    capture_gpt2(gpt2, "high_school_world_history", directory)
    collected = []
    for head in range(gpt2["heads"]):
        for n in (64, 256, 1024):
            instance = gpt2_instance(directory, "high_school_world_history", 0, head, n)
            alpha0, alpha_v = alpha_scales(instance)
            row = make_row(instance, n - 1, True)
            settings = SETTINGS | {"epsilon": [1e-2]}
            for route, kind, fields, _, smallest in run_row(row, "T_classical", alpha0, alpha_v, settings, set(), False):
                if route in ("A1", "C"):
                    collected.append({"N": n, "head": head, "route": route, "kind": kind, "t": fields["t"]} | smallest[1e-2])
    return pd.DataFrame(collected)


def test_route_a1_reproduces_the_temperature_preflight(preflight_rows):
    preflight = pd.read_csv(ROOT / "results/preflight_temperature.csv")
    for kind in ("frobenius_direct", "paper_product", "spectral_QKt"):
        ours = preflight_rows[(preflight_rows.route == "A1") & (preflight_rows.kind == kind)].sort_values(["N", "head"])
        theirs = preflight[preflight.alpha0_kind == kind].sort_values(["N", "head"])
        assert ours.k.to_numpy() == pytest.approx(theirs.min_degree_classical.to_numpy())
        assert ours.t.to_numpy() == pytest.approx(theirs.t_alpha0_over_sqrt_d.to_numpy(), rel=1e-4)
        assert ours.log10_state_amp.to_numpy() == pytest.approx(theirs.log10_amplification_classical.to_numpy(), abs=1e-4)


def test_route_c_reproduces_the_row_preflight(preflight_rows):
    preflight = pd.read_csv(ROOT / "results/preflight_row_route.csv").sort_values(["N", "head"])
    ours = preflight_rows[preflight_rows.route == "C"].sort_values(["N", "head"])
    assert ours.t.to_numpy() == pytest.approx(preflight.t_row.to_numpy(), rel=1e-4)
    # The preflight used the exact softmax and the emulator uses the polynomial, which differs by about epsilon = 1e-2.
    assert 10.0 ** ours.log10_output_amp.to_numpy() == pytest.approx(preflight.amp_out_max_row.to_numpy(), rel=2e-2)
    assert ours.k.to_numpy() == pytest.approx(preflight.degree_no_window.to_numpy())
    assert ours.log10_state_amp.to_numpy() == pytest.approx(preflight.log10_amp_soft_no_window.to_numpy(), abs=1e-3)
