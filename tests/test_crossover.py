"""The crossing, the comparators and the labels of Phase 5."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/crossover"))
import analyze  # noqa: E402

GRID = np.array([10.0, 12.0, 14.0, 16.0])


@pytest.mark.parametrize(
    "gap, exact, category, star",
    [
        ([4.0, 2.0, 0.0, -2.0], [True] * 4, "within_range", 14.0),
        ([3.0, 1.0, -1.0, -3.0], [True] * 4, "within_range", 13.0),
        ([-1.0, -2.0, -3.0, -4.0], [True] * 4, "within_range", 10.0),
        ([3.0, 1.0, -1.0, -3.0], [True, True, False, False], "within_range_bound_only", 13.0),
        ([8.0, 7.0, 6.0, 5.0], [True] * 4, "beyond_range", 26.0),
        ([1.0, 2.0, 3.0, 4.0], [True] * 4, "diverging", math.nan),
        ([1.0, 1.0, 1.0, 1.0], [True] * 4, "diverging", math.nan),
        ([1.0, 2.0, math.inf, math.inf], [False] * 4, "no_code_distance", math.nan),
    ],
)
def test_crossing_on_known_curves(gap, exact, category, star):
    found, value = analyze.crossing(GRID, np.array(gap), np.array(exact), points=2)
    assert found == category
    assert value == pytest.approx(star, nan_ok=True)


def test_crossing_needs_enough_sizes_and_fits_several_points():
    assert analyze.crossing(GRID[:2], np.array([3.0, 2.0]), np.ones(2, bool), points=3)[0] == "too_few_sizes"
    noisy = np.array([9.0, 8.1, 6.9, 6.0])  # a step in the last pair would move a two-point line a long way
    assert analyze.crossing(GRID, noisy, np.ones(4, bool), points=4) == ("beyond_range", pytest.approx(16 + 6.0 / 0.5, abs=0.5))


def test_lower_bound_is_where_the_classical_time_reaches_the_fixed_quantum_time():
    grid = np.array([26.0, 28.0, 30.0]), np.array([-2.0, -1.4, -0.8])
    assert analyze.lower_bound(-1.1, grid) == pytest.approx(29.0)  # inside the grid
    assert analyze.lower_bound(0.4, grid) == pytest.approx(34.0)  # 0.3 per doubling above it
    assert math.isnan(analyze.lower_bound(0.0, (grid[0], np.zeros(3) - 5.0)))  # a flat comparator never reaches it
    steep = grid[0], np.array([-2.0, -0.8, 0.4])  # N^2 work: 0.6 per doubling, against the N of S1
    assert analyze.lower_bound(0.4, steep) == pytest.approx(30.0)
    assert analyze.lower_bound(0.4, steep, s1_from_log2_n=26.0) == pytest.approx(30 + 4 * math.log10(2) / (0.6 - math.log10(2)))


def test_classical_table_follows_the_rule_of_d16():
    table = analyze.classical_table()
    fits = pd.read_csv(ROOT / "results/classical_baseline_fit.csv")
    measured = pd.read_csv(ROOT / "results/classical_baseline.csv")
    fit = fits[fits.fastest_at_N_max & (fits.scenario == "S2") & (fits["dtype"] == "bfloat16") & (fits.d == 64)].iloc[0]
    rows = table[(table.classical_scenario == "S2") & (table["dtype"] == "bfloat16") & (table.d == 64)].set_index("log2_N")
    assert rows.classical_source[4] == "held_below_range" and rows.log10_t_gpu[4] == rows.log10_t_gpu[7]
    same = measured[(measured.scenario == "S2") & (measured["dtype"] == "bfloat16") & (measured.d == 64) & (measured.backend == fit.backend) & (measured.log2_N == 10) & (measured.status == "ok")]
    assert rows.classical_source[10] == "measured" and 10 ** rows.log10_t_gpu[10] == pytest.approx(same.median_s.median())
    largest = int(math.log2(fit.N_max_measured))
    assert rows.classical_source[largest] == "measured" and rows.classical_source[largest + 1] == "extrapolated"
    assert 10 ** rows.log10_t_gpu[30] == pytest.approx(fit.a_anchor_s * 2.0**30 * 64)


def test_every_size_above_the_measured_range_is_labelled_extrapolated():
    table = analyze.classical_table()
    largest = {"S2": 26, "S1_full": 19, "S1_causal": 19}
    for scenario, top in largest.items():
        rows = table[(table.classical_scenario == scenario) & (table.log2_N > top)]
        assert (rows.classical_source == "extrapolated").all() and len(rows)


def test_parallel_classical_formula():
    frame = pd.DataFrame({"scenario": ["S2", "S1"], "log2_N": [10, 10], "d": [64, 64], "active_logical_qubits": [2.0**20, 2.0**20]})
    seconds = 10 ** analyze.parallel_log10_s(frame, 1, 1e-9)
    assert seconds[0] == pytest.approx((4 * 2**16 / 2**20 + 20) * 1e-9)
    assert seconds[1] == pytest.approx((4 * 2**26 / 2**20 + 20) * 1e-9)
    few = 10 ** analyze.parallel_log10_s(frame.assign(active_logical_qubits=10.0), 1e-3, 1e-6)  # never fewer than one processor
    assert few[0] == pytest.approx(4 * 2**16 * 1e-6)


def test_moving_average_counts_only_within_epsilon():
    frame = pd.DataFrame({"mode": ["T_paper", "T_paper", "T_classical"], "epsilon": [0.1, 0.001, 0.1], "N": [1024, 1024, 1024], "log2_N": [10, 10, 10], "scenario": ["S2"] * 3, "d": [64] * 3, "data": ["gpt2"] * 3, "scale": [-1] * 3, "spread": [-1] * 3, "alpha0_kind": ["frobenius_direct"] * 3, "log10_t_gpu": [-5.0] * 3})
    means = pd.DataFrame({"scenario": ["S2"], "d": [64], "log2_N": [10], "log10_t_mean": [-7.0]})
    distances = pd.DataFrame({"data": ["gpt2"], "d": [64], "scale": [-1], "spread": [-1], "alpha0_kind": ["frobenius_direct"], "N": [1024], "scenario": ["S2"], "distance": [0.01]})
    result = analyze.with_moving_average(frame, means, distances).sort_index()
    assert result.log10_t_moving_average[0] == -7.0  # the mean is within 0.1
    assert result.log10_t_moving_average[1] == -5.0  # not within 0.001, the GPU stays
    assert math.isnan(result.log10_t_moving_average[2])  # not a comparator of T_classical


def test_stored_curves_agree_with_the_physical_table():
    curves = pd.read_csv(ROOT / "results/crossover_curves.csv.gz", low_memory=False)
    physical = pd.read_csv(ROOT / "results/qec_physical_resources.csv.gz", low_memory=False)
    assert len(curves) == len(physical)
    key = (curves.data == "gpt2") & (curves["mode"] == "T_classical") & (curves.N == 1024) & (curves.scenario == "S2") & (curves.readout == "R3") & (curves.epsilon == 0.01) & (curves.route == "C_window") & (curves.access == "D1_passive") & (curves.hardware == "superconducting_current")
    row = curves[key].iloc[0]
    assert row.log10_time_s_parallel == pytest.approx(3.38, abs=0.01) and 10**row.log10_t_gpu == pytest.approx(1.5e-5, rel=0.2)
    assert curves.loc[curves.N > 2**26, "classical_source"].eq("extrapolated").all()
    assert curves.loc[(curves.data == "gpt2") & (curves.N > 1024), "source"].eq("extrapolated").all()


def test_a_win_on_a_lower_bound_is_never_called_a_crossing():
    summary = pd.read_csv(ROOT / "results/crossover_summary.csv.gz", low_memory=False)
    curves = pd.read_csv(ROOT / "results/crossover_curves.csv.gz", low_memory=False)
    wins = summary[(summary.category == "within_range") & (summary.comparator == "gpu")]
    if len(wins):
        merged = wins.merge(curves[analyze.CONDITION + ["log2_N", "status", "log10_time_s_parallel", "log10_t_gpu"]], on=analyze.CONDITION)
        crossed = merged[merged.log10_time_s_parallel <= merged.log10_t_gpu].groupby(analyze.CONDITION, sort=False).log2_N.idxmin()
        assert merged.loc[crossed, "status"].eq("ok").all()
