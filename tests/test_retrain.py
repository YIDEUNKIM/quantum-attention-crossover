"""The attention families of the retraining experiment must keep the budget that defines them."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/retrain"), str(ROOT / "src/emulator")]
from retrain_data import story_batch  # noqa: E402
from model import Attention, rotate, rotary_tables  # noqa: E402

NORMALIZED = [("row", 16.0), ("frobenius", 256.0), ("paper_product", 1.0)]
ALL = [("standard", 1.0), ("uniform", 0.0), *NORMALIZED]


@pytest.fixture(autouse=True)
def no_gradients():
    with torch.no_grad():
        yield


def parts(attention, x):
    """Q, K, V as Attention.forward computes them."""
    batch, length, _ = x.shape
    split = lambda layer: layer(x).view(batch, length, attention.heads, attention.d).transpose(1, 2)
    return split(attention.q), split(attention.k), split(attention.v)


def make(family, t, causal, seed=0, d_model=32, heads=4):
    torch.manual_seed(seed)
    return Attention(d_model, heads, family, t, causal), torch.randn(3, 20, d_model)


@pytest.mark.parametrize("family, t", NORMALIZED)
@pytest.mark.parametrize("causal", [False, True])
def test_every_logit_stays_inside_the_budget(family, t, causal):
    attention, x = make(family, t, causal)
    q, k, _ = parts(attention, x)
    scores = attention.scores(x, q, k)
    if causal:
        scores = scores.tril()
    assert scores.abs().max() <= t * (1 + 1e-5)
    assert scores.abs().max() > 0


@pytest.mark.parametrize("family, t", NORMALIZED)
def test_growing_the_weights_cannot_cancel_the_budget(family, t):
    attention, x = make(family, t, causal=False)
    q, k, _ = parts(attention, x)
    before = attention.scores(x, q, k)
    with torch.no_grad():
        attention.q.weight.mul_(10)
        attention.k.weight.mul_(10)
        if attention.q.bias is not None:
            attention.q.bias.mul_(10)
            attention.k.bias.mul_(10)
    q, k, _ = parts(attention, x)
    assert attention.scores(x, q, k) == pytest.approx(before, abs=1e-4)


def test_a_fixed_temperature_can_be_cancelled_which_is_why_it_is_not_used():
    attention, x = make("standard", 1.0, causal=False)
    q, k, _ = parts(attention, x)
    assert (attention.scores(x, 10 * q, 10 * k) / attention.scores(x, q, k)).mean().item() == pytest.approx(100, rel=1e-3)


@pytest.mark.parametrize("family, t", ALL)
def test_a_causal_row_does_not_see_later_tokens(family, t):
    attention, x = make(family, t, causal=True)
    changed = x.clone()
    changed[:, -1] = 50 * torch.randn_like(changed[:, -1])
    first, second = attention(x), attention(changed)
    assert first[:, :-1] == pytest.approx(second[:, :-1], abs=1e-5)
    assert not torch.allclose(first[:, -1], second[:, -1])


def test_the_last_causal_row_uses_the_scale_of_the_whole_matrix():
    attention, x = make("frobenius", 3.0, causal=True)
    q, k, _ = parts(attention, x)
    scores = attention.scores(x, q, k)
    whole = 3.0 * q @ k.transpose(-2, -1) / (q.norm(dim=(-2, -1), keepdim=True) * k.norm(dim=(-2, -1), keepdim=True))
    assert scores[..., -1, :] == pytest.approx(whole[..., -1, :], abs=1e-5)


def test_standard_matches_the_library_kernel():
    attention, x = make("standard", 1.0, causal=True)
    q, k, v = parts(attention, x)
    library = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(x.shape)
    assert attention(x) == pytest.approx(attention.out(library), abs=1e-5)


def test_uniform_is_the_running_mean_of_v():
    attention, x = make("uniform", 0.0, causal=True)
    _, _, v = parts(attention, x)
    counts = torch.arange(1, x.shape[1] + 1, dtype=x.dtype)[:, None]
    means = (v.cumsum(-2) / counts).transpose(1, 2).reshape(x.shape)
    assert attention(x) == pytest.approx(attention.out(means), abs=1e-5)


@pytest.mark.parametrize("family, t", ALL)
def test_padding_does_not_change_the_real_tokens(family, t):
    torch.manual_seed(0)
    attention = Attention(32, 4, family, t, causal=False, rotary_len=30)
    x = torch.randn(2, 12, 32)
    padded = torch.cat([x, 5 * torch.randn(2, 8, 32)], 1)
    mask = torch.zeros(2, 20, dtype=torch.bool)
    mask[:, 12:] = True
    assert attention(padded, mask)[:, :12] == pytest.approx(attention(x), abs=1e-4)


def test_rotary_positions_keep_the_norms_that_the_families_divide_by():
    cos, sin = rotary_tables(16, 10)
    x = torch.randn(2, 3, 10, 16)
    assert rotate(x, cos, sin).norm(dim=-1) == pytest.approx(x.norm(dim=-1), abs=1e-4)
    assert rotate(x, cos, sin)[..., 0, :] == pytest.approx(x[..., 0, :], abs=1e-6)  # position zero does not rotate


def test_story_windows_have_the_next_token_as_target_and_repeat_for_a_seed():
    tokens = np.arange(1000, dtype=np.uint16)
    ids, targets = story_batch(tokens, 4, 16, np.random.default_rng(7))
    again, _ = story_batch(tokens, 4, 16, np.random.default_rng(7))
    assert torch.equal(ids, again)
    assert torch.equal(ids[:, 1:], targets[:, :-1]) and torch.equal(targets[:, 0], ids[:, 0] + 1)
    assert math.isclose(ids.shape[1], 16)


def synthetic_record(n=32, d=64, seed=1):
    rng = np.random.default_rng(seed)
    q, k, v, s = rng.standard_normal((4, n, d))
    return {"Q": q, "K": k, "V": v, "S": s, "w_q": 2.0, "w_k": 3.0, "w_v": 4.0, "layer": 0, "sequence": 0, "head": 0}


def test_cost_of_the_standard_family_equals_the_emulator_of_phase_2():
    sys.path.insert(0, str(ROOT / "src/retrain"))
    import costs
    from routes import Row, run_row

    record = synthetic_record()
    measured = pd.DataFrame(costs.measure("stories", "standard", 1.0, 0, record, 32))
    query, keys, values = record["Q"][-1], record["K"], record["V"]
    row = Row(keys @ query, values, 32, float(np.linalg.norm(query)), float(np.linalg.norm(keys, axis=1).max()), 64)
    alpha0 = {"frobenius_direct": float(np.linalg.norm(record["Q"]) * np.linalg.norm(keys))}
    alpha_v = {"frobenius_direct": float(np.linalg.norm(values))}
    expected = {route: smallest for route, _, _, _, smallest in run_row(row, "T_classical", alpha0, alpha_v, costs.EMULATOR, set())}
    for route in ("C", "C_window", "B_window"):
        for epsilon, result in expected[route].items():
            found = measured[(measured.route == route) & (measured.epsilon == epsilon)].iloc[0]
            assert found.k == pytest.approx(result["k"], nan_ok=True)
            assert found.log10_state_amp == pytest.approx(result["log10_state_amp"], nan_ok=True)


def test_budget_one_of_frobenius_is_the_paper_temperature_of_phase_2():
    import costs
    from routes import Row, run_row

    record = synthetic_record()
    measured = pd.DataFrame(costs.measure("stories", "frobenius", 1.0, 0, record, 32))
    query, keys, values = record["Q"][-1], record["K"], record["V"]
    row = Row(keys @ query, values, 32, float(np.linalg.norm(query)), float(np.linalg.norm(keys, axis=1).max()), 64)
    alpha0 = {"frobenius_direct": float(np.linalg.norm(record["Q"]) * np.linalg.norm(keys))}
    alpha_v = {"frobenius_direct": float(np.linalg.norm(values))}
    expected = {route: smallest for route, _, _, _, smallest in run_row(row, "T_paper", alpha0, alpha_v, costs.EMULATOR, set())}
    for route in ("A2", "B"):
        for epsilon, result in expected[route].items():
            found = measured[(measured.route == route) & (measured.epsilon == epsilon)].iloc[0]
            assert found.k == result["k"] and found.log10_output_amp == pytest.approx(result["log10_output_amp"])


def test_the_promoter_query_token_moves_to_the_last_row():
    import costs

    record = synthetic_record(n=10)
    instance = costs.prefix(record, "promoter", 8)
    assert np.array_equal(instance["Q"][-1], record["Q"][0]) and len(instance["Q"]) == 8
    assert np.array_equal(instance["K"][0], record["K"][1])
    story = costs.prefix(record, "stories", 8)
    assert np.array_equal(story["Q"][-1], record["Q"][7])


def test_a_flat_budget_is_close_to_the_mean_and_a_sharp_one_is_not():
    import costs

    record = synthetic_record()
    flat = costs.measure("stories", "row", 0.01, 0, record, 32)[0]["distance_to_mean"]
    sharp = costs.measure("stories", "row", 64.0, 0, record, 32)[0]["distance_to_mean"]
    assert flat < 0.05 < sharp


def fake_runs(task, means):
    return pd.DataFrame({"task": task, "family": family, "t": t, "seed": seed, "test": mean + 0.001 * (seed - 1)} for (family, t), mean in means.items() for seed in range(3))


def test_scores_are_signed_so_that_positive_means_better(tmp_path, monkeypatch):
    import frontier

    monkeypatch.setattr(frontier, "RESULTS", tmp_path)
    runs = pd.concat([
        fake_runs("stories", {("standard", 1.0): 1.75, ("uniform", 0.0): 2.35, ("row", 16.0): 1.76, ("row", 1.0): 2.05, ("paper_product", 1.0): 2.35}),
        fake_runs("promoter", {("standard", 1.0): 0.89, ("uniform", 0.0): 0.905, ("row", 16.0): 0.88, ("row", 64.0): 0.86}),
    ])  # fmt: skip
    scores = frontier.score_table(runs).set_index(["task", "family", "t"])
    kept = scores.loc[("stories", "row", 16.0)]
    assert kept.keeps_score and kept.distinct_from_uniform
    assert kept.above_standard == pytest.approx(-0.01)
    assert kept.gain_share == pytest.approx(0.59 / 0.60)
    flat = scores.loc[("stories", "row", 1.0)]
    assert flat.distinct_from_uniform and not flat.keeps_score
    assert not scores.loc[("stories", "paper_product", 1.0)].distinct_from_uniform
    assert not scores.loc[("stories", "uniform", 0.0)].distinct_from_uniform
    assert scores.loc[("promoter", "row", 16.0)].keeps_score and not scores.loc[("promoter", "row", 64.0)].keeps_score
    assert math.isnan(scores.loc[("promoter", "row", 16.0)].gain_share), "no gain to keep when the mean beats attention"


def test_the_map_uses_measured_sizes_and_follows_from_them():
    import frontier

    results = ROOT / "results"
    curves = pd.read_csv(results / "retrain_curves.csv.gz", low_memory=False)
    assert set(curves.source) == {"measured"}
    assert curves.groupby("data").N.max().to_dict() == {"promoter": 64, "stories": 256}
    table = pd.read_csv(results / "retrain_map.csv")
    row = table[(table.task == "stories") & (table.family == "row") & (table.t == 16) & (table.hardware == "superconducting_optimistic") & (table.access == "D1_passive")].iloc[0]
    log2_n, gpu = frontier.gpu_grid(frontier.crossover.classical_table())
    assert row.log2_N_star_lower == pytest.approx(frontier.crossover.lower_bound(row.log10_t_q_measured, (log2_n, gpu)), abs=1e-3)
    assert row.log10_required_cycle_s == pytest.approx(-6 - row.log10_gap_measured, abs=1e-3)
    assert row.log10_t_q_measured - row.log10_gap_measured == pytest.approx(gpu[log2_n == 8][0], abs=1e-3)


@pytest.mark.skipif(not (ROOT / "checkpoints/retrain/runs").is_dir(), reason="checkpoints are not kept with the results")
def test_checkpoints_keep_full_precision():
    for path in (ROOT / "checkpoints/retrain/runs").glob("*.pt"):
        state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        assert all(value.dtype != torch.float16 for value in state.values()), path.name
