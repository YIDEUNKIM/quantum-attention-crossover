"""The quantum cost of the trained models: the emulator, input bits, logical resources, physical time and N* of Phases 2 to 5.

Each model is run once to capture S, Q, K and V. One row of each head is then costed at the softmax scale the model was
trained with. The promoter classifier reads its first token, and the story model reads the last token of a prefix (S2).
The quantum cost is not extrapolated above the measured sizes (D-25): three or four sizes are too few, and a fit through
them can make the cost fall with N, which favors the quantum side for no reason.
"""
import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import math
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp, softmax

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
sys.path[:0] = [str(ROOT / "src/retrain"), str(ROOT / "src/crossover"), str(ROOT / "src/qec"), str(ROOT / "src/resources"), str(ROOT / "src/emulator")]
import analyze as crossover  # noqa: E402
import build_table  # noqa: E402
import input_bits  # noqa: E402
import physical_resources as physical  # noqa: E402
from retrain_data import CACHE, SETTINGS, promoter_tensors, story_batch, story_tokens  # noqa: E402
from routes import Row, normalized_output, run_direct, run_window  # noqa: E402
from train import build_promoter, build_stories, run_name  # noqa: E402

EMULATOR = build_table.ASSUMPTIONS["emulator"]
COSTS = SETTINGS["costs"]
D = 64


def load_model(task, family, t, seed):
    model = build_promoter(family, t)[0] if task == "promoter" else build_stories(family, t)
    model.load_state_dict(torch.load(CACHE / "runs" / f"{run_name(task, family, t, seed)}.pt", weights_only=True, map_location="cpu"))
    return model.double().eval()


def capture(task, family, t, seed):
    """Arrays per sequence, layer and head. The query row is last, because later code reads the last row."""
    model = load_model(task, family, t, seed)
    records = []
    with torch.inference_mode():
        if task == "promoter":
            ids, _ = promoter_tensors()["test"]
            ids = ids[: COSTS["sequences"][task]]
            model.attention.capture = captured = []
            model(ids)
            layers = {0: captured}
            lengths = (ids != 0).sum(1).tolist()
        else:
            ids, _ = story_batch(story_tokens("test"), COSTS["sequences"][task], SETTINGS["stories"]["N"], np.random.default_rng(SETTINGS["stories"]["eval_seed"]))
            layers = {}
            for layer in COSTS["layers"][task]:
                model.blocks[layer].attention.capture = layers.setdefault(layer, [])
            model(ids)
            lengths = [ids.shape[1]] * len(ids)
    for layer, entries in layers.items():
        entry = entries[0]
        for sequence, length in enumerate(lengths):
            for head in range(entry["Q"].shape[1]):
                arrays = {name: entry[name][sequence, head, :length].numpy() for name in "QKV"}
                arrays["S"] = entry["S"][sequence, :length].numpy()
                records.append(arrays | {"w_q": float(entry["w_q"][head]), "w_k": float(entry["w_k"][head]), "w_v": float(entry["w_v"][head]), "layer": layer, "sequence": sequence, "head": head})
    return records


def prefix(record, task, n):
    """The instance of register size n with its query row last. Causal stories cut a prefix. The promoter query is its first token."""
    if task == "stories":
        return {name: record[name][:n] for name in "QKVS"}
    count = min(n, len(record["Q"]))
    order = np.r_[1:count, 0]
    return {name: record[name][:count][order] for name in "QKVS"}


def frobenius_scale(instance, record, family):
    if family == "paper_product":
        size = float(np.linalg.norm(instance["S"]))
        return size**2 * record["w_q"] * record["w_k"], size * record["w_v"]
    return float(np.linalg.norm(instance["Q"]) * np.linalg.norm(instance["K"])), float(np.linalg.norm(instance["V"]))


def measure(task, family, t, seed, record, n):
    """Costs of one row at the trained scale, with the distance of its output from the mean of V."""
    instance = prefix(record, task, n)
    query, keys, values = instance["Q"][-1], instance["K"], instance["V"]
    scores = keys @ query
    size = 2 ** math.ceil(math.log2(len(keys)))
    query_norm, key_max = float(np.linalg.norm(query)), float(np.linalg.norm(keys, axis=1).max())
    row = Row(scores=scores, values=values, n_eff=size, query_norm=query_norm, key_norm_max=key_max, d=D)
    settings = EMULATOR
    frobenius, value_norm = frobenius_scale(instance, record, family)
    tau = {"standard": math.sqrt(D), "row": query_norm * key_max / max(t, 1e-12), "frobenius": frobenius / max(t, 1e-12), "paper_product": frobenius}[family]
    truth, _ = normalized_output(softmax(scores / tau), values)
    mean, _ = normalized_output(np.full(len(values), 1 / len(values)), values)
    common = {"task": task, "family": family, "t": t, "seed": seed, "N": size, "layer": record["layer"], "sequence": record["sequence"], "head": record["head"]}
    common |= {"distance_to_mean": float(np.linalg.norm(truth - mean)), "contrast": float(softmax(scores / tau).max() * len(values)), "log10_Z": float(logsumexp(scores / tau)) / math.log(10), "tau": tau}
    rows = []

    def add(route, kind, by_epsilon):
        for epsilon in settings["epsilon"]:
            result = by_epsilon.get(epsilon, {"k": math.nan, "status": "not_reached_within_max_degree"})
            rows.append(common | {"route": route, "alpha0_kind": kind, "epsilon": epsilon, **{key: result.get(key, math.nan) for key in ("k", "log10_state_amp", "log10_output_amp", "error_l2")}, "status": result.get("status", "")})

    if family in ("row", "standard"):
        scale = query_norm * key_max / tau
        y, log_alpha_v = scores / (query_norm * key_max), math.log(float(np.linalg.norm(values, axis=1).max()))
        add("C", "row", run_direct("C", y, scale, row, log_alpha_v, truth, settings, set())[1])
        add("C_window", "row", {e: run_window("C_window", y, scale, row, log_alpha_v, truth, e, settings) for e in settings["epsilon"]})
    if family in ("frobenius", "paper_product", "standard"):
        scale, y, log_alpha_v = frobenius / tau, scores / frobenius, math.log(value_norm)
        kind = "paper_product" if family == "paper_product" else "frobenius_direct"
        if family != "standard":
            add("A2", kind, run_direct("A2", y, scale, row, log_alpha_v, truth, settings, set())[1])
            add("B", kind, run_direct("B", y, scale, row, log_alpha_v, truth, settings, set())[1])
        if family == "standard" or scale > 1:
            add("B_window", kind, {e: run_window("B_window", y, scale, row, log_alpha_v, truth, e, settings) for e in settings["epsilon"]})
    return rows


def measure_bits(task, family, t, record, n):
    """The input bits of one instance per route family and epsilon."""
    instance = prefix(record, task, n)
    query, keys = instance["Q"][-1], instance["K"]
    size = 2 ** math.ceil(math.log2(len(keys)))
    frobenius, _ = frobenius_scale(instance, record, family)
    top = float(np.linalg.norm(query) * np.linalg.norm(keys, axis=1).max())
    rows = []
    tau_row = {"standard": math.sqrt(D), "row": top / max(t, 1e-12)}.get(family)
    tau_direct = {"standard": math.sqrt(D), "frobenius": frobenius / max(t, 1e-12), "paper_product": frobenius}.get(family)
    for route_family, tau in (("row", tau_row), ("direct", tau_direct)):
        if tau is not None:
            for epsilon, bits in input_bits.smallest_bits(instance, route_family, tau).items():
                rows.append({"task": task, "family": family, "t": t, "route_family": route_family, "epsilon": epsilon, "N": size, "bits": bits})
    return rows


def summary_table(frame):
    """Medians per condition and N, where an instance without a degree counts as infinite cost, as in Phase 2."""
    frame = frame.fillna({"k": np.inf})
    keys = ["task", "family", "t", "route", "alpha0_kind", "epsilon", "N"]
    grouped = frame.groupby(keys)
    table = grouped[["k", "log10_state_amp", "log10_output_amp", "log10_Z", "error_l2", "distance_to_mean", "contrast"]].median()
    table["instances"] = grouped.size()
    table["unfinished"] = grouped.k.apply(lambda k: int(np.isinf(k).sum()))
    return table.reset_index()


def logical_rows(summary, bits):
    """The logical table of the trained models at measured sizes, S2 only. data is the task and mode names the family and budget."""
    summary = summary.assign(data=summary.task, d=D, scale=-1.0, spread=-1.0, mode=summary.family + "_t" + summary.t.map("{:g}".format))
    bits = bits.assign(mode=bits.family + "_t" + bits.t.map("{:g}".format))
    table = {}
    for (task, route_family, mode, epsilon), group in bits.groupby(["task", "route_family", "mode", "epsilon"]):
        widths = group.groupby("N").bits.max().sort_index()
        table[(task, route_family, mode, D, -1.0, -1.0, epsilon)] = np.column_stack((widths.index.to_numpy(float), widths.to_numpy(float)))
    rows = []
    for name, group in summary.groupby(["data", "d", "scale", "spread", "mode", "alpha0_kind", "route", "epsilon"]):
        rows += [row for row in build_table.condition_rows(name, group, table, {}) if row["source"] == "measured" and row.get("scenario") == "S2" and row.get("status") == "ok"]
    return pd.DataFrame(rows)


def crossing_table(logical):
    scheme, classical = physical.scheme_from_fit(), crossover.classical_table()
    frames = [physical.physical_table(logical, name, physical.HARDWARE[name], scheme) for name in COSTS["hardware"]]
    curves = crossover.add_quantum_columns(crossover.with_classical(pd.concat(frames, ignore_index=True), classical))
    return crossover.summarize(curves, classical, {"gpu": "log10_t_gpu"}), curves


def main():
    runs = [(task, family, t, seed) for task in ("promoter", "stories") for family, values in SETTINGS["conditions"].items() if family != "uniform" for t in values for seed in SETTINGS["seeds"]]
    runs = [run for run in runs if (CACHE / "runs" / f"{run_name(*run)}.json").exists()]
    print("models", len(runs), flush=True)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(os.cpu_count(), mp_context=context) as pool:
        jobs, bit_jobs = [], []
        for task, family, t, seed in runs:
            for index, record in enumerate(capture(task, family, t, seed)):
                for n in COSTS["N"][task]:
                    jobs.append(pool.submit(measure, task, family, t, seed, record, n))
                    if index < COSTS["bits_instances"]:
                        bit_jobs.append(pool.submit(measure_bits, task, family, t, record, n))
        print("instances", len(jobs), "bit instances", len(bit_jobs), flush=True)
        instances = pd.DataFrame([row for job in jobs for row in job.result()])
        bits = pd.DataFrame([row for job in bit_jobs for row in job.result()])
    instances.to_csv(RESULTS / "retrain_instances.csv.gz", index=False, float_format="%.6g")
    bits.to_csv(RESULTS / "retrain_input_bits.csv", index=False)
    summary = summary_table(instances)
    summary.to_csv(RESULTS / "retrain_emulator_summary.csv", index=False, float_format="%.6g")
    logical = logical_rows(summary, bits)
    logical.to_csv(RESULTS / "retrain_logical.csv.gz", index=False, float_format="%.6g")
    table, curves = crossing_table(logical)
    table.to_csv(RESULTS / "retrain_crossing.csv", index=False, float_format="%.6g")
    curves[crossover.CONDITION + ["N", "log2_N", "source", "classical_source", "status", "log10_time_s_parallel", "log10_t_gpu", "log10_physical_qubits_parallel", "d_data_parallel", "cycle_s"]].to_csv(RESULTS / "retrain_curves.csv.gz", index=False, float_format="%.6g")
    print(table.groupby(["data", "mode", "route", "access"]).log2_N_star_lower.min().to_string(float_format=lambda value: f"{value:.3g}"))


if __name__ == "__main__":
    main()
