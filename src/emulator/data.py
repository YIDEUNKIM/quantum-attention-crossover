"""Inputs of the emulator: random Q, K, V with varied norms and real GPT-2 attention at pinned revisions."""
import math
from pathlib import Path

import numpy as np

from routes import Row


def random_instance(n, d, scale, spread, seed):
    """Gaussian Q, K, V. Q and K entries have the given scale, and the K and V rows have log-normal norms."""
    rng = np.random.default_rng([seed, n, d, int(scale * 100), int(spread * 100)])
    query, keys, values = rng.standard_normal((3, n, d))
    if spread:
        keys = keys * rng.lognormal(-spread**2, spread, (n, 1))
        values = values * rng.lognormal(-spread**2, spread, (n, 1))
    return {"Q": query * scale, "K": keys * scale, "V": values}


def spectral_product_norm(a, b):
    """||A B^T||_2, computed from the small triangular factors."""
    return float(np.linalg.norm(np.linalg.qr(a, mode="r") @ np.linalg.qr(b, mode="r").T, 2))


def alpha_scales(instance):
    """Return alpha_0 and alpha_v per input construction (D-09). paper_product needs S and W, so it is GPT-2 only."""
    query, keys, values = instance["Q"], instance["K"], instance["V"]
    alpha0 = {
        "spectral_QKt": spectral_product_norm(query, keys),
        "frobenius_direct": float(np.linalg.norm(query) * np.linalg.norm(keys)),
    }
    alpha_v = {"spectral_QKt": float(np.linalg.norm(values, 2)), "frobenius_direct": float(np.linalg.norm(values))}
    if "S" in instance:
        s_norm = float(np.linalg.norm(instance["S"]))
        alpha0["paper_product"] = s_norm**2 * instance["w_q_norm"] * instance["w_k_norm"]
        alpha_v["paper_product"] = s_norm * instance["w_v_norm"]
    return alpha0, alpha_v


def make_row(instance, j, causal):
    query, keys, values = instance["Q"], instance["K"], instance["V"]
    count = j + 1 if causal else len(keys)
    keys, values = keys[:count], values[:count]
    return Row(
        scores=keys @ query[j],
        values=values,
        n_eff=2 ** math.ceil(math.log2(count)),
        query_norm=float(np.linalg.norm(query[j])),
        key_norm_max=float(np.linalg.norm(keys, axis=1).max()),
        d=keys.shape[1],
    )


def capture_gpt2(settings, subject, directory):
    """Run GPT-2 once at the largest N and save S, Q, K, V and the weight norms per layer and head.

    GPT-2 is causal, so the first N tokens of a longer run are the same as a run on those N tokens.
    """
    import pandas as pd
    import torch
    from huggingface_hub import hf_hub_download
    from scipy.special import softmax
    from transformers import GPT2Model, GPT2TokenizerFast

    model_name, revision = settings["model"], settings["model_revision"]
    model = GPT2Model.from_pretrained(model_name, revision=revision, attn_implementation="eager").eval()
    tokenizer = GPT2TokenizerFast.from_pretrained(model_name, revision=revision)
    parquet = hf_hub_download(
        settings["dataset"], f"{subject}/test-00000-of-00001.parquet", repo_type="dataset",
        revision=settings["dataset_revision"],
    )  # fmt: skip
    text = " ".join(pd.read_parquet(parquet)["question"])
    size = max(settings["N"])
    ids = tokenizer(text[: size * 40], return_tensors="pt").input_ids[:, :size]
    assert ids.shape[1] == size, "the concatenated text must reach the largest N"
    grabbed = {}
    handles = [
        model.h[layer].attn.c_attn.register_forward_hook(
            lambda _, inputs, output, layer=layer: grabbed.update({layer: (inputs[0][0], output[0])})
        )
        for layer in settings["layers"]
    ]
    with torch.no_grad():
        attentions = model(ids, output_attentions=True).attentions
    for handle in handles:
        handle.remove()
    d_model, d_head, heads = settings["d_model"], settings["d_head"], settings["heads"]
    for layer in settings["layers"]:
        s, qkv = (tensor.double().numpy() for tensor in grabbed[layer])
        qkv = qkv.reshape(size, 3, heads, d_head)
        weights = model.h[layer].attn.c_attn.weight.detach().double().numpy()
        for head in range(heads):
            q, k, v = (qkv[:, part, head, :] for part in range(3))
            model_row = attentions[layer][0, head, -1].double().numpy()
            assert np.abs(softmax(k @ q[-1] / math.sqrt(d_head)) - model_row).max() < 1e-4, "must reproduce the model"
            columns = np.arange(head * d_head, (head + 1) * d_head)
            np.savez(
                Path(directory) / f"{subject}_{layer}_{head}.npz",
                S=s, Q=q, K=k, V=v,
                w_q_norm=np.linalg.norm(weights[:, columns]),
                w_k_norm=np.linalg.norm(weights[:, d_model + columns]),
                w_v_norm=np.linalg.norm(weights[:, 2 * d_model + columns]),
            )  # fmt: skip


def gpt2_instance(directory, subject, layer, head, n):
    with np.load(Path(directory) / f"{subject}_{layer}_{head}.npz") as saved:
        instance = {key: saved[key][:n] for key in ("S", "Q", "K", "V")}
        instance.update({key: float(saved[key]) for key in ("w_q_norm", "w_k_norm", "w_v_norm")})
    return instance
