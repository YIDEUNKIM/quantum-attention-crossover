"""Datasets of the retraining experiment, at pinned revisions. Downloads are read as data: parquet, tokenizer JSON, and tensors only."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
ASSUMPTIONS = yaml.safe_load((ROOT / "configs/assumptions.yaml").read_text())
SETTINGS = ASSUMPTIONS["retrain"]
CACHE = ROOT / SETTINGS["checkpoint_directory"]


def promoter_tensors():
    """Token ids, labels and the pretrained embedding. The test file splits in two as in the authors' script, with our own seed."""
    config = SETTINGS["promoter"]
    path = CACHE / "promoter.pt"
    if path.exists():
        return torch.load(path, weights_only=True)
    download = lambda name: hf_hub_download(config["dataset"], name, repo_type="dataset", revision=config["revision"])
    tokenizer = Tokenizer.from_file(hf_hub_download(config["tokens_from"], "tokenizer.json", revision=config["tokens_revision"]))
    tokenizer.enable_truncation(config["max_len"])
    tokenizer.enable_padding(pad_id=0, length=config["max_len"])

    def encode(name):
        frame = pd.read_parquet(download(name))
        ids = torch.tensor([item.ids for item in tokenizer.encode_batch(frame["seq"].tolist())])
        return ids, torch.tensor(frame["label"].to_numpy())

    train_ids, train_labels = encode(config["train_file"])
    test_ids, test_labels = encode(config["test_file"])
    longest = int(max((train_ids != 0).sum(1).max(), (test_ids != 0).sum(1).max()))
    train_ids, test_ids = train_ids[:, :longest], test_ids[:, :longest]  # padding beyond the longest sequence only costs time
    order = torch.randperm(len(test_ids), generator=torch.Generator().manual_seed(ASSUMPTIONS["seed"]))
    half = len(order) // 2
    state = torch.load(hf_hub_download(config["tokens_from"], "pytorch_model.bin", revision=config["tokens_revision"]), map_location="cpu", weights_only=True)
    tensors = {
        "train": (train_ids, train_labels), "valid": (test_ids[order[:half]], test_labels[order[:half]]),
        "test": (test_ids[order[half:]], test_labels[order[half:]]),
        "embedding": state[config["embedding_key"]].float().clone(),
    }  # fmt: skip
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save(tensors, path)
    return tensors


def story_tokens(split):
    """Token ids of one split, in the most frequent tokens of the training shard, the last id standing for all others."""
    size = SETTINGS["stories"]["vocabulary"]
    path = CACHE / f"stories_{split}_top{size}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    counts = np.bincount(raw_story_tokens("train"))
    table = np.full(counts.size + 1, size - 1, dtype=np.uint16)
    table[np.argsort(-counts, kind="stable")[: size - 1]] = np.arange(size - 1)
    np.save(path, table[raw_story_tokens(split)])
    return np.load(path, mmap_mode="r")


def raw_story_tokens(split):
    """GPT-2 token ids of one split as a flat array, stories joined by the end-of-text token."""
    config = SETTINGS["stories"]
    path = CACHE / f"stories_{split}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    frame = pd.read_parquet(hf_hub_download(config["dataset"], config[f"{split}_file"], repo_type="dataset", revision=config["revision"]))
    tokenizer = Tokenizer.from_file(hf_hub_download(config["tokens_from"], "tokenizer.json", revision=config["tokens_revision"]))
    ending = tokenizer.token_to_id("<|endoftext|>")
    ids = [token for item in tokenizer.encode_batch(frame["text"].tolist()) for token in (*item.ids, ending)]
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, np.array(ids, dtype=np.uint16))
    return np.load(path, mmap_mode="r")


def story_batch(tokens, size, length, generator):
    """Random windows, with the next tokens as targets."""
    starts = generator.integers(0, len(tokens) - length - 1, size)
    windows = np.stack([tokens[start : start + length + 1] for start in starts]).astype(np.int64)
    return torch.from_numpy(windows[:, :-1]), torch.from_numpy(windows[:, 1:])
