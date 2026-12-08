"""Train one model at one softmax budget. Run with CUDA_VISIBLE_DEVICES set. Keeps the state with the best validation score."""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retrain_data import CACHE, SETTINGS, promoter_tensors, story_batch, story_tokens  # noqa: E402
from model import PromoterClassifier, StoryModel  # noqa: E402


def run_name(task, family, t, seed):
    return f"{task}_{family}_t{t:g}_seed{seed}"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_promoter(family, t):
    config, tensors = SETTINGS["promoter"], promoter_tensors()
    return PromoterClassifier(tensors["embedding"], config["heads"], config["d_ff"], config["max_len"], family, t), tensors


def build_stories(family, t):
    config = SETTINGS["stories"]
    return StoryModel(config["vocabulary"], config["d_model"], config["heads"], config["layers"], config["d_ff"], config["N"], family, t)


@torch.inference_mode()
def accuracy(model, ids, labels, device, batch=256):
    model.eval()
    hits = sum((model(ids[i : i + batch].to(device)).argmax(-1).cpu() == labels[i : i + batch]).sum().item() for i in range(0, len(ids), batch))
    model.train()
    return hits / len(ids)


@torch.inference_mode()
def story_loss(model, tokens, device):
    """Cross entropy in nats on fixed windows, so that every run sees the same text."""
    config = SETTINGS["stories"]
    generator = np.random.default_rng(config["eval_seed"])
    model.eval()
    total = 0.0
    for _ in range(config["eval_batches"]):
        ids, targets = story_batch(tokens, config["batch"], config["N"], generator)
        total += F.cross_entropy(model(ids.to(device)).flatten(0, 1), targets.to(device).flatten()).item()
    model.train()
    return total / config["eval_batches"]


def train_promoter(family, t, seed, device, epochs, limit):
    config = SETTINGS["promoter"]
    model, tensors = build_promoter(family, t)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    train_ids, train_labels = tensors["train"]
    best, history, state, started = -1.0, [], None, time.perf_counter()
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        order = torch.randperm(len(train_ids), generator=generator)
        for count, start in enumerate(range(0, len(order), config["batch"])):
            if limit and count >= limit:
                break
            chosen = order[start : start + config["batch"]]
            loss = F.cross_entropy(model(train_ids[chosen].to(device)), train_labels[chosen].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        score = accuracy(model, *tensors["valid"], device)
        history.append({"epoch": epoch + 1, "valid": score, "train_loss": loss.item(), "seconds": time.perf_counter() - started})
        if score > best:
            best, state = score, {key: value.cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(state)
    return model, {"metric": "accuracy", "valid": best, "test": accuracy(model, *tensors["test"], device)}, history


def train_stories(family, t, seed, device, steps):
    config = SETTINGS["stories"]
    model = build_stories(family, t).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    train_tokens, valid_tokens = story_tokens("train"), story_tokens("valid")
    generator = np.random.default_rng(seed)
    best, history, state, started = math.inf, [], None, time.perf_counter()
    for step in range(1, steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = config["lr"] * 0.5 * (1 + math.cos(math.pi * step / steps))
        ids, targets = story_batch(train_tokens, config["batch"], config["N"], generator)
        loss = F.cross_entropy(model(ids.to(device)).flatten(0, 1), targets.to(device).flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % config["eval_every"] == 0 or step == steps:
            score = story_loss(model, valid_tokens, device)
            history.append({"step": step, "valid": score, "train_loss": loss.item(), "seconds": time.perf_counter() - started})
            if score < best:
                best, state = score, {key: value.cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(state)
    return model, {"metric": "cross_entropy", "valid": best, "test": story_loss(model, story_tokens("test"), device)}, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["promoter", "stories"])
    parser.add_argument("family", choices=["standard", "uniform", "row", "frobenius", "paper_product"])
    parser.add_argument("--t", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=SETTINGS["promoter"]["epochs"])
    parser.add_argument("--steps", type=int, default=SETTINGS["stories"]["steps"])
    parser.add_argument("--limit", type=int, default=0, help="steps per epoch, for a pilot")
    parser.add_argument("--pilot", action="store_true", help="keep nothing")
    arguments = parser.parse_args()
    seed_everything(arguments.seed)
    device = torch.device("cuda")
    if arguments.task == "promoter":
        model, scores, history = train_promoter(arguments.family, arguments.t, arguments.seed, device, arguments.epochs, arguments.limit)
    else:
        model, scores, history = train_stories(arguments.family, arguments.t, arguments.seed, device, arguments.steps)
    record = {"task": arguments.task, "family": arguments.family, "t": arguments.t, "seed": arguments.seed, **scores, "peak_MiB": torch.cuda.max_memory_allocated() / 2**20, "seconds": history[-1]["seconds"], "history": history}
    print(json.dumps({key: value for key, value in record.items() if key != "history"}), flush=True)
    if not arguments.pilot:
        directory = CACHE / "runs"
        directory.mkdir(parents=True, exist_ok=True)
        name = run_name(arguments.task, arguments.family, arguments.t, arguments.seed)
        torch.save(model.state_dict(), directory / f"{name}.pt")
        (directory / f"{name}.json").write_text(json.dumps(record))


if __name__ == "__main__":
    main()
