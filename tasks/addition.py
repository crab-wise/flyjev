"""M1: bounded addition (a + b <= 100), ported from arXiv 2610.10014 onto FlyWire.

Task, split, encoding, loss and hyperparameters follow the paper's `configs/addition.json`.
The split file is from github.com/joonghui0926/drosophila-connectome-cognitive-tasks (MIT,
Cho, Kang & Kim 2026).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from fly.connectome import Connectome
from fly.model import FlyRNN

SPLIT_FILE = Path(__file__).parent / "data" / "bounded-arithmetic-split-v1.json"
N_IN, N_OUT = 47, 101  # 22 + 22 digit channels + 3 operator channels; answers 0..100
INTERFACE_SEED = DATA_SEED = 20260912


def encode(a: int, b: int) -> np.ndarray:
    """Fixed 47-channel code: one-hot hundreds/tens/ones for a and b, then the '+' operator."""
    x = np.zeros(N_IN, dtype=np.float32)
    for offset, v in [(0, a), (22, b)]:
        hundreds, rest = divmod(v, 100)
        x[offset + hundreds] = x[offset + 2 + rest // 10] = x[offset + 12 + rest % 10] = 1
    x[44] = 1
    return x


def load_split(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    rows = [r for r in json.loads(SPLIT_FILE.read_text())["examples"] if r["split"] == split and r["op"] == "+"]
    x = np.stack([encode(r["a"], r["b"]) for r in rows])
    return torch.from_numpy(x), torch.tensor([r["y"] for r in rows])


def select_interface(c: Connectome, input_group: int = 64, output_group: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Random input neurons (with outgoing edges) and disjoint output neurons (with incoming edges).

    Rewiring preserves degrees, so the same interface is valid on every rewired graph.
    """
    rng = np.random.default_rng(INTERFACE_SEED)
    inputs = rng.choice(np.unique(c.pre), size=N_IN * input_group, replace=False)
    outputs = rng.choice(np.setdiff1d(np.unique(c.post), inputs), size=N_OUT * output_group, replace=False)
    return inputs.reshape(N_IN, input_group), outputs.reshape(N_OUT, output_group)


def load_trained(c: Connectome, checkpoint: Path, seed: int, device: str) -> FlyRNN:
    """Rebuild a model (same interface and scaling as training) with the best-validation weights."""
    inputs, outputs = select_interface(c)
    model = FlyRNN(c, inputs, outputs, N_IN, init="topology", readout_steps=4, logit_scale=10.0, seed=seed).to(device)
    with torch.no_grad():
        model.theta.copy_(torch.load(checkpoint, map_location=device)["best_theta"])
    return model.eval()


@torch.no_grad()
def predict(model: FlyRNN, pairs: list[tuple[int, int]], device: str, steps: int = 64, batch: int = 128) -> np.ndarray:
    x = torch.from_numpy(np.stack([encode(a, b) for a, b in pairs])).to(device)
    return torch.cat([model(x[i : i + batch, None].expand(-1, steps, -1))[0].argmax(1) for i in range(0, len(x), batch)]).cpu().numpy()


def loss_fn(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Cross-entropy plus the ranked-probability (ordinal CDF) loss."""
    cdf = logits.softmax(1).cumsum(1)[:, :-1]
    target_cdf = (y[:, None] <= torch.arange(N_OUT - 1, device=y.device)).float()
    return F.cross_entropy(logits, y) + (cdf - target_cdf).square().mean()


@torch.no_grad()
def evaluate(model: FlyRNN, x: torch.Tensor, y: torch.Tensor, steps: int, batch: int) -> dict:
    model.eval()
    losses, preds = [], []
    for i in range(0, len(x), batch):
        logits, _ = model(x[i : i + batch, None].expand(-1, steps, -1))
        losses.append(loss_fn(logits, y[i : i + batch]).item() * len(logits))
        preds.append(logits.argmax(1))
    pred = torch.cat(preds)
    return {
        "loss": sum(losses) / len(x),
        "accuracy": (pred == y).float().mean().item(),
        "mae": (pred - y).abs().float().mean().item(),
    }


def train(
    c: Connectome,
    *,
    seed: int,
    device: str,
    radius_from: Connectome | None = None,
    max_epochs: int = 100,
    min_epochs: int = 20,
    patience: int = 15,
    steps: int = 64,
    batch: int = 128,
    log: Callable[[dict], None] = print,
    checkpoint: Path | None = None,
    on_checkpoint: Callable[[], None] = lambda: None,
    checkpoint_every: int = 5,
) -> dict:
    """Train one run. With `checkpoint`, state is saved every `checkpoint_every` epochs and a rerun resumes from it."""
    torch.manual_seed(seed)
    inputs, outputs = select_interface(c)
    make = lambda g, r: FlyRNN(g, inputs, outputs, N_IN, init="topology", radius=r, readout_steps=4, logit_scale=10.0, seed=seed)  # noqa: E731
    # radius_from: rescale this graph to the spectral radius of another (the real graph), same seed.
    radius = make(radius_from, None).to(device).spectral_radius() if radius_from is not None else None
    model = make(c, radius).to(device)
    opt = torch.optim.AdamW([model.theta], lr=1e-3, weight_decay=1e-4)  # theta only, as in the paper
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = [
        tuple(t.to(device) for t in load_split(s)) for s in ("train", "validation", "test")
    ]

    best = {"loss": float("inf")}
    best_theta, bad_epochs, history = None, 0, []
    if checkpoint is not None and checkpoint.exists():
        state = torch.load(checkpoint, map_location=device)
        with torch.no_grad():
            model.theta.copy_(state["theta"])
        opt.load_state_dict(state["opt"])
        best, best_theta, bad_epochs, history = state["best"], state["best_theta"], state["bad_epochs"], state["history"]
        log({"resumed_from_epoch": len(history)})
    for epoch in range(len(history) + 1, max_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        order = np.random.default_rng(np.random.SeedSequence([DATA_SEED, epoch])).permutation(len(x_tr))
        for i in range(0, len(order), batch):
            idx = torch.from_numpy(order[i : i + batch]).to(device)
            logits, _ = model(x_tr[idx, None].expand(-1, steps, -1))
            loss = loss_fn(logits, y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([model.theta], 1.0)
            opt.step()
        val = evaluate(model, x_va, y_va, steps, batch)
        record = {"epoch": epoch, "train_loss": loss.item(), **{f"val_{k}": v for k, v in val.items()}, "sec": time.perf_counter() - t0}
        history.append(record)
        log(record)
        if val["loss"] < best["loss"]:
            best, best_theta, bad_epochs = {**val, "epoch": epoch}, model.theta.detach().clone(), 0
        else:
            bad_epochs += 1
        stop = epoch >= min_epochs and bad_epochs >= patience
        if checkpoint is not None and (epoch % checkpoint_every == 0 or stop or epoch == max_epochs):
            state = {"theta": model.theta.detach(), "opt": opt.state_dict(), "best": best, "best_theta": best_theta,
                     "bad_epochs": bad_epochs, "history": history}
            torch.save(state, checkpoint.with_suffix(".part"))
            checkpoint.with_suffix(".part").rename(checkpoint)
            on_checkpoint()
        if stop:
            break

    with torch.no_grad():
        model.theta.copy_(best_theta)
    test = evaluate(model, x_te, y_te, steps, batch)
    return {
        "seed": seed,
        "radius": radius,
        "spectral_radius": model.spectral_radius(),
        "best_epoch": best["epoch"],
        "epochs_run": len(history),
        "val_accuracy": best["accuracy"],
        "test_accuracy": test["accuracy"],
        "test_mae": test["mae"],
        "sec_per_epoch": float(np.mean([h["sec"] for h in history])),
        "history": history,
    }
