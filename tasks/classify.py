"""M2/M3: train one arm on one text task, with early stopping on validation loss and calibrated test metrics.

Arms:
  tfidf, glove-lr      logistic-regression floors (CPU, seconds)
  gru, gru-matched     GRU at a val-tuned default size, or parameter-matched to the fly's edge count
  fly, fly-rewired     FlyWire network (or a degree-preserving rewire), only edge scalars trained
  fly-rewired-matched  rewire rescaled to the real graph's spectral radius (same dynamical regime)
  fly-reservoir        FlyWire frozen, linear readout on all readout-class neurons trained
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from fly.baselines import GRUClassifier, gru_hidden_for, mean_glove_lr, tfidf_lr
from fly.connectome import Connectome, rewire
from fly.metrics import calibrated_metrics
from fly.model import FlyRNN
from tasks.text import Split, Task, WordVectors, subsample

READOUT = {"descending": dict(super_class="descending"), "mbon": dict(cell_class="MBON")}


class FlyText(nn.Module):
    """Words enter the sensory neurons one at a time (each held `steps_per_word` steps), then `settle` steps.

    Sequences are left-padded with zero input. The network starts at rest and stays at rest under
    zero input, so left-padding is exactly equivalent to starting later.
    """

    def __init__(self, fly: FlyRNN, vectors: np.ndarray, steps_per_word: int = 3, settle: int = 5, readout: nn.Linear | None = None, readout_neurons: np.ndarray | None = None):
        super().__init__()
        self.fly, self.steps_per_word, self.settle, self.readout = fly, steps_per_word, settle, readout
        self.embed = nn.Embedding.from_pretrained(torch.from_numpy(vectors), freeze=True, padding_idx=0)
        if readout_neurons is not None:
            self.register_buffer("readout_neurons", torch.from_numpy(readout_neurons).long())

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        B, L = ids.shape
        # Right-padded ids -> left-padded, so every sequence ends (and settles) at the same step.
        shift = (L - lengths)[:, None]
        pos = (torch.arange(L, device=ids.device)[None] - shift) % L
        ids = torch.where(torch.arange(L, device=ids.device)[None] >= shift, ids.gather(1, pos), 0)
        x = self.embed(ids).repeat_interleave(self.steps_per_word, dim=1)
        x = F.pad(x, (0, 0, 0, self.settle))
        logits, h = self.fly(x)
        if self.readout is not None:
            return self.readout(h[self.readout_neurons].T)
        return logits


def _batches(lengths: np.ndarray, batch: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Shuffle, then sort by length within chunks of 50 batches so each batch has similar lengths."""
    order = rng.permutation(len(lengths))
    out = []
    for i in range(0, len(order), 50 * batch):
        chunk = order[i : i + 50 * batch]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        out += [chunk[j : j + batch] for j in range(0, len(chunk), batch)]
    return [out[i] for i in rng.permutation(len(out))]


def _tensors(split: Split, wv: WordVectors, max_len: int):
    ids = [wv.ids(t, max_len) for t in split.texts]
    ids = [x if len(x) else np.zeros(1, np.int64) for x in ids]
    lengths = np.array([len(x) for x in ids])
    padded = np.zeros((len(ids), lengths.max()), np.int64)
    for i, x in enumerate(ids):
        padded[i, : len(x)] = x
    return torch.from_numpy(padded), torch.from_numpy(lengths), torch.from_numpy(split.y)


@torch.no_grad()
def _logits(model: nn.Module, data, batch: int, device: str) -> np.ndarray:
    model.eval()
    ids, lengths, _ = data
    order = np.argsort(lengths.numpy())
    out = np.zeros((len(ids), _n_out(model)), np.float32)
    for i in range(0, len(order), batch):
        idx = order[i : i + batch]
        L = int(lengths[idx].max())
        out[idx] = model(ids[idx, :L].to(device), lengths[idx].to(device)).float().cpu().numpy()
    return out


def _n_out(model: nn.Module) -> int:
    if isinstance(model, GRUClassifier):
        return model.readout.out_features
    if model.readout is not None:
        return model.readout.out_features
    return model.fly.output_groups.shape[0]


def _fit(model: nn.Module, params, train, val, *, device, lr, max_epochs, patience, batch, seed, log,
         checkpoint: Path | None = None, on_checkpoint: Callable[[], None] = lambda: None) -> tuple[nn.Module, list[dict]]:
    """Early stopping on validation loss (patience epochs without improvement); max_epochs is only a budget cap.

    With `checkpoint`, trainable weights, optimizer state and history are saved every epoch and a rerun
    resumes from them, so a run that hits the cap while still improving can be extended.
    """
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    ids, lengths, y = train
    best, best_params, bad, history = float("inf"), None, 0, []
    if checkpoint is not None and checkpoint.exists():
        state = torch.load(checkpoint, map_location=device)
        with torch.no_grad():
            for p, v in zip(params, state["params"]):
                p.copy_(v)
        opt.load_state_dict(state["opt"])
        best, best_params, bad, history = state["best"], state["best_params"], state["bad"], state["history"]
        log({"resumed_from_epoch": len(history)})
    for epoch in range(len(history) + 1, max_epochs + 1):
        if bad >= patience:
            break
        t0 = time.perf_counter()
        model.train()
        # Per-epoch RNG, so a resumed run sees exactly the same batches.
        for idx in _batches(lengths.numpy(), batch, np.random.default_rng([seed, epoch])):
            L = int(lengths[idx].max())
            logits = model(ids[idx, :L].to(device), lengths[idx].to(device))
            loss = F.cross_entropy(logits, y[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        val_logits = _logits(model, val, batch, device)
        val_loss = F.cross_entropy(torch.from_numpy(val_logits), val[2]).item()
        val_acc = float((val_logits.argmax(1) == val[2].numpy()).mean())
        history.append({"epoch": epoch, "val_loss": val_loss, "val_accuracy": val_acc, "sec": time.perf_counter() - t0})
        log(history[-1])
        if val_loss < best:
            best, bad = val_loss, 0
            best_params = [p.detach().clone() for p in params]
        else:
            bad += 1
        if checkpoint is not None:
            state = {"params": [p.detach() for p in params], "opt": opt.state_dict(), "best": best,
                     "best_params": best_params, "bad": bad, "history": history}
            torch.save(state, checkpoint.with_suffix(".part"))
            checkpoint.with_suffix(".part").rename(checkpoint)
            on_checkpoint()
    with torch.no_grad():
        for p, v in zip(params, best_params):
            p.copy_(v)
    return model, history


def run(
    arm: str,
    task: Task,
    wv: WordVectors,
    *,
    seed: int = 0,
    n_per_class: int | None = None,
    c: Connectome | None = None,
    rewire_seed: int = 1,
    readout: str = "descending",
    init: str = "topology",
    radius: float | None = None,
    max_len: int = 32,
    device: str = "cpu",
    max_epochs: int = 40,
    patience: int = 5,
    batch: int = 64,
    log: Callable[[dict], None] = print,
    checkpoint: Path | None = None,
    on_checkpoint: Callable[[], None] = lambda: None,
) -> dict:
    torch.manual_seed(seed)
    train = subsample(task.train, n_per_class, seed)
    n_out = len(task.labels)
    record = {"task": task.name, "arm": arm, "seed": seed, "n_per_class": n_per_class, "n_train": len(train.y)}

    if arm in ("tfidf", "glove-lr"):
        val_logits, test_logits, C = tfidf_lr(train, task.val, task.test) if arm == "tfidf" else mean_glove_lr(train, task.val, task.test, wv)
        return {**record, "C": C, **calibrated_metrics(val_logits, task.val.y, test_logits, task.test.y)}

    tr, va, te = (_tensors(s, wv, max_len) for s in (train, task.val, task.test))
    if arm in ("gru", "gru-matched"):
        hidden = 256 if arm == "gru" else gru_hidden_for(2_700_429, wv.vectors.shape[1], n_out)
        model = GRUClassifier(wv.vectors, hidden, n_out).to(device)
        params = [p for p in model.parameters() if p.requires_grad]
        record["hidden"], lr = hidden, 1e-3
    elif arm in ("fly", "fly-rewired", "fly-rewired-matched", "fly-reservoir"):
        rng = np.random.default_rng(seed)
        out_pool = c.neurons(**READOUT[readout])
        k = len(out_pool) // n_out
        groups = rng.choice(out_pool, size=(n_out, k), replace=False)
        make = lambda g, r: FlyRNN(g, c.neurons(super_class="sensory"), groups, wv.vectors.shape[1], init=init, radius=r, seed=seed)  # noqa: E731
        if arm == "fly-rewired-matched":
            radius = radius or make(c, None).to(device).spectral_radius()
        fly = make(rewire(c, rewire_seed) if arm.startswith("fly-rewired") else c, radius)
        if arm == "fly-reservoir":
            fly.theta.requires_grad_(False)
            model = FlyText(fly, wv.vectors, readout=nn.Linear(len(out_pool), n_out), readout_neurons=out_pool)
            params = list(model.readout.parameters())
        else:
            model = FlyText(fly, wv.vectors)
            params = [fly.theta, fly.logit_scale]
        model = model.to(device)
        record |= {"readout": readout, "init": init, "output_groups": f"{n_out}x{k}", "rewire_seed": rewire_seed if arm.startswith("fly-rewired") else None, "radius": radius}
        lr = 1e-3
    else:
        raise ValueError(f"unknown arm: {arm}")

    record["trainable_params"] = sum(p.numel() for p in params)
    model, history = _fit(model, params, tr, va, device=device, lr=lr, max_epochs=max_epochs, patience=patience, batch=batch, seed=seed, log=log,
                          checkpoint=checkpoint, on_checkpoint=on_checkpoint)
    val_logits, test_logits = _logits(model, va, batch, device), _logits(model, te, batch, device)
    return {
        **record,
        "best_epoch": int(np.argmin([h["val_loss"] for h in history]) + 1),
        "epochs_run": len(history),
        "sec_per_epoch": float(np.mean([h["sec"] for h in history])),
        **calibrated_metrics(val_logits, task.val.y, test_logits, task.test.y),
        "history": history,
    }
