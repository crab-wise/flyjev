"""A fruit fly is your fraud team: every credit-card transaction is a smell.

No language model, no embeddings. Each of a transaction's 29 numeric features drives one of the fly's
olfactory receptor types (one glomerulus per feature). The whole FlyWire connectome runs, and the
mushroom-body output neurons (MBONs) vote approach (approve) or avoid (block). Only the fly's
connection strengths are trained.

Data: the ULB credit-card fraud dataset (OpenML 1597, public): 284,807 transactions over two days,
492 frauds (0.17%). Features: V1..V28 (anonymized PCA components) and log(1 + Amount); Time is dropped.
"""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn

from fly.connectome import Connectome
from fly.model import FlyRNN

URL = "https://data.openml.org/datasets/0000/1597/dataset_1597.pq"
FILE = "fraud/creditcard.pq"
NEG_PER_POS = 20  # legit transactions sampled per fraud, fresh each epoch


@dataclass
class Split:
    x: np.ndarray  # (n, 29) standardized, clipped to +-5
    y: np.ndarray  # (n,) 1 = fraud


def load(data_dir: Path, split: str = "random") -> tuple[Split, Split, Split]:
    """70/15/15 split, standardized with training statistics.

    split="random": stratified (seed 0). split="time": the earliest 70% of transactions train, the next
    15% validate, the latest 15% test, i.e. the model is scored on transactions from its future.
    """
    path = data_dir / FILE
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    df = pd.read_parquet(path)
    x = np.column_stack([df[[f"V{i}" for i in range(1, 29)]].to_numpy(), np.log1p(df.Amount.to_numpy())]).astype(np.float32)
    y = df.Class.astype(int).to_numpy()
    if split == "time":
        order = np.argsort(df.Time.to_numpy(), kind="stable")
        a, b = int(0.7 * len(order)), int(0.85 * len(order))
        (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = ((x[i], y[i]) for i in (order[:a], order[a:b], order[b:]))
    else:
        x_tr, x_rest, y_tr, y_rest = train_test_split(x, y, test_size=0.3, stratify=y, random_state=0)
        x_va, x_te, y_va, y_te = train_test_split(x_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=0)
    mean, std = x_tr.mean(0), x_tr.std(0)
    z = lambda a: np.clip((a - mean) / std, -5, 5).astype(np.float32)  # noqa: E731
    return Split(z(x_tr), y_tr), Split(z(x_va), y_va), Split(z(x_te), y_te)


def metrics(p: np.ndarray, y: np.ndarray) -> dict:
    """AUPRC is the headline (0.17% positives make accuracy meaningless); NLL and Brier measure calibration."""
    p = np.clip(p, 1e-7, 1 - 1e-7)
    caught = (p >= 0.5)[y == 1].mean()
    false_alarms = (p >= 0.5)[y == 0].mean()
    return {"auprc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "nll": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()), "brier": float(((p - y) ** 2).mean()),
            "recall_at_0.5": float(caught), "false_alarm_rate_at_0.5": float(false_alarms)}


def baselines(train: Split, val: Split, test: Split) -> dict:
    out = {"always legit": metrics(np.full(len(test.y), train.y.mean()), test.y)}
    best = min((LogisticRegression(C=C, max_iter=5000).fit(train.x, train.y) for C in (0.01, 0.1, 1.0, 10.0)),
               key=lambda m: metrics(m.predict_proba(val.x)[:, 1], val.y)["nll"])
    out["logistic regression"] = metrics(best.predict_proba(test.x)[:, 1], test.y)
    # Tuned on validation NLL (lr 0.1 with no regularization diverges on this data).
    hgb = HistGradientBoostingClassifier(learning_rate=0.05, l2_regularization=10.0, min_samples_leaf=50, max_iter=2000,
                                         early_stopping=True, validation_fraction=0.15, n_iter_no_change=50,
                                         random_state=0).fit(train.x, train.y)
    out["gradient-boosted trees"] = metrics(hgb.predict_proba(test.x)[:, 1], test.y)
    return out


class FraudFly(nn.Module):
    """Feature i drives every receptor neuron of olfactory type i; fraud logit = avoid - approach MBON activity."""

    def __init__(self, c: Connectome, d: int, steps: int = 10, seed: int = 0):
        super().__init__()
        rng = np.random.default_rng(seed)
        orn = c.neurons(cell_class="olfactory")
        if c.cell_type is None:
            raise ValueError("graph has no cell types; rebuild it with fly.connectome.build")
        types = pd.Series(c.cell_type[orn], index=orn)
        chosen = types.value_counts().index[:d]  # the d largest receptor types, one per feature
        groups = [types.index[types == t].to_numpy() for t in chosen]
        mbons = rng.permutation(c.neurons(cell_class="MBON"))
        self.fly = FlyRNN(c, groups, mbons[: 2 * (len(mbons) // 2)].reshape(2, -1), d, init="topology",
                          readout_steps=3, logit_scale=10.0, seed=seed)  # output groups: [approach, avoid]
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.steps = steps
        self.receptor_types = list(chosen)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, d) -> (B,) fraud logit
        logits, _ = self.fly(x[:, None].expand(-1, self.steps, -1))
        return logits[:, 1] - logits[:, 0] + self.bias


@torch.no_grad()
def predict(model: FraudFly, split: Split, device: str, log_r: float, batch: int = 1024) -> np.ndarray:
    """Fraud probability at the true base rate (the model trains on subsampled legit; log_r corrects for it)."""
    model.eval()
    x = torch.from_numpy(split.x)
    logits = torch.cat([model(x[i : i + batch].to(device)).float().cpu() for i in range(0, len(x), batch)])
    return torch.sigmoid(logits + log_r).numpy()


def train(c: Connectome, data_dir: Path, *, seed: int, device: str, split: str = "random", max_epochs: int = 60, patience: int = 8,
          batch: int = 128, log: Callable[[dict], None] = print, checkpoint: Path | None = None,
          on_checkpoint: Callable[[], None] = lambda: None) -> dict:
    """Early stopping on validation NLL; max_epochs is a budget cap. Checkpoints every epoch; reruns resume."""
    torch.manual_seed(seed)
    tr, va, te = load(data_dir, split)
    model = FraudFly(c, tr.x.shape[1], seed=seed).to(device)
    params = [model.fly.theta, model.fly.logit_scale, model.bias]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.0)
    pos, neg = np.flatnonzero(tr.y == 1), np.flatnonzero(tr.y == 0)
    log_r = float(np.log(NEG_PER_POS * len(pos) / len(neg)))  # prior-shift correction for negative subsampling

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
        rng = np.random.default_rng([seed, epoch])
        idx = rng.permutation(np.concatenate([pos, rng.choice(neg, NEG_PER_POS * len(pos), replace=False)]))
        for i in range(0, len(idx), batch):
            b = idx[i : i + batch]
            logit = model(torch.from_numpy(tr.x[b]).to(device))
            loss = F.binary_cross_entropy_with_logits(logit, torch.from_numpy(tr.y[b]).float().to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        val = metrics(predict(model, va, device, log_r), va.y)
        history.append({"epoch": epoch, **{f"val_{k}": v for k, v in val.items()}, "sec": time.perf_counter() - t0})
        log(history[-1])
        if val["nll"] < best:
            best, bad, best_params = val["nll"], 0, [p.detach().clone() for p in params]
        else:
            bad += 1
        if checkpoint is not None:
            torch.save({"params": [p.detach() for p in params], "opt": opt.state_dict(), "best": best,
                        "best_params": best_params, "bad": bad, "history": history}, checkpoint.with_suffix(".part"))
            checkpoint.with_suffix(".part").rename(checkpoint)
            on_checkpoint()
    with torch.no_grad():
        for p, v in zip(params, best_params):
            p.copy_(v)
    return {"seed": seed, "split": split, "receptor_types": model.receptor_types, "best_epoch": int(np.argmin([h["val_nll"] for h in history]) + 1),
            "epochs_run": len(history), **metrics(predict(model, te, device, log_r), te.y), "history": history}
