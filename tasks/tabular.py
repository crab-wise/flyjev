"""One fly brain, many jobs: fraud, wine, spam and phishing, all smelled through its olfactory receptors.

Every job is an approach/avoid decision on a few dozen numbers:
  fraud     avoid a fraudulent card transaction      29 features   (OpenML 1597)
  wine      approach a good wine (quality >= 7)      12 features   (UCI 186: 11 chemical measurements + red/white)
  spam      avoid a spam email                       57 features   (UCI 94: word/char frequencies, log1p)
  phishing  avoid a phishing website                 30 features   (UCI 327: URL/domain/page signals)

Input: feature i of any job drives every receptor neuron of olfactory type i (mod 49), so jobs share
receptor types. The 4 smallest receptor types are reserved as "context smells": the active job's
context type is held on, so the fly knows which job it is doing (like hunger or thirst state).
Output: the same approach/avoid MBON groups for every job. Only connection strengths are trained.
"""

from __future__ import annotations

import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from torch import nn

from fly.connectome import Connectome
from fly.model import FlyRNN
from tasks import fraud as fraud_task

TASKS = ["fraud", "wine", "spam", "phishing"]
APPROACH = {"wine"}  # target = good thing to approach; for the others the target is the thing to avoid
N_FEATURE_TYPES = 49  # 53 olfactory receptor types minus 4 context types
FRAUD_NEG_PER_POS = fraud_task.NEG_PER_POS
UCI = {
    "wine": "https://archive.ics.uci.edu/static/public/186/wine+quality.zip",
    "spam": "https://archive.ics.uci.edu/static/public/94/spambase.zip",
    "phishing": "https://archive.ics.uci.edu/static/public/327/phishing+websites.zip",
}


@dataclass
class Split:
    x: np.ndarray  # (n, d) standardized, clipped to +-5
    y: np.ndarray  # (n,) 1 = target class (fraud / good wine / spam / phishing)


def _fetch(name: str, data_dir: Path) -> Path:
    folder = data_dir / name
    if not folder.exists() or not any(folder.glob("*.zip")):
        folder.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(UCI[name], folder / f"{name}.zip")
        with zipfile.ZipFile(folder / f"{name}.zip") as z:
            z.extractall(folder)
    return folder


def _raw(name: str, data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    if name == "wine":
        f = _fetch("wine", data_dir)
        red, white = (pd.read_csv(f / f"winequality-{c}.csv", sep=";") for c in ("red", "white"))
        df = pd.concat([red.assign(red=1.0), white.assign(red=0.0)], ignore_index=True)
        return df.drop(columns="quality").to_numpy(np.float32), (df.quality >= 7).to_numpy(int)
    if name == "spam":
        a = np.loadtxt(_fetch("spam", data_dir) / "spambase.data", delimiter=",", dtype=np.float32)
        return np.log1p(a[:, :-1]), a[:, -1].astype(int)
    if name == "phishing":
        lines = (_fetch("phishing", data_dir) / "Training Dataset.arff").read_text().splitlines()
        a = np.array([[float(v) for v in ln.split(",")] for ln in lines if ln and ln[0] in "-01"], np.float32)
        return a[:, :-1], (a[:, -1] == -1).astype(int)  # Result -1 = phishing
    raise ValueError(name)


def load(name: str, data_dir: Path) -> tuple[Split, Split, Split]:
    """Stratified 70/15/15 split (seed 0), standardized with training statistics."""
    if name == "fraud":
        return tuple(Split(s.x, s.y) for s in fraud_task.load(data_dir))
    x, y = _raw(name, data_dir)
    x_tr, x_rest, y_tr, y_rest = train_test_split(x, y, test_size=0.3, stratify=y, random_state=0)
    x_va, x_te, y_va, y_te = train_test_split(x_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=0)
    mean, std = x_tr.mean(0), x_tr.std(0) + 1e-6
    z = lambda a: np.clip((a - mean) / std, -5, 5).astype(np.float32)  # noqa: E731
    return Split(z(x_tr), y_tr), Split(z(x_va), y_va), Split(z(x_te), y_te)


metrics = fraud_task.metrics


def baselines(name: str, data_dir: Path) -> dict:
    tr, va, te = load(name, data_dir)
    lr = min((LogisticRegression(C=C, max_iter=5000).fit(tr.x, tr.y) for C in (0.01, 0.1, 1.0, 10.0)),
             key=lambda m: metrics(m.predict_proba(va.x)[:, 1], va.y)["nll"])
    hgb = HistGradientBoostingClassifier(learning_rate=0.05, l2_regularization=10.0, min_samples_leaf=50, max_iter=2000,
                                         early_stopping=True, validation_fraction=0.15, n_iter_no_change=50,
                                         random_state=0).fit(tr.x, tr.y)
    return {"prior": metrics(np.full(len(te.y), tr.y.mean()), te.y),
            "logistic regression": metrics(lr.predict_proba(te.x)[:, 1], te.y),
            "gradient-boosted trees": metrics(hgb.predict_proba(te.x)[:, 1], te.y)}


class MultiFly(nn.Module):
    """One fly for several jobs. Input = concatenated per-job feature slots + one context channel per job."""

    def __init__(self, c: Connectome, dims: dict[str, int], steps: int = 10, seed: int = 0):
        super().__init__()
        if c.cell_type is None:
            raise ValueError("graph has no cell types; rebuild it with fly.connectome.build")
        orn = c.neurons(cell_class="olfactory")
        types = pd.Series(c.cell_type[orn], index=orn)
        by_size = list(types.value_counts().index)  # largest receptor types first
        feature_types, context_types = by_size[:N_FEATURE_TYPES], by_size[-len(TASKS):]
        neurons_of = {t: types.index[types == t].to_numpy() for t in by_size}

        self.tasks = list(dims)
        groups, self.offset = [], {}
        for name in self.tasks:
            self.offset[name] = len(groups)
            groups += [neurons_of[feature_types[i % N_FEATURE_TYPES]] for i in range(dims[name])]
        self.context = {name: len(groups) + i for i, name in enumerate(self.tasks)}
        groups += [neurons_of[context_types[TASKS.index(name)]] for name in self.tasks]
        self.dims, self.d_in = dims, len(groups)

        mbons = np.random.default_rng(seed).permutation(c.neurons(cell_class="MBON"))
        self.fly = FlyRNN(c, groups, mbons[: 2 * (len(mbons) // 2)].reshape(2, -1), self.d_in, init="topology",
                          readout_steps=3, logit_scale=10.0, seed=seed)  # output groups: [approach, avoid]
        self.bias = nn.Parameter(torch.zeros(len(self.tasks)))  # one baseline per job
        self.steps = steps

    def inputs(self, name: str, x: torch.Tensor) -> torch.Tensor:
        full = x.new_zeros(len(x), self.d_in)
        full[:, self.offset[name] : self.offset[name] + self.dims[name]] = x
        full[:, self.context[name]] = 1.0
        return full

    def forward(self, x: torch.Tensor, task_idx: torch.Tensor) -> torch.Tensor:  # (B, d_in), (B,) -> (B,) target logit
        logits, _ = self.fly(x[:, None].expand(-1, self.steps, -1))
        approach_minus_avoid = logits[:, 0] - logits[:, 1]
        sign = torch.tensor([1.0 if t in APPROACH else -1.0 for t in self.tasks], device=x.device)[task_idx]
        return sign * approach_minus_avoid + self.bias[task_idx]


@torch.no_grad()
def predict(model: MultiFly, name: str, split: Split, device: str, log_r: float, batch: int = 1024) -> np.ndarray:
    model.eval()
    i = model.tasks.index(name)
    out = []
    for s in range(0, len(split.y), batch):
        x = model.inputs(name, torch.from_numpy(split.x[s : s + batch]).to(device))
        out.append(torch.sigmoid(model(x, torch.full((len(x),), i, device=device)) + log_r).float().cpu())
    return torch.cat(out).numpy()


def train(c: Connectome, data_dir: Path, tasks: list[str], *, seed: int, device: str, max_epochs: int = 300,
          patience: int = 10, lr: float = 1e-3, fraud_repeat: int = 1, batch: int = 128, log: Callable[[dict], None] = print, checkpoint: Path | None = None,
          on_checkpoint: Callable[[], None] = lambda: None) -> dict:
    """Each epoch: every job's full training set (fraud: all frauds + 20x fresh legit), shuffled together.

    Early stopping on the mean over jobs of validation NLL relative to that job's prior NLL, so every job
    counts equally; max_epochs is only a budget cap. Checkpoints every epoch; reruns resume. A resumed run
    uses the given lr and patience, so a plateaued run can continue with smaller steps and more patience.
    fraud_repeat > 1 shows every training fraud that many times per epoch (more fraud signal in the mix);
    the prior-shift correction accounts for it, so probabilities stay calibrated.
    """
    torch.manual_seed(seed)
    data = {t: load(t, data_dir) for t in tasks}
    model = MultiFly(c, {t: data[t][0].x.shape[1] for t in tasks}, seed=seed).to(device)
    params = [model.fly.theta, model.fly.logit_scale, model.bias]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    log_r = {t: 0.0 for t in tasks}
    if "fraud" in tasks:
        y = data["fraud"][0].y
        log_r["fraud"] = float(np.log(FRAUD_NEG_PER_POS * y.sum() / (y == 0).sum() / fraud_repeat))
    prior_nll = {t: metrics(np.full(len(data[t][1].y), data[t][0].y.mean()), data[t][1].y)["nll"] for t in tasks}

    best, best_params, bad, history = float("inf"), None, 0, []
    if checkpoint is not None and checkpoint.exists():
        state = torch.load(checkpoint, map_location=device)
        with torch.no_grad():
            for p, v in zip(params, state["params"]):
                p.copy_(v)
        opt.load_state_dict(state["opt"])
        for group in opt.param_groups:
            group["lr"] = lr
        best, best_params, bad, history = state["best"], state["best_params"], state["bad"], state["history"]
        log({"resumed_from_epoch": len(history), "lr": lr, "patience": patience, "fraud_repeat": fraud_repeat})
    for epoch in range(len(history) + 1, max_epochs + 1):
        if bad >= patience:
            break
        t0 = time.perf_counter()
        model.train()
        rng = np.random.default_rng([seed, epoch])
        pool = []  # (task index, row index)
        for i, t in enumerate(tasks):
            y = data[t][0].y
            rows = np.arange(len(y))
            if t == "fraud":
                pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
                rows = np.concatenate([np.repeat(pos, fraud_repeat), rng.choice(neg, FRAUD_NEG_PER_POS * len(pos), replace=False)])
            pool.append(np.column_stack([np.full(len(rows), i), rows]))
        pool = np.concatenate(pool)[rng.permutation(sum(len(p) for p in pool))]
        for s in range(0, len(pool), batch):
            b = pool[s : s + batch]
            x = torch.cat([model.inputs(tasks[i], torch.from_numpy(data[tasks[i]][0].x[b[b[:, 0] == i, 1]]).to(device))
                           for i in np.unique(b[:, 0])])
            y = torch.cat([torch.from_numpy(data[tasks[i]][0].y[b[b[:, 0] == i, 1]]) for i in np.unique(b[:, 0])]).float().to(device)
            idx = torch.cat([torch.full((int((b[:, 0] == i).sum()),), int(i)) for i in np.unique(b[:, 0])]).to(device)
            loss = F.binary_cross_entropy_with_logits(model(x, idx), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        val = {t: metrics(predict(model, t, data[t][1], device, log_r[t]), data[t][1].y) for t in tasks}
        score = float(np.mean([val[t]["nll"] / prior_nll[t] for t in tasks]))
        history.append({"epoch": epoch, "lr": lr, "fraud_repeat": fraud_repeat, "val_relative_nll": score,
                        **{f"val_{t}_{k}": v for t in tasks for k, v in val[t].items() if k in ("auprc", "nll")},
                        "sec": time.perf_counter() - t0})
        log(history[-1])
        if score < best:
            best, bad, best_params = score, 0, [p.detach().clone() for p in params]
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
    test = {t: metrics(predict(model, t, data[t][2], device, log_r[t]), data[t][2].y) for t in tasks}
    return {"tasks": tasks, "seed": seed, "best_epoch": int(np.argmin([h["val_relative_nll"] for h in history]) + 1),
            "epochs_run": len(history), "test": test, "history": history}
