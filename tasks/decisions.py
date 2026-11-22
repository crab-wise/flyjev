"""The fly brain as a Jev-style decision model, scored on the typed-decisions benchmark.

A frozen text embedding model turns the question+state and each option into vectors (the "antenna").
For every option, the pair is injected into the fly's 2,282 olfactory receptor neurons, the whole
connectome runs, and the mushroom-body output neurons (MBONs) report approach vs avoid. The
approach-minus-avoid valence is the option's logit; a softmax across options gives the answer.
choice, noul (true/false) and score (ordered levels) are all just option sets.

Data: huggingface.co/datasets/LocalLLaMA/typed-decisions (Apache-2.0), config "all":
1,200 train / 400 test cases, 5 questions each. Gold is a soft distribution per question.
"""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from fly.connectome import Connectome
from fly.model import FlyRNN

URL = "https://huggingface.co/datasets/LocalLLaMA/typed-decisions/resolve/main/all/{split}-00000-of-00001.parquet"
EMBEDDER = "Qwen/Qwen3-Embedding-4B"  # 0.6B tops out at ~0.65 accuracy with any head
QUERY_PROMPT = "Instruct: Given a decision question about a case, find the option that best answers it\nQuery: "
NOUL_DEFAULT = {"false": "The statement is false.", "true": "The statement is true."}
K_MAX = 5  # most options any question has (padded with masked slots)


@dataclass
class Decision:
    case_id: str
    workflow: str
    question: str
    type: str
    query: str  # instructions + state
    labels: list[str]
    option_texts: list[str]
    gold: np.ndarray  # gold probability per option
    gold_label: int


def download(data_dir: Path) -> None:
    for split in ("train", "test"):
        dest = data_dir / f"typed-decisions/{split}.parquet"
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(URL.format(split=split), dest)


def load(data_dir: Path, split: str) -> list[Decision]:
    out = []
    for row in pd.read_parquet(data_dir / f"typed-decisions/{split}.parquet").itertuples():
        questions, gold = json.loads(row.questions), json.loads(row.gold)
        for name, q in questions.items():
            if q["type"] == "score":
                labels = [str(i) for i in range(len(q["criteria"]))]
                texts = [f"Level {i}: {d}" for i, d in enumerate(q["criteria"])]
            else:
                criteria = q.get("criteria") or NOUL_DEFAULT
                labels = list(criteria)
                texts = [f"{k}: {v}" for k, v in criteria.items()]
            g = gold[name]
            probs = np.array([g["probabilities"][label] for label in labels], dtype=np.float32)
            out.append(Decision(row.id, row.workflow, name, q["type"], f"{q['instructions']}\n\nCase:\n{row.state}",
                                labels, texts, probs / probs.sum(), labels.index(g["label"])))
    return out


def embed(decisions: dict[str, list[Decision]], cache: Path, device: str, model_name: str = EMBEDDER) -> tuple[dict, dict]:
    """Unit-norm embeddings for every query and every distinct option text, cached to disk."""
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["queries"].item(), z["options"].item()
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    queries = sorted({d.query for ds in decisions.values() for d in ds})
    options = sorted({t for ds in decisions.values() for d in ds for t in d.option_texts})
    t0 = time.time()
    q = model.encode([QUERY_PROMPT + s for s in queries], batch_size=16, normalize_embeddings=True, show_progress_bar=True)
    o = model.encode(options, batch_size=32, normalize_embeddings=True)
    print(f"embedded {len(queries)} queries + {len(options)} options in {time.time() - t0:.0f}s")
    qmap, omap = dict(zip(queries, q.astype(np.float32))), dict(zip(options, o.astype(np.float32)))
    np.savez(cache, queries=np.array(qmap, dtype=object), options=np.array(omap, dtype=object))
    return qmap, omap


@dataclass
class Tensors:
    q: torch.Tensor  # (n, d) query embedding
    o: torch.Tensor  # (n, K_MAX, d) option embeddings, zero-padded
    mask: torch.Tensor  # (n, K_MAX) real options
    gold: torch.Tensor  # (n, K_MAX) gold probabilities (0 on padding)
    gold_label: torch.Tensor  # (n,)


def tensors(ds: list[Decision], qmap: dict, omap: dict) -> Tensors:
    d = len(next(iter(qmap.values())))
    o, mask, gold = np.zeros((len(ds), K_MAX, d), np.float32), np.zeros((len(ds), K_MAX), bool), np.zeros((len(ds), K_MAX), np.float32)
    for i, x in enumerate(ds):
        k = len(x.labels)
        o[i, :k] = [omap[t] for t in x.option_texts]
        mask[i, :k], gold[i, :k] = True, x.gold
    return Tensors(torch.from_numpy(np.stack([qmap[x.query] for x in ds])), torch.from_numpy(o), torch.from_numpy(mask),
                   torch.from_numpy(gold), torch.tensor([x.gold_label for x in ds]))


class MLPHead(nn.Module):
    """The standard decision head: score each option from [q, o, q*o] with a small MLP."""

    def __init__(self, d: int, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * d, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, q: torch.Tensor, o: torch.Tensor) -> torch.Tensor:  # (B, d), (B, K, d) -> (B, K)
        q = q[:, None].expand_as(o)
        return self.net(torch.cat([q, o, q * o], -1)).squeeze(-1)


class FlyHead(nn.Module):
    """Each (question, option) pair is smelled by the fly; MBON approach-minus-avoid valence is the logit.

    Inputs are z-scored per dimension with training-set statistics (unit-norm embeddings would otherwise
    drive each receptor neuron at std ~0.02). The standardization, the input projection and the
    approach/avoid MBON split are fixed; only the fly's connection strengths (and one logit scale) are trained.
    """

    def __init__(self, c: Connectome, d: int, train: Tensors, steps: int = 10, seed: int = 0):
        super().__init__()
        options = train.o[train.mask]
        self.register_buffer("q_mean", train.q.mean(0))
        self.register_buffer("q_std", train.q.std(0) + 1e-6)
        self.register_buffer("o_mean", options.mean(0))
        self.register_buffer("o_std", options.std(0) + 1e-6)
        rng = np.random.default_rng(seed)
        mbons = rng.permutation(c.neurons(cell_class="MBON"))
        groups = mbons[: 2 * (len(mbons) // 2)].reshape(2, -1)  # [approach, avoid]
        self.fly = FlyRNN(c, c.neurons(cell_class="olfactory"), groups, 2 * d, init="topology",
                          readout_steps=3, logit_scale=10.0, seed=seed)
        self.steps = steps

    def forward(self, q: torch.Tensor, o: torch.Tensor) -> torch.Tensor:  # (B, d), (B, K, d) -> (B, K)
        B, K, d = o.shape
        q, o = (q - self.q_mean) / self.q_std, (o - self.o_mean) / self.o_std
        x = torch.cat([q[:, None].expand_as(o), o], -1).reshape(B * K, 1, 2 * d).expand(-1, self.steps, -1)
        logits, _ = self.fly(x)  # (B*K, 2): scaled [approach, avoid] activity
        return (logits[:, 0] - logits[:, 1]).view(B, K)


def option_log_probs(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~mask, float("-inf")).log_softmax(-1)


def metrics(log_p: np.ndarray, t: Tensors, bins: int = 15) -> dict:
    """Benchmark metrics over all decisions: accuracy vs gold label, KL(gold || pred), Brier vs gold, ECE."""
    p, g, m = np.exp(log_p), t.gold.numpy(), t.mask.numpy()
    p = np.where(m, p, 0.0)
    pred, conf = p.argmax(1), p.max(1)
    correct = pred == t.gold_label.numpy()
    kl = np.where(g > 0, g * (np.log(np.clip(g, 1e-12, None)) - np.where(m, log_p, 0.0)), 0.0).sum(1)
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    ece = sum((b == i).mean() * abs(correct[b == i].mean() - conf[b == i].mean()) for i in range(bins) if (b == i).any())
    return {"accuracy": float(correct.mean()), "kl_from_gold": float(kl.mean()),
            "brier": float(((p - g) ** 2).sum(1).mean()), "ece": float(ece)}


def prior_log_probs(train: list[Decision], test: list[Decision]) -> np.ndarray:
    """The benchmark's floor: mean gold distribution per (workflow, question) on train."""
    mean: dict = {}
    for x in train:
        mean.setdefault((x.workflow, x.question), []).append(x.gold)
    out = np.full((len(test), K_MAX), -np.inf, np.float32)
    for i, x in enumerate(test):
        out[i, : len(x.labels)] = np.log(np.mean(mean[(x.workflow, x.question)], 0))
    return out


def _batches(n_options: np.ndarray, batch: int, rng: np.random.Generator) -> list[torch.Tensor]:
    """Shuffled batches in which every question has the same number of options."""
    out = []
    for k in np.unique(n_options):
        idx = rng.permutation(np.flatnonzero(n_options == k))
        out += [torch.from_numpy(idx[i : i + batch]) for i in range(0, len(idx), batch)]
    return [out[i] for i in rng.permutation(len(out))]


@torch.no_grad()
def predict(head: nn.Module, t: Tensors, device: str, batch: int = 64) -> np.ndarray:
    head.eval()
    out = torch.full(t.mask.shape, float("-inf"))
    for idx in _batches(t.mask.sum(1).numpy(), batch, np.random.default_rng(0)):
        k = int(t.mask[idx].sum(1).max())
        out[idx, :k] = option_log_probs(head(t.q[idx].to(device), t.o[idx, :k].to(device)), t.mask[idx, :k].to(device)).float().cpu()
    return out.numpy()


def fit(head: nn.Module, train: Tensors, val: Tensors, *, device: str, params: list, lr: float, max_epochs: int,
        patience: int, batch: int, seed: int, log: Callable[[dict], None] = print,
        checkpoint: Path | None = None, on_checkpoint: Callable[[], None] = lambda: None) -> tuple[nn.Module, list[dict]]:
    """Soft-label cross-entropy (= KL to gold + const). Early stopping on validation KL; max_epochs is a budget cap."""
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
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
        head.train()
        for idx in _batches(train.mask.sum(1).numpy(), batch, np.random.default_rng([seed, epoch])):
            k = int(train.mask[idx].sum(1).max())  # batches share an option count, so no padded slots
            mask = train.mask[idx, :k].to(device)
            log_p = option_log_probs(head(train.q[idx].to(device), train.o[idx, :k].to(device)), mask)
            loss = -(train.gold[idx, :k].to(device) * log_p.masked_fill(~mask, 0.0)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        val_m = metrics(predict(head, val, device), val)
        history.append({"epoch": epoch, **{f"val_{k}": v for k, v in val_m.items()}, "sec": time.perf_counter() - t0})
        log(history[-1])
        if val_m["kl_from_gold"] < best:
            best, bad, best_params = val_m["kl_from_gold"], 0, [p.detach().clone() for p in params]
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
    return head, history


def split_val(train: list[Decision], frac: float = 0.15, seed: int = 0) -> tuple[list[Decision], list[Decision]]:
    """Hold out whole cases (all 5 questions together) for validation."""
    cases = sorted({x.case_id for x in train})
    val_cases = set(np.random.default_rng(seed).choice(cases, int(len(cases) * frac), replace=False))
    return [x for x in train if x.case_id not in val_cases], [x for x in train if x.case_id in val_cases]


def embeddings_file(data_dir: Path, model_name: str) -> Path:
    return data_dir / f"typed-decisions/embeddings-{model_name.split('/')[-1]}.npz"


def run(arm: str, data_dir: Path, *, c: Connectome | None = None, seed: int = 0, device: str = "cpu", embedder: str = EMBEDDER,
        max_epochs: int = 60, patience: int = 8, batch: int = 32, log: Callable[[dict], None] = print,
        checkpoint: Path | None = None, on_checkpoint: Callable[[], None] = lambda: None) -> dict:
    """arm: "prior", "mlp", "fly" or "fly-rewired" (c should then already be rewired)."""
    torch.manual_seed(seed)
    download(data_dir)
    train_all, test = load(data_dir, "train"), load(data_dir, "test")
    train, val = split_val(train_all)
    record = {"benchmark": "typed-decisions", "arm": arm, "embedder": embedder, "seed": seed, "n_train": len(train), "n_val": len(val), "n_test": len(test)}
    if arm == "prior":
        tt = tensors(test, {x.query: np.zeros(1, np.float32) for x in test}, {s: np.zeros(1, np.float32) for x in test for s in x.option_texts})
        return {**record, **metrics(prior_log_probs(train_all, test), tt)}
    qmap, omap = embed({"train": train_all, "test": test}, embeddings_file(data_dir, embedder), "mps" if device == "cpu" and torch.backends.mps.is_available() else device, embedder)
    tr, va, te = tensors(train, qmap, omap), tensors(val, qmap, omap), tensors(test, qmap, omap)
    d = tr.q.shape[1]
    head = (MLPHead(d) if arm == "mlp" else FlyHead(c, d, tr, seed=seed)).to(device)
    params = list(head.parameters()) if arm == "mlp" else [head.fly.theta, head.fly.logit_scale]
    head, history = fit(head, tr, va, device=device, params=params, lr=1e-3, max_epochs=max_epochs, patience=patience,
                        batch=batch, seed=seed, log=log, checkpoint=checkpoint, on_checkpoint=on_checkpoint)
    test_m = metrics(predict(head, te, device), te)
    best = int(np.argmin([h["val_kl_from_gold"] for h in history]) + 1)
    return {**record, "trainable_params": sum(p.numel() for p in params), "best_epoch": best, "epochs_run": len(history),
            **test_m, "history": history}
