"""Decision quality: accuracy, macro-F1, and calibration (NLL, Brier, ECE) after temperature scaling."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    """Single temperature T minimizing validation NLL of softmax(logits / T)."""
    logits, y = torch.from_numpy(val_logits).double(), torch.from_numpy(val_y)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return log_t.exp().item()


def decision_metrics(logits: np.ndarray, y: np.ndarray, temperature: float = 1.0, bins: int = 15) -> dict:
    probs = torch.from_numpy(logits / temperature).double().softmax(1).numpy()
    pred = probs.argmax(1)
    conf = probs.max(1)
    correct = pred == y
    onehot = np.eye(probs.shape[1])[y]
    edges = np.linspace(0, 1, bins + 1)
    bin_of = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    ece = sum(
        (bin_of == b).mean() * abs(correct[bin_of == b].mean() - conf[bin_of == b].mean())
        for b in range(bins)
        if (bin_of == b).any()
    )
    return {
        "accuracy": float(correct.mean()),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "nll": float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None)).mean()),
        "brier": float(((probs - onehot) ** 2).sum(1).mean()),
        "ece": float(ece),
        "temperature": temperature,
    }


def calibrated_metrics(val_logits: np.ndarray, val_y: np.ndarray, test_logits: np.ndarray, test_y: np.ndarray) -> dict:
    """Fit temperature on validation, report test metrics."""
    return decision_metrics(test_logits, test_y, fit_temperature(val_logits, val_y))
