"""Non-fly arms: TF-IDF and mean-GloVe logistic regression (floors), and a GRU (the standard network)."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn

from tasks.text import Split, WordVectors, tokenize


def _tuned_lr(x_tr, y_tr, x_va, y_va, x_te) -> tuple[np.ndarray, np.ndarray, float]:
    """Logistic regression with C picked on validation log-loss. Returns val/test log-probs (as logits) and C."""
    best = None
    for C in [0.1, 1.0, 10.0, 100.0]:
        lr = LogisticRegression(C=C, max_iter=3000).fit(x_tr, y_tr)
        val = lr.predict_log_proba(x_va)
        nll = -val[np.arange(len(y_va)), y_va].mean()
        if best is None or nll < best[0]:
            best = (nll, val, lr.predict_log_proba(x_te), C)
    return best[1], best[2], best[3]


def tfidf_lr(train: Split, val: Split, test: Split):
    vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False, ngram_range=(1, 2), sublinear_tf=True)
    return _tuned_lr(vec.fit_transform(train.texts), train.y, vec.transform(val.texts), val.y, vec.transform(test.texts))


def mean_glove_lr(train: Split, val: Split, test: Split, wv: WordVectors):
    def features(split: Split) -> np.ndarray:
        rows = []
        for text in split.texts:
            ids = wv.ids(text, max_len=10_000)
            ids = ids[ids > 0]
            rows.append(wv.vectors[ids].mean(0) if len(ids) else np.zeros(wv.vectors.shape[1], np.float32))
        return np.stack(rows)

    scaler = StandardScaler().fit(features(train))
    f = lambda s: scaler.transform(features(s))  # noqa: E731
    return _tuned_lr(f(train), train.y, f(val), val.y, f(test))


class GRUClassifier(nn.Module):
    """Frozen GloVe -> GRU (one step per word) -> linear readout."""

    def __init__(self, vectors: np.ndarray, hidden: int, n_out: int):
        super().__init__()
        self.embed = nn.Embedding.from_pretrained(torch.from_numpy(vectors), freeze=True, padding_idx=0)
        self.gru = nn.GRU(vectors.shape[1], hidden, batch_first=True)
        self.readout = nn.Linear(hidden, n_out)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = nn.utils.rnn.pack_padded_sequence(self.embed(ids), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        return self.readout(h[-1])


def gru_hidden_for(n_params: int, d_in: int = 300, n_out: int = 77) -> int:
    """Hidden size whose trainable parameter count (GRU + readout) is closest to n_params."""
    count = lambda h: 3 * (h * d_in + h * h + 2 * h) + h * n_out + n_out  # noqa: E731
    return min(range(8, 4096), key=lambda h: abs(count(h) - n_params))
