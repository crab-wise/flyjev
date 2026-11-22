"""Text decision tasks (M2 Banking77, M3 FinancialPhraseBank) and frozen GloVe word vectors.

Sources:
  - Banking77 (CC-BY-4.0): github.com/PolyAI-LDN/task-specific-datasets, official train/test.
  - FinancialPhraseBank v1.0 (CC-BY-NC-SA-3.0, research use only): huggingface.co/datasets/takala/financial_phrasebank.
  - SST-2 (Socher et al. 2013), sentence-level binary splits 6,920 / 872 / 1,821: huggingface.co/datasets/SetFit/sst2.
  - GloVe 6B 300d (lowercase, 400k words): huggingface.co/sentence-transformers/average_word_embeddings_glove.6B.300d.
"""

from __future__ import annotations

import json
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

GLOVE = "https://huggingface.co/sentence-transformers/average_word_embeddings_glove.6B.300d/resolve/main/0_WordEmbeddings"
FILES = {
    "banking77/train.csv": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv",
    "banking77/test.csv": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv",
    "fpb/FinancialPhraseBank-v1.0.zip": "https://huggingface.co/datasets/takala/financial_phrasebank/resolve/main/data/FinancialPhraseBank-v1.0.zip",
    **{f"sst2/{s}.jsonl": f"https://huggingface.co/datasets/SetFit/sst2/resolve/main/{s}.jsonl" for s in ("train", "dev", "test")},
    "glove/vocab.json": f"{GLOVE}/whitespacetokenizer_config.json",
    "glove/model.safetensors": f"{GLOVE}/model.safetensors",
}
SPLIT_SEED = 0

# GloVe 6B was built with the Stanford tokenizer: lowercase, "hasn't" -> "has" "n't", punctuation split off.
TOKEN_RE = re.compile(r"\w+(?=n't)|n't|'\w+|\w+|[^\w\s]")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


@dataclass
class Split:
    texts: list[str]
    y: np.ndarray


@dataclass
class Task:
    name: str
    labels: list[str]
    train: Split
    val: Split
    test: Split


def download(data_dir: Path) -> None:
    for rel, url in FILES.items():
        dest = data_dir / rel
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    if not (data_dir / "fpb/FinancialPhraseBank-v1.0").exists():
        with zipfile.ZipFile(data_dir / "fpb/FinancialPhraseBank-v1.0.zip") as z:
            z.extractall(data_dir / "fpb")


def _split(texts: list[str], labels: list[str], test_size: float) -> tuple[list[str], Split, Split]:
    names = sorted(set(labels))
    y = np.array([names.index(label) for label in labels])
    t_tr, t_te, y_tr, y_te = train_test_split(texts, y, test_size=test_size, stratify=y, random_state=SPLIT_SEED)
    return names, Split(t_tr, y_tr), Split(t_te, y_te)


def banking77(data_dir: Path) -> Task:
    """Official 10,003 train / 3,080 test; 10% of train held out (stratified) as validation."""
    train = pd.read_csv(data_dir / "banking77/train.csv")
    test = pd.read_csv(data_dir / "banking77/test.csv")
    labels, tr, va = _split(train.text.tolist(), train.category.tolist(), test_size=0.1)
    te = Split(test.text.tolist(), np.array([labels.index(c) for c in test.category]))
    return Task("banking77", labels, tr, va, te)


def fpb(data_dir: Path, agree: str = "66Agree") -> Task:
    """No official split: stratified 80/10/10 with a fixed seed."""
    path = data_dir / f"fpb/FinancialPhraseBank-v1.0/Sentences_{agree}.txt"
    rows = [line.rsplit("@", 1) for line in path.read_text(encoding="latin-1").splitlines() if line.strip()]
    texts, labels = [r[0].strip() for r in rows], [r[1].strip() for r in rows]
    names, rest, te = _split(texts, labels, test_size=0.1)
    _, tr, va = _split(rest.texts, [names[i] for i in rest.y], test_size=1 / 9)
    return Task(f"fpb-{agree}", names, tr, va, te)


def sst2(data_dir: Path) -> Task:
    """Standard sentence-level binary splits (no neutral)."""
    splits = [pd.read_json(data_dir / f"sst2/{s}.jsonl", lines=True) for s in ("train", "dev", "test")]
    tr, va, te = (Split(df.text.tolist(), df.label.to_numpy()) for df in splits)
    return Task("sst2", ["negative", "positive"], tr, va, te)


def subsample(split: Split, n_per_class: int | None, seed: int) -> Split:
    """Training-set subset with n examples per class (all of them if None)."""
    if n_per_class is None:
        return split
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.permutation(np.flatnonzero(split.y == c))[:n_per_class] for c in np.unique(split.y)])
    idx = rng.permutation(idx)
    return Split([split.texts[i] for i in idx], split.y[idx])


@dataclass
class WordVectors:
    """GloVe rows for one task's vocabulary. Row 0 is the zero vector, used for unknown words."""

    index: dict[str, int]
    vectors: np.ndarray  # (V + 1, 300) float32

    def ids(self, text: str, max_len: int) -> np.ndarray:
        return np.array([self.index.get(w, 0) for w in tokenize(text)][:max_len], dtype=np.int64)


def word_vectors(task: Task, data_dir: Path) -> WordVectors:
    from safetensors.numpy import load_file

    vocab = json.loads((data_dir / "glove/vocab.json").read_text())["vocab"]
    table = load_file(data_dir / "glove/model.safetensors")["emb_layer.weight"]
    glove_index = {w: i for i, w in enumerate(vocab)}
    words = sorted({w for s in (task.train, task.val, task.test) for t in s.texts for w in tokenize(t)} & glove_index.keys())
    vectors = np.zeros((len(words) + 1, table.shape[1]), dtype=np.float32)
    vectors[1:] = table[[glove_index[w] for w in words]]
    return WordVectors({w: i + 1 for i, w in enumerate(words)}, vectors)
