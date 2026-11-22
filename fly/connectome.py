"""Load the FlyWire v783 connectome as a signed, sparse graph.

Sources (both public, no login):
  - Connectivity: Zenodo record 10676866 (CC-BY 4.0), proofread neuron-neuron pairs per neuropil.
  - Annotations: flyconnectome/flywire_annotations (super_class, cell_class, top_nt per neuron).
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.feather as feather

CONNECTIONS_URL = "https://zenodo.org/api/records/10676866/files/proofread_connections_783.feather/content"
ANNOTATIONS_URL = (
    "https://raw.githubusercontent.com/flyconnectome/flywire_annotations/"
    "a83b2776d60d5764cef36b927f5f9679c16c47a2/supplemental_files/Supplemental_file1_neuron_annotations.tsv"
)
CONNECTIONS_FILE = "proofread_connections_783.feather"
ANNOTATIONS_FILE = "neuron_annotations.tsv"

# Dale's law: one sign per presynaptic neuron, from its top predicted transmitter.
# Glutamate is inhibitory in the fly central brain (GluCl), following Shiu et al. 2024.
# Modulatory transmitters are treated as excitatory in v1.
NT_SIGN = {
    "acetylcholine": 1,
    "gaba": -1,
    "glutamate": -1,
    "dopamine": 1,
    "serotonin": 1,
    "octopamine": 1,
}


@dataclass
class Connectome:
    pre: np.ndarray  # (E,) int32 presynaptic neuron index
    post: np.ndarray  # (E,) int32 postsynaptic neuron index
    syn: np.ndarray  # (E,) float32 synapse count
    sign: np.ndarray  # (N,) int8 per-neuron sign
    root_id: np.ndarray  # (N,) int64 FlyWire root id
    super_class: np.ndarray  # (N,) str
    cell_class: np.ndarray  # (N,) str
    cell_type: np.ndarray | None = None  # (N,) str, e.g. "ORN_DA1" (absent in graphs built before it was added)

    @property
    def n_neurons(self) -> int:
        return len(self.root_id)

    @property
    def n_edges(self) -> int:
        return len(self.pre)

    def save(self, path: Path) -> None:
        np.savez_compressed(path, **{k: v for k, v in self.__dict__.items() if v is not None})

    @classmethod
    def load(cls, path: Path) -> Connectome:
        with np.load(path, allow_pickle=False) as z:
            return cls(**{k: z[k] for k in z.files})

    def neurons(self, super_class: str | None = None, cell_class: str | None = None) -> np.ndarray:
        mask = np.ones(self.n_neurons, dtype=bool)
        if super_class is not None:
            mask &= self.super_class == super_class
        if cell_class is not None:
            mask &= self.cell_class == cell_class
        return np.flatnonzero(mask)


def download(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for url, name in [(CONNECTIONS_URL, CONNECTIONS_FILE), (ANNOTATIONS_URL, ANNOTATIONS_FILE)]:
        dest = data_dir / name
        if dest.exists():
            continue
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)


def build(data_dir: Path, min_syn: int = 5) -> Connectome:
    """Sum synapses over neuropils per neuron pair, keep pairs with >= min_syn synapses."""
    ann = pd.read_csv(
        data_dir / ANNOTATIONS_FILE,
        sep="\t",
        usecols=["root_id", "super_class", "cell_class", "cell_type", "top_nt"],
        dtype={"root_id": np.int64},
        low_memory=False,
    )
    ann = ann.drop_duplicates("root_id").sort_values("root_id").reset_index(drop=True)
    unknown_nt = set(ann.top_nt.dropna()) - NT_SIGN.keys()
    if unknown_nt:
        raise ValueError(f"unmapped transmitters: {unknown_nt}")

    table = feather.read_table(data_dir / CONNECTIONS_FILE, columns=["pre_pt_root_id", "post_pt_root_id", "syn_count"])
    conn = table.to_pandas().groupby(["pre_pt_root_id", "post_pt_root_id"], sort=False).syn_count.sum().reset_index()
    conn = conn[(conn.syn_count >= min_syn) & (conn.pre_pt_root_id != conn.post_pt_root_id)]

    root_ids = ann.root_id.to_numpy()
    pre = np.searchsorted(root_ids, conn.pre_pt_root_id.to_numpy())
    post = np.searchsorted(root_ids, conn.post_pt_root_id.to_numpy())
    pre_ok = (pre < len(root_ids)) & (root_ids[np.minimum(pre, len(root_ids) - 1)] == conn.pre_pt_root_id.to_numpy())
    post_ok = (post < len(root_ids)) & (root_ids[np.minimum(post, len(root_ids) - 1)] == conn.post_pt_root_id.to_numpy())
    keep = pre_ok & post_ok

    # Sort by (post, pre) so the sparse matrix W[post, pre] is already coalesced.
    pre, post, syn = pre[keep], post[keep], conn.syn_count.to_numpy()[keep]
    order = np.lexsort((pre, post))

    return Connectome(
        pre=pre[order].astype(np.int32),
        post=post[order].astype(np.int32),
        syn=syn[order].astype(np.float32),
        sign=ann.top_nt.map(NT_SIGN).fillna(1).to_numpy(np.int8),
        root_id=root_ids,
        super_class=ann.super_class.fillna("").to_numpy(str),
        cell_class=ann.cell_class.fillna("").to_numpy(str),
        cell_type=ann.cell_type.fillna("").to_numpy(str),
    )


def rewire(c: Connectome, seed: int) -> Connectome:
    """Degree-preserving random rewiring.

    Shuffles postsynaptic endpoints across edges, so every neuron keeps its exact in- and
    out-degree, its sign, and its outgoing synapse counts. Self-loops and duplicate edges
    created by the shuffle are re-shuffled until none remain.
    """
    rng = np.random.default_rng(seed)
    pre, syn = c.pre.copy(), c.syn.copy()
    post = rng.permutation(c.post)
    n = np.int64(c.n_neurons)
    for _ in range(100):
        key = pre.astype(np.int64) * n + post
        _, first = np.unique(key, return_index=True)
        dup = np.ones(len(key), dtype=bool)
        dup[first] = False
        bad = np.flatnonzero(dup | (pre == post))
        if len(bad) == 0:
            break
        # Swap each bad edge's target with a distinct good edge's target (keeps degrees exact).
        good = np.setdiff1d(np.arange(len(post)), bad, assume_unique=True)
        partners = rng.choice(good, size=len(bad), replace=False)
        post[bad], post[partners] = post[partners], post[bad].copy()
    else:
        raise RuntimeError("rewire did not converge")

    order = np.lexsort((pre, post))
    return Connectome(
        pre=pre[order],
        post=post[order],
        syn=syn[order],
        sign=c.sign,
        root_id=c.root_id,
        super_class=c.super_class,
        cell_class=c.cell_class,
        cell_type=c.cell_type,
    )
