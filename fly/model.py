"""Rate-based recurrent network wired exactly like the fly connectome."""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from torch import nn

from fly.connectome import Connectome


class _EdgeMatmul(torch.autograd.Function):
    """y = W h, where W[post, pre] = values. Gradients are computed only on existing edges.

    torch.sparse.mm's own backward forms a dense N x N gradient for W (~77 GB for the fly),
    so we compute grad_values = sum_b grad_y[post] * h[pre] and grad_h = W^T grad_y directly.
    """

    @staticmethod
    def forward(ctx, values, indices, t_indices, t_perm, n, h):
        ctx.save_for_backward(values, indices, t_indices, t_perm, h)
        ctx.n = n
        return _spmm(indices, values, n, h)

    @staticmethod
    def backward(ctx, grad_y):
        values, indices, t_indices, t_perm, h = ctx.saved_tensors
        post, pre = indices
        # Chunked so the (edges x batch) products never exist all at once (~8 GB on the full graph).
        grad_values = torch.cat([
            (grad_y.index_select(0, post[s : s + CHUNK]) * h.index_select(0, pre[s : s + CHUNK])).sum(1)
            for s in range(0, len(values), CHUNK)
        ])
        grad_h = _spmm(t_indices, values[t_perm], ctx.n, grad_y)
        return grad_values, None, None, None, None, grad_h


CHUNK = 1 << 20


def _spmm(indices: torch.Tensor, values: torch.Tensor, n: int, h: torch.Tensor) -> torch.Tensor:
    """W @ h for W[row, col] = values. Apple GPUs (MPS) lack sparse kernels, so gather/scatter there."""
    if h.device.type != "mps":
        W = torch.sparse_coo_tensor(indices, values, (n, n), is_coalesced=True, check_invariants=False)
        return torch.sparse.mm(W, h)
    out = h.new_zeros(n, h.shape[1])
    for s in range(0, len(values), CHUNK):
        rows, cols = indices[0, s : s + CHUNK], indices[1, s : s + CHUNK]
        out.index_add_(0, rows, values[s : s + CHUNK, None] * h.index_select(0, cols))
    return out


class FlyRNN(nn.Module):
    """h <- (1-alpha)*h + alpha*tanh(W h + drive_t), read out as mean activity of fixed neuron groups.

    W[post, pre] = base * theta, where only the per-edge scalars theta (plus logit_scale) are trained.
      init="anatomy":  base = sign[pre] * syn / ||incoming syn of post||, theta = 1
      init="topology": base = 1 / sqrt(in-degree of post), theta ~ N(0, 1)   (arXiv 2610.10014)

    If `radius` is set, base is rescaled so the spectral radius of the initial W equals it. This puts
    every graph (real or rewired) in the same dynamical regime; with the same scaling rule, real
    FlyWire wiring has a ~2-4.5x larger radius than its rewires.

    input_neurons is 1-D (inputs enter through a fixed random projection), (d_in, k) (each input
    channel drives its own group of k neurons), or a list of d_in index arrays (each channel drives
    its own group; groups may differ in size and may overlap, e.g. one olfactory receptor type per channel).
    The interface is never trained.
    Logits are the output-group means averaged over the last `readout_steps` steps.
    """

    def __init__(
        self,
        c: Connectome,
        input_neurons: np.ndarray | list[np.ndarray],
        output_groups: np.ndarray,  # (n_out, k) neuron indices
        d_in: int,
        init: Literal["anatomy", "topology"] = "anatomy",
        alpha: float = 0.5,
        gain: float = 1.0,
        radius: float | None = None,
        readout_steps: int = 1,
        logit_scale: float = 5.0,
        seed: int = 0,
    ):
        super().__init__()
        self.n = c.n_neurons
        self.alpha = alpha
        self.readout_steps = readout_steps
        g = torch.Generator().manual_seed(seed)

        pre = torch.from_numpy(c.pre).long()
        post = torch.from_numpy(c.post).long()
        self.register_buffer("indices", torch.stack([post, pre]))  # sorted by (post, pre)
        t_perm = torch.from_numpy(np.lexsort((c.post, c.pre))).long()
        self.register_buffer("t_perm", t_perm)
        self.register_buffer("t_indices", torch.stack([pre[t_perm], post[t_perm]]))  # W^T, sorted by (pre, post)

        if init == "anatomy":
            syn = torch.from_numpy(c.syn).float()
            sign = torch.from_numpy(c.sign).float()[pre]
            # Each neuron's incoming weights have L2 norm `gain`, so unit-scale activity gives unit-scale drive.
            in_norm = torch.zeros(self.n).index_add_(0, post, syn**2).sqrt()
            base, theta = sign * syn / in_norm[post], torch.ones(c.n_edges)
        elif init == "topology":
            in_degree = torch.bincount(post, minlength=self.n).clamp(min=1).float()
            base, theta = in_degree[post].rsqrt(), torch.randn(c.n_edges, generator=g)
        else:
            raise ValueError(f"unknown init: {init}")
        self.register_buffer("base", gain * base)
        self.theta = nn.Parameter(theta)
        if radius is not None:
            self.base *= radius / self.spectral_radius()

        if isinstance(input_neurons, list):
            assert len(input_neurons) == d_in
            # Channel i drives every neuron in group i; groups may overlap (several channels, one receptor type).
            neurons = np.unique(np.concatenate(input_neurons))
            U = torch.zeros(d_in, len(neurons))
            for i, group in enumerate(input_neurons):
                U[i, np.searchsorted(neurons, group)] = 1.0
            input_neurons = torch.from_numpy(neurons).long()
        else:
            input_neurons = torch.from_numpy(input_neurons).long()
            if input_neurons.ndim == 1:
                U = torch.randn(d_in, len(input_neurons), generator=g) / d_in**0.5
            else:
                assert input_neurons.shape[0] == d_in
                U = torch.block_diag(*[torch.ones(1, input_neurons.shape[1])] * d_in)
        self.register_buffer("input_neurons", input_neurons.flatten())
        self.register_buffer("U", U)
        self.register_buffer("output_groups", torch.from_numpy(output_groups).long())
        self.logit_scale = nn.Parameter(torch.tensor(float(logit_scale)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, T, d_in) input per step. Returns logits (B, n_out) and final activity (N, B)."""
        B, T, _ = x.shape
        w = self.base * self.theta
        drive = (x @ self.U).transpose(1, 2)  # (B, n_in, T)
        h = x.new_zeros(self.n, B)  # neuron-major, so W @ h needs no transposes
        n_out, k = self.output_groups.shape
        out = 0
        for t in range(T):
            inp = torch.zeros_like(h).index_copy(0, self.input_neurons, drive[:, :, t].T)
            h = (1 - self.alpha) * h + self.alpha * torch.tanh(self._matmul(w, h) + inp)
            if t >= T - self.readout_steps:
                out = out + h[self.output_groups.flatten()].view(n_out, k, B).mean(1).T
        return self.logit_scale * out / self.readout_steps, h

    @torch.no_grad()
    def spectral_radius(self, iters: int = 300) -> float:
        """Power-iteration estimate of max |eigenvalue| of the current W (growth rate of ||W^k v||)."""
        w = self.base * self.theta
        v = torch.randn(self.n, 1, generator=torch.Generator().manual_seed(0)).to(w)
        logs = []
        for _ in range(iters):
            v = self._matmul(w, v)
            norm = v.norm()
            logs.append(norm.log().item())
            v = v / norm
        return float(np.exp(np.mean(logs[-100:])))

    def _matmul(self, w: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return _EdgeMatmul.apply(w, self.indices, self.t_indices, self.t_perm, self.n, h)
