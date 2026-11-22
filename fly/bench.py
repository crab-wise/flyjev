"""M0 smoke test: one Banking77-shaped training step through the full connectome."""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from fly.connectome import Connectome
from fly.model import FlyRNN


def run_bench(c: Connectome, device: str, batch: int = 64, steps: int = 80, n_out: int = 77, k: int = 16, d_in: int = 300, iters: int = 3) -> dict:
    rng = np.random.default_rng(0)
    inputs = c.neurons(super_class="sensory")
    descending = c.neurons(super_class="descending")
    k = min(k, len(descending) // n_out)
    outputs = rng.choice(descending, size=(n_out, k), replace=False)

    model = FlyRNN(c, inputs, outputs, d_in).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.randn(batch, steps, d_in, device=device)
    y = torch.randint(0, n_out, (batch,), device=device)

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    times = []
    for _ in range(iters + 1):  # first iteration is warmup
        sync()
        t0 = time.perf_counter()
        logits, h = model(x)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sync()
        times.append(time.perf_counter() - t0)

    sec = float(np.median(times[1:]))
    return {
        "neurons": c.n_neurons,
        "edges": c.n_edges,
        "sensory_inputs": len(inputs),
        "descending": len(descending),
        "output_groups": f"{n_out}x{k}",
        "batch": batch,
        "steps": steps,
        "sec_per_iter": round(sec, 3),
        "est_min_per_banking77_epoch": round(sec * 10_003 / batch / 60, 1),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None,
        "loss": round(loss.item(), 3),
        "mean_abs_h": round(h.abs().mean().item(), 4),
        "frac_saturated": round((h.abs() > 0.95).float().mean().item(), 4),
        "frac_edges_with_grad": round((model.theta.grad != 0).float().mean().item(), 4),
    }
