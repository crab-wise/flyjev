"""How much addition does an *untrained* fly brain support? Freeze every connection, train only a linear readout.

    uv run python -m scripts.addition_reservoir

Runs locally (Apple GPU). Features = activity of the 3,232 output neurons averaged over the last 4 steps.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from fly.connectome import Connectome, rewire
from fly.model import FlyRNN
from tasks.addition import N_IN, N_OUT, load_split, select_interface

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
OUT = Path("results/addition-reservoir.json")


@torch.no_grad()
def features(model: FlyRNN, x: torch.Tensor, steps: int = 64, batch: int = 128) -> np.ndarray:
    feats = []
    for i in range(0, len(x), batch):
        xb = x[i : i + batch, None].expand(-1, steps, -1).to(DEVICE)
        w = model.base * model.theta
        drive = (xb @ model.U).transpose(1, 2)
        h = xb.new_zeros(model.n, xb.shape[0])
        acc = 0
        for t in range(steps):
            inp = torch.zeros_like(h).index_copy(0, model.input_neurons, drive[:, :, t].T)
            h = 0.5 * h + 0.5 * torch.tanh(model._matmul(w, h) + inp)
            if t >= steps - 4:
                acc = acc + h[model.output_groups.flatten()]
        feats.append((acc / 4).T.cpu().numpy())
    return np.concatenate(feats)


def readout(f_tr, y_tr, f_va, y_va, f_te, y_te) -> dict:
    scaler = StandardScaler().fit(f_tr)
    f_tr, f_va, f_te = scaler.transform(f_tr), scaler.transform(f_va), scaler.transform(f_te)
    best = None
    for C in [0.01, 0.1, 1.0, 10.0]:
        lr = LogisticRegression(C=C, max_iter=2000).fit(f_tr, y_tr)
        va = (lr.predict(f_va) == y_va).mean()
        if best is None or va > best[0]:
            best = (va, C, (lr.predict(f_te) == y_te).mean(), (lr.predict(f_tr) == y_tr).mean())
    return {"val_accuracy": float(best[0]), "C": best[1], "test_accuracy": float(best[2]), "train_accuracy": float(best[3])}


def main() -> None:
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = (load_split(s) for s in ("train", "validation", "test"))
    y_tr, y_va, y_te = y_tr.numpy(), y_va.numpy(), y_te.numpy()
    results = {"no brain (readout on input digits)": readout(x_tr.numpy(), y_tr, x_va.numpy(), y_va, x_te.numpy(), y_te)}
    print(json.dumps(results), flush=True)

    c = Connectome.load(Path("data/graph_v783_syn1.npz"))
    inputs, outputs = select_interface(c)
    configs = {
        "fly brain, biological strengths": (c, dict(init="anatomy", radius=1.0)),
        "fly brain, random strengths": (c, dict(init="topology")),
        "scrambled brain, random strengths": (rewire(c, 2), dict(init="topology")),
    }
    for name, (graph, kw) in configs.items():
        t0 = time.time()
        model = FlyRNN(graph, inputs, outputs, N_IN, readout_steps=4, logit_scale=10.0, seed=11, **kw).to(DEVICE).eval()
        rho = model.spectral_radius()
        f = [features(model, x) for x in (x_tr, x_va, x_te)]
        r = readout(f[0], y_tr, f[1], y_va, f[2], y_te)
        # No readout training at all: the fixed output groups as-is (what training starts from).
        r["untrained_test_accuracy"] = float((f[2].reshape(len(f[2]), N_OUT, -1).mean(2).argmax(1) == y_te).mean())
        results[name] = {**r, "spectral_radius": rho, "mean_abs_activity": float(np.abs(f[2]).mean()), "minutes": (time.time() - t0) / 60}
        print(json.dumps({name: results[name]}), flush=True)
        del model
        if DEVICE == "mps":
            torch.mps.empty_cache()
    OUT.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
