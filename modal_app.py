"""Modal entry points.

    modal run modal_app.py::m0            # build the graph, benchmark one GPU training step
    modal run modal_app.py::m1 --probe    # time 2 epochs of the addition task
    modal run modal_app.py::m1            # M1 run plan: FlyWire vs degree-preserving rewires
    modal run modal_app.py::m1 --min-syn 1 --gpu H100 --no-matched --max-epochs 50   # every connection (15.1M edges)
    modal run modal_app.py::m1_quiet      # loudness control: real wiring rescaled to the scrambles' spectral radius
    modal run modal_app.py::probe_text    # time 2 epochs of the fly on Banking77 (full graph, H100)
    modal run modal_app.py::m2            # M2: Banking77, real vs scrambled wiring, full data and 10/class
    modal run modal_app.py::m5            # fly as decision head on typed-decisions (2 real seeds + 1 scramble)
    modal run modal_app.py::probe_decide  # time 2 epochs of the fly decision head on typed-decisions
    modal run modal_app.py::m7            # one fly on fraud+wine+spam+phishing, plus single-job flies and a scramble
    modal run modal_app.py::m6            # fly fraud detector (2 real seeds + 1 scramble)
    modal run modal_app.py::probe_fraud   # time 2 epochs of the fly fraud detector
    modal run modal_app.py::m3            # M3 run plan: FinancialPhraseBank, MBON readout
"""

import json
from pathlib import Path

import modal

app = modal.App("flyjev")
volume = modal.Volume.from_name("flyjev-data", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync()
    .add_local_python_source("fly", "tasks", "train", ignore=["**/__pycache__/**"])
)

DATA = Path("/data")
GRAPH = DATA / "graph_v783_syn5.npz"
GRAPH_ALL = DATA / "graph_v783_syn1.npz"  # every connection (>= 1 synapse), as in the paper
RESULTS = DATA / "results"

# M1: three optimization seeds on FlyWire; three independent rewires (one seed each), both as-is and
# rescaled to the real graph's spectral radius.
M1_RUNS = [("anatomical", s) for s in (11, 22, 33)] + [
    (f"rewire-{r}{m}", 11) for m in ("", "-matched") for r in (1, 2, 3)
]


@app.function(image=image, volumes={DATA: volume}, cpu=2, memory=16384, timeout=3600)
def prepare() -> dict:
    """Build the graph into the volume. Skipped if it's already there (e.g. uploaded with `modal volume put`)."""
    from fly.connectome import Connectome, build, download

    if GRAPH.exists():
        c = Connectome.load(GRAPH)
    else:
        download(DATA)
        c = build(DATA)
        c.save(GRAPH)
        volume.commit()
    return {"neurons": c.n_neurons, "edges": c.n_edges, "synapses": int(c.syn.sum())}


@app.function(image=image, volumes={DATA: volume}, gpu="L40S", timeout=900)
def bench(batch: int = 64, steps: int = 80) -> dict:
    from fly.bench import run_bench
    from fly.connectome import Connectome

    return run_bench(Connectome.load(GRAPH), "cuda", batch, steps)


@app.function(image=image, volumes={DATA: volume}, gpu="L40S", memory=32768, timeout=12 * 3600)
def addition(graph: str, seed: int, max_epochs: int = 100, min_epochs: int = 20, save: bool = True,
             min_syn: int = 5) -> dict:
    """Train one addition run. graph is one of:
      anatomical               the real wiring
      rewire-<r>               degree-preserving scramble with seed r
      rewire-<r>-matched       scramble rescaled up to the real wiring's spectral radius
      anatomical-quiet-<r>     real wiring rescaled down to scramble r's spectral radius
    """
    from fly.connectome import Connectome, rewire
    from tasks.addition import train

    real = c = Connectome.load(GRAPH if min_syn == 5 else GRAPH_ALL)
    if graph.startswith("rewire-"):
        c = rewire(real, seed=int(graph.split("-")[1]))
    out = RESULTS / f"addition-syn{min_syn}" / f"{graph}-seed{seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    radius_from = None
    if graph.endswith("-matched"):
        radius_from = real
    elif graph.startswith("anatomical-quiet-"):
        radius_from = rewire(real, seed=int(graph.rsplit("-", 1)[1]))
    result = train(
        c, seed=seed, device="cuda", radius_from=radius_from,
        max_epochs=max_epochs, min_epochs=min_epochs,
        log=lambda r: print(graph, seed, json.dumps(r)),
        checkpoint=out.with_suffix(".ckpt.pt") if save else None, on_checkpoint=volume.commit,
    )
    result = {"task": "addition", "graph": graph, "min_syn": min_syn, "edges": c.n_edges, **result}
    if save:
        out.write_text(json.dumps(result))
        volume.commit()
    return {k: v for k, v in result.items() if k != "history"}


@app.function(image=image, volumes={DATA: volume}, gpu="L40S", memory=32768, timeout=12 * 3600)
def classify(task: str, arm: str, seed: int = 0, n_per_class: int | None = None, rewire_seed: int = 1,
             readout: str = "descending", init: str = "topology", radius: float | None = None, max_epochs: int = 40,
             save: bool = True, min_syn: int = 1) -> dict:
    """Train one fly arm on a text task (M2/M3)."""
    from fly.connectome import Connectome
    from tasks.classify import run
    from train import TASKS
    from tasks.text import download, word_vectors

    download(DATA)
    load, max_len = TASKS[task]
    t = load(DATA)
    n = "full" if n_per_class is None else n_per_class
    out = RESULTS / f"{t.name}-syn{min_syn}" / f"{arm}-{init}-r{radius}-{readout}-n{n}-seed{seed}-rw{rewire_seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    result = run(
        arm, t, word_vectors(t, DATA), seed=seed, n_per_class=n_per_class,
        c=Connectome.load(GRAPH if min_syn == 5 else GRAPH_ALL),
        rewire_seed=rewire_seed, readout=readout, init=init, radius=radius, max_len=max_len, device="cuda", max_epochs=max_epochs,
        log=lambda h: print(task, arm, seed, rewire_seed, n, json.dumps(h)),
        checkpoint=out.with_suffix(".ckpt.pt") if save else None, on_checkpoint=volume.commit,
    )
    result["min_syn"] = min_syn
    if save:
        out.write_text(json.dumps(result))
        volume.commit()
    return {k: v for k, v in result.items() if k != "history"}


@app.function(image=image, volumes={DATA: volume}, gpu="H100", memory=32768, timeout=12 * 3600)
def decide(arm: str = "fly", seed: int = 0, rewire_seed: int = 1, max_epochs: int = 60, save: bool = True) -> dict:
    """The fly brain as a decision head on typed-decisions. arm: "fly" or "fly-rewired"."""
    from fly.connectome import Connectome, rewire
    from tasks.decisions import run

    c = Connectome.load(GRAPH_ALL)
    if arm == "fly-rewired":
        c = rewire(c, rewire_seed)
    name = f"{arm}-seed{seed}" + (f"-rw{rewire_seed}" if arm == "fly-rewired" else "")
    out = RESULTS / "typed-decisions" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    result = run(arm, DATA, c=c, seed=seed, device="cuda", max_epochs=max_epochs,
                 log=lambda h: print(name, json.dumps(h)),
                 checkpoint=out.with_suffix(".ckpt.pt") if save else None, on_checkpoint=volume.commit)
    result["rewire_seed"] = rewire_seed if arm == "fly-rewired" else None
    if save:
        out.write_text(json.dumps(result))
        volume.commit()
    return {k: v for k, v in result.items() if k != "history"}


@app.function(image=image, volumes={DATA: volume}, gpu="H100", memory=32768, timeout=12 * 3600)
def fraud(arm: str = "fly", seed: int = 0, rewire_seed: int = 1, max_epochs: int = 60, save: bool = True,
          split: str = "random") -> dict:
    """A fruit fly as a fraud detector: transaction features as odors. arm: "fly" or "fly-rewired"."""
    from fly.connectome import Connectome, rewire
    from tasks.fraud import train

    c = Connectome.load(GRAPH_ALL)
    if arm == "fly-rewired":
        c = rewire(c, rewire_seed)
    name = f"{arm}-seed{seed}" + (f"-rw{rewire_seed}" if arm == "fly-rewired" else "")
    out = RESULTS / ("fraud" if split == "random" else f"fraud-{split}") / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    result = train(c, DATA, seed=seed, device="cuda", split=split, max_epochs=max_epochs, log=lambda h: print(name, json.dumps(h)),
                   checkpoint=out.with_suffix(".ckpt.pt") if save else None, on_checkpoint=volume.commit)
    result = {"task": "fraud", "arm": arm, "rewire_seed": rewire_seed if arm == "fly-rewired" else None, **result}
    if save:
        out.write_text(json.dumps(result))
        volume.commit()
    return {k: v for k, v in result.items() if k != "history"}


@app.function(image=image, volumes={DATA: volume}, gpu="H100", memory=32768, timeout=24 * 3600)
def multi(tasks: list[str], arm: str = "fly", seed: int = 0, rewire_seed: int = 1, max_epochs: int = 300,
          save: bool = True, lr: float = 1e-3, patience: int = 10, fraud_repeat: int = 1,
          variant: str = "", branch_from: str = "") -> dict:
    """One fly brain trained on several approach/avoid jobs at once (tasks/tabular.py).

    variant names a new run; branch_from (a run name) starts it from that run's checkpoint, with the
    no-improvement counter reset, so a trained fly can continue on a new recipe without overwriting it.
    """
    import torch
    from fly.connectome import Connectome, rewire
    from tasks.tabular import train

    c = Connectome.load(GRAPH_ALL)
    if arm == "fly-rewired":
        c = rewire(c, rewire_seed)
    name = f"{'+'.join(tasks)}-{arm}-seed{seed}" + (f"-rw{rewire_seed}" if arm == "fly-rewired" else "") + (f"-{variant}" if variant else "")
    out = RESULTS / "multi" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    ckpt = out.with_suffix(".ckpt.pt")
    if branch_from and not ckpt.exists():
        state = torch.load(RESULTS / "multi" / f"{branch_from}.ckpt.pt", map_location="cpu")
        state["bad"] = 0
        torch.save(state, ckpt)
        volume.commit()
    result = train(c, DATA, tasks, seed=seed, device="cuda", max_epochs=max_epochs, lr=lr, patience=patience, fraud_repeat=fraud_repeat,
                   log=lambda h: print(name, json.dumps(h)),
                   checkpoint=ckpt if save else None, on_checkpoint=volume.commit)
    result = {"arm": arm, "rewire_seed": rewire_seed if arm == "fly-rewired" else None, "variant": variant,
              "branch_from": branch_from, **result}
    if save:
        out.write_text(json.dumps(result))
        volume.commit()
    return {k: v for k, v in result.items() if k != "history"}


ALL_JOBS = ["fraud", "wine", "spam", "phishing"]


@app.local_entrypoint()
def probe_multi(epochs: int = 2):
    print(multi.remote(ALL_JOBS, max_epochs=epochs, save=False))


@app.local_entrypoint()
def m7(max_epochs: int = 300):
    """Single-job flies for wine/spam/phishing, then one fly on all four jobs and a scrambled one."""
    plan = [dict(tasks=[t]) for t in ("wine", "spam", "phishing")]
    plan += [dict(tasks=ALL_JOBS, seed=0), dict(tasks=ALL_JOBS, arm="fly-rewired")]
    calls = [multi.spawn(max_epochs=max_epochs, **kw) for kw in plan]
    for call in calls:
        r = call.get()
        print(json.dumps({"tasks": r["tasks"], "arm": r["arm"], "seed": r["seed"], "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                          **{t: {k: round(v, 4) for k, v in m.items() if k in ("auprc", "roc_auc", "nll")} for t, m in r["test"].items()}}))


@app.local_entrypoint()
def m7_extend(arm: str = "fly", max_epochs: int = 100, lr: float = 3e-4, patience: int = 20):
    """Phase 2 for a plateaued all-jobs fly: resume from its checkpoint with a smaller learning rate and more patience."""
    r = multi.remote(ALL_JOBS, arm=arm, max_epochs=max_epochs, lr=lr, patience=patience)
    print(json.dumps({"tasks": r["tasks"], "arm": r["arm"], "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                      **{t: {k: round(v, 4) for k, v in m.items() if k in ("auprc", "roc_auc", "nll")} for t, m in r["test"].items()}}))


@app.local_entrypoint()
def m7_fraud3(arm: str = "fly", max_epochs: int = 160, lr: float = 3e-4, patience: int = 20):
    """Continue an all-jobs fly from its latest checkpoint with every training fraud shown 3x per epoch."""
    base = "fraud+wine+spam+phishing-" + ("fly-seed0" if arm == "fly" else "fly-rewired-seed0-rw1")
    r = multi.remote(ALL_JOBS, arm=arm, max_epochs=max_epochs, lr=lr, patience=patience, fraud_repeat=3,
                     variant="fraudx3", branch_from=base)
    print(json.dumps({"tasks": r["tasks"], "arm": r["arm"], "variant": r["variant"], "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                      **{t: {k: round(v, 4) for k, v in m.items() if k in ("auprc", "roc_auc", "nll")} for t, m in r["test"].items()}}))


@app.local_entrypoint()
def m6(max_epochs: int = 60, split: str = "random"):
    """Fly fraud detector: 2 real-wiring seeds + 1 scramble. split="time" tests on later transactions. Rerun to resume/extend."""
    plan = [dict(arm="fly", seed=0), dict(arm="fly", seed=1), dict(arm="fly-rewired", seed=0, rewire_seed=1)]
    calls = [fraud.spawn(max_epochs=max_epochs, split=split, **kw) for kw in plan]
    for call in calls:
        r = call.get()
        print(json.dumps({k: r.get(k) for k in ("arm", "seed", "rewire_seed", "auprc", "roc_auc", "nll", "brier", "recall_at_0.5", "false_alarm_rate_at_0.5", "best_epoch", "epochs_run")}))


@app.local_entrypoint()
def probe_fraud(epochs: int = 2):
    print(fraud.remote("fly", max_epochs=epochs, save=False))


@app.local_entrypoint()
def m5(max_epochs: int = 100):
    """Fly decision head on typed-decisions: 2 real-wiring seeds + 1 scramble. Rerun to resume/extend."""
    plan = [dict(arm="fly", seed=0), dict(arm="fly", seed=1), dict(arm="fly-rewired", seed=0, rewire_seed=1)]
    calls = [decide.spawn(max_epochs=max_epochs, **kw) for kw in plan]
    for call in calls:
        r = call.get()
        print(json.dumps({k: r.get(k) for k in ("arm", "seed", "rewire_seed", "accuracy", "kl_from_gold", "brier", "ece", "best_epoch", "epochs_run")}))


@app.local_entrypoint()
def probe_decide(epochs: int = 2):
    print(decide.remote("fly", max_epochs=epochs, save=False))


@app.local_entrypoint()
def probe_text(task: str = "banking77", epochs: int = 2, gpu: str = "H100", min_syn: int = 1):
    """Time a few epochs of the fly on a text task, to estimate run costs."""
    print(classify.with_options(gpu=gpu).remote(task, "fly", max_epochs=epochs, save=False, min_syn=min_syn))


def text_plan(task: str, sizes: list[int | None], readout: str, max_epochs: int) -> list[dict]:
    """Real wiring x 3 seeds and 3 degree-preserving rewires, at every data size, on the full graph."""
    base = dict(task=task, readout=readout, max_epochs=max_epochs, min_syn=1)
    plan = []
    for n in sizes:
        plan += [dict(base, arm="fly", seed=s, n_per_class=n) for s in (0, 1, 2)]
        plan += [dict(base, arm="fly-rewired", rewire_seed=r, n_per_class=n) for r in (1, 2, 3)]
    return plan


def run_plan(plan: list[dict], gpu: str) -> None:
    fn = classify.with_options(gpu=gpu)
    calls = [fn.spawn(**kw) for kw in plan]
    for call in calls:
        r = call.get()
        print(json.dumps({k: r.get(k) for k in ("task", "arm", "seed", "rewire_seed", "n_per_class", "accuracy", "macro_f1", "nll", "ece", "best_epoch", "epochs_run")}))


@app.local_entrypoint()
def m2(gpu: str = "H100", max_epochs: int = 30):
    """Banking77. Rerunning with a larger max_epochs resumes every run from its checkpoint."""
    run_plan(text_plan("banking77", [None, 10], "descending", max_epochs), gpu)


@app.local_entrypoint()
def m3(gpu: str = "H100", max_epochs: int = 30):
    run_plan(text_plan("fpb", [None, 30], "mbon", max_epochs), gpu)


@app.local_entrypoint()
def m0(batch: int = 64, steps: int = 80):
    print("prepare:", prepare.remote())
    print("bench:", bench.remote(batch, steps))


@app.local_entrypoint()
def m1_quiet(gpu: str = "H100", max_epochs: int = 50, min_syn: int = 1):
    """Loudness control: real wiring at each scramble's spectral radius (seed s pairs with rewire s)."""
    runs = [(f"anatomical-quiet-{r}", s) for r, s in ((1, 11), (2, 22), (3, 33))]
    fn = addition.with_options(gpu=gpu)
    for r in fn.starmap(runs, kwargs={"min_syn": min_syn, "max_epochs": max_epochs}, order_outputs=False):
        print(json.dumps(r))


@app.local_entrypoint()
def m1(probe: bool = False, min_syn: int = 5, gpu: str = "L40S", matched: bool = True, max_epochs: int = 100):
    """Rerunning with a larger max_epochs resumes each run from its checkpoint."""
    fn = addition.with_options(gpu=gpu)
    if probe:
        print(fn.remote("anatomical", 11, max_epochs=2, min_epochs=2, save=False, min_syn=min_syn))
        return
    runs = [r for r in M1_RUNS if matched or not r[0].endswith("-matched")]
    for r in fn.starmap(runs, kwargs={"min_syn": min_syn, "max_epochs": max_epochs}, order_outputs=False):
        print(json.dumps(r))
