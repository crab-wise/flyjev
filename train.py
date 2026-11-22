"""Local runner: one or more arms x seeds x data sizes on a text task, appended to results/<task>.jsonl.

    uv run python train.py --task banking77 --arm tfidf glove-lr --seeds 0 1 2 --n-per-class 10 30 100 full

GPU fly arms run on Modal (see modal_app.py); this is for the cheap arms.
"""

import argparse
import json
from pathlib import Path

from tasks.classify import run
from tasks.text import banking77, download, fpb, sst2, word_vectors

TASKS = {
    "banking77": (banking77, 32),
    "fpb": (fpb, 48),
    "fpb-allagree": (lambda d: fpb(d, "AllAgree"), 48),
    "sst2": (sst2, 48),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--arm", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--n-per-class", nargs="+", default=["full"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--data", type=Path, default=Path("data"))
    args = p.parse_args()

    download(args.data)
    load, max_len = TASKS[args.task]
    task = load(args.data)
    wv = word_vectors(task, args.data)
    out = Path("results") / f"{task.name}.jsonl"
    out.parent.mkdir(exist_ok=True)
    for arm in args.arm:
        for n in args.n_per_class:
            for seed in args.seeds:
                r = run(arm, task, wv, seed=seed, n_per_class=None if n == "full" else int(n), max_len=max_len, device=args.device, log=lambda h: None)
                with out.open("a") as f:
                    f.write(json.dumps(r) + "\n")
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "history"}))


if __name__ == "__main__":
    main()
