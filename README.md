# flyjev

A recurrent network wired like the fruit fly brain, trained on decision tasks by changing only the strength of each connection. This file states what was run, the held-out results and what is still open. Work stopped on 15 Oct 2026, and the spectral radius control on addition was finished on 22 Nov 2026. `PLAN.md` is the working log.

## The question and the short answer

Does a network with the fly's wiring learn these tasks better than the same network with its wiring scrambled, and where does it sit against ordinary models?

- Real wiring scored higher than scrambled wiring on held-out data in all four single-task comparisons. The gap is large on addition and typed decisions. It is about two points on Banking77, where the per-run ranges overlap. On fraud it is about as large as the spread between the two real-wiring seeds.
- In the one multitask comparison (one model, four tabular jobs) scrambled wiring scored higher on fraud and wine, on one seed each.
- The fly network trails the stronger ordinary model on every task that has one: an MLP head on typed decisions, gradient-boosted trees on the tabular jobs, bag-of-words logistic regression on Banking77. Against plain logistic regression on the tabular jobs it is ahead on wine, spam and phishing and level on fraud for one seed of two.
- The control that would separate the wiring from the network's activity level (its spectral radius) has been run on addition only. Real wiring scaled down to the scrambles' starting radius scored 0.235 to 0.273, below the scrambles (0.343 to 0.437). So the addition gap is not evidence that the wiring pattern helps. The other tasks have had no such control.

## Model

The graph is FlyWire v783: 139,248 neurons. An edge is an ordered pair of neurons joined by at least one synapse, summed over neuropils, with self-connections removed. That gives 15,090,883 edges (the "full graph"). An earlier variant keeps pairs with at least 5 synapses: 2,700,429 edges. See `fly/connectome.py:86-124`.

Each neuron has one activity value. One step is `h ← (1 − α)·h + α·tanh(W h + U x)` with α = 0.5, starting from zero (`fly/model.py:136-149`).

`W[post, pre] = base × θ`. `base = 1/√(in-degree of post)` is fixed. θ is one number per edge and starts as N(0, 1) (`fly/model.py:106-112`). From the connectome the reported runs use only which pairs are connected. Synapse counts and transmitter signs go unused, and a trained weight can take either sign. The variant that uses them (`init="anatomy"`) stayed at chance on Banking77 according to `PLAN.md` and was dropped.

A fixed matrix U maps the input channels to a fixed set of input neurons (`fly/model.py:116-132`). Logits are the mean activity of fixed groups of output neurons over the last few steps, times one scale (`fly/model.py:147-149`).

"Scrambled" means degree-preserving rewiring: the postsynaptic ends of all edges are shuffled, so each neuron keeps its in-degree and out-degree, with no self-connections or repeated edges (`fly/connectome.py:127-163`). A scrambled run uses the same input and output neurons and the same settings as the real-wiring run with the same seed, and starts from the same θ values. The four-job model is the exception on settings, noted below.

## What is trained and what is frozen

| Task | What the optimizer updates | Count | Where |
|---|---|---|---|
| Addition | θ | 15,090,883 | `tasks/addition.py:115` |
| Typed decisions | θ, logit scale | 15,090,884 | `tasks/decisions.py:280` |
| Banking77 | θ, logit scale | 15,090,884 | `tasks/classify.py:206` |
| Fraud | θ, logit scale, one bias | 15,090,885 | `tasks/fraud.py:132` |
| Four jobs | θ, logit scale, one bias per job | 15,090,888 | `tasks/tabular.py:173` |

θ is `fly/model.py:112`, the logit scale is `fly/model.py:134`, the biases are `tasks/fraud.py:107` and `tasks/tabular.py:132`. The typed decisions and Banking77 runs record their count (`trainable_params`), and both match. The other three counts are read from the code.

Frozen: the edge list and `base`, U, and the input and output neuron sets (all buffers, `fly/model.py:95-98,111,131-133`); the GloVe word vectors (`tasks/classify.py:41`); the Qwen3 embedding model, whose outputs are computed once and cached (`tasks/decisions.py:78-94`).

Fitted on the training split without gradients: the z-score statistics for embeddings (`tasks/decisions.py:140-143`) and tabular features (`tasks/fraud.py:64-65`, `tasks/tabular.py:87-88`), and the constant that corrects for subsampled legitimate transactions (`tasks/fraud.py:135`).

## Tasks and splits

| Task | Data | Train / validation / test | Into the fly | Out of the fly |
|---|---|---|---|---|
| Addition, a + b ≤ 100, 101 classes | Split file of Cho, Kang & Kim (arXiv 2610.10014) | 3,584 / 775 / 792 sums. Split by fact family: no pair, and no reversed pair, is in two splits | 47 one-hot channels, each driving 64 random neurons, held for 64 steps | 101 groups of 32 random neurons |
| Typed decisions | `LocalLLaMA/typed-decisions`, config `all` | 5,100 / 900 / 2,000 decisions (1,020 / 180 / 400 cases, 5 questions each). Validation is 15% of the official train cases | Frozen Qwen3-Embedding-4B vectors for the question and one option, z-scored, through a fixed random projection onto the 2,282 olfactory receptor neurons, for 10 steps | Two groups of 48 mushroom body output neurons (MBONs). Option logit = approach − avoid, softmax over options |
| Fraud | ULB credit-card fraud, OpenML 1597 | 199,364 / 42,721 / 42,722 transactions with 344 / 74 / 74 frauds. Stratified 70/15/15, seed 0 | 29 features, each driving one of the 29 largest olfactory receptor types, for 10 steps | Same MBON groups. Logit = avoid − approach + bias |
| Four jobs in one model | Fraud, plus UCI wine quality (≥ 7), spambase and phishing websites | Wine 4,547 / 975 / 975. Spam 3,220 / 690 / 691. Phishing 7,738 / 1,658 / 1,659. Stratified 70/15/15, seed 0 | Feature i drives receptor type i mod 49. Four small receptor groups mark the job | Same MBON groups, one bias per job |
| Banking77, 10 examples per class | PolyAI Banking77 | 770 (drawn from 9,002) / 1,001 / 3,080. Validation is 10% of the official train set | GloVe 300d vectors through a fixed random projection onto 16,907 sensory neurons, 3 steps per word plus 5 | 77 groups of 16 descending neurons |

Each run keeps the weights with the best validation loss and scores those on the test split when it ends (`tasks/addition.py:159-161`, `tasks/decisions.py:247-249,283`, `tasks/fraud.py:173-177`, `tasks/tabular.py:233-236`, `tasks/classify.py:149-151,216`).

## Held-out results

All numbers are on the test split and use the full graph. They come from the JSON and JSONL files under `results/` and the run logs on the author's machine (checkpoints and run logs are not in the repository).

| Task and metric | Real wiring | Scrambled wiring | Other models |
|---|---|---|---|
| Addition, accuracy | 0.922, 0.751, 0.838 (3 seeds), mean 0.837 | 0.343, 0.437, 0.434 (3 rewires), mean 0.405 | 0.043 logistic regression on the input digits. 0.265 untrained real wiring with a trained linear readout |
| Addition, real wiring scaled down to each scramble's starting spectral radius, accuracy | 0.253, 0.273, 0.235 (3 seeds), mean 0.253 | as above | as above |
| Typed decisions, accuracy / KL to gold / Brier | 0.738 / 0.134 / 0.074 and 0.736 / 0.132 / 0.072 (2 seeds) | 0.654 / 0.181 / 0.102 (1 rewire) | MLP head on the same embeddings, 3 seeds: 0.759 to 0.769 / 0.116 to 0.121 / 0.064 to 0.066. Prior per question: 0.479 / 0.327 / 0.181. Jev 1.13.0, zero-shot, from the benchmark's leaderboard: 0.727 / 1.442 / 0.148 |
| Fraud, AUPRC | 0.815, 0.757 (2 seeds) | 0.709 (1 rewire) | 0.814 logistic regression. 0.855 gradient-boosted trees. 0.002 always legit |
| Banking77 at 10 per class, accuracy | 0.297, 0.286, 0.304 (3 seeds), mean 0.296 | 0.263, 0.273, 0.289 (3 rewires), mean 0.275 | 0.679 TF-IDF + logistic regression. 0.711 mean GloVe + logistic regression. 0.630 GRU |

Four jobs, test AUPRC:

| Model | Fraud | Wine | Spam | Phishing |
|---|---|---|---|---|
| Real wiring, one model for four jobs, 100 epochs | 0.711 | 0.600 | 0.975 | 0.992 |
| The same run continued to epoch 160 with each fraud shown 3 times per epoch | 0.721 | 0.597 | 0.974 | 0.993 |
| Scrambled wiring, one model for four jobs, 157 epochs | 0.824 | 0.622 | 0.975 | 0.993 |
| Real wiring, one model per job | 0.815 | 0.620 | 0.972 | 0.993 |
| Logistic regression | 0.814 | 0.512 | 0.969 | 0.976 |
| Gradient-boosted trees | 0.855 | 0.731 | 0.983 | 0.995 |

Notes on these tables:

- The typed decisions fly is fitted on the benchmark's train split. Jev is zero-shot. The benchmark lists the two kinds in separate tables and says they are not comparable. It also gives 0.735 as the teacher's agreement with itself and says scores well above that mean a model is learning the teacher's quirks.
- `PLAN.md` gives fraud as 0.797 and 0.743 real against 0.638 scrambled. Those are the same three runs at the first 60-epoch limit. The numbers above are after the runs were resumed and stopped by the patience rule.
- `PLAN.md` gives the MLP head as 0.753 to 0.769. The result file has 0.759, 0.766 and 0.769.
- On the 5-synapse graph (2,700,429 edges, 100 epochs) addition shows no clear gap: real 0.646, 0.486, 0.630 against scrambled 0.557 (one rewire).
- The original paper reports 0.928 against 0.679 for addition on a different connectome (MaleCNS, 25.6M edges, 100 epochs). The runs here use FlyWire and 50 epochs.

Checked again on 22 Nov 2026 from the files on disk, on an Apple GPU: the saved weights of real-wiring seed 11 score 730 of 792 (0.922) on the addition test split, and the saved weights of scrambled graph 2 score 346 of 792 (0.437). Both match the recorded numbers. Rerunning the fraud baselines gives 0.814 and 0.855. No fly run was retrained.

## Controls

Done:

- Degree-preserving rewiring, as described above. Three rewires for addition and Banking77, one for typed decisions, fraud and the four-job model.
- Scrambled wiring scaled up to the real graph's spectral radius, on the 5-synapse graph only (addition). Two of the three runs drove the training loss to about 0.01, and all three scored 0.011 to 0.020 on test. `PLAN.md` treats this as unusable as a control.
- Real wiring scaled down to each scramble's starting spectral radius (`modal run modal_app.py::m1_quiet`, addition, full graph, 50 epochs). Test accuracy 0.253, 0.273 and 0.235 (seeds 11, 22, 33, paired with rewires 1, 2, 3), below all three scrambles (0.343, 0.437, 0.434) and far below unscaled real wiring (0.922, 0.751, 0.838). All three runs had their best validation loss at epoch 50, so they were still improving. After training their spectral radius was 1.59 to 1.66. The run was stopped by hand at epoch 29 and resumed from its checkpoints on 22 Nov 2026.
- The gradient code. `fly/model.py:14-37` computes the sparse backward pass by hand. On a random 200-neuron graph it matches PyTorch's dense autograd to 1e-17 (checked 22 Nov 2026, script not in the repository).
- The graph build. `build(data, min_syn=1)` run on the raw FlyWire files reproduces the saved graph exactly.

Started and not finished:

- Banking77 on the full training set. Stopped at epoch 22 of 30, no test numbers. Validation accuracy at epoch 22: real 0.78, 0.77, 0.74, scrambled 0.75, 0.76, 0.75.
- Untrained wiring with a linear readout (`scripts/addition_reservoir.py`). The real-wiring arms finished (0.265, and 0.182 with biological strengths). The scrambled arm did not.

Not done:

- A second seed for the four-job comparison.
- More than one scrambled graph for typed decisions, fraud and the four-job model.
- The fly on the time-ordered fraud split (`split="time"` exists; only the baselines were run on it).
- An ordinary network trained on addition.
- Everything in `PLAN.md` after these experiments: FinancialPhraseBank, distillation, the dopamine learning rule, serving.

## Known weak points

1. Spectral radius. With the same scaling rule the real graph starts with a spectral radius of 1.80 and the three scrambles start at 1.00 (seed 11, measured 22 Nov 2026). After training on addition it is 1.86 to 1.97 for real wiring and 1.44 to 1.47 for the scrambles. A more active network may learn faster whatever its wiring. The one control aimed at this on the full graph does not show the real wiring ahead once the starting radius is matched: scaled down to the scrambles' radius it scores 0.235 to 0.273 on addition, below the scrambles (0.343 to 0.437). So the addition gap is not evidence that the wiring pattern helps. That control also multiplies every weight in the real graph by 0.56, which may slow learning for a reason other than wiring, and its runs were still improving at epoch 50. The mirror control (scrambles scaled up) has only been run on the 5-synapse graph. Typed decisions, fraud, the four-job model and Banking77 use the same unmatched scaling and have had no radius control.
2. Run length. Many runs ended at their epoch limit while still improving (table below). On fraud the mean gap between real and scrambled shrank from 0.13 at 60 epochs to 0.08 once the runs stopped on their own. In the four-job model the real wiring was ahead on the validation measure (lower is better) at epoch 51 (0.377 against 0.420) and level at epoch 100 (0.364 against 0.367), and the scramble went on improving to 0.349 at epoch 147. The data can't yet separate "learns better" from "learns sooner".
3. One scrambled graph. Typed decisions, fraud and the four-job model each rest on a single rewire.
4. The four-job reversal. Scrambled wiring beat real wiring on fraud (0.824 against 0.711) and wine. It is one seed each, and the schedules differ: the real-wiring run stopped at epoch 51 under the shared recipe (learning rate 1e-3, patience 10) and was resumed twice at 3e-4, while the scramble ran 157 epochs at 1e-3.
5. Fraud is noisy. The test split has 74 frauds. The two real seeds differ by 0.06, and the gap to the scramble is 0.05 to 0.11.
6. Test numbers were seen before runs were extended. The fraud runs and the four-job real-wiring run were resumed after their test scores had been printed. Within a run, the weights are still chosen on validation only.
7. Repeated rows. With random splits, some test rows have an identical feature row in the training split: phishing 63%, wine 24%, spam 9%, fraud 4% (4 of the 74 test frauds). This affects every model in those columns.
8. Size. The fly trains 15.1 million numbers on 770 to 5,100 examples in the text and addition tasks. On typed decisions it scores below an MLP head with 3.9 million parameters on the same embeddings.
9. "Fly brain" here means the fly's adjacency. No run used synapse counts, transmitter signs or a biological learning rule.

| Runs | Epoch limit | Best epoch / epochs run |
|---|---|---|
| Addition, real, 3 seeds | 50 | 50/50, 50/50, 50/50 |
| Addition, scrambled, 3 rewires | 50 | 47/50, 50/50, 47/50 |
| Addition, real scaled down, 3 seeds | 50 | 50/50, 50/50, 50/50 |
| Typed decisions, real, 2 seeds | 100 | 100/100, 61/69 |
| Typed decisions, scrambled | 100 | 28/36 |
| Fraud, real, 2 seeds | 60, then resumed | 61/69, 62/70 |
| Fraud, scrambled | 60, then resumed | 85/93 |
| Four jobs, real | 300, stopped at 51, resumed to 100 | 97/100 |
| Four jobs, real, frauds shown 3 times | 160 | 152/160 |
| Four jobs, scrambled | 300 | 147/157 |
| Banking77 at 10 per class, all 6 runs | 30 | 30/30 |

Smaller notes:

- `PLAN.md`'s "Repo layout" lists planned files that were never written (`eval.py`, `distill.py`, `serve.py`, `fly/plasticity.py`, `tasks/banking77.py`, `tasks/fpb.py`). The layout below is the real one.
- `tasks/tabular.py:39` says 53 receptor types. The graph has 53 named types plus 5 olfactory neurons with no type label. The code treats those 5 as a 54th type and uses them as the job marker for phishing. One named type (18 neurons) is unused.

## Rerun one evaluation

This scores a saved addition model on the test split. It trains nothing and takes about four minutes on an Apple GPU. The scoring step and the graph build were run on 22 Nov 2026 with the project's `.venv`. The two downloads were not repeated.

Three things are not in the repository:

1. The graph. Build it from the public FlyWire files (813 MB from Zenodo, 30 MB of annotations, then under a minute):

```bash
uv sync
uv run python -c "
from pathlib import Path
from fly.connectome import build, download
d = Path('data'); download(d); build(d, min_syn=1).save(d / 'graph_v783_syn1.npz')"
```

2. The addition split, `tasks/data/bounded-arithmetic-split-v1.json`. The `data/` rule in `.gitignore` excludes it. Copy `data/bounded-arithmetic-split-v1.json` from `github.com/joonghui0926/drosophila-connectome-cognitive-tasks` (MIT). SHA-256: `6bd91c731a0aaba727e0069928b84eba7f629baf327fff976e9e6b21498a9aa8`.

3. A checkpoint (241 MB each). The runs write them to the Modal volume `flyjev-data` under `results/`, and two are on the author's disk. Ask the author for `results/addition-syn1/anatomical-seed11.ckpt.pt`.

Then:

```bash
uv run python - <<'EOF'
from pathlib import Path
import torch
from fly.connectome import Connectome
from tasks.addition import evaluate, load_split, load_trained

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
graph = Connectome.load(Path("data/graph_v783_syn1.npz"))
model = load_trained(graph, Path("results/addition-syn1/anatomical-seed11.ckpt.pt"), seed=11, device=device)
x, y = (t.to(device) for t in load_split("test"))
print(evaluate(model, x, y, steps=64, batch=128))  # expect accuracy 0.9217 (730 of 792)
EOF
```

For a scrambled model, pass `rewire(graph, seed=2)` (from `fly.connectome`) and `rewire-2-seed11.ckpt.pt`.

Two other routes:

- Baselines, free, seconds. `uv run python -c "from pathlib import Path; from tasks import fraud; print(fraud.baselines(*fraud.load(Path('data'))))"` downloads the 73 MB fraud table and prints the logistic regression and tree rows.
- Training from scratch runs on Modal and costs money. It was not rerun for this README. `modal run modal_app.py::m1 --min-syn 1 --gpu H100 --no-matched --max-epochs 50` trains the six addition runs: about 94 s per epoch each, 7.8 H100-hours in total. The full graph must first be in the volume (`modal volume put flyjev-data data/graph_v783_syn1.npz graph_v783_syn1.npz`). The other entry points are listed at the top of `modal_app.py`.

## Layout

```
fly/connectome.py     load FlyWire, build the graph, rewire()
fly/model.py          FlyRNN and the sparse gradient
fly/baselines.py      TF-IDF, mean GloVe, GRU
fly/metrics.py        accuracy, macro-F1, NLL, Brier, ECE, temperature scaling
fly/bench.py          timing for one training step
tasks/addition.py     addition, ported from the paper's repository
tasks/decisions.py    typed decisions, fly head and MLP head
tasks/fraud.py        card fraud
tasks/tabular.py      four jobs in one model
tasks/classify.py     Banking77 and the other text tasks
tasks/text.py         text data and GloVe
train.py              local runner for the CPU baselines
modal_app.py          Modal entry points for the GPU runs
scripts/addition_reservoir.py   untrained wiring with a linear readout
PLAN.md               working log
```

Not in the repository: `data/` (FlyWire files, datasets, cached embeddings), the `.ckpt.pt` checkpoints and the run logs. Per-run JSON and JSONL records live under `results/`.

## Sources

- Connectome: FlyWire v783, Zenodo record 10676866 (CC-BY 4.0), with annotations from `flyconnectome/flywire_annotations`.
- Addition task, split and loss: Cho, Kang & Kim, arXiv 2610.10014, `github.com/joonghui0926/drosophila-connectome-cognitive-tasks` (MIT).
- Typed decisions: `huggingface.co/datasets/LocalLLaMA/typed-decisions` (Apache-2.0).
- Fraud: OpenML 1597. Wine, spam, phishing: UCI 186, 94, 327. Banking77: PolyAI (CC-BY-4.0).
