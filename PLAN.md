# flyjev: teaching the fruit-fly connectome to make decisions

## Goal

Train a network wired exactly like the FlyWire fruit-fly brain to do two real decision tasks:

| Task | Dataset | Role |
|---|---|---|
| **Ticket routing** (77 intents) | Banking77 | The scientific test. Fine-grained intents need words to be *combined*, so wiring has room to matter, and there's enough data for tight error bars |
| **Sentiment** (pos / neg / neutral) | FinancialPhraseBank | The demo. Sentiment = valence, which is what the fly's mushroom-body output neurons (MBONs) encode. It's also on Perplexity's benchmark panel |

The question we're answering: **does the real fly wiring learn these better than the same graph randomly rewired, and how does it compare to a standard network of the same size?**

## Core setup: the fly is the model

The fly reads a sentence one word at a time, like a stream of odors, and has to build the meaning itself.

```
word ──► frozen word vector (GloVe 300d) ──► fixed random projection ──► sensory neurons
                                                                            │
                                     FlyWire recurrent network (139k neurons) ◄┘
                                                                            │
                         logits = mean activity of fixed output-neuron groups ◄┘
```

- **Neuron update:** `h ← (1-α)·h + α·tanh(W·h + U·x_t)`, with α = 0.5. Each word is held for 3 steps, then there are 5 settle steps after the last word, and we read the outputs at the end.
- **W:** one **learned scalar per edge** θ ~ N(0,1), scaled by 1/√in-degree (`init="topology"`, as in arXiv 2610.10014). The anatomy is *which* 2.7M connections exist; signs and strengths are learned.
  - Tried and dropped for now: `init="anatomy"` (fixed NT signs × synapse counts). It runs away (spectral radius ≈ 4.5, activity grows with no input), and at ρ = 0.9 the signal dies within ~10 steps. Both stayed at chance on Banking77, while topology init reached 46% val accuracy in 5 epochs. It's a possible follow-up with a better normalization.
- **Trained:** only the edge scalars. The word vectors, the input projection U and the output groups are all frozen, so the wiring has to do the learning.
- **Input neurons:** sensory afferents (`super_class == sensory`).
- **Output neurons:**
  - Banking77: descending neurons (~1.3k), 16 per class (77 × 16).
  - FPB: MBONs, split into 3 groups, for the valence story. Also run a DN readout for comparison.
- Every arm uses the **same input and output neuron sets**.

## Arms

| # | Arm | Purpose |
|---|---|---|
| A | TF-IDF + logistic regression | Floor: no word order, no composition |
| B | Mean GloVe vector + logistic regression | Floor: same word vectors as the fly, no composition |
| C | GRU on the same word stream, (i) parameter-matched to the fly's edge count, (ii) size tuned on validation | The standard network to beat |
| D | **FlyWire network** | The thing we're testing |
| E | FlyWire, degree-preserving rewired (3 graphs) | **The key control.** D > E means the wiring itself matters |
| E' | Rewired, rescaled to the real graph's spectral radius | **Dynamics control.** With the same scaling rule, real wiring has ρ ≈ 2.0 vs ≈ 1.0 for rewires. D > E but D ≈ E' would mean the "advantage" is just a more active dynamical regime |
| F | FlyWire frozen as a reservoir, training only a linear readout | Is the raw wiring useful before any training? |
| — | Linear probe on Qwen3-Embedding-0.6B + pplx-decider via API | Ceilings, for context only |

## Data

- **Banking77** (`PolyAI/banking77`): official 10,003 train / 3,080 test. Hold out 10% of train as validation (stratified, seed 0).
- **FinancialPhraseBank** (`takala/financial_phrasebank`): there's no official split. Use the `sentences_66agree` subset with a stratified 80/10/10 split (seed 0), saved to disk. Report `sentences_allagree` too. The data is about 60% neutral, so report macro-F1 as well.
- **Connectome:** FlyWire v783. Both sources are public and need no login:
  - Connectivity: `proofread_connections_783.feather` from Zenodo record 10676866 (CC-BY 4.0).
  - Per-neuron annotations (super_class, cell_class, top_nt): `flyconnectome/flywire_annotations`, pinned to a commit.
  - Edges are summed across neuropils and kept at ≥5 synapses. The data lives in the Modal volume `flyjev-data` (and `data/` locally) and is **never committed**.

## Baseline results so far (test set, CPU, free)

| Accuracy (macro-F1) | TF-IDF + LR | mean-GloVe + LR | GRU-256 | GRU, 2.7M params |
|---|---|---|---|---|
| Banking77, 10/class | 68% | **71%** | 63% | 60% |
| Banking77, 30/class | **82%** | 82% | 79% | 78% |
| Banking77, full | **89.5%** | 88.4% | 87.5% | 87.7% |
| FPB-66, full | 77.7% (0.68) | 72.5% (0.65) | **83% (0.79)** | 81% (0.76) |
| FPB-AllAgree, full | 87.7% (0.84) | 82.8% (0.77) | — | — |

- On Banking77, word order adds nothing over bag-of-words with frozen GloVe; the headroom is in low data.
- On FPB, a sequence model beats bag-of-words by about 6 points of accuracy and 0.12 macro-F1, so composition matters there.
- FPB is CC-BY-NC-SA: research only, it can't back a commercial product.

## Metrics and protocol

- Accuracy, macro-F1, NLL, Brier, and ECE (15 bins), with temperature scaling fit on validation.
- **Data-efficiency curve** (where the wiring is most likely to show):
  - Banking77: 10 / 30 examples per class, then full (100/class ≈ full, dropped to save compute).
  - FPB: 30 / 100 examples per class, then full.
- Seeds: 3 training seeds for D. For E and E', 3 rewired graphs × 1 seed each. 1 seed for F; 3 seeds for the CPU baselines.
- Fly runs: up to 60 epochs, patience 5 on val loss. Measured cost on Modal L40S: ~60 s/epoch on full Banking77, ~36 s/epoch for addition.
- All results go to `results/*.jsonl`, one line per run, with the full config.

## Milestones

### M0: Setup (1–2 days)
- uv project. The Modal image is built from the same `uv.lock` (`Image.uv_sync`), so local and remote dependencies match exactly.
- **Compute: Modal.** There's no hosted fly-training API. Training runs as GPU functions (L40S); data and cached graphs live in the Modal volume `flyjev-data`. Sparse ops on Mac MPS are unreliable, so the Mac is only for small CPU tests.
- `fly/connectome.py`: download, merge edges across neuropils, signs, neuron sets, `rewire(seed)`.
- `fly/model.py`: `FlyRNN`. `fly/bench.py`: one Banking77-shaped training step.
- `modal run modal_app.py` builds the graph into the volume and benchmarks it. It reports: edge count (which sets the parameter count; reportedly about 2.7M), sec/iter at batch 64 × 80 steps, peak memory, and activity saturation (to check that `gain` is stable).

### M1: Reproduce prior work (1–2 days)
- Port the addition task from `github.com/joonghui0926/drosophila-connectome-cognitive-tasks` (arXiv 2610.10014) onto FlyWire: same split, encoding, loss and hyperparameters (`tasks/addition.py`).
- Note: the paper used **MaleCNS v1.0** (166.7k neurons, 25.6M unthresholded edges), not FlyWire. Running it on FlyWire is a replication on an independent connectome.
- Runs: 3 seeds on the real graph, 3 rewires, and 3 radius-matched rewires (E').
- **Pass:** anatomical clearly beats rewired, as the paper reports (92.8% vs 67.9%). Then check whether the gap survives radius matching.
- If it doesn't reproduce, stop and figure out why before going further.

**M1 results so far (addition, FlyWire v783):**

| Graph | Real wiring | Scrambled | Note |
|---|---|---|---|
| ≥5 synapses (2.7M edges), epoch 100 | test 64.6 / 48.6 / 63.0% | test 55.7%; val 61% / 37% at e98 | No gap |
| ≥5 synapses, radius-matched scramble | — | test 1.4 / 1.1 / 2.0% | Memorizes the training set (train loss 0.01), doesn't generalize. Not a usable control |
| **Every connection (15.1M edges), epoch 41** | **val 89.9 / 63.2 / 57.5%** | **val 21.4 / 26.3 / 17.0%** | **Large gap.** Stopped at e41 by a Modal billing stop; no test numbers yet |
| **Every connection (15.1M edges), epoch 50, rerun** | **test 92.2 / 75.1 / 83.8% (mean 83.7%)** | **test 34.3 / 43.7 / 43.4% (mean 40.5%)** | **Gap of 43 points; every real run beats every scrambled run.** Typical error 0.19–0.38 vs 0.69–0.92 |

- The wiring advantage needs the weak (1–4 synapse) connections, which are 82% of FlyWire's edges. **Use the full graph from here on.**
- This replicates the paper's direction on an independent connectome (they used MaleCNS).
- Still open: the loudness confound. After training, real wiring has ρ ≈ 1.86–1.97 vs ≈ 1.44–1.47 for scrambles (≈ 1.8 vs 1.0 at init). The radius-matched scramble memorizes instead of generalizing, so the next control is the reverse: rescale the *real* graph down to the scrambles' ρ and check whether it still wins.
- Cost: the full graph runs at 94 s/epoch on an H100 (158 s on an L40S), about $11 per 100-epoch run. Runs now save every 5 epochs and resume automatically.

### M2: Banking77, supervised (about 1 week)
- Arms A–F, full data-efficiency curve.
- **Main result:** is D > E, with non-overlapping 95% CIs, at any data size? Report D vs C either way.
- **Kill criterion:** if D ≤ E at every data size, write it up and skip M6–M8.

### M3: FinancialPhraseBank, supervised (2–3 days)
- Same pipeline. Swap the dataset and output groups.
- MBON readout as the default, with the DN readout as a check.
- Run pplx-decider on **our** test split via the API, so the comparison is apples to apples.

### M4: Distillation pretraining (3–4 days)
- Teacher: Qwen3-Embedding-0.6B.
- Corpus: about 2M sentences from FineWeb (sample-10BT).
- Each student reads the word stream, goes through a trained linear map to the teacher's embedding size, and is trained with a cosine loss. Students: D, E and C, all with the same budget.
- Then fine-tune on M2 and M3 and rerun the curves.
- **Question:** does pretraining help the real wiring more than the rewired one?

### M5 results: the fly brain as a Jev-style decision head (typed-decisions)

Setup (`tasks/decisions.py`):
- Frozen Qwen3-Embedding-4B embeds the question+case and each option.
- Each (question, option) pair is z-scored and projected onto the fly's 2,282 olfactory receptor neurons.
- The full FlyWire graph (15.1M edges) runs for 10 steps.
- Logit = MBON approach-minus-avoid valence (2 × 48 MBONs, fixed random split); softmax across options.
- Only edge strengths are trained, with soft-label cross-entropy against the gold distributions.

| typed-decisions test (2,000 decisions) | Accuracy ↑ | KL ↓ | Brier ↓ |
|---|---|---|---|
| **Fly brain (real wiring), seeds 0 / 1** | **0.738 / 0.736** | **0.134 / 0.132** | **0.074 / 0.072** |
| Scrambled fly (1 rewire) | 0.654 | 0.181 | 0.102 |
| Standard MLP head on the same embeddings (3 seeds) | 0.753–0.769 | 0.116–0.122 | 0.064–0.068 |
| Standard MLP head on Qwen3-Embedding-0.6B | 0.635–0.660 | 0.186–0.190 | 0.107–0.111 |
| Prior | 0.478 | 0.327 | 0.181 |
| *Jev 1.13.0 (zero-shot, benchmark leaderboard)* | *0.727* | *1.442* | *0.148* |

- The fly is a **specialist** (fitted on train); Jev is zero-shot. The benchmark lists these in separate tables.
- Lessons:
  1. The embedding model sets the ceiling (0.6B → ~0.65 with any head).
  2. Unit-norm embeddings must be z-scored before the fly, or the receptor drive is ~0.02 std and it barely learns.
- Next: a generalist fly (train on a broad decision mix, test on unseen schemas), and serving it behind `/v1/decisions`.

### M7 results: one fly brain, four jobs (`tasks/tabular.py`)

Setup:
- Jobs: fraud (29 features), wine (12), spam (57), phishing (30).
- Feature i of any job drives olfactory receptor type i mod 49.
- The 4 smallest receptor types are "context smells" that tell the fly which job it's doing.
- The same approach/avoid MBON readout is used for every job.
- Early stopping is on mean validation NLL relative to each job's prior.

| Test AUPRC | All-jobs fly, real wiring (lr 1e-3 → stalled e51, then lr 3e-4 to e100) | + fraud cases ×3 (branch, e100→160) | **All-jobs fly, scrambled** (lr 1e-3, e157) | Single-job flies (real) | Logistic regression | Trees |
|---|---|---|---|---|---|---|
| Fraud | 0.711 | 0.721 | **0.823** | 0.815 | 0.814 | 0.855 |
| Wine (quality ≥ 7) | 0.600 | 0.597 | **0.622** | 0.620 | 0.512 | 0.731 |
| Spam | 0.975 | 0.974 | 0.975 | 0.972 | 0.969 | 0.983 |
| Phishing | 0.992 | 0.993 | 0.993 | 0.993 | 0.976 | 0.995 |

- One brain can match four specialist flies and beats logistic regression on all four jobs (the scrambled run).
- **In this multitask setting the scrambled wiring did better**, the opposite of every single-task comparison. With the same starting recipe, the real-wiring fly stalled at epoch 51 while the scrambled one kept improving to epoch 147. This is one seed each, so it needs a second seed before drawing a conclusion.
- Weighting fraud cases 3× barely helped (0.711 → 0.721, within noise). Fraud likely needs genuinely more fraud data (e.g. Bank Account Fraud, ~11k frauds).

### M6 results: a fruit fly as a fraud detector (no language model at all)

Setup (`tasks/fraud.py`):
- Each transaction's 29 features (V1–V28 and log Amount) each drive one of the fly's 29 largest olfactory receptor types (one glomerulus per feature).
- The full FlyWire graph runs for 10 steps.
- Fraud logit = avoid-minus-approach MBON activity (+ one bias).
- Trained on all frauds + 20× fresh legit samples per epoch, with prior-shift correction back to the true 0.17% base rate.
- Data: ULB credit-card fraud (OpenML 1597), stratified 70/15/15. The test set has only 74 frauds, so AUPRC is noisy (±~0.05).

| Test (42,722 transactions, 74 frauds) | AUPRC ↑ | ROC-AUC ↑ | NLL ↓ | frauds caught @0.5 | false alarms @0.5 |
|---|---|---|---|---|---|
| **Fly brain, seed 0** | **0.797** | 0.984 | 0.0031 | 77% | 0.02% |
| **Fly brain, seed 1** | **0.743** | 0.987 | 0.0034 | 68% | 0.02% |
| Scrambled fly | 0.638 | 0.981 | 0.0043 | 70% | 0.03% |
| Logistic regression | 0.814 | 0.987 | 0.0029 | 77% | 0.02% |
| Gradient-boosted trees (tuned) | 0.855 | 0.993 | 0.0025 | 78% | — |
| Always "legit" | 0.002 | 0.500 | 0.0127 | 0% | 0% |

- All three fly runs hit the 60-epoch cap still improving (best epochs 54–60), so they can be extended from their checkpoints.

### M5: Fly as the decision head (2 days, cheap side experiment)
- Frozen Qwen3-Embedding-0.6B sentence vector → sensory neurons → FlyWire → readout.
- Compare D vs E vs an MLP vs a linear probe.
- This tells us whether the wiring helps even when an LLM does the reading.

### M6: Biological learning on sentiment (3 days)
- FPB only. Train KC→MBON edges with the fly's dopamine-gated 3-factor rule (Δw = −η · DAN · KC · MBON, where DAN is driven by the label), with no backprop.
- Compare against backprop on the same edges.
- This is the "real fly learning" demo, and it runs in the same PyTorch model.

### M7: Serve on Modal (1 day)
- FastAPI `POST /v1/decisions` implementing a subset of Perplexity's schema: `state` + `questions`, with `type: choice`. Returns `choice` + `probabilities`.
- Wrap it with `@modal.asgi_app()` and `modal deploy` it to get a stable HTTPS URL.
- **CPU, not GPU.** One sentence is about 80 sparse steps over ~2.7M edges, which is fast on CPU, and CPU containers are far cheaper.
- Start at `min_containers=0`: it scales to zero and has a cold start of a few seconds. Set `min_containers=1` for always-on once there's real traffic.
- One app with both tasks: Banking77 routing and FPB sentiment.

### M8 (stretch): TinyStories
- Only if M2/M4 show D > E.
- Next-word prediction on TinyStories with D vs E vs a parameter-matched GRU.
- Expect weeks, not days.

## Repo layout

```
fly/connectome.py   # load FlyWire → sparse W, signs, neuron sets, rewire()
fly/model.py        # FlyRNN (rate model), reservoir variant
fly/baselines.py    # TF-IDF/LR, mean-GloVe/LR, GRU
fly/plasticity.py   # 3-factor dopamine rule (M6)
tasks/banking77.py  # loading, splits, tokenization
tasks/fpb.py
train.py            # single entry point: --task --arm --seed --n-per-class
eval.py             # metrics + temperature scaling
distill.py          # M4
serve.py            # M7
modal_app.py        # Modal entry points (prepare, bench, train, deploy)
data/               # gitignored: local copies of FlyWire, GloVe, cached features
results/            # jsonl per run
```

## Known risks

- **The interface does the work.** Mitigated by freezing the word vectors, U and the output groups, and using identical neuron sets across arms.
- **Long BPTT through 139k neurons.** About 80 steps per Banking77 sentence. Watch for exploding or saturating activity; the tanh + leak + √in-degree normalization is there for this. Fall back to truncated BPTT if needed.
- **Parameter count vs data.** There are millions of edge scalars and only 10k examples. Expect overfitting. Use weight decay toward the initial scalars and early stopping on validation. If needed, try per-cell-type-pair scalars (FlyVis-style, far fewer parameters) as an ablation.
- **FPB is small and noisy.** Treat its comparisons as directional. Banking77 carries the science.
- **2610.10014 is a fresh, unreplicated preprint.** That's why M1 exists.
