# selfpred: which operations inside a transformer are cheap to predict?

Full design, hypotheses, JEPA synthesis, stages, and sources: [DESIGN.md](DESIGN.md).

## Hypothesis

Predicting the next token is expensive, but many of the intermediate results
on the way there may be much easier to predict. If the hard part of
next-token prediction sits in a small fraction of the sublayer computations—in
particular, sparse routed MoE experts that thrash Apple Silicon cache at
batch-1 decode—the rest can be replaced by cheap learned predictors with little
change to the output.

This probe measures that on a pretrained model, sublayer by sublayer
(separating **stateless** MLP / MoE / routed-expert blocks from **stateful**
QSA / softmax attention / Gated DeltaNet blocks), across contrasting domains
(prose and code).

## What Stage 1 measures (v1.2)

For every tapped sublayer, from its own input, it fits closed-form predictors:

| predictor | what it is | cost vs. a dense sublayer |
|---|---|---|
| `zero` | skip the sublayer | free |
| `mean` | constant average update | free |
| `rank16`, `rank64`, `rank256` | centered reduced-rank ridge regression with unconstrained `d_out` bias (`mean` is strictly nested inside every `rank_r`) | a few % |
| `full` | full linear map | about `d²` MACs |

v1.2 additions:

- **Stateful vs. stateless separation:** Every tap is classified as `stateless`,
  `kv_cache` (softmax / QSA attention), or `recurrent` (Gated DeltaNet / linear
  attention). `probe.py` reports both **static-drop** and honest **per-token
  skippable** decode weight bytes, flags `state_preserved=True` on odd-position
  stateful sweeps, and runs **two** cumulative stacks: `stack_all` (static full
  drop) and `stack_stateless` (honest per-token-skippable baseline).
- **Routed-only MoE probing (`--moe-routed-only`):** Separates sparse routed
  experts from always-active `shared_expert` weights in both substitution and
  byte/FLOP accounting.
- **Pre-norm residual diagnostics + frozen per-channel RMS:** Passively captures
  each block's pre-norm input residual stream (handling both single-stream and
  multi-stream HyperConnections), reporting raw and base-RMS-normalized `f`,
  `erank`, SVD-free Participation Ratio (`pr`), and SADL excitation (`f_exc`),
  and saving `channel_rms.npz` for Stage 3.
- **Counterfactual Residual Reuse (`cf_*@odd`) & anchored delta (`delta_*@odd`):**
  At odd positions, compares from-scratch `full@odd` against true Counterfactual
  World Models residual reuse $\hat{y}_t = \mu(x_t) + (y_{t-1} - \mu(x_{t-1}))$
  (arXiv:2611.24778 Eq. 6, zero extra fit cost) and difference-fitted
  `delta_*@odd`.
- **Apple Silicon / MLX profiling microbenchmark (`bench.py`):** Measures real
  batch-1 decode tok/s, isolated component decode breakdown, per-layer
  `mx.eval().item()` CPU-GPU sync overhead, and cold-cache dynamic top-$k$ MoE
  latency vs. a rank-64 bypass MLP.
- **Dense control + contrasting domains:** Built-in `--dataset wikitext|code`
  presets (plus `--fit-text`/`--eval-text`), designed to run on both
  Qwen4-35B-A3B and a dense control (e.g., Qwen3-0.6B at 4-bit and BF16).

## Running it on a Mac Studio

The code uses MLX and loads models via `mlx-lm`, falling back to `mlx-vlm` for
multimodal checkpoints (like Qwen4-35B-A3B).

```bash
cd selfpred
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Qwen4 needs an mlx-lm / mlx-vlm version with its architecture:
#   pip install -U git+https://github.com/ml-explore/mlx-lm
```

### 1. Preflight (a few minutes)

```bash
python check.py --model mlx-community/Qwen4-35B-A3B-4bit --moe-routed-only
```

Prints 2-level block children (including MoE internals, QSA/DeltaNet hybrid
layout, Gated Residual / HyperConnections, Layer-2 Engram n-gram table, and
MTP detection), classifies `stateless` vs. `stateful`, verifies bit-exact
tapping, recording, substitution, and pre-norm capture, and reports static vs.
per-token skippable weight bytes.

### 2. Apple Silicon / MLX Decode & Sync Microbenchmark (a few minutes)

```bash
python bench.py --model mlx-community/Qwen4-35B-A3B-4bit --out results/qwen4-bench.json
```

Measures (A) pipelined batch-1 decode speed, (B) isolated component time
breakdown (routed MoE vs. shared expert vs. Gated DeltaNet vs. QSA vs. LM head),
(C) per-layer `mx.eval().item()` sync slowdown, (D) cold-cache dynamic
top-$k$ MoE latency vs. a rank-64 MLP bypass, and (E) batched-verify scaling
($k = 1, 2, 4, 8$ tokens/step against a live cache) for self-speculation / MTP.

### 3. Stage 1 Probe (Prose, Code, and Dense Control)

```bash
# Qwen4-35B-A3B routed-only MoE + stateful separation (WikiText-103 prose)
python probe.py --model mlx-community/Qwen4-35B-A3B-4bit --moe-routed-only \
    --dataset wikitext --out results/qwen4-wikitext

# Contrasting domain: Python code
python probe.py --model mlx-community/Qwen4-35B-A3B-4bit --moe-routed-only \
    --dataset code --out results/qwen4-code

# Dense control (4-bit vs. BF16 to isolate MoE/Engram/quantization effects)
python probe.py --model mlx-community/Qwen3-0.6B-4bit --dataset wikitext --out results/qwen3-0.6b-4bit
python probe.py --model mlx-community/Qwen3-0.6B-bf16 --dataset wikitext --out results/qwen3-0.6b-bf16
```

Progress is saved atomically after every sublayer; rerun with `--resume` to
continue after an interruption or after adding ranks/modes.

**Apple Silicon / Metal fast paths (enabled automatically):**
- **LM-head-free Phase 1 fit:** calls the inner backbone (`tm.model(x)`) directly during statistics gathering, skipping the vocab projection on every fit batch.
- **Fused `@mx.compile` stats + batched GPU flushes (`--fit-flush-taps 8`):** zero augmented-matrix allocations, cutting Metal syncs per fit batch by ~8×.
- **Zero-`log_softmax` `@mx.compile` KL + compact `BaseCache`:** computes exact $\mathrm{KL}(P \| Q) = \sum p \log p + (\sum p)\,\mathrm{lse}(z) - \sum p z$ directly from raw logits (no vocab-sized `log_softmax`/`exp` buffers), auto-downgrading `BaseCache` from `fp32` to `bf16` (2× capacity) before recomputing.
- **Auto-parity-verified `SuffixRunner` (~2× sweep speedup):** caches detached layer-entry hidden states + masks for layer $L$ once, verifies `< 1e-3` max logit parity against the full model, and skips layers `0..L-1` across all ~18 predictors of layer $L$ (disable with `--no-suffix`).
- **Double-buffered `mx.async_eval` + zero-overhead `Tap` pass-through:** overlaps graph construction with Metal execution and avoids redundant `shared_expert` evaluation on untouched layers.

Useful options:
- `--layers 0-7` for a quick first pass on a subset of layers
- `--stack-metric bytes|flops` (default `bytes`, requiring positive byte savings)
- `--batch-size 2` if memory is tight (`--fit-flush-taps 4` lowers peak fit GPU memory)
- `--fit-text` / `--eval-text` for custom corpora (including cross-domain eval)
- `--no-delta` / `--no-cf` / `--no-plato-ab` / `--no-suffix` to toggle sweeps or suffix acceleration

### 4. Generate Report

```bash
python report.py results/qwen4-wikitext --model mlx-community/Qwen4-35B-A3B-4bit
```

Writes `results/qwen4-wikitext/report.md` and `figures/` with separate
stateless vs. stateful headlines and stack curves, matched-cost Plato's Key
A/B attribution (scale shrinkage & orthogonal geometry stratified by R²),
pre-norm raw vs. base-RMS-normalized profiles, R²-vs-KL scatter, token-level
overlap, and Counterfactual Residual Reuse vs. anchored delta tables.

### 5. Stage 2/3 MLX Primitives & JEPA + Sphere-CSCG Prototypes

```bash
# Stage 3 latent-credit spherical gate revival & entropic consolidation A/B
python sphere_gate.py --init-cold 1e-6 --steps 300

# Unified JEPA + Sphere-CSCG A/B under strong perceptual aliasing
python experiments/jepa_sphere_cscg.py --updates 450 --consol 150

# Synthetic end-to-end verification suites (run on CPU or Apple Silicon)
python tests/test_stage1.py
python tests/test_sphere_and_jepa.py
```

