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
- **P-way cross-predictor & stack batching (`--sweep-pack 8`, up to 16–20 on 128 GB+ Mac Studios):** packs `P` predictors of a sublayer (and `P` cumulative stack steps in Phase 3) along the batch axis so 4-bit MoE weights stream `P`× fewer times, `all`-position chunks skip `inner()` completely, `odd` chunks call `inner()` once for all 6 odd modes, and `shared_expert` runs once per chunk.
- **Exact linear-adjoint `w_bar` `BaseCache` (121× smaller RAM, zero `base_p` traffic):** auto-verifies `lm_head` affinity via 2-token `mx.vjp` and caches $\bar{w}_t = W_{\text{lm}}^\top p_t \in \mathbb{R}^d$ (~33 MB vs. 4–8 GB), paired with token-chunked `@mx.compile` `lm_head` + KL (`<= 256 MB` peak logits).
- **Single-pass auto-parity `SuffixRunner` (~2× sweep speedup):** captures all layer inputs + detached masks in 1 baseline pass, verifies exact single-lane and `P=2` packed parity (`< 1e-3`), and skips `layers[0:L]` cleanly (disable with `--no-suffix`).
- **LM-head-free fit + GPU-chunked Gram accumulation (`--fit-gpu-chunk 8`) + GPU polar Procrustes:** skips `lm_head` during Phase 1, accumulates Gram matrices on GPU before CPU `fp64` commit (~8× less host traffic), shares `C_xx`/`C_yy` eigendecompositions with `diagnostics`, and uses compiled GPU Newton-Schulz polar decomposition (with SVD fallback) for full Procrustes.
- **Compiled Stage 2/3 loops:** chunked `@mx.compile` `exact_topk_tail_kl` in `sphere_gate.py` and compiled training loops in `sphere_gate.py` and `experiments/jepa_sphere_cscg.py`.

Useful options:
- `--sweep-pack 16` on 128 GB+ Mac Studios for maximum MoE weight reuse (`--sweep-pack 1` disables packing)
- `--screen-tokens 512` for optional fast progressive screening (prunes clearly bad non-baseline ranks after batch 0; off by default for exact full-table reporting)
- `--layers 0-7` for a quick first pass on a subset of layers
- `--stack-metric bytes|flops` (default `bytes`, requiring positive byte savings)
- `--batch-size 2` if memory is tight (`--fit-flush-taps 4 --fit-gpu-chunk 4` lowers peak fit GPU memory)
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

