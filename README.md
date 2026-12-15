# selfpred: which operations inside a transformer are cheap to predict?

Full design, stages and sources: [DESIGN.md](DESIGN.md).

## Hypothesis

Predicting the next token is expensive, but many of the intermediate results
on the way there may be much easier to predict. If the hard part of
next-token prediction sits in a small fraction of the sublayer computations,
the rest can be replaced by cheap learned predictors with little change to
the output.

This probe measures that on a pretrained model, sublayer by sublayer
(each attention, MLP or MoE block's residual update), on held-out text.

## What it measures

For every sublayer, from its own input (the normed residual stream it
receives), it fits these predictors of its output:

| predictor | what it is | cost vs. a dense sublayer |
|---|---|---|
| `zero` | skip the sublayer | free |
| `mean` | constant average update | free |
| `rank16`, `rank64`, `rank256` | best rank-r linear map (reduced-rank ridge regression) | a few % |
| `full` | full linear map | about d² MACs |

v1.1 adds, at no extra forward passes unless noted:

- **Shared-component diagnostics** (after SADL, arXiv 2611.21596): for every
  sublayer input and output, the fraction of energy that varies across
  tokens (`f`; 1 − f is a component shared by all tokens), effective rank,
  mean pairwise cosine. Written to `diagnostics.json`.
- **Anchored delta predictors** (after Counterfactual World Models, arXiv
  2611.24778): at odd positions, predict only the change from the previous
  token's measured output (`delta_copy`, `delta_rank64`, `delta_full`),
  against the from-scratch `full@odd` under the same odd-position
  substitution. Adds four evaluations per sublayer (about 1.7× sweep time);
  `--no-delta` turns them off.
- **Bytes of weights** a decode step loads per sublayer (MoE: active share),
  reported next to FLOPs.

Then:

1. **sweep**: replace one sublayer at a time, all tokens. Record per-token
   KL(full model ‖ substituted model) of the next-token distribution, NLL
   change, and top-1 agreement.
2. **stack**: for each sublayer, take the cheapest predictor whose single
   substitution costs mean KL ≤ `--budget-kl`. Replace them cumulatively,
   safest per FLOP first, so errors can compound. Result: quality as a
   function of compute replaced.
3. **report**: tables, heatmaps, the stack curve, whether R² of a prediction
   tracks how harmless it is, and a token-level analysis (are the easy
   tokens the same across sublayers, which tokens are routine).

All predictors are closed-form (no gradient training): fitting is a pass to
accumulate XᵀX and XᵀY per sublayer, then a solve.

### Limits of this first pilot

- Predictors read only the current token's sublayer input. They cannot see
  other positions, so an attention layer passes only if its effect is
  predictable without context.
- The model is not fine-tuned to tolerate substitutions. Training with
  substitutions in the loop is the obvious next step and should only
  improve the numbers.
- FLOPs are counted analytically; nothing is timed. Predictors are applied
  to every token. A per-token gate is the next step, and the token-level
  analysis shows how much it could buy.
- MoE blocks are replaced whole (router plus experts). The FLOP count uses
  the active fraction `num_experts_per_tok / num_experts`.

## Running it on a Mac Studio

The code is MLX and loads models with `mlx-lm`, falling back to `mlx-vlm`
for multimodal checkpoints. oMLX itself is a server; this probe needs to
sit inside the forward pass, so it runs as a Python script in an
environment that has the model code oMLX uses.

```bash
cd selfpred
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Qwen4 needs an mlx-lm (or mlx-vlm) version with its architecture.
# If the release lacks it, install from main:
#   pip install -U git+https://github.com/ml-explore/mlx-lm
```

### 1. Preflight (a few minutes)

```bash
python check.py --model mlx-community/Qwen4-35B-A3B-4bit
```

Use whatever checkpoint you have locally (a path works too). It prints:

- one block's structure and which sublayers will be tapped. Qwen4 has
  extra per-layer parts (n-gram/per-layer embeddings, a gated residual
  path). Look at the "not tapped" line. If a compute sublayer is missing,
  add its attribute name with `--sublayers self_attn,mlp,<name>` to both
  scripts.
- three checks: tapping leaves the logits unchanged, recording works,
  substitution changes the output and stays finite. All three should say
  OK before a long run.
- a forward-pass timing, an estimated run duration and memory.

### 2. The run

```bash
python probe.py --model mlx-community/Qwen4-35B-A3B-4bit --out results/qwen4-a3b
```

Defaults: 131k fit tokens (WikiText-103 validation), 4,096 eval tokens
(WikiText-103 test), sequences of 512, batch 4. Progress is saved after
every sublayer. If it stops, rerun with `--resume` and it skips the fit and
the finished sublayers.

Useful options:

- `--layers 0-7` for a quick first pass on a few layers
- `--batch-size 2` if memory is tight. Log-probs over a ~250k vocabulary
  are about 2 GB per batch of 2,048 tokens, and the KL step holds a few of
  those at once.
- `--fit-text` / `--eval-text` to use your own text (code, chat, another
  language). The easy fraction likely depends on the domain.
- `--budget-kl`, `--safe-kl` thresholds (nats)

Memory: model weights (about 32 GB at 4-bit, about 70 GB at 8-bit) plus
fit statistics of 16·(d+1)² bytes per sublayer, processed in groups of at
most ~8 GB, plus the cached baseline log-probs (`--base-cache-gb`).

To set the result against quantization noise, compare one run on the 4-bit
checkpoint with one on 8-bit or BF16 if the machine has the memory.

### 3. The report

```bash
python report.py results/qwen4-a3b --model mlx-community/Qwen4-35B-A3B-4bit
```

This writes `results/qwen4-a3b/report.md` and `figures/`.

## Reading the result

- **Headline**: the percentage of sublayer FLOPs replaced while the stacked
  model stays within mean KL 0.01 / 0.05 and NLL +0.01 / +0.05 nats. That's
  the size of the "routine" share under the crudest possible predictors.
- **KL heatmap**: where in depth the replaceable sublayers sit, and for
  which kind.
- **R² vs KL**: whether an accurate prediction implies a harmless one. If
  the correlation is weak, accuracy is the wrong training target and the
  predictors should be trained on downstream KL.
- **Token level**: if per-token KL is strongly correlated across
  sublayers, some tokens are easy everywhere, and one cheap gate per token
  could route them past many sublayers at once. The examples show which
  tokens are routine.

## Next steps after the pilot

1. Fit predictors on downstream KL instead of output MSE (small MLPs,
   gradient-trained), at matching cost.
2. Per-token gating: train a tiny classifier on the stored per-token KL to
   decide when to substitute, and measure saved FLOPs at fixed quality.
3. Inputs beyond the current token: the previous token's output at the same
   sublayer, or an earlier layer's state (predicting k sublayers ahead).
4. Light fine-tuning of the model with substitutions active.
5. Qwen4 specifics: the expert level inside MoE blocks, and the built-in
   multi-token-prediction head as a reference for how cheap a trained
   self-predictor can be.
