# selfpred: design

A transformer that predicts its own computation, so that routine computation
can be skipped without changing what the model outputs.

Status (2026-12-15): Stage 1 code exists (`probe.py`, `check.py`,
`report.py`), including the v1.1 items of 5.2. It has been tested end to
end on a tiny random model (mechanics and statistics checked against
direct computation) and has not yet been run on a real model. Everything below
Stage 1 is design. Numbers quoted from papers are the papers' own and have
not been reproduced here. Revision of 2026-12-15: LeWorldModel read in full
(Section 4.3); a survey of 2026 training-speed papers added (Section 4.4).

---

## 1. Goal and hypotheses

**Goal.** Reduce the compute (and on a Mac, the memory traffic) of a
pretrained LLM per generated token, at a fixed, measured loss in output
quality, by replacing sublayer computations with cheap learned predictions
wherever those predictions are good enough for the final output.

**Hypotheses**, tested in order:

- **H1 (routine share).** A substantial fraction of sublayer computations in
  a pretrained LLM can be replaced by much cheaper predictors with little
  change to the next-token distribution. The difficulty of next-token
  prediction is concentrated in a minority of (sublayer, token) pairs.
- **H2 (learnable routing).** Which (sublayer, token) pairs are routine can
  be predicted cheaply, before computing them, well enough to save compute
  at fixed quality.
- **H3 (trainable self-prediction).** Fine-tuning the model with an
  objective that rewards predictable computation increases the routine
  share further, without the model degrading its own representations to
  get there.

Logical limit on H1: if every intermediate result were cheap to predict
accurately, chaining the predictions would give a cheap accurate next-token
predictor. Next-token prediction is not cheap, so the hard part must live
somewhere. H1 is a claim about how concentrated it is, not that it vanishes.

## 2. Definitions

- **Sublayer.** One attention block, MLP block, or MoE block inside a
  transformer layer. Its **input** is the normalized residual stream it
  receives; its **output** (the update) is what it adds back to the
  residual stream.
- **Predictor.** A function from information available at that point
  (the sublayer input, the previous token's actual output at the same
  sublayer, an earlier layer's state) to an estimate of the sublayer
  output.
- **Substitution.** Running the model with a sublayer's output replaced by
  its predictor's output, for some or all tokens.
- **Quality cost.** Measured against the unmodified model on held-out text:
  per-token KL(full ‖ substituted) of the next-token distribution (nats),
  change in mean negative log-likelihood of the true next token, and top-1
  agreement. KL is the primary metric; NLL change and top-1 are
  cross-checks.
- **Unaffected token.** A token whose KL under a substitution is below
  `safe_kl` (default 0.01 nats).
- **Compute cost.** Counted two ways:
  - FLOPs per token (analytic: 2 × active weight parameters, plus attention
    score cost). Used in Stages 1 and 2.
  - Bytes of weights loaded per generated token and measured wall-clock
    time. Single-stream decoding on Apple silicon is limited by memory
    bandwidth, so skipping a sublayer for a token saves time only if its
    weights are not loaded. Used from Stage 2 on.
- **Routine share.** The fraction of sublayer FLOPs (later: bytes, time)
  replaced while the stacked model stays within a quality budget
  (reported at mean KL ≤ 0.01 and ≤ 0.05, ΔNLL ≤ 0.01 and ≤ 0.05).
- **Shared-component fraction** (from SADL). For a set of vectors U
  (one row per token), `f = tr(Σ_U) / (d · e_U)`, where Σ_U is the centered
  covariance and e_U the mean uncentered energy per coordinate. f is the
  fraction of energy that varies across tokens; 1 − f is the share held by a
  component common to all of them. Low f means most of the signal is a
  constant.
- **Effective rank.** exp of the entropy of the normalized covariance
  eigenvalues (Roy and Vetterli, 2007, as used in SADL and INTACT).

## 3. Target model and setup

- **Model:** Qwen4-35B-A3B, mixture-of-experts. Released 2026-12-04. About
  35B main parameters, roughly 3–3.8B active per token, plus about 20B of
  per-layer n-gram embedding parameters and about 2B multi-token-prediction
  parameters, per secondary coverage
  ([letsdatascience](https://letsdatascience.com/news/alibaba-qwen-releases-open-weight-qwen4-35b-a3b-under-apache-dfa38350),
  [aiweekly](https://aiweekly.co/alerts/welcome-qwen-4-cutting-edge-intelligence-on-device)).
  The block layout (an attention variant called QSA, a gated residual path,
  per-layer embeddings) has not been inspected; `check.py` prints it.
- **Hardware:** Will's Mac Studio. MLX, through
  [mlx-lm](https://github.com/ml-explore/mlx-lm) or mlx-vlm. The 4-bit
  checkpoint is about 32 GB. oMLX serves models but the probe must hook the
  forward pass, so it runs as a Python script.
- **Fallback model:** a small dense model (for example Qwen3-0.6B) for
  debugging, if Qwen4's architecture is not yet supported by mlx-lm.
- **Data:** WikiText-103 validation for fitting, test for evaluation, by
  default. Other domains (code, chat, another language) via
  `--fit-text` / `--eval-text`, since the routine share likely depends on
  domain.
- **Quantization caveat:** the baseline is the quantized model. To separate
  the effect from quantization noise, repeat one run at 8-bit or BF16 if
  memory allows.

## 4. Prior work this builds on

### 4.1 LLM inference efficiency (the direct neighbours)

| Work | What it shows | Relation to this project |
|---|---|---|
| Deja Vu ([arXiv 2310.17157](https://arxiv.org/abs/2310.17157)) | Which MLP neurons and attention heads matter for a token can be predicted by small predictors, then only those are computed | Predicts *which* parts to compute; we also predict *values* |
| PowerInfer ([arXiv 2312.12456](https://arxiv.org/abs/2312.12456)) | Exploits predictable activation sparsity for consumer-hardware inference | Same family as Deja Vu |
| CALM ([arXiv 2207.07061](https://arxiv.org/abs/2207.07061)) | Early exit per token with calibrated confidence | Per-token skipping with a quality guarantee; model for our gate |
| LayerSkip ([arXiv 2404.16710](https://arxiv.org/abs/2404.16710)) | Training for early exit plus self-speculative verification | Closest existing version of Stage 3 |
| Mixture-of-Depths ([arXiv 2404.02258](https://arxiv.org/abs/2404.02258)) | A router decides per token whether a block runs | Learned skipping, trained from scratch |
| Speculative decoding ([arXiv 2211.17192](https://arxiv.org/abs/2211.17192), [arXiv 2302.01318](https://arxiv.org/abs/2302.01318)) | A cheap model proposes, the big model verifies in one pass, output distribution unchanged | Propose-then-verify, at the token level |
| EAGLE ([arXiv 2401.15077](https://arxiv.org/abs/2401.15077)), Medusa ([arXiv 2401.10774](https://arxiv.org/abs/2401.10774)) | Small heads predict the model's future features or tokens, verified by the model | Self-prediction of the model's own states, verified |
| Logit lens ([LessWrong, 2020](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)), Tuned lens ([arXiv 2303.08112](https://arxiv.org/abs/2303.08112)) | Late-layer states are often roughly linear in earlier ones | Evidence for H1; motivates linear predictors |
| Massive activations ([arXiv 2402.17762](https://arxiv.org/abs/2402.17762)), attention sinks ([arXiv 2309.17453](https://arxiv.org/abs/2309.17453)), anisotropy ([arXiv 1909.00512](https://arxiv.org/abs/1909.00512)) | LLM hidden states carry a few huge, nearly constant dimensions and are highly similar across tokens | The LLM version of SADL's shared component (Section 4.2) |
| Distillation ([arXiv 1503.02531](https://arxiv.org/abs/1503.02531)) | Train a cheap model on the expensive model's output distribution | The training loss for Stage 2 predictors |

What this project adds: a per-(sublayer, token) map of value
predictability against output harm, in a current MoE model, followed by
predictors trained on output harm rather than reconstruction, and a
self-prediction fine-tune guarded against representation collapse.

### 4.2 JEPA world models, and what transfers

JEPA ("joint-embedding predictive architecture") models learn by predicting
their own latent states. That is the same structure as a model predicting
its own computation, so their 2026 results carry over directly.

| Paper | Finding | Transfer to this project |
|---|---|---|
| **INTACT** ([arXiv 2607.26056](https://arxiv.org/abs/2607.26056), [code](https://github.com/zju3dv/INTACT-JEPA)) | Training the world model to answer the deployment question (goal → action) replaces search: 95.61% success with no search vs. CEM over 9,000 candidates; ~1/300 planner latency. The model with the *lowest* forward-consistency error had the *lowest* success (Appendix G); forcing latents onto straight paths cut success from 83% to 18% (Appendix I) | **Train predictors on next-token KL, not on reconstruction.** Predictable and useful are separate properties. Also: GC-IDM ([arXiv 2605.08732](https://arxiv.org/abs/2605.08732)) reached 96.00% with direct decoding before INTACT, so direct readout itself is not new |
| INTACT "Guarded A" (same paper) | Direct answer plus a 384-candidate local check around it: 96.58% | **Propose, then verify cheaply.** Stage 2 fallback design |
| **SADL** ([arXiv 2611.21596](https://arxiv.org/abs/2611.21596), [code](https://github.com/zju3dv/SADL)) | The encoder's representation is dominated by a component shared across inputs from initialization (sample variation is ~0.01% of energy at init, 3–5% after one epoch). A batch-norm projector hides it from every downstream loss. One-sided "supply" penalty on the encoder, active only when its variation falls short of what the output needs, cuts collapse from 5/10 seeds to 0/10. Its intro: "suppressing distinctions between samples can also make targets easier to predict" | **(a)** Diagnostic: measure f and effective rank of every sublayer input/output (Stage 1). **(b)** Guard: in Stage 3, a model rewarded for predictable computation can cheat by erasing distinctions; a SADL-style one-sided penalty prevents it |
| **Counterfactual World Models** ([arXiv 2611.24778](https://arxiv.org/abs/2611.24778)) | Predict the difference from an observed outcome instead of the outcome: counterfactual R² from 38–46% to 86–96%, with a proof that factual-only models can't do it alone | **Anchor to a measured value.** Predictor input: the previous token's actual output at the same sublayer, predicting only the change |
| **Short Hops, Long Plans** ([arXiv 2612.11606](https://arxiv.org/abs/2612.11606)) | Success falls from 92% to 17% as the goal moves from 25 to 75 steps; the planner exploits prediction errors at long horizons; short hops between waypoints recover 63% | **Errors compound with distance.** Predicting k sublayers ahead must be measured as a function of k; stacking must be tested, not assumed |
| **H-JEPA** ([arXiv 2610.06805](https://arxiv.org/abs/2610.06805)) | A hierarchy where higher levels predict farther ahead and drop fast, unpredictable detail: AntMaze 18% → 73% with less planner compute | Coarse predictors for the predictable part, full computation for the rest; supports multi-depth predictors in Stage 3 |
| **LeWorldModel** ([arXiv 2603.19312](https://arxiv.org/abs/2603.19312)) | Two-term JEPA (next-embedding MSE + SIGReg Gaussian regularizer, one effective weight λ), 15M parameters, trained on one GPU in hours. Details in 4.3 | Base model of INTACT and SADL; its "stable" claim (3 seeds) was later qualified by SADL (collapse in 5/10 seeds) |
| **LeVJEPA** ([arXiv 2608.27395](https://arxiv.org/abs/2608.27395)) | Random token dropping cuts video pretraining compute 5.6–20.8× and improves accuracy | Measured evidence of large redundancy in transformer inputs; input-side analogue of H1 |
| LeJEPA / SIGReg ([arXiv 2511.08544](https://arxiv.org/abs/2511.08544)) | Isotropic-Gaussian regularizer on embeddings | The regularizer SADL shows is insufficient on its own |
| Seq-VCR ([arXiv 2411.02344](https://arxiv.org/abs/2411.02344)) | Variance-covariance regularization on intermediate transformer representations | Alternative to the SADL guard for Stage 3 |
| MCR² ([arXiv 2006.08558](https://arxiv.org/abs/2006.08558)) | Coding-rate (log-determinant) objective for diverse representations | Basis of SADL's excitation score |

Not transferred: the claim that LLMs are the wrong path. None of these
papers compares against an LLM, and all control results are simulated or
offline. This project uses the JEPA results only for their mechanisms.

### 4.3 LeWorldModel, full paper: what it confirms and what it changes

LeWM (Maes, Le Lidec, Scieur, LeCun, Balestriero) is a 5M-parameter ViT-Tiny
encoder plus a 10M-parameter transformer predictor, trained jointly from
pixels on offline trajectories with `L = MSE(ẑ_{t+1}, z_{t+1}) + λ·SIGReg(Z)`.
SIGReg projects embeddings onto M random directions and applies a
univariate normality test (Epps–Pulley) to each, pushing the embedding
distribution toward an isotropic Gaussian. Evaluated on four simulated
control tasks (Two-Room, Reacher, Push-T, OGBench-Cube).

Findings that bear on this project, with the transfer:

| LeWM finding | Where in the paper | Consequence here |
|---|---|---|
| Adding a reconstruction loss slightly *lowers* planning success | Appendix G, Table 7 | Same lesson as INTACT from a different group: train on the deployment target. Supports KL, not output MSE, as the Stage 2 loss (6.1) |
| Predictor size: ViT-S best; ViT-T worse; ViT-B no gain and slightly worse | Table 6 | Predictor capacity saturates early. Stage 2 sweeps predictor width and expects a knee (6.1) |
| Predictor dropout 0.1 clearly best; 0 and higher values worse | Table 9 | Use dropout around 0.1 in Stage 2 predictors (6.1) |
| Embedding dimension: performance drops below ~184 dims, flat above | Figure 15 | Expect a rank threshold, not smooth gains. Stage 1's rank sweep (16, 64, 256) should locate it per sublayer |
| A batch-norm projector after the encoder is *required*, because the encoder's final LayerNorm stops SIGReg from being optimized | Section 3, model architecture | LLM sublayer inputs are RMS-normalized. Any distribution penalty in Stage 3 must read the pre-norm residual stream. SADL adds that the same batch-norm projector hides the shared component from every loss, so the guard must not sit behind one either (7.2) |
| SIGReg's isotropic-Gaussian target hurts on the low-intrinsic-dimension task (Two-Room), where LeWM loses to both baselines | Section 4, Figure 6; Limitations | LLM residual streams are strongly anisotropic by nature (massive activations, high cross-token cosine). A fixed isotropic target is the wrong reference. Confirms the design choice of using the base model's own statistics as the reference (7.2) |
| Latent trajectories straighten over training without any term asking for it; LeWM is straighter than PLDM, which has an explicit smoothness term | Appendix, Figure 17 | Emergent straightness went with good results here, while INTACT found that *forcing* straightness cut success from 83% to 18%. Measure straightness, never regularize toward it (5.3, 7.3) |
| Surprise (prediction error) spikes on physically impossible events (teleport), significant at p < 0.01; weaker for visual changes (color) | Section 5, Figure 8 | A predictor's own error is a cheap signal of "this step is not routine". Use the previous token's measured predictor error as a gate input (6.2) |
| Planning is 48× faster than DINO-WM mostly because the latent uses ~200× fewer tokens | Figure 3 | The speedup came from shrinking what is computed, not from a cleverer predictor. Here, savings come only from skipping weight loads (Section 2); predictor tricks without skipped loads save nothing |
| Autoregressive rollouts accumulate error; LeWM plans only 5 steps ahead and replans (MPC) | Section 3, planning; Limitations | Same as Short Hops. Keep predicted spans short and verify (6.3, 7.1) |
| One effective hyperparameter (λ), robust over [0.01, 0.2], tuned by bisection; λ = 0.5 breaks it | Figure 16 | Stage 3 keeps a single guard weight and tunes it on a log grid |

**Verdict on direction.** Nothing in the full LeWM paper argues against
this design; five points support choices already made (KL over
reconstruction, short spans plus verification, base-referenced guard
instead of an isotropic prior, small predictors, savings must come from
skipped work). Three details are new and are added below: predictor dropout
and a width sweep, the pre-norm placement of the Stage 3 guard, and
straightness and surprise as measured signals. The limits of this evidence:
LeWM is a 15M-parameter vision model on four simulated tasks with three
seeds, and every transfer above is by analogy.

### 4.4 2026 training-speed papers: what applies on a Mac

A survey of 2026 arXiv papers claiming large pretraining or training
speedups (abstracts read by a survey agent, not by me in full). Most target
datacenter pretraining: FP4 training (NVFP4, [arXiv 2509.25149](https://arxiv.org/abs/2509.25149);
Full-Stack FP4, [arXiv 2607.04422](https://arxiv.org/abs/2607.04422)),
token superposition ([arXiv 2605.06546](https://arxiv.org/abs/2605.06546), up to 2.5×),
Mixture-of-Loops ([arXiv 2611.34923](https://arxiv.org/abs/2611.34923)),
expert-threshold routing ([arXiv 2603.11535](https://arxiv.org/abs/2603.11535)),
Muon variants ([arXiv 2601.14603](https://arxiv.org/abs/2601.14603)). None
of these applies here: Stages 2 and 3 train small predictors and LoRA
adapters on a frozen or nearly frozen model, on Apple silicon, without FP4
training kernels.

What does apply:

- **Optimizer: AdamW.** "Do Pretraining Optimizer Gains Transfer to KL
  Distillation?" ([arXiv 2611.19419](https://arxiv.org/abs/2611.19419))
  found matrix optimizers' pretraining gains do not carry over to
  short-horizon KL distillation, where AdamW reached the lowest KL; "Pretraining
  Data Scale Reverses the Muon-AdamW Fine-Tuning Gap"
  ([arXiv 2611.03633](https://arxiv.org/abs/2611.03633)) points the same way for
  fine-tuning. Stage 2 is short-horizon KL distillation, so AdamW is the
  default.
- **Cache the teacher.** The largest available speedup is not an
  optimizer: precompute and store the 35B model's sublayer inputs and
  top-k logits once, so predictor training never reruns the full model
  for its targets (6.1).
- **Related ideas, not speedups for this project:** NCP-ArchPreview
  ([arXiv 2609.10715](https://arxiv.org/abs/2609.10715), a language model
  predicting latent "concepts", about 1.2× at matched compute), LIFT
  ([arXiv 2609.38149](https://arxiv.org/abs/2609.38149), feeding deep
  representations back to shallow layers with teacher supervision), and LET
  ([arXiv 2602.05393](https://arxiv.org/abs/2602.05393), training early layers
  on a larger model's late-layer states, up to 1.6×). All three train modules
  on another model's hidden states, which is what Stage 2 does; they are
  prior art to cite, not methods to adopt.

## 5. Stage 1: map the routine share (inference only, no training)

**Question:** which (sublayer, token) computations in Qwen4 can be
replaced by cheap predictors, and at what cost to the output? (H1)

### 5.1 Already built (`probe.py`, `check.py`, `report.py`)

1. **Taps.** Wrap every attention / linear-attention / MLP / MoE sublayer.
   Each tap can pass through, record (input, output), or substitute its
   output. `check.py` verifies that tapping leaves logits unchanged.
2. **Fit.** On fit text, accumulate sufficient statistics per sublayer
   (XᵀX, XᵀY, Σy, Σ‖y‖²) on the GPU in float32, summed in float64. Fit, in
   closed form:
   - `zero` (skip), `mean` (constant update),
   - reduced-rank linear maps at rank 16, 64, 256 (ridge regression in
     per-dimension RMS-standardized coordinates, then projection onto the
     top-r directions of the fitted outputs: reduced-rank regression,
     Izenman 1975),
   - `full` linear map.
3. **Sweep.** On held-out text, substitute one sublayer at a time with each
   predictor, for all tokens. Record per-token KL, NLL change, top-1
   agreement. Per-token KL for every (sublayer, predictor) is saved for
   Stage 2.
4. **Stack.** Per sublayer, take the cheapest predictor whose
   single-substitution mean KL ≤ `budget_kl`. Add them cumulatively, lowest
   KL per FLOP saved first, and record quality vs. share of FLOPs replaced.
5. **Report.** Headline routine share at four quality budgets; KL heatmap
   by layer and predictor; R² of the prediction vs. KL of the substitution
   (the INTACT question: does accurate mean harmless?); per-token analysis
   (are the easy tokens the same across sublayers?) with decoded examples.

### 5.2 v1.1 additions (implemented)

1. **Shared-component diagnostic (SADL).** For every sublayer input and
   output: f, effective rank, mean pairwise cosine across tokens, and the
   norm of the mean vector. Computed from the statistics already
   accumulated, at no extra forward passes. Reported per layer, next to
   the KL results. It explains where the `mean` predictor succeeds and
   gives Stage 3 its reference values.
2. **Anchored delta predictor (Counterfactual World Models).** Predict
   token t's sublayer output as token t−1's *actual* output at the same
   sublayer plus a linear correction from token t's input:
   `ŷ_t = y_{t−1} + W [x_t − x_{t−1}; 1]`. Fitted in closed form like the
   others. Substitution keeps the t−1 output real (only token t is
   replaced), so this is evaluated on alternating tokens. It tests
   whether anchoring to a measured neighbour beats predicting from scratch.
3. **Bytes accounting.** Record per sublayer the bytes of weights a decode
   step would load (for MoE: only the active experts). Reported next to
   FLOPs.

### 5.3 v1.2 candidates (not implemented)

1. **Token-to-token straightness (from LeWM).** Per sublayer output, the
   mean cosine between consecutive deltas `v_t = y_{t+1} − y_t` and
   `v_{t+1}`. High straightness predicts that the anchored delta predictor
   works. Needs one extra accumulator per sublayer.
2. **Surprise vs. harm (from LeWM).** Per token, the predictor's error at
   token t−1 against the substitution KL at token t. If correlated, the
   previous token's error is a free gate input for Stage 2.

### 5.4 Outputs and decision gate

Output: `report.md` with the routine-share table, heatmaps, R²-vs-KL
correlation, shared-component profile, and token-level overlap.

**Gate to Stage 2:** at mean KL ≤ 0.05, stacked substitutions replace at
least ~20% of sublayer FLOPs, **or** per-token analysis shows that a large
share of tokens are unaffected for many sublayers (which a gate can exploit
even when full-sequence substitution fails). If neither holds, H1 fails for
crude predictors and Stage 2 starts only if the R²-vs-KL analysis suggests
that KL-trained predictors would change the picture.

## 6. Stage 2: trained predictors, a per-token gate, cheap verification

**Question:** with predictors trained on the right target and a gate that
decides per token, how much real time is saved at fixed quality? (H2)

### 6.1 Predictors

- **Architecture.** Small MLPs (one hidden layer, width chosen so cost is
  ≤ 10% of the sublayer replaced), one per targeted sublayer. Initialized
  from the Stage 1 closed-form fit. Width swept over at least three sizes,
  expecting a knee (LeWM, Table 6). Dropout about 0.1 (LeWM, Table 9).
- **Inputs**, tested as variants: current sublayer input; previous token's
  actual output (anchored delta); the residual stream k sublayers earlier
  (predicting k ahead, with quality measured as a function of k, per Short
  Hops).
- **Training target (INTACT).** KL between the full model's next-token
  distribution and the substituted model's, with the substitution active
  in the forward pass, so the predictor learns what matters to the output.
  Output-matching MSE is kept only as an auxiliary term if it helps
  optimization (LeWM found reconstruction slightly harmful). Base model
  frozen. Optimizer AdamW (Section 4.4).
- **Data.** A few million tokens of mixed-domain text; held-out evaluation
  as in Stage 1.
- **Teacher cache.** Store sublayer inputs and the full model's top-k
  logits (for example k = 64, plus the tail mass) to disk once. With the
  substitution active, the forward pass from the substituted sublayer
  onward must still run, but the full-model target does not.

### 6.2 Gate

- **Per (sublayer, token) classifier** that predicts whether substitution
  will leave the token unaffected. Inputs: the sublayer input and cheap
  statistics (input norm, predictor confidence, previous token's gate
  decision, and the previous token's measured predictor error, the LeWM
  "surprise" signal). Labels: the per-token KL saved in Stage 1 and recomputed with
  Stage 2 predictors.
- **Calibration** (CALM). Choose the threshold on held-out data so that a
  target quality budget holds, and report the budget actually achieved.

### 6.3 Verification (INTACT Guarded A, speculative decoding)

Two variants, both measured:

1. **Exact.** Run the substituted model to propose several tokens, then the
   full model verifies them in one pass (self-speculative decoding, as in
   LayerSkip). Output distribution identical to the full model; savings
   come only from accepted proposals.
2. **Approximate.** Accept the gated model's output directly, with a cheap
   check (for example, predicted-entropy spike) that triggers full
   computation for that token.

### 6.4 Measurement and gate

- Quality: KL, NLL change, top-1 on held-out text; a small downstream
  benchmark (for example a few hundred questions from a standard QA set)
  to catch failures KL averages hide.
- Cost: FLOPs, bytes loaded per token, and **wall-clock decode speed on the
  Mac** with an MLX implementation that really skips the weight loads.
- **Gate to Stage 3:** KL-trained predictors clearly beat the closed-form
  ones, and the gated model shows a measurable wall-clock gain at
  KL ≤ 0.05. If wall-clock gains do not appear despite FLOP savings, stop
  and diagnose the implementation before training anything larger.

## 7. Stage 3: the self-predicting transformer

**Question:** can the model itself be fine-tuned to make more of its own
computation predictable, without degrading? (H3)

### 7.1 Architecture

- LoRA adapters on the base model ([arXiv 2106.09685](https://arxiv.org/abs/2106.09685)),
  so the change is small and reversible.
- The Stage 2 predictors and gate, now trained jointly with the adapters.
- Optional multi-depth predictors (H-JEPA): heads that predict the
  residual stream 1, 2 and 4 sublayers ahead, so a gated token can skip a
  span instead of one sublayer.

### 7.2 Losses

- **Language modeling** on the original data distribution, so the model
  keeps its abilities.
- **Self-prediction:** the KL between full and gated model outputs (the
  Stage 2 target), now also backpropagated into the model, which rewards
  the model for making its own computation easier to predict.
- **Supply guard (SADL, adapted).** The risk: the cheapest way for the
  model to make its computation predictable is to erase distinctions
  between tokens, which collapses its representations. LLM residual
  streams already start with a large shared component (massive activations,
  high cross-token cosine), the same starting condition SADL found in JEPA
  encoders. Adaptation:
  - *Demand:* the base model's own values of f and effective rank per
    layer, measured in Stage 1 (a fixed, natural reference, which replaces
    SADL's adaptive demand).
  - *Supply:* the same statistics of the fine-tuned model's residual
    stream, over the tokens in each batch.
  - *Penalty:* one-sided, `[log((q + ε)/(k + ε))]₊²` per layer, active only
    when the fine-tuned model's variation falls below the base model's.
    No effect while the model keeps its diversity.
  - *Placement:* on the pre-norm residual stream. LeWM needed a batch-norm
    projector because LayerNorm blocked its regularizer, and SADL showed
    such a projector hides the shared component; normalized activations
    would hide exactly what the guard must see.
  - *Not an isotropic-Gaussian target* (SIGReg). LeWM's own results show
    it fails when the data's intrinsic dimension is low, and LLM residual
    streams are anisotropic by construction.
  - *One weight*, tuned on a log grid (LeWM's single-λ practice).
  - Alternative to compare: Seq-VCR variance-covariance regularization.

### 7.3 Monitoring and success criteria

- Track per layer, during training: f, effective rank, mean cosine,
  token-to-token straightness, routine share, KL to the base model,
  downstream benchmark. Straightness is watched, not optimized: INTACT
  found forcing it harmful, LeWM found it emerging alongside good results.
- **Collapse alarm:** effective rank or f falling below the base model's
  values, or a rising routine share with a rising downstream error.
- **Success:** at the same quality budget, a higher routine share and
  wall-clock gain than Stage 2's frozen-model result, with representation
  statistics at or above the base model's. Ablation: the same run without
  the supply guard, to show whether the guard is needed.

## 8. Risks and how each shows up

| Risk | Where it shows | Response |
|---|---|---|
| Qwen4 not loadable in mlx-lm / unknown block layout | `check.py` fails or lists untapped parts | Install mlx-lm from main, use `--sublayers`, or run Stage 1 on a smaller model first |
| Routine share is small for crude predictors | Stage 1 headline | Look at the token-level analysis before concluding; proceed to Stage 2 only if R²-vs-KL suggests KL training helps |
| Accurate predictions are harmful (and vice versa) | Weak R²-vs-KL correlation | Expected (INTACT); confirms KL as the Stage 2 target |
| Errors compound when stacking | Stack curve worse than the sum of single KLs | Train with substitutions active; limit span length; verification |
| FLOP savings without time savings | Stage 2 wall-clock | Weights still loaded, or gate overhead too high; fix the kernel path before Stage 3 |
| Quantization noise mistaken for routine computation | 4-bit vs 8-bit/BF16 runs disagree | Report both |
| Model cheats in Stage 3 by erasing distinctions | f and effective rank fall | Supply guard; ablate it to measure |
| Gains specific to WikiText | Domain runs disagree | Report per domain |
| Guard uses the wrong reference distribution | Representation statistics drift away from the base model in either direction | Base-model reference, pre-norm placement (7.2); never an isotropic target |
| Predictor training dominated by rerunning the 35B model | Stage 2 time per epoch | Teacher cache (6.1) |

## 9. Open decisions

1. Whether to add the v1.2 candidates (5.3) before the first Mac run. They
   are cheap but not needed to pass the Stage 1 gate.
2. Which text domains matter most (prose, code, chat, French).
3. Whether wall-clock speed on the Mac is the target, or FLOPs/research
   result is enough (this decides how much engineering goes into Stage 2).
4. Whether Stage 3 is in scope, or the project ends at Stage 2.

## 10. Sources

Papers read in full for this design: INTACT, SADL, LeWorldModel. Abstracts
read: LeVJEPA, H-JEPA, Counterfactual World Models, Short Hops. Section 4.4
papers: abstracts read by a survey agent. The LLM-efficiency works in 4.1 are
cited from prior knowledge and were not re-read for this document.

- INTACT: https://arxiv.org/abs/2607.26056, code https://github.com/zju3dv/INTACT-JEPA
- SADL: https://arxiv.org/abs/2611.21596, code https://github.com/zju3dv/SADL
- LeWorldModel: https://arxiv.org/abs/2603.19312
- LeVJEPA: https://arxiv.org/abs/2608.27395
- H-JEPA: https://arxiv.org/abs/2610.06805
- Counterfactual World Models: https://arxiv.org/abs/2611.24778
- Short Hops, Long Plans: https://arxiv.org/abs/2612.11606
- LeJEPA: https://arxiv.org/abs/2511.08544
- GC-IDM ("Latent geometry beyond search"): https://arxiv.org/abs/2605.08732
- Seq-VCR: https://arxiv.org/abs/2411.02344
- MCR²: https://arxiv.org/abs/2006.08558
- Deja Vu: https://arxiv.org/abs/2310.17157
- PowerInfer: https://arxiv.org/abs/2312.12456
- CALM: https://arxiv.org/abs/2207.07061
- LayerSkip: https://arxiv.org/abs/2404.16710
- Mixture-of-Depths: https://arxiv.org/abs/2404.02258
- Speculative decoding: https://arxiv.org/abs/2211.17192, https://arxiv.org/abs/2302.01318
- EAGLE: https://arxiv.org/abs/2401.15077
- Medusa: https://arxiv.org/abs/2401.10774
- Logit lens: https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens
- Tuned lens: https://arxiv.org/abs/2303.08112
- Massive activations: https://arxiv.org/abs/2402.17762
- Attention sinks (StreamingLLM): https://arxiv.org/abs/2309.17453
- Anisotropy of contextual representations: https://arxiv.org/abs/1909.00512
- Knowledge distillation: https://arxiv.org/abs/1503.02531
- LoRA: https://arxiv.org/abs/2106.09685
- Do Pretraining Optimizer Gains Transfer to KL Distillation?: https://arxiv.org/abs/2611.19419
- Pretraining Data Scale Reverses the Muon-AdamW Fine-Tuning Gap: https://arxiv.org/abs/2611.03633
- NCP-ArchPreview: https://arxiv.org/abs/2609.10715
- LIFT (Latent Information Feedback Transformers): https://arxiv.org/abs/2609.38149
- LET (Late-to-Early Training): https://arxiv.org/abs/2602.05393
- Token Superposition: https://arxiv.org/abs/2605.06546
- Mixture-of-Loops: https://arxiv.org/abs/2611.34923
- Expert Threshold routing: https://arxiv.org/abs/2603.11535
- Variance-Adaptive Muon: https://arxiv.org/abs/2601.14603
- NVFP4 training: https://arxiv.org/abs/2509.25149
- Full-Stack FP4: https://arxiv.org/abs/2607.04422
- Temporal straightening (Hénaff et al., Nature Neuroscience 2019), cited by LeWM
- mlx-lm: https://github.com/ml-explore/mlx-lm
- Qwen4-35B-A3B coverage: https://letsdatascience.com/news/alibaba-qwen-releases-open-weight-qwen4-35b-a3b-under-apache-dfa38350
