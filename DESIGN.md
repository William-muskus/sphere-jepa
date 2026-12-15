# selfpred: design

A transformer that predicts its own computation, so that routine computation
can be skipped without changing what the model outputs.

Status (2026-12-15, v1.2): Stage 1 code (`probe.py`, `check.py`, `report.py`)
and the Apple Silicon / MLX profiling microbenchmark (`bench.py`) are
implemented and verified on synthetic dense and hybrid-MoE models; they have
not yet been run on Qwen4-35B-A3B. Everything below Stage 1.5 is design.
Numbers quoted from papers are the papers' own and have not been reproduced
here. Revision v1.2 incorporates: (a) stateful vs. stateless sublayer
separation and honest decode-time skip accounting; (b) Qwen4-35B-A3B's actual
checkpoint layout (30 Gated DeltaNet + 10 QSA, 4 HyperConnection streams,
Layer-2 Engram n-gram table, routed vs. shared MoE experts, native MTP); (c)
MLX execution reality and `bench.py`; (d) joint stochastic-substitution Stage 2
training with exact top-k + tail-bucket KL; (e) Stage 3 frozen-RMS-normalized
pre-norm supply guard, SVD-free spectral proxies, and explicit gate gradients;
and (f) full-paper synthesis of SADL, INTACT, Counterfactual World Models,
H-JEPA, Short Hops, and GC-IDM.

---

## 1. Goal and hypotheses

**Goal.** Reduce the compute—and on Apple Silicon, the memory bandwidth and
wall-clock decode latency—of a pretrained LLM per generated token, at a fixed,
measured loss in output quality, by replacing sublayer computations with cheap
learned predictions wherever those predictions are good enough for the final
output.

**Hypotheses**, tested in order:

- **H1 (routine share).** A substantial fraction of sublayer computations in
  a pretrained LLM—especially sparse routed MoE expert evaluations—can be
  replaced by much cheaper predictors with little change to the next-token
  distribution. The difficulty of next-token prediction is concentrated in a
  minority of (sublayer, token) pairs.
- **H2 (learnable, low-sync routing).** Which (sublayer, token) pairs are
  routine can be predicted cheaply, before computing them and without
  per-layer CPU-GPU synchronization stalls, well enough to save real decode
  wall-clock time at fixed quality.
- **H3 (trainable self-prediction).** Fine-tuning the model with an objective
  that rewards predictable computation increases the routine share further,
  without the model degrading its own representations to get there.

Logical limit on H1: if every intermediate result were cheap to predict
accurately, chaining the predictions would give a cheap accurate next-token
predictor. Next-token prediction is not cheap, so the hard part must live
somewhere. H1 is a claim about how concentrated it is, not that it vanishes.

## 2. Definitions

- **Sublayer.** One attention / linear-attention block, MLP block, MoE block,
  or routed-expert branch inside a transformer layer. Its **input** is the
  normalized residual stream it receives; its **output** (the update) is what
  it adds back to the residual stream.
- **Stateless vs. stateful sublayers (critical distinction).**
  - **Stateless sublayers** (dense MLP, MoE block, routed MoE experts): purely
    token-local functions $y_t = f(x_t)$. Skipping one for a single token $t$
    at decode time has no hidden-state side effect on later tokens $t' > t$
    (only the residual stream $h_t$ changes, which KL measures directly).
    These are the clean, primary target for per-token dynamic skipping.
  - **Stateful sublayers** (softmax attention, QSA sparse attention, Gated
    DeltaNet / linear attention): maintain cross-token state—either a growing
    KV cache or a fixed-size recurrent matrix $S_t$.
    - *Static full-layer drop* (`mode="all"` across every token) is honest: if
      the sublayer never runs for any token, its KV cache / recurrent state is
      never read or needed.
    - *Per-token dynamic skipping* has a **state-write trap**: replacing a
      stateful sublayer's output at selected positions during a parallel
      prefill forward pass (`odd`, `delta`, `cf_reuse`) still runs the inner
      module on all positions, so substituted tokens still write their real
      $K_t, V_t$ or update their real recurrent state $S_t$ for later tokens!
    - *Honest decode-time skip unit:* for **KV-cache attention (GQA / QSA)**,
      honest per-token skipping can only skip the **read & output path**
      ($W_q$, KV-cache reads / attention scores, $W_o$) while **retaining
      $W_k, W_v$ projections and KV-cache writes** (unless KV-write dropping is
      simulated sequentially and verified). For **recurrent / linear attention
      (Gated DeltaNet)**, the recurrent update
      $S_t = \alpha_t S_{t-1} + \beta_t v_t k_t^\top$ couples every token to
      all future tokens, so skipping the state update corrupts the rest of the
      sequence; only the readout path or full-layer static drop is safe.
- **Predictor.** A function from information available at that point (the
  sublayer input, the previous token's measured residual error or output at the
  same sublayer, an earlier layer's state, or Qwen4's Layer-2 n-gram lookup) to
  an estimate of the sublayer output.
- **Substitution.** Running the model with a sublayer's output replaced by its
  predictor's output, for some or all tokens.
- **Quality cost.** Measured against the unmodified model on held-out text:
  per-token $\text{KL}(P_{\text{full}} \parallel P_{\text{sub}})$ of the
  next-token distribution (nats), change in mean negative log-likelihood of the
  true next token ($\Delta\text{NLL}$), and top-1 agreement. KL is the primary
  metric; $\Delta\text{NLL}$ and top-1 are cross-checks.
- **Unaffected token.** A token whose KL under a substitution is below
  `safe_kl` (default 0.01 nats).
- **Compute cost.** Counted three ways:
  - FLOPs per token (analytic: $2 \times$ active weight parameters, plus
    attention score cost). Used in Stages 1 and 2.
  - Bytes of weights loaded per generated token (for MoE: active routed share
    plus always-active shared expert/router; for stateful per-token skipping:
    separating non-skippable KV-write bytes from skippable read/output bytes).
    Single-stream decoding on Apple Silicon is memory-bandwidth bound, so
    skipping a sublayer saves time only if its weight reads are actually
    avoided.
  - Measured wall-clock decode time (ms/token) on the Mac Studio (`bench.py`
    in Stage 1.5 and Stage 2 kernels).
- **Routine share.** The fraction of sublayer FLOPs (and weight bytes, reported
  for **both** all sublayers under static drop and **stateless sublayers only**
  as the clean per-token-skippable share) replaced while the stacked model
  stays within a quality budget (mean KL ≤ 0.01 and ≤ 0.05, ΔNLL ≤ 0.01 and
  ≤ 0.05).
- **Representation diversity diagnostics (SADL + spectral proxies).** For a set
  of row vectors $U \in \mathbb{R}^{N \times d}$ with mean $\mu_U$, centered
  $\bar{U} = U - \mathbf{1}\mu_U^\top$, covariance
  $\Sigma_U = \frac{1}{N}\bar{U}^\top\bar{U}$, and uncentered mean energy per
  coordinate $e_U = \max(\|U\|_F^2 / (N d), \epsilon)$:
  - **Shared-component varying fraction:** $f = \operatorname{tr}(\Sigma_U) / (d \cdot e_U) \in [0, 1]$. $1 - f$ is the energy held by a constant component shared across tokens.
  - **Effective rank** (`erank`): $\exp(-\sum_i p_i \log p_i)$ over normalized
    eigenvalues $p_i = \lambda_i(\Sigma_U) / \operatorname{tr}(\Sigma_U)$ (Roy
    & Vetterli, 2007). Used for Stage 1 diagnostics and Stage 3 monitoring.
  - **Participation Ratio** (`PR`):
    $\operatorname{PR}(\Sigma_U) = \frac{(\operatorname{tr}\Sigma_U)^2}{\operatorname{tr}(\Sigma_U^2)} = \frac{\|\bar{U}\|_F^4}{\|\bar{U}\bar{U}^\top\|_F^2}$.
    Smooth, SVD-free spectral proxy for differentiable Stage 3 training.
  - **SADL excitation** ($F_{\text{exc}}$, Eq. 3 of arXiv:2611.21596):
    $$F_{\text{exc}}(U) = \frac{\log\det(I + \gamma \Sigma_U / e_U)}{m_U \log(1 + \gamma d / m_U)}, \qquad m_U = \min(d, N - 1)$$
    Normalized by *uncentered* energy $e_U$ and computed via Cholesky on the
    $m_U \times m_U$ matrix (SVD-free), so a single smooth scalar catches both
    shared-component dominance and spectral collapse.
  - **Frozen base-RMS normalization:** Before computing Stage 3 supply (and its
    Stage 1 reference) on pre-norm residual streams, rescale each channel by
    the frozen base model's per-channel uncentered RMS
    $s_{l,c} = \sqrt{\frac{1}{N}\sum_t h_{l,t,c}^2 + \epsilon}$:
    $\tilde{h}_{l,t} = h_{l,t} \oslash s_l$. This prevents 2–5 massive-activation
    channels from drowning out the remaining $d - 5$ channels without
    re-introducing BatchNorm's mean-subtraction / variance-rescaling loophole.

## 3. Target model, controls, and setup

### 3.1 Primary target: Qwen4-35B-A3B (actual architecture)

Released 2026-12-04 (`Qwen/Qwen4-35B-A3B`, Qwen3.8-Flash-Next family).
Safetensors header inspection (56.82B total stored parameters across 1,466
tensors) shows a highly non-standard hybrid architecture that must NOT be
treated like a generic dense transformer:

| Component | Stored params | Active / token | Decode role & `selfpred` implication |
|---|---|---|---|
| **Routed MoE experts** (40 layers × 256 experts, top-8, `d=2048`) | 32.21B (56.7%) | 1.01B (8/256) | **Primary Apple Silicon bottleneck.** Even though active params match DeltaNet, random 8-of-256 selection across 32B weights thrashes L2/SLC cache every token. Stateless; cleanest target for **routed-only skipping** and **dynamic top-$k$ reduction** ($8 \to 4, 2, 1, 0$). |
| **Gated DeltaNet** (30 of 40 layers, linear recurrent attention) | ~1.01B | ~1.01B (36% of active layer weights) | **Stateful fixed-size recurrent state** (60 MiB fp32 per sequence). Weights stay cache-hot, and recurrent state update cannot be skipped per token without corrupting later tokens. |
| **QSA sparse attention** (10 of 40 layers: 1 per 4 layers) | 285.7M (incl. indexers) | 285.7M | **Stateful KV cache** (20 KiB/tok BF16; selects up to 512 blocks of 4 = 2,048 tokens; full attention below 2K context). Per-token skip can only skip $W_q$, KV read, and $W_o$ while keeping $W_k, W_v$ writes. |
| **Gated Residual (4 HyperConnection streams)** | 343.0M | 343.0M | Maintains **4 persistent residual streams** (more weights than all 10 QSA layers combined!). Pre-norm residual capture must inspect multi-stream shapes rather than assuming single `(B, T, d)`. |
| **Shared MoE experts + routers** | ~0.17B | ~0.17B | Stateless, always active, cache-hot. Separate from routed experts when testing routed-only skipping; do NOT multiply `shared_expert*` by `moe_active_frac`. |
| **Engram N-gram table (PLE)** | 20.48B (36.0%) | 2,048 values (16×128 rows) + 21M gate/conv | Enters at **layer 2** only via hashed 2-gram and 3-gram lookup (~1–4 KB/token). Dual role: **(1) H1 confound** (offloads local lexical lookup at layer 2, altering early-layer predictability), and **(2) free input feature** for Stage 2 predictors and gates. |
| **Native MTP head** | 0.86B (1 QSA + MoE layer; ~1.88B w/ embed/LM copies) | 0 without drafting | **Dual role:** (1) the **speculative decoding baseline** Stage 2 wall-clock speedups must beat or compose with; (2) a natural partner for **batch-1-draft / batched-verify self-speculation** (draft cheaply with skipped/reduced MoE or MTP, verify $K+1$ tokens in one batched full pass to amortize routed-MoE weight reads). |
| **Token embed + LM head** | 1.02B (509M each) | 509M (LM head) | LM head is unskippable dense bandwidth (~1 GB at BF16, ~250 MB at 4-bit) and sets Amdahl's ceiling. |

- **Hardware:** Will's Mac Studio (Apple Silicon unified memory). MLX via
  [mlx-lm](https://github.com/ml-explore/mlx-lm) (falling back to `mlx-vlm`
  since Qwen4 is a native VLM). The 4-bit checkpoint is ~32 GB (including ~11.5
  GB for the 4-bit Engram table). oMLX serves models, whereas the probe and
  profiler hook the forward pass directly in Python.
- **Quantization caveat:** The primary run uses the 4-bit checkpoint. To
  separate routine share from quantization noise, compare 4-bit vs. 8-bit on
  Qwen4 if memory allows, and **always** run both 4-bit and BF16 on the dense
  control model.

### 3.2 Planned controls and contrasting domains

- **Dense control run (planned, not just a fallback):** Run Stage 1 and
  `bench.py` on a small dense transformer (e.g., **Qwen3-0.6B**, in both **4-bit
  and BF16**). This isolates: (a) dense MLP vs. sparse routed MoE behavior, (b)
  Qwen4's DeltaNet / QSA / 4-stream HyperConnections / Layer-2 Engram effects
  vs. standard GQA + MLP, and (c) 4-bit quantization noise cleanly.
- **Contrasting domains (minimum two):** Run every Stage 1 and Stage 2
  evaluation on at least **two contrasting domains**:
  1. **WikiText-103** (encyclopedic prose; validation for fit, test for eval),
  2. **Code** (Python source code via `--dataset code` or local `--fit-text` /
     `--eval-text`),
  plus **cross-domain transfer** (predictors fitted on prose, evaluated on code
  and vice versa), since structured syntax/boilerplate in code vs. prose tests
  whether routine share reflects general computation or domain overfitting.

## 4. Prior work this builds on

### 4.1 LLM inference efficiency (the direct neighbours)

| Work | What it shows | Relation to this project |
|---|---|---|
| Deja Vu ([arXiv 2310.17157](https://arxiv.org/abs/2310.17157)) | Predicts which MLP neurons and attention heads matter per token | Predicts *which* parts to compute; we also predict *values* |
| PowerInfer ([arXiv 2312.12456](https://arxiv.org/abs/2312.12456)) | Exploits predictable activation sparsity on consumer hardware | Same family as Deja Vu |
| CALM ([arXiv 2207.07061](https://arxiv.org/abs/2207.07061)) | Early exit per token with calibrated confidence | Calibrated per-token threshold for Stage 2 gates |
| LayerSkip ([arXiv 2404.16710](https://arxiv.org/abs/2404.16710)) | Early-exit dropout training + self-speculative verification | Closest existing version of Stage 2 joint training & Stage 3 |
| Mixture-of-Depths ([arXiv 2404.02258](https://arxiv.org/abs/2404.02258)) | Router decides per token whether a block runs | Learned skipping, trained from scratch |
| Speculative decoding ([arXiv 2211.17192](https://arxiv.org/abs/2211.17192), [arXiv 2302.01318](https://arxiv.org/abs/2302.01318)) | Cheap draft, single batched verify, exact output distribution | Exact verification path; partners with Qwen4 MTP |
| EAGLE ([arXiv 2401.15077](https://arxiv.org/abs/2401.15077)), Medusa ([arXiv 2401.10774](https://arxiv.org/abs/2401.10774)) | Small heads predict future features/tokens, verified by the model | Self-prediction of future states; direct baseline alongside Qwen4 MTP |
| Gated DeltaNet ([Yang et al., ICLR 2025](https://arxiv.org/abs/2412.06464)) | Linear attention with gated decay $\alpha_t$ and delta-rule write $\beta_t$ | 30 of Qwen4's 40 attention-slot layers; decay gate signals state jumps |
| Logit lens ([2020](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)), Tuned lens ([arXiv 2303.08112](https://arxiv.org/abs/2303.08112)) | Late-layer states are roughly linear in earlier ones | Evidence for H1; motivates linear predictors |
| Massive activations ([arXiv 2402.17762](https://arxiv.org/abs/2402.17762)), attention sinks ([arXiv 2309.17453](https://arxiv.org/abs/2309.17453)), anisotropy ([arXiv 1909.00512](https://arxiv.org/abs/1909.00512)) | Residual streams have 2–5 channels $10^2\text{--}10^3\times$ larger than others | LLM analogue of SADL's shared component; necessitates frozen base-RMS normalization in Stage 3 |
| Hard-Concrete / Straight-Through gates ([arXiv 1712.01312](https://arxiv.org/abs/1712.01312)) | Differentiable discrete gating via stretched sigmoid + STE | Explicit gate gradient path for Stage 3 (Section 7.2) |
| Distillation ([arXiv 1503.02531](https://arxiv.org/abs/1503.02531)) | Train cheap model on teacher output distribution | Training loss for Stage 2 predictors (top-k + tail-bucket forward KL) |

### 4.2 JEPA world models, and what transfers

JEPA ("joint-embedding predictive architecture") models learn by predicting
their own latent states. That is the same mathematical structure as a
transformer predicting its own sublayer updates, so 2026 JEPA findings carry
over directly—along with their exact failure modes.

| Paper | Verified finding | Transfer to `selfpred` |
|---|---|---|
| **INTACT** ([arXiv 2607.26056](https://arxiv.org/abs/2607.26056), [code](https://github.com/zju3dv/INTACT-JEPA)) | Replaces CEM search (9,000 candidates) with one shared intent-to-action operator $p_\eta(a_t \mid [z_t, m_t, z_t \odot m_t, A(a_{t-1})])$ fed *both* physical successor $m^{\text{local}} = z_{t+1} - z_t$ (attached grads) and future goal $m^{\text{goal}} = \text{sg}(z_g) - z_t$ (detached). Induces a **conditional action quotient**: intents are equivalent iff they imply the same action law, not pointwise latent MSE. Lowest forward-consistency error gave *lowest* control success (App. G); forcing straightness cut success 83% → 18% (App. I). 95.61% Direct, 96.58% Guarded A (384 local candidates). | **Train predictors on the decision quotient (next-token KL), not output MSE.** Accurate reconstruction ≠ harmless substitution. Optional cheap local verification (Guarded A) maps to self-speculative batched verify. |
| **GC-IDM** ([arXiv 2605.08732](https://arxiv.org/abs/2605.08732)) & **VC-IDM** (OpenReview) | Amortized goal-conditioned inverse dynamics on frozen LeWM latents (100–130× faster than CEM), but follow-up VC-IDM showed sharp dependence on privileged remaining horizon. | Amortized direct predictors work well locally, but must infer uncertainty/horizon rather than assuming fixed reachability. |
| **SADL** ([arXiv 2611.21596](https://arxiv.org/abs/2611.21596), [code](https://github.com/zju3dv/SADL)) | Proves Eq. (1): $|\langle \nabla_H \mathcal{D}(Z), \Delta H \rangle_F| \le \|\nabla_Z \mathcal{D}(Z)\|_F \|J_P(H)[\Delta H]\|_F$. Because BN subtracts the batch mean, $\Delta H = \mathbf{1} c^\top \in \ker(J_P)$, leaving encoder $H$ with only 0.01%–5% varying energy `f`. One-sided Supply Regularizer using uncentered-energy log-det excitation $F_{\text{exc}}$ (Eq. 3) + regularized CCA transmission $F_{\text{tr}}(H, Z)$, active only when $k < q$, cuts 10-seed collapse 50% → 0% and lifts E1 4-task INTACT 28.2% → 95.6%. *Limit:* statistical non-collapse ≠ decision relevance (`PhyLatent`). | **(a)** Stage 1 diagnostic: measure $f$, `erank`, `PR`, and $F_{\text{exc}}$ on **pre-norm** residuals (raw and base-RMS-normalized). **(b)** Stage 3 guard: one-sided SVD-free penalty on frozen-RMS-normalized pre-norm residuals, never behind BN/RMSNorm. |
| **Counterfactual World Models** ([arXiv 2611.24778](https://arxiv.org/abs/2611.24778)) | Proves **Theorem 2.2 (Factual Gauge Nonidentification)**: even exact invertible generative models have an action-dependent noise gauge $G_{s,a}$ that leaves factual laws identical while changing counterfactuals. Under *natura non facit saltus* (separate action/disturbance channels, short step $h$), **Residual Reuse** $\hat{z}_{t+1}(a') = z_{t+1} + \mu(z_t, a') - \mu(z_t, a_t)$ (Eq. 6) is the unique exact additive rule (Prop. 3.2), with $O(h^2)$ interaction error (Eq. 10), raising counterfactual $R^2$ 38–46% → 86–96% with zero retraining. Fails at discontinuities and multiplicative/command-scaling disturbances. | **True Counterfactual Residual Reuse:** $\hat{y}_t = \mu(x_t) + (y_{t-1} - \mu(x_{t-1}))$ reuses the factual predictor's last-token error $r_{t-1}$ as a zero-parameter estimate of the slowly varying hidden context (KV cache / DeltaNet state), tested in Stage 1 alongside difference-fitted `delta`. Its exact failure condition (multiplicative/discontinuous jump) flags Gated DeltaNet's forget gate $\alpha_t$ as a physical break detector! |
| **Short Hops, Long Plans** ([arXiv 2612.11606](https://arxiv.org/abs/2612.11606)) | Push-T success drops 92% → 31% → 17% at 25 → 50 → 75 steps because planners exploit compounding latent errors and saturated latent distances. Planning over offline waypoints with short local hops recovers 63% (75 steps) training-free. | **Errors compound with hop length.** Skipping $k$ consecutive sublayers is an open-loop $k$-step latent rollout; keep predicted spans short and re-anchor at full-compute waypoints (or batched verification). |
| **H-JEPA** ([arXiv 2610.06805](https://arxiv.org/abs/2610.06805)) | Multi-timescale hierarchy of action-conditioned JEPAs; higher levels discard fast unpredictable detail and emit slow subgoals (Visual AntMaze 18% → 73% at lower compute). | Supports macro-block skip plans aligned with Qwen4's natural 4-layer rhythm (`[3×DeltaNet + 1×QSA]`) rather than isolated single-layer skips. |
| **LeWorldModel** ([arXiv 2603.19312](https://arxiv.org/abs/2603.19312)) & **LeJEPA** ([arXiv 2511.08544](https://arxiv.org/abs/2511.08544)) | Two-term JEPA (`MSE + λ·SIGReg`), 15M params, no EMA/stop-grad. Details in 4.3. | Base model of INTACT and SADL; confirmed KL > MSE, predictor width knee, dropout 0.1, pre-norm guard placement, and failure of isotropic prior on anisotropic manifolds. |
| **LeVJEPA** ([arXiv 2608.27395](https://arxiv.org/abs/2608.27395)) | Random token dropping cuts video pretraining compute 5.6–20.8× while improving accuracy. | Measured evidence of large token-level redundancy in transformers. |
| **Seq-VCR** ([arXiv 2411.02344](https://arxiv.org/abs/2411.02344)), **MCR²** ([arXiv 2006.08558](https://arxiv.org/abs/2006.08558)) | Intermediate variance-covariance and log-det coding-rate regularization. | Basis of SADL's $F_{\text{exc}}$ and alternative Stage 3 guard baseline. |
| **Plato's Key** ([Hazy Research, Nov 2026](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)) | Across 12 base LLMs (8 families, 1.5B–27B), a closed-form orthogonal Procrustes rotation + single global Frobenius scale transfers factual keys at 41% accuracy (73% of self-swap); chains $A \to B \to C$ retain 99%; top 256 PCs retain 74% (16 PCs: 4%, 512 PCs: 87%); unlocks 18% of dark memories. Unrescaled ridge and MLPs lose 11–1 to Procrustes; rescaling ridge to match target spread makes it competitive (4–3); **whitening hurts** (2–5); selecting swap layers by geometric mKNN yields 4.5% vs. 41% by functional transfer. | **(a)** Directly exposes **MSE scale-shrinkage**: Stage 1 runs a matched-cost A/B separating scale (`*_scaled` vs. `raw`) and orthogonal geometry (`proc*` vs. `*_scaled`), stratified by $R^2$. **(b)** Independently confirms INTACT (geometric similarity $\neq$ functional transfer) and LeWM (whitening/isotropic priors destroy useful anisotropic spectra; ~256D semantic knee). **(c)** Motivates a Stage 2/3 **cross-model Platonic donor** variant (`Qwen3-0.6B → rotate → Qwen4-35B` upper layers). |
| **Latent Credit on the Sphere** ([Astera Institute, Dec 2026](https://thestacks.org/publications/gradient-descent-on-the-sphere-learns-cognitive-maps-under-strong-aliasing-01m88e4b9eg2g6mvyj5n4b22vr)) | Proves softmax fails on discrete **latent** variables (competing hidden explanations) because $\xi_k = r_k p_k$ leaves an uncanceled $p_k$ factor in $d\log p_k/dt = p_k(r_k - C) - \dots$, stalling small entries by $O(1/p_k)$ ($O(1/\sqrt{p_k})$ under Adam). Parameterizing $p_k = u_k^2 / \|u\|^2$ on the sphere $\|u\| = 2$ is locally isometric to the Fisher–Rao simplex (Prop. 1), making ordinary GD/Adam exact natural gradient ($d\log p_k/dt = r_k - C$, revival in $O(\log 1/\rho)$ steps). On hard aliased rooms (96/192 identical poses), sphere + entropic consolidation $\lambda H(\bar{\alpha})$ recovers **100%** transitions on 10/10 walks in 1.8 min / 1.2 GB (vs. EM 2/10 in 46 GB; softmax 0/10 at 31–48%); 3D pixel goals **76% & 62%** vs. **22% & 34%** softmax. | **(a)** **Stage 3 gating (`sphere_gate.py`):** replace softmax/sigmoid in multi-branch skip gates and virtual cheap experts with **square-root coordinates on the sphere** so cold cheap branches revive under latent credit instead of collapsing; use **entropic consolidation** $\lambda H(\bar{g})$ to collapse active skip plans into a small set of compiled MLX graphs. **(b)** **Unified JEPA stack (`experiments/jepa_sphere_cscg.py`):** a differentiable Sphere-CSCG on top of continuous JEPA embeddings solves both strong perceptual aliasing and long-horizon topological planning without EM. |

#### 4.2.1 Synthesis: `selfpred` as a Depth-Wise JEPA & the Unified World-Model Stack

Each 2026 JEPA paper (plus *Plato's Key* and Astera's *Latent Credit on the
Sphere*) solves one piece of the same problem—and leaves a gap that the others
fill:
- **Selective collapse + anisotropic scale preservation (INTACT + SADL + Plato's Key):**
  The point of a JEPA is *not* to whiten representations into an isotropic
  Gaussian (which hurts both LeWM on Two-Room and *Plato's Key* Fig. 2b), nor
  to let MSE shrink variance toward the mean. Collapse is desirable in the
  **null space of the decision quotient** and fatal inside the
  **decision-relevant subspace** (roughly ~256–512D in LLMs). In `selfpred`,
  the frozen LLM's next-token distribution $P(w_{t+1} \mid x_{\le t})$ gives a
  universal, dense decision quotient, while frozen-RMS SADL guards the
  pre-norm residual supply from dropping below the base model's natural floor.
- **Hidden state via residual reuse (Counterfactual WM):** Local predictors
  lack access to long-range context (KV cache / DeltaNet state). Carrying the
  last full-compute token's factual residual $r_{t-1} = y_{t-1} - \mu(x_{t-1})$
  transports that slow context with zero extra parameters until a
  discontinuity / gate jump triggers recomputation.
- **Short hops anchored by topological waypoints (H-JEPA + Short Hops + Sphere-CSCG):**
  Never run long open-loop continuous rollouts; substitute short spans inside
  macro-blocks and re-anchor at exact compute boundaries or batched
  self-speculative verification. For world models under strong perceptual
  aliasing, a **Sphere-CSCG** trained with natural gradient on $\|u\| = 2$ and
  entropic consolidation provides a differentiable, compact topological graph
  above continuous JEPA embeddings.
- **Latent credit on the sphere for learned routing:** Whenever a discrete
  router/gate chooses among competing branches (`skip`, `rank64`, `top-2`,
  `full`) under latent credit (KL only, no branch labels), spherical
  square-root coordinates eliminate softmax's $p_k$ revival stall, and
  entropic consolidation prunes redundant skip plans into a small compiled set.

### 4.3 LeWorldModel, full paper: what it confirms and what it changes

LeWM (Maes, Le Lidec, Scieur, LeCun, Balestriero) is a 5M-parameter ViT-Tiny
encoder plus a 10M-parameter transformer predictor, trained jointly from pixels
with $\mathcal{L} = \text{MSE}(\hat{z}_{t+1}, z_{t+1}) + \lambda \cdot \text{SIGReg}(Z)$
on Two-Room, Reacher, Push-T, and OGBench-Cube.

| LeWM finding | Where | Consequence here |
|---|---|---|
| Adding reconstruction loss slightly *lowers* planning success | App. G, Table 7 | Confirms INTACT: train Stage 2 on deployment target (KL), not output MSE (6.1) |
| Predictor size: ViT-S best; ViT-T worse; ViT-B no gain | Table 6 | Predictor capacity saturates early; sweep width over ≥3 sizes expecting a knee (6.1) |
| Predictor dropout 0.1 clearly best; 0 and higher worse | Table 9 | Use dropout ≈ 0.1 in Stage 2 predictors (6.1) |
| Embedding dim: sharp drop below ~184 dims, flat above | Fig. 15 | Expect a rank threshold; Stage 1 rank sweep (16, 64, 256) locates it per sublayer |
| BN projector required because LayerNorm blocked SIGReg | Sec. 3 | LLM sublayers sit behind RMSNorm; Stage 3 guard must read **pre-norm** residuals without BN, normalized by **frozen** base per-channel RMS (7.2) |
| Isotropic Gaussian SIGReg hurts on low-intrinsic-dim Two-Room | Sec. 4, Fig. 6 | LLM residual streams are anisotropic; never use an isotropic target, always reference the base model (7.2) |
| Straightness emerges naturally without being regularized | App. Fig. 17 | Measure straightness; never regularize toward it (INTACT App. I) |
| Prediction error ("surprise") spikes on unphysical events ($p < 0.01$) | Sec. 5, Fig. 8 | Previous token's measured predictor error $r_{t-1}$ is both a residual-reuse signal and a cheap gate input (6.2) |
| 48× faster planning comes mostly from ~200× fewer tokens | Fig. 3 | Speedups require skipping real memory loads, not cleverer predictors alongside full loads (6.2) |
| Autoregressive rollout drifts; plans only 5 steps ahead | Sec. 3 | Keep skipped spans short and verify (6.3, 7.1) |
| Single weight $\lambda$, robust on $[0.01, 0.2]$ | Fig. 16 | Stage 3 tunes a single guard weight on a log grid (7.2) |

### 4.4 2026 training-speed papers: what applies on a Mac

A survey of 2026 arXiv training-speed papers (abstracts read by a survey agent):
datacenter pretraining techniques (FP4 kernels: NVFP4 `2509.25149`, Full-Stack
FP4 `2607.04422`; token superposition `2605.06546`; Mixture-of-Loops
`2611.34923`; expert-threshold routing `2603.11535`; Muon variants
`2601.14603`) do not apply directly to training small predictors/LoRA on a
frozen 4-bit model in MLX. What *does* apply:

- **Optimizer: AdamW.** Both `arXiv:2611.19419` and `arXiv:2611.03633` find
  that Muon/matrix-optimizer pretraining gains do not transfer to short-horizon
  KL distillation or fine-tuning, where AdamW achieves lower KL. Default to
  AdamW in Stages 2 and 3.
- **Cache the teacher.** Precompute and store the frozen 35B model's top-$k$
  teacher logits + exact tail mass once on disk so Stage 2 training never
  reruns the teacher pass (6.1).
- **Related prior art to cite:** NCP-ArchPreview (`2609.10715`), LIFT
  (`2609.38149`), LET (`2602.05393`).

---

## 5. Stage 1: map the routine share + Stage 1.5 MLX systems profiling

**Question:** Which (sublayer, token) computations in Qwen4-35B-A3B—and in the
dense control Qwen3-0.6B, across prose and code—can be replaced by cheap
predictors at low KL cost? And where does real decode wall-clock time go on
the Mac Studio? (H1 + systems reality check)

### 5.1 Stage 1 implementation (`check.py`, `probe.py`, `report.py`)

1. **Inspection (`check.py`).** Prints 2-level block children (revealing MoE
   internals like `switch_mlp`, `shared_expert`, `gate`, plus `qsa` /
   `linear_attn` / `gated_deltanet`, `Gated Residual` / HyperConnections, and
   Layer-2 Engram n-gram attributes). Classifies every tap as **`stateful`** vs.
   **`stateless`**, prints both static-drop and per-token-skippable bytes/FLOPs,
   and verifies: (1) tapping is bit-exact (`|dlogprob| < 1e-3`), (2) stats and
   pre-norm residual recording match shapes, (3) zeroing changes logits and
   stays finite, (4) `delta` / `cf_reuse` odd-position mechanics, and (5) when
   `--moe-routed-only` is active, routed + shared parity `< 1e-3`.
2. **Taps and granularity (`probe.py`).**
   - Wraps attention / Gated DeltaNet / QSA / MLP / MoE sublayers, tagging each
     explicitly as `stateful` or `stateless`.
   - **Routed-only MoE mode (`--moe-routed-only`):** When an MoE block contains
     both routed experts (`switch_mlp` / `experts`) and an always-active
     `shared_expert` / `shared_experts`, probes and replaces *only* the routed
     expert contribution while keeping the cache-hot shared expert untouched
     (with parity check against the unmodified block).
   - **Honest byte & FLOP accounting:** Detects routed experts via 3D `Switch`
     weights (never mistakenly scaling `shared_expert*`), uses
     `w.dtype.size * 8 / bits` for quantized packing, and for KV-attention
     separately tracks **per-token skippable** read/output weights (`q_proj`,
     `o_proj`) vs. non-skippable KV-write weights (`k_proj`, `v_proj`).
3. **Fit (closed-form centered RRR + matched-cost Plato's Key A/B).** On fit
   text, accumulates float64 sufficient statistics per sublayer (processed in
   memory-bounded groups) and fits, at **zero extra forward passes**:
   - `zero` (skip), `mean` (constant update),
   - **Centered reduced-rank ridge regression** (`rank16`, `rank64`, `rank256`,
     `full`): ridge in per-dimension RMS-standardized coordinates, top-$r$
     eigenvectors of the **centered** fitted-output covariance, plus an
     **unconstrained full `d_out` bias** $b = \bar{y} - \bar{x} W_r$ applied
     after $B$ ($(x A) B + b$), guaranteeing `mean` $\subset$ `rank16`
     $\subset$ `rank64` $\subset$ `rank256` $\subset$ `full`.
   - **Matched-cost A/B attribution (Plato's Key, enabled by default;
     `--no-plato-ab` disables):** at identical parameter count, FLOPs, and
     decode bytes for every rank $r$ and `full`:
     - *A/B 1 — Pure scale-shrinkage effect (`rank{r}_scaled`, `full_scaled`
       vs. `rank{r}`, `full`):* exact same matrix $W_r$ rescaled by
       $s = \sqrt{\operatorname{tr}(\Sigma_Y) / \operatorname{tr}(\Sigma_{\hat{Y}})}$
       to match the target's centered Frobenius spread (isolating MSE norm
       shrinkage alone).
     - *A/B 2 — Orthogonal geometry effect (`proc{r}`, `procrustes` vs.
       `rank{r}_scaled`, `full_scaled`):* closed-form orthogonal Procrustes
       rotation + Frobenius spread in top-$r$ PCs or full space (isolating
       spectrum-preserving orthogonality vs. unconstrained linear maps at
       identical scale and cost).
4. **Pre-norm residual stream diagnostics & frozen per-channel RMS.** Alongside
   sublayer input/output profiles, captures each transformer block's **pre-norm
   residual input** (handling both standard `(B, T, d)` and Qwen4's multi-stream
   HyperConnections). From the exact same second-moment accumulators, computes
   both **raw** and **base-per-channel-RMS-normalized** `f`, `erank`,
   Participation Ratio (`pr`), and SADL excitation (`f_exc`), and saves each
   layer's frozen per-channel RMS vector $s_l^{\text{base}}$ to
   `channel_rms.npz` for Stage 3.
5. **Sweep (all-position + odd-position Counterfactual Residual Reuse & Delta).**
   - Substitutes one sublayer at a time on held-out text; records per-token KL,
     $\Delta\text{NLL}$, and top-1 agreement.
   - At odd positions (`mode != "all"`), evaluates three mechanisms side-by-side
     under identical scoring:
     1. `full@odd`: from-scratch factual linear predictor $\mu(x_t)$,
     2. **`cf_reuse@odd` (true Counterfactual World Models, Eq. 6):**
        $\hat{y}_t = \mu(x_t) + (y_{t-1} - \mu(x_{t-1}))$ using the already-fitted
        factual predictors (`cf_rank64@odd`, `cf_full@odd`, zero extra fit
        cost!),
     3. `delta_*@odd`: difference-fitted $\hat{y}_t = y_{t-1} + W(x_t - x_{t-1}) + b$.
   - Every stateful row with `mode != "all"` is explicitly tagged
     `state_preserved=True` (honestly noting that KV writes / DeltaNet state
     updates still ran on odd positions).
6. **Dual cumulative stacking.** Runs **two** cumulative stacks (configurable
   metric `--stack-metric bytes|flops`, requiring positive savings so FP16
   predictors never increase 4-bit decode bytes, breaking cost ties by lower
   KL):
   - **`stack_all`**: all qualifying sublayers (honest for permanent static
     full-layer replacement), and
   - **`stack_stateless`**: **stateless sublayers only** (MoE / routed experts /
     MLP — the honest baseline for per-token dynamic skipping without touching
     KV cache or DeltaNet state).
7. **Report (`report.py`).** Reports **stateless vs. stateful separately** in
   the headline, tables, heatmaps, stack curves, and token-level overlap;
   adds a paired **Plato's Key A/B attribution** section (paired layer & token
   win rates, median relative ΔKL %, median ΔR², stratified by
   `stateless`/`stateful` and raw $R^2$ bucket to guard against Simpson's
   paradox, plus `plato_ab.png`); flags `state_preserved` caveats on stateful
   odd-position rows; plots pre-norm residual diagnostics (raw vs.
   base-RMS-normalized `f`, `erank`, `pr`, `f_exc`); and uses tie-aware
   Spearman rank correlation.

### 5.2 Stage 1.5: Apple Silicon / MLX Profiling & Sync Microbenchmark (`bench.py`)

Run **immediately after `check.py`** on the Mac Studio—before committing to a
long Stage 1 or Stage 2 run—to measure the actual hardware bottlenecks:

1. **Pipelined batch-1 decode baseline:** Populates real KV / DeltaNet caches
   at configurable prompt lengths (e.g., 256 and 2,048 tokens) and times
   single-token autoregressive decode with **1 `mx.eval` per token** (true
   tok/s and ms/token).
2. **Component decode breakdown:** Measures isolated component kernel time
   (using cached inputs and `mx.synchronize()` so sync overhead doesn't distort
   end-to-end pipelining) across:
   - Routed MoE experts (`switch_mlp` / `experts`),
   - Shared expert + router,
   - Gated DeltaNet layers,
   - QSA sparse attention layers (and Q/O vs. K/V split where inspectable),
   - Engram n-gram embedding lookup (layer 2),
   - Gated Residual / HyperConnections & norms,
   - LM head.
3. **Per-layer `mx.eval` branching overhead:** Directly measures the latency
   penalty of inserting a scalar host sync (`mx.eval(cond); bool(cond.item())`)
   every layer ($L$ syncs/token) vs. every 4 layers (Qwen4 macro-block boundary)
   vs. every 8 layers vs. 1 sync/token. This tells us quantitatively whether
   per-layer Python branching is viable or dead on arrival on Metal.
4. **Dynamic top-$k$ MoE microbenchmark:** Times routed `switch_mlp` layers at
   $k = 8, 4, 2, 1$ active experts vs. a small rank-64 bypass MLP, measuring the
   true bandwidth speedup of top-$k$ reduction vs. full routed-MoE skipping.

### 5.3 Stage 1.x candidates (optional follow-ups)

1. **Token-to-token straightness (from LeWM):** Mean cosine between consecutive
   deltas $v_t = y_{t+1} - y_t$ and $v_{t+1}$.
2. **Surprise vs. harm (from LeWM / Counterfactual WM):** Correlation between
   previous-token factual residual $\|r_{t-1}\|$ (and Gated DeltaNet's forget
   gate $\alpha_t$ jump!) and substitution KL at token $t$.

### 5.4 Decision gate to Stage 2

- **H1 quality gate:** At mean KL ≤ 0.05, **stateless** stacked substitutions
  replace ≥ 20% of stateless weight bytes (or FLOPs), **or** per-token analysis
  shows a large share of tokens are unaffected across many routed-MoE layers
  (confirming high-upside dynamic gating), across **both** WikiText-103 prose
  and Code.
- **Systems gate (`bench.py`):** Routed MoE (plus any skippable dense/QSA
  readout) accounts for a large enough fraction of batch-1 decode ms/token to
  yield meaningful wall-clock speedup after accounting for the measured sync
  overhead and LM head Amdahl ceiling.

---

## 6. Stage 2: joint predictor training, low-sync gating, and self-speculation

**Question:** With predictors trained jointly on exact downstream KL and a
low-sync gating or self-speculative execution path, how much real Mac Studio
decode wall-clock time is saved at fixed quality—and how does it compare with
and compose with Qwen4's native MTP? (H2)

### 6.1 Predictors & joint stochastic-substitution training

- **Target sublayers:** Focus first on **stateless routed MoE experts** (leaving
  `shared_expert`, Gated DeltaNet state updates, and QSA KV writes intact), and
  test two levels of approximation:
  1. **Full routed-MoE replacement:** small MLP predictor (one hidden layer,
     width swept over ≥3 sizes expecting a LeWM Table 6 knee, cost ≤ 10% of the
     active routed MoE bytes, dropout ≈ 0.1 per LeWM Table 9).
  2. **Dynamic top-$k$ reduction:** keep only top-$k'$ ($k' \in \{1, 2, 4\}$
     instead of $8$) experts + a cheap residual correction for the dropped
     $k - k'$ tail experts.
- **Inputs (ablated):** sublayer input $x_t$; **carried counterfactual
  residual** $r_{t-1} = y_{t-1} - \mu(x_{t-1})$ (zero-parameter hidden-context
  transport); Qwen4's **Layer-2 Engram n-gram embedding** (already fetched at
  negligible cost, free lexical feature); and $k$-layer-earlier residual state
  for macro-block jumps.
- **Training architecture — Joint stochastic-substitution training (NOT
  per-sublayer backprop):**
  - Training predictors one sublayer at a time through a 35B backbone is both
    prohibitively slow ($O(L)$ separate backbone runs) and brittle (predictors
    never experience upstream substitution errors during training).
  - Instead, attach **all targeted predictors simultaneously** to the **frozen**
    4-bit/8-bit 35B backbone (zero weight gradients or optimizer states for the
    35B parameters; use per-block **activation checkpointing** via
    `mx.checkpoint` so activation memory stays bounded).
  - Optional **Phase 2a fast warm-start:** initialize from Stage 1 closed-form
    fits (or short local regression on cached `(x, y)` pairs—warm-start only,
    since INTACT/LeWM prove MSE is the wrong final objective).
  - **Phase 2b joint KL training:** on each batch, independently substitute
    each targeted sublayer (per layer or per `(layer, token)`) with probability
    $p_l$ following a curriculum schedule (ramping $p_l$ from low to target
    skip rate, plus occasional all-targeted-substituted passes). A **single
    forward + backward pass** trains all predictors jointly while building
    **compounding-error robustness** across depth. Optimizer: **AdamW** (4.4).
- **Teacher cache & exact forward KL with explicit tail bucket:**
  - Precompute once on disk from the unmodified 35B teacher: for every token,
    store the top-$k$ token indices $I_k = \{i_1, \dots, i_k\}$ ($k = 64$ or
    $128$, `uint32`), their exact teacher probabilities $p_j = P(i_j)$ (or
    `log_softmax` log-probs in `fp16`/`bf16`), and the exact residual tail mass
    $p_{\text{tail}} = \max(1 - \sum_{j=1}^k p_j, \epsilon)$.
  - From the student's full-vocabulary logits $z$, compute exact student
    log-probabilities $\log q_j = z_{i_j} - \operatorname{lse}(z)$ and the
    student's **exact aggregated tail log-probability** without catastrophic
    cancellation by masking $I_k$ to $-\infty$:
    $$\log q_{\text{tail}} = \operatorname{logsumexp}_{v \notin I_k}(z_v) - \operatorname{logsumexp}_{v \in V}(z_v)$$
  - The exact coarse-grained $(k+1)$-bucket forward KL is:
    $$\text{KL}_{k+\text{tail}}(P \parallel Q_\theta) = \sum_{j=1}^k p_j (\log p_j - \log q_j) + p_{\text{tail}} (\log p_{\text{tail}} - \log q_{\text{tail}})$$
    By the data-processing inequality this is a strict, non-negative lower
    bound on full-vocab $\text{KL}(P \parallel Q_\theta)$ (tight whenever
    $p_{\text{tail}}$ is small) that explicitly penalizes probability leakage
    into wrong tail tokens. Dropping the constant teacher entropy term gives
    the simple cross-entropy loss
    $\mathcal{L}_{\text{KL}}(\theta) = -\sum_{j=1}^k p_j \log q_j - p_{\text{tail}} \log q_{\text{tail}}$.

### 6.2 Gating under Apple Silicon / MLX execution reality

**The per-layer CPU-GPU sync risk:** MLX relies on asynchronous Metal command
buffers and graph fusion (`mx.compile`). Calling `mx.eval(gate_score)` and
reading `.item()` to branch in Python at every layer forces 40+ host-device
stalls per generated token, flushing the GPU command pipeline and potentially
costing *more* than the sublayer weights skipped. (`bench.py` measures this
exact stall in Stage 1.5.)

Therefore Stage 2 designs around **low-sync or sync-free execution**:

1. **Multi-layer / macro-block skip plans (low sync):** Instead of gating every
   layer independently, predict a **token-level or macro-block skip plan** once
   after layer 2 (using the residual state + free Layer-2 Engram n-gram feature
   + previous token's surprise/error $r_{t-1}$ + DeltaNet forget-gate magnitude)
   or once per 4-layer Qwen4 macro-block (`[3×DeltaNet + 1×QSA]`). This reduces
   host syncs from 40/token to 1–10/token and maps cleanly to a small set of
   compiled MLX graphs.
2. **On-device MoE dynamic routing / "virtual cheap expert" (zero CPU sync):**
   Inside an MoE layer, the router already computes top-$k$ indices on-device
   and feeds MLX's `gather_mm` / `SwitchLinear`. Two sync-free GPU-side options:
   - **Dynamic top-$k$ truncation / expert-threshold routing:** drop low-weight
     tail experts on-device when router entropy is low (skipping unnecessary
     expert weight loads without waking the CPU).
   - **Virtual cheap expert:** append the cheap predictor as a low-cost
     "virtual expert" option (or fused Metal conditional kernel) so the GPU
     dispatches directly to either the predictor or the routed experts with
     zero host readback.
3. **CALM calibration:** Calibrate gate thresholds on held-out validation text
   (per domain) to meet target KL budgets (0.01 and 0.05 nats) and report the
   realized test-set KL and wall-clock tok/s.

### 6.3 Verification and Qwen4 MTP positioning (Guarded A / self-speculation)

Two inference modes, benchmarked directly against **unmodified decode** AND
against **Qwen4's native MTP speculative decoding baseline**:

1. **Exact self-speculation (batch-1 draft / batched verify):** Use the
   skipped-MoE / reduced-top-$k$ model (or compose `selfpred` with Qwen4's
   native MTP head!) to draft $K$ tokens cheaply at batch 1—where Apple Silicon
   is strictly bandwidth-bound and routed-MoE cache thrashing dominates—then
   verify all $K+1$ tokens in **one batched forward pass** of the unmodified
   35B model. Because batched verification reads each active expert once for
   multiple tokens (higher arithmetic intensity) and requires zero per-layer
   branching, this guarantees an **exact** unmodified output distribution while
   directly attacking Apple Silicon's batch-1 memory-bandwidth wall.
2. **Approximate gated decode:** Accept the low-sync gated model directly, with
   a cheap token-level trigger (e.g., output entropy spike or high surprise)
   that falls back to full verification on hard tokens.

### 6.4 Measurement and gate to Stage 3

- **Quality:** KL, $\Delta\text{NLL}$, top-1 on both WikiText-103 and Code,
  plus a compact downstream eval (e.g., GSM8K / HumanEval / MMLU subset) to
  catch failures hidden by average KL.
- **Cost:** FLOPs, active weight bytes/token, and **measured Mac Studio decode
  tok/s** against both unmodified Qwen4 and native-MTP Qwen4.
- **Gate to Stage 3:** Joint KL-trained predictors clearly beat Stage 1
  closed-form fits, and at least one low-sync or self-speculative path yields a
  measurable wall-clock speedup at KL ≤ 0.05 (or exact-distribution speedup over
  native MTP). If FLOP/byte savings do not convert to wall-clock speed, stop
  and fix the MLX kernel/sync path before any Stage 3 fine-tuning.

---

## 7. Stage 3: the self-predicting transformer

**Question:** Can light LoRA fine-tuning make the model's own computation more
predictable—expanding the routine share and wall-clock gain beyond Stage 2—
without collapsing its representations? (H3)

### 7.1 Architecture

- **LoRA adapters** ([arXiv 2106.09685](https://arxiv.org/abs/2106.09685)) on
  the base model, keeping weight updates small, low-memory, and reversible.
- **Stage 2 predictors and low-sync gates**, now trained jointly with the LoRA
  adapters.
- **Optional multi-depth macro-block predictors (H-JEPA):** predict across 2–3
  routed-MoE sublayers inside a 4-layer Qwen4 block, re-anchoring at QSA
  boundaries.

### 7.2 Losses, numerical fixes, and explicit gate gradient path

1. **Language modeling anchor ($\mathcal{L}_{\text{LM}}$):** Standard next-token
   NLL on mixed-domain text (prose + code), optionally paired with a light
   anchor $\text{KL}(P_{\text{base,frozen}} \parallel P_{\text{full}})$, so the
   full-compute model retains its capabilities.
2. **Self-prediction loss ($\mathcal{L}_{\text{selfpred}}$) with explicit
   stop-gradient:**
   $$\mathcal{L}_{\text{selfpred}} = \text{KL}_{k+\text{tail}}\!\big(\operatorname{sg}(P_{\text{full}}) \parallel P_{\text{gated}}\big)$$
   **Why `stop_gradient` on $P_{\text{full}}$ is mandatory:** Without
   $\operatorname{sg}(\cdot)$ on the full branch, LoRA adapters can trivially
   shrink KL by flattening/degrading $P_{\text{full}}$ toward a bad predictor.
   With $\operatorname{sg}(P_{\text{full}})$, gradients flow through the gated
   path ($y^{\text{real}}$, predictors, gates, and upstream LoRA adapters),
   rewarding the adapters for shaping intermediate states so cheap predictors
   match the full model's distribution.
3. **Explicit gate gradient path, spherical latent credit, & compute-budget incentive:**
   - **Spherical / square-root gate parameterization (`sphere_gate.py`):**
     When a gate routes among $K$ competing compute branches (e.g., `{full,
     top-2, rank64, skip}` or a virtual cheap expert) supervised only by
     downstream KL, credit is **latent**: any newly attached cheap branch
     initialized at small probability $\rho$ (to avoid disrupting the
     pretrained model at step 0) gets $O(\rho)$-damped under softmax/sigmoid
     and stalls. Parameterizing branch probabilities in **square-root
     coordinates on the sphere** of radius 2,
     $$p_k = \frac{u_k^2}{\|u\|^2 + \epsilon}, \qquad \|u\| = 2$$
     follows the Fisher–Rao natural gradient and revives newly viable cheap
     branches in $O(\log(1/\rho))$ steps instead of $O(1/\rho)$ (verified in
     `sphere_gate.py`).
   - **Straight-through discrete execution:** In the forward pass, discrete
     branch selection uses straight-through estimation
     $g_{l,t} = \text{one\_hot}(\arg\max_k p_k) + (p - \operatorname{sg}(p))$
     (or soft blend during warm-up):
     $$y^{\text{gated}}_{l,t} = \sum_{k=1}^K g_{l,t,k}\, y^{(k)}_{l,t}$$
     so the model experiences exact discrete substitution forward while
     natural-gradient-aligned gradients flow cleanly into gate parameters,
     predictors, and LoRA adapters.
   - **Byte-weighted skip-rate incentive ($\mathcal{L}_{\text{budget}}$):**
     Without an explicit sparsity term, gates minimize $\mathcal{L}_{\text{selfpred}}$
     by keeping $p_{\text{full}} \to 1$. Add a one-sided budget term weighted
     by each branch's decode byte cost $w_{l,k}$:
     $$\mathcal{L}_{\text{budget}} = \lambda_{\text{skip}} \cdot \operatorname{ReLU}\!\left(\rho_{\text{target}} - \text{saved\_byte\_frac}(\bar{p})\right)^2$$
   - **Entropic consolidation phase ($\lambda_{\text{cons}} H(\bar{p})$):**
     Following Astera Section 5, a brief final consolidation phase adds
     $\lambda_{\text{cons}} H(\bar{p})$ over the marginal skip-plan usage
     distribution $\bar{p}$ across each batch. This retires rarely used
     redundant skip plans while preserving KL, collapsing inference to a small
     set of compiled MLX graphs.
4. **Supply guard ($\mathcal{L}_{\text{guard}}$, numerically fixed SADL):**
   - **The collapse hazard:** Rewarded for predictable computation, LoRA
     adapters can cheat by compressing token distinctions in the residual
     stream so predictors have less to predict.
   - **Placement & frozen base-RMS normalization:** Read the **pre-norm residual
     stream** $H_l \in \mathbb{R}^{B \times d}$ (all streams for Qwen4's
     4-stream HyperConnections), never behind RMSNorm or BatchNorm. Before
     computing any statistics, divide elementwise by the **frozen base model's
     per-channel uncentered RMS** $s_l^{\text{base}}$ saved in Stage 1
     (`channel_rms.npz`):
     $$\tilde{H}_l = H_l \oslash s_l^{\text{base}}$$
     Because $s_l^{\text{base}}$ is a **frozen constant** (never recomputed from
     the fine-tuned batch), this equalizes the 2–5 massive-activation channels
     so they cannot drown out the other $d - 5$ channels, **without**
     re-introducing BatchNorm's mean-subtraction / variance-rescaling loophole.
   - **SVD-free differentiable spectral proxies (no `eigvalsh`/`svd` in the
     loss!):** Differentiating through eigendecomposition is slow ($O(d^3)$)
     and numerically unstable at degenerate eigenvalues. Keep exact `eigvalsh`
     `erank` strictly for detached monitoring, and use smooth SVD-free supply
     metrics on centered $\bar{H}_l = \tilde{H}_l - \mu(\tilde{H}_l)$:
     - **Option A — Participation Ratio + varying energy $f$:**
       $$f(\tilde{H}_l) = \frac{\|\bar{H}_l\|_F^2}{\|\tilde{H}_l\|_F^2 + \epsilon}, \qquad \operatorname{PR}(\tilde{H}_l) = \frac{\|\bar{H}_l\|_F^4}{\|\bar{H}_l \bar{H}_l^\top\|_F^2 + \epsilon}$$
       Uses only the small $B \times B$ Gram matrix $\bar{H}_l \bar{H}_l^\top$
       ($O(B^2 d)$), completely smooth and fast in MLX.
     - **Option B — SADL's Cholesky log-det excitation (MCR² normalized by
       uncentered energy, Eq. 3 of arXiv:2611.21596):**
       $$F_{\text{exc}}(\tilde{H}_l) = \frac{\log\det\!\left(I_B + \frac{\gamma}{B \, e_{\tilde{H}_l}} \bar{H}_l \bar{H}_l^\top\right)}{m \log(1 + \gamma d / m)}$$
       Strictly SPD for $\gamma > 0$, smooth via Cholesky on the $B \times B$
       Gram matrix, and simultaneously catches shared-component growth and
       spectral collapse in one scalar.
   - **One-sided base-referenced hinge:** Compare live supply $k_l$ against
     Stage 1's frozen base-model demand $q_l^{\text{base}}$:
     $$\mathcal{L}_{\text{guard}} = \lambda_{\text{guard}} \sum_l \left[\log\!\left(\frac{q_l^{\text{base}} + \epsilon}{k_l + \epsilon}\right)\right]_+^2$$
     Active *only* when the fine-tuned model's variation or spectral spread
     drops below the base model's natural level; zero gradient otherwise. Single
     hyperparameter $\lambda_{\text{guard}}$ tuned on a log grid (LeWM Fig. 16).
   - **Ablations:** (1) without $\mathcal{L}_{\text{guard}}$ (to verify whether
     collapse occurs and the guard prevents it), (2) Seq-VCR baseline, and (3)
     **Quotient-Guided Supply** (testing whether guarding only the KL-sensitive
     subspace allows greater safe compression of nuisance directions than
     unweighted supply).

### 7.3 Monitoring and success criteria

- Track per layer during training (detached, on frozen-RMS-normalized pre-norm
  residuals): `f`, exact `erank`, `PR`, `F_exc`, mean pairwise cosine,
  token-to-token straightness (watched, never regularized), byte-weighted
  routine share, KL to base model, and downstream benchmark accuracy.
- **Collapse alarm:** `f`, `erank`, `PR`, or `F_exc` falling below the base
  model's Stage 1 values, or routine share rising while downstream benchmark
  accuracy falls.
- **Success:** At the same quality budget, strictly higher stateless routine
  share and Mac Studio wall-clock tok/s than Stage 2's frozen-model result,
  with representation statistics at or above the base model's.

---

## 8. Risks and how each shows up

| Risk | Where it shows | Response |
|---|---|---|
| Stateful attention / DeltaNet skip false positive (real K/V or $S_t$ still written in parallel pass) | `odd`/`delta`/`cf_reuse` on stateful layers | Separate `stateful` vs. `stateless` everywhere; tag `state_preserved=True`; report `stack_stateless` separately; credit only read/output bytes for KV-attn per-token skip |
| Qwen4 unknown MLX block layout / 4-stream HyperConnections / Engram confound | `check.py` 2-level dump or untapped list | Inspect `check.py` output first; handle multi-stream residual shapes; compare against Qwen3-0.6B dense control |
| Per-layer `mx.eval` branching stalls Metal pipeline | `bench.py` sync microbenchmark | Switch to macro-block skip plans, on-device dynamic top-$k$ / virtual cheap expert, or batch-1 draft + batched verify |
| Routed MoE savings diluted by DeltaNet + LM head Amdahl ceiling | `bench.py` decode breakdown | Measure ceiling before Stage 2; compose with native MTP self-speculation to amortize both MoE and DeltaNet across $K+1$ verify tokens |
| Routine share small for crude Stage 1 linear predictors | Stage 1 headline | Check token-level distribution and R²-vs-KL before rejecting H1; proceed to Stage 2 only if per-token headroom or weak R²-vs-KL supports KL training |
| Errors compound when stacking | Stack curve > sum of single KLs | Joint stochastic-substitution training (6.1); short spans; batched verification (6.3) |
| FP16 predictors load more bytes than 4-bit sublayers | Negative `bytes_saved` | Gate stacking on `bytes_saved > 0` (`--stack-metric bytes`) |
| Massive activations drown out Stage 3 supply guard | Raw `f`/`erank` dominated by 2–5 channels | Normalize pre-norm residuals by frozen Stage 1 per-channel RMS $s_l^{\text{base}}$ (7.2) |
| SVD/`eigvalsh` slow or NaN in Stage 3 backward | Training step crash / stall | Use SVD-free `PR` or Cholesky $F_{\text{exc}}$ on $B \times B$ Gram matrix in loss; keep `eigvalsh` detached for monitoring |
| LoRA adapters cheat in Stage 3 by degrading $P_{\text{full}}$ or setting $g \to 0$ | Rising LM loss or zero skip rate | `stop_gradient` on $P_{\text{full}}$, byte-weighted skip-budget loss, and Hard-Concrete/STE gate gradient path (7.2) |
| Quantization or WikiText-only artifacts | 4-bit vs. BF16 or Prose vs. Code disagree | Always report Qwen3-0.6B 4-bit vs. BF16 control and Prose + Code + cross-domain evals |

## 9. Open decisions

1. Whether `mlx-lm` / `mlx-vlm` exposes Qwen4-35B-A3B's 4-stream
   HyperConnections and Layer-2 Engram module cleanly on first load (answered
   immediately by `check.py` on the Mac Studio).
2. Exact balance between **low-sync approximate gated decode** vs. **exact
   self-speculation composed with native MTP** (decided by `bench.py`'s sync
   overhead and MoE bandwidth numbers).
3. Whether Stage 3 includes the **Quotient-Guided Supply** ablation alongside
   standard frozen-RMS SADL.

## 10. Sources

Papers read in full (HTML/PDF/method specs): INTACT, SADL, LeWorldModel,
Counterfactual World Models. Abstracts / reviews read: LeJEPA, LeVJEPA, H-JEPA,
Short Hops Long Plans, GC-IDM / VC-IDM. Section 4.4 papers: abstracts read by a
survey agent. Qwen4-35B-A3B parameter/block breakdown verified from published
safetensors header counts and NeMo AutoModel documentation.

- INTACT: https://arxiv.org/abs/2607.26056, code https://github.com/zju3dv/INTACT-JEPA
- SADL: https://arxiv.org/abs/2611.21596, code https://github.com/zju3dv/SADL
- LeWorldModel: https://arxiv.org/abs/2603.19312
- LeJEPA: https://arxiv.org/abs/2511.08544
- LeVJEPA: https://arxiv.org/abs/2608.27395
- H-JEPA: https://arxiv.org/abs/2610.06805
- Counterfactual World Models: https://arxiv.org/abs/2611.24778
- Short Hops, Long Plans: https://arxiv.org/abs/2612.11606
- GC-IDM ("Latent geometry beyond search"): https://arxiv.org/abs/2605.08732
- VC-IDM ("Start-Controlled Evaluation of JEPA Controllers"): https://openreview.net/pdf?id=JbBZYd0r4j
- Seq-VCR: https://arxiv.org/abs/2411.02344
- MCR²: https://arxiv.org/abs/2006.08558
- Gated DeltaNet: https://arxiv.org/abs/2412.06464
- Hard-Concrete / $L_0$ gates (Louizos et al.): https://arxiv.org/abs/1712.01312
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
- LIFT: https://arxiv.org/abs/2609.38149
- LET: https://arxiv.org/abs/2602.05393
- Token Superposition: https://arxiv.org/abs/2605.06546
- Mixture-of-Loops: https://arxiv.org/abs/2611.34923
- Expert Threshold routing: https://arxiv.org/abs/2603.11535
- Variance-Adaptive Muon: https://arxiv.org/abs/2601.14603
- NVFP4 training: https://arxiv.org/abs/2509.25149
- Full-Stack FP4: https://arxiv.org/abs/2607.04422
- mlx-lm: https://github.com/ml-explore/mlx-lm
- Plato's Key (Hazy Research, Nov 2026): https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key
- Latent Credit Assignment: Gradient Descent on the Sphere Learns Plannable Cognitive Maps under Strong Aliasing (Astera Institute, Dec 2026, DOI: 10.82153/8n6a-3y34): https://thestacks.org/publications/gradient-descent-on-the-sphere-learns-cognitive-maps-under-strong-aliasing-01m88e4b9eg2g6mvyj5n4b22vr
- Qwen4-35B-A3B release & safetensors audit: https://huggingface.co/Qwen/Qwen4-35B-A3B, https://www.saliltrehan.com/post/qwen4-35b-a3b-architecture, https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/qwen/Qwen4-35B-A3B
