# Sublayer predictability: mlx-community/Qwen4-35B-A3B-4bit

- dataset / text: `code`
- eval tokens scored: 4088, baseline NLL 1.6799 nats/token
- tapped sublayers: 80 (40 stateless, 40 stateful; kinds: linear_attn[recurrent], mlp_routed[stateless], self_attn[kv_cache]), hidden size 2048, MoE active fraction 0.0312
- sublayer FLOPs/token: 4.69 G (stateless 2.06 G), LM head 1.02 G
- decode weight bytes loaded per token by tapped sublayers: 1.34 GB (stateless 0.61 GB)
- single-substitution budget: mean KL <= 0.01 (stack metric: `bytes`); unaffected token threshold KL < 0.01

## Headline

- no stack phase in this run

## One sublayer at a time

Median over layers of mean KL, and how many layers pass the budget. Stateful sublayers (`kv_cache`, `recurrent`) can only be replaced whole in static drop (`mode=all`); `MB/tok (per-tok)` lists the honest per-token skippable weight bytes (retaining KV writes / recurrent state).

| kind | state | MB static | MB per-tok | zero | mean | rank16 | rank16_scaled | proc16 | rank64 | rank64_scaled | proc64 | rank256 | rank256_scaled | proc256 | full | full_scaled | procrustes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| linear_attn | recurrent | 18.95 | 4.72 | 0.151 (0/30) | 0.134 (0/30) | 0.118 (0/30) | 0.146 (0/30) | 0.127 (0/30) | 0.104 (0/30) | 0.118 (0/30) | 0.121 (0/30) | 0.0985 (0/30) | 0.107 (0/30) | 0.119 (0/30) | 0.0914 (0/30) | 0.0959 (0/30) | 0.113 (0/30) |
| mlp_routed | stateless | 15.20 | 15.20 | 0.142 (0/40) | 0.149 (0/40) | 0.146 (0/40) | 0.183 (0/40) | 0.148 (0/40) | 0.146 (0/40) | 0.174 (0/40) | 0.154 (0/40) | 0.142 (0/40) | 0.172 (0/40) | 0.156 (0/40) | 0.141 (0/40) | 0.172 (0/40) | 0.184 (0/40) |
| self_attn | kv_cache | 16.08 | 14.16 | 0.105 (0/10) | 0.0889 (0/10) | 0.0855 (0/10) | 0.101 (0/10) | 0.088 (0/10) | 0.0825 (0/10) | 0.0916 (0/10) | 0.0889 (0/10) | 0.079 (0/10) | 0.0866 (0/10) | 0.0886 (0/10) | 0.0802 (0/10) | 0.0862 (0/10) | 0.0934 (0/10) |

Predictor FLOP cost as a fraction of the sublayer it replaces (median): zero 0.0%, mean 0.0%, rank16 0.2%, rank16_scaled 0.2%, proc16 0.2%, rank64 0.9%, rank64_scaled 0.9%, proc64 0.9%, rank256 3.8%, rank256_scaled 3.8%, proc256 3.8%, full 15.0%, full_scaled 15.0%, procrustes 15.0%

![KL by layer and predictor](figures/kl_heatmap.png)

## Does an accurate prediction mean a harmless one?

Tie-aware Spearman correlation between predictor R² and substitution KL: -0.21 (strongly negative = accuracy tracks harmlessness; weak = INTACT regime where KL training is needed).

![R2 vs KL](figures/r2_vs_kl.png)

## A/B attribution: scale shrinkage & orthogonal geometry (Plato's Key)

Matched-cost paired A/B comparisons at identical parameter count, FLOPs, and decode bytes:
- **Scale effect (`scaled` vs. `raw`)**: exact same subspace $W_r$, rescaled by Frobenius spread $s = \sqrt{\mathrm{tr}(\Sigma_Y)/\mathrm{tr}(\Sigma_{\hat{Y}})}$ to remove MSE norm shrinkage.
- **Geometry effect (`proc` vs. `scaled`)**: orthogonal Procrustes rotation vs. unconstrained linear map at identical cost and Frobenius spread.
- **Combined (`proc` vs. `raw`)**: directly tests *Plato's Key* Fig. 2b inside a single LLM's sublayers.

### Matched-cost summary (all tapped sublayers)

| tier | comparison | layer wins (B < A) | paired token wins | median ΔKL % | median ΔR² |
|---|---|---|---|---|---|
| rank16 | `rank16_scaled` vs `rank16` (scale) | 4/80 (5%) | 39.1% | +22.4% | -0.363 |
| rank16 | `proc16` vs `rank16_scaled` (geometry) | 69/80 (86%) | 48.8% | -12.6% | +0.275 |
| rank16 | `proc16` vs `rank16` (combined) | 9/80 (11%) | 42.1% | +5.5% | -0.091 |
| rank64 | `rank64_scaled` vs `rank64` (scale) | 4/80 (5%) | 39.6% | +16.1% | -0.238 |
| rank64 | `proc64` vs `rank64_scaled` (geometry) | 57/80 (71%) | 47.0% | -5.4% | +0.053 |
| rank64 | `proc64` vs `rank64` (combined) | 5/80 (6%) | 41.4% | +8.1% | -0.167 |
| rank256 | `rank256_scaled` vs `rank256` (scale) | 4/80 (5%) | 39.9% | +13.1% | -0.162 |
| rank256 | `proc256` vs `rank256_scaled` (geometry) | 39/80 (49%) | 45.4% | +0.3% | -0.146 |
| rank256 | `proc256` vs `rank256` (combined) | 1/80 (1%) | 40.4% | +12.1% | -0.278 |
| full | `full_scaled` vs `full` (scale) | 6/80 (8%) | 40.2% | +11.0% | -0.123 |
| full | `procrustes` vs `full_scaled` (geometry) | 5/80 (6%) | 41.9% | +8.5% | -0.277 |
| full | `procrustes` vs `full` (combined) | 1/80 (1%) | 38.1% | +26.5% | -0.409 |

### Scale-effect stratification (`scaled` vs `raw`, pooled across ranks)

| stratum | pairs | layer wins | paired token wins | median ΔKL % | median scale s |
|---|---|---|---|---|---|
| stateless | 160 | 0/160 (0%) | 37.8% | +23.8% | 2.09x |
| stateful | 160 | 18/160 (11%) | 41.6% | +10.0% | 1.65x |
| raw R² < 0.25 (low signal) | 125 | 0/125 (0%) | 37.2% | +26.1% | 2.48x |
| 0.25 <= raw R² < 0.60 | 177 | 11/177 (6%) | 40.9% | +11.0% | 1.64x |
| raw R² >= 0.60 (high signal) | 18 | 7/18 (39%) | 45.2% | +1.6% | 1.20x |

![Plato's Key A/B attribution](figures/plato_ab.png)

## Cheapest passing predictor per sublayer

| sublayer | state | predictor | mean KL | tokens unaffected | bytes saved | FLOPs saved | R² |
|---|---|---|---|---|---|---|---|
| L000.linear_attn | recurrent | none (best: full_scaled KL 0.870) | | 18.4% | | | 0.859 |
| L000.mlp_routed | stateless | none (best: full KL 0.244) | | 26.3% | | | 0.783 |
| L001.linear_attn | recurrent | none (best: full KL 0.451) | | 21.7% | | | 0.548 |
| L001.mlp_routed | stateless | none (best: full KL 0.139) | | 29.5% | | | 0.569 |
| L002.linear_attn | recurrent | none (best: full_scaled KL 0.231) | | 25.9% | | | 0.556 |
| L002.mlp_routed | stateless | none (best: full KL 0.134) | | 29.2% | | | 0.553 |
| L003.mlp_routed | stateless | none (best: full KL 0.136) | | 30.5% | | | 0.587 |
| L003.self_attn | kv_cache | none (best: full_scaled KL 0.113) | | 30.2% | | | 0.578 |
| L004.linear_attn | recurrent | none (best: procrustes KL 0.469) | | 22.6% | | | -0.136 |
| L004.mlp_routed | stateless | none (best: full KL 0.162) | | 29.5% | | | 0.501 |
| L005.linear_attn | recurrent | none (best: rank256 KL 0.152) | | 28.7% | | | 0.366 |
| L005.mlp_routed | stateless | none (best: rank256 KL 0.133) | | 30.4% | | | 0.312 |
| L006.linear_attn | recurrent | none (best: full KL 0.153) | | 28.4% | | | 0.610 |
| L006.mlp_routed | stateless | none (best: zero KL 0.135) | | 30.2% | | | -0.048 |
| L007.mlp_routed | stateless | none (best: zero KL 0.123) | | 29.7% | | | -0.034 |
| L007.self_attn | kv_cache | none (best: rank256 KL 0.079) | | 32.7% | | | 0.452 |
| L008.linear_attn | recurrent | none (best: full KL 0.074) | | 32.0% | | | 0.574 |
| L008.mlp_routed | stateless | none (best: rank16 KL 0.104) | | 31.5% | | | 0.095 |
| L009.linear_attn | recurrent | none (best: rank256 KL 0.077) | | 32.3% | | | 0.393 |
| L009.mlp_routed | stateless | none (best: rank256 KL 0.084) | | 31.0% | | | 0.261 |
| L010.linear_attn | recurrent | none (best: full KL 0.071) | | 33.6% | | | 0.564 |
| L010.mlp_routed | stateless | none (best: rank256 KL 0.101) | | 31.8% | | | 0.317 |
| L011.mlp_routed | stateless | none (best: rank64 KL 0.087) | | 31.6% | | | 0.437 |
| L011.self_attn | kv_cache | none (best: full KL 0.074) | | 32.6% | | | 0.617 |
| L012.linear_attn | recurrent | none (best: full KL 0.079) | | 34.0% | | | 0.508 |
| L012.mlp_routed | stateless | none (best: full KL 0.099) | | 30.3% | | | 0.365 |
| L013.linear_attn | recurrent | none (best: full KL 0.083) | | 31.9% | | | 0.404 |
| L013.mlp_routed | stateless | none (best: rank256 KL 0.122) | | 30.6% | | | 0.359 |
| L014.linear_attn | recurrent | none (best: rank256 KL 0.110) | | 30.9% | | | 0.495 |
| L014.mlp_routed | stateless | none (best: full KL 0.262) | | 25.6% | | | 0.517 |
| L015.mlp_routed | stateless | none (best: zero KL 0.144) | | 29.7% | | | -0.025 |
| L015.self_attn | kv_cache | none (best: full KL 0.077) | | 32.3% | | | 0.534 |
| L016.linear_attn | recurrent | none (best: rank256 KL 0.097) | | 32.2% | | | 0.389 |
| L016.mlp_routed | stateless | none (best: rank256 KL 0.116) | | 30.9% | | | 0.192 |
| L017.linear_attn | recurrent | none (best: full_scaled KL 0.100) | | 31.6% | | | 0.345 |
| L017.mlp_routed | stateless | none (best: full KL 0.108) | | 30.2% | | | 0.346 |
| L018.linear_attn | recurrent | none (best: full KL 0.089) | | 30.9% | | | 0.664 |
| L018.mlp_routed | stateless | none (best: full KL 0.151) | | 29.9% | | | 0.364 |
| L019.mlp_routed | stateless | none (best: zero KL 0.183) | | 27.9% | | | -0.034 |
| L019.self_attn | kv_cache | none (best: rank256 KL 0.208) | | 26.5% | | | 0.353 |
| L020.linear_attn | recurrent | none (best: rank64 KL 0.100) | | 31.8% | | | 0.295 |
| L020.mlp_routed | stateless | none (best: zero KL 0.139) | | 29.5% | | | -0.042 |
| L021.linear_attn | recurrent | none (best: full KL 0.057) | | 34.2% | | | 0.529 |
| L021.mlp_routed | stateless | none (best: rank256 KL 0.132) | | 29.8% | | | 0.213 |
| L022.linear_attn | recurrent | none (best: full KL 0.094) | | 31.6% | | | 0.524 |
| L022.mlp_routed | stateless | none (best: rank256 KL 0.104) | | 31.4% | | | 0.356 |
| L023.mlp_routed | stateless | none (best: full KL 0.098) | | 30.7% | | | 0.318 |
| L023.self_attn | kv_cache | none (best: full KL 0.073) | | 32.4% | | | 0.417 |
| L024.linear_attn | recurrent | none (best: rank256 KL 0.319) | | 26.0% | | | 0.442 |
| L024.mlp_routed | stateless | none (best: zero KL 0.206) | | 28.2% | | | -0.051 |
| L025.linear_attn | recurrent | none (best: full_scaled KL 0.059) | | 35.3% | | | 0.728 |
| L025.mlp_routed | stateless | none (best: mean KL 0.131) | | 31.2% | | | -0.000 |
| L026.linear_attn | recurrent | none (best: full KL 0.086) | | 32.3% | | | 0.549 |
| L026.mlp_routed | stateless | none (best: full KL 0.135) | | 30.4% | | | 0.408 |
| L027.mlp_routed | stateless | none (best: zero KL 0.163) | | 30.4% | | | -0.026 |
| L027.self_attn | kv_cache | none (best: full KL 0.037) | | 38.7% | | | 0.320 |
| L028.linear_attn | recurrent | none (best: rank64 KL 0.104) | | 33.4% | | | 0.379 |
| L028.mlp_routed | stateless | none (best: proc16 KL 0.191) | | 29.3% | | | 0.018 |
| L029.linear_attn | recurrent | none (best: full KL 0.071) | | 35.1% | | | 0.725 |
| L029.mlp_routed | stateless | none (best: mean KL 0.215) | | 29.0% | | | 0.000 |
| L030.linear_attn | recurrent | none (best: full KL 0.034) | | 41.2% | | | 0.687 |
| L030.mlp_routed | stateless | none (best: mean KL 0.160) | | 30.6% | | | -0.000 |
| L031.mlp_routed | stateless | none (best: mean KL 0.146) | | 32.8% | | | 0.000 |
| L031.self_attn | kv_cache | none (best: rank256 KL 0.073) | | 33.9% | | | 0.294 |
| L032.linear_attn | recurrent | none (best: rank256 KL 0.124) | | 33.2% | | | 0.310 |
| L032.mlp_routed | stateless | none (best: zero KL 0.109) | | 32.1% | | | -0.015 |
| L033.linear_attn | recurrent | none (best: full KL 0.088) | | 33.8% | | | 0.771 |
| L033.mlp_routed | stateless | none (best: zero KL 0.139) | | 30.7% | | | -0.017 |
| L034.linear_attn | recurrent | none (best: rank256 KL 0.057) | | 38.1% | | | 0.281 |
| L034.mlp_routed | stateless | none (best: mean KL 0.106) | | 33.2% | | | 0.000 |
| L035.mlp_routed | stateless | none (best: rank16 KL 0.102) | | 32.0% | | | 0.098 |
| L035.self_attn | kv_cache | none (best: mean KL 0.088) | | 34.1% | | | 0.000 |
| L036.linear_attn | recurrent | none (best: full KL 0.073) | | 34.0% | | | 0.591 |
| L036.mlp_routed | stateless | none (best: zero KL 0.157) | | 32.9% | | | -0.016 |
| L037.linear_attn | recurrent | none (best: full_scaled KL 0.080) | | 33.1% | | | 0.733 |
| L037.mlp_routed | stateless | none (best: mean KL 0.154) | | 33.5% | | | -0.000 |
| L038.linear_attn | recurrent | none (best: full KL 0.112) | | 33.2% | | | 0.421 |
| L038.mlp_routed | stateless | none (best: zero KL 0.123) | | 30.8% | | | -0.032 |
| L039.mlp_routed | stateless | none (best: zero KL 0.218) | | 22.3% | | | -0.049 |
| L039.self_attn | kv_cache | none (best: full KL 0.213) | | 29.8% | | | 0.513 |

## Token level: are the easy tokens the same everywhere?

- **All tapped sublayers** (80 sublayers, target `rank64`): 10th / 50th / 90th percentile unaffected = 0 / 28 / 44; mean pairwise Spearman rho = +0.50
- **Stateless sublayers only** (40 sublayers, target `rank64`): 10th / 50th / 90th percentile unaffected = 0 / 14 / 23; mean pairwise Spearman rho = +0.55

![per-token](figures/token_safe_hist.png)

**most routine positions** (stateless sublayers)

| replaceable | context | current token |
|---|---|---|
| 31/40 | …Id, title, output_dir=output_dir, merge=merge, | `,` |
| 30/40 | …, info_only=info_only)     elif sourceType == | ` ==` |
| 30/40 | …    elif 'bsd' in syst:         os = ' | ` '` |
| 29/40 | …         })     else:         # *nix  | ` ` |
| 29/40 | … 'r') as f:                 if 'microsoft' in | ` in` |
| 29/40 | … (r ^ (192 / e >> 6 & | ` &` |
| 29/40 | …f(r, 8) ^ data[255 & | ` &` |
| 29/40 | …_id']:                 # Download the stream                 stream_id = | ` =` |
| 29/40 | … log.wtf('[Failed] Cannot extract video source.')             | `           ` |
| 29/40 | …_id}?r={random_num}".format(video_id=video_id | `_id` |
| 29/40 | …3         try:             with open('/proc/version', | `',` |
| 29/40 | …auto']:         try:             real_url = info[ | `[` |
| 29/40 | …_right_shitf(r, 8) ^ data[2 | `2` |
| 29/40 | …Windows/issues/423         try:             with | ` with` |
| 28/40 | … = unsigned_right_shitf(r, 8) ^ data | ` data` |

**least routine positions** (stateless sublayers)

| replaceable | context | current token |
|---|---|---|
| 0/40 | …    """str->dict     Information for CKPlayer API content | ` content` |
| 0/40 | …merge, info_only=info_only)  def sprint(text, | `,` |
| 0/40 | …, info_only=info_only)  def sprint(text, * | ` *` |
| 0/40 | …info_only)  def sprint(text, *colors):     | `   ` |
| 0/40 | …)  def sprint(text, *colors):     """Format | `Format` |
| 0/40 | …def sprint(text, *colors):     """Format text with | ` with` |
| 0/40 | …(text, *colors):     """Format text with color or | ` or` |
| 0/40 | …, *colors):     """Format text with color or other | ` other` |
| 0/40 | … *colors):     """Format text with color or other effects | ` effects` |
| 0/40 | …colors):     """Format text with color or other effects into | ` into` |
| 0/40 | …0]['_text'].strip() for i in dictified[' | `['` |
| 0/40 | …'][0]['_text'].strip() for i in dictified | `ified` |
| 0/40 | … text with color or other effects into ANSI escaped string."""     | `   ` |
| 0/40 | … with color or other effects into ANSI escaped string."""     return | ` return` |
| 0/40 | …file'][0]['_text'].strip() for i in dict | ` dict` |

## Sublayer input/output shared component and rank

Medians over layers. Note: sublayer inputs sit *after* block RMSNorm; use the pre-norm section above for Stage 3 residual-stream references.

| kind | f in | f out | erank in | erank out | PR out | F_exc out | cos out |
|---|---|---|---|---|---|---|---|
| linear_attn | 0.809 | 0.749 | 794.6 | 467.6 | 170.3 | 0.545 | 0.266 |
| mlp_routed | 0.744 | 0.970 | 937.9 | 1076.7 | 382.7 | 0.815 | 0.033 |
| self_attn | 0.758 | 0.732 | 767.6 | 595.8 | 188.9 | 0.546 | 0.286 |

![shared component by layer](figures/shared_component.png)

Tie-aware Spearman correlation between output `f` and constant (`mean`) predictor KL: -0.08.

## Counterfactual Residual Reuse & anchored delta vs. from-scratch (odd positions)

All rows below replace the sublayer output at odd positions only and score those positions:
- `full@odd`: factual linear predictor $\mu(x_t)$ from scratch.
- `cf_*@odd`: **Counterfactual Residual Reuse** (arXiv:2611.24778 Eq. 6), $\hat{y}_t = \mu(x_t) + (y_{t-1} - \mu(x_{t-1}))$ using the factual predictor with zero extra params.
- `delta_*@odd`: difference-fitted $\hat{y}_t = y_{t-1} + W(x_t - x_{t-1}) + b$.

> [!NOTE]
> Rows marked `state_preserved` are stateful (`kv_cache` / `recurrent`): in the parallel eval pass, their real KV writes / recurrent state updates still ran on odd positions.

| kind | state | full@odd | cf_rank64@odd | cf_full@odd | delta_copy@odd | delta_rank64@odd | delta_full@odd |
|---|---|---|---|---|---|---|---|
| linear_attn | recurrent (state_preserved) | 0.066 | 0.0649 (beats 11/30) | 0.0602 (beats 17/30) | 0.0811 (beats 6/30) | 0.0619 (beats 13/30) | 0.0601 (beats 20/30) |
| mlp_routed | stateless | 0.0987 | 0.109 (beats 6/40) | 0.108 (beats 3/40) | 0.111 (beats 8/40) | 0.108 (beats 6/40) | 0.11 (beats 4/40) |
| self_attn | kv_cache (state_preserved) | 0.0622 | 0.0598 (beats 5/10) | 0.0608 (beats 6/10) | 0.0669 (beats 4/10) | 0.0607 (beats 6/10) | 0.0599 (beats 5/10) |
