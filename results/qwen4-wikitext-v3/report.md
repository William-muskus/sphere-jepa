# Sublayer predictability: mlx-community/Qwen4-35B-A3B-4bit

- dataset / text: `wikitext`
- eval tokens scored: 4088, baseline NLL 2.4700 nats/token
- tapped sublayers: 16 (subset of 80 total) (8 stateless, 8 stateful; kinds: linear_attn[recurrent], mlp_routed[stateless], self_attn[kv_cache]), hidden size 2048, MoE active fraction 0.0312
- sublayer FLOPs/token: 4.69 G (stateless 2.06 G), LM head 1.02 G
- decode weight bytes loaded per token by tapped sublayers: 1.34 GB (stateless 0.61 GB)
- single-substitution budget: mean KL <= 0.01 (stack metric: `bytes`); unaffected token threshold KL < 0.01

## Headline

- no stack phase in this run

## One sublayer at a time

Median over layers of mean KL, and how many layers pass the budget. Stateful sublayers (`kv_cache`, `recurrent`) can only be replaced whole in static drop (`mode=all`); `MB/tok (per-tok)` lists the honest per-token skippable weight bytes (retaining KV writes / recurrent state).

| kind | state | MB static | MB per-tok | zero | mean | rank16 | rank16_scaled | proc16 | rank64 | rank64_scaled | proc64 | rank256 | rank256_scaled | proc256 | full | full_scaled | procrustes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| linear_attn | recurrent | 18.95 | 4.72 | 0.512 (0/6) | 0.401 (0/6) | 0.241 (0/6) | 0.247 (0/6) | 0.288 (0/6) | 0.174 (0/6) | 0.195 (0/6) | 0.22 (0/6) | 0.148 (0/6) | 0.156 (0/6) | 0.2 (0/6) | 0.129 (0/6) | 0.13 (0/6) | 0.173 (0/6) |
| mlp_routed | stateless | 15.20 | 15.20 | 0.166 (0/8) | 0.177 (0/8) | 0.154 (0/8) | 0.196 (0/8) | 0.164 (0/8) | 0.143 (0/8) | 0.171 (0/8) | 0.161 (0/8) | 0.132 (0/8) | 0.159 (0/8) | 0.161 (0/8) | 0.128 (0/8) | 0.151 (0/8) | 0.166 (0/8) |
| self_attn | kv_cache | 16.08 | 14.16 | 0.334 (0/2) | 0.185 (0/2) | 0.133 (0/2) | 0.135 (0/2) | 0.146 (0/2) | 0.112 (0/2) | 0.115 (0/2) | 0.139 (0/2) | 0.105 (0/2) | 0.106 (0/2) | 0.123 (0/2) | 0.104 (0/2) | 0.102 (0/2) | 0.124 (0/2) |

Predictor FLOP cost as a fraction of the sublayer it replaces (median): zero 0.0%, mean 0.0%, rank16 0.2%, rank16_scaled 0.2%, proc16 0.2%, rank64 0.9%, rank64_scaled 0.9%, proc64 0.9%, rank256 3.8%, rank256_scaled 3.8%, proc256 3.8%, full 15.0%, full_scaled 15.0%, procrustes 15.0%

![KL by layer and predictor](figures/kl_heatmap.png)

## Does an accurate prediction mean a harmless one?

Tie-aware Spearman correlation between predictor R² and substitution KL: -0.04 (strongly negative = accuracy tracks harmlessness; weak = INTACT regime where KL training is needed).

![R2 vs KL](figures/r2_vs_kl.png)

## A/B attribution: scale shrinkage & orthogonal geometry (Plato's Key)

Matched-cost paired A/B comparisons at identical parameter count, FLOPs, and decode bytes:
- **Scale effect (`scaled` vs. `raw`)**: exact same subspace $W_r$, rescaled by Frobenius spread $s = \sqrt{\mathrm{tr}(\Sigma_Y)/\mathrm{tr}(\Sigma_{\hat{Y}})}$ to remove MSE norm shrinkage.
- **Geometry effect (`proc` vs. `scaled`)**: orthogonal Procrustes rotation vs. unconstrained linear map at identical cost and Frobenius spread.
- **Combined (`proc` vs. `raw`)**: directly tests *Plato's Key* Fig. 2b inside a single LLM's sublayers.

### Matched-cost summary (all tapped sublayers)

| tier | comparison | layer wins (B < A) | paired token wins | median ΔKL % | median ΔR² |
|---|---|---|---|---|---|
| rank16 | `rank16_scaled` vs `rank16` (scale) | 3/16 (19%) | 35.9% | +20.8% | -0.287 |
| rank16 | `proc16` vs `rank16_scaled` (geometry) | 10/16 (62%) | 54.3% | -8.5% | +0.145 |
| rank16 | `proc16` vs `rank16` (combined) | 1/16 (6%) | 38.8% | +10.1% | -0.116 |
| rank64 | `rank64_scaled` vs `rank64` (scale) | 2/16 (12%) | 35.9% | +16.4% | -0.178 |
| rank64 | `proc64` vs `rank64_scaled` (geometry) | 8/16 (50%) | 47.4% | -0.5% | -0.012 |
| rank64 | `proc64` vs `rank64` (combined) | 0/16 (0%) | 33.3% | +19.0% | -0.183 |
| rank256 | `rank256_scaled` vs `rank256` (scale) | 5/16 (31%) | 38.2% | +6.1% | -0.120 |
| rank256 | `proc256` vs `rank256_scaled` (geometry) | 4/16 (25%) | 42.2% | +7.7% | -0.186 |
| rank256 | `proc256` vs `rank256` (combined) | 0/16 (0%) | 31.6% | +18.3% | -0.278 |
| full | `full_scaled` vs `full` (scale) | 4/16 (25%) | 38.5% | +5.9% | -0.083 |
| full | `procrustes` vs `full_scaled` (geometry) | 1/16 (6%) | 34.8% | +16.8% | -0.309 |
| full | `procrustes` vs `full` (combined) | 0/16 (0%) | 28.2% | +39.0% | -0.430 |

### Scale-effect stratification (`scaled` vs `raw`, pooled across ranks)

| stratum | pairs | layer wins | paired token wins | median ΔKL % | median scale s |
|---|---|---|---|---|---|
| stateless | 32 | 2/32 (6%) | 32.8% | +23.7% | 1.95x |
| stateful | 32 | 12/32 (38%) | 41.4% | +3.7% | 1.45x |
| raw R² < 0.25 (low signal) | 18 | 0/18 (0%) | 28.8% | +26.9% | 2.50x |
| 0.25 <= raw R² < 0.60 | 38 | 10/38 (26%) | 38.7% | +7.7% | 1.57x |
| raw R² >= 0.60 (high signal) | 8 | 4/8 (50%) | 48.3% | +0.3% | 1.19x |

![Plato's Key A/B attribution](figures/plato_ab.png)

## Cheapest passing predictor per sublayer

| sublayer | state | predictor | mean KL | tokens unaffected | bytes saved | FLOPs saved | R² |
|---|---|---|---|---|---|---|---|
| L000.linear_attn | recurrent | none (best: full KL 1.082) | | 9.1% | | | 0.859 |
| L000.mlp_routed | stateless | none (best: full KL 0.204) | | 18.4% | | | 0.713 |
| L001.linear_attn | recurrent | none (best: full KL 0.230) | | 17.6% | | | 0.502 |
| L001.mlp_routed | stateless | none (best: full_scaled KL 0.159) | | 20.2% | | | 0.308 |
| L002.linear_attn | recurrent | none (best: full_scaled KL 0.201) | | 17.4% | | | 0.443 |
| L002.mlp_routed | stateless | none (best: full KL 0.151) | | 21.2% | | | 0.379 |
| L003.mlp_routed | stateless | none (best: full KL 0.134) | | 22.2% | | | 0.395 |
| L003.self_attn | kv_cache | none (best: full_scaled KL 0.110) | | 23.5% | | | 0.562 |
| L036.linear_attn | recurrent | none (best: full KL 0.048) | | 39.7% | | | 0.585 |
| L036.mlp_routed | stateless | none (best: mean KL 0.119) | | 31.0% | | | 0.000 |
| L037.linear_attn | recurrent | none (best: full_scaled KL 0.046) | | 38.1% | | | 0.737 |
| L037.mlp_routed | stateless | none (best: rank256 KL 0.072) | | 39.5% | | | 0.196 |
| L038.linear_attn | recurrent | none (best: full KL 0.050) | | 38.1% | | | 0.511 |
| L038.mlp_routed | stateless | none (best: full KL 0.089) | | 29.3% | | | 0.310 |
| L039.mlp_routed | stateless | none (best: full KL 0.114) | | 21.0% | | | 0.457 |
| L039.self_attn | kv_cache | none (best: full KL 0.090) | | 55.8% | | | 0.630 |

## Token level: are the easy tokens the same everywhere?

- **All tapped sublayers** (16 sublayers, target `rank64`): 10th / 50th / 90th percentile unaffected = 0 / 1 / 13; mean pairwise Spearman rho = +0.61
- **Stateless sublayers only** (8 sublayers, target `rank64`): 10th / 50th / 90th percentile unaffected = 0 / 1 / 7; mean pairwise Spearman rho = +0.66

![per-token](figures/token_safe_hist.png)

**most routine positions** (stateless sublayers)

| replaceable | context | current token |
|---|---|---|
| 8/8 | … of The Bill , as character " Connor Price " . In  | ` ` |
| 8/8 | …   = = = Television = = =   = = = Theatre | ` Theatre` |
| 8/8 | … In 2000 Boulter had a guest @- | `-` |
| 8/8 | … 'an . In the autumn , his youngest son , Du Z | ` Z` |
| 8/8 | …   In 2000 Boulter had a guest @ | ` @` |
| 8/8 | … = = =   = = = Theatre = = =   = | ` =` |
| 8/8 | … – 2005 = = =   In 2 | `2` |
| 8/8 | …0 – 2005 = = =   In  | ` ` |
| 8/8 | … particular to Du Fu , arguing that the variety of the poet ' | ` '` |
| 8/8 | … = = = Television = = =   = = = Theatre = | ` =` |
| 8/8 | … 2000 – 2005 = = | ` =` |
| 8/8 | … =   = = = 2000 – 2 | `2` |
| 8/8 | … recurring role in ten episodes of the television series Casualty in  | ` ` |
| 8/8 | … .   = = Career = =   = = = 2 | `2` |
| 8/8 | … used for more limited poets .   = = = Early years = | ` =` |

**least routine positions** (stateless sublayers)

| replaceable | context | current token |
|---|---|---|
| 0/8 | … expressed truisms enabled his installation as the central figure of Chinese | ` Chinese` |
| 0/8 | … initially he was little @-@ known to other writers , his | ` his` |
| 0/8 | … Although initially he was little @-@ known to other writers , | ` ,` |
| 0/8 | … I know such suffering , the common man must surely be rattled | `led` |
| 0/8 | … .   Although initially he was little @-@ known to other | ` other` |
| 0/8 | … unrest .   Although initially he was little @-@ known to | ` to` |
| 0/8 | … know such suffering , the common man must surely be rattled by | ` by` |
| 0/8 | … almost constant unrest .   Although initially he was little @-@ | `@` |
| 0/8 | … such suffering , the common man must surely be rattled by the | ` the` |
| 0/8 | … a time of almost constant unrest .   Although initially he was little | ` little` |
| 0/8 | … were a time of almost constant unrest .   Although initially he was | ` was` |
| 0/8 | … years were a time of almost constant unrest .   Although initially he | ` he` |
| 0/8 | …5 years were a time of almost constant unrest .   Although initially | ` initially` |
| 0/8 | …15 years were a time of almost constant unrest .   Although | ` Although` |
| 0/8 | … 15 years were a time of almost constant unrest .   | `  ` |

## Sublayer input/output shared component and rank

Medians over layers. Note: sublayer inputs sit *after* block RMSNorm; use the pre-norm section above for Stage 3 residual-stream references.

| kind | f in | f out | erank in | erank out | PR out | F_exc out | cos out |
|---|---|---|---|---|---|---|---|
| linear_attn | 0.790 | 0.591 | 669.0 | 371.2 | 126.5 | 0.401 | 0.419 |
| mlp_routed | 0.659 | 0.951 | 913.4 | 920.6 | 278.4 | 0.802 | 0.055 |
| self_attn | 0.710 | 0.447 | 729.0 | 326.3 | 72.0 | 0.372 | 0.578 |

![shared component by layer](figures/shared_component.png)

Tie-aware Spearman correlation between output `f` and constant (`mean`) predictor KL: -0.36.

## Counterfactual Residual Reuse & anchored delta vs. from-scratch (odd positions)

All rows below replace the sublayer output at odd positions only and score those positions:
- `full@odd`: factual linear predictor $\mu(x_t)$ from scratch.
- `cf_*@odd`: **Counterfactual Residual Reuse** (arXiv:2611.24778 Eq. 6), $\hat{y}_t = \mu(x_t) + (y_{t-1} - \mu(x_{t-1}))$ using the factual predictor with zero extra params.
- `delta_*@odd`: difference-fitted $\hat{y}_t = y_{t-1} + W(x_t - x_{t-1}) + b$.

> [!NOTE]
> Rows marked `state_preserved` are stateful (`kv_cache` / `recurrent`): in the parallel eval pass, their real KV writes / recurrent state updates still ran on odd positions.

| kind | state | full@odd | cf_rank64@odd | cf_full@odd | delta_copy@odd | delta_rank64@odd | delta_full@odd |
|---|---|---|---|---|---|---|---|
| linear_attn | recurrent (state_preserved) | 0.0935 | 0.117 (beats 0/6) | 0.0935 (beats 1/6) | 0.287 (beats 0/6) | 0.108 (beats 1/6) | 0.0858 (beats 2/6) |
| mlp_routed | stateless | 0.116 | 0.146 (beats 0/8) | 0.143 (beats 0/8) | 0.185 (beats 0/8) | 0.149 (beats 0/8) | 0.14 (beats 0/8) |
| self_attn | kv_cache (state_preserved) | 0.0852 | 0.12 (beats 0/2) | 0.106 (beats 1/2) | 0.171 (beats 0/2) | 0.117 (beats 0/2) | 0.106 (beats 1/2) |
