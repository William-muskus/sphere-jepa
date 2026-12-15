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
| linear_attn | recurrent | 18.95 | 4.72 | 0.52 (0/6) | 0.409 (0/6) | 0.25 (0/6) | 0.256 (0/6) | 0.295 (0/6) | 0.182 (0/6) | 0.203 (0/6) | 0.228 (0/6) | 0.157 (0/6) | 0.165 (0/6) | 0.208 (0/6) | 0.138 (0/6) | 0.14 (0/6) | 0.182 (0/6) |
| mlp_routed | stateless | 15.20 | 15.20 | 0.174 (0/8) | 0.185 (0/8) | 0.162 (0/8) | 0.204 (0/8) | 0.172 (0/8) | 0.151 (0/8) | 0.18 (0/8) | 0.169 (0/8) | 0.141 (0/8) | 0.167 (0/8) | 0.169 (0/8) | 0.137 (0/8) | 0.16 (0/8) | 0.175 (0/8) |
| self_attn | kv_cache | 16.08 | 14.16 | 0.341 (0/2) | 0.193 (0/2) | 0.142 (0/2) | 0.144 (0/2) | 0.155 (0/2) | 0.122 (0/2) | 0.124 (0/2) | 0.148 (0/2) | 0.115 (0/2) | 0.116 (0/2) | 0.132 (0/2) | 0.113 (0/2) | 0.111 (0/2) | 0.133 (0/2) |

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
| rank16 | `rank16_scaled` vs `rank16` (scale) | 3/16 (19%) | 39.7% | +20.4% | -0.287 |
| rank16 | `proc16` vs `rank16_scaled` (geometry) | 10/16 (62%) | 50.2% | -8.0% | +0.145 |
| rank16 | `proc16` vs `rank16` (combined) | 1/16 (6%) | 41.0% | +9.4% | -0.116 |
| rank64 | `rank64_scaled` vs `rank64` (scale) | 2/16 (12%) | 39.7% | +15.5% | -0.178 |
| rank64 | `proc64` vs `rank64_scaled` (geometry) | 8/16 (50%) | 45.3% | -0.4% | -0.012 |
| rank64 | `proc64` vs `rank64` (combined) | 0/16 (0%) | 37.4% | +17.5% | -0.183 |
| rank256 | `rank256_scaled` vs `rank256` (scale) | 5/16 (31%) | 41.7% | +5.5% | -0.120 |
| rank256 | `proc256` vs `rank256_scaled` (geometry) | 4/16 (25%) | 42.6% | +7.0% | -0.186 |
| rank256 | `proc256` vs `rank256` (combined) | 0/16 (0%) | 36.9% | +16.5% | -0.278 |
| full | `full_scaled` vs `full` (scale) | 4/16 (25%) | 41.7% | +5.4% | -0.083 |
| full | `procrustes` vs `full_scaled` (geometry) | 1/16 (6%) | 38.5% | +14.7% | -0.309 |
| full | `procrustes` vs `full` (combined) | 0/16 (0%) | 34.1% | +35.0% | -0.430 |

### Scale-effect stratification (`scaled` vs `raw`, pooled across ranks)

| stratum | pairs | layer wins | paired token wins | median ΔKL % | median scale s |
|---|---|---|---|---|---|
| stateless | 32 | 2/32 (6%) | 38.2% | +22.5% | 1.95x |
| stateful | 32 | 12/32 (38%) | 43.2% | +3.2% | 1.45x |
| raw R² < 0.25 (low signal) | 18 | 0/18 (0%) | 36.0% | +23.8% | 2.50x |
| 0.25 <= raw R² < 0.60 | 38 | 10/38 (26%) | 41.5% | +7.0% | 1.57x |
| raw R² >= 0.60 (high signal) | 8 | 4/8 (50%) | 47.2% | +0.1% | 1.19x |

![Plato's Key A/B attribution](figures/plato_ab.png)

## Cheapest passing predictor per sublayer

| sublayer | state | predictor | mean KL | tokens unaffected | bytes saved | FLOPs saved | R² |
|---|---|---|---|---|---|---|---|
| L000.linear_attn | recurrent | none (best: full KL 1.089) | | 6.6% | | | 0.859 |
| L000.mlp_routed | stateless | none (best: full KL 0.213) | | 13.8% | | | 0.713 |
| L001.linear_attn | recurrent | none (best: full KL 0.238) | | 13.2% | | | 0.502 |
| L001.mlp_routed | stateless | none (best: full_scaled KL 0.167) | | 15.8% | | | 0.308 |
| L002.linear_attn | recurrent | none (best: full_scaled KL 0.210) | | 12.6% | | | 0.443 |
| L002.mlp_routed | stateless | none (best: full KL 0.160) | | 15.0% | | | 0.379 |
| L003.mlp_routed | stateless | none (best: full KL 0.143) | | 16.8% | | | 0.395 |
| L003.self_attn | kv_cache | none (best: full_scaled KL 0.119) | | 17.7% | | | 0.562 |
| L036.linear_attn | recurrent | none (best: full KL 0.059) | | 25.6% | | | 0.585 |
| L036.mlp_routed | stateless | none (best: mean KL 0.128) | | 21.7% | | | 0.000 |
| L037.linear_attn | recurrent | none (best: full_scaled KL 0.056) | | 26.4% | | | 0.737 |
| L037.mlp_routed | stateless | none (best: rank256 KL 0.082) | | 25.7% | | | 0.196 |
| L038.linear_attn | recurrent | none (best: full KL 0.060) | | 27.2% | | | 0.511 |
| L038.mlp_routed | stateless | none (best: full KL 0.098) | | 22.2% | | | 0.310 |
| L039.mlp_routed | stateless | none (best: zero KL 0.123) | | 15.0% | | | -0.059 |
| L039.self_attn | kv_cache | none (best: full KL 0.100) | | 33.3% | | | 0.630 |

## Token level: are the easy tokens the same everywhere?

- **All tapped sublayers** (16 sublayers, target `rank64`): 10th / 50th / 90th percentile unaffected = 0 / 2 / 8; mean pairwise Spearman rho = +0.43
- **Stateless sublayers only** (8 sublayers, target `rank64`): 10th / 50th / 90th percentile unaffected = 0 / 1 / 4; mean pairwise Spearman rho = +0.48

![per-token](figures/token_safe_hist.png)

**most routine positions** (stateless sublayers)

| replaceable | context | current token |
|---|---|---|
| 8/8 | … ) was a prominent Chinese poet of the Tang dynasty . Along with | ` with` |
| 8/8 | …   In the autumn of 744 , he met Li | ` Li` |
| 7/8 | … financially and employed him as his unofficial secretary .   In March  | ` ` |
| 7/8 | … as character " Jimmy Dearden " . He appeared on the television | ` television` |
| 7/8 | … it gave him a living example of the reclusive poet @- | `-` |
| 7/8 | … landed a role as " Craig " in the episode " Teddy ' | ` '` |
| 7/8 | … particular to Du Fu , arguing that the variety of the poet ' | ` '` |
| 7/8 | … it altogether " . Stephen Owen suggests a third factor particular to Du | ` Du` |
| 7/8 | … Du subsequently based himself in Sichuan for most of the next five | ` five` |
| 7/8 | … .   = = Filmography = =   = = = Film | ` Film` |
| 7/8 | … winds .   In 756 , Emperor Xuanz | `z` |
| 7/8 | … Judge John Deed in 2002 . In  | ` ` |
| 7/8 | …ictions of his life at " thatched hut " . In  | ` ` |
| 7/8 | …1 at the Royal Court Theatre . A review of Boulter ' | ` '` |
| 7/8 | … following its recapture by government forces . However , his advice continued | ` continued` |

**least routine positions** (stateless sublayers)

| replaceable | context | current token |
|---|---|---|
| 0/8 | … expressed truisms enabled his installation as the central figure of Chinese | ` Chinese` |
| 0/8 | … the suffering of others in his poetry instead of dwelling upon his own | ` own` |
| 0/8 | … in his poetry instead of dwelling upon his own misfortunes . | ` .` |
| 0/8 | … Chinese poet of the Tang dynasty . Along with Li Bai ( Li | ` Li` |
| 0/8 | … prominent Chinese poet of the Tang dynasty . Along with Li Bai ( | ` (` |
| 0/8 | … poetry instead of dwelling upon his own misfortunes . Du Fu | ` Fu` |
| 0/8 | … instead of dwelling upon his own misfortunes . Du Fu wrote | ` wrote` |
| 0/8 | … dwelling upon his own misfortunes . Du Fu wrote :   | `  ` |
| 0/8 | …70 ) was a prominent Chinese poet of the Tang dynasty . | ` .` |
| 0/8 | …770 ) was a prominent Chinese poet of the Tang dynasty | ` dynasty` |
| 0/8 | … upon his own misfortunes . Du Fu wrote :   Bro | ` Bro` |
| 0/8 | … his own misfortunes . Du Fu wrote :   Brooding | `oding` |
| 0/8 | … own misfortunes . Du Fu wrote :   Brooding on | ` on` |
| 0/8 | … misfortunes . Du Fu wrote :   Brooding on what | ` what` |
| 0/8 | …fortunes . Du Fu wrote :   Brooding on what I | ` I` |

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
| linear_attn | recurrent (state_preserved) | 0.103 | 0.125 (beats 0/6) | 0.102 (beats 1/6) | 0.295 (beats 0/6) | 0.117 (beats 1/6) | 0.095 (beats 2/6) |
| mlp_routed | stateless | 0.124 | 0.155 (beats 0/8) | 0.152 (beats 0/8) | 0.194 (beats 0/8) | 0.158 (beats 0/8) | 0.148 (beats 0/8) |
| self_attn | kv_cache (state_preserved) | 0.0954 | 0.129 (beats 0/2) | 0.116 (beats 1/2) | 0.18 (beats 0/2) | 0.127 (beats 0/2) | 0.115 (beats 1/2) |
