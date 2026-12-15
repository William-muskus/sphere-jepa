# Sublayer predictability: mlx-community/Qwen4-35B-A3B-4bit

- dataset / text: `wikitext`
- eval tokens scored: 4088, baseline NLL 2.4700 nats/token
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
| linear_attn | recurrent | 18.95 | 4.72 | 0.151 (0/30) | 0.138 (0/30) | 0.109 (0/30) | 0.146 (0/30) | 0.129 (0/30) | 0.0972 (0/30) | 0.113 (0/30) | 0.112 (0/30) | 0.0901 (0/30) | 0.0995 (0/30) | 0.106 (0/30) | 0.0858 (0/30) | 0.0943 (0/30) | 0.106 (0/30) |
| mlp_routed | stateless | 15.20 | 15.20 | 0.169 (0/40) | 0.162 (0/40) | 0.161 (0/40) | 0.212 (0/40) | 0.166 (0/40) | 0.153 (0/40) | 0.194 (0/40) | 0.166 (0/40) | 0.139 (0/40) | 0.183 (0/40) | 0.165 (0/40) | 0.138 (0/40) | 0.179 (0/40) | 0.194 (0/40) |
| self_attn | kv_cache | 16.08 | 14.16 | 0.122 (0/10) | 0.0935 (0/10) | 0.0908 (0/10) | 0.0979 (0/10) | 0.0926 (0/10) | 0.0845 (0/10) | 0.0915 (0/10) | 0.0913 (0/10) | 0.081 (0/10) | 0.0873 (0/10) | 0.0955 (0/10) | 0.0778 (0/10) | 0.0834 (0/10) | 0.094 (0/10) |

Predictor FLOP cost as a fraction of the sublayer it replaces (median): zero 0.0%, mean 0.0%, rank16 0.2%, rank16_scaled 0.2%, proc16 0.2%, rank64 0.9%, rank64_scaled 0.9%, proc64 0.9%, rank256 3.8%, rank256_scaled 3.8%, proc256 3.8%, full 15.0%, full_scaled 15.0%, procrustes 15.0%

![KL by layer and predictor](figures/kl_heatmap.png)

## Does an accurate prediction mean a harmless one?

Tie-aware Spearman correlation between predictor R² and substitution KL: -0.31 (strongly negative = accuracy tracks harmlessness; weak = INTACT regime where KL training is needed).

![R2 vs KL](figures/r2_vs_kl.png)

## A/B attribution: scale shrinkage & orthogonal geometry (Plato's Key)

Matched-cost paired A/B comparisons at identical parameter count, FLOPs, and decode bytes:
- **Scale effect (`scaled` vs. `raw`)**: exact same subspace $W_r$, rescaled by Frobenius spread $s = \sqrt{\mathrm{tr}(\Sigma_Y)/\mathrm{tr}(\Sigma_{\hat{Y}})}$ to remove MSE norm shrinkage.
- **Geometry effect (`proc` vs. `scaled`)**: orthogonal Procrustes rotation vs. unconstrained linear map at identical cost and Frobenius spread.
- **Combined (`proc` vs. `raw`)**: directly tests *Plato's Key* Fig. 2b inside a single LLM's sublayers.

### Matched-cost summary (all tapped sublayers)

| tier | comparison | layer wins (B < A) | paired token wins | median ΔKL % | median ΔR² |
|---|---|---|---|---|---|
| rank16 | `rank16_scaled` vs `rank16` (scale) | 3/80 (4%) | 33.3% | +25.7% | -0.386 |
| rank16 | `proc16` vs `rank16_scaled` (geometry) | 69/80 (86%) | 59.2% | -14.6% | +0.285 |
| rank16 | `proc16` vs `rank16` (combined) | 2/80 (2%) | 41.8% | +7.2% | -0.092 |
| rank64 | `rank64_scaled` vs `rank64` (scale) | 2/80 (2%) | 34.8% | +20.9% | -0.261 |
| rank64 | `proc64` vs `rank64_scaled` (geometry) | 54/80 (68%) | 54.5% | -6.7% | +0.088 |
| rank64 | `proc64` vs `rank64` (combined) | 0/80 (0%) | 38.9% | +11.9% | -0.156 |
| rank256 | `rank256_scaled` vs `rank256` (scale) | 5/80 (6%) | 36.7% | +15.8% | -0.179 |
| rank256 | `proc256` vs `rank256_scaled` (geometry) | 34/80 (42%) | 48.8% | +1.9% | -0.118 |
| rank256 | `proc256` vs `rank256` (combined) | 0/80 (0%) | 35.9% | +14.9% | -0.264 |
| full | `full_scaled` vs `full` (scale) | 4/80 (5%) | 37.4% | +13.1% | -0.139 |
| full | `procrustes` vs `full_scaled` (geometry) | 6/80 (8%) | 40.3% | +10.5% | -0.264 |
| full | `procrustes` vs `full` (combined) | 0/80 (0%) | 31.1% | +27.0% | -0.422 |

### Scale-effect stratification (`scaled` vs `raw`, pooled across ranks)

| stratum | pairs | layer wins | paired token wins | median ΔKL % | median scale s |
|---|---|---|---|---|---|
| stateless | 160 | 2/160 (1%) | 31.5% | +26.0% | 2.28x |
| stateful | 160 | 12/160 (8%) | 39.6% | +12.7% | 1.66x |
| raw R² < 0.25 (low signal) | 154 | 0/154 (0%) | 30.2% | +28.1% | 2.53x |
| 0.25 <= raw R² < 0.60 | 150 | 10/150 (7%) | 39.8% | +12.5% | 1.64x |
| raw R² >= 0.60 (high signal) | 16 | 4/16 (25%) | 47.4% | +1.7% | 1.19x |

![Plato's Key A/B attribution](figures/plato_ab.png)

## Cheapest passing predictor per sublayer

| sublayer | state | predictor | mean KL | tokens unaffected | bytes saved | FLOPs saved | R² |
|---|---|---|---|---|---|---|---|
| L000.linear_attn | recurrent | none (best: full KL 1.082) | | 9.1% | | | 0.859 |
| L000.mlp_routed | stateless | none (best: full KL 0.206) | | 17.8% | | | 0.713 |
| L001.linear_attn | recurrent | none (best: full KL 0.230) | | 17.6% | | | 0.502 |
| L001.mlp_routed | stateless | none (best: full_scaled KL 0.160) | | 20.2% | | | 0.308 |
| L002.linear_attn | recurrent | none (best: full_scaled KL 0.201) | | 17.4% | | | 0.443 |
| L002.mlp_routed | stateless | none (best: full KL 0.156) | | 20.5% | | | 0.379 |
| L003.mlp_routed | stateless | none (best: full KL 0.134) | | 21.6% | | | 0.395 |
| L003.self_attn | kv_cache | none (best: full_scaled KL 0.110) | | 23.5% | | | 0.562 |
| L004.linear_attn | recurrent | none (best: full KL 0.238) | | 17.4% | | | 0.487 |
| L004.mlp_routed | stateless | none (best: full KL 0.211) | | 18.5% | | | 0.415 |
| L005.linear_attn | recurrent | none (best: full KL 0.170) | | 19.7% | | | 0.391 |
| L005.mlp_routed | stateless | none (best: full KL 0.158) | | 21.4% | | | 0.274 |
| L006.linear_attn | recurrent | none (best: full KL 0.151) | | 21.5% | | | 0.552 |
| L006.mlp_routed | stateless | none (best: rank256 KL 0.178) | | 19.4% | | | 0.257 |
| L007.mlp_routed | stateless | none (best: rank256 KL 0.176) | | 20.2% | | | 0.369 |
| L007.self_attn | kv_cache | none (best: full KL 0.077) | | 28.3% | | | 0.540 |
| L008.linear_attn | recurrent | none (best: full KL 0.083) | | 27.0% | | | 0.543 |
| L008.mlp_routed | stateless | none (best: rank256 KL 0.127) | | 21.8% | | | 0.229 |
| L009.linear_attn | recurrent | none (best: full KL 0.102) | | 24.5% | | | 0.424 |
| L009.mlp_routed | stateless | none (best: rank256 KL 0.104) | | 24.0% | | | 0.193 |
| L010.linear_attn | recurrent | none (best: full KL 0.088) | | 25.6% | | | 0.543 |
| L010.mlp_routed | stateless | none (best: rank256 KL 0.126) | | 22.7% | | | 0.252 |
| L011.mlp_routed | stateless | none (best: rank256 KL 0.103) | | 23.8% | | | 0.449 |
| L011.self_attn | kv_cache | none (best: full KL 0.080) | | 27.8% | | | 0.618 |
| L012.linear_attn | recurrent | none (best: full KL 0.082) | | 26.4% | | | 0.474 |
| L012.mlp_routed | stateless | none (best: full KL 0.107) | | 23.4% | | | 0.333 |
| L013.linear_attn | recurrent | none (best: full KL 0.094) | | 25.0% | | | 0.373 |
| L013.mlp_routed | stateless | none (best: full KL 0.119) | | 23.1% | | | 0.292 |
| L014.linear_attn | recurrent | none (best: full KL 0.111) | | 23.6% | | | 0.557 |
| L014.mlp_routed | stateless | none (best: full KL 0.288) | | 15.9% | | | 0.389 |
| L015.mlp_routed | stateless | none (best: full KL 0.201) | | 18.7% | | | 0.237 |
| L015.self_attn | kv_cache | none (best: full KL 0.075) | | 28.0% | | | 0.575 |
| L016.linear_attn | recurrent | none (best: full KL 0.092) | | 25.1% | | | 0.441 |
| L016.mlp_routed | stateless | none (best: full KL 0.135) | | 22.2% | | | 0.246 |
| L017.linear_attn | recurrent | none (best: full KL 0.084) | | 26.4% | | | 0.450 |
| L017.mlp_routed | stateless | none (best: full KL 0.116) | | 22.1% | | | 0.306 |
| L018.linear_attn | recurrent | none (best: full KL 0.098) | | 25.2% | | | 0.658 |
| L018.mlp_routed | stateless | none (best: full KL 0.153) | | 19.4% | | | 0.340 |
| L019.mlp_routed | stateless | none (best: rank16 KL 0.313) | | 16.3% | | | 0.118 |
| L019.self_attn | kv_cache | none (best: rank256 KL 0.290) | | 16.3% | | | 0.351 |
| L020.linear_attn | recurrent | none (best: full KL 0.121) | | 23.5% | | | 0.441 |
| L020.mlp_routed | stateless | none (best: full KL 0.271) | | 17.2% | | | 0.260 |
| L021.linear_attn | recurrent | none (best: full KL 0.070) | | 28.8% | | | 0.490 |
| L021.mlp_routed | stateless | none (best: full KL 0.171) | | 19.5% | | | 0.199 |
| L022.linear_attn | recurrent | none (best: full KL 0.097) | | 23.3% | | | 0.497 |
| L022.mlp_routed | stateless | none (best: full KL 0.121) | | 21.9% | | | 0.343 |
| L023.mlp_routed | stateless | none (best: full KL 0.120) | | 21.1% | | | 0.263 |
| L023.self_attn | kv_cache | none (best: full KL 0.060) | | 32.5% | | | 0.414 |
| L024.linear_attn | recurrent | none (best: rank256 KL 0.309) | | 17.0% | | | 0.393 |
| L024.mlp_routed | stateless | none (best: mean KL 0.374) | | 15.3% | | | 0.000 |
| L025.linear_attn | recurrent | none (best: full KL 0.050) | | 32.9% | | | 0.734 |
| L025.mlp_routed | stateless | none (best: rank16 KL 0.206) | | 18.8% | | | 0.064 |
| L026.linear_attn | recurrent | none (best: full KL 0.073) | | 26.3% | | | 0.541 |
| L026.mlp_routed | stateless | none (best: rank256 KL 0.141) | | 20.3% | | | 0.258 |
| L027.mlp_routed | stateless | none (best: rank16 KL 0.189) | | 21.4% | | | 0.047 |
| L027.self_attn | kv_cache | none (best: full KL 0.020) | | 61.8% | | | 0.363 |
| L028.linear_attn | recurrent | none (best: full KL 0.065) | | 31.2% | | | 0.466 |
| L028.mlp_routed | stateless | none (best: mean KL 0.127) | | 24.2% | | | 0.000 |
| L029.linear_attn | recurrent | none (best: full KL 0.046) | | 33.3% | | | 0.709 |
| L029.mlp_routed | stateless | none (best: mean KL 0.125) | | 27.7% | | | -0.000 |
| L030.linear_attn | recurrent | none (best: full KL 0.024) | | 54.9% | | | 0.648 |
| L030.mlp_routed | stateless | none (best: zero KL 0.128) | | 26.1% | | | -0.009 |
| L031.mlp_routed | stateless | none (best: mean KL 0.211) | | 24.9% | | | 0.000 |
| L031.self_attn | kv_cache | none (best: full KL 0.078) | | 41.8% | | | 0.306 |
| L032.linear_attn | recurrent | none (best: full KL 0.068) | | 47.1% | | | 0.380 |
| L032.mlp_routed | stateless | none (best: zero KL 0.163) | | 25.9% | | | -0.007 |
| L033.linear_attn | recurrent | none (best: full KL 0.032) | | 45.3% | | | 0.809 |
| L033.mlp_routed | stateless | none (best: rank16 KL 0.187) | | 26.4% | | | 0.054 |
| L034.linear_attn | recurrent | none (best: full KL 0.041) | | 40.9% | | | 0.306 |
| L034.mlp_routed | stateless | none (best: rank64 KL 0.133) | | 30.8% | | | 0.070 |
| L035.mlp_routed | stateless | none (best: rank256 KL 0.129) | | 26.4% | | | 0.194 |
| L035.self_attn | kv_cache | none (best: rank16 KL 0.042) | | 63.2% | | | 0.131 |
| L036.linear_attn | recurrent | none (best: full KL 0.048) | | 39.7% | | | 0.585 |
| L036.mlp_routed | stateless | none (best: mean KL 0.119) | | 30.4% | | | 0.000 |
| L037.linear_attn | recurrent | none (best: full_scaled KL 0.046) | | 38.1% | | | 0.737 |
| L037.mlp_routed | stateless | none (best: rank256 KL 0.072) | | 39.6% | | | 0.196 |
| L038.linear_attn | recurrent | none (best: full KL 0.050) | | 38.1% | | | 0.511 |
| L038.mlp_routed | stateless | none (best: full KL 0.089) | | 29.2% | | | 0.310 |
| L039.mlp_routed | stateless | none (best: full KL 0.114) | | 21.0% | | | 0.457 |
| L039.self_attn | kv_cache | none (best: full KL 0.090) | | 55.8% | | | 0.630 |

## Token level: are the easy tokens the same everywhere?

- **All tapped sublayers** (80 sublayers, target `rank64`): 10th / 50th / 90th percentile unaffected = 0 / 6 / 74; mean pairwise Spearman rho = +0.71
- **Stateless sublayers only** (40 sublayers, target `rank64`): 10th / 50th / 90th percentile unaffected = 0 / 1 / 36; mean pairwise Spearman rho = +0.73

![per-token](figures/token_safe_hist.png)

**most routine positions** (stateless sublayers)

| replaceable | context | current token |
|---|---|---|
| 40/40 | …   = = = Television = = =   = = = Theatre | ` Theatre` |
| 40/40 | … more than sixty poems .   = = = Chengdu = = | ` =` |
| 40/40 | … Strong and Derek Jacobi . He was cast in the 2 | `2` |
| 40/40 | … and Derek Jacobi . He was cast in the 20 | `0` |
| 40/40 | … , who was in the triple bill of Burn , Chatroom and | ` and` |
| 40/40 | …an , ancestral hometown of the Du family .   Du Fu ' | ` '` |
| 40/40 | … weeks in Qinzhou ( now Tianshui , Gans | `ans` |
| 40/40 | … In 2000 Boulter had a guest @- | `-` |
| 40/40 | … " , and had a role as a different character " Toby Steele | ` Steele` |
| 40/40 | … and Fulham . Boulter starred in two films in 2 | `2` |
| 40/40 | …mith and Fulham . Boulter starred in two films in  | ` ` |
| 40/40 | … ten years later , the census counted just 16 @.@ | `.@` |
| 40/40 | … is unknown , except that it was near Luoyang , Hen | ` Hen` |
| 40/40 | … by an appearance on the television series Survivors in November 2 | `2` |
| 40/40 | … his ill @-@ health ( by this time he was suffering | ` suffering` |

**least routine positions** (stateless sublayers)

| replaceable | context | current token |
|---|---|---|
| 0/40 | … expressed truisms enabled his installation as the central figure of Chinese | ` Chinese` |
| 0/40 | … Bai ( Li Po ) , he is frequently called the greatest of | ` of` |
| 0/40 | … Li Bai ( Li Po ) , he is frequently called the greatest | ` greatest` |
| 0/40 | … Along with Li Bai ( Li Po ) , he is frequently called | ` called` |
| 0/40 | … . Along with Li Bai ( Li Po ) , he is frequently | ` frequently` |
| 0/40 | … of his youngest child , he turned to the suffering of others in | ` in` |
| 0/40 | … his youngest child , he turned to the suffering of others in his | ` his` |
| 0/40 | … , he turned to the suffering of others in his poetry instead of | ` of` |
| 0/40 | … Chinese poet of the Tang dynasty . Along with Li Bai ( Li | ` Li` |
| 0/40 | … prominent Chinese poet of the Tang dynasty . Along with Li Bai ( | ` (` |
| 0/40 | … the suffering of others in his poetry instead of dwelling upon his own | ` own` |
| 0/40 | … in his poetry instead of dwelling upon his own misfortunes . | ` .` |
| 0/40 | … poetry instead of dwelling upon his own misfortunes . Du Fu | ` Fu` |
| 0/40 | … the death of his youngest child , he turned to the suffering of | ` of` |
| 0/40 | … instead of dwelling upon his own misfortunes . Du Fu wrote | ` wrote` |

## Sublayer input/output shared component and rank

Medians over layers. Note: sublayer inputs sit *after* block RMSNorm; use the pre-norm section above for Stage 3 residual-stream references.

| kind | f in | f out | erank in | erank out | PR out | F_exc out | cos out |
|---|---|---|---|---|---|---|---|
| linear_attn | 0.810 | 0.755 | 903.6 | 591.5 | 193.3 | 0.558 | 0.268 |
| mlp_routed | 0.751 | 0.975 | 1038.4 | 1172.5 | 426.4 | 0.848 | 0.030 |
| self_attn | 0.736 | 0.715 | 814.8 | 549.0 | 174.8 | 0.532 | 0.313 |

![shared component by layer](figures/shared_component.png)

Tie-aware Spearman correlation between output `f` and constant (`mean`) predictor KL: +0.12.

## Counterfactual Residual Reuse & anchored delta vs. from-scratch (odd positions)

All rows below replace the sublayer output at odd positions only and score those positions:
- `full@odd`: factual linear predictor $\mu(x_t)$ from scratch.
- `cf_*@odd`: **Counterfactual Residual Reuse** (arXiv:2611.24778 Eq. 6), $\hat{y}_t = \mu(x_t) + (y_{t-1} - \mu(x_{t-1}))$ using the factual predictor with zero extra params.
- `delta_*@odd`: difference-fitted $\hat{y}_t = y_{t-1} + W(x_t - x_{t-1}) + b$.

> [!NOTE]
> Rows marked `state_preserved` are stateful (`kv_cache` / `recurrent`): in the parallel eval pass, their real KV writes / recurrent state updates still ran on odd positions.

| kind | state | full@odd | cf_rank64@odd | cf_full@odd | delta_copy@odd | delta_rank64@odd | delta_full@odd |
|---|---|---|---|---|---|---|---|
| linear_attn | recurrent (state_preserved) | 0.0659 | 0.076 (beats 3/30) | 0.0671 (beats 9/30) | 0.0893 (beats 3/30) | 0.0738 (beats 6/30) | 0.0639 (beats 18/30) |
| mlp_routed | stateless | 0.116 | 0.142 (beats 3/40) | 0.135 (beats 3/40) | 0.153 (beats 4/40) | 0.14 (beats 3/40) | 0.136 (beats 3/40) |
| self_attn | kv_cache (state_preserved) | 0.0588 | 0.0655 (beats 3/10) | 0.0601 (beats 6/10) | 0.0709 (beats 3/10) | 0.0621 (beats 4/10) | 0.0598 (beats 6/10) |
