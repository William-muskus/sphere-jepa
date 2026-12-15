# Qwen4-35B-A3B-4bit on Mac Studio: run notes (2026-12-15)

Mac Studio M5 Max 128 GB, Python 3.15.3, mlx 0.32.5, mlx-vlm git a2301ac, mlx-lm git c99e51b.

## Runs

| run | code | wall clock | fast paths |
|---|---|---|---|
| `qwen4-wikitext` (80 taps) | 2857b9d | 46.8 min | suffix OFF, w_bar unused, pack OFF |
| `qwen4-code` (80 taps) | be67bfd | 29.1 min (fit 8.7 min) | suffix ON, w_bar ON, pack OFF |
| `qwen4-wikitext-v2` (16 taps, `--layers 0-3,36-39`) | be67bfd (probe.py unchanged in a3e1169) | 6.3 min | suffix ON, w_bar ON, pack OFF |
| `qwen4-bench.json` | be67bfd | | |
| `qwen4-bench-v2.json` | a3e1169 (amortized sync, k=16) | | |

## 1. Parity: the w_bar/suffix scoring path adds ~+0.009 KL (FAIL)

`qwen4-wikitext-v2` vs `qwen4-wikitext`, all 320 matched sweep entries (same taps, predictors, modes):

- kl_mean is higher in the new run: dKL p5/p50/p95 = 0.0040 / 0.0088 / 0.0118 (median +6% relative; 0% exactly equal).
- Same offset in every mode: all 0.0087, cf_reuse 0.0088, delta 0.0092, odd 0.0091.
- It hits `zero` / `mean` predictors too, which do not depend on the fit, so it is not the LM-head-free fit.
- dNLL and top1_agree are unchanged (median diff 0.0000), and baseline NLL is identical (2.46997).

So the substituted logits are the same; only the KL number moves. The likely cause is the w_bar
("121x compact") base distribution used in `_score_hidden_packed_wbar`, which only runs when SuffixRunner
is active (`use_wbar = use_suffix and base.use_wbar`), i.e. never in the old wikitext run.

Consequence: `qwen4-code` KLs are biased by about +0.009 relative to `qwen4-wikitext`, about the size of the
0.01 budget. Do not compare the two domains' KLs directly until this is fixed or the code run is redone
with `--no-suffix`. NLL and top-1 numbers are comparable.

## 2. Why P-way pack falls back: Qwen4 in mlx-vlm is not batch-size invariant

Script and output: `logs/pack_diag.py`, `logs/pack-diag.log`.

- No exception; every repeated arg/kwarg has the right shape (input_ids and position_ids (B,T) int32, mask=None, cache=None).
- P=1 parity is exact (max|dlogit| 0). P=2 and P=4 fail with max|dlogit| 2.2-5.5, identical across lanes.
- The full model alone (no probe code) shows it: `raw_logits` at B=1 vs B=2 gives max|dlogit| 5.4.
  - Full-model B=1x256 vs x2: mean KL 0.030, p99 0.19, top-1 agree 0.906. x16: mean KL 0.044.
  - B=4x512 vs x2 or x16: mean KL 0.035, p99 0.28, max 1.98, top-1 agree 0.918.
- Per layer (one layer, B=1 vs B=2): attention and DeltaNet layers differ by 2e-3 to 4e-3 early, growing to 0.3 (self_attn L23-L39)
  and 2.0 (L38 linear_attn). The MoE `mlp` is essentially batch invariant (6e-8 / 8e-6).
- At a fixed batch shape the model is deterministic (two runs: diff 0.0), and a row does not depend on its
  neighbours (reordering other rows: diff 0.0). So existing probe results, which compare at one shape, are internally consistent.

Implications:
- P-way pack cannot pass a 1e-3 max-logit parity check on this model; this is not a probe.py argument bug.
- Changing only the batch size (rounding-level perturbation in every layer) already costs mean KL 0.03-0.04,
  more than the 0.01 budget and more than the best single tap (L027.self_attn, 0.020). The 0.01 budget may be
  below this model's numerical noise floor. Worth checking which op is batch-variant (QSA indexer top-k
  selection is a candidate, since a discrete choice would amplify rounding).

## 3. bench.py at a3e1169 (amortized sync)

The sync-floor hypothesis largely holds for Part B/D:
- mlp 0.200 -> 0.092 ms, shared_expert 0.167 -> 0.037 ms, routed+router est. 0.033 -> 0.055 ms; sum of parts 170% -> 127% of pipelined.
- linear_attn barely changed (0.281 -> 0.258 ms x 30 = 69% of decode): its cost is real.
- Part D: top-1 vs top-8 routed is now 1.54x (was 1.06x); rank-64 bypass still slower (0.82x).
- Part E: k=16 gives 1.97 ms/tok, 5.52x vs batch-1 (k=1 uses the fused batch_invariant_decode path, k>=2 the normal path).
