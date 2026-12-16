# Rocket C v2: real Qwen4-35B-A3B-4bit speculative draft world model (code 3297318)

- Command: `stage2_draft.py --model mlx-community/Qwen4-35B-A3B-4bit --dataset wikitext --n-fit-tokens 8192 --n-val-tokens 2048 --seq-len 128 --batch-size 4 --steps 400 --bottleneck 128 --n-states 32 --live-prompts 8 --bench-json results/qwen4-bench-v2.json --out results/stage2-draft-qwen4-wiki`
- Ran to completion in 62 s wall clock: load 4.9 s, harvest 5.2 s, about 16.5 s of training per arm. No OOM, so the `--train-batch 8 --steps 250` retry was not needed.
- Log: `logs/stage2-draft-qwen4-wiki-v2.log`. Results: `results/stage2-draft-qwen4-wiki/` (summary.json, figures).
- One seed (0) only.

## Capture

- `capture_strategy='inner_pos2d'`, parity rel_err = **0.00e+00**, measured on the probe shape (1, 8, 2048). `tm_skip_logits` was rejected (returned `None` logits).
- Parity is checked only at the small (1, 8) probe shape. The harvest itself runs at batch 4 x 128. Qwen4 in mlx-vlm is not batch-size invariant (see qwen4-NOTES.md section 2), so this parity number does not certify the harvest shape. Teacher probabilities come from the same harvest pass, so draft targets and hidden states are internally consistent.
- Harvested fit (64, 128, 2048), val (16, 128, 2048), V = 248320. Massive-channel RMS max/median = 22.6x. Val teacher entropy = 1.648 nats.
- Native MTP attributes: none exposed.

## Results (k_train = 4, bottleneck 128)

| Draft arm | a1 greedy % | a1 sample % | a4 sample % | KL@1 | KL@4 | tau(4) sample | Live tau k4/k8 | Speedup k=4 / 8 / 16 (sample) | Draft ms/step | eRank (teacher 226.0) |
|---|---|---|---|---|---|---|---|---|---|---|
| EAGLE-MLP | **19.5** | **26.9** | **16.9** | **4.80** | **6.80** | **1.33** | **1.38 / 1.38** | **0.51x** / 0.40x / 0.30x | 1.04 | 88.3 |
| GRU Latent | **19.5** | 24.2 | 13.9 | 5.13 | 7.86 | 1.29 | 1.25 / 1.25 | 0.50x / 0.39x / 0.29x | 1.05 | 92.1 |
| SB-Draft (Sphere+Fiber) | 18.0 | 23.7 | 12.7 | 5.21 | 8.15 | 1.28 | 1.25 / 1.25 | 0.49x / 0.38x / 0.28x | 1.15 | 90.3 |

Baseline batch-1 decode is 11.20 ms/tok (`qwen4-bench-v2.json`, 256 context).

## Observations

- **Every draft makes generation slower.** Speedup is 0.28x-0.51x, i.e. roughly 2-3.6x slower than plain decode. The best case is EAGLE-MLP at k=4 with sampling: 21.1 ms/tok against 11.2.
- **Acceptance is too low.**
  - Depth-1 acceptance is 18-27%.
  - Expected accepted tokens tau is about 1.2-1.3 and does not grow from k=4 to k=16, because acceptance collapses after the first draft token.
  - Draft KL to the teacher is 4.8-5.2 nats at step 1, against a teacher entropy of 1.65 nats.
- **SB-Draft (Sphere+Fiber) is last or tied for last on every acceptance and KL metric.** It is also the slowest draft step. EAGLE-MLP is best.
- **Training budget is tiny:** 8192 fit tokens, 400 steps, about 16 s per arm. These numbers say nothing about a properly trained draft. They say only that at this budget no arm is near break-even. Break-even needs tau above roughly 2 at these verify costs.
- All three drafts compress to eRank 88-92 against the teacher's 226.
