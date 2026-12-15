# Visual Pixel-to-Sphere Belief-JEPA on raw 16x16x3 RGB, Mac Studio M5 Max (Metal GPU)

Code: 4aa0f3c. `python -u experiments/visual_sphere_jepa.py --seed {0,1,2} --out results/visual-sbg-s{seed}` (defaults).
Config (seed 0): rows=4, cols=5, img_size=16, train_steps=20000, test_steps=2000, n_states=144, emb_dim=16, kappa=8.0, steps=900, batch_size=32, chunk_len=24, ent_weight=0.15, noise_std=0.06, n_distractors=2

~20 s per seed. Bayes NLL floor 0.029 bits (mean over seeds). Logs: `logs/visual-sbg-s*.log`. GPU tests at 4aa0f3c: 21/21 pass.

## Mean ± std over seeds 0-2 (sample std; accuracies in %; NLL in bits)

| Arm | NLL | ObsAcc | NuisR2 | PoseAll | Int24 | Im@1 | Im@5 | Im@10 | Nav% | States | Time s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Pixel-Recon GRU | 0.598 ± 0.221 | 99.9 ± 0.1 | 0.020 ± 0.001 | 43.1 ± 7.4 | 11.8 ± 9.8 | 28.6 ± 12.7 | 23.3 ± 12.5 | 17.3 ± 9.6 | 0 ± 0 | 0 ± 0 | 9.5 ± 0.6 |
| Visual Flat JEPA | 0.914 ± 0.051 | 99.9 ± 0.1 | 0.003 ± 0.001 | 21.4 ± 0.5 | 2.5 ± 1.2 | 49.8 ± 14.2 | 20.6 ± 4.3 | 15.5 ± 3.6 | 0 ± 0 | 0 ± 0 | 1.2 ± 0.0 |
| Visual GRU-JEPA | 0.361 ± 0.048 | 100.0 ± 0.1 | 0.004 ± 0.002 | 46.1 ± 0.3 | 18.1 ± 4.2 | 88.0 ± 2.4 | 53.5 ± 4.3 | 33.7 ± 6.0 | 0 ± 0 | 0 ± 0 | 2.4 ± 0.0 |
| Visual Softmax | 0.518 ± 0.036 | 99.9 ± 0.1 | 0.007 ± 0.012 | 44.0 ± 1.6 | 16.8 ± 4.6 | 86.8 ± 3.0 | 51.0 ± 0.5 | 35.4 ± 5.0 | 25 ± 10 | 121 ± 8 | 2.8 ± 0.0 |
| Visual SB-JEPA | 0.092 ± 0.021 | 100.0 ± 0.0 | 0.002 ± 0.004 | 78.6 ± 0.0 | 41.3 ± 3.2 | 97.4 ± 1.2 | 92.4 ± 1.4 | 91.8 ± 1.6 | 54 ± 23 | 78 ± 4 | 2.7 ± 0.0 |

## Requested comparisons (per seed: s0 / s1 / s2)

| Metric | Pixel-Recon GRU | Visual Softmax | Visual SB-JEPA |
|---|---|---|---|
| NLL | 0.485 / 0.853 / 0.458 | 0.498 / 0.560 / 0.496 | 0.114 / 0.075 / 0.086 |
| PoseAll | 35.1 / 44.4 / 49.8 | 43.6 / 42.6 / 45.8 | 78.6 / 78.6 / 78.6 |
| Int24 | 2.9 / 10.1 / 22.4 | 20.8 / 11.7 / 17.8 | 43.3 / 43.0 / 37.6 |
| Im@10 | 20.7 / 6.4 / 24.6 | 30.7 / 40.7 / 34.6 | 90.4 / 91.4 / 93.6 |
| Nav% | 0.0 / 0.0 / 0.0 | 15.0 / 25.0 / 35.0 | 35.0 / 80.0 / 47.5 |
| Time s | 10.2 / 9.1 / 9.1 | 2.8 / 2.8 / 2.8 | 2.7 / 2.7 / 2.7 |

## Observations

- SB-JEPA vs Pixel-Recon GRU: NLL 0.092 vs 0.598 bits; PoseAll 78.6 vs 43.1%; interior 41.3 vs 11.8%; Im@10 91.8 vs 17.3%. SB-JEPA is better on every seed for each of these: True.
- SB-JEPA vs Visual Softmax: NLL 0.092 vs 0.518; PoseAll 78.6 vs 44.0%; Im@10 91.8 vs 35.4%; Nav 54 vs 25%. Better on every seed: True.
- Strongest non-belief baseline is Visual GRU-JEPA (NLL 0.361, Im@10 33.7%).
- Nav% for SB-JEPA is 54% on raw pixels (per seed 35, 80, 48), lower than the 62 ± 9% the vector-observation 4x5 run reached (`results/sbg-SUMMARY.md`).
- NLL still 3.1x the Bayes floor.
- PoseAll for SB-JEPA is 78.65 / 78.60 / 78.65% (close, not identical). Pixel-Recon GRU is also the slowest arm (~9.5 s vs ~2.7 s).
