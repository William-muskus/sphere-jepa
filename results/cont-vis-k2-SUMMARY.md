# Continuous-action raw-RGB arena with Factored SB (K=2, S=48) (e77a583), Mac Studio M5 Max (Metal GPU)

`python -u experiments/continuous_action_visual_jepa.py --seed {0,1,2} --out results/cont-vis-k2-s{seed}` (defaults). ~34 s per seed.
Visual GRU-JEPA now uses rollout=0. Im@k = R² of imagined position after k open-loop steps.

## Mean ± std over seeds 0-2 (sample std; R² and Nav in %)

| Arm | PosR2 | PosErr | IntR2 | IntErr | NuisR2 | Im@1 R2 | Im@5 R2 | Im@10 R2 | Im@10 err | Nav% | States | Time s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pixel-Recon GRU | 97.3 ± 0.8 | 0.198 ± 0.028 | 85.8 ± 4.1 | 0.234 ± 0.030 | 0.013 ± 0.002 | 96.6 ± 0.8 | 93.3 ± 1.5 | 87.8 ± 1.5 | 0.421 ± 0.032 | 80.0 ± 3.3 | 0 ± 0 | 9.0 ± 0.0 |
| Visual Flat JEPA | 79.4 ± 2.6 | 0.580 ± 0.030 | -16.0 ± 0.3 | 0.733 ± 0.017 | 0.001 ± 0.001 | 58.8 ± 10.4 | 16.8 ± 15.1 | -9.1 ± 14.6 | 1.342 ± 0.088 | 74.4 ± 8.4 | 0 ± 0 | 1.2 ± 0.0 |
| Visual GRU-JEPA | 97.5 ± 0.8 | 0.190 ± 0.028 | 89.7 ± 2.4 | 0.201 ± 0.019 | 0.000 ± 0.000 | 95.8 ± 0.9 | 94.0 ± 1.3 | 90.7 ± 2.3 | 0.374 ± 0.041 | 67.8 ± 15.0 | 0 ± 0 | 2.3 ± 0.0 |
| Visual Softmax | 88.9 ± 0.4 | 0.398 ± 0.000 | 35.0 ± 4.3 | 0.536 ± 0.031 | 0.000 ± 0.000 | 87.8 ± 1.2 | 82.7 ± 0.8 | 79.0 ± 1.4 | 0.599 ± 0.034 | 73.3 ± 11.5 | 86 ± 3 | 6.3 ± 0.0 |
| Visual SB-JEPA | 90.7 ± 0.9 | 0.352 ± 0.011 | 41.4 ± 4.6 | 0.503 ± 0.018 | 0.000 ± 0.000 | 89.3 ± 1.1 | 83.9 ± 1.1 | 77.1 ± 1.0 | 0.640 ± 0.006 | 82.2 ± 1.9 | 95 ± 1 | 6.4 ± 0.0 |
| Factored SB (K=2) | 94.3 ± 3.8 | 0.259 ± 0.111 | 68.4 ± 17.6 | 0.347 ± 0.108 | 0.000 ± 0.000 | 93.0 ± 4.3 | 89.2 ± 7.6 | 85.6 ± 11.0 | 0.465 ± 0.216 | 83.3 ± 6.7 | 92 ± 7 | 4.2 ± 0.2 |

## Per seed (s0 / s1 / s2)

| Arm | PosR2 | IntR2 | Im@10 R2 | Nav% |
|---|---|---|---|---|
| Pixel-Recon GRU | 98.1 / 96.5 / 97.2 | 90.3 / 82.4 / 84.6 | 87.2 / 86.8 / 89.6 | 80.0 / 76.7 / 83.3 |
| Visual Flat JEPA | 82.3 / 78.0 / 77.7 | -16.0 / -16.3 / -15.7 | -10.3 / -23.1 / 6.1 | 83.3 / 66.7 / 73.3 |
| Visual GRU-JEPA | 98.4 / 97.2 / 97.0 | 92.3 / 89.2 / 87.6 | 93.3 / 88.8 / 90.1 | 53.3 / 83.3 / 66.7 |
| Visual Softmax | 89.3 / 88.6 / 88.8 | 31.5 / 33.8 / 39.8 | 77.9 / 80.5 / 78.7 | 80.0 / 60.0 / 80.0 |
| Visual SB-JEPA | 91.7 / 90.4 / 89.9 | 46.4 / 40.7 / 37.2 | 78.3 / 76.7 / 76.4 | 83.3 / 80.0 / 83.3 |
| Factored SB (K=2) | 98.2 / 94.0 / 90.7 | 84.3 / 71.3 / 49.5 | 96.6 / 85.5 / 74.6 | 76.7 / 83.3 / 90.0 |

## Unchanged arms vs the previous run (`results/cont-vis-s*`), 3-seed mean PosR2 / Im@10 R²

- Pixel-Recon GRU: 97.3 / 87.8 -> 97.3 / 87.8
- Visual Softmax: 88.9 / 79.0 -> 88.9 / 79.0
- Visual SB-JEPA: 90.7 / 77.1 -> 90.7 / 77.1
- Visual GRU-JEPA: 86.0 / 43.3 -> 97.5 / 90.7

## Observations

- **Factored SB (K=2) clearly improves on single-sphere SB-JEPA:** PosR2 94.3 vs 90.7, IntR2 68.4 vs 41.4, Im@10 R² 85.6 vs
  77.1, Nav 83.3 vs 82.2%, and it is faster (4.2 vs 6.4 s).
- **It does not close the gap to the GRU arms on average.** Pixel-Recon GRU 97.3 / 85.8 / 87.8 and stable Visual GRU-JEPA
  97.5 / 89.7 / 90.7 (PosR2 / IntR2 / Im@10 R²) vs Factored SB 94.3 / 68.4 / 85.6. It is very seed-dependent: seed 0
  matches or beats both GRU arms (98.2 / 84.3 / 96.6), seed 2 does not (90.7 / 49.5 / 74.6).
- **Nav:** Factored SB has the highest mean (83.3 ± 6.7%); Visual GRU-JEPA is lowest of the strong arms (67.8 ± 15.0) despite
  the best decoding and imagination.
- **Visual GRU-JEPA at rollout=0 is stable now** (PosR2 97.0-98.4 on all seeds, vs a seed-2 collapse with rollout), which
  confirms the earlier instability came from rollout training. The other four arms are bit-identical to the previous run.
