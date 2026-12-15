# Continuous-action raw-RGB visual arena (54b982d), Mac Studio M5 Max (Metal GPU)

`python -u experiments/continuous_action_visual_jepa.py --seed {0,1,2} --out results/cont-vis-s{seed}` (defaults). ~30 s per seed.
Config (seed 0): train_steps=20000, test_steps=2000, steps=900, batch_size=32, chunk_len=24, n_states=96, n_basis=12, emb_dim=16, kappa=8.0, ent_weight=0.12, rollout_steps=6, noise_std=0.05, n_distractors=2, nav_tasks=30

Im@k columns are R² of the imagined position after k open-loop steps (as printed by the script), with Im@10 error alongside.

## Mean ± std over seeds 0-2 (sample std; R² and Nav in %)

| Arm | PosR2 | PosErr | IntR2 | IntErr | NuisR2 | Im@1 R2 | Im@5 R2 | Im@10 R2 | Im@10 err | Nav% | States | Time s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pixel-Recon GRU | 97.3 ± 0.8 | 0.198 ± 0.028 | 85.8 ± 4.1 | 0.234 ± 0.030 | 0.013 ± 0.002 | 96.6 ± 0.8 | 93.3 ± 1.5 | 87.8 ± 1.5 | 0.421 ± 0.032 | 80.0 ± 3.3 | 0 ± 0 | 9.0 ± 0.0 |
| Visual Flat JEPA | 79.4 ± 2.6 | 0.580 ± 0.030 | -16.0 ± 0.3 | 0.733 ± 0.017 | 0.001 ± 0.001 | 58.8 ± 10.4 | 16.8 ± 15.1 | -9.1 ± 14.6 | 1.342 ± 0.088 | 74.4 ± 8.4 | 0 ± 0 | 1.2 ± 0.0 |
| Visual GRU-JEPA | 86.0 ± 20.5 | 0.360 ± 0.315 | 59.9 ± 55.8 | 0.323 ± 0.258 | 0.002 ± 0.001 | 33.5 ± 97.9 | 35.1 ± 99.4 | 43.3 ± 87.3 | 0.698 ± 0.662 | 53.3 ± 12.0 | 0 ± 0 | 2.7 ± 0.1 |
| Visual Softmax | 88.9 ± 0.4 | 0.398 ± 0.000 | 35.0 ± 4.3 | 0.536 ± 0.031 | 0.000 ± 0.000 | 87.8 ± 1.2 | 82.7 ± 0.8 | 79.0 ± 1.4 | 0.599 ± 0.034 | 73.3 ± 11.5 | 86 ± 3 | 6.6 ± 0.4 |
| Visual SB-JEPA | 90.7 ± 0.9 | 0.352 ± 0.011 | 41.4 ± 4.6 | 0.503 ± 0.018 | 0.000 ± 0.000 | 89.3 ± 1.1 | 83.9 ± 1.1 | 77.1 ± 1.0 | 0.640 ± 0.006 | 82.2 ± 1.9 | 95 ± 1 | 6.5 ± 0.1 |

## Per seed (s0 / s1 / s2)

| Arm | PosR2 | IntR2 | Im@10 R2 | Nav% |
|---|---|---|---|---|
| Pixel-Recon GRU | 98.1 / 96.5 / 97.2 | 90.3 / 82.4 / 84.6 | 87.2 / 86.8 / 89.6 | 80.0 / 76.7 / 83.3 |
| Visual Flat JEPA | 82.3 / 78.0 / 77.7 | -16.0 / -16.3 / -15.7 | -10.3 / -23.1 / 6.1 | 83.3 / 66.7 / 73.3 |
| Visual GRU-JEPA | 98.3 / 97.3 / 62.4 | 93.9 / 90.3 / -4.6 | 93.0 / 94.5 / -57.4 | 63.3 / 56.7 / 40.0 |
| Visual Softmax | 89.3 / 88.6 / 88.8 | 31.5 / 33.8 / 39.8 | 77.9 / 80.5 / 78.7 | 80.0 / 60.0 / 80.0 |
| Visual SB-JEPA | 91.7 / 90.4 / 89.9 | 46.4 / 40.7 / 37.2 | 78.3 / 76.7 / 76.4 | 83.3 / 80.0 / 83.3 |

## Observations

- **Pixel-Recon GRU is the strongest arm on state decoding and imagination:** PosR2 97.3%, IntR2 85.8%, Im@10 R² 87.8%,
  better than Visual SB-JEPA (90.7 / 41.4 / 77.1%) on every seed. It is the slowest arm (9.0 s).
- **Visual SB-JEPA vs Visual Softmax** (same action-basis MLP + CNN): SB-JEPA is higher on PosR2 (90.7 vs 88.9), IntR2
  (41.4 vs 35.0), Im@1/Im@5 and Nav (82.2 vs 73.3%), and slightly lower on Im@10 R² (77.1 vs 79.0). The margins are small
  compared with the gap to Pixel-Recon GRU.
- **Visual SB-JEPA has the best Nav%** (82.2 ± 1.9) and the most consistent seeds; Pixel-Recon GRU is close (80.0 ± 3.3).
- **Visual GRU-JEPA (rollout-trained) is unstable:** strongest JEPA arm on seeds 0-1 (PosR2 98.3 / 97.3, Im@10 R² 93.0 / 94.5)
  but collapses on seed 2 (PosR2 62.4, IntR2 -4.6, Im@10 R² -57.4). Same pattern as GRU-JEPA in the FSB rollout run.
- In the aliased interior, all JEPA belief arms stay weak (IntR2 35-41%) vs the recon/recurrent arms (86-94% when stable).
