# Raw-RGB 768-state compositional Visual FSB-JEPA (e77a583), Mac Studio M5 Max (Metal GPU)

`python -u experiments/visual_compositional_jepa.py --seed {0,1,2} --out results/vis-comp-s{seed}` (defaults). ~37 s per seed. GPU tests at e77a583: 24/24 pass.
Config (seed 0): train_steps=25000, test_steps=2000, steps=1000, batch_size=32, chunk_len=24, n_factors=5, n_states=64, n_modes=4, factor_dim=8, kappa=6.0, ent_weight=0.1, gate_sparsity=0.05, rollout_steps=8, lr_gate=0.01, noise_std=0.05, n_distractors=2

## Mean ± std over seeds 0-2 (sample std; accuracies in %)

| Arm | JState | Pose | Int8 | NuisR2 | JIm@1 | JIm@5 | JIm@10 | Room10 | Sw1@10 | Sw2@10 | Bcn10 | Time s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pixel-Recon GRU | 20.7 ± 1.6 | 68.3 ± 4.1 | 47.5 ± 13.4 | 0.014 ± 0.008 | 1.4 ± 1.3 | 1.5 ± 0.7 | 1.7 ± 1.3 | 16.4 ± 6.8 | 58.0 ± 8.4 | 58.0 ± 11.0 | 25.4 ± 0.6 | 10.1 ± 0.0 |
| Visual GRU-JEPA | 16.4 ± 8.4 | 59.2 ± 7.7 | 40.8 ± 8.2 | 0.003 ± 0.005 | 15.4 ± 11.2 | 8.7 ± 7.2 | 4.5 ± 5.0 | 28.5 ± 14.5 | 64.6 ± 17.1 | 59.6 ± 13.8 | 25.8 ± 2.7 | 2.6 ± 0.0 |
| Flat SB-JEPA (S=96) | 7.4 ± 2.6 | 81.9 ± 11.1 | 58.0 ± 29.7 | 0.000 ± 0.000 | 8.2 ± 3.7 | 5.8 ± 1.7 | 5.5 ± 0.4 | 74.6 ± 21.1 | 56.0 ± 25.8 | 56.8 ± 10.4 | 26.1 ± 2.6 | 2.9 ± 0.0 |
| Factored Softmax | 17.6 ± 5.9 | 95.4 ± 1.2 | 73.5 ± 8.8 | 0.004 ± 0.006 | 16.1 ± 6.5 | 7.5 ± 3.1 | 6.3 ± 0.7 | 58.3 ± 3.3 | 83.1 ± 6.1 | 58.2 ± 14.5 | 24.3 ± 2.9 | 7.1 ± 0.1 |
| FSB-JEPA (Uncoupled) | 52.3 ± 41.3 | 99.7 ± 0.3 | 99.3 ± 0.7 | 0.001 ± 0.001 | 50.2 ± 41.3 | 37.0 ± 30.4 | 30.6 ± 23.8 | 78.1 ± 10.2 | 94.0 ± 3.7 | 75.4 ± 7.5 | 50.7 ± 42.7 | 3.2 ± 0.1 |
| FSB-JEPA (Coupled) | 98.3 ± 1.8 | 98.3 ± 1.8 | 92.6 ± 12.9 | 0.000 ± 0.000 | 97.3 ± 1.6 | 89.6 ± 2.9 | 86.1 ± 5.0 | 86.5 ± 4.5 | 99.8 ± 0.2 | 99.5 ± 0.5 | 100.0 ± 0.0 | 8.1 ± 0.1 |

## Filtering-time (not imagined) per-variable decoding, mean over seeds (%)

Joint metrics need all four variables right, so an arm that cannot decode the beacon even while filtering is capped near 25% x the rest.

| Arm | Pose | Sw1 | Sw2 | Beacon | Joint obs | JState |
|---|---|---|---|---|---|---|
| Pixel-Recon GRU | 68.3 | 99.9 | 99.7 | 30.9 | 30.8 | 20.7 |
| Visual GRU-JEPA | 59.2 | 94.0 | 84.5 | 33.5 | 27.9 | 16.4 |
| Flat SB-JEPA (S=96) | 81.9 | 61.3 | 65.5 | 25.9 | 9.2 | 7.4 |
| Factored Softmax | 95.4 | 99.9 | 72.4 | 25.4 | 18.5 | 17.6 |
| FSB-JEPA (Uncoupled) | 99.7 | 100.0 | 100.0 | 52.4 | 52.3 | 52.3 |
| FSB-JEPA (Coupled) | 98.3 | 100.0 | 100.0 | 99.9 | 99.8 | 98.3 |

## Per seed JState / JIm@10 (%)

| Arm | JState s0 / s1 / s2 | JIm@10 s0 / s1 / s2 |
|---|---|---|
| Pixel-Recon GRU | 19.7 / 22.6 / 19.9 | 0.4 / 2.9 / 1.8 |
| Visual GRU-JEPA | 6.7 / 21.6 / 20.9 | 0.4 / 3.2 / 10.0 |
| Flat SB-JEPA (S=96) | 10.2 / 4.9 / 7.0 | 5.0 / 5.7 / 5.7 |
| Factored Softmax | 15.6 / 13.1 / 24.2 | 6.1 / 5.7 / 7.1 |
| FSB-JEPA (Uncoupled) | 27.6 / 29.3 / 100.0 | 19.6 / 14.3 / 57.9 |
| FSB-JEPA (Coupled) | 99.6 / 99.2 / 96.2 | 86.8 / 90.7 / 80.7 |

## Coupled Visual FSB-JEPA: specialization, gate activity, active states

| Seed | sw1 | sw2 | beacon | best poses probe | gate | active_per_factor |
|---|---|---|---|---|---|---|
| 0 | f4 | f2,f3 | f0,f3 | 0.778 (f1) | [0.003, 0.0, 0.098, 0.071, 0.129] | [4, 38, 47, 19, 37] |
| 1 | f4 | f1 | f0 | 0.740 (f2) | [0.001, 0.082, 0.101, 0.0, 0.166] | [8, 6, 42, 31, 34] |
| 2 | f4 | f3 | f1 | 0.791 (f2) | [0.0, 0.002, 0.0, 0.081, 0.368] | [29, 4, 39, 13, 23] |

## Observations

- **Coupled Visual FSB-JEPA beats every other arm on every seed** on JState (98.3 ± 1.8%) and JIm@10 (86.1 ± 5.0%), and on
  Sw1@10 / Sw2@10 / Bcn10 (99.8 / 99.5 / 100%). It is behind Uncoupled on Pose (98.3 vs 99.7) and Int8 (92.6 vs 99.3).
- **The joint-metric gap is mostly the beacon.** Pixel-Recon GRU, Visual GRU-JEPA, Flat SB-JEPA and Factored Softmax decode
  the beacon at chance (25-34%) even during filtering, while decoding sw1/sw2 well (GRU arms 84-100%) and pose at 59-95%.
  Their JState of 7-21% therefore reflects mainly the beacon failure, not a general failure to track the world.
- **Uncoupled is bimodal:** JState 27.6 / 29.3 / 100.0%. On seeds 0-1 it also misses the beacon (filtering beacon ~25-30%);
  on seed 2 it gets everything. Its Room10 (78.1) and Sw1@10 (94.0) are close to Coupled.
- Room10 for Coupled (86.5%) is ahead of all arms, but Flat SB-JEPA (74.6 ± 21.1) and Uncoupled (78.1 ± 10.2) are within its seed spread.
- Coupled still has no clean poses factor (best 0.74-0.79), and beacon/sw2 are duplicated on seed 0.
- Worth checking why the beacon is undecodable for the non-FSB arms (e.g. whether the crystal is only visible from some poses,
  making it a memory task that only the belief filter solves); that determines how to read this comparison.
