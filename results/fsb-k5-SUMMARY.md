# FSB-JEPA K=5, 768-state compositional benchmark on Mac Studio M5 Max, Metal GPU

Code: ceeb100. `python -u experiments/compositional_sphere_jepa.py --seed {0..4} --out results/fsb-k5-s{seed}` (defaults).
Config (seed 0): train_steps=30000, test_steps=2000, steps=1200, batch_size=32, chunk_len=24, n_factors=5, n_states=64, n_modes=4, factor_dim=8, kappa=6.0, ent_weight=0.05, indep_weight=0.5, lr_gate=0.01, noise_std=0.2

Wall clock ~28-29 s per seed. Logs in `logs/fsb-k5-s*.log`.

## Mean ± std over seeds 0-4 (sample std; accuracies in %)

| Arm | JState | Pose | Int8 | NuisR2 | JIm@1 | JIm@5 | JIm@10 | Room10 | Sw1@10 | Sw2@10 | Bcn10 | Time s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Flat JEPA | 25.3 ± 7.1 | 29.0 ± 1.9 | 12.1 ± 3.0 | 0.049 ± 0.028 | 64.5 ± 15.6 | 25.9 ± 6.8 | 11.2 ± 2.5 | 18.9 ± 1.4 | 68.1 ± 13.0 | 74.1 ± 5.7 | 92.1 ± 3.5 | 0.7 ± 0.0 |
| GRU-JEPA | 55.9 ± 18.0 | 70.5 ± 3.6 | 45.4 ± 6.6 | 0.034 ± 0.014 | 66.0 ± 25.1 | 56.6 ± 23.8 | 41.1 ± 18.8 | 64.6 ± 6.6 | 74.0 ± 19.8 | 79.8 ± 13.6 | 97.0 ± 2.7 | 2.1 ± 0.0 |
| Flat SB-JEPA (S=96) | 11.3 ± 3.6 | 53.3 ± 20.6 | 43.1 ± 27.8 | 0.016 ± 0.019 | 22.6 ± 9.9 | 11.7 ± 4.3 | 8.2 ± 2.6 | 40.6 ± 17.7 | 56.3 ± 17.5 | 66.6 ± 15.2 | 67.3 ± 30.6 | 2.5 ± 0.0 |
| Factored Softmax | 72.0 ± 24.9 | 88.2 ± 3.6 | 75.3 ± 7.9 | 0.107 ± 0.013 | 73.1 ± 22.8 | 33.8 ± 12.3 | 15.4 ± 4.2 | 28.8 ± 4.4 | 69.4 ± 12.8 | 73.9 ± 7.4 | 98.8 ± 2.5 | 8.0 ± 0.5 |
| FSB-JEPA (Uncoupled) | 88.0 ± 24.8 | 98.2 ± 2.0 | 93.8 ± 6.4 | 0.109 ± 0.013 | 85.8 ± 20.7 | 59.1 ± 16.0 | 42.1 ± 8.4 | 76.1 ± 15.9 | 73.6 ± 15.5 | 76.8 ± 4.0 | 100.0 ± 0.0 | 3.2 ± 0.1 |
| FSB-JEPA (Coupled) | 80.3 ± 25.9 | 98.6 ± 1.3 | 95.3 ± 2.9 | 0.129 ± 0.017 | 78.0 ± 26.4 | 58.1 ± 18.7 | 35.5 ± 12.5 | 59.2 ± 9.4 | 69.1 ± 17.4 | 79.4 ± 2.0 | 100.0 ± 0.0 | 9.2 ± 0.1 |

## Per seed: Uncoupled vs Coupled FSB-JEPA (%)

| Seed | Arm | JState | JIm@10 | Sw1@10 | Sw2@10 | Bcn10 |
|---|---|---|---|---|---|---|
| 0 | Uncoupled | 98.4 | 45.4 | 79.3 | 77.1 | 100.0 |
| 0 | Coupled | 98.5 | 34.6 | 72.1 | 77.1 | 100.0 |
| 1 | Uncoupled | 99.7 | 54.3 | 80.7 | 71.8 | 100.0 |
| 1 | Coupled | 99.4 | 47.1 | 84.6 | 78.6 | 100.0 |
| 2 | Uncoupled | 43.6 | 32.1 | 46.1 | 78.6 | 100.0 |
| 2 | Coupled | 46.7 | 27.5 | 50.4 | 81.8 | 100.0 |
| 3 | Uncoupled | 99.2 | 41.8 | 79.3 | 82.1 | 100.0 |
| 3 | Coupled | 99.4 | 48.6 | 86.8 | 81.1 | 100.0 |
| 4 | Uncoupled | 99.1 | 37.1 | 82.9 | 74.3 | 100.0 |
| 4 | Coupled | 57.9 | 19.6 | 51.8 | 78.2 | 100.0 |

## Coupled FSB-JEPA: active states and specialization per factor

Best factor per variable = factor with highest linear-probe accuracy for that variable. 'Clean' = probe >= 0.99.

| Seed | active_per_factor | poses | sw1 | sw2 | beacon | factors holding no variable cleanly |
|---|---|---|---|---|---|---|
| 0 | [64, 9, 62, 54, 63] | 0.776 (f3) | 1.000 (f2) | 1.000 (f0) | 1.000 (f1) | f3 |
| 1 | [64, 44, 57, 11, 64] | 0.820 (f1) | 1.000 (f0) | 1.000 (f2) | 1.000 (f3) | f1, f4 |
| 2 | [38, 43, 64, 50, 48] | 0.849 (f3) | 0.480 (f2) | 1.000 (f2) | 1.000 (f0) | f3, f4 |
| 3 | [57, 63, 64, 36, 31] | 0.794 (f3) | 1.000 (f0) | 1.000 (f2) | 1.000 (f4) | f1, f3 |
| 4 | [64, 61, 64, 45, 63] | 0.777 (f3) | 0.593 (f1) | 1.000 (f4) | 1.000 (f1) | f0, f2, f3 |

### Full specialization tables

Seed 0 (active per factor [64, 9, 62, 54, 63]):
```
factor_0: {'poses': 0.155, 'sw1': 0.601, 'sw2': 1.0, 'beacon': 0.331}
factor_1: {'poses': 0.043, 'sw1': 0.459, 'sw2': 0.497, 'beacon': 1.0}
factor_2: {'poses': 0.444, 'sw1': 1.0, 'sw2': 0.484, 'beacon': 0.277}
factor_3: {'poses': 0.776, 'sw1': 0.668, 'sw2': 0.491, 'beacon': 0.267}
factor_4: {'poses': 0.525, 'sw1': 1.0, 'sw2': 0.474, 'beacon': 0.258}
```
Seed 1 (active per factor [64, 44, 57, 11, 64]):
```
factor_0: {'poses': 0.404, 'sw1': 1.0, 'sw2': 0.598, 'beacon': 0.256}
factor_1: {'poses': 0.82, 'sw1': 0.424, 'sw2': 0.615, 'beacon': 0.235}
factor_2: {'poses': 0.453, 'sw1': 0.405, 'sw2': 1.0, 'beacon': 0.25}
factor_3: {'poses': 0.065, 'sw1': 0.821, 'sw2': 0.562, 'beacon': 1.0}
factor_4: {'poses': 0.154, 'sw1': 0.711, 'sw2': 0.726, 'beacon': 0.793}
```
Seed 2 (active per factor [38, 43, 64, 50, 48]):
```
factor_0: {'poses': 0.085, 'sw1': 0.456, 'sw2': 0.52, 'beacon': 1.0}
factor_1: {'poses': 0.071, 'sw1': 0.457, 'sw2': 0.53, 'beacon': 1.0}
factor_2: {'poses': 0.25, 'sw1': 0.48, 'sw2': 1.0, 'beacon': 0.274}
factor_3: {'poses': 0.849, 'sw1': 0.451, 'sw2': 0.543, 'beacon': 0.268}
factor_4: {'poses': 0.75, 'sw1': 0.442, 'sw2': 0.548, 'beacon': 0.268}
```
Seed 3 (active per factor [57, 63, 64, 36, 31]):
```
factor_0: {'poses': 0.221, 'sw1': 1.0, 'sw2': 0.529, 'beacon': 0.346}
factor_1: {'poses': 0.515, 'sw1': 0.953, 'sw2': 0.512, 'beacon': 0.254}
factor_2: {'poses': 0.323, 'sw1': 0.537, 'sw2': 1.0, 'beacon': 0.269}
factor_3: {'poses': 0.794, 'sw1': 0.516, 'sw2': 0.503, 'beacon': 0.236}
factor_4: {'poses': 0.076, 'sw1': 0.504, 'sw2': 0.531, 'beacon': 1.0}
```
Seed 4 (active per factor [64, 61, 64, 45, 63]):
```
factor_0: {'poses': 0.354, 'sw1': 0.59, 'sw2': 0.771, 'beacon': 0.359}
factor_1: {'poses': 0.169, 'sw1': 0.593, 'sw2': 0.503, 'beacon': 1.0}
factor_2: {'poses': 0.179, 'sw1': 0.588, 'sw2': 0.482, 'beacon': 0.986}
factor_3: {'poses': 0.777, 'sw1': 0.572, 'sw2': 0.423, 'beacon': 0.255}
factor_4: {'poses': 0.358, 'sw1': 0.58, 'sw2': 1.0, 'beacon': 0.272}
```

## Observations

- Coupled is not better than Uncoupled at K=5. Mean JState 80.3 ± 25.9% (Coupled) vs 88.0 ± 24.8% (Uncoupled).
  Per seed they tie on seeds 0-3 (within ~3 points) and Coupled loses on seed 4 (57.9 vs 99.1%). Coupled is ~3x slower (9.2 vs 3.2 s).
- K=5 helps the factored arms overall vs K=3 (Uncoupled JState 74.7 -> 88.0%, Coupled 56.3 -> 80.3%; Bcn10 now 100% on
  every seed for both), but 4 variables are still not captured cleanly on every seed:
  - sw1 has no clean factor on seeds 2 and 4 (best probe 0.480 / 0.593, about chance for 2 values); those are exactly the
    Coupled seeds with low JState (46.7% / 57.9%).
  - Variables are duplicated instead: sw1 in two factors on seed 0 (f2, f4), beacon in two on seed 2 (f0, f1).
  - poses never sits cleanly in one factor (best single-factor probe 0.78-0.85), yet JState reaches 98-99% on seeds
    0, 1, 3, so pose is encoded jointly across factors.
- The spare slot does not self-prune: no factor drops to ~0 active states (min per seed 9-38 of 64). The smallest factor
  is usually the beacon factor (9 states on s0, 11 on s1).
- NuisR2 rose for the factored arms with K=5 (Uncoupled 0.109, Coupled 0.129) vs K=3 (0.018 / 0.033): more nuisance leaks
  into the beliefs with the extra slots.

## Metal GPU tests at ceeb100: 18/20 pass

The collapse fix works: `loss_c` on `x_const` is now 6.9e-8 (sphere) / 5.3e-8 (softmax) on GPU (was 7e-4). Two tests
still miss by small margins, both from the ~1e-3 fp32 GEMM error on Metal:
- `test_sphere_and_jepa::test_sbg_jepa_non_collapse_and_parity`: now fails later, at the MLX-vs-NumPy PMI check:
  -0.135179 vs -0.135531 (3.5e-4, limit 1e-4).
- `test_stage1::test_qwen4_mlx_vlm_compat`: passes the w_bar step, fails at `tests/test_stage1.py:923`: packed KL diff
  1.25e-4 (limit 1e-4). `_probe_wbar` on this lm_head still gives diff = kl_err = 1.40e-3.
