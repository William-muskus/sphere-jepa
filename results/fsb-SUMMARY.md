# FSB-JEPA 768-state compositional benchmark on Mac Studio M5 Max, Metal GPU

Code: eba6edc. `python -u experiments/compositional_sphere_jepa.py --seed {0,1,2} --out results/fsb-768-s{seed}`.
Wall clock 20 s / 16 s / 17 s. Logs in `logs/fsb-768-s*.log`.

## Mean ± std over seeds 0-2 (sample std; accuracies in %)

| Arm | JState | Pose | Int8 | NuisR2 | JIm@1 | JIm@5 | JIm@10 | Room10 | Sw1@10 | Sw2@10 | Bcn10 | Time s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Flat JEPA | 23.0 ± 8.6 | 28.7 ± 2.4 | 11.5 ± 6.8 | 0.015 ± 0.014 | 54.6 ± 16.4 | 19.3 ± 8.4 | 6.5 ± 1.6 | 16.1 ± 2.6 | 65.6 ± 14.9 | 66.4 ± 10.3 | 88.0 ± 6.8 | 0.5 ± 0.0 |
| GRU-JEPA | 58.8 ± 21.9 | 71.7 ± 2.0 | 46.6 ± 5.7 | 0.007 ± 0.005 | 71.8 ± 27.7 | 59.8 ± 20.6 | 37.7 ± 10.9 | 66.5 ± 11.6 | 73.0 ± 26.1 | 78.6 ± 7.7 | 93.6 ± 6.1 | 1.7 ± 0.2 |
| Flat SB-JEPA (S=96) | 9.5 ± 0.9 | 67.8 ± 24.1 | 41.6 ± 13.2 | 0.017 ± 0.015 | 13.1 ± 4.9 | 9.4 ± 3.0 | 7.0 ± 1.8 | 49.9 ± 20.9 | 58.0 ± 25.0 | 54.3 ± 6.4 | 56.3 ± 38.5 | 1.8 ± 0.2 |
| Factored Softmax | 32.9 ± 20.8 | 78.2 ± 10.8 | 75.0 ± 19.6 | 0.021 ± 0.035 | 36.0 ± 23.8 | 13.2 ± 8.4 | 4.2 ± 3.5 | 18.5 ± 0.7 | 56.4 ± 14.1 | 58.7 ± 10.7 | 68.8 ± 37.0 | 4.5 ± 1.1 |
| FSB-JEPA (Uncoupled) | 74.7 ± 27.0 | 91.8 ± 5.2 | 80.7 ± 10.8 | 0.018 ± 0.019 | 74.5 ± 25.6 | 51.1 ± 10.6 | 37.6 ± 8.1 | 66.5 ± 30.5 | 70.7 ± 15.8 | 77.3 ± 4.5 | 100.0 ± 0.0 | 2.1 ± 0.0 |
| FSB-JEPA (Coupled) | 56.3 ± 37.4 | 97.0 ± 3.9 | 91.6 ± 9.3 | 0.033 ± 0.016 | 56.1 ± 37.9 | 48.5 ± 32.6 | 32.3 ± 23.4 | 63.9 ± 13.0 | 70.0 ± 19.7 | 85.2 ± 5.2 | 74.8 ± 43.7 | 5.0 ± 0.3 |

## Per-seed JState / Bcn10 (%), to show the spread

| Arm | s0 JState | s1 JState | s2 JState | s0 Bcn10 | s1 Bcn10 | s2 Bcn10 |
|---|---|---|---|---|---|---|
| Flat JEPA | 25.4 | 30.2 | 13.4 | 83.2 | 95.7 | 85.0 |
| GRU-JEPA | 68.8 | 73.9 | 33.7 | 87.9 | 92.9 | 100.0 |
| Flat SB-JEPA (S=96) | 9.7 | 8.6 | 10.3 | 22.5 | 48.2 | 98.2 |
| Factored Softmax | 11.2 | 52.8 | 34.8 | 26.1 | 91.1 | 89.3 |
| FSB-JEPA (Uncoupled) | 85.8 | 94.5 | 44.0 | 100.0 | 100.0 | 100.0 |
| FSB-JEPA (Coupled) | 28.1 | 98.7 | 42.0 | 24.3 | 100.0 | 100.0 |

## Coupled FSB-JEPA factor specialization (linear-probe accuracy per factor)

Seed 0:
```
factor_0: {'poses': 0.332, 'sw1': 0.585, 'sw2': 1.0, 'beacon': 0.253}
factor_1: {'poses': 0.885, 'sw1': 0.553, 'sw2': 0.489, 'beacon': 0.254}
factor_2: {'poses': 0.508, 'sw1': 1.0, 'sw2': 0.462, 'beacon': 0.272}
```
Seed 1:
```
factor_0: {'poses': 0.476, 'sw1': 0.582, 'sw2': 1.0, 'beacon': 0.222}
factor_1: {'poses': 0.062, 'sw1': 1.0, 'sw2': 0.554, 'beacon': 1.0}
factor_2: {'poses': 0.906, 'sw1': 0.438, 'sw2': 0.58, 'beacon': 0.253}
```
Seed 2:
```
factor_0: {'poses': 0.247, 'sw1': 0.445, 'sw2': 0.501, 'beacon': 1.0}
factor_1: {'poses': 0.806, 'sw1': 0.45, 'sw2': 0.518, 'beacon': 0.345}
factor_2: {'poses': 0.34, 'sw1': 0.444, 'sw2': 1.0, 'beacon': 0.631}
```

## Observations

- Seed variance is very large for the factored arms. Coupled FSB-JEPA JState is 28.1 / 98.7 / 42.0% and
  Uncoupled 85.8 / 94.5 / 44.0%; three seeds are not enough to rank Coupled vs Uncoupled.
- Coupled wins clearly on only one seed (s1). On s0 no factor learns the beacon (probe 0.22-0.27, chance level
  for 4 values), and JState / Bcn10 collapse (28.1% / 24.3%) while Pose stays at 99.9%. On s1 and s2 one factor
  does capture the beacon (1.0). Which factor carries which variable changes per seed.
- Flat SB-JEPA (S=96) has low JState (8.6-10.3%) on all seeds, consistent with the capacity wall.

## GPU-only test failures at eba6edc (17/20 pass on Metal; diagnostics in `logs/gpu-test-diag.log`, script `logs/gpu_test_diag.py`)

Root cause for all three: MLX float32 matmul on the Metal GPU has ~1e-3 relative error
(64x256x256 matmul vs float64: 7.6e-4 on GPU, 6.8e-7 on CPU).

- (a) `test_sbg_jepa_non_collapse_and_parity`: on `x_const`, `max|scores - scores[0]| = 0` and `max|log_r| = 2.4e-7`
  on both GPU and CPU, yet `loss_c` = 6.97e-4 (sphere) / 7.29e-4 (softmax) on GPU vs -1.5e-8 / -7.3e-8 on CPU.
  `rowsum(T)` is exact (1.2e-7) but `sum(b @ T_flat)` drifts by 3.6e-4 per step on GPU (0 on CPU): the filter
  leaks probability mass through the GEMM, and 11 steps add up to ~7e-4.
- (b) `test_qwen4_mlx_vlm_compat`: `_probe_wbar` on the test's `Linear` lm_head gives `z_raw.dtype=float32`,
  `diff=1.40e-3`, `kl_err=1.40e-3`, above the 1e-3 thresholds, so `use_wbar=False`.
- New: `test_factored_sbg_distributive_law_and_grads`: sphere fast vs brute 0.445449 vs 0.445305 (1.44e-4, limit 1e-4),
  same matmul-precision cause.

Implication beyond tests: the GPU belief filter is not exactly normalized at the 1e-4 level. Renormalizing
`b_pred` after the GEMM (or the loss using log(c_t / sum(b_pred))) would remove the collapsed-input loss on GPU.
