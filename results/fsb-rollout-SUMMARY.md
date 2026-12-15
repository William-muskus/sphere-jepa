# FSB-JEPA with open-loop rollout training (54b982d), Mac Studio M5 Max (Metal GPU)

`python -u experiments/compositional_sphere_jepa.py --seed {0..4} --out results/fsb-rollout-s{seed}` (defaults).
Config (seed 0): train_steps=30000, test_steps=2000, steps=1200, batch_size=32, chunk_len=24, n_factors=5, n_states=64, n_modes=4, factor_dim=8, kappa=6.0, ent_weight=0.1, indep_weight=0.0, gate_sparsity=0.05, rollout_steps=8, lr_gate=0.01, noise_std=0.2

~28 s per seed. Compared with `results/fsb-centered-s*` (4aa0f3c, no rollout, same seeds). GPU tests at 54b982d: 23/23 pass.

## Mean ± std over seeds 0-4 (sample std; accuracies in %)

| Arm | JState | Pose | Int8 | NuisR2 | JIm@1 | JIm@5 | JIm@10 | Room10 | Sw1@10 | Sw2@10 | Bcn10 | Time s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Flat JEPA | 28.1 ± 2.1 | 28.4 ± 2.1 | 13.1 ± 2.0 | 0.044 ± 0.012 | 72.0 ± 4.0 | 28.1 ± 2.6 | 12.4 ± 2.3 | 19.2 ± 3.5 | 71.9 ± 4.3 | 78.5 ± 2.9 | 91.6 ± 3.4 | 0.7 ± 0.0 |
| GRU-JEPA | 25.8 ± 2.4 | 58.6 ± 2.4 | 44.6 ± 5.0 | 0.054 ± 0.008 | 14.6 ± 2.6 | 7.5 ± 3.2 | 4.1 ± 1.5 | 26.9 ± 10.0 | 64.4 ± 14.3 | 77.1 ± 5.4 | 26.1 ± 3.2 | 2.9 ± 0.3 |
| Flat SB-JEPA (S=96) | 14.4 ± 2.2 | 36.4 ± 10.8 | 24.9 ± 11.4 | 0.001 ± 0.002 | 33.7 ± 9.7 | 15.9 ± 4.5 | 9.1 ± 3.4 | 25.2 ± 4.8 | 69.1 ± 13.0 | 75.2 ± 12.2 | 64.4 ± 24.8 | 2.5 ± 0.0 |
| Factored Softmax | 92.2 ± 2.4 | 92.3 ± 2.2 | 75.1 ± 13.6 | 0.081 ± 0.028 | 94.8 ± 1.8 | 76.0 ± 4.9 | 51.6 ± 4.4 | 61.5 ± 3.6 | 89.7 ± 2.6 | 85.6 ± 7.1 | 99.9 ± 0.2 | 7.3 ± 0.0 |
| FSB-JEPA (Uncoupled) | 99.4 ± 0.6 | 99.4 ± 0.6 | 97.1 ± 2.2 | 0.094 ± 0.029 | 96.7 ± 1.6 | 74.2 ± 12.1 | 59.0 ± 16.0 | 76.9 ± 16.3 | 90.2 ± 3.9 | 81.6 ± 8.1 | 100.0 ± 0.0 | 2.8 ± 0.1 |
| FSB-JEPA (Coupled) | 99.1 ± 0.7 | 99.1 ± 0.7 | 96.4 ± 2.6 | 0.102 ± 0.027 | 98.3 ± 1.5 | 92.5 ± 4.4 | 83.8 ± 6.6 | 90.9 ± 7.1 | 94.6 ± 2.4 | 96.4 ± 3.9 | 99.7 ± 0.6 | 8.8 ± 0.1 |

## Change vs no-rollout run (5-seed means)

| Arm | JState | JIm@10 | Room10 | Sw1@10 | Sw2@10 | Bcn10 |
|---|---|---|---|---|---|---|
| Flat JEPA | 28.1 -> 28.1 | 12.4 -> 12.4 | 19.3 -> 19.2 | 71.8 -> 71.9 | 78.4 -> 78.5 | 91.6 -> 91.6 |
| GRU-JEPA | 69.2 -> 25.8 | 49.1 -> 4.1 | 63.5 -> 26.9 | 89.4 -> 64.4 | 80.3 -> 77.1 | 97.8 -> 26.1 |
| Flat SB-JEPA (S=96) | 14.4 -> 14.4 | 9.1 -> 9.1 | 25.2 -> 25.2 | 69.1 -> 69.1 | 75.2 -> 75.2 | 64.4 -> 64.4 |
| Factored Softmax | 78.6 -> 92.2 | 10.4 -> 51.6 | 21.1 -> 61.5 | 71.1 -> 89.7 | 64.4 -> 85.6 | 96.6 -> 99.9 |
| FSB-JEPA (Uncoupled) | 98.0 -> 99.4 | 31.4 -> 59.0 | 47.7 -> 76.9 | 78.9 -> 90.2 | 77.5 -> 81.6 | 100.0 -> 100.0 |
| FSB-JEPA (Coupled) | 98.3 -> 99.1 | 25.8 -> 83.8 | 40.3 -> 90.9 | 77.0 -> 94.6 | 76.4 -> 96.4 | 99.2 -> 99.7 |

## Per seed: GRU-JEPA vs Uncoupled vs Coupled (%)

| Seed | Arm | JState | JIm@1 | JIm@10 | Room10 | Sw1@10 | Sw2@10 | Bcn10 |
|---|---|---|---|---|---|---|---|---|
| 0 | GRU-JEPA | 25.6 | 14.6 | 5.4 | 41.8 | 51.1 | 80.0 | 30.4 |
| 0 | (Uncoupled) | 99.8 | 96.8 | 69.3 | 86.1 | 92.5 | 85.0 | 100.0 |
| 0 | (Coupled) | 99.7 | 100.0 | 92.5 | 99.6 | 96.1 | 96.8 | 100.0 |
| 1 | GRU-JEPA | 27.5 | 16.8 | 5.0 | 24.3 | 85.7 | 74.6 | 27.5 |
| 1 | (Uncoupled) | 99.9 | 98.9 | 62.1 | 91.8 | 85.0 | 77.5 | 100.0 |
| 1 | (Coupled) | 99.9 | 96.8 | 75.7 | 80.4 | 94.6 | 98.9 | 100.0 |
| 2 | GRU-JEPA | 27.7 | 10.4 | 1.8 | 15.4 | 52.9 | 77.5 | 21.8 |
| 2 | (Uncoupled) | 98.5 | 95.0 | 42.9 | 61.8 | 94.3 | 75.0 | 100.0 |
| 2 | (Coupled) | 98.5 | 98.2 | 78.9 | 92.5 | 95.0 | 89.6 | 98.6 |
| 3 | GRU-JEPA | 26.6 | 16.4 | 5.0 | 22.1 | 70.7 | 69.6 | 26.4 |
| 3 | (Uncoupled) | 99.7 | 97.5 | 42.5 | 56.8 | 87.1 | 76.1 | 100.0 |
| 3 | (Coupled) | 98.6 | 99.6 | 85.4 | 93.2 | 90.7 | 99.3 | 100.0 |
| 4 | GRU-JEPA | 21.9 | 15.0 | 3.2 | 31.1 | 61.4 | 83.9 | 24.3 |
| 4 | (Uncoupled) | 99.1 | 95.4 | 78.2 | 87.9 | 92.1 | 94.3 | 100.0 |
| 4 | (Coupled) | 99.0 | 96.8 | 86.4 | 88.9 | 96.8 | 97.1 | 100.0 |

## Coupled: specialization, gate activity, active states

| Seed | sw1 | sw2 | beacon | best poses probe | gate_activity_per_factor | active_per_factor | total active |
|---|---|---|---|---|---|---|---|
| 0 | f4 | f3 | f0,f1 | 0.860 (f2) | [0.099, 1.0, 0.268, 0.997, 0.032] | [55, 5, 45, 47, 52] | 204 |
| 1 | f4 | f2 | f3 | 0.762 (f1) | [0.306, 0.01, 0.196, 0.0, 0.996] | [57, 40, 37, 4, 56] | 194 |
| 2 | f0 | f0,f2 | f1,f2 | 0.883 (f3) | [0.086, 0.427, 0.296, 0.0, 0.119] | [47, 56, 33, 42, 53] | 231 |
| 3 | f3 | f4 | f2 | 0.754 (f1) | [0.385, 0.136, 0.0, 0.042, 0.07] | [59, 55, 22, 47, 30] | 213 |
| 4 | f2 | f4 | f0,f2 | 0.875 (f3) | [0.0, 0.075, 0.986, 0.0, 0.131] | [5, 58, 39, 44, 31] | 177 |

Mean total active Coupled states: 273 (no rollout) -> 204 (rollout).

### Full specialization tables

Seed 0:
```
factor_0: {'poses': 0.136, 'sw1': 0.559, 'sw2': 0.612, 'beacon': 0.993}
factor_1: {'poses': 0.039, 'sw1': 0.459, 'sw2': 0.499, 'beacon': 1.0}
factor_2: {'poses': 0.86, 'sw1': 0.547, 'sw2': 0.508, 'beacon': 0.273}
factor_3: {'poses': 0.42, 'sw1': 0.546, 'sw2': 1.0, 'beacon': 0.247}
factor_4: {'poses': 0.495, 'sw1': 1.0, 'sw2': 0.487, 'beacon': 0.262}
```
Seed 1:
```
factor_0: {'poses': 0.736, 'sw1': 0.808, 'sw2': 0.608, 'beacon': 0.234}
factor_1: {'poses': 0.762, 'sw1': 0.418, 'sw2': 0.601, 'beacon': 0.243}
factor_2: {'poses': 0.251, 'sw1': 0.439, 'sw2': 1.0, 'beacon': 0.259}
factor_3: {'poses': 0.052, 'sw1': 0.428, 'sw2': 0.596, 'beacon': 1.0}
factor_4: {'poses': 0.348, 'sw1': 1.0, 'sw2': 0.658, 'beacon': 0.234}
```
Seed 2:
```
factor_0: {'poses': 0.278, 'sw1': 1.0, 'sw2': 1.0, 'beacon': 0.26}
factor_1: {'poses': 0.11, 'sw1': 0.786, 'sw2': 0.819, 'beacon': 1.0}
factor_2: {'poses': 0.107, 'sw1': 0.451, 'sw2': 0.999, 'beacon': 1.0}
factor_3: {'poses': 0.883, 'sw1': 0.441, 'sw2': 0.547, 'beacon': 0.261}
factor_4: {'poses': 0.252, 'sw1': 0.478, 'sw2': 0.504, 'beacon': 0.929}
```
Seed 3:
```
factor_0: {'poses': 0.555, 'sw1': 0.832, 'sw2': 0.516, 'beacon': 0.24}
factor_1: {'poses': 0.754, 'sw1': 0.75, 'sw2': 0.49, 'beacon': 0.235}
factor_2: {'poses': 0.079, 'sw1': 0.523, 'sw2': 0.492, 'beacon': 1.0}
factor_3: {'poses': 0.571, 'sw1': 1.0, 'sw2': 0.497, 'beacon': 0.241}
factor_4: {'poses': 0.156, 'sw1': 0.548, 'sw2': 1.0, 'beacon': 0.249}
```
Seed 4:
```
factor_0: {'poses': 0.051, 'sw1': 0.577, 'sw2': 0.437, 'beacon': 1.0}
factor_1: {'poses': 0.578, 'sw1': 0.947, 'sw2': 0.454, 'beacon': 0.279}
factor_2: {'poses': 0.116, 'sw1': 1.0, 'sw2': 0.454, 'beacon': 0.995}
factor_3: {'poses': 0.875, 'sw1': 0.612, 'sw2': 0.405, 'beacon': 0.267}
factor_4: {'poses': 0.153, 'sw1': 0.936, 'sw2': 1.0, 'beacon': 0.282}
```

## Answers to the four questions

- **Room10 / JIm@10 fixed? Yes, for the factored arms.** Coupled JIm@10 25.8 -> 83.8%, Room10 40.3 -> 90.9%; Uncoupled
  31.4 -> 59.0% and 47.7 -> 76.9%; Factored Softmax 10.4 -> 51.6%. JState stays ~99% for both FSB arms.
- **Coupled ahead of Uncoupled? Yes.** JIm@10 83.8 ± 6.6 vs 59.0 ± 16.0 (Coupled higher on 5/5 seeds), Room10 90.9 vs 76.9
  (4/5 seeds), Sw2@10 96.4 vs 81.6, Sw1@10 94.6 vs 90.2. Coupled is still ~3x slower (8.8 vs 2.8 s).
- **Ahead of rollout-trained GRU-JEPA? Yes, but that comparison is not meaningful: rollout training broke GRU-JEPA.**
  GRU-JEPA fell on every seed: JState 69.2 -> 25.8%, JIm@1 95.6 -> 14.6%, JIm@10 49.1 -> 4.1%, Bcn10 97.8 -> 26.1%.
  Coupled also beats the no-rollout GRU-JEPA (JIm@10 83.8 vs 49.1), which is the fairer reference until the GRU rollout path is fixed.
- **States consolidated? Partly.** Total Coupled active states 273 -> 204 (mean), and some factors shrink to 4-5 states,
  but most factors still use 30-59 of 64.
- **Clean poses factor? No.** Best single-factor poses probe is 0.754-0.883 on every seed (0/25 factors >= 0.99), although
  JState is ~99%, so pose remains spread across factors. Beacon is duplicated on seeds 0, 2, 4 and sw2 on seed 2.
- Flat JEPA and Flat SB-JEPA numbers are identical to the no-rollout run (rollout is not applied to them, as described).
