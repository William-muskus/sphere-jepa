# FSB-JEPA K=5 with Default-Autonomous Sparse Gate, 768-state benchmark, Mac Studio M5 Max (Metal GPU)

Code: 92dc41b. `python -u experiments/compositional_sphere_jepa.py --seed {0..4} --out results/fsb-sparse-s{seed}` (defaults).
Config (seed 0): train_steps=30000, test_steps=2000, steps=1200, batch_size=32, chunk_len=24, n_factors=5, n_states=64, n_modes=4, factor_dim=8, kappa=6.0, ent_weight=0.05, indep_weight=0.0, gate_sparsity=0.05, lr_gate=0.01, noise_std=0.2

Wall clock 27-30 s per seed. GPU tests at 92dc41b: **20/20 pass** (`pytest -q tests/test_stage1.py tests/test_sphere_and_jepa.py`, default Metal device). Logs in `logs/fsb-sparse-s*.log`.

## Mean ± std over seeds 0-4 (sample std; accuracies in %)

| Arm | JState | Pose | Int8 | NuisR2 | JIm@1 | JIm@5 | JIm@10 | Room10 | Sw1@10 | Sw2@10 | Bcn10 | Time s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Flat JEPA | 25.3 ± 7.1 | 28.9 ± 1.9 | 12.4 ± 2.7 | 0.049 ± 0.028 | 64.6 ± 15.6 | 25.9 ± 6.8 | 11.3 ± 2.9 | 19.0 ± 1.3 | 67.9 ± 13.9 | 74.1 ± 5.7 | 92.2 ± 3.5 | 0.7 ± 0.0 |
| GRU-JEPA | 44.8 ± 23.3 | 65.1 ± 9.0 | 39.9 ± 11.2 | 0.035 ± 0.019 | 53.6 ± 33.0 | 44.9 ± 29.8 | 33.0 ± 22.2 | 60.6 ± 22.8 | 66.9 ± 19.7 | 74.7 ± 14.5 | 81.0 ± 31.7 | 2.1 ± 0.0 |
| Flat SB-JEPA (S=96) | 11.3 ± 3.6 | 53.3 ± 20.6 | 43.1 ± 27.8 | 0.016 ± 0.019 | 22.6 ± 9.9 | 11.7 ± 4.3 | 8.2 ± 2.6 | 40.6 ± 17.7 | 56.3 ± 17.5 | 66.6 ± 15.2 | 67.3 ± 30.6 | 2.5 ± 0.0 |
| Factored Softmax | 70.4 ± 24.7 | 86.5 ± 4.1 | 69.4 ± 11.5 | 0.084 ± 0.026 | 67.8 ± 19.1 | 26.6 ± 5.9 | 10.4 ± 3.3 | 24.8 ± 6.9 | 58.3 ± 8.0 | 65.6 ± 6.8 | 96.5 ± 7.4 | 7.9 ± 0.5 |
| FSB-JEPA (Uncoupled) | 79.7 ± 26.9 | 99.1 ± 0.5 | 98.3 ± 1.6 | 0.116 ± 0.015 | 76.4 ± 23.9 | 51.9 ± 17.5 | 34.2 ± 12.2 | 69.3 ± 10.6 | 68.0 ± 16.8 | 71.7 ± 9.2 | 100.0 ± 0.0 | 3.2 ± 0.1 |
| FSB-JEPA (Coupled) | 80.0 ± 26.2 | 98.9 ± 0.4 | 96.9 ± 2.7 | 0.118 ± 0.010 | 77.5 ± 27.4 | 59.6 ± 19.1 | 42.8 ± 16.7 | 68.4 ± 15.1 | 74.7 ± 18.7 | 78.4 ± 5.3 | 99.9 ± 0.3 | 9.2 ± 0.1 |

## The requested checks (5-seed means; previous = `fsb-k5`, ceeb100, same seeds)

| Check | Previous (ceeb100) | Now (92dc41b) | Result |
|---|---|---|---|
| NuisR2 back to ~0.02? (Uncoupled) | 0.109 | 0.116 | no |
| NuisR2 back to ~0.02? (Coupled) | 0.129 | 0.118 | no |
| Coupled Room10 >= Uncoupled? | C 59.2 vs U 76.1 | C 68.4 vs U 69.3 | no |
| Coupled beats Uncoupled on JIm@10? | C 35.5 vs U 42.1 | C 42.8 vs U 34.2 (C wins 4/5 seeds) | yes |
| Coupled beats Uncoupled on Sw1@10? | C 69.1 vs U 73.6 | C 74.7 vs U 68.0 (C wins 4/5 seeds) | yes |
| Coupled beats Uncoupled on Sw2@10? | C 79.4 vs U 76.8 | C 78.4 vs U 71.7 (C wins 3/5 seeds) | yes |

## Per seed: Uncoupled vs Coupled FSB-JEPA (%)

| Seed | Arm | JState | JIm@10 | Room10 | Sw1@10 | Sw2@10 | Bcn10 | NuisR2 |
|---|---|---|---|---|---|---|---|---|
| 0 | Uncoupled | 99.3 | 42.5 | 70.4 | 76.1 | 78.6 | 100.0 | 0.097 |
| 0 | Coupled | 98.4 | 30.0 | 44.6 | 81.1 | 78.6 | 100.0 | 0.104 |
| 1 | Uncoupled | 99.8 | 47.1 | 87.1 | 85.4 | 61.8 | 100.0 | 0.137 |
| 1 | Coupled | 99.1 | 65.0 | 84.6 | 94.3 | 77.9 | 99.3 | 0.128 |
| 2 | Uncoupled | 46.1 | 23.6 | 65.0 | 52.1 | 78.9 | 100.0 | 0.123 |
| 2 | Coupled | 46.7 | 28.9 | 77.1 | 50.7 | 74.6 | 100.0 | 0.126 |
| 3 | Uncoupled | 98.7 | 38.6 | 62.5 | 78.6 | 77.9 | 100.0 | 0.112 |
| 3 | Coupled | 99.5 | 56.4 | 66.1 | 87.9 | 87.1 | 100.0 | 0.112 |
| 4 | Uncoupled | 54.8 | 19.3 | 61.4 | 47.9 | 61.4 | 100.0 | 0.112 |
| 4 | Coupled | 56.5 | 33.6 | 69.3 | 59.6 | 73.6 | 100.0 | 0.119 |

## Coupled FSB-JEPA: specialization and gate activity per factor

Each factor labelled by the variable it holds cleanly (probe >= 0.99), else by its best variable with the probe in brackets.

| Seed | factor: variable (gate activity, active states) |
|---|---|
| 0 | f0: sw2 (gate 0.029, 46 st); f1: beacon (gate 0.000, 4 st); f2: (poses 0.71) (gate 0.114, 56 st); f3: (sw1 0.74) (gate 0.072, 60 st); f4: sw1 (gate 0.084, 56 st) |
| 1 | f0: beacon (gate 0.071, 64 st); f1: (poses 0.86) (gate 1.000, 43 st); f2: sw2 (gate 0.096, 54 st); f3: sw1+beacon (gate 0.053, 32 st); f4: sw1 (gate 0.940, 64 st) |
| 2 | f0: beacon (gate 0.082, 62 st); f1: beacon (gate 0.001, 22 st); f2: sw2 (gate 0.117, 64 st); f3: (poses 0.91) (gate 0.049, 60 st); f4: (poses 0.78) (gate 0.000, 48 st) |
| 3 | f0: sw1 (gate 0.533, 59 st); f1: (sw1 0.62) (gate 0.313, 64 st); f2: sw2 (gate 0.072, 58 st); f3: (poses 0.90) (gate 0.027, 43 st); f4: beacon (gate 0.000, 39 st) |
| 4 | f0: sw2 (gate 0.109, 63 st); f1: beacon (gate 0.002, 57 st); f2: (poses 0.73) (gate 0.062, 60 st); f3: (poses 0.86) (gate 0.022, 43 st); f4: beacon (gate 0.049, 61 st) |

### Gate activity grouped by what the factor holds (all seeds)

| Factor holds | n factors | gate activity mean | min | max |
|---|---|---|---|---|
| poses | 0 | | | |
| beacon | 8 | 0.032 | 0.000 | 0.082 |
| sw1 | 4 | 0.402 | 0.053 | 0.940 |
| sw2 | 5 | 0.085 | 0.029 | 0.117 |
| no clean variable | 9 | 0.184 | 0.000 | 1.000 |

### Full specialization tables

Seed 0 (active [46, 4, 56, 60, 56], gate [0.029, 0.0, 0.114, 0.072, 0.084]):
```
factor_0: {'poses': 0.277, 'sw1': 0.541, 'sw2': 1.0, 'beacon': 0.294}
factor_1: {'poses': 0.037, 'sw1': 0.459, 'sw2': 0.499, 'beacon': 1.0}
factor_2: {'poses': 0.709, 'sw1': 0.575, 'sw2': 0.513, 'beacon': 0.278}
factor_3: {'poses': 0.694, 'sw1': 0.742, 'sw2': 0.454, 'beacon': 0.28}
factor_4: {'poses': 0.437, 'sw1': 1.0, 'sw2': 0.464, 'beacon': 0.27}
```
Seed 1 (active [64, 43, 54, 32, 64], gate [0.071, 1.0, 0.096, 0.053, 0.94]):
```
factor_0: {'poses': 0.123, 'sw1': 0.512, 'sw2': 0.577, 'beacon': 0.997}
factor_1: {'poses': 0.857, 'sw1': 0.396, 'sw2': 0.582, 'beacon': 0.239}
factor_2: {'poses': 0.349, 'sw1': 0.455, 'sw2': 1.0, 'beacon': 0.263}
factor_3: {'poses': 0.096, 'sw1': 1.0, 'sw2': 0.496, 'beacon': 1.0}
factor_4: {'poses': 0.404, 'sw1': 1.0, 'sw2': 0.543, 'beacon': 0.353}
```
Seed 2 (active [62, 22, 64, 60, 48], gate [0.082, 0.001, 0.117, 0.049, 0.0]):
```
factor_0: {'poses': 0.102, 'sw1': 0.461, 'sw2': 0.884, 'beacon': 0.999}
factor_1: {'poses': 0.05, 'sw1': 0.452, 'sw2': 0.507, 'beacon': 1.0}
factor_2: {'poses': 0.364, 'sw1': 0.461, 'sw2': 1.0, 'beacon': 0.282}
factor_3: {'poses': 0.914, 'sw1': 0.446, 'sw2': 0.519, 'beacon': 0.258}
factor_4: {'poses': 0.775, 'sw1': 0.454, 'sw2': 0.524, 'beacon': 0.259}
```
Seed 3 (active [59, 64, 58, 43, 39], gate [0.533, 0.313, 0.072, 0.027, 0.0]):
```
factor_0: {'poses': 0.182, 'sw1': 1.0, 'sw2': 0.538, 'beacon': 0.671}
factor_1: {'poses': 0.448, 'sw1': 0.624, 'sw2': 0.545, 'beacon': 0.336}
factor_2: {'poses': 0.261, 'sw1': 0.56, 'sw2': 1.0, 'beacon': 0.263}
factor_3: {'poses': 0.9, 'sw1': 0.517, 'sw2': 0.525, 'beacon': 0.234}
factor_4: {'poses': 0.07, 'sw1': 0.522, 'sw2': 0.511, 'beacon': 1.0}
```
Seed 4 (active [63, 57, 60, 43, 61], gate [0.109, 0.002, 0.062, 0.022, 0.049]):
```
factor_0: {'poses': 0.277, 'sw1': 0.56, 'sw2': 1.0, 'beacon': 0.279}
factor_1: {'poses': 0.108, 'sw1': 0.553, 'sw2': 0.532, 'beacon': 1.0}
factor_2: {'poses': 0.735, 'sw1': 0.577, 'sw2': 0.426, 'beacon': 0.254}
factor_3: {'poses': 0.856, 'sw1': 0.618, 'sw2': 0.401, 'beacon': 0.255}
factor_4: {'poses': 0.088, 'sw1': 0.549, 'sw2': 0.983, 'beacon': 1.0}
```

## Observations

- **NuisR2 did not drop.** With `indep_weight=0` it stays at 0.116 (Uncoupled) / 0.118 (Coupled), the same as with
  `indep_weight=0.5` (0.109 / 0.129) and well above K=3 (0.018 / 0.033). So the covariance penalty was not the cause; the rise
  came with the K=5 change itself (or another change in ceeb100). It is also in Uncoupled, which has no gates.
- **Room10:** Coupled improved (59.2 -> 68.4%) and now about equals Uncoupled (69.3%), but not >= (Uncoupled fell from 76.1%).
  Seed 0 is the outlier (Coupled 44.6 vs 70.4); Coupled is higher on seeds 2-4.
- **Imagination:** Coupled now beats Uncoupled on JIm@10 (42.8 vs 34.2, 4/5 seeds), Sw1@10 (74.7 vs 68.0, 4/5) and Sw2@10
  (78.4 vs 71.7, 3/5). Part of the gap is Uncoupled getting worse than in the previous run (JIm@10 42.1 -> 34.2) with the same seeds.
- **JState is unchanged as a pattern:** both arms ~99% on seeds 0, 1, 3 and both fail on seeds 2 and 4 (46-57%), where no
  factor holds sw1 cleanly in Coupled (seeds 2 and 4 have duplicated beacon factors instead).
- **Gate activity does not separate cleanly into autonomous vs coupled factors:**
  - Beacon factors stay near 0 as hoped (mean 0.032, max 0.082 over 8 factors).
  - sw1 factors are more active on average (mean 0.402) but range 0.053-0.940; sw2 factors are low (0.029-0.117), close to beacon.
  - Pose never has a clean factor (best single-factor probe 0.71-0.91). Pose-leaning factors range from 0.000 to 1.000
    (seed 1 f1 is fully interacting, gate 1.000).
  - So "sw1 and sw2 near 0.22-0.24, autonomous near 0.00" does not hold: sw2 looks autonomous and gates are not consistent per variable.
- The spare slot still does not self-prune (smallest factor per seed: 4, 32, 22, 39, 43 active states), and two seeds hold
  beacon in two factors.
