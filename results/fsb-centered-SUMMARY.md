# FSB-JEPA K=5 sparse gate with centered factor prototypes (4aa0f3c), Mac Studio M5 Max (Metal GPU)

`python -u experiments/compositional_sphere_jepa.py --seed {0..4} --out results/fsb-centered-s{seed}` (defaults, kappa=6).
~28 s per seed. Compared with `results/fsb-sparse-s*` (92dc41b, uncentered, same seeds and flags). GPU tests at 4aa0f3c: 21/21 pass.

## Mean ± std over seeds 0-4 (sample std; accuracies in %)

| Arm | JState | Pose | Int8 | NuisR2 | JIm@1 | JIm@5 | JIm@10 | Room10 | Sw1@10 | Sw2@10 | Bcn10 | Time s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Flat JEPA | 28.1 ± 2.1 | 28.4 ± 2.2 | 13.0 ± 1.7 | 0.045 ± 0.012 | 71.9 ± 4.1 | 28.1 ± 2.6 | 12.4 ± 2.1 | 19.3 ± 3.5 | 71.8 ± 4.3 | 78.4 ± 2.8 | 91.6 ± 3.3 | 0.7 ± 0.0 |
| GRU-JEPA | 69.2 ± 6.9 | 69.3 ± 6.9 | 49.7 ± 9.7 | 0.013 ± 0.004 | 95.6 ± 4.6 | 77.0 ± 8.9 | 49.1 ± 8.8 | 63.5 ± 16.2 | 89.4 ± 1.5 | 80.3 ± 8.7 | 97.8 ± 5.0 | 2.1 ± 0.0 |
| Flat SB-JEPA (S=96) | 14.4 ± 2.2 | 36.4 ± 10.8 | 24.9 ± 11.4 | 0.001 ± 0.002 | 33.7 ± 9.7 | 15.9 ± 4.5 | 9.1 ± 3.4 | 25.2 ± 4.8 | 69.1 ± 13.0 | 75.2 ± 12.2 | 64.4 ± 24.8 | 2.5 ± 0.0 |
| Factored Softmax | 78.6 ± 4.3 | 78.7 ± 4.3 | 59.5 ± 7.0 | 0.085 ± 0.022 | 84.9 ± 3.9 | 29.6 ± 5.5 | 10.4 ± 2.8 | 21.1 ± 4.4 | 71.1 ± 5.1 | 64.4 ± 3.1 | 96.6 ± 6.5 | 7.7 ± 0.0 |
| FSB-JEPA (Uncoupled) | 98.0 ± 1.3 | 98.0 ± 1.4 | 95.8 ± 2.7 | 0.087 ± 0.020 | 94.2 ± 2.7 | 57.3 ± 2.9 | 31.4 ± 6.3 | 47.7 ± 10.9 | 78.9 ± 2.3 | 77.5 ± 6.0 | 100.0 ± 0.0 | 3.1 ± 0.0 |
| FSB-JEPA (Coupled) | 98.3 ± 0.9 | 98.3 ± 0.9 | 92.9 ± 5.9 | 0.103 ± 0.026 | 94.1 ± 1.7 | 55.6 ± 4.9 | 25.8 ± 3.7 | 40.3 ± 4.8 | 77.0 ± 8.4 | 76.4 ± 2.3 | 99.2 ± 1.8 | 9.2 ± 0.0 |

## Change vs uncentered run (5-seed means)

| Arm | JState before -> after | JIm@10 before -> after | Room10 before -> after | NuisR2 before -> after |
|---|---|---|---|---|
| Flat JEPA | 25.3 -> 28.1 | 11.3 -> 12.4 | 19.0 -> 19.3 | 0.049 -> 0.045 |
| GRU-JEPA | 44.8 -> 69.2 | 33.0 -> 49.1 | 60.6 -> 63.5 | 0.035 -> 0.013 |
| Flat SB-JEPA (S=96) | 11.3 -> 14.4 | 8.2 -> 9.1 | 40.6 -> 25.2 | 0.016 -> 0.001 |
| Factored Softmax | 70.4 -> 78.6 | 10.4 -> 10.4 | 24.8 -> 21.1 | 0.084 -> 0.085 |
| FSB-JEPA (Uncoupled) | 79.7 -> 98.0 | 34.2 -> 31.4 | 69.3 -> 47.7 | 0.116 -> 0.087 |
| FSB-JEPA (Coupled) | 80.0 -> 98.3 | 42.8 -> 25.8 | 68.4 -> 40.3 | 0.118 -> 0.103 |

## Per seed: Uncoupled vs Coupled (%)

| Seed | Arm | JState | JIm@10 | Sw1@10 | Sw2@10 | Room10 | Bcn10 |
|---|---|---|---|---|---|---|---|
| 0 | Uncoupled | 98.4 | 29.6 | 82.1 | 76.1 | 41.4 | 100.0 |
| 0 | Coupled | 99.9 | 30.4 | 83.6 | 79.3 | 44.3 | 96.1 |
| 1 | Uncoupled | 96.2 | 35.0 | 77.5 | 70.4 | 58.9 | 100.0 |
| 1 | Coupled | 98.4 | 22.5 | 68.6 | 77.1 | 36.8 | 100.0 |
| 2 | Uncoupled | 99.2 | 22.5 | 80.4 | 73.9 | 37.1 | 100.0 |
| 2 | Coupled | 97.5 | 24.6 | 82.5 | 76.1 | 33.9 | 100.0 |
| 3 | Uncoupled | 99.2 | 30.7 | 76.4 | 85.4 | 41.1 | 100.0 |
| 3 | Coupled | 97.9 | 28.9 | 83.2 | 76.4 | 41.4 | 100.0 |
| 4 | Uncoupled | 97.1 | 39.3 | 78.2 | 81.8 | 60.0 | 100.0 |
| 4 | Coupled | 97.9 | 22.5 | 67.1 | 72.9 | 45.0 | 100.0 |

## Coupled: which factor holds each variable cleanly (probe >= 0.99), gate activity, active states

| Seed | sw1 | sw2 | beacon | best poses probe | gate_activity_per_factor | active_per_factor |
|---|---|---|---|---|---|---|
| 0 | f4 | f3 | f0,f1 | 0.838 (f2) | [0.147, 0.054, 0.327, 0.999, 0.081] | [64, 52, 51, 50, 55] |
| 1 | f4 | **none** | f3 | 0.725 (f0) | [0.31, 0.058, 0.319, 0.017, 0.69] | [61, 50, 64, 45, 61] |
| 2 | f1 | f2 | f0 | 0.633 (f3) | [0.0, 0.186, 0.492, 0.172, 0.166] | [4, 60, 61, 62, 64] |
| 3 | f3 | f4 | f2 | 0.734 (f1) | [0.205, 0.048, 0.0, 0.063, 0.06] | [63, 58, 29, 57, 64] |
| 4 | f2 | f4 | f0 | 0.666 (f1) | [0.0, 0.083, 0.416, 0.0, 0.743] | [51, 64, 64, 50, 63] |

### Gate activity grouped by what the factor holds (all seeds)

| Factor holds | n factors | mean | min | max |
|---|---|---|---|---|
| beacon | 6 | 0.036 | 0.000 | 0.147 |
| sw1 | 5 | 0.287 | 0.063 | 0.690 |
| sw2 | 4 | 0.574 | 0.060 | 0.999 |
| poses | 0 |  | | |
| no clean variable | 10 | 0.169 | 0.000 | 0.327 |

### Full specialization tables

Seed 0:
```
factor_0: {'poses': 0.171, 'sw1': 0.544, 'sw2': 0.552, 'beacon': 0.999}
factor_1: {'poses': 0.064, 'sw1': 0.502, 'sw2': 0.497, 'beacon': 1.0}
factor_2: {'poses': 0.838, 'sw1': 0.558, 'sw2': 0.489, 'beacon': 0.267}
factor_3: {'poses': 0.418, 'sw1': 0.527, 'sw2': 1.0, 'beacon': 0.251}
factor_4: {'poses': 0.53, 'sw1': 1.0, 'sw2': 0.467, 'beacon': 0.268}
```
Seed 1:
```
factor_0: {'poses': 0.725, 'sw1': 0.873, 'sw2': 0.545, 'beacon': 0.232}
factor_1: {'poses': 0.615, 'sw1': 0.443, 'sw2': 0.921, 'beacon': 0.267}
factor_2: {'poses': 0.18, 'sw1': 0.57, 'sw2': 0.966, 'beacon': 0.777}
factor_3: {'poses': 0.083, 'sw1': 0.726, 'sw2': 0.517, 'beacon': 1.0}
factor_4: {'poses': 0.343, 'sw1': 0.998, 'sw2': 0.989, 'beacon': 0.224}
```
Seed 2:
```
factor_0: {'poses': 0.043, 'sw1': 0.447, 'sw2': 0.524, 'beacon': 1.0}
factor_1: {'poses': 0.53, 'sw1': 1.0, 'sw2': 0.483, 'beacon': 0.254}
factor_2: {'poses': 0.53, 'sw1': 0.468, 'sw2': 1.0, 'beacon': 0.259}
factor_3: {'poses': 0.633, 'sw1': 0.576, 'sw2': 0.931, 'beacon': 0.255}
factor_4: {'poses': 0.336, 'sw1': 0.532, 'sw2': 0.572, 'beacon': 0.889}
```
Seed 3:
```
factor_0: {'poses': 0.573, 'sw1': 0.522, 'sw2': 0.915, 'beacon': 0.27}
factor_1: {'poses': 0.734, 'sw1': 0.831, 'sw2': 0.532, 'beacon': 0.241}
factor_2: {'poses': 0.07, 'sw1': 0.516, 'sw2': 0.535, 'beacon': 1.0}
factor_3: {'poses': 0.557, 'sw1': 1.0, 'sw2': 0.5, 'beacon': 0.248}
factor_4: {'poses': 0.152, 'sw1': 0.539, 'sw2': 1.0, 'beacon': 0.74}
```
Seed 4:
```
factor_0: {'poses': 0.061, 'sw1': 0.633, 'sw2': 0.46, 'beacon': 1.0}
factor_1: {'poses': 0.666, 'sw1': 0.94, 'sw2': 0.393, 'beacon': 0.269}
factor_2: {'poses': 0.177, 'sw1': 0.992, 'sw2': 0.485, 'beacon': 0.986}
factor_3: {'poses': 0.626, 'sw1': 0.899, 'sw2': 0.442, 'beacon': 0.271}
factor_4: {'poses': 0.215, 'sw1': 0.961, 'sw2': 1.0, 'beacon': 0.267}
```

## Observations

- **The centering fix resolves seeds 2 and 4 for JState.** Coupled 99.9 / 98.4 / 97.5 / 97.9 / 97.9%, Uncoupled
  98.4 / 96.2 / 99.2 / 99.2 / 97.1%; means 98.3 ± 0.9 and 98.0 ± 1.3 (were 80.0 and 79.7). sw1 now has a clean Coupled
  factor on all 5 seeds; sw2 has none on seed 1. Beacon is still duplicated once (seed 0: f0, f1).
- **Coupled and Uncoupled are tied on JState** (98.3 vs 98.0), and Uncoupled is ahead on imagination: JIm@10 31.4 vs 25.8
  (Coupled wins 2/5 seeds), Room10 47.7 vs 40.3. Coupled is 3x slower (9.2 vs 3.1 s).
- **Imagination got worse for both FSB arms after the fix:** Coupled JIm@10 42.8 -> 25.8, Room10 68.4 -> 40.3; Uncoupled
  JIm@10 34.2 -> 31.4, Room10 69.3 -> 47.7. So the earlier Coupled imagination lead does not survive on the corrected environment.
- **GRU-JEPA is now the best arm on multi-step imagination:** JIm@10 49.1 ± 8.8 (vs 31.4 Uncoupled, 25.8 Coupled),
  JIm@5 77.0 vs 57.3 / 55.6, Room10 63.5 vs 47.7 / 40.3, Sw1@10 89.4 vs 78.9 / 77.0. FSB arms win clearly on JState / Pose / Int8.
- **Gate activity:** beacon factors stay low (mean 0.036, max 0.147). sw1 (mean 0.287) and sw2 (mean 0.574) factors are more
  active, but with wide ranges (0.06-0.69 and 0.06-1.00), so the separation is a tendency, not clean per factor.
- NuisR2 dropped somewhat for the FSB arms (0.087 / 0.103, from 0.116 / 0.118) but is still well above K=3 levels.
