# FSB-JEPA K=5 sparse gate: kappa 12 vs kappa 6 (Mac Studio, Metal GPU)

Code: 2401c7e (= 92dc41b code). `python -u experiments/compositional_sphere_jepa.py --kappa 12 --seed {0..4} --out results/fsb-kappa12-s{seed}`;
all other flags default. kappa 6 numbers are `results/fsb-sparse-s*` (same seeds). ~28 s per seed. Logs: `logs/fsb-kappa12-s*.log`.

## Per-seed JState (%) and 5-seed means

| Run | Arm | s0 | s1 | s2 | s3 | s4 | mean JState | mean JIm@10 | mean Room10 | mean Sw1@10 | mean Sw2@10 | mean NuisR2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kappa 6 | Uncoupled | 99.3 | 99.8 | 46.1 | 98.7 | 54.8 | 79.7 | 34.2 | 69.3 | 68.0 | 71.7 | 0.116 |
| kappa 6 | Coupled | 98.4 | 99.1 | 46.7 | 99.5 | 56.5 | 80.0 | 42.8 | 68.4 | 74.7 | 78.4 | 0.118 |
| kappa 12 | Uncoupled | 97.5 | 96.5 | 42.6 | 94.3 | 53.9 | 77.0 | 19.8 | 40.0 | 67.2 | 70.7 | 0.132 |
| kappa 12 | Coupled | 98.4 | 99.0 | 44.7 | 98.9 | 54.1 | 79.0 | 11.6 | 26.0 | 58.4 | 69.4 | 0.132 |

## Coupled factors holding each variable cleanly (probe >= 0.99), and gate activity

| Seed | kappa 6: sw1 / sw2 / beacon | kappa 12: sw1 / sw2 / beacon | kappa 12 gate activity |
|---|---|---|---|
| 0 | f4 / f0 / f1 | f3,f4 / f1 / f0,f1 | [0.173, 0.162, 0.568, 0.703, 0.347] |
| 1 | f3,f4 / f2 / f0,f3 | f3 / f1 / f0 | [0.409, 0.3, 0.691, 0.38, 0.4] |
| 2 | none / f2 / f0,f1 | none / f3 / f0,f1 | [0.056, 0.179, 0.147, 0.0, 0.548] |
| 3 | f0 / f2 / f4 | f0,f1 / none / f3 | [0.308, 0.612, 0.741, 0.386, 0.654] |
| 4 | none / f0 / f1,f4 | none / f1 / f2,f4 | [0.074, 0.234, 0.263, 0.727, 0.829] |

## All 6 arms at kappa 12 (5-seed mean, %)

| Arm | JState | Pose | JIm@10 | Room10 | Sw1@10 | Sw2@10 | Bcn10 | NuisR2 |
|---|---|---|---|---|---|---|---|---|
| Flat JEPA | 25.3 | 29.0 | 11.1 | 19.0 | 67.6 | 74.4 | 92.1 | 0.049 |
| GRU-JEPA | 49.8 | 67.2 | 23.0 | 52.0 | 69.4 | 76.1 | 62.7 | 0.037 |
| Flat SB-JEPA (S=96) | 11.3 | 53.3 | 8.2 | 40.6 | 56.3 | 66.6 | 67.3 | 0.016 |
| Factored Softmax | 47.1 | 78.0 | 3.2 | 15.7 | 52.9 | 58.6 | 80.6 | 0.122 |
| FSB-JEPA (Uncoupled) | 77.0 | 95.1 | 19.8 | 40.0 | 67.2 | 70.7 | 95.1 | 0.132 |
| FSB-JEPA (Coupled) | 79.0 | 97.3 | 11.6 | 26.0 | 58.4 | 69.4 | 90.1 | 0.132 |

## Result: the kappa-12 prediction does not hold

- JState does not reach ~99% on 5/5 seeds: Coupled is 98.4 / 99.0 / 44.7 / 98.9 / 54.1% (mean 79.0 vs 80.0 at kappa 6).
  Seeds 2 and 4 fail exactly as before.
- Beacon duplication is not removed: Coupled holds beacon in two factors on seeds 0, 2 and 4 at kappa 12 (vs seeds 2 and 4 at
  kappa 6). sw1 still has no clean factor on seeds 2 and 4, and sw2 loses its clean factor on seed 3.
- Multi-step imagination gets much worse: Coupled JIm@10 42.8 -> 11.6%, Uncoupled 34.2 -> 19.8%.
- Gates are no longer sparse: Coupled gate activity rises to 0.0-0.83 on most factors (see table), versus beacon factors
  near 0 at kappa 6.
- NuisR2 rises slightly (0.118 -> 0.132).
