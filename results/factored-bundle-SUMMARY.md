# Rocket B: FactoredAdaptiveBundleJEPA maiden flight (code 8e724c1), 3 seeds

Mac Studio M5 Max, Python 3.15.3, mlx 0.32.5, Metal GPU.

- Tests: `pytest -q tests/test_stage1.py tests/test_sphere_and_jepa.py` on Metal GPU, **31/31 passed**.
- Command: `python -u experiments/factored_bundle_showdown.py --seed $s --out results/factored-bundle-s$s`.
- Wall clock: 53-54 s per seed. Logs: `logs/factored-bundle-s{0,1,2}.log`. No errors or NaNs.
- World: 16x16x3, 4 factors (Ag1, Ag2, coupled Sw1 at 17-19% flips per step, stochastic beacon at about 35% advances per step). 900 steps.
- Chance levels: Sw1 50%, beacon 25%.

## 3-seed mean ± std

| Arm | Ag1R2 | Ag2R2 | Sw1Acc | BcnAcc | JointTrack | NuisR2 | Im@1 | Im@5 | Im@10 | Ag1Im10 | Ag2Im10 | Sw1Im10 | BcnIm10 | Time | causal_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LeWM (SIGReg) | 61.6 ± 7.1 | 75.4 ± 4.4 | 54.9 ± 9.5 | 24.8 ± 1.5 | 36.7 ± 5.5 | 0.691 ± 0.122 | 30.0 ± 4.5 | -25.7 ± 92.7 | -108.7 ± 215.9 | -234.1 ± 480.9 | -187.2 ± 384.9 | 42.8 ± 2.5 | 25.6 ± 5.4 | 3.2 ± 0.4 | -- |
| Visual GRU-JEPA | 27.1 ± 26.7 | 14.0 ± 57.3 | 49.0 ± 1.8 | 25.3 ± 1.0 | 9.8 ± 8.1 | 0.000 ± 0.000 | 8.0 ± 9.2 | 6.1 ± 11.9 | 4.1 ± 11.4 | 13.4 ± 25.6 | 5.6 ± 64.7 | 48.3 ± 4.4 | 25.6 ± 5.9 | 3.5 ± 0.0 | -- |
| Flat Bundle (K=1) | 22.8 ± 45.6 | 57.6 ± 60.2 | 52.9 ± 2.4 | 25.2 ± 2.2 | 21.6 ± 3.0 | 0.116 ± 0.179 | 18.5 ± 3.1 | 8.4 ± 14.5 | 2.3 ± 20.1 | -31.6 ± 74.9 | 23.4 ± 44.9 | 56.1 ± 6.7 | 28.9 ± 7.5 | 16.5 ± 0.1 | -- |
| FactoredBundle (K=4) | 42.4 ± 43.6 | 18.9 ± 44.5 | 69.9 ± 3.3 | 27.5 ± 2.0 | 26.1 ± 1.8 | 0.076 ± 0.047 | -5.8 ± 25.8 | -89.0 ± 131.1 | -200.2 ± 266.0 | -612.3 ± 976.2 | -183.1 ± 113.3 | 46.1 ± 2.5 | 26.7 ± 3.3 | 29.4 ± 0.1 | 0.106 ± 0.023 |

## parallel_hmm_filter vs serial on Metal GPU (per seed: 0 / 1 / 2)

| L | serial ms | parallel ms | speedup | max belief err |
|---|---|---|---|---|
| 16 | 1.08 / 1.07 / 1.09 | 0.80 / 0.74 / 0.84 | 1.36 / 1.43 / 1.30x | 1.6e-4 |
| 64 | 2.46 / 1.89 / 1.87 | 0.78 / 0.51 / 0.62 | 3.18 / 3.73 / 2.99x | 2.5e-4 |
| 128 | 3.62 / 4.82 / 3.86 | 1.16 / 0.92 / 1.47 | 3.12 / 5.27 / 2.63x | 3.1e-4 |

- Speedup grows with L, reaching 1.3-5.3x, with float32-level belief error (at most 3.1e-4).
- The max evidence error is up to 2.7e-3 (L=128, seed 0).

## Learned parameters

| seed | kappa_k | mean SlotCausalGate adj |
|---|---|---|
| 0 | 14.59, 14.11, 14.47, 14.37 | 0.082 |
| 1 | 12.63, 12.74, 13.42, 13.82 | 0.129 |
| 2 | 12.26, 10.79, 12.81, 12.35 | 0.106 |

## Per-factor specialization: none

All 4 factors decode the same variable on each seed.

| seed | variable decoded by every factor (range) | other variables |
|---|---|---|
| 0 | Ag2, R2 50-61 | Ag1 about -5 |
| 1 | Ag1, R2 66-70 | Ag2 about -4 |
| 2 | Ag1, R2 48-53 | Ag2 about -7 |

Sw1 is 48-62% and the beacon is 23-29% for every factor, i.e. near chance.

## Observations

- **The factored model does not factor.**
  - The 4 slots are redundant copies tracking one agent, a different one per seed.
  - The other agent is not decoded at all. Per-seed Ag1/Ag2 R2: 
    - seed 0: -5.8 / 70.3
    - seed 1: 79.1 / -5.6
    - seed 2: 54.0 / -7.8
  - That is why both Ag means carry about ±44 std.
- **It is best only on Sw1:** 69.9 ± 3.3%, against 49-55% for the others. That is above chance on every seed.
- **The beacon is at chance (24.8-27.5%) for every arm.**
- **LeWM is the best overall model here.**
  - It is the only arm that decodes both agents on every seed (Ag1 61.6, Ag2 75.4).
  - It has the best JointTrack (36.7 vs 26.1) and the best Im@1 (30.0).
  - It still leaks nuisance heavily (NuisR2 0.69).
- **FactoredBundle imagination diverges:** Im@10 is -200 ± 266, with seeds 0 and 2 at -76.8 and -505.5.
- **Flat Bundle (K=1) behaves the same way.** It also tracks only one agent per seed: Ag2 94.5 and 90.2 on seeds 0-1, Ag1 75.0 on seed 2.
