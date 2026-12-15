# AdaptiveBundleSBJEPA 3-in-1 audit stress test (code cca275a), 3 seeds

- Command: `python -u experiments/adaptive_bundle_stress_test.py --seed $s --out results/adaptive-bundle-s$s`.
- Wall clock: 59 s per seed. Logs: `logs/adaptive-bundle-s{0,1,2}.log`. No errors or NaNs.
- Environment: the log header says "Two-Doorway Aliased **16x16x3** RGB, steps=900". It is not 64x64.
- Units: `LightR2` here is in percent, unlike the 0-1 fraction in the showdown.

## 3-seed mean ± std
### Adaptive Bundle 3-in-1 stress test (16x16 Two-Doorway)

| Arm | PosR2 | IntR2 | ColdR2 | CrossNav% | BrickedT1% | BrickedT2% | RetentionR2 | Time | LightR2 | AdaptEdits |
|---|---|---|---|---|---|---|---|---|---|---|
| Visual GRU-JEPA | 47.2 ± 6.5 | 15.3 ± 2.1 | -10.7 ± 3.8 | 1.7 ± 2.9 | 0.000 ± 0.000 | 0.000 ± 0.000 | 47.2 ± 6.5 | 3.3 ± 0.0 | 18.5 ± 13.5 | -- |
| Fiber SB-JEPA (v1) | 23.4 ± 20.0 | -12.6 ± 10.4 | -10.5 ± 9.1 | 5.0 ± 5.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 23.4 ± 20.0 | 15.8 ± 0.1 | 24.7 ± 9.5 | -- |
| Bundle (Frozen/CEM) | 57.2 ± 25.7 | 13.3 ± 8.2 | -20.1 ± 4.2 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 57.2 ± 25.7 | 28.9 ± 0.1 | 3.9 ± 3.3 | -- |
| Bundle (Bellman+Adapt) | 57.2 ± 25.7 | 13.3 ± 8.2 | -20.1 ± 4.2 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 57.1 ± 25.7 | 28.9 ± 0.1 | 3.9 ± 3.3 | 0.625 ± 0.512 |

AdaptEdits per seed: 0.19 / 0.50 / 1.19.

Per-seed PosR2:

| Arm | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Visual GRU-JEPA | 51.5 | 50.3 | 39.7 |
| Fiber SB-JEPA v1 | 32.3 | 37.3 | 0.5 |
| Bundle | 73.7 | 70.4 | 27.6 |

## Observations

- **Light leakage: the bundle wins.** LightR2 is 3.9 ± 3.3%, against 18.5% for GRU-JEPA and 24.7% for Fiber v1. The causal decoupling does suppress the lighting shortcut.
- **Filtering: the bundle wins on 2 of 3 seeds.** It has the best PosR2 on seeds 0 and 1 (73.7 and 70.4), but drops to 27.6 on seed 2, below GRU-JEPA. IntR2 (13.3) is about level with GRU-JEPA (15.3).
- **Cold aliasing (ColdR2) fails for every arm.** All values are negative; the bundle is the worst at -20.1.
- **All the navigation and adaptation metrics are zero, so these gaps are not tested by this run.**
  - CrossNav% is 0% for both bundle arms on all seeds, and 0-10% for the others.
  - BrickedT1% and BrickedT2% are 0% for every arm on every seed, so the one-shot "bricked doorway" adaptation (T1 to T2) cannot be measured.
- **"Bellman+Adapt" is identical to "Frozen/CEM".**
  - PosR2, IntR2, ColdR2, LightR2 and CrossNav% match to every digit on all seeds.
  - RetentionR2 differs only on seed 1 (70.2 vs 70.4).
  - With 0.2-1.2 adaptation edits per episode and no navigation successes, the global Bellman planner and the fast weights have no measurable effect.
  - A sanity check worth running: can any policy, such as an oracle with true positions, solve CrossNav and Bricked in this environment and budget? If not, the task or success threshold is too hard. If so, the planner is the issue.
- RetentionR2 equals PosR2 for every arm except the adapted bundle on seed 1. That is consistent with there being almost no edits to forget from.
