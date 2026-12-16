# AdaptiveBundleSBJEPA 3-in-1 stress test v2 (code c084e30), 3 seeds

- Command: `python -u experiments/adaptive_bundle_stress_test.py --seed $s --out results/adaptive-bundle-v2-s$s`.
- Wall clock: 61 s per seed. Logs: `logs/adaptive-bundle-v2-s{0,1,2}.log`. No errors or NaNs.
- Environment: 16x16 Two-Doorway.
- Baselines (identical on all 3 seeds):
  - **Random Policy:** CrossNav 0%, Bricked 0%.
  - **Oracle Shortest-Path:** CrossNav 100%, BrickedT1 100%, BrickedT2 100%.

## 3-seed mean ± std
### AdaptiveBundle stress test v2 (16x16)

| Arm | PosR2 | IntR2 | ColdR2 | CrossNav% | BrickedT1% | BrickedT2% | RetentionR2 | Time | LightR2 | AdaptEdits |
|---|---|---|---|---|---|---|---|---|---|---|
| Visual GRU-JEPA | 47.2 ± 6.5 | 15.3 ± 2.1 | 18.4 ± 4.1 | 6.7 ± 7.6 | 0.000 ± 0.000 | 0.000 ± 0.000 | 47.2 ± 6.5 | 3.3 ± 0.0 | 18.5 ± 13.5 | -- |
| Fiber SB-JEPA (v1) | 23.8 ± 19.3 | -11.0 ± 10.5 | 9.7 ± 8.2 | 1.7 ± 2.9 | 0.000 ± 0.000 | 0.000 ± 0.000 | 23.8 ± 19.3 | 15.9 ± 0.0 | 24.3 ± 9.5 | -- |
| Bundle (Frozen/CEM) | 73.4 ± 0.3 | 11.1 ± 5.8 | 16.5 ± 8.3 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 73.4 ± 0.3 | 29.0 ± 0.0 | 1.1 ± 1.0 | -- |
| Bundle (Bellman+Adapt) | 73.4 ± 0.3 | 11.1 ± 5.8 | 16.5 ± 8.3 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 73.4 ± 0.2 | 29.0 ± 0.0 | 1.1 ± 1.0 | 12.2 ± 5.9 |

AdaptEdits per seed: 7.6 / 18.9 / 10.1.

## Per seed (seeds 0 / 1 / 2)

| Arm | PosR2 | ColdR2 | LightR2 % | CrossNav% | BrickedT1% -> T2% | RetentionR2 |
|---|---|---|---|---|---|---|
| Visual GRU-JEPA | 51.5 / 50.3 / 39.7 | 23.2 / 15.9 / 16.3 | 15.8 / 33.1 / 6.5 | 15 / 0 / 5 | 0 -> 0 | 51.5 / 50.3 / 39.7 |
| Fiber SB-JEPA v1 | 32.3 / 37.3 / 1.7 | 8.1 / 18.6 / 2.3 | 15.1 / 34.0 / 23.7 | 0 / 5 / 0 | 0 -> 0 | 32.3 / 37.3 / 1.7 |
| Bundle Frozen/CEM | 73.7 / 73.4 / 73.1 | 17.5 / 24.3 / 7.7 | 1.9 / 1.5 / 0.0 | 0 / 0 / 0 | 0 -> 0 | 73.7 / 73.4 / 73.1 |
| Bundle Bellman+Adapt | 73.7 / 73.4 / 73.1 | 17.5 / 24.3 / 7.7 | 1.9 / 1.5 / 0.0 | 0 / 0 / 0 | 0 -> 0 | 73.7 / 73.3 / 73.2 |

## Observations

- **Representation: much better.**
  - The bundle's PosR2 is now 73.4 ± 0.3; seed 2 is fixed (27.6 -> 73.1).
  - ColdR2 is positive for every arm. The bundle (16.5) is about level with GRU-JEPA (18.4).
  - LightR2 is 1.1% for the bundle, against 18-24% for the others.
- **Planning: still 0% for both bundle arms on every seed, while the oracle gets 100%.**
  - The task is solvable, and the bundle decodes position at 73% R2. So the failure is now in the planner or goal matching, not in the representation.
  - BrickedT1 and T2 are 0% for every learned arm on every seed, so adaptation still cannot be measured.
  - Visual GRU-JEPA's CEM gets 6.7% CrossNav; it is the only learned arm with any successes.
- **Bellman+Adapt is still identical to Frozen** on PosR2, IntR2, ColdR2, LightR2 and CrossNav for all seeds. It now makes 12.2 ± 5.9 edits per episode (v1: 0.6), and RetentionR2 moves by at most 0.1, so the edits do not damage retention. They also never change an outcome.
- **Suggested isolating test:** run the Oracle shortest-path policy on the bundle's probe-decoded position instead of the true position.
  - If that succeeds, the bundle's own planner (the Bellman potential and goal-photo matching) is the bottleneck.
  - If it fails, 73% R2 localization is not precise enough for this maze.
