# AdaptiveBundleSBJEPA 3-in-1 stress test v3 (code 697dc2b), 3 seeds

- Tests: `pytest -q tests/test_stage1.py tests/test_sphere_and_jepa.py`, **30/30 passed** on the Metal GPU.
- Command: `python -u experiments/adaptive_bundle_stress_test.py --seed $s --out results/adaptive-bundle-v3-s$s`.
- Wall clock: 61 s per seed. Logs: `logs/adaptive-bundle-v3-s{0,1,2}.log`. No errors or NaNs.
- Environment: 16x16 Two-Doorway. `LightR2` is in percent.

## 3-seed mean ± std
| Arm | PosR2 | IntR2 | ColdR2 | LightR2 | CrossNav% | BrickedT1% | BrickedT2% | AdaptEdits | RetentionR2 | Time |
|---|---|---|---|---|---|---|---|---|---|---|
| Random Policy | -- | -- | -- | -- | 0 | 0 | 0 | -- | -- | -- |
| Oracle Shortest-Path | -- | -- | -- | -- | 100 | 100 | 100 | -- | -- | -- |
| Visual GRU-JEPA | 47.2 ± 6.5 | 15.3 ± 2.1 | 18.4 ± 4.1 | 18.5 ± 13.5 | 6.7 ± 7.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | -- | 47.2 ± 6.5 | 3.3 ± 0.0 |
| Fiber SB-JEPA (v1) | 23.8 ± 19.3 | -11.0 ± 10.5 | 9.7 ± 8.2 | 24.3 ± 9.5 | 1.7 ± 2.9 | 0.0 ± 0.0 | 0.0 ± 0.0 | -- | 23.8 ± 19.3 | 16.0 ± 0.1 |
| Bundle (Frozen/CEM) | 73.4 ± 0.3 | 11.1 ± 5.8 | 16.5 ± 8.3 | 1.1 ± 1.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | -- | 73.4 ± 0.3 | 29.0 ± 0.1 |
| Bundle (Bellman+Adapt) | 73.4 ± 0.3 | 11.1 ± 5.8 | 16.5 ± 8.3 | 1.1 ± 1.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 14.3 ± 5.5 | 73.1 ± 0.3 | 29.0 ± 0.1 |

## Per seed (seeds 0 / 1 / 2)

| Arm | PosR2 | CrossNav% | BrickedT1% -> T2% | AdaptEdits | RetentionR2 |
|---|---|---|---|---|---|
| Visual GRU-JEPA | 51.5 / 50.3 / 39.7 | 15 / 0 / 5 | 0 -> 0 | -- | 51.5 / 50.3 / 39.7 |
| Fiber SB-JEPA v1 | 32.3 / 37.3 / 1.7 | 0 / 5 / 0 | 0 -> 0 | -- | 32.3 / 37.3 / 1.7 |
| Bundle Frozen/CEM | 73.7 / 73.4 / 73.1 | 0 / 0 / 0 | 0 -> 0 | -- | 73.7 / 73.4 / 73.1 |
| Bundle Bellman+Adapt | 73.7 / 73.4 / 73.1 | **0 / 0 / 0** | **0 -> 0** | 13.0 / 20.3 / 9.6 | 72.9 / 73.5 / 73.0 |

## Observations

**The 0% wall is not broken.**
- CrossNav, BrickedT1 and BrickedT2 are 0% for both bundle arms on every seed. Random is 0% and Oracle 100%.
- Every non-adaptation number matches v2 to the digit: PosR2, IntR2, ColdR2, LightR2 and CrossNav, for every arm and seed. The GRU-JEPA and Fiber v1 rows are fully identical to v2.
- So the new Bellman Q-planner (`plan_bellman_action`, called at line 363 of the stress test) yields the same 0% outcome as the v2 planner and as Frozen/CEM.

**What changed:**
- AdaptEdits went from 12.2 to 14.3 per episode.
- RetentionR2 for Bellman+Adapt moves by -0.8 / +0.1 / -0.1 against Frozen. That is a small loss on seed 0, so "zero forgetting" holds only approximately.

**Representation is unchanged:** PosR2 73.4, LightR2 1.1%, ColdR2 16.5.

**Suggested next step, still untested:** the decoded-position oracle test from the v2 summary. Run the shortest-path oracle on the bundle's probe-decoded position. Since three different planners all score exactly 0%, it is also worth logging one Bellman episode step by step (belief argmax, chosen action, true position, V_global at the agent's state) to see whether the agent moves at all or oscillates.
