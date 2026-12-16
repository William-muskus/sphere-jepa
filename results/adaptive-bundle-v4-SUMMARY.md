# AdaptiveBundleSBJEPA stress test v4 + planner X-ray v2 (code ff4fa49, balanced TwoDoorway data)

Mac Studio M5 Max, Metal GPU.
- X-ray: `python -u scripts/xray_bundle_planner.py --seed 0`, 30.5 s, output in `logs/xray-bundle-v2-s0.log`.
- Stress test: `python -u experiments/adaptive_bundle_stress_test.py --seed $s --out results/adaptive-bundle-v4-s$s`, 61 s per seed.
- No errors or NaNs.

## X-ray v2 (seed 0) vs X-ray v1 (924e4a6)

| | v1 | v2 |
|---|---|---|
| x R2, b / z_bar / joint | -0.1 / -1.6 / -1.6 | 10.3 / 20.2 / 22.7 |
| y R2, joint | 83.9 | 74.9 |
| Joint PosR2 | 55.0 | 41.3 |
| sph_pmi at end | 2.55 | 1.42 (below the 1.5 entropy gate) |
| Active states, Left / Mid / Right | 11 / 10 / 14 | 6 / **28** / 10 |
| T(East) centroid shift | (-0.048, +0.106) | (+0.130, -0.018) |
| T(West) centroid shift | (-0.036, -0.022) | (-0.126, -0.101) |
| Goal centroid err | 1.85 | 1.18 |
| Corr(log V, -dist) | -0.132 | +0.495 |
| Decoded-pos Oracle | 30% | 30% |
| Bellman trace reaches goal | no (N/S 2-cycle at x=1.44) | **no** |

- **Bellman trace:** the goal at (3.5, 3.2) maps to state 58, centred at (2.35, 2.96). The agent enters state 58 by t=4 (p=0.97, V≈0.99) and then pushes into the top wall at (1.78, 3.78) until the episode ends. Its decoded x drifts from 2.53 to 2.70 while its true position does not move. Belief and value both say "arrived", 1.8 units from the goal.
- **Reconciliation:** the X-ray now trains the identical model to stress-test seed 0 (same final loss -0.656 and sph_pmi 1.42). Its joint PosR2 of 41.3 matches the stress test's 40.2. The old 55 vs 73.4 gap came from the X-ray's different defaults.

## Stress test v4, 3-seed mean ± std

`LightR2` is in percent.
| Arm | PosR2 | IntR2 | ColdR2 | LightR2 | CrossNav% | BrickedT1% | BrickedT2% | AdaptEdits | RetentionR2 | Time |
|---|---|---|---|---|---|---|---|---|---|---|
| Random Policy | -- | -- | -- | -- | 0 | 0 | 0 | -- | -- | -- |
| Oracle Shortest-Path | -- | -- | -- | -- | 100 | 100 | 100 | -- | -- | -- |
| Visual GRU-JEPA | 6.2 ± 6.7 | -1.5 ± 7.0 | 48.7 ± 6.5 | 28.4 ± 16.7 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | -- | 6.2 ± 6.7 | 3.4 ± 0.0 |
| Fiber SB-JEPA (v1) | -4.1 ± 15.6 | -8.2 ± 11.7 | 23.3 ± 23.5 | 23.4 ± 15.2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | -- | -4.1 ± 15.6 | 16.0 ± 0.1 |
| Bundle (Frozen/CEM) | 37.9 ± 4.6 | 28.1 ± 6.3 | 58.1 ± 3.2 | 23.5 ± 13.0 | 3.3 ± 5.8 | 0.0 ± 0.0 | 0.0 ± 0.0 | -- | 37.9 ± 4.6 | 28.9 ± 0.1 |
| Bundle (Bellman+Adapt) | 37.9 ± 4.6 | 28.1 ± 6.3 | 58.1 ± 3.2 | 23.5 ± 13.0 | 5.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 19.7 ± 4.6 | 37.1 ± 4.0 | 28.9 ± 0.1 |

AdaptEdits per seed: 14.6 / 23.6 / 20.9.

### Per seed (seeds 0 / 1 / 2)

| Arm | PosR2 | ColdR2 | LightR2 | CrossNav% | Bricked T1 -> T2 | RetentionR2 |
|---|---|---|---|---|---|---|
| Visual GRU-JEPA | 7.9 / -1.2 / 11.9 | 49.7 / 41.8 / 54.7 | 14.9 / 23.2 / 47.1 | 0 / 0 / 0 | 0 -> 0 | 7.9 / -1.2 / 11.9 |
| Fiber SB-JEPA v1 | -11.5 / 13.8 / -14.6 | 10.6 / 50.4 / 8.8 | 12.0 / 40.6 / 17.5 | 0 / 0 / 0 | 0 -> 0 | same as PosR2 |
| Bundle Frozen/CEM | 40.2 / 40.8 / 32.6 | 57.0 / 55.7 / 61.7 | 33.8 / 27.8 / 9.0 | 10 / 0 / 0 | 0 -> 0 | 40.2 / 40.8 / 32.6 |
| Bundle Bellman+Adapt | 40.2 / 40.8 / 32.6 | 57.0 / 55.7 / 61.7 | 33.8 / 27.8 / 9.0 | **5 / 5 / 5** | **0 -> 0** | 38.8 / 40.0 / 32.5 |

## Observations

- **CrossNav is no longer exactly 0.** Bellman+Adapt gets 1/20 on every seed (5%), and Frozen/CEM gets 2/20 on seed 0. That is still far from the Oracle's 100%, and within a task or two of Random (0%).
- **Bricked T1 and T2 are still 0%** for every learned arm, so adaptation is still not measurable.
- **The representation got worse on the new data.**
  - Bundle PosR2 fell from 73.4 to 37.9 and LightR2 rose from 1.1% to 23.5%.
  - GRU-JEPA fell from 47.2 to 6.2. Fiber v1 fell from 23.8 to -4.1.
  - The balanced data has a much wider x range, so PosR2 is not directly comparable to v3. But every arm lost localization in absolute terms, and the lighting leakage came back for the bundle.
  - ColdR2 rose for every arm (Bundle 16.5 -> 58.1), consistent with the wider spatial coverage at cold start.
- **The sphere is under-trained on this data.** Final sph_pmi is 1.42 / 1.78 / 1.35 (v3 seed 0: about 2.5). Two of three seeds end below the 1.5 entropy gate, and the X-ray shows states piling into the middle band.
- **Retention:** Bellman+Adapt loses up to 1.4 points against Frozen (seed 0: 38.8 vs 40.2).

## Suggested next step

The X-ray v2 failure is now "belief says arrived". The planner, transition directions and value gradient look right; the agent's belief collapses onto a goal-labelled state while it is 1.8 units away. Two measurements would separate the causes:
1. Goal state 58's posterior given the true goal photo, against its posterior along the stuck trajectory. This shows whether goal matching or the belief update is wrong.
2. Whether a longer training budget, or keeping the v3 data mix alongside the balanced one, brings sph_pmi back above about 2.5 and the PosR2 back up.
