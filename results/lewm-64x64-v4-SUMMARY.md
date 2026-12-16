# 64x64 showdown v4 (`--fiber-only`, code c084e30): Soft Causal Fiber SB-JEPA (alpha=0.15), 3 seeds

Mac Studio M5 Max, Python 3.15.3, mlx 0.32.5, Metal GPU.

- Tests: `pytest -q tests/test_stage1.py tests/test_sphere_and_jepa.py`, **29/29 passed** on the Metal GPU.
- Wall clock: 188 s per seed. Logs: `logs/lewm-64x64-v4-s{0,1,2}.log`. No errors or NaNs.
- Random Policy: Two-Room Plan% 45, PlanErr 1.12; Push-T Plan% 20.0 ± 5.0, PlanErr 0.193.
- The Fiber (no-sphere) and Fiber SB-JEPA rows are bit-identical to v3. Only the Causal arm changed.

## 3-seed mean ± std
### Two-Room 64x64 (v4)

| Arm | PosR2 | PosErr | IntR2 | IntErr | RoomAcc | NuisR2 | LightR2 | Im@1 | Im@5 | Im@10 | Plan% | PlanErr | States | Time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fiber (no-sphere) | 6.4 ± 16.0 | 0.719 ± 0.055 | 15.8 ± 14.1 | 1.1 ± 0.1 | 71.8 ± 12.2 | 0.145 ± 0.252 | 0.139 ± 0.172 | 8.6 ± 12.5 | 8.8 ± 12.8 | 0.893 ± 16.113 | 41.7 ± 2.9 | 1.4 ± 0.2 | 0.000 ± 0.000 | 22.9 ± 0.1 |
| Fiber SB-JEPA | -3.0 ± 4.7 | 0.752 ± 0.027 | -2.1 ± 5.8 | 1.2 ± 0.0 | 58.6 ± 3.5 | 0.426 ± 0.027 | 0.195 ± 0.187 | -0.655 ± 3.885 | -0.274 ± 2.429 | -4.3 ± 2.1 | 51.7 ± 12.6 | 1.1 ± 0.2 | 63.7 ± 0.6 | 32.1 ± 0.1 |
| Causal Fiber SB-JEPA | 44.0 ± 24.8 | 0.464 ± 0.151 | 18.5 ± 14.9 | 1.0 ± 0.1 | 68.9 ± 4.0 | 0.000 ± 0.000 | 0.066 ± 0.043 | -25.1 ± 132.9 | -956.2 ± 1381.9 | -3592 ± 5078 | 65.0 ± 30.4 | 0.950 ± 0.648 | 55.7 ± 7.0 | 35.5 ± 0.2 |

### Push-T 64x64 (v4)

| Arm | PushR2 | BlkPosR2 | BlkErr | BlkRotR2 | NuisR2 | Im@1 | Im@5 | Im@10 | BlkIm@10 | Plan% | PlanErr | States | Time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fiber (no-sphere) | 70.4 ± 11.4 | 70.6 ± 13.5 | 0.149 ± 0.042 | -8.0 ± 6.2 | 0.000 ± 0.000 | 4.2 ± 6.9 | 7.2 ± 6.5 | 7.8 ± 5.3 | 2.4 ± 6.8 | 21.7 ± 2.9 | 0.178 ± 0.020 | 0.000 ± 0.000 | 23.1 ± 0.2 |
| Fiber SB-JEPA | 77.1 ± 3.8 | 89.7 ± 3.7 | 0.088 ± 0.013 | -13.4 ± 3.7 | 0.000 ± 0.000 | 4.7 ± 5.2 | 7.7 ± 4.7 | 7.6 ± 2.3 | 1.3 ± 1.0 | 40.0 ± 13.2 | 0.159 ± 0.026 | 62.0 ± 1.7 | 32.1 ± 0.2 |
| Causal Fiber SB-JEPA | 22.9 ± 13.7 | 25.9 ± 11.6 | 0.249 ± 0.018 | -4.0 ± 2.9 | 0.000 ± 0.000 | 0.254 ± 0.934 | -103.1 ± 178.0 | -608.8 ± 1052.1 | -407.2 ± 699.4 | 16.7 ± 2.9 | 0.198 ± 0.021 | 45.3 ± 11.6 | 35.5 ± 0.1 |

## Per seed, Causal Fiber SB-JEPA (seeds 0 / 1 / 2)

`sph_pmi` and `ent_w` are the final training-log values.

| Env | sph_pmi | ent_w | PosR2 / PushR2 | IntR2 / BlkPosR2 | RoomAcc | LightR2 | Im@1 | Im@10 | Plan% (random) | States |
|---|---|---|---|---|---|---|---|---|---|---|
| Two-Room | 2.69 / **0.79** / 2.11 | 0.015 / **0** / 0.015 | 55.9 / **15.4** / 60.6 | 17.1 / 4.4 / 34.1 | 64.4 / 70.2 / 72.1 | 0.09 / 0.02 / 0.09 | 58.2 / -178 / 44.8 | -57 / -9411 / -1307 | 85 / **30** / 80 (45) | 55 / 63 / 49 |
| Push-T | **0.00 / 0.06 / 0.00** | 0 / 0 / 0 | 17.2 / 38.5 / 13.0 | 23.5 / 38.5 / 15.7 | -- | -- | -0.1 / 1.3 / -0.5 | -1824 / -0.4 / -2.4 | 15 / 20 / 15 (20 / 25 / 15) | 56 / 47 / 33 |

## Answers

**Does one unified Soft Causal Fiber SB-JEPA win both environments? No.**

**Two-Room (2/3 seeds, not 3/3).**
- Seeds 0 and 2 are strong: PosR2 55.9 and 60.6, Plan% 85 and 80, against v2 Pixel-Recon at 43.0 and 65.
- Seed 1 fails again: PosR2 15.4 and Plan% 30, below random (45).
- The mean PosR2 is 44.0 ± 24.8, level with v2 Pixel-Recon (43.0 ± 5.1) and well above v2 LeWM (13.1) and TC-LeWM (12.9).
- NuisR2 is 0.000 and LightR2 0.066, both the lowest of any arm, against LeWM's v2 NuisR2 of 0.796.
- RoomAcc is 68.9, below v2 Pixel-Recon (79.8) and the v3/v4 no-sphere arm (71.8).
- Compared with v3 (hard causal): mean PosR2 is the same (44 vs 43) and the variance is smaller. Seed 0 is down 68.8 to 55.9, seed 1 up -5.2 to 15.4, and seed 2 down 65.6 to 60.6.
- Imagination beyond k=1 still diverges on every seed (Im@10 from -57 to -9411).

**Push-T: still broken.**
- BlkPosR2 25.9 ± 11.6 against Fiber SB-JEPA's 89.7. PushR2 22.9 against 77.1.
- Plan% 16.7, at or below random on every seed.
- The 1-state collapse is gone (33-56 active states), and the -46k Im@10 is gone, but seed 0 still reaches Im@10 -1824.
- **The sphere learns nothing on Push-T.** Final sph_pmi is 0.00 / 0.06 / 0.00, so the entropy gate (>= 1.5) never opens (ent_w = 0 throughout). The high state count comes from a near-uniform belief, not learned structure.
- The 15% passive gradient into the encoder is not enough to recover the contact-driven block. Fully passive Fiber SB-JEPA still gets 89.7.

**Final sph_pmi separates successful from failed runs across all 6 runs.**
- Runs with sph_pmi >= 2.1 work (Two-Room seeds 0 and 2).
- Runs with sph_pmi <= 0.79 fail (Two-Room seed 1 and every Push-T run).
- The sphere's predictive information at the end of training is a free success indicator, and the failures are cases where the causal encoder gives the sphere nothing predictable to model.
