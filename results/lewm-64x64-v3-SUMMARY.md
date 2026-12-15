# 64x64 showdown v3 (`--fiber-only`, code cca275a), 3 seeds

Mac Studio M5 Max, Python 3.15.3, mlx 0.32.5, Metal GPU.

- Tests: `pytest -q tests/test_stage1.py tests/test_sphere_and_jepa.py` on Metal GPU, **29/29 passed**.
- Command: `python -u experiments/lewm_64x64_showdown.py --env both --fiber-only --seed $s --out results/lewm-64x64-v3-s$s`.
- Wall clock: 188 s per seed. Logs: `logs/lewm-64x64-v3-s{0,1,2}.log`.
- No errors or NaNs.
- Random Policy baseline, identical to v2: Two-Room Plan% 45, PlanErr 1.12; Push-T Plan% 20.0 ± 5.0, PlanErr 0.193.
- Units: `LightR2` is a fraction (0-1) here, like `NuisR2`.

## 3-seed mean ± std
### Two-Room 64x64 (v3, fiber-only)

| Arm | PosR2 | PosErr | IntR2 | IntErr | RoomAcc | NuisR2 | LightR2 | Im@1 | Im@5 | Im@10 | Plan% | PlanErr | States | Time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fiber (no-sphere) | 6.4 ± 16.0 | 0.719 ± 0.055 | 15.8 ± 14.1 | 1.1 ± 0.1 | 71.8 ± 12.2 | 0.145 ± 0.252 | 0.139 ± 0.172 | 8.6 ± 12.5 | 8.8 ± 12.8 | 0.893 ± 16.113 | 41.7 ± 2.9 | 1.4 ± 0.2 | 0.000 ± 0.000 | 23.0 ± 0.2 |
| Fiber SB-JEPA | -3.0 ± 4.7 | 0.752 ± 0.027 | -2.1 ± 5.8 | 1.2 ± 0.0 | 58.6 ± 3.5 | 0.426 ± 0.027 | 0.195 ± 0.187 | -0.655 ± 3.885 | -0.274 ± 2.429 | -4.3 ± 2.1 | 51.7 ± 12.6 | 1.1 ± 0.2 | 63.7 ± 0.6 | 32.1 ± 0.1 |
| Causal Fiber SB-JEPA | 43.0 ± 41.8 | 0.487 ± 0.221 | 26.0 ± 17.7 | 0.955 ± 0.126 | 70.1 ± 8.7 | 0.000 ± 0.000 | 0.092 ± 0.083 | -31.7 ± 168.4 | -248.8 ± 495.0 | -414.7 ± 722.0 | 60.0 ± 26.5 | 0.969 ± 0.556 | 45.0 ± 7.5 | 35.5 ± 0.0 |

### Push-T 64x64 (v3, fiber-only)

| Arm | PushR2 | BlkPosR2 | BlkErr | BlkRotR2 | NuisR2 | Im@1 | Im@5 | Im@10 | BlkIm@10 | Plan% | PlanErr | States | Time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fiber (no-sphere) | 70.4 ± 11.4 | 70.6 ± 13.5 | 0.149 ± 0.042 | -8.0 ± 6.2 | 0.000 ± 0.000 | 4.2 ± 6.9 | 7.2 ± 6.5 | 7.8 ± 5.3 | 2.4 ± 6.8 | 21.7 ± 2.9 | 0.178 ± 0.020 | 0.000 ± 0.000 | 23.0 ± 0.1 |
| Fiber SB-JEPA | 77.1 ± 3.8 | 89.7 ± 3.7 | 0.088 ± 0.013 | -13.4 ± 3.7 | 0.000 ± 0.000 | 4.7 ± 5.2 | 7.7 ± 4.7 | 7.6 ± 2.3 | 1.3 ± 1.0 | 40.0 ± 13.2 | 0.159 ± 0.026 | 62.0 ± 1.7 | 32.1 ± 0.0 |
| Causal Fiber SB-JEPA | 23.2 ± 3.9 | 31.2 ± 4.4 | 0.241 ± 0.013 | -3.4 ± 1.8 | 0.000 ± 0.000 | -652.2 ± 1127.2 | -7260 ± 12554 | -15427 ± 26691 | -9011 ± 15585 | 25.0 ± 5.0 | 0.189 ± 0.026 | 6.3 ± 6.1 | 35.5 ± 0.0 |

## Per seed (seeds 0 / 1 / 2)

Two-Room:

| Arm | PosR2 | IntR2 | RoomAcc | LightR2 | NuisR2 | Im@1 | Im@10 | Plan% | States |
|---|---|---|---|---|---|---|---|---|---|
| Fiber no-sphere | 18.8 / -11.6 / 12.1 | 30.3 / 2.1 / 14.9 | 84.8 / 60.7 / 69.8 | 0.33 / 0.08 / 0.00 | 0 / 0.44 / 0 | 16.5 / -5.7 / 15.2 | 2.4 / -15.9 / 16.2 | 45 / 40 / 40 | -- |
| Fiber SB-JEPA | -6.7 / -4.7 / 2.3 | -3.3 / -7.2 / 4.3 | 54.5 / 61.2 / 59.9 | 0.37 / 0.00 / 0.21 | 0.43 / 0.45 / 0.40 | | | 40 / 50 / 65 | 64 / 64 / 63 |
| Causal Fiber SB | **68.8 / -5.2 / 65.6** | 41.7 / 6.8 / 29.6 | 77.3 / 72.5 / 60.5 | 0.06 / 0.03 / 0.19 | 0 / 0 / 0 | 65.7 / -226 / 65.4 | -16.7 / -1248 / 20.8 | **80 / 30 / 70** | 52 / 37 / 46 |

Push-T:

| Arm | PushR2 | BlkPosR2 | Im@10 | Plan% | States |
|---|---|---|---|---|---|
| Fiber no-sphere | 83.3 / 61.7 / 66.1 | 86.1 / 63.3 / 62.3 | 10.2 / 11.6 / 1.8 | 25 / 20 / 20 | -- |
| Fiber SB-JEPA | 75.9 / 81.3 / 74.0 | 85.5 / 92.4 / 91.2 | 7.7 / 9.8 / 5.2 | 55 / 30 / 35 | 64 / 61 / 61 |
| Causal Fiber SB | 27.3 / 22.6 / 19.7 | 35.3 / 31.8 / 26.6 | -46246 / 2.6 / -36.1 | 30 / 20 / 25 | **5 / 13 / 1** |

Causal Fiber SB on Push-T ends training with entropy H = 1.31 / 1.20 / 0.41.

## Answers

**1. Did `sg_dyn` un-collapse Fiber (no-sphere)?**
- **Push-T: yes, on all 3 seeds.** PushR2 70.4 ± 11.4 and BlkPosR2 70.6 ± 13.5, up from about -2 in v2. Final PMI is 2.8-3.7 bits (v2: 0.01-0.9).
- **Two-Room: only partly.** Final PMI is 0.55-1.07 bits. Seeds 0 and 2 learn some position (PosR2 18.8 and 12.1, RoomAcc 85 and 70). Seed 1 does not (PosR2 -11.6, NuisR2 0.44).
- **So there is now a real Push-T ablation.** The sphere helps on Push-T:
  - BlkPosR2 89.7 ± 3.7 vs 70.6 ± 13.5
  - PushR2 77.1 vs 70.4
  - Plan% 40.0 vs 21.7 (random 20)
  - The sphere arm also has lower variance.
- **On Two-Room the comparison runs the other way.** The no-sphere arm beats the sphere arm (PosR2 6.4 vs -3.0, RoomAcc 71.8 vs 58.6), but both are weak.

**2. Did Causal Fiber SB-JEPA kill LightR2 and recover Two-Room?**

LightR2 dropped and NuisR2 went to zero, but Two-Room is only recovered on 2 of 3 seeds, and Push-T broke.

- **Light and nuisance leakage are mostly fixed.** LightR2 is 0.092 ± 0.083 vs 0.195 for Fiber SB-JEPA, about 2x lower here rather than 14x. NuisR2 is 0.000 on all 3 seeds (vs 0.43).
- **Two-Room recovered on seeds 0 and 2 only.**
  - Seed 0: PosR2 68.8, Plan% 80. Seed 2: PosR2 65.6, Plan% 70. On those seeds it beats every arm measured so far, including v2 Pixel-Recon (PosR2 43.0, Plan% 65).
  - Seed 1 failed: PosR2 -5.2, Plan% 30 (below random 45), Im@10 -1248.
  - Mean PosR2 is 43.0 ± 41.8, the same as Pixel-Recon (43.0 ± 5.1), but with eight times the spread.
  - For reference, v2 LeWM and TC-LeWM reached 13.1 and 12.9.
- **Imagination is unstable.** Im@1 is good on seeds 0 and 2 (about 65). Im@10 is -16.7 / -1248 / 20.8. The divergence seen in v1 is back on seed 1.
- **Push-T regressed badly.**
  - PushR2 23.2 vs 77.1 for Fiber SB-JEPA; BlkPosR2 31.2 vs 89.7.
  - Plan% 25 is at random.
  - The sphere collapsed to 1-13 active states, and Im@10 diverged on seed 0 (-46,246).
  - The IDM / action-CMI encoder signal works where the agent's own motion is the main thing to learn (Two-Room). It loses the block, which moves only on contact. The passive PMI path that previously learned the block no longer trains the encoder.

**Net:** the causal decoupling addresses the right failure on Two-Room (lighting and nuisance), and when it works it gives the best Two-Room numbers so far. But it is 2/3 seeds, it costs the Push-T result, and it brings back sphere collapse and imagination divergence. Untested option: keep the passive PMI gradient into the encoder at a reduced weight alongside the IDM, rather than cutting it entirely.
