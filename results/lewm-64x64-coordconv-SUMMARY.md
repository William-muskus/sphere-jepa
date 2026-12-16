# Rocket A: 64x64 CoordConv + self-regulating Causal Fiber sweep (code 8e724c1), 3 seeds

- Command: `python -u experiments/lewm_64x64_showdown.py --env both --coord-conv --skip-recon --seed $s --out results/lewm-64x64-coordconv-s$s`.
- Wall clock: 268 s per seed. Logs: `logs/lewm-64x64-coordconv-s{0,1,2}.log`. No errors or NaNs.
- Random Policy: Two-Room Plan% 45, PlanErr 1.12; Push-T Plan% 20.0 ± 5.0, PlanErr 0.193.
- All arms use CoordConv here, so the LeWM, TC-LeWM and Fiber rows are new runs, not copies of v2/v3.

## Two-Room 64x64, 3-seed mean ± std

| Arm | PosR2 | PosErr | IntR2 | IntErr | RoomAcc | NuisR2 | LightR2 | Im@1 | Im@5 | Im@10 | Plan% | PlanErr | States | Time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LeWM (SIGReg) | 14.4 ± 5.5 | 0.627 ± 0.032 | 0.332 ± 5.199 | 1.2 ± 0.0 | 58.3 ± 7.5 | 0.710 ± 0.043 | 0.166 ± 0.101 | 14.3 ± 3.0 | 7.1 ± 2.4 | 3.4 ± 6.1 | 56.7 ± 7.6 | 0.944 ± 0.063 | 0.000 ± 0.000 | 17.0 ± 0.0 |
| TC-LeWM (TC-SIGReg) | 13.6 ± 2.2 | 0.616 ± 0.029 | 0.842 ± 1.676 | 1.1 ± 0.0 | 58.1 ± 2.8 | 0.000 ± 0.000 | 0.095 ± 0.035 | -18.4 ± 25.1 | -99.6 ± 76.7 | -243.5 ± 197.8 | 51.7 ± 5.8 | 1.1 ± 0.2 | 0.000 ± 0.000 | 17.3 ± 0.0 |
| Fiber (no-sphere) | 9.0 ± 10.2 | 0.712 ± 0.033 | 26.6 ± 8.6 | 0.977 ± 0.074 | 76.8 ± 9.0 | 0.000 ± 0.000 | 0.296 ± 0.121 | 13.3 ± 5.3 | 12.5 ± 7.6 | 5.8 ± 14.4 | 35.0 ± 5.0 | 1.4 ± 0.3 | 0.000 ± 0.000 | 24.2 ± 0.1 |
| Fiber SB-JEPA | 7.2 ± 11.1 | 0.668 ± 0.100 | 0.785 ± 8.425 | 1.1 ± 0.1 | 62.7 ± 6.3 | 0.267 ± 0.140 | 0.324 ± 0.205 | 9.5 ± 7.4 | 7.7 ± 3.2 | 2.7 ± 0.5 | 50.0 ± 10.0 | 1.3 ± 0.2 | 64.0 ± 0.0 | 33.1 ± 0.1 |
| Causal Fiber SB-JEPA | 59.3 ± 26.1 | 0.382 ± 0.165 | 33.3 ± 29.2 | 0.878 ± 0.257 | 74.8 ± 12.3 | 0.014 ± 0.024 | 0.151 ± 0.227 | 55.4 ± 21.6 | 21.2 ± 25.6 | -30.9 ± 57.9 | 60.0 ± 21.8 | 1.1 ± 0.4 | 60.7 ± 1.2 | 36.7 ± 0.1 |

## Push-T 64x64, 3-seed mean ± std

| Arm | PushR2 | BlkPosR2 | BlkErr | BlkRotR2 | NuisR2 | Im@1 | Im@5 | Im@10 | BlkIm@10 | Plan% | PlanErr | States | Time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LeWM (SIGReg) | 93.2 ± 1.7 | 81.8 ± 0.9 | 0.113 ± 0.003 | -9.9 ± 5.6 | 0.000 ± 0.000 | 3.7 ± 7.3 | -10.9 ± 33.3 | -27.3 ± 56.7 | -37.2 ± 59.5 | 36.7 ± 5.8 | 0.166 ± 0.025 | 0.000 ± 0.000 | 17.0 ± 0.0 |
| TC-LeWM (TC-SIGReg) | 40.2 ± 1.9 | 34.5 ± 1.5 | 0.234 ± 0.004 | -6.5 ± 4.0 | 0.000 ± 0.000 | -58.3 ± 79.8 | -155.3 ± 219.7 | -234.0 ± 346.3 | -230.3 ± 336.3 | 23.3 ± 5.8 | 0.197 ± 0.022 | 0.000 ± 0.000 | 17.4 ± 0.1 |
| Fiber (no-sphere) | 66.6 ± 12.0 | 70.9 ± 16.9 | 0.145 ± 0.049 | -13.0 ± 13.7 | 0.000 ± 0.000 | -4.5 ± 17.0 | -38.7 ± 77.2 | -79.1 ± 98.6 | -83.8 ± 94.9 | 35.0 ± 15.0 | 0.175 ± 0.018 | 0.000 ± 0.000 | 24.5 ± 0.0 |
| Fiber SB-JEPA | 78.1 ± 6.2 | 88.9 ± 2.9 | 0.093 ± 0.010 | -11.2 ± 7.0 | 0.000 ± 0.000 | 5.0 ± 4.3 | 7.7 ± 0.5 | 7.4 ± 3.2 | 0.728 ± 2.636 | 41.7 ± 5.8 | 0.167 ± 0.007 | 61.0 ± 3.6 | 33.2 ± 0.0 |
| Causal Fiber SB-JEPA | 52.7 ± 25.3 | 58.4 ± 31.7 | 0.169 ± 0.093 | -4.8 ± 2.4 | 0.000 ± 0.000 | -5.8 ± 19.7 | -45.4 ± 87.6 | -46.3 ± 85.7 | -44.1 ± 75.0 | 23.3 ± 7.6 | 0.187 ± 0.045 | 51.7 ± 4.7 | 36.8 ± 0.1 |

## Causal Fiber SB-JEPA per seed (seeds 0 / 1 / 2)

`a_p` and `sph_pmi` are the training-log values at steps 375 -> 750 -> 1125 -> 1500.

| Env | a_p trajectory | sph_pmi trajectory | PosR2 / BlkPosR2 | Plan% (random) |
|---|---|---|---|---|
| Two-Room | s0: 0.67 -> 0.58 -> 0.57 -> 0.46 | s0: 0.00 -> 0.70 -> 1.44 -> 1.78 | **29.7** / 69.3 / 79.0 | 35 / 75 / 70 (45) |
| | s1: 0.58 -> 0.31 -> 0.19 -> 0.17 | s1: 0.84 -> 2.11 -> 2.76 -> 2.97 | | |
| | s2: 0.47 -> 0.18 -> 0.17 -> 0.16 | s2: 1.30 -> 2.52 -> 3.17 -> 3.01 | | |
| Push-T | s0: 0.67 -> 0.67 -> 0.67 -> **0.67** | s0: 0.00 -> 0.00 -> 0.00 -> **0.02** | **36.8 / 43.6** / 94.8 | 25 / 15 / 30 (20 / 25 / 15) |
| | s1: 0.68 -> 0.68 -> 0.67 -> **0.67** | s1: 0.00 -> 0.00 -> 0.01 -> **0.46** | | |
| | s2: 0.68 -> 0.68 -> 0.68 -> 0.22 | s2: 0.00 -> 0.00 -> 0.02 -> 2.14 | | |

## Answers

**Does one Causal Fiber model beat LeWM and TC-LeWM on both environments? Not across seeds: it does so on 1 of 3 seeds (seed 2).**

- **Two-Room: it wins on 2 of 3 seeds.**
  - Seeds 1 and 2: PosR2 69.3 and 79.0, Plan% 75 and 70. LeWM has PosR2 12.9 and 20.5, TC-LeWM 13.2 and 16.0.
  - Seed 0 is weaker: PosR2 29.7, still above both LeWMs, but Plan% 35 is below random (45).
  - Mean PosR2 is 59.3 ± 26.1 against 14.4 and 13.6, and IntR2 is 33.3 against about 0.
  - NuisR2 is 0.014, against LeWM's 0.710.
- **Push-T: it wins on 1 of 3 seeds.**
  - Seed 2: BlkPosR2 94.8 is the best of any arm on any seed in these runs. Plan% is 30, against LeWM's 30.
  - Seeds 0 and 1: BlkPosR2 36.8 and 43.6, with Plan% at or below random.
  - Mean BlkPosR2 is 58.4 ± 31.7, against LeWM 81.8 ± 0.9 and plain Fiber SB-JEPA 88.9 ± 2.9.
  - LeWM still dominates the pusher (PushR2 93.2 vs 52.7).
  - Plan%: LeWM 36.7, Causal 23.3, Fiber SB-JEPA 41.7.
- **On Push-T the plain (non-causal) Fiber SB-JEPA is still the stronger Fiber model.** It is the most stable: BlkPosR2 88.9 ± 2.9, and the only positive Im@10.

**How did `a_p` self-regulate?**
- `a_p` drops only after the IDM loss falls and the sphere starts predicting (sph_pmi above about 2).
- **Two-Room:** it fell to 0.16-0.17 on seeds 1 and 2, and those runs succeeded. On seed 0 it only reached 0.46 by the end (sph_pmi 1.78), and that run is the weak one.
- **Push-T:** it stayed at 0.67-0.68 for the entire run on seeds 0 and 1, with sph_pmi at about 0 until the end. On seed 2 it dropped to 0.22 only between steps 1125 and 1500 (IDM 2.02 -> 0.63, sph_pmi 0.02 -> 2.14), and that run became the best Push-T run.
- **So the mechanism works when it triggers, but on Push-T it triggers late or not at all within 1500 steps.** The final sph_pmi again separates success (>= 2.1) from failure (<= 1.78) on all 6 runs.
- Seed 2's late switch suggests a longer budget, or an earlier IDM curriculum, might rescue seeds 0 and 1. This has not been tested.

**Did CoordConv help the other arms?** Little or no change from v2/v3 without CoordConv:
- LeWM Two-Room PosR2: 14.4 vs 13.1.
- Fiber SB-JEPA Push-T BlkPosR2: 88.9 vs 89.7.
- Fiber SB-JEPA Two-Room: PosR2 7.2 vs -3.0, still near chance.
