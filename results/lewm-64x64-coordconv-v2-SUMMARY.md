# Rocket A v2: Causal Fiber SB-JEPA + `enc_bn` pre-sphere centering, CoordConv (code 3297318), 3 seeds

- Command: `experiments/lewm_64x64_showdown.py --env both --coord-conv --skip-recon --fiber-only --seed $s --out results/lewm-64x64-coordconv-v2-s$s`, 1500 steps.
- 196-197 s per seed. No errors or NaNs. Logs: `logs/lewm-64x64-coordconv-v2-s{0,1,2}.log`.
- `--fiber-only`: the LeWM and TC-LeWM rows below are the v1 CoordConv runs (f57e9e8, code 8e724c1), on the same seeds and budget.
  - Random Policy Plan% matches v1 on every seed (Two-Room 45, Push-T 20 / 25 / 15).
  - The Fiber (no-sphere) and Fiber SB-JEPA rows reproduce v1 exactly, so the data and the other arms are unchanged and the comparison is like for like.

## Two-Room 64x64, 3-seed mean ± std

| Arm | PosR2 | IntR2 | RoomAcc | NuisR2 | LightR2 | Im@1 | Im@5 | Im@10 | Plan% | PlanErr |
|---|---|---|---|---|---|---|---|---|---|---|
| Random Policy | | | 50 | | | | | | 45 | 1.12 |
| LeWM (v1 run) | 14.4 ± 5.5 | 0.3 ± 5.2 | 58.3 ± 7.5 | 0.710 ± 0.043 | 0.166 ± 0.101 | 14.3 ± 3.0 | 7.1 ± 2.4 | 3.4 ± 6.1 | 56.7 ± 7.6 | 0.944 ± 0.063 |
| TC-LeWM (v1 run) | 13.6 ± 2.2 | 0.8 ± 1.7 | 58.1 ± 2.8 | 0.000 ± 0.000 | 0.095 ± 0.035 | -18.4 ± 25.1 | -99.6 ± 76.7 | -243.5 ± 197.8 | 51.7 ± 5.8 | 1.1 ± 0.2 |
| Fiber (no-sphere) | 9.0 ± 10.2 | 26.6 ± 8.6 | 76.8 ± 9.0 | 0.000 ± 0.000 | 0.296 ± 0.121 | 13.3 ± 5.3 | 12.5 ± 7.6 | 5.8 ± 14.4 | 35.0 ± 5.0 | 1.37 ± 0.25 |
| Fiber SB-JEPA | 7.2 ± 11.1 | 0.8 ± 8.4 | 62.7 ± 6.3 | 0.267 ± 0.140 | 0.324 ± 0.205 | 9.5 ± 7.4 | 7.7 ± 3.2 | 2.7 ± 0.5 | 50.0 ± 10.0 | 1.27 ± 0.23 |
| Causal Fiber v1 (no enc_bn) | 59.3 ± 26.1 | 33.3 ± 29.2 | 74.8 ± 12.3 | 0.014 ± 0.024 | 0.151 ± 0.227 | 55.4 ± 21.6 | 21.2 ± 25.6 | -30.9 ± 57.9 | 60.0 ± 21.8 | 1.09 ± 0.41 |
| **Causal Fiber v2 (enc_bn)** | **59.3 ± 8.2** | 18.0 ± 11.0 | 63.3 ± 13.0 | **0.214 ± 0.120** | **0.452 ± 0.110** | 54.2 ± 9.8 | 34.6 ± 9.4 | 18.4 ± 7.5 | 65.0 ± 8.7 | 0.917 ± 0.17 |

## Push-T 64x64, 3-seed mean ± std

| Arm | PushR2 | BlkPosR2 | BlkRotR2 | Im@1 | Im@10 | BlkIm@10 | Plan% | PlanErr |
|---|---|---|---|---|---|---|---|---|
| Random Policy | | | | | | | 20.0 ± 5.0 | 0.193 |
| LeWM (v1 run) | 93.2 ± 1.7 | **81.8 ± 0.9** | -9.9 ± 5.6 | 3.7 ± 7.3 | -27.3 ± 56.7 | -37.2 ± 59.5 | 36.7 ± 5.8 | 0.166 ± 0.025 |
| TC-LeWM (v1 run) | 40.2 ± 1.9 | 34.5 ± 1.5 | -6.5 ± 4.0 | -58.3 ± 79.8 | -234.0 ± 346.3 | -230.3 ± 336.3 | 23.3 ± 5.8 | 0.197 ± 0.022 |
| Fiber (no-sphere) | 66.6 ± 12.0 | 70.9 ± 16.9 | -13.0 ± 13.7 | -4.5 ± 17.0 | -79.1 ± 98.6 | -83.8 ± 94.9 | 35.0 ± 15.0 | 0.175 ± 0.018 |
| Fiber SB-JEPA | 78.1 ± 6.2 | **88.9 ± 2.9** | -11.2 ± 7.0 | 5.0 ± 4.3 | 7.4 ± 3.2 | 0.7 ± 2.6 | 41.7 ± 5.8 | 0.167 ± 0.007 |
| Causal Fiber v1 (no enc_bn) | 52.7 ± 25.3 | 58.4 ± 31.7 | -4.8 ± 2.4 | -5.8 ± 19.7 | -46.3 ± 85.7 | -44.1 ± 75.0 | 23.3 ± 7.6 | 0.187 ± 0.045 |
| **Causal Fiber v2 (enc_bn)** | **97.3 ± 0.7** | 72.4 ± 2.7 | -9.4 ± 5.8 | 7.0 ± 3.4 | 0.2 ± 9.2 | -7.4 ± 9.8 | 36.7 ± 2.9 | 0.169 ± 0.018 |

## Causal Fiber v2 per seed (seeds 0 / 1 / 2), against the v1 LeWM and TC-LeWM runs

| Metric | Causal v2 | Causal v1 | LeWM | TC-LeWM |
|---|---|---|---|---|
| Two-Room PosR2 | 64.9 / 49.9 / 63.0 | 29.7 / 69.3 / 79.0 | 9.7 / 12.9 / 20.5 | 11.6 / 13.2 / 16.0 |
| Two-Room NuisR2 | 0.072 / 0.304 / 0.267 | 0.042 / 0.000 / 0.000 | 0.750 / 0.715 / 0.665 | 0 / 0 / 0 |
| Two-Room LightR2 | 0.342 / 0.461 / 0.554 | 0.412 / 0.007 / 0.033 | 0.057 / 0.184 / 0.258 | 0.087 / 0.064 / 0.134 |
| Two-Room Plan% (random 45) | 70 / 70 / 55 | 35 / 75 / 70 | 50 / 55 / 65 | 55 / 55 / 45 |
| Push-T PushR2 | 97.6 / 96.5 / 97.7 | 38.2 / 37.9 / 81.9 | 91.5 / 93.3 / 94.8 | 38.2 / 40.5 / 42.0 |
| Push-T BlkPosR2 | 72.9 / 74.8 / 69.5 | 36.8 / 43.6 / 94.8 | 82.1 / 82.5 / 80.7 | 32.8 / 35.4 / 35.3 |
| Push-T Plan% (random 20 / 25 / 15) | 35 / 35 / 40 | 25 / 15 / 30 | 40 / 40 / 30 | 30 / 20 / 20 |

## Training trajectories (steps 375 -> 750 -> 1125 -> 1500)

| Env | Seed | sph_pmi | a_p | idm |
|---|---|---|---|---|
| Two-Room | 0 | 2.43 -> 3.10 -> 3.26 -> 3.37 | 0.30 -> 0.21 -> 0.19 -> 0.18 | 1.00 -> 0.39 -> 0.50 -> 0.40 |
| | 1 | 2.40 -> 3.07 -> 3.09 -> 3.09 | 0.46 -> 0.22 -> 0.19 -> 0.18 | 1.10 -> 0.52 -> 0.42 -> 0.47 |
| | 2 | 2.44 -> 2.84 -> 3.19 -> 2.95 | 0.45 -> 0.23 -> 0.20 -> 0.18 | 1.10 -> 0.59 -> 0.49 -> 0.44 |
| Push-T | 0 | 3.18 -> 3.65 -> 3.64 -> 3.97 | 0.16 throughout | 0.25 -> 0.15 -> 0.19 -> 0.12 |
| | 1 | 3.34 -> 3.65 -> 3.54 -> 3.78 | 0.16 throughout | 0.19 -> 0.19 -> 0.18 -> 0.13 |
| | 2 | 3.47 -> 3.71 -> 3.83 -> 3.73 | 0.16 throughout | 0.18 -> 0.19 -> 0.14 -> 0.10 |

## Answers

- **Does Push-T ignite on seeds 0 and 1? Yes, on all 3 seeds, and immediately.**
  - sph_pmi is already 3.2-3.5 at step 375 (v1: 0.00 on seeds 0 and 1) and ends at 3.7-4.0.
  - a_p is at its 0.16 floor by step 375 on every seed (v1: stuck at 0.67).
  - All 6 runs (both envs) end with sph_pmi at or above 2.95.
- **Push-T outcome: the ignition fixed the variance, but did not reach the block quality of the best v1 run.**
  - PushR2 is 97.3 ± 0.7, the best of any arm and above LeWM's 93.2 on every seed.
  - BlkPosR2 is 72.4 ± 2.7. That is up from 58.4 ± 31.7 and much more stable, but below LeWM (81.8, lower on every seed) and plain Fiber SB-JEPA (88.9). It is also below v1 seed 2's 94.8.
  - Plan% is 36.7 ± 2.9, equal to LeWM's mean and above random on every seed.
- **Two-Room: PosR2 is preserved, but nuisance invariance regressed.**
  - PosR2 is 59.3 ± 8.2: the same mean as v1 with a third of the std. It is above LeWM and TC-LeWM on every seed.
  - Plan% is 65.0 ± 8.7, above random on every seed. v1 seed 0 was below random.
  - Im@10 turned positive (18.4 vs -30.9).
  - IntR2 fell from 33.3 to 18.0.
  - **NuisR2 and LightR2 are not near zero any more.**
    - NuisR2 is 0.214 ± 0.120 (v1 0.014; TC-LeWM 0.000), though still below LeWM's 0.710.
    - LightR2 is 0.452 ± 0.110 (v1 0.151). That is the highest of any arm, above LeWM (0.166) and TC-LeWM (0.095).
    - The enc_bn centering appears to let lighting and distractor information into the sphere.
- **Does one Causal Fiber model now beat LeWM and TC-LeWM on both envs?**
  - On the headline position metrics (Two-Room PosR2, Push-T PushR2): **yes, on all 3 seeds.**
  - On the Push-T block (BlkPosR2), the object being manipulated: **no, LeWM wins on all 3 seeds** (72.9 / 74.8 / 69.5 vs 82.1 / 82.5 / 80.7).
  - Plan%: it beats LeWM on Two-Room on 2 of 3 seeds and on Push-T only on seed 2. The Push-T means are tied at 36.7.
  - It beats TC-LeWM everywhere except Two-Room nuisance and lighting.
