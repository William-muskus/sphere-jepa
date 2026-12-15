# 64x64 RGB showdown v2 (code 749e0a1): Fiber SB-JEPA vs LeWM / TC-LeWM / Pixel-Recon GRU, 3 seeds

Mac Studio M5 Max, Python 3.15.3, mlx 0.32.5, Metal GPU.
`python -u experiments/lewm_64x64_showdown.py --env both --seed $s --out results/lewm-64x64-v2-s$s`, s = 0, 1, 2.
Logs: `logs/lewm-64x64-v2-s{0,1,2}.log`. The v1 results (`lewm-64x64-s*`, ce252c2) are untouched.

## Tests and timing

- `pytest -q tests/test_stage1.py tests/test_sphere_and_jepa.py` on Metal GPU: **25 passed, 1 failed**.
  - `test_lewm_sigreg_and_64x64_envs` fails at line 629: `FiberSBJEPA(align) collapse loss=0.0012512393295764923`, `assert < 1e-3`.
  - It passes on CPU (`mx.set_default_device(mx.cpu)`). This is a GPU float32 tolerance miss again; no code was changed.
- Wall clock per seed (both environments): 441.8 / 442.8 / 443.0 s.
- Per-arm time per environment: Pixel-Recon 133.5 s, LeWM 15.9 s, TC-LeWM 16.3 s, Fiber no-sphere 21 s, Fiber SB-JEPA 29.4 s.
- No errors or NaNs in the logs.
- Budget: 220 training episodes x 32 frames, 1500 steps, B=20, L=20.

## Did the four fixes do what they claimed?

| Claim | Result |
|---|---|
| LeWM non-collapsed (mse > 0, sigreg ~1-2) | **Yes.** Final mse 0.010-0.042 and sigreg 1.43-1.57 on all 6 runs. |
| TC-LeWM non-collapsed | **Yes**, mse 0.034-0.056, but sigreg is 2.30-2.94, above the 1-2 target. |
| Fiber arms have finite Im@1..10 | **Finite: yes.** The -60,000% divergence is gone; every value is within about ±20%. **Positive: only Fiber SB-JEPA on Push-T** (Im@1/5/10 = 7.4 / 8.8 / 6.0). On Two-Room, Fiber SB-JEPA's Im@k is negative (-2.5 / -4.5 / -10.0). |
| No 1-state sphere collapse | **Yes.** Fiber SB-JEPA uses 60-64 of 64 states on all 6 runs. |
| **Fiber (no-sphere) trains** | **No: it is collapsed on 6/6 runs.** Final PMI is 0.008-0.011 bits on 4 runs and 0.84-0.91 bits on 2. Every probe is at or below 0 (PosR2 -4.2, PushR2 -1.4, BlkPosR2 -2.0). In v1 the same arm reached PosR2 19.1 and BlkPosR2 48.1. The likely cause is the new align term (MSE(z_pred, sg(z_post)) = 0 at collapse), which no longer has a sphere-side PMI signal to push against. This has not been verified. |

## 3-seed mean ± std (sample std, n=3)

The Random Policy row is from `summary.json["random_policy"]`.

### two_room (v2)

| Arm | PosR2 | PosErr | IntR2 | IntErr | RoomAcc | NuisR2 | Im@1 | Im@5 | Im@10 | Plan% | PlanErr | States | Time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Random Policy | -- | -- | -- | -- | 50 (chance) | -- | -- | -- | -- | 45.0 ± 0.0 | 1.12 ± 0.04 | -- | -- |
| Pixel-Recon GRU | 43.0 ± 5.1 | 0.536 ± 0.042 | 34.2 ± 3.8 | 0.884 ± 0.064 | 79.8 ± 1.4 | 0.000 ± 0.000 | 44.3 ± 4.8 | 23.9 ± 6.9 | 2.5 ± 4.2 | 65.0 ± 5.0 | 0.901 ± 0.080 | 0.000 ± 0.000 | 133.5 ± 0.0 |
| LeWM (SIGReg) | 13.1 ± 5.8 | 0.627 ± 0.035 | 1.7 ± 3.3 | 1.1 ± 0.0 | 55.4 ± 2.5 | 0.796 ± 0.019 | 15.3 ± 2.9 | 3.3 ± 2.7 | -7.6 ± 10.7 | 55.0 ± 5.0 | 1.1 ± 0.2 | 0.000 ± 0.000 | 15.9 ± 0.0 |
| TC-LeWM (TC-SIGReg) | 12.9 ± 5.8 | 0.617 ± 0.039 | -0.606 ± 0.702 | 1.1 ± 0.0 | 62.3 ± 5.9 | 0.000 ± 0.000 | -4.8 ± 24.2 | -39.0 ± 57.4 | -84.1 ± 95.7 | 51.7 ± 11.5 | 1.1 ± 0.2 | 0.000 ± 0.000 | 16.3 ± 0.0 |
| Fiber (no-sphere) | -4.2 ± 3.9 | 0.742 ± 0.024 | -2.2 ± 3.2 | 1.2 ± 0.0 | 57.9 ± 5.3 | 0.013 ± 0.022 | -1.1 ± 0.8 | -1.8 ± 1.6 | -3.8 ± 2.9 | 38.3 ± 2.9 | 1.4 ± 0.2 | 0.000 ± 0.000 | 20.9 ± 0.0 |
| Fiber SB-JEPA | -2.9 ± 5.4 | 0.727 ± 0.048 | -5.5 ± 4.1 | 1.2 ± 0.0 | 50.2 ± 8.6 | 0.276 ± 0.240 | -2.5 ± 4.6 | -4.5 ± 3.1 | -10.0 ± 8.4 | 50.0 ± 5.0 | 1.3 ± 0.2 | 63.0 ± 1.7 | 29.3 ± 0.1 |

### pusht (v2)

| Arm | PushR2 | BlkPosR2 | BlkErr | BlkRotR2 | NuisR2 | Im@1 | Im@5 | Im@10 | BlkIm@10 | Plan% | PlanErr | States | Time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Random Policy | -- | -- | -- | -- | -- | -- | -- | -- | -- | 20.0 ± 5.0 | 0.193 ± 0.024 | -- | -- |
| Pixel-Recon GRU | 56.1 ± 9.2 | 57.7 ± 8.7 | 0.184 ± 0.018 | -4.7 ± 0.9 | 0.000 ± 0.000 | 2.4 ± 1.8 | -387.5 ± 467.5 | -547.5 ± 719.3 | -420.6 ± 600.4 | 18.3 ± 2.9 | 0.196 ± 0.005 | 0.000 ± 0.000 | 133.5 ± 0.1 |
| LeWM (SIGReg) | 95.2 ± 0.5 | 81.3 ± 2.3 | 0.114 ± 0.007 | -12.4 ± 5.4 | 0.000 ± 0.000 | 6.5 ± 4.7 | 3.8 ± 5.4 | -1.1 ± 8.9 | -10.0 ± 9.5 | 33.3 ± 10.4 | 0.182 ± 0.031 | 0.000 ± 0.000 | 15.9 ± 0.0 |
| TC-LeWM (TC-SIGReg) | 44.5 ± 3.6 | 33.1 ± 1.5 | 0.239 ± 0.005 | -6.2 ± 3.1 | 0.000 ± 0.000 | -90.1 ± 47.3 | -211.1 ± 113.9 | -296.9 ± 164.7 | -293.6 ± 161.1 | 18.3 ± 7.6 | 0.208 ± 0.032 | 0.000 ± 0.000 | 16.3 ± 0.0 |
| Fiber (no-sphere) | -1.4 ± 2.3 | -2.0 ± 1.8 | 0.301 ± 0.008 | -3.7 ± 3.6 | 0.000 ± 0.000 | -3.6 ± 2.5 | -3.3 ± 2.5 | -3.0 ± 2.5 | -3.2 ± 3.0 | 18.3 ± 2.9 | 0.198 ± 0.018 | 0.000 ± 0.000 | 21.1 ± 0.1 |
| Fiber SB-JEPA | 72.5 ± 3.7 | 86.8 ± 1.7 | 0.102 ± 0.002 | -9.0 ± 2.7 | 0.000 ± 0.000 | 7.4 ± 0.5 | 8.8 ± 2.0 | 6.0 ± 5.1 | 0.652 ± 3.914 | 40.0 ± 5.0 | 0.155 ± 0.018 | 61.3 ± 1.2 | 29.4 ± 0.1 |

## Per seed, key columns (seeds 0 / 1 / 2)

Two-Room:

| Arm | PosR2 | Plan% |
|---|---|---|
| Random | -- | 45 / 45 / 45 |
| Pixel-Recon | 45.4 / 37.1 / 46.4 | 65 / 70 / 60 |
| LeWM | 11.3 / 8.4 / 19.6 | 55 / 60 / 50 |
| TC-LeWM | 10.3 / 8.8 / 19.5 | 65 / 45 / 45 |
| Fiber no-sphere | -4.6 / -7.9 / -0.1 | 40 / 35 / 40 |
| Fiber SB-JEPA | -1.6 / -8.8 / 1.7 | 55 / 45 / 50 |

Push-T:

| Arm | PushR2 | BlkPosR2 | Plan% |
|---|---|---|---|
| Random | -- | -- | 20 / 25 / 15 |
| Pixel-Recon | 55.9 / 65.4 / 47.1 | 58.8 / 65.8 / 48.5 | 15 / 20 / 20 |
| LeWM | 94.8 / 95.8 / 95.1 | 81.7 / 83.4 / 78.8 | 45 / 25 / 30 |
| TC-LeWM | 44.6 / 40.9 / 48.1 | 31.6 / 34.5 / 33.2 | 25 / 10 / 20 |
| Fiber SB-JEPA | 73.5 / 75.6 / 68.4 | 86.5 / 88.7 / 85.2 | 45 / 40 / 35 |

## Verdict

**Push-T: Fiber SB-JEPA and LeWM are the two real models, and Fiber SB-JEPA wins on the block.**
- Fiber SB-JEPA has the best BlkPosR2 on every seed (86.8 ± 1.7 vs LeWM 81.3 ± 2.3) and the lowest BlkErr (0.102 vs 0.114).
- It has the best Plan% (40.0 ± 5.0 vs LeWM 33.3, random 20.0) and the lowest PlanErr (0.155 vs 0.182, random 0.193). It is above random on every seed.
- Its imagination is the only one that stays positive out to k=10 (Im@10 6.0 ± 5.1). The values are small in absolute terms.
- LeWM clearly wins on the pusher: PushR2 95.2 ± 0.5 vs 72.5 ± 3.7.
- No arm decodes block rotation; BlkRotR2 is negative for every arm.
- Pixel-Recon and TC-LeWM are at or below random on Push-T planning.

**Two-Room: Pixel-Recon GRU wins clearly, and Fiber SB-JEPA regressed to chance.**
- Pixel-Recon is best on every Two-Room metric: PosR2 43.0, IntR2 34.2, RoomAcc 79.8, Im@1 44.3. It is the only arm well above random on planning (65.0 vs 45.0) and is above random on all 3 seeds.
- LeWM and TC-LeWM decode a little position (PosR2 about 13) and plan slightly above random (55 and 52 vs 45). Room accuracy is at or near chance.
- **Fiber SB-JEPA is at chance on Two-Room:** PosR2 -2.9, IntR2 -5.5, RoomAcc 50.2, Plan% 50 (random 45).
  - This is a regression from v1, where it was the best Two-Room filter (PosR2 45.8 ± 7.7).
  - Its training PMI is high (3.3-3.7 bits, versus about 1 bit in v1), so it is predicting something, but not position.
  - Its encoder latents now carry nuisance (NuisR2 0.43 and 0.40 on seeds 1 and 2), so the high PMI may come from tracking the lighting jitter and distractors instead of the agent. That is plausible, not verified.
  - The v1-to-v2 changes for this arm are the align term, the PMI-gated entropy schedule, the rollout warmup, the larger budget and CV ridge. Any of them could be responsible. One ablation per change would isolate it.
- LeWM also encodes nuisance heavily on Two-Room (NuisR2 0.80). That is consistent with it predicting the distractors and lighting.

**Net:** with the collapses fixed, this is no longer a sweep for Fiber SB-JEPA.
- It is the best model on Push-T (block position, planning, imagination), with LeWM a close second and better on the pusher.
- On Two-Room it is now the worst-but-one arm, and the plain Pixel-Recon GRU wins.
- The no-sphere ablation is collapsed, so this run says nothing about whether the sphere helps.

## Caveats

- Planning uses 20 tasks per seed (5 points per task). Only gaps of 10 or more points, repeated across seeds, mean much here: Pixel-Recon on Two-Room, and Fiber SB-JEPA and LeWM on Push-T.
- This is still a small budget compared with the LeWM paper, and the LeWM implementation has not been checked against the paper's own numbers.
