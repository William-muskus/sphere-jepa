# 64x64 RGB showdown: Fiber SB-JEPA vs LeWM / TC-LeWM / Pixel-Recon GRU (3 seeds, code ce252c2)

Mac Studio M5 Max, Python 3.15.3, mlx 0.32.5, Metal GPU.
`python -u experiments/lewm_64x64_showdown.py --env both --seed $s --out results/lewm-64x64-s$s`, s = 0, 1, 2.
Logs: `logs/lewm-64x64-s{0,1,2}.log`.

## Tests and timing

- `pytest -q tests/test_stage1.py tests/test_sphere_and_jepa.py` on the Metal GPU: **26 passed**.
- Wall clock per seed, both environments: 157.9 s / 157.2 s / 157.0 s.
- Per-arm training time per environment:

  | Arm | Time |
  |---|---|
  | Pixel-Recon GRU | 44 s (most of the wall clock) |
  | LeWM | 5.7 s |
  | TC-LeWM | 5.9 s |
  | Fiber (no-sphere) | 7.4 s |
  | Fiber SB-JEPA | 10.4 s |

- No errors, NaNs or Metal issues.
- Budget: 160 train episodes of 32 frames, 800 steps, B=16, L=16. Final training PMI is about 1 bit for the Fiber arms. Every arm is weak at this budget; see the caveats.

## 3-seed mean ± std (sample std, n=3)

### two_room

| Arm | PosR2 | PosErr | IntR2 | IntErr | RoomAcc | NuisR2 | Im@1 | Im@5 | Im@10 | Plan% | PlanErr | States | Time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pixel-Recon GRU | -31.2 ± 68.1 | 0.796 ± 0.176 | 16.9 ± 12.6 | 1.0 ± 0.1 | 78.9 ± 2.8 | 0.000 ± 0.000 | -10.1 ± 50.1 | -111.1 ± 141.8 | -149.1 ± 119.5 | 36.7 ± 2.9 | 1.5 ± 0.2 | 0.000 ± 0.000 | 44.3 ± 0.5 |
| LeWM (SIGReg) | 19.0 ± 3.2 | 0.655 ± 0.026 | -4.1 ± 1.9 | 1.2 ± 0.0 | 54.8 ± 3.8 | 0.007 ± 0.007 | 18.1 ± 6.6 | 0.505 ± 19.697 | -30.7 ± 61.2 | 41.7 ± 2.9 | 1.4 ± 0.3 | 0.000 ± 0.000 | 5.7 ± 0.0 |
| TC-LeWM (TC-SIGReg) | 6.0 ± 10.2 | 0.706 ± 0.065 | -5.2 ± 3.0 | 1.2 ± 0.0 | 54.3 ± 6.4 | 0.061 ± 0.035 | 5.5 ± 9.7 | -0.295 ± 3.795 | -8.8 ± 2.5 | 33.3 ± 2.9 | 1.7 ± 0.1 | 0.000 ± 0.000 | 5.8 ± 0.0 |
| Fiber (no-sphere) | 19.1 ± 14.6 | 0.665 ± 0.049 | 30.2 ± 9.8 | 0.916 ± 0.113 | 78.9 ± 8.3 | 0.062 ± 0.083 | -15183 ± 14354 | -145762 ± 131547 | -194016 ± 116057 | 38.3 ± 7.6 | 1.5 ± 0.3 | 0.000 ± 0.000 | 7.4 ± 0.1 |
| Fiber SB-JEPA | 45.8 ± 7.7 | 0.530 ± 0.043 | 28.3 ± 1.8 | 0.925 ± 0.029 | 67.7 ± 4.4 | 0.000 ± 0.000 | -905.1 ± 1029.6 | -6633 ± 5078 | -13102 ± 7549 | 46.7 ± 17.6 | 1.1 ± 0.2 | 27.3 ± 12.6 | 10.4 ± 0.0 |

### pusht

| Arm | PushR2 | BlkPosR2 | BlkErr | BlkRotR2 | NuisR2 | Im@1 | Im@5 | Im@10 | BlkIm@10 | Plan% | PlanErr | States | Time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pixel-Recon GRU | 59.6 ± 3.8 | 59.8 ± 3.2 | 0.177 ± 0.004 | -1.5 ± 2.2 | 0.000 ± 0.000 | 5.0 ± 2.1 | -280.0 ± 292.1 | -525.5 ± 476.3 | -414.1 ± 304.4 | 15.0 ± 8.7 | 0.192 ± 0.043 | 0.000 ± 0.000 | 44.1 ± 0.0 |
| LeWM (SIGReg) | 37.0 ± 16.9 | 43.2 ± 23.5 | 0.213 ± 0.060 | -5.7 ± 7.4 | 0.000 ± 0.000 | 4.3 ± 6.1 | 3.0 ± 4.3 | -3.0 ± 3.7 | -3.1 ± 3.3 | 20.0 ± 10.0 | 0.200 ± 0.027 | 0.000 ± 0.000 | 5.7 ± 0.0 |
| TC-LeWM (TC-SIGReg) | 42.3 ± 27.1 | 51.9 ± 39.8 | 0.181 ± 0.110 | -3.8 ± 7.1 | 0.000 ± 0.000 | 6.7 ± 2.6 | 3.8 ± 2.3 | -7.0 ± 19.2 | -9.8 ± 21.7 | 18.3 ± 10.4 | 0.211 ± 0.023 | 0.000 ± 0.000 | 5.9 ± 0.0 |
| Fiber (no-sphere) | 44.4 ± 24.6 | 48.1 ± 25.7 | 0.193 ± 0.057 | -5.3 ± 10.0 | 0.000 ± 0.000 | -1206 ± 2055 | -17754 ± 27314 | -62519 ± 59338 | -57614 ± 60525 | 16.7 ± 5.8 | 0.190 ± 0.023 | 0.000 ± 0.000 | 7.4 ± 0.0 |
| Fiber SB-JEPA | 45.6 ± 17.7 | 65.4 ± 22.6 | 0.155 ± 0.065 | -13.2 ± 8.9 | 0.000 ± 0.000 | -7779 ± 11564 | -55486 ± 77958 | -62922 ± 65252 | -54401 ± 61154 | 20.0 ± 13.2 | 0.202 ± 0.042 | 14.7 ± 14.0 | 10.5 ± 0.0 |

## Per seed, key columns

Two-Room PosR2, by seed (0 / 1 / 2):

| Arm | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Pixel-Recon | -101.4 | -27.0 | 34.6 |
| LeWM | 22.6 | 17.7 | 16.7 |
| TC-LeWM | 17.8 | 0.1 | 0.0 |
| Fiber (no-sphere) | 5.4 | 34.4 | 17.5 |
| **Fiber SB-JEPA** | **52.7** | **47.2** | **37.6** |

Fiber SB-JEPA has the best PosR2 on all 3 seeds.

Two-Room Plan%, by seed:

| Arm | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Pixel-Recon | 40 | 35 | 35 |
| LeWM | 45 | 40 | 40 |
| TC-LeWM | 35 | 35 | 30 |
| Fiber (no-sphere) | 30 | 40 | 45 |
| Fiber SB-JEPA | 30 | 65 | 45 |

Each task is 5 points (20 tasks).

Push-T BlkPosR2, by seed:

| Arm | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Pixel-Recon | 57.8 | 63.5 | 58.1 |
| LeWM | 70.3 | 27.6 | 31.8 |
| TC-LeWM | 95.8 | 41.9 | 18.0 |
| Fiber (no-sphere) | 26.0 | 76.3 | 42.0 |
| Fiber SB-JEPA | 60.3 | 45.9 | 90.2 |

No arm is best on every seed.

Push-T Plan%, by seed:

| Arm | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Pixel-Recon | 25 | 10 | 10 |
| LeWM | 30 | 10 | 20 |
| TC-LeWM | 30 | 10 | 15 |
| Fiber (no-sphere) | 20 | 20 | 10 |
| Fiber SB-JEPA | 30 | 5 | 25 |

## Verdict

**Two-Room: Fiber SB-JEPA is the best filter, but no arm solves the task.**
- Fiber SB-JEPA has the best PosR2 on every seed: 45.8 ± 7.7, against 19.0 for LeWM, 6.0 for TC-LeWM and 19.1 for the no-sphere ablation.
- It also has the lowest PosErr and PlanErr and the highest mean Plan%, 46.7 ± 17.6 against 41.7 for LeWM. Plan% has large spread (30/65/45), and the margin over LeWM is about one task out of 20.
- On the aliased interiors, Fiber SB-JEPA (IntR2 28.3) and the no-sphere ablation (30.2) are tied.
- Room classification favours Pixel-Recon and the no-sphere ablation (78.9%) over Fiber SB-JEPA (67.7%). Both LeWM variants are at chance (54-55%), so they do not resolve which room they are in.
- Absolute levels are low. The best PosR2 is about 50%, and most IntR2 values are under 30%.

**Push-T: no clear winner, and no arm learns rotation.**
- **Rotation:** BlkRotR2 is negative for every arm (-1.5 to -13.2), so none encodes block angle.
- **Pusher position:** Pixel-Recon has the best and most stable PushR2, 59.6 ± 3.8.
- **Block position:** Fiber SB-JEPA has the best mean BlkPosR2 (65.4 ± 22.6), but the per-seed winner changes each time.
- **Planning:** Plan% is 15-20% for every arm and within noise.
- **Sphere collapse:** on seed 1, Fiber SB-JEPA collapsed to 1 active sphere state, and that seed is its worst (BlkPosR2 45.9, Plan% 5).

**Imagination is broken for both Fiber arms.**
- Im@k R2 is hugely negative from k=1 onward:
  - Two-Room Im@10: -13,102 with the sphere, -194,016 without.
  - Push-T Im@10: about -60,000 for both.
- The Im probe is a ridge fit on filtered features and applied to rolled-out features, so these numbers mean the `imagine_k_steps` outputs leave the distribution of filtered states immediately. Even Im@1 is -905 on Two-Room.
- Plausible cause: the new `fiber_decay=1.0` (no damping) with g=0 rollouts lets the fiber grow without bound. This is not verified. A quick check is to log `|z|` along a rollout, or rerun with the previous decay.
- LeWM and TC-LeWM are the only arms whose imagination stays near 0 R2. That is no predictive skill, but it is not divergence.
- Pixel-Recon imagination is also strongly negative past k=1.
- So on this benchmark no arm imagines usefully. The Fiber arms are the worst by orders of magnitude, a reversal of the 16x16 continuous arena (`cont-vis-fiber`), where Fiber SB-JEPA had the best imagination.

**The sphere helps the Fiber model on Two-Room filtering.** Against the no-sphere ablation, PosR2 is 45.8 vs 19.1 and seed variance is lower. It does not help IntR2, RoomAcc or Push-T.

## Caveats

- This is a short-budget regime: 800 steps on 160 episodes, ending at about 1 bit of training PMI. LeWM is reported in its paper at a much larger scale. These numbers say nothing about how the methods compare at convergence, and the "faithful LeWM" here has not been checked against the paper's reported Two-Room or Push-T numbers.
- With 20 planning tasks per seed, one task is 5 points. No Plan% difference here is statistically meaningful at n=3.
- The planning success rate of a random-action policy is not reported, so it is unknown how far above chance any Plan% figure is.
