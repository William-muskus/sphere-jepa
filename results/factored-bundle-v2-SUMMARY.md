# Rocket B v2: FactoredAdaptiveBundleJEPA after the slot-specialization fix (code 3297318), 3 seeds

- Command: `experiments/factored_bundle_showdown.py --seed $s --out results/factored-bundle-v2-s$s`. Took 53-54 s per seed. No errors or NaNs. Logs: `logs/factored-bundle-v2-s{0,1,2}.log`.
- Chance: Sw1 50%, Bcn 25%.

## 3-seed mean ± std

| Arm | Ag1R2 | Ag2R2 | Sw1Acc | BcnAcc | JointTrack | NuisR2 | Im@1 | Im@5 | Im@10 | Time |
|---|---|---|---|---|---|---|---|---|---|---|
| LeWM (SIGReg) | 61.6 ± 7.1 | 75.4 ± 4.4 | 54.9 ± 9.5 | 24.8 ± 1.5 | 36.7 ± 5.5 | 0.691 ± 0.122 | 30.0 ± 4.5 | -25.7 ± 92.7 | -108.7 ± 215.9 | 3.0 ± 0.0 |
| Visual GRU-JEPA | 27.1 ± 26.7 | 14.0 ± 57.3 | 49.0 ± 1.8 | 25.3 ± 1.0 | 9.8 ± 8.1 | 0.000 ± 0.000 | 8.0 ± 9.2 | 6.1 ± 11.9 | 4.1 ± 11.4 | 3.5 ± 0.0 |
| Flat Bundle (K=1) | 22.8 ± 45.6 | 57.6 ± 60.2 | 52.9 ± 2.4 | 25.2 ± 2.2 | 21.6 ± 3.0 | 0.116 ± 0.179 | 18.5 ± 3.1 | 8.4 ± 14.5 | 2.3 ± 20.1 | 16.4 ± 0.1 |
| FactoredBundle (K=4) | 67.0 ± 13.9 | 37.7 ± 6.6 | 77.9 ± 23.2 | 25.8 ± 0.4 | 40.4 ± 13.1 | 0.212 ± 0.128 | -458.8 ± 443.1 | -2511.7 ± 2138.4 | -3468.6 ± 2708.7 | 29.7 ± 0.1 |

The LeWM, GRU and Flat rows reproduce v1 (`factored-bundle-SUMMARY.md`; LeWM JointTrack 36.7 in both).

## FactoredBundle per seed (seeds 0 / 1 / 2), v1 -> v2

| Metric | v1 (f57e9e8) | v2 (3297318) | LeWM v2 |
|---|---|---|---|
| Ag1R2 | -5.8 / 79.1 / 54.0 | 53.7 / 65.9 / 81.4 | 69.7 / 56.5 / 58.6 |
| Ag2R2 | 70.3 / -5.6 / -7.8 | 43.8 / 38.5 / 30.7 | 70.8 / 75.8 / 79.6 |
| Sw1Acc | 71.3 / 66.2 / 72.3 | 51.2 / **91.7 / 90.9** | 50.2 / 48.8 / 65.8 |
| BcnAcc | 27.7 / 25.4 / 29.4 | 26.2 / 25.3 / 26.0 | 23.2 / 25.1 / 26.2 |
| JointTrack | 27.7 / 26.6 / 24.1 | 25.4 / **47.1 / 48.8** | 34.6 / 32.5 / 42.9 |
| Im@10 | -76.8 / -18.4 / -505.5 | **-5266.1 / -353.1 / -4786.7** | 17.5 / 14.2 / -358.0 |

## fMI trajectory (steps 225 -> 450 -> 675 -> 900)

- s0: 0.00 -> 0.03 -> 0.05 -> 0.05
- s1: 0.01 -> 0.03 -> 0.04 -> 0.06
- s2: 0.01 -> 0.03 -> 0.03 -> 0.06

It rises slowly and stays small throughout.

Learned kappa_k:
- s0: [14.8, 13.8, 14.1, 14.7]
- s1: [14.3, 14.1, 12.6, 13.7]
- s2: [14.7, 14.5, 12.6, 11.8]

Mean SlotCausalGate adj: 0.040 / 0.020 / 0.052.

## Per-slot specialization (R2 % for agents, accuracy % for Sw1/Bcn)

| Seed | Ag1 slot | Ag2 slot | Sw1 slot | Bcn slot | Unused |
|---|---|---|---|---|---|
| 0 | f0 (48.7) | f2 (43.5) | none (all 49-54) | none | f1, f3 |
| 1 | f1 (49.2) | f0 (41.4) | f2 (90.7) | none | f3 |
| 2 | f1 (46.7), also f3 (35.4) | f0 (34.1, mixed with Ag1 25.7) | f3 (86.2) | none | f2 |

## Answers

- **Do the 4 slots now specialize? Partly.**
  - The v1 failure, where all slots copied one agent, is fixed. Every seed now has separate slots for Ag1 and Ag2, so both agents are decoded on all seeds (v1 lost one agent per seed).
  - Sw1 gets its own slot on seeds 1 and 2 (86-91%), not on seed 0.
  - No slot learns the beacon: Bcn is at chance (25-27%) for every slot and every arm.
  - Seed 2's slots are not clean (f0 mixes Ag1 and Ag2, and f3 carries Ag1 and Sw1).
- **Joint tracking:** FactoredBundle beats LeWM on seeds 1 and 2 (47.1 / 48.8 vs 32.5 / 42.9) and loses on seed 0 (25.4 vs 34.6).
  - Mean 40.4 ± 13.1 vs 36.7 ± 5.5. Higher, but within noise on 3 seeds.
  - Its per-agent R2 is still below LeWM on Ag2 (37.7 vs 75.4). Its lead comes from Sw1.
- **Does Im@10 stop diverging? No, it is much worse.**
  - Im@10 is -3469 ± 2709 (v1: -200 ± 266), and Im@1 is already -459.
  - The per-target breakdown points to the agent rollouts (Ag2Im10 -13040 ± 10825, Ag1Im10 -825 ± 518), while Sw1Im10 (49.4) and BcnIm10 (18.9) stay bounded.
  - Imagined trajectories are not usable.
- **NuisR2:** 0.212 ± 0.128, up from about 0.1 in v1. Still below LeWM's 0.691.
- **Parallel HMM filter:** speedup ranges across seeds are 1.31-1.37x (L=16), 3.03-4.37x (L=64) and 3.14-3.53x (L=128). Max belief error is up to 3.09e-4.
