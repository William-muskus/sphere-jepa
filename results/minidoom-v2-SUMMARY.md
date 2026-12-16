# MiniDoom-JEPA v2, seed 0 (code ff4fa49: cross-bunker patrol data + balanced causal weights)

- Command: `python -u experiments/minidoom_jepa_demo.py --seed 0 --out results/minidoom-v2-s0`.
- Wall clock: 77 s. Log: `logs/minidoom-v2-s0.log`. No errors or NaNs.
- Sanity baselines: CrossNav Random 0% / Oracle 100%; Blast door Random 0% / Oracle 100%.

## Training end states

| Arm | Final training values |
|---|---|
| LeWM | mse 0.039, sigreg 1.88 |
| GRU-JEPA | pmi 5.35 bits |
| Bundle | sph_pmi 4.04 (v1: 2.87), H 4.02, ent_w 0.015 |

## Results (seed 0), v1 -> v2

| Arm | PosR2 | YawR2 | AliasR2 | TorchR2 | Im@10 | CrossNav% | DoorT1% -> DoorT2% | AdaptEdits | RetentionR2 |
|---|---|---|---|---|---|---|---|---|---|
| LeWM (SIGReg) | 21.7 -> **31.4** | 8.2 -> **27.4** | 1.0 -> 5.3 | 16.7 -> 20.6 | -238 -> -43.3 | 0 | 0 -> 0 | 0 | 31.4 |
| Visual GRU-JEPA | 13.7 -> 6.2 | -15.8 -> 0.6 | -2.3 -> 17.7 | 28.5 -> 22.9 | 2.4 -> -34.6 | 0 | 0 -> 0 | 0 | 6.2 |
| Bundle (Frozen/CEM) | 2.0 -> 14.2 | -5.3 -> 13.0 | -13.3 -> **24.6** | 3.5 -> **1.4** | 0.8 -> -0.8 | 0 | 0 -> 0 | 0 | 14.2 |
| Bundle (Bellman+Adapt) | 2.0 -> 14.2 | -5.3 -> 13.0 | -13.3 -> **24.6** | 3.5 -> **1.4** | 0.8 -> -0.8 | 0 | 0 -> 0 | 27.3 (v1: 13.7) | 14.1 |

## Observations

- **No arm navigates or passes the door test.** All are at 0%, while the Oracle gets 100%.
- **The bundle improved but still trails LeWM.**
  - PosR2 went from 2.0 to 14.2 and YawR2 from -5.3 to 13.0. LeWM is ahead on both (31.4 and 27.4).
  - The bundle has the best AliasR2 (24.6) and by far the lowest torchlight leakage (1.4).
- **LeWM improved most from the new data.** Its imagination is still strongly negative at k=10 (-43.3).
- This is a single seed.

## HTML replay

- `results/minidoom-v2-s0/minidoom_demo.html` is self-contained (4.4 MB). It has no external resources, and its script is byte-identical to v1.
- The subtitle is now neutral.
- Neither agent reaches the exit in either trial. The bundle makes 32 and 31 edge cuts.
