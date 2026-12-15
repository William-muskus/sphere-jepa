# Continuous-Action Visual Arena, 7 arms incl. Unified Fiber SB-JEPA (3 seeds, code 118ba75)

Mac Studio M5 Max, Python 3.15.3, mlx 0.32.5, Metal GPU. `python -u experiments/continuous_action_visual_jepa.py --seed $s --out results/cont-vis-fiber-s$s`, s = 0, 1, 2.
Wall clock 43-46 s per seed. Logs: `logs/cont-vis-fiber-s{0,1,2}.log`.

## Tests

`pytest -q tests/test_stage1.py tests/test_sphere_and_jepa.py` on Metal GPU: **24 passed, 1 failed**.
- `test_fiber_sbg_jepa_collapse_and_grads` fails at line 550: `FiberSBJEPA collapsed loss=-0.00046285989810712636`, `assert 0.00046 < 1e-4`.
- The same test passes on CPU (`mx.set_default_device(mx.cpu)`). This is the same float32 GPU tolerance issue seen before. The tolerance is 1e-4 and GPU gives 4.6e-4. No code was changed.

## 3-seed mean ± std (sample std, n=3)

| Arm | PosR2 | PosErr | IntR2 | IntErr | NuisR2 | Im@1 | Im@5 | Im@10 | Nav% | States | Time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Pixel-Recon GRU | 97.3 ± 0.8 | 0.198 ± 0.028 | 85.8 ± 4.1 | 0.234 ± 0.030 | 0.013 ± 0.002 | 96.6 ± 0.8 | 93.3 ± 1.5 | 87.8 ± 1.5 | 80.0 ± 3.3 | 0 | 9.0 |
| Visual Flat JEPA | 79.4 ± 2.6 | 0.580 ± 0.030 | -16.0 ± 0.3 | 0.733 ± 0.017 | 0.001 ± 0.001 | 58.8 ± 10.4 | 16.8 ± 15.1 | -9.1 ± 14.6 | 74.4 ± 8.4 | 0 | 1.2 |
| Visual GRU-JEPA (rollout=0) | 97.5 ± 0.8 | 0.190 ± 0.028 | 89.7 ± 2.4 | 0.201 ± 0.019 | 0.000 | 95.8 ± 0.9 | 94.0 ± 1.3 | 90.7 ± 2.3 | 67.8 ± 15.0 | 0 | 2.3 |
| Visual Softmax | 88.9 ± 0.4 | 0.398 ± 0.000 | 35.0 ± 4.3 | 0.536 ± 0.031 | 0.000 | 87.8 ± 1.2 | 82.7 ± 0.8 | 79.0 ± 1.4 | 73.3 ± 11.5 | 86 ± 3 | 6.4 |
| Visual SB-JEPA | 90.7 ± 0.9 | 0.352 ± 0.011 | 41.4 ± 4.6 | 0.503 ± 0.018 | 0.000 | 89.3 ± 1.1 | 83.9 ± 1.1 | 77.1 ± 1.0 | 82.2 ± 1.9 | 95 ± 1 | 6.5 |
| Factored SB (K=2) | 94.3 ± 3.8 | 0.259 ± 0.111 | 68.4 ± 17.6 | 0.347 ± 0.108 | 0.000 | 93.0 ± 4.3 | 89.2 ± 7.6 | 85.6 ± 11.0 | 83.3 ± 6.7 | 92 ± 7 | 4.1 |
| **Fiber SB-JEPA** | **99.2 ± 0.3** | **0.109 ± 0.020** | **95.7 ± 1.6** | **0.130 ± 0.029** | 0.000 | **98.7 ± 0.6** | **96.0 ± 1.9** | **91.0 ± 5.9** | 78.9 ± 1.9 | 47 ± 1 | 8.8 ± 1.7 |

The six earlier arms are bit-identical to `cont-vis-k2` (every PosR2, Im@10 and Nav value differs by 0.0000), so adding Arm 7 did not disturb them.

## Per seed: Fiber SB-JEPA vs the two GRU arms

| seed | metric | Fiber SB | Pixel-Recon GRU | Visual GRU-JEPA | Fiber >= both? |
|---|---|---|---|---|---|
| 0 | PosR2 | 98.9 | 98.1 | 98.4 | yes |
| 0 | IntR2 | 94.8 | 90.3 | 92.3 | yes |
| 0 | Im@10 | 84.2 | 87.2 | 93.3 | **no** (below both) |
| 0 | Nav% | 76.7 | 80.0 | 53.3 | **no** (below Pixel-Recon by 1 task) |
| 1 | PosR2 | 99.1 | 96.5 | 97.2 | yes |
| 1 | IntR2 | 94.6 | 82.4 | 89.2 | yes |
| 1 | Im@10 | 95.4 | 86.8 | 88.8 | yes |
| 1 | Nav% | 80.0 | 76.7 | 83.3 | **no** (below GRU-JEPA by 1 task) |
| 2 | PosR2 | 99.5 | 97.2 | 97.0 | yes |
| 2 | IntR2 | 97.6 | 84.6 | 87.6 | yes |
| 2 | Im@10 | 93.3 | 89.6 | 90.1 | yes |
| 2 | Nav% | 80.0 | 83.3 | 66.7 | **no** (below Pixel-Recon by 1 task) |

## Observations

- **Filtering (PosR2, IntR2): clear win.** Fiber SB-JEPA is best on every seed. The IntR2 mean is 95.7, against 89.7 for GRU-JEPA and 85.8 for Pixel-Recon, with the lowest seed spread of any arm. It also has the lowest PosErr and IntErr.
- **Im@10: wins on the mean, not on every seed.** The mean is 91.0, against 90.7 and 87.8, but seed 0 drops to 84.2 at k=10 (93.8 at k=5) and is below both GRU arms there. The std of 5.9 comes from that seed. Im@1 and Im@5 are best on all seeds.
- **Nav%: does not beat both on any seed.** The mean is 78.9, against 80.0 for Pixel-Recon and 67.8 for GRU-JEPA. Each per-seed gap is one task out of 30 (3.3 points), which is within the noise of a 30-task eval. Fiber's Nav is the most stable of the high-R2 arms (± 1.9). Factored SB K=2 (83.3) and Visual SB-JEPA (82.2) still have the best Nav means.
- **States:** Fiber uses 46-48 of its 64 sphere states.
- **Timing:** Fiber is the slowest arm, at 7.9 s on seeds 1 and 2 and 10.8 s on seed 0. On seed 0 its first 150 steps took 4.5 s, against 1.3 s on the other seeds, so this looks like a one-time first-run stall (Metal kernel compile), not steady-state cost. Steady state is about 0.85 s per 100 steps, against 0.7 s for SB-JEPA and 0.45 s for K=2. No Metal errors.

**Verdict on "matches or beats both GRU arms on PosR2, IntR2, Im@10 and Nav% across all 3 seeds":** yes for PosR2 and IntR2 on 3/3 seeds. For Im@10, 2/3 seeds and the mean. For Nav%, 0/3 seeds strictly, though each shortfall is a single task and the mean sits between the two GRU arms.
