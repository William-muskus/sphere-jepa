# Path B (SB-JEPA) results on Mac Studio M5 Max, Metal GPU

Code: b317e65. Python 3.15.3, mlx 0.32.5. Commands as requested; logs in `logs/sbg-*.log`.

## 4x5 room, seeds 0-2 (mean ± std over 3 seeds, sample std)

Bayes NLL floor 0.029 bits, PMI ceiling 3.087 bits (means over seeds). Oracle arm: pose/imagination metrics n/a.

| Arm | PMI (bits) | NLL (bits) | NuisR2 | Pose all % | Pose interior % | Imag@1 % | Imag@5 % | Imag@10 % | Nav % | States | Time s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Flat JEPA | 2.424 ± 0.060 | 0.909 ± 0.042 | 0.114 ± 0.023 | 21.2 ± 1.0 | 4.2 ± 1.5 | 57.3 ± 9.6 | 22.3 ± 4.1 | 16.0 ± 4.5 | 0 ± 0 | 0 ± 0 | 1.6 ± 2.0 |
| GRU-JEPA | 2.899 ± 0.060 | 0.334 ± 0.027 | 0.128 ± 0.012 | 49.2 ± 1.6 | 24.1 ± 3.9 | 90.5 ± 2.7 | 60.9 ± 9.9 | 36.3 ± 7.1 | 0 ± 0 | 0 ± 0 | 2.2 ± 1.6 |
| Softmax Belief-JEPA | 2.596 ± 0.046 | 0.480 ± 0.023 | 0.083 ± 0.008 | 43.7 ± 2.1 | 18.0 ± 1.1 | 86.2 ± 2.4 | 54.1 ± 1.3 | 34.9 ± 2.6 | 22 ± 4 | 121 ± 2 | 2.8 ± 2.3 |
| SB-JEPA (Sphere) | 2.906 ± 0.033 | 0.091 ± 0.008 | 0.059 ± 0.005 | 80.2 ± 2.6 | 49.5 ± 5.9 | 97.2 ± 0.6 | 92.8 ± 2.4 | 92.1 ± 2.2 | 62 ± 9 | 100 ± 2 | 1.5 ± 0.0 |
| SB-JEPA + Consol. (ent 0.15) | 2.925 ± 0.028 | 0.083 ± 0.001 | 0.057 ± 0.006 | 80.8 ± 3.6 | 49.4 ± 7.3 | 97.6 ± 0.4 | 93.2 ± 2.5 | 93.0 ± 2.3 | 60 ± 10 | 85 ± 3 | 1.5 ± 0.0 |
| Oracle Disc. CSCG | 3.060 ± 0.009 | 0.056 ± 0.008 | 0.000 ± 0.000 | n/a | n/a | n/a | n/a | n/a | 81 ± 6 | 121 ± 5 | 1.3 ± 0.8 |

## 5x6 room, seed 0 (`--rows 5 --cols 6 --sig-dim 32 --nuis-dim 32 --n-states 220 --steps 1200 --train-steps 40000`)

Bayes NLL floor 0.036 bits, PMI ceiling 2.988 bits, 120 true poses.

| Arm | PMI (bits) | NLL (bits) | NuisR2 | Pose all % | Pose interior % | Imag@1 % | Imag@5 % | Imag@10 % | Nav % | States | Time s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Flat JEPA | 2.406 | 0.827 | 0.056 | 15.7 | 2.5 | 38.8 | 26.3 | 17.1 | 0 | 0 | 1.0 |
| GRU-JEPA | 2.622 | 0.641 | 0.058 | 26.2 | 5.7 | 60.9 | 27.8 | 21.1 | 0 | 0 | 2.5 |
| Softmax Belief-JEPA | 2.392 | 0.505 | 0.023 | 31.9 | 12.3 | 81.9 | 54.8 | 35.4 | 20 | 170 | 2.5 |
| SB-JEPA (Sphere) | 2.609 | 0.144 | 0.014 | 66.4 | 26.4 | 96.8 | 91.5 | 87.1 | 50 | 141 | 2.5 |
| SB-JEPA + Consol. (ent 0.15) | 2.624 | 0.152 | 0.013 | 65.1 | 30.2 | 97.5 | 91.1 | 87.9 | 68 | 107 | 2.5 |
| Oracle Disc. CSCG | 2.871 | 0.152 | 0.000 | n/a | n/a | n/a | n/a | n/a | 18 | 376 | 0.9 |

## Notes

- Speed: all four runs took ~50 s total (4x5 s0 20 s, s1 8 s, s2 8 s; 5x6 13 s). No Metal or `mx.compile` errors.
  The 4x5 seed-0 run includes one-time compile warm-up (Flat JEPA 3.9 s vs 0.4 s on later seeds), which inflates the
  4x5 Time std.
- "Pose interior" is the script's `pose_acc_interior` (observation == 8). The console column is labelled `Int24` even
  for 5x6, where the interior is 48 poses; only the label is stale.
- 5x6 oracle looks wrong as a ceiling: NLL 0.152 bits (tied with SB-JEPA + Consol., 4x the 0.036 Bayes floor),
  Nav 18% (below both SB-JEPA arms), and 376 active states for 120 true poses. On 4x5 it behaves as a ceiling
  (NLL 0.056, Nav 81%). Probably under-trained or over-split at `--n-states 220` / 1200 steps; worth checking before
  using it as the 5x6 reference.
- 5x6 is one seed only; differences between the two SB-JEPA arms there (Nav 50% vs 68%, interior 26.4% vs 30.2%)
  are within the 4x5 seed-to-seed spread (Nav std 9-10 points).

## GPU tests at b317e65 (default Metal device): 16/19 pass

- `test_stage1::test_fused_kl_suffix_and_defer_parity`: packed KL diff 1.04e-4 on `L002.mlp_routed/zero` (limit 1e-4).
- `test_stage1::test_qwen4_mlx_vlm_compat`: still asserts `bc.use_wbar is True` (False on GPU).
- `test_sphere_and_jepa::test_sbg_jepa_non_collapse_and_parity`: sphere mode, collapsed input gives loss 6.97e-4
  (limit 1e-5). This one tests the new SB-JEPA code; 70x over the limit, so likely more than a tolerance issue.
