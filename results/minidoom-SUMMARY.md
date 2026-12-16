# MiniDoom-JEPA 64x64 first-person showdown, seed 0 (code 697dc2b)

- Command: `python -u experiments/minidoom_jepa_demo.py --seed 0 --out results/minidoom-s0`.
- Wall clock: 77 s. Log: `logs/minidoom-s0.log`. No errors or NaNs.
- Budget: 1200 steps, 200 training episodes x 32 frames, B=20, L=20. Rendering the data took 2.2 s.
- Sanity baselines: CrossNav Random 0% / Oracle 100%; Blast door Random 0% / Oracle 100%.

## Training end states

| Arm | Final training values |
|---|---|
| LeWM | mse 0.032, sigreg 1.41 (not collapsed) |
| Visual GRU-JEPA | pmi 4.82 bits |
| AdaptiveBundle | sph_pmi 2.87, H 3.75; entropy gate opened (ent_w 0.015) |

## Results (seed 0)

| Arm | PosR2 | YawR2 | AliasR2 | TorchR2 | Im@1 | Im@5 | Im@10 | CrossNav% | DoorT1% | DoorT2% | AdaptEdits | RetentionR2 | Time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Random Policy | -- | -- | -- | -- | -- | -- | -- | 0 | 0 | 0 | -- | -- | -- |
| Oracle Shortest-Path | -- | -- | -- | -- | -- | -- | -- | 100 | 100 | 100 | -- | -- | -- |
| LeWM (SIGReg) | **21.7** | **8.2** | 1.0 | 16.7 | -16.8 | -105.5 | -238.0 | 0 | 0 | 0 | 0 | 21.7 | 12.0 s |
| Visual GRU-JEPA | 13.7 | -15.8 | -2.3 | 28.5 | 8.7 | 0.7 | 2.4 | 0 | 0 | 0 | 0 | 13.7 | 11.9 s |
| Bundle (Frozen/CEM) | 2.0 | -5.3 | -13.3 | 3.5 | -4.7 | 3.6 | 0.8 | 0 | 0 | 0 | 0 | 2.0 | 36.0 s |
| Bundle (Bellman+Adapt) | 2.0 | -5.3 | -13.3 | 3.5 | -4.7 | 3.6 | 0.8 | 0 | 0 | 0 | 13.7 | 2.0 | 36.0 s |

## Observations

- **No arm navigates.** All four arms score 0% on CrossNav, DoorT1 and DoorT2, while the oracle scores 100%.
- **The bundle has the weakest representation here.** PosR2 is 2.0 against LeWM's 21.7, despite a healthy sphere PMI (2.87 bits). Like the v3/v4 Two-Room failures, its belief is predictive of something other than pose.
- **Torchlight leakage is lowest for the bundle,** at 3.5 against 16.7 for LeWM and 28.5 for GRU-JEPA. But with PosR2 at 2%, the representation mostly carries neither torchlight nor pose.
- **All representations are weak at this budget.** The best PosR2 is 21.7, and YawR2 and AliasR2 are near zero or negative everywhere.
- **The two bundle rows are identical** apart from 13.7 adaptation edits and RetentionR2 2.03 vs 2.05.
- This is a single seed.

## HTML replay (`results/minidoom-s0/minidoom_demo.html`)

- **File:** a self-contained 4.4 MB page. It holds embedded raw 64x64 RGB frames as base64, plus canvas drawing code.
- **No outside access:** no external scripts, links, fetches or storage.
- **Content:** it replays two 66-step episodes, Trial 1 and Trial 2 of the blast-door task, for the Bellman+Adapt bundle ("Ours") and LeWM.
- **Outcome:** in both trials neither agent reaches the exit (`ours_ok = false`, `lewm_ok = false`). The bundle makes 15 and 31 edge cuts, and its peak surprise is 4.3 and 4.7 nats.
- **Badges and table:** these report the outcome correctly ("ROUTING" / "STALLED", 0% everywhere).
- **Subtitle needs correcting:** the static subtitle says "Watch AdaptiveBundle ... reroute via Log-Bellman while LeWorldModel stalls", which this run does not show.
