# Sphere-WM

**Curved World Models with Riemannian Latent Planning and Zero-Gradient Surgery**

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(24%20pp)-1B365D?style=for-the-badge)](paper/main.pdf)
[![Zenodo DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25522652-2D6A4F?style=for-the-badge)](https://doi.org/10.5281/zenodo.25522652)
[![Project Page](https://img.shields.io/badge/Project%20Page-Live%20Rollouts%20%26%2094s%20Film-0E7C7B?style=for-the-badge)](https://william-muskus.github.io/sphere-wm/)
[![Live 3D MiniDoom Demo](https://img.shields.io/badge/Play%20Live%203D%20Demo-60%20FPS%20in%20Browser-C0392B?style=for-the-badge)](https://william-muskus.github.io/sphere-wm/doom-jepa/)

> **Premise.** Flat Euclidean latent vectors force discrete topology, multimodal contact branches, sensory likelihoods, continuous kinematics, and language operators to collide inside a single inner product. **Sphere-WM** lifts world state onto a curved **Principal Bundle** $\mathcal{M} = S^{S-1}(2) \times \mathbb{R}^f$ under the Fisher-Rao square-root isometry $u_i = 2\sqrt{p_i}$ ($\|u\|_2 = 2$), unifying natural-gradient filtering, collapse-immune self-normalized density ratios, exact Bellman geodesics, additive multimodal sensor fusion ($\sum_m \log r_s^{(m)}$), $O(BDr)$ Woodbury-Cayley $\mathrm{SO}(D)$ language gauges, self-gated orthogonal Procrustes rollout refinement, and sub-millisecond zero-gradient online edge surgery—with **zero per-task tuning**.

<p align="center">
  <a href="https://william-muskus.github.io/sphere-wm/#rollouts">
    <img src="docs/gifs/rollout_mosaic.gif" alt="Sphere-WM Live Closed-Loop Rollouts (2D & 3D MuJoCo)" width="100%" />
  </a>
  <br />
  <em><strong>Live Closed-Loop Rollouts from Final Checkpoints (0% episode overlap, 0 robot pretraining, native FPS):</strong> Two-Room (100%), 3D OGBench Cube (100%), 3D DMControl Reacher (100% LH), LIBERO-10 Task 1 Basket (100%), Task 2 Stove+Moka (100%), and Task 9 Mug+Microwave (90%). <a href="https://william-muskus.github.io/sphere-wm/#rollouts">Watch full HD MP4s →</a></em>
</p>

<p align="center">
  <a href="https://william-muskus.github.io/sphere-wm/doom-jepa/">
    <img src="docs/gifs/minidoom_surgery.gif" alt="Live 60-FPS 3D MiniDoom JEPA Zero-Gradient Blast-Door Surgery" width="100%" />
  </a>
  <br />
  <em><strong>Zero-Gradient Online Fisher-Rao Edge Surgery (&lt;0.1 ms, 0 grad steps):</strong> Real 73,758-param PyTorch weights running live in the browser — slamming the North blast door mid-run triggers surprise detection, edits the Radius-2 sphere in place, and reroutes around the South Service Tunnel. <a href="https://william-muskus.github.io/sphere-wm/doom-jepa/">Play live in your browser →</a></em>
</p>

---

## Headline Results (Paper 1 — `Sphere-WM`)

| Benchmark Suite | Protocol & Parity | Reference Baselines | **Sphere-WM (Ours)** | Key Gain |
| :--- | :--- | :--- | :--- | :--- |
| **`stable-worldmodel`** (4 tasks, $224^2$ pixels, $n=900$) | Unified 10-ep `cos10`, `overlap=0` | Meta LeWM 10-ep: `85.75%` (9k ro)<br>INTACT 1-ep GA: `96.65%` (384 ro) | **`99.00%`** FULL (384 ro)<br>**`97.75%`** Fast (4–8 ro) · **`92.56%`** All-9 | **`+13.25 pts`** vs. LeWM (`+2.35` vs. INTACT); Fast uses **`1,125–2,250×`** fewer rollouts |
| **Frozen `INTACT e5` Drop-In** ($n=900$) | Zero backbone weight changes | Official GoalMSE: `79.62%` | **`82.00%`** (`M=1`) / **`86.00%`** (`+M4` Fast) | Paired McNemar **`48/10`** ($p = 4.5 \times 10^{-7}$) |
| **`CleanJepa Grid9`** (L0–L5, $n=300$) | Official 3rd-party diagnostic exam | DINO-WM (DINOv2): `66.00%`<br>INTACT CEM: `54.00%` · LeWM: `49.33%` | **`89.00%`** FULL (`388` avg ro)<br>**`78.00%`** Fast (`4–8` ro) | **`+23.00 pts`** vs. DINO-WM (`100%` L0/L1/L5, `92%` L2, `70%` L3 Push) |
| **3D MuJoCo `LIBERO-10`** ($n=100$ held-out) | 20-shot controlled / 40-demo 25M (10.3 min, 0 pretrain) | Same-budget V0: `56.0%`<br>OpenVLA (7B): `53.7%` · Octo: `51.1%` | **`60.0%`** (20-shot, `+45` on T8–9)<br>**`70.0%`** Fast (`69.0%` FULL; `70/90 = 77.8%` excl. Task 8 = `0%`) | **`+16.3 pts`** over 7B OpenVLA at **`280×`** fewer params & zero pretraining |
| **4-Modality Fusion & Live Blackout** ($n=900 + 50$) | 4-mod bunker + zero-retrain `LIBERO-10` 40% cam blackout | Flat concat: `65.1%` (`0%` dark surg)<br>Joint LIBERO blackout: `14.0%` | **`84.0%`** macro (**`71.7%`** dark surg)<br>**`36.0%`** live LIBERO blackout | **`+18.9 pts`** 4-mod ($p=2.9{\times}10^{-39}$, `0.14 ms`); **`+22.0 pts`** live blackout ($p=0.0192$) |
| **FAIR `bAbI` 1k Symbolic** ($n=3{,}000$) | Relation-indexed radius-2 sphere, 0 hardcoded parsers | Flat GRU (`149K`): `30.93%`<br>Flat Transformer (`162K`): `25.37%` | **`98.60%`** (`100` / `97.9` / `97.9`)<br>at **`~68K`** params (`2.4×` smaller) | **`+67.7 pts`** vs. GRU + **`0.0063 ms`** zero-gradient counterfactual text surgery |

---

## Live Interactive Companions

- **Project Page, 94s 1080p Explainer Film (Acts 00–08) & Real Closed-Loop Rollout Gallery:** [william-muskus.github.io/sphere-wm](https://william-muskus.github.io/sphere-wm/)
- **Play Live 3D MiniDoom JEPA in Your Browser (60 FPS):** [william-muskus.github.io/sphere-wm/doom-jepa/](https://william-muskus.github.io/sphere-wm/doom-jepa/) — runs real exported 73,758-param PyTorch weights directly in JavaScript (`~2–3 ms/step`), visualizing the $360^\circ$ retina, distractor-stripped causal subspace, Fisher-Rao sphere belief map, $M=4$ actor proposals, and live **`< 0.1 ms`** zero-gradient blast-door surgery.

---

## Drop-In on Any Frozen JEPA (Full Final System 2, Zero Retraining)

Want to plug the **full final Sphere-WM v1 System-2 architecture** directly onto your own frozen JEPA encoder + predictor with zero backbone weight changes? [`lewm_crown/sphere_wm_system2.py`](lewm_crown/sphere_wm_system2.py) wraps all five paper modules (`DynamicsSubspaceProjector` LP2, action-conditioned InfoNCE `FisherRaoSpherePlanner` on $S^{S-1}(2)$, IQE `FiberQuasimetricHead`, self-gated rank-16 $\mathrm{SO}(D)$ `RolloutSelfRefiner`, and `SphereBellmanObjective` $J_{\text{reach}}$ + `<0.05 ms` closed-form `adapt_on_surprise` surgery):

```python
import torch
from lewm_crown import SphereWMSystem2

# 1. Fit the full final System-2 stack post-hoc on harvested trajectories from ANY frozen JEPA
s2 = SphereWMSystem2(latent_dim=D, act_dim=A, n_states=64, k_dyn=32, rank_k=16)
info = s2.fit(z_trajs, act_trajs, z_pred_rollouts=z_pred_r, z_true_rollouts=z_true_r)

# 2. Plan with Bellman geodesic waypoints + self-gated SO(D) Procrustes + coupled Sphere/Fiber J_reach
z_wp, v_norm = s2.propose_waypoint(z_cur, z_goal, k_steps=3)
costs = s2.score_rollouts(cand_traj, z_goal)  # (B, S_cand) first-hitting costs
# b_post, b_pred = s2.belief_step(b_prev, z_obs, act_t, is_blackout=cam_dead)  # Prop 4: log r_s(0) = 0
# adapted, ms = s2.observe_and_adapt(z_obs, act_t, is_blackout=cam_dead)       # K-step 0-grad u(a) surgery
```

*(Need a single-file lightweight version with zero imports beyond `torch`? See [`lewm_crown/sphere_geometry.py`](lewm_crown/sphere_geometry.py) and [`CleanJepa` PR #277](https://github.com/HappyFox001/CleanJepa/pull/277).)*

---

## Repository Structure

```text
lewm_crown/              # Sphere-WM: full System-2 drop-in (sphere_wm_system2.py), System-1 M=4 actor + SADL,
                         #   action-conditioned Fisher-Rao sphere HMM + Bellman geodesics, IQE fiber quasimetric,
                         #   Platonic SO(D) refiner, Woodbury-Cayley gauge, online surgery, multimodal fusion,
                         #   symbolic bAbI, Real Doom (ViZDoom), & benchmark harnesses
notebooks/               # 1-click Colab H100/A100/G4 notebooks for Phase 1 SWM, Grid9, Phase 2 MuJoCo, & Real Doom
paper/                   # LaTeX source (main.tex, references.bib, 7 figures) & compiled 24-page main.pdf
docs/                    # GitHub Pages site, 94s 1080p film_v3.mp4, docs/videos/ rollouts, & 3D MiniDoom demo
minidoom_env.py          # 64x64 first-person 3D raycasted MiniDoom bunker simulator
results/                 # Committed JSON verification artifacts (3-seed surgery, 4-mod, LIBERO blackout, bAbI, Qwen)
tests/                   # 78/78 cross-platform PyTorch unit & mathematical invariant tests
REPRODUCIBILITY.md       # Complete Table 1–9 & Figure 1–7 reproduction map (commands, notebooks, JSONs)
```

---

## Quickstart & Reproduction

> For the complete table-by-table and figure-by-figure reproduction guide (Tables 1–9, Figures 1–7, hardware budgets, and pinned dependencies), see **[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)**.

### 1. Install & Run the Verified Unit & Invariant Suite
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run all 78/78 cross-platform PyTorch unit & mathematical invariant tests (Linux/CUDA, macOS, or CPU):
pytest -v tests/
```

### 2. Reproduce Any Benchmark Suite
- **Phase 1 (`stable-worldmodel` $224^2$, 10-epoch `cos10` & zero-retrain `INTACT e5`):** open [`notebooks/train_colab_h100.ipynb`](notebooks/train_colab_h100.ipynb) or run:
  ```bash
  python -u -m lewm_crown.swm_sphere_intact --mode train --dataset tworoom --epochs 10
  python -u -m lewm_crown.swm_sphere_intact --mode eval --dataset tworoom --checkpoint <ckpt.pt>
  ```
- **Independent Third-Party `CleanJepa Grid9` (L0–L5):** open [`notebooks/bench_grid9_cleanjepa.ipynb`](notebooks/bench_grid9_cleanjepa.ipynb) or run:
  ```bash
  python -u -m lewm_crown.bench_grid9_cleanjepa --device cuda --record-videos
  ```
- **Phase 2 (3D MuJoCo `open_solved_jepa`: `bidir3d`, `bimanual`, `LIBERO-10`, & 40% Camera Blackout):** open [`notebooks/bench_open_solved_phase2.ipynb`](notebooks/bench_open_solved_phase2.ipynb) or run:
  ```bash
  python -u -m lewm_crown.bench_open_solved_phase2 --suite libero10 --osj-repo /path/to/open_solved_jepa
  python -u -m lewm_crown.bench_multimodal_fusion --mode libero --checkpoint <ckpt.pt> --osj-repo /path/to/open_solved_jepa
  ```
- **4-Modality Additive Fusion & Official FAIR `bAbI` 1k Symbolic Reasoning:**
  ```bash
  python -u -m lewm_crown.bench_multimodal_fusion --mode synthetic
  python -u -m lewm_crown.bench_text_babi --seed 1
  ```

### 3. Committed Verification JSONs (Cited in Paper Appendix A)
- 3-seed $64{\times}64$ distractor probe & online surgery: [`results/v6-64x64-surgery-s0.json`](results/v6-64x64-surgery-s0.json) (and `s1`, `s2`)
- 3-seed 4-modality additive Fisher-Rao fusion ($n=900$): [`results/multimodal-fusion-s012/multimodal_fusion_4mod.json`](results/multimodal-fusion-s012/multimodal_fusion_4mod.json)
- Zero-retrain real-MuJoCo `LIBERO-10` 40% camera blackout ($n=50$): [`results/libero10_multimodal_blackout.json`](results/libero10_multimodal_blackout.json)
- Official FAIR `bAbI` 1k ($n=3{,}000$) & counterfactual text surgery: [`results/text-babi-s0/babi_text_results.json`](results/text-babi-s0/babi_text_results.json)
- 60s CPU `Qwen2.5-0.5B` open-loop probe: [`results/llm-tokens-qwen25-s0/qwen25_token_worldmodel_results.json`](results/llm-tokens-qwen25-s0/qwen25_token_worldmodel_results.json)

---

## Citation

```bibtex
@misc{muskus2026spherewm,
  title     = {Sphere-WM: Curved World Models with Riemannian Latent Planning and Zero-Gradient Surgery},
  author    = {William Muskus},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25522652},
  url       = {https://doi.org/10.5281/zenodo.25522652}
}
```
