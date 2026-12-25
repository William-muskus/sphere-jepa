# Reproducibility Guide — `Sphere-WM`

This guide maps **every table, figure, theorem invariant, and interactive companion** in [`paper/main.pdf`](paper/main.pdf) to its exact reproduction command, 1-click Colab notebook, pinned upstream dependency, hardware budget, and committed raw JSON artifact.

---

## 1. Environment Setup & Unit/Invariant Tests

```bash
git clone https://github.com/William-muskus/sphere-wm.git
cd sphere-wm
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Verify all 78/78 cross-platform PyTorch unit & mathematical invariant tests
# (Proposition 1 Fisher-Rao isometry & collapse immunity, Proposition 2 dual-proposal monotonicity,
#  Proposition 3 O(BDr) Woodbury-Cayley SO(D) orthogonality, Proposition 4 additive blackout fusion,
#  Proposition 5 causal subspace annihilation, Platonic Procrustes, & online surgery):
pytest -v tests/
```

---

## 2. Table-by-Table Reproduction Map (Tables 1–9)

| Paper Table | Benchmark & Scope | Exact Reproduction Command / 1-Click Notebook | Hardware & Wall Time | Committed Raw JSON / Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Table 1** | **Phase 1 `stable-worldmodel`** ($224^2$, 4 tasks, 9 protocols, $n=900$, 10-ep `cos10` + 1-ep `constlr`) | **1-click Colab:** [`notebooks/train_colab_h100.ipynb`](notebooks/train_colab_h100.ipynb) (Cells 1–4, `LR_SCHEDULE="cosine"`, `EPOCHS=10`)<br>**CLI:** `python -u -m lewm_crown.swm_sphere_intact --mode train --dataset <tworoom\|pusht\|reacher\|cube> --epochs 10 --batch-size 256 --lr 5e-4 --warmup-steps 200 --sigreg-weight 0.02 --sigreg-proj 1024 --sadl-weight 1.0 --phys-weight 0.10 --goal-weight 0.05` then `--mode eval` | 1× NVIDIA H100 / A100 / G4 (~0.5–4 h/task; 1-ep ~15–30 min/task) | Pins `galilai-group/stable-worldmodel@21446f1` + public HF `quentinll/lewm-*` datasets; strict `overlap_eps=0`. |
| **Table 2** | **Zero-Training Drop-In Transfer onto Frozen `INTACT-JEPA e5`** ($n=900$, `M=1` & `+M4`) | **1-click Colab:** [`notebooks/train_colab_h100.ipynb`](notebooks/train_colab_h100.ipynb) (auto-downloads `zju3dv/INTACT-JEPA` `paper-e5-goal-v1`)<br>**CLI:** `python -u -m lewm_crown.swm_sphere_intact --mode eval --dataset <task> --checkpoint <e5.pt>` | 1× CUDA GPU (~10 min/task, zero backbone training) | Bit-exact remapper (`missing_stage1_keys=0`); paired McNemar `48/10` ($p=4.5{\times}10^{-7}$). |
| **Table 3** | **Independent `CleanJepa Grid9` Leaderboard** (L0–L5, $n=300$, `seed=0`) | **1-click Colab:** [`notebooks/bench_grid9_cleanjepa.ipynb`](notebooks/bench_grid9_cleanjepa.ipynb)<br>**CLI:** `python -u -m lewm_crown.bench_grid9_cleanjepa --device cuda --epochs 10 --batch-size 256 --seed 0` | 1× CUDA GPU or Apple Silicon MPS (~8 min/level) | Requires `HappyFox001/CleanJepa`; auto-fetches HF `CleanJepa/grid9-l0-empty`–`l5-wind`. |
| **Table 4** | **Phase 2 Controlled 3D MuJoCo Suite** (`bidir3d`, 14-DoF `bimanual`, 20-shot `LIBERO-10`) | **1-click Colab:** [`notebooks/bench_open_solved_phase2.ipynb`](notebooks/bench_open_solved_phase2.ipynb) (Cells 1–3)<br>**CLI:** `python -u -m lewm_crown.bench_open_solved_phase2 --suite <bidir3d\|bimanual\|libero10> --osj-repo /path/to/open_solved_jepa --train-demos 20 --steps 2000 --seed 0` | 1× CUDA GPU w/ EGL (~15 min total) | Pins `mujoco==3.3.7`, `robosuite==1.4.1`, `vanwayplus/open_solved_jepa`, `google/siglip-base-patch16-224`. |
| **Table 5** | **Unthrottled 3D `LIBERO-10`** (40 demos, 8k steps, $n=100$ held-out `demo_40..49`) | **1-click Colab:** [`notebooks/bench_open_solved_phase2.ipynb`](notebooks/bench_open_solved_phase2.ipynb) (Cell 4)<br>**CLI:** `python -u -m lewm_crown.bench_open_solved_phase2 --suite libero10 --osj-repo /path/to/open_solved_jepa --train-demos 40 --steps 8000 --eval-episodes 10 --seed 0` | 1× NVIDIA G4 / A100 (10.3 min train + ~6 min eval) | Strictly held-out `demo_40..49`; zero robot pretraining (25M params). |
| **Table 6** | **3-Seed $64{\times}64$ Distractor Probes & Online Bricked-Doorway Surgery** ($n=96$) | **Standalone CLI (no external repos):**<br>`for s in 0 1 2; do python -u -m lewm_crown.bench_intact_sphere --seed $s --img-size 64 --train-steps 600 --n-eval 32 --out-json results/v6-64x64-surgery-s${s}.json; done` | CPU, MPS, or CUDA (~3 min/seed on GPU/MPS) | [`results/v6-64x64-surgery-s0.json`](results/v6-64x64-surgery-s0.json), [`s1`](results/v6-64x64-surgery-s1.json), [`s2`](results/v6-64x64-surgery-s2.json) |
| **Table 7** | **4-Modality Additive Fusion ($n=900$) & Zero-Retrain `LIBERO-10` 40% Camera Blackout ($n=50$)** | **4-Mod Standalone CLI:** `python -u -m lewm_crown.bench_multimodal_fusion --mode synthetic`<br>**LIBERO Blackout CLI (Colab Cell 6):** `python -u -m lewm_crown.bench_multimodal_fusion --mode libero --checkpoint <libero_40d8k.pt> --osj-repo /path/to/open_solved_jepa --train-demos 40 --eval-episodes 5` | 4-mod: CPU/GPU (~2 min)<br>LIBERO blackout: 1× CUDA GPU (~8 min, zero retrain) | [`results/multimodal-fusion-s012/multimodal_fusion_4mod.json`](results/multimodal-fusion-s012/multimodal_fusion_4mod.json)<br>[`results/libero10_multimodal_blackout.json`](results/libero10_multimodal_blackout.json) |
| **Table 8** | **Official FAIR `bAbI` 1k Multi-Hop & Spatial Pathfinding** ($n=3{,}000$) + Counterfactual Text Surgery | **Standalone CLI:**<br>`python -u -m lewm_crown.bench_text_babi --seed 1` | CPU, MPS, or CUDA (~8 min CPU) | [`results/text-babi-s0/babi_text_results.json`](results/text-babi-s0/babi_text_results.json) (auto-fetches HF `Muennighoff/babi`; `--seed 1` deterministically reproduces `100.0%` T1, `100.0%` T2, and `100.0%` T19 at default `--epochs 45` [`97.4%` at `--epochs 25`]; note Task 19 end-to-end Bellman symmetry breaking remains seed-sensitive across random inits). |
| **Table 9** *(App. A)* | **Zero-Retrain Rollout Pareto & Contact Trust-Region Sensitivity** (`Push-T` & `Cube` LH) | **1-click Colab:** [`notebooks/train_colab_h100.ipynb`](notebooks/train_colab_h100.ipynb) (Cell 6, `RUN_ROLLOUT_SWEEP=True`, sweeps `4/64/384/1024` ro & tight/default/loose TR on frozen `cos10` ep10) | 1× CUDA GPU (~35 min total, zero retraining) | Sweeps `--contact-std-scale` $\in \{0.30, 0.48, 0.70\}$ and `--action-prior-reg` $\in \{0.40, 0.15, 0.05\}$. |
| *Limitation #4* | **60s CPU `Qwen2.5-0.5B-Instruct` Open-Loop Probe** (`WikiText-2` & `GSM8K`) | **Standalone CLI:** `python -u -m lewm_crown.bench_llm_tokens --device cpu --seed 0` | CPU (~60 s) | [`results/llm-tokens-qwen25-s0/qwen25_token_worldmodel_results.json`](results/llm-tokens-qwen25-s0/qwen25_token_worldmodel_results.json) |

---

## 3. Figures, Paper PDF, Live 3D MiniDoom Demo & Rollout Videos

- **Compile the 24-page manuscript ([`paper/main.pdf`](paper/main.pdf)):**
  ```bash
  cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
  ```
- **Regenerate vector Figures 1–4 & 6:**
  ```bash
  python -u paper/generate_figures.py
  ```
- **Regenerate real-frame paired Bricked-Doorway Filmstrip (Figure 5):**
  ```bash
  python -u paper/generate_qualitative_filmstrip.py
  ```
- **Record closed-loop 2D/3D MuJoCo MP4 rollouts (Figure 7 & `docs/videos/`):**
  Run Cell 5 of [`notebooks/train_colab_h100.ipynb`](notebooks/train_colab_h100.ipynb) (`lewm_crown.record_eval_videos --mode swm`) and Cell 5 of [`notebooks/bench_open_solved_phase2.ipynb`](notebooks/bench_open_solved_phase2.ipynb) (`--mode libero`). The recorded H.264 rollouts are already committed in [`docs/videos/`](docs/videos/).
- **Retrain & rebuild the 60-FPS Browser 3D MiniDoom JEPA Demo ([`docs/doom-jepa/index.html`](docs/doom-jepa/index.html)):**
  ```bash
  python -u paper/train_export_doom_jepa.py   # trains real 73,758-param PyTorch weights -> docs/doom-jepa/weights.json
  python -u paper/build_doom_jepa_html.py     # embeds weights into self-contained docs/doom-jepa/index.html
  node paper/verify_doom_jepa_js.mjs          # verifies exact JS inference + <0.1 ms blast-door surgery
  ```
