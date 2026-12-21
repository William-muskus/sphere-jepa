#!/usr/bin/env python3
"""Generate publication-ready arXiv vector figures for Sphere-JEPA (v1).

Every single plotted value is sourced directly from verified repository JSONs
and docs/PAPER_LEDGER.md (zero fabricated or extrapolated numbers).
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean publication-grade matplotlib styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

NAVY = "#1B365D"
TEAL = "#0E7C7B"
CORAL = "#D95F02"
CRIMSON = "#B83A3A"
PURPLE = "#6B4C9A"
SLATE = "#6C757D"
LIGHT_BG = "#F5F7FA"
GOLD = "#C89D28"


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT_DIR / f"{stem}.png", bbox_inches="tight", pad_inches=0.06, dpi=220)
    plt.close(fig)
    print(f"Saved {OUT_DIR / (stem + '.pdf')}")


# ---------------------------------------------------------------------------
# Figure 1: Unified Sphere-INTACT Architecture Diagram
# ---------------------------------------------------------------------------
def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(10.6, 4.55))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 4.55)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#FFFFFF", ec=NAVY, lw=1.3, title_color=NAVY, fontsize=7.5, body_color="#222222"):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(p)
        ax.text(
            x + w / 2, y + h - 0.14, title,
            ha="center", va="top", fontsize=fontsize + 0.4,
            fontweight="bold", color=title_color,
        )
        if body:
            ax.text(
                x + w / 2, y + (h - 0.25) / 2, body,
                ha="center", va="center", fontsize=fontsize - 0.3,
                color=body_color, linespacing=1.28,
            )

    def arrow(x1, y1, x2, y2, color="#333333", lw=1.3, rad=0.0, ls="-"):
        a = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=5,head_width=3.2",
            connectionstyle=f"arc3,rad={rad}",
            color=color, linewidth=lw, linestyle=ls,
        )
        ax.add_patch(a)

    # Outer grouping panels
    p_s1 = FancyBboxPatch((0.12, 0.16), 6.32, 1.92, boxstyle="round,pad=0.05,rounding_size=0.12",
                          facecolor="#EEF3F9", edgecolor=NAVY, linewidth=1.1, linestyle="--")
    ax.add_patch(p_s1)
    ax.text(0.24, 1.99, "System 1: Calibrated Causal JEPA & Multimodal Actor (19.3M–25M params)",
            fontsize=8.0, fontweight="bold", color=NAVY, va="top")

    p_s2 = FancyBboxPatch((0.12, 2.40), 6.32, 1.98, boxstyle="round,pad=0.05,rounding_size=0.12",
                          facecolor="#EDF7F6", edgecolor=TEAL, linewidth=1.1, linestyle="--")
    ax.add_patch(p_s2)
    ax.text(0.24, 4.29, "System 2: Principal-Bundle Geometry S(2) × ℝᶠ (Zero Backbone Drift)",
            fontsize=7.8, fontweight="bold", color=TEAL, va="top")

    p_ver = FancyBboxPatch((6.76, 0.16), 3.70, 4.22, boxstyle="round,pad=0.05,rounding_size=0.12",
                           facecolor="#FDF6EE", edgecolor=CORAL, linewidth=1.1, linestyle="--")
    ax.add_patch(p_ver)
    ax.text(6.88, 4.29, "Unified Self-Gated Verification",
            fontsize=8.0, fontweight="bold", color=CORAL, va="top")

    # System 1 boxes
    box(0.28, 0.30, 1.78, 1.42,
        "1. Encoder + SADL",
        "ViT-Tiny/14 or ResNet18\n+ SIGReg(1024)\n+ Demand-Supply SADL\n(q_min=0.15 floor)",
        fc="#FFFFFF", ec=NAVY)

    box(2.30, 0.30, 1.94, 1.42,
        "2. Causal Predictor",
        "ARPredictor f(z, a)\n+ Platonic Refiner\n(rank-16 SO(k), self-\ngated mse_ratio < 0.85)",
        fc="#FFFFFF", ec=NAVY)

    box(4.48, 0.30, 1.80, 1.42,
        "3. M=4 Causal Actor",
        "GMM M=4 + prev a_{t-1}\n8-frame exact clips\n4 batched branches\n(Direct-M4: 4 rollouts)",
        fc="#FFFFFF", ec=NAVY)

    # System 2 boxes
    box(0.28, 2.56, 1.78, 1.44,
        "4. Causal Subspace",
        "Closed-form LP2\n(0.05s, act_w=3.0)\nStrips exogenous\nlight / orb distractors",
        fc="#FFFFFF", ec=TEAL, title_color=TEAL)

    box(2.30, 2.56, 1.94, 1.44,
        "5. Fisher-Rao Sphere",
        "Radius-2 ||u||_2=2 HMM\nAdditive Sum_m log r_s^(m)\nBellman V*(s) + Fiber\n0-Grad Edge Surgery",
        fc="#FFFFFF", ec=TEAL, title_color=TEAL)

    box(4.48, 2.56, 1.80, 1.44,
        "6. Waypoints & Gauge",
        "Dual z_goal U z_wp\nPhase Memory (LIBERO)\nO(BDr) Cayley SO(D)\nRelation Sphere (bAbI)",
        fc="#FFFFFF", ec=TEAL, title_color=TEAL)

    # Right Verification panel boxes
    box(6.94, 2.68, 3.34, 1.32,
        "7. Unsupervised Self-Gating",
        "Excess geo_trust = max(sph, fib) in [0, 1]\n"
        "• Waypoints ON iff sph_trust >= 0.45\n"
        "• Platonic ON iff val mse_ratio < 0.85\n"
        "• Contact Trust-Region iff geo_trust < 0.45",
        fc="#FFFFFF", ec=CORAL, title_color=CORAL, fontsize=7.3)

    box(6.94, 1.28, 3.34, 1.16,
        "8. Monotonic Plan Arbitration",
        "Mode 1 — Fast (Direct-M4+WP+Pl, 4–8 ro):\n"
        "  Batched scoring of z_goal U z_wp modes\n"
        "Mode 2 — FULL (Guarded-A, 384 ro):\n"
        "  std=0.12 + 0.15||a - a_ref||^2 on contact",
        fc="#FFFFFF", ec=CORAL, title_color=CORAL, fontsize=7.3)

    box(6.94, 0.30, 3.34, 0.74,
        "Executed Plan / Action Chunk  a_{t:t+H}",
        "Pixels · 3D Robots · 4-Modality · Symbolic Text",
        fc=NAVY, ec=NAVY, title_color="#FFFFFF", fontsize=7.3, body_color="#DCE8F8")

    # Arrows
    arrow(2.06, 1.01, 2.30, 1.01, color=NAVY)
    arrow(4.24, 1.01, 4.48, 1.01, color=NAVY)
    arrow(1.17, 1.72, 1.17, 2.56, color=TEAL)
    arrow(2.06, 3.28, 2.30, 3.28, color=TEAL)
    arrow(4.24, 3.28, 4.48, 3.28, color=TEAL)
    # Waypoint handoff S2 -> S1 actor
    arrow(5.38, 2.56, 5.38, 1.72, color=TEAL, lw=1.6)
    ax.text(5.48, 2.24, "z_wp / m_t", fontsize=7.2, fontweight="bold", color=TEAL, va="center",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.9))
    # S2 -> Self-gating
    arrow(6.28, 3.34, 6.94, 3.34, color=CORAL)
    # S1 -> Arbitration
    arrow(6.28, 1.01, 6.94, 1.76, color=NAVY, rad=0.12)
    # Self-gating -> Arbitration -> Output
    arrow(8.61, 2.68, 8.61, 2.44, color=CORAL)
    arrow(8.61, 1.28, 8.61, 1.04, color=CORAL)

    _save(fig, "fig1_architecture")


# ---------------------------------------------------------------------------
# Figure 2: Phase 1 SWM Ablation Ladder & Rollout Pareto Frontier
# ---------------------------------------------------------------------------
def make_fig2_swm_benchmark() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.95), gridspec_kw={"width_ratios": [1.15, 1.05]})

    arms_exact = [
        "Direct\n(0 ro)",
        "Guarded-A\nMSE (384 ro)",
        "Direct-M4\n(4 ro)",
        "Fast (Ours)\n(4–8 ro)",
        "FULL (Ours)\n(384 ro)",
    ]
    std_exact = [93.25, 99.00, 97.50, 97.75, 99.00]
    long_exact = [83.75, 83.25, 84.00, 85.00, 84.50]
    all9_exact = [89.22, 91.56, 91.22, 92.00, 92.56]

    x = np.arange(len(arms_exact))
    w = 0.25
    b1 = ax1.bar(x - w, std_exact, w, label="Standard Macro (n=400)", color=NAVY, edgecolor="white", lw=0.5)
    b2 = ax1.bar(x, long_exact, w, label="Long-Horizon Macro (n=400)", color=TEAL, edgecolor="white", lw=0.5)
    b3 = ax1.bar(x + w, all9_exact, w, label="All-9 Pooled incl. Cross (n=900)", color=CORAL, edgecolor="white", lw=0.5)

    ax1.axhline(85.75, color=SLATE, linestyle="--", linewidth=1.0, label="Meta LeWM 10-ep Std Ref (85.75%)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.55, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=6.5, color="#222222")

    ax1.set_xticks(x)
    ax1.set_xticklabels(arms_exact, fontsize=7.4)
    ax1.set_ylim(74, 104)
    ax1.set_ylabel("Success Rate (%)")
    ax1.set_title("(a) Phase 1 Unified 10-Epoch cos10 Ablation (n = 900, ov = 0)")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="lower center", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=6.6)

    # Panel B: Standard 4-Task Macro (n=400) vs Rollouts/Step with zero text overlaps
    pts_std = [
        (9000, 85.75, "Meta LeWM 10-ep\n(9,000 ro)", SLATE, "s", -10, 12, "right"),
        (1, 90.00, "INTACT e5 Direct\n(0 ro)", "#5D6D7E", "o", 8, -8, "left"),
        (384, 96.65, "INTACT 1-ep GA\n(384 ro, 96.7%)", "#5D6D7E", "o", 10, -2, "left"),
        (6, 94.00, "Sphere-JEPA 1-ep Fast\n(4–8 ro; 94.0%)", PURPLE, "D", 4, -18, "left"),
        (6, 97.75, "Sphere-JEPA Fast (Ours)\n(4–8 ro; 97.8% Std / 85.0% Long)", CORAL, "*", 10, 2, "left"),
        (384, 99.00, "Sphere-JEPA FULL (Ours)\n(384 ro; 99.0% Std / 92.6% All-9)", CRIMSON, "P", -10, 11, "right"),
    ]
    ax2.set_xscale("log")
    for ro, sc, lbl, col, mk, dx, dy, ha in pts_std:
        sz = 145 if mk == "*" else 78
        ax2.scatter([ro], [sc], c=col, marker=mk, s=sz, zorder=5, edgecolors="white", linewidths=0.6)
        ax2.annotate(
            lbl, (ro, sc), xytext=(dx, dy), textcoords="offset points",
            fontsize=6.7, color=col if col in (CORAL, CRIMSON, PURPLE) else "#333333",
            fontweight="bold" if mk in ("*", "P") else "normal",
            ha=ha, va="center",
        )

    ax2.annotate(
        "1,125–2,250× fewer rollouts\n+12.0 pts vs 10-ep LeWM",
        xy=(6.8, 97.50), xytext=(1250, 91.2),
        fontsize=7.1, fontweight="bold", color=CORAL, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF6EE", edgecolor=CORAL, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2, connectionstyle="arc3,rad=0.06"),
    )
    ax2.set_xlim(0.6, 22000)
    ax2.set_ylim(84.4, 102.2)
    ax2.set_xticks([1, 4, 10, 100, 384, 9000])
    ax2.set_xticklabels(["0–1", "4", "10", "100", "384", "9,000"])
    ax2.set_xlabel("Imagined Predictor Rollouts per Step (log scale)")
    ax2.set_ylabel("4-Task Standard Macro (%)")
    ax2.set_title("(b) Rollout Efficiency Pareto Frontier (n = 400)")
    ax2.grid(True, which="major", linestyle=":", alpha=0.45)

    fig.tight_layout(w_pad=1.8)
    _save(fig, "fig2_swm_benchmark")


# ---------------------------------------------------------------------------
# Figure 3: Phase 2 Controlled 20-Shot Ablation & LIBERO-10 Max-Potential
# ---------------------------------------------------------------------------
def make_fig3_phase2_libero() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.95), gridspec_kw={"width_ratios": [1.0, 1.25]})

    arms = [
        "V0\n(Baseline)",
        "V0 + S2\n(0 retrain)",
        "M=4 Only\n(No S2/Gauge)",
        "S2+Gauge+M4\n(4 ro)",
        "FULL\n(Ours)",
    ]
    overall = [56.0, 55.0, 46.0, 59.0, 60.0]
    x = np.arange(len(arms))
    colors = [SLATE, "#5D8AA8", "#B0BEC5", TEAL, CORAL]
    bars = ax1.bar(x, overall, width=0.56, color=colors, edgecolor="white", lw=0.8)
    for bar, v in zip(bars, overall):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.0f}%",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#222222")

    h_idx = [0, 1, 3, 4]
    h_vals = [25.0, 30.0, 40.0, 70.0]
    ax1.plot(h_idx, h_vals, color=NAVY, marker="D", markersize=6.2, lw=1.6, linestyle="--",
             label="Hardest Tasks 8–9 (25% → 70%, +45 pts)")
    for xi, hv in zip(h_idx, h_vals):
        off = -12 if xi in (0, 1, 3) else 7
        ax1.annotate(f"{hv:.0f}%", (xi, hv), xytext=(0, off), textcoords="offset points",
                     ha="center", fontsize=7.5, fontweight="bold", color=NAVY)

    ax1.axhline(23.3, color=CRIMSON, linestyle=":", lw=1.1, label="Published 4-Suite V0 Ref (23.3%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(arms, fontsize=7.5)
    ax1.set_ylim(0, 86)
    ax1.set_ylabel("Closed-Loop Success Rate (%)")
    ax1.set_title("(a) Controlled 20-Shot LIBERO-10 Ablation (n = 100)")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.9)

    tasks = [f"T{i}" for i in range(10)]
    dm4 = [10, 80, 70, 100, 80, 100, 80, 90, 0, 90]
    ga  = [50, 100, 100, 90, 50, 100, 60, 60, 0, 80]
    xt = np.arange(10)
    wt = 0.37
    ax2.bar(xt - wt / 2, dm4, wt, label="Fast / Direct-M4 (4 ro): 70.0% Macro", color=TEAL, edgecolor="white", lw=0.5)
    ax2.bar(xt + wt / 2, ga,  wt, label="FULL Guarded-A: 69.0% Macro", color=CORAL, edgecolor="white", lw=0.5)

    ax2.axhline(70.0, color=TEAL, linestyle="-", lw=1.2, alpha=0.85)
    ax2.axhline(53.7, color=NAVY, linestyle="--", lw=1.15, label="OpenVLA 7B (53.7%, 970k pretrain)")
    ax2.axhline(51.1, color=PURPLE, linestyle="-.", lw=1.05, label="Octo-Base (51.1%)")
    ax2.axhline(23.3, color=CRIMSON, linestyle=":", lw=1.05, label="Published V0 4-Suite (23.3%)")

    ax2.annotate("T8: Twin Moka Pots\n(0% — slot aliasing)",
                 xy=(8, 2.5), xytext=(7.8, 36),
                 fontsize=6.9, color=CRIMSON, fontweight="bold", ha="center",
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=CRIMSON, lw=0.65, alpha=0.95),
                 arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0))

    ax2.set_xticks(xt)
    ax2.set_xticklabels(tasks, fontsize=8.0)
    ax2.set_ylim(0, 134)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlabel("LIBERO-10 Long-Horizon Task Index (10 held-out eps/task)")
    ax2.set_ylabel("Success Rate (%)")
    ax2.set_title("(b) Unthrottled Max-Potential LIBERO-10 (25M, 10.3 min, n = 100)")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=6.6)

    fig.tight_layout(w_pad=1.6)
    _save(fig, "fig3_phase2_libero")


# ---------------------------------------------------------------------------
# Figure 4: Superadditive Platonic Synergy & 1.39 ms Online Surgery + Distractors
# ---------------------------------------------------------------------------
def make_fig4_mechanisms() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.75), gridspec_kw={"width_ratios": [1.05, 1.1]})

    v93_cr = json.loads((REPO / "results/v9.3-e5-tworoom-s0/swm_intact_eval_cross-room.json").read_text())

    def _sr(d, k):
        v = d[k]["metrics"]["success_rate"]
        return v * 100.0 if v <= 1.0 else v

    cats = ["GoalMSE\n(Baseline)", "+Platonic\nOnly", "+System 2\n(Hybrid+WP)", "+System 2\n& Platonic"]
    e5_vals = [
        _sr(v93_cr, "INTACT Guarded-A GoalMSE (128x3)"),
        _sr(v93_cr, "INTACT Guarded-A GoalMSE + Platonic (128x3)"),
        _sr(v93_cr, "Sphere-INTACT Guarded-A Hybrid + Waypoint (128x3, Ours)"),
        _sr(v93_cr, "Sphere-INTACT Guarded-A Hybrid + Waypoint + Platonic (128x3, Ours)"),
    ]
    x = np.arange(len(cats))
    cols = [SLATE, PURPLE, TEAL, CORAL]
    bars = ax1.bar(x, e5_vals, width=0.52, color=cols, edgecolor="white", lw=0.8)
    for idx_b, (bar, v) in enumerate(zip(bars, e5_vals)):
        y_off = -11 if idx_b == 1 else 1.5
        t_col = "white" if idx_b == 1 else "#222222"
        va = "top" if idx_b == 1 else "bottom"
        ax1.text(bar.get_x() + bar.get_width() / 2, v + (0 if idx_b == 1 else y_off) - (2.5 if idx_b == 1 else 0),
                 f"{v:.0f}%", ha="center", va=va, fontsize=8.3, fontweight="bold", color=t_col)

    ax1.axhline(63.0, color=NAVY, linestyle="--", lw=1.0, label="Additive Expectation (63%)")
    ax1.annotate("+8 pts Pure Synergy!\n(20/1, p = 2.1e-5;\n8.08× lower rollout MSE)",
                 xy=(3, 72.5), xytext=(1.95, 89.5),
                 fontsize=7.2, fontweight="bold", color=CORAL, ha="center", va="center",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF6EE", edgecolor=CORAL, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2))

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=7.8)
    ax1.set_ylim(0, 106)
    ax1.set_ylabel("Two-Room Cross-Room Success (%)")
    ax1.set_title("(a) Superadditive Platonic + System 2 Synergy (e5, n = 100)")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.0)

    # Panel B: 64x64 3-Seed Causal Subspace Distractor Elimination & Online Fisher-Rao Surgery (from JSONs!)
    seeds = [json.loads((REPO / f"results/v6-64x64-surgery-s{s}.json").read_text()) for s in (0, 1, 2)]

    metrics = ["Agent Pos\nR² (↑)", "Light Leak\nR² (↓)", "Moving Orb\nR² (↓)", "Bricked T1\nSucc. (↑)", "Bricked T2\nSucc. (↑)"]
    lewm_m = [
        statistics.mean(s["train"]["lewm_sigreg"]["probes"]["pos_r2"] * 100 for s in seeds),
        statistics.mean(s["train"]["lewm_sigreg"]["probes"]["light_r2"] * 100 for s in seeds),
        statistics.mean(s["train"]["lewm_sigreg"]["probes"]["orb_r2"] * 100 for s in seeds),
        statistics.mean(s["eval"]["bricked_t1"]["lewm_cem"]["success_rate"] * 100 for s in seeds),
        statistics.mean(s["eval"]["bricked_t2"]["lewm_cem"]["success_rate"] * 100 for s in seeds),
    ]
    intact_m = [
        statistics.mean(s["train"]["intact_unimodal"]["probes"]["pos_r2"] * 100 for s in seeds),
        statistics.mean(s["train"]["intact_unimodal"]["probes"]["light_r2"] * 100 for s in seeds),
        statistics.mean(s["train"]["intact_unimodal"]["probes"]["orb_r2"] * 100 for s in seeds),
        statistics.mean(s["eval"]["bricked_t1"]["intact_guarded"]["success_rate"] * 100 for s in seeds),
        statistics.mean(s["eval"]["bricked_t2"]["intact_guarded"]["success_rate"] * 100 for s in seeds),
    ]
    ours_m = [
        statistics.mean(s["train"]["sphere_intact"]["probes"]["sub_pos_r2"] * 100 for s in seeds),
        max(0.0, statistics.mean(s["train"]["sphere_intact"]["probes"]["sub_light_r2"] * 100 for s in seeds)),
        max(0.0, statistics.mean(s["train"]["sphere_intact"]["probes"]["sub_orb_r2"] * 100 for s in seeds)),
        statistics.mean(s["eval"]["bricked_t1"]["sphere_intact_dual"]["success_rate"] * 100 for s in seeds),
        statistics.mean(s["eval"]["bricked_t2"]["sphere_intact_dual"]["success_rate"] * 100 for s in seeds),
    ]

    x2 = np.arange(len(metrics))
    w2 = 0.25
    ax2.bar(x2 - w2, lewm_m, w2, label="LeWM (SIGReg)", color=SLATE, edgecolor="white", lw=0.5)
    ax2.bar(x2, intact_m, w2, label="INTACT (Guarded-A)", color="#5D8AA8", edgecolor="white", lw=0.5)
    b_o = ax2.bar(x2 + w2, ours_m, w2, label="Sphere-JEPA (Subspace + Surgery)", color=TEAL, edgecolor="white", lw=0.5)

    for bar, v in zip(b_o, ours_m):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=TEAL)

    ax2.axvline(2.5, color="#AAAAAA", linestyle="--", lw=0.8)
    ax2.text(1.0, 108, "Distractor Probes (×100)", ha="center", fontsize=7.4, fontweight="bold", color="#444444")
    ax2.text(3.5, 108, "Live Bricked Doorway (p=3.0e-8)", ha="center", fontsize=7.4, fontweight="bold", color=TEAL)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics, fontsize=7.4)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Score / R² × 100 (%)")
    ax2.set_title("(b) Causal Subspace & 1.39 ms Online Surgery (3 Seeds)")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="center right", bbox_to_anchor=(1.0, 0.72), frameon=True, facecolor="white", fontsize=6.9)

    fig.tight_layout(w_pad=1.6)
    _save(fig, "fig4_mechanisms")


# ---------------------------------------------------------------------------
# Figure 6: Cross-Modal Unification — 4-Modality Fusion & FAIR bAbI 1k
# ---------------------------------------------------------------------------
def make_fig6_multimodal_babi() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.85), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel A: 4-Modality Additive Fisher-Rao Fusion (900 paired episodes)
    mm = json.loads((REPO / "results/multimodal-fusion-s012/multimodal_fusion_4mod.json").read_text())
    cond_keys = [
        ("all_4_modalities", "All 4\nModalities"),
        ("vision_blackout", "Vision\nBlackout"),
        ("silent_free_space", "Silent Free\nSpace"),
        ("random_50pct_dropout", "50% Sensor\nDropout"),
        ("dark_bricked_surgery", "Dark + Bricked\nSurgery"),
    ]
    flat_v = [mm["conditions"][k]["flat_concat"]["sr_pct"] for k, _ in cond_keys]
    prob_v = [mm["conditions"][k]["prob_avg"]["sr_pct"] for k, _ in cond_keys]
    ours_v = [mm["conditions"][k]["sphere_additive_fr"]["sr_pct"] for k, _ in cond_keys]
    flat_v.append(statistics.mean(flat_v))
    prob_v.append(statistics.mean(prob_v))
    ours_v.append(statistics.mean(ours_v))
    labels_a = [lbl for _, lbl in cond_keys] + ["5-Cond.\nMacro"]

    xa = np.arange(len(labels_a))
    wa = 0.26
    ax1.bar(xa - wa, flat_v, wa, label="Flat Concat (65.1%)", color=SLATE, edgecolor="white", lw=0.5)
    ax1.bar(xa,      prob_v, wa, label="Prob. Avg. (67.1%)", color="#5D8AA8", edgecolor="white", lw=0.5)
    bo = ax1.bar(xa + wa, ours_v, wa, label="Additive FR (Ours: 84.0%)", color=TEAL, edgecolor="white", lw=0.5)
    for bar, v in zip(bo, ours_v):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.4, f"{v:.1f}",
                 ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=TEAL)

    ax1.axvline(4.5, color="#AAAAAA", linestyle="--", lw=0.8)
    ax1.annotate("0.14 ms blind-tactile\nsurgery (p=2.9e-39)",
                 xy=(4 + wa, 79.0), xytext=(3.30, 108.0),
                 fontsize=6.7, fontweight="bold", color=CORAL, ha="center", va="center",
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFF6EE", edgecolor=CORAL, lw=0.65),
                 arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.0))

    ax1.set_xticks(xa)
    ax1.set_xticklabels(labels_a, fontsize=7.0)
    ax1.set_ylim(0, 122)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Closed-Loop Success Rate (%)")
    ax1.set_title("(a) 4-Modality Additive Fisher-Rao Fusion (Prop. 4, n = 900)")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.6)

    # Panel B: Official FAIR bAbI 1k (n = 3,000 test questions)
    bb = json.loads((REPO / "results/text-babi-s0/babi_text_results.json").read_text())
    t_keys = [("task_1", "Task 1\n1-Hop"), ("task_2", "Task 2\n2-Hop"), ("task_19", "Task 19\nPathfinding")]
    tf_b = [bb["tasks"][k]["flat_transformer"]["acc_pct"] for k, _ in t_keys] + [bb["macro_3task_pct"]["flat_transformer"]]
    gr_b = [bb["tasks"][k]["flat_gru"]["acc_pct"] for k, _ in t_keys] + [bb["macro_3task_pct"]["flat_gru"]]
    sp_b = [bb["tasks"][k]["sphere_intact_token"]["acc_pct"] for k, _ in t_keys] + [bb["macro_3task_pct"]["sphere_intact_token"]]
    labels_b = [lbl for _, lbl in t_keys] + ["3-Task\nMacro"]

    xb = np.arange(len(labels_b))
    wb = 0.26
    ax2.bar(xb - wb, tf_b, wb, label="Flat Transformer (~162K): 25.4%", color=SLATE, edgecolor="white", lw=0.5)
    ax2.bar(xb,      gr_b, wb, label="Flat GRU (~149K): 30.9%", color="#5D8AA8", edgecolor="white", lw=0.5)
    bs = ax2.bar(xb + wb, sp_b, wb, label="Sphere-JEPA (~68K, 2.4× smaller): 98.6%", color=CORAL, edgecolor="white", lw=0.5)
    for bar, v in zip(bs, sp_b):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=CORAL)

    ax2.axvline(2.5, color="#AAAAAA", linestyle="--", lw=0.8)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontsize=7.6)
    ax2.set_ylim(0, 142)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Exact Test Accuracy (%)")
    ax2.set_title("(b) Official FAIR bAbI 1k (Relation Sphere + Bellman, n = 3,000)")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper center", ncol=1, frameon=True, facecolor="white", framealpha=0.95, fontsize=6.7)

    fig.tight_layout(w_pad=1.6)
    _save(fig, "fig6_multimodal_babi")


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_swm_benchmark()
    make_fig3_phase2_libero()
    make_fig4_mechanisms()
    make_fig6_multimodal_babi()
    print("All 5 matplotlib figures generated cleanly!")
