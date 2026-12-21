"""Smoke and contract tests for MiniDoom Sphere-INTACT 3D First-Person Benchmark + HTML5 Replay."""

from __future__ import annotations

import json
from types import SimpleNamespace

from lewm_crown.bench_minidoom_intact import run_minidoom_intact


def test_minidoom_sphere_intact_end_to_end_and_html_export(tmp_path):
    """Run full MiniDoom Sphere-INTACT pipeline (3 models, 5 arms, probes, HTML5 HUD) on CPU."""
    args = SimpleNamespace(
        seed=0,
        device="cpu",
        img_size=32,
        latent_dim=24,
        horizon=3,
        n_states=16,
        n_tr_ep=6,
        n_cal_ep=3,
        n_te_ep=3,
        ep_len=10,
        chunk_len=8,
        train_steps=3,
        batch_size=4,
        lr=1.5e-3,
        sphere_steps=5,
        fiber_steps=5,
        distill_steps=4,
        surprise_thresh=4.5,
        cross_tasks=2,
        door_tasks=2,
        max_cross_steps=5,
        max_door_steps=6,
        fast_samples=6,
        guarded_samples=8,
        guarded_iters=1,
        cem_samples=8,
        cem_iters=1,
        out=str(tmp_path / "minidoom_smoke"),
    )
    res = run_minidoom_intact(args)
    assert set(res["results"].keys()) == {
        "lewm_cem",
        "intact_guarded",
        "sphere_direct_wp",
        "sphere_dual_nosurg",
        "sphere_dual_surg",
    }
    assert "sub_pos_r2" in res["probes"]["sphere_intact"]
    assert "sub_torch_r2" in res["probes"]["sphere_intact"]
    assert "sub_imp_r2" in res["probes"]["sphere_intact"]

    summary_file = tmp_path / "minidoom_smoke" / "summary.json"
    html_file = tmp_path / "minidoom_smoke" / "minidoom_sphere_intact_demo.html"
    assert summary_file.exists()
    assert html_file.exists()
    loaded = json.loads(summary_file.read_text())
    assert len(loaded["results"]["sphere_dual_surg"]["door_t1_ep"]) == 2
    assert "mean_surgery_ms" in loaded["results"]["sphere_dual_surg"]
    html_txt = html_file.read_text(encoding="utf-8")
    assert "MiniDoom Sphere-INTACT" in html_txt
    assert '"trial1"' in html_txt and '"trial2"' in html_txt
    assert "<0.05 ms" not in html_txt and "&lt;0.05 ms" not in html_txt
    assert "Zero-Retrain Persistent Detour" not in html_txt

