"""Unit tests for Sphere-INTACT text & pretrained-LLM token world models."""

from __future__ import annotations

import torch

from lewm_crown.bench_llm_tokens import EagleMLPFlatDraft, GRUFlatDraft, SphereIntactFiberDraft
from lewm_crown.bench_text_babi import (
    FlatGRUQA,
    FlatTransformerQA,
    SphereIntactTokenQA,
    run_counterfactual_text_surgery_test,
)


def test_babi_sphere_intact_radius2_and_surgery() -> None:
    torch.manual_seed(0)
    V, L_ans = 32, 2
    model = SphereIntactTokenQA(V, L_ans, d_model=32, n_slots=8, n_rels=6, fiber_dim=32, n_hops=2)
    sents = torch.randint(1, V, (4, 5, 6))
    sent_mask = torch.ones((4, 5), dtype=torch.bool)
    q = torch.randint(1, V, (4, 4))

    u_ctx, Z, Z_id, sadl = model.encode_story_bundle(sents, sent_mask)
    assert u_ctx.shape == (4, 6, 8, 8)
    # Exact Radius-2 Fisher-Rao Sphere constraint: ||u_ctx[b, r, i]||_2 == 2
    norms = u_ctx.norm(dim=-1)
    assert torch.allclose(norms, torch.full_like(norms, 2.0), atol=1e-4)
    # Hyperspherical fiber unit-norm constraint: ||Z[b, s]||_2 == 1
    z_norms = Z.norm(dim=-1)
    assert torch.allclose(z_norms, torch.ones_like(z_norms), atol=1e-4)
    assert sadl.ndim == 0 and float(sadl.item()) >= 0.0

    logits = model.answer_from_bundle(q, u_ctx, Z, Z_id)
    assert logits.shape == (4, L_ans, V)

    # Zero-gradient counterfactual Fisher-Rao surgery on 2-route room graph
    surg = run_counterfactual_text_surgery_test(None, None, torch.device("cpu"))
    assert surg["pre_surgery_tokens"] == "north east"
    assert surg["post_surgery_tokens"] == "south east north"
    assert surg["expected_detour_exact_match"] is True
    assert surg["gradient_steps"] == 0
    assert surg["mean_graph_surgery_latency_ms"] < 2.0

    # Verify baselines match output shapes cleanly
    batch = {"flat": torch.randint(1, V, (4, 16)), "flat_len": torch.full((4,), 16)}
    for base in (FlatTransformerQA(V, L_ans, d_model=32, n_layers=2, n_heads=4), FlatGRUQA(V, L_ans, d_model=32)):
        out, _ = base(batch)
        assert out.shape == (4, L_ans, V)


def test_llm_token_world_models_shapes_and_sphere_transition() -> None:
    torch.manual_seed(0)
    D = 64
    h0 = torch.randn(6, D)
    tok_emb = torch.randn(6, D)

    sphere_mod = SphereIntactFiberDraft(D, n_states=12, fiber_dim=48, sphere_dim=24)
    T_mat = sphere_mod._sphere_transition_matrix()
    assert T_mat.shape == (12, 12)
    assert torch.allclose(T_mat.sum(dim=-1), torch.ones(12), atol=1e-5)
    assert (T_mat >= 0).all()

    for mod in (EagleMLPFlatDraft(D, bottleneck=48), GRUFlatDraft(D, bottleneck=48), sphere_mod):
        st = mod.init_state(h0)
        h1, st1, aux = mod.step(st, tok_emb)
        h2, _, _ = mod.step(st1, tok_emb)
        assert h1.shape == (6, D)
        assert h2.shape == (6, D)
        assert aux.ndim == 0 and float(aux.item()) >= 0.0
