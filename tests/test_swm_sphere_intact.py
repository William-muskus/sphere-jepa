"""Unit tests for 224x224 SWM Sphere-INTACT (exact SADL + CausalMultimodalActor + SphereGuardedASolver)."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from lewm_crown.swm_sphere_intact import (
    CausalMultimodalActor,
    DemandSupplySADLLoss,
    SphereGuardedASolver,
    SphereIntactSWM,
)


def test_sadl_demand_supply_collapse_detection_scale_invariance_and_one_sided_silence():
    """Verify exact SADL properties: catches BN shared-mean collapse, is scale-invariant, and is 0 when satisfied."""
    torch.manual_seed(0)
    sadl = DemandSupplySADLLoss(gamma=1.0, eps=1e-4, ridge=1e-2)
    N, D = 128, 32

    # 1. Exact ViT + BatchNorm collapse mode: H dominated by shared mean, Z isotropic after BN!
    Z_iso = torch.randn(N, D)
    H_collapsed = (torch.ones(1, D) * 50.0 + 0.01 * torch.randn(N, D)).requires_grad_(True)
    out_col = sadl(H_collapsed, Z_iso)
    assert float(out_col["q_demand"].item()) > 0.55
    assert float(out_col["k_exc"].item()) < 0.05, f"Expected near-zero excitation on mean-dominated H, got {out_col['k_exc']}"
    assert float(out_col["sadl_loss"].item()) > 0.25
    out_col["sadl_loss"].backward()
    assert H_collapsed.grad is not None and float(H_collapsed.grad.abs().sum().item()) > 1e-4

    # 2. Scale invariance of F_exc(H) when energy floor is inactive
    H_good = torch.randn(N, D)
    f1 = float(sadl.excitation(H_good).item())
    f10 = float(sadl.excitation(10.0 * H_good).item())
    assert abs(f1 - f10) < 1e-4, f"Excitation must be scale-invariant: {f1} vs {f10}"

    # 3. Exact one-sided silence: when H is full-rank & linearly aligned with Z, supply >= demand -> loss == 0!
    Q, _ = torch.linalg.qr(torch.randn(D, D))
    Z_aligned = H_good @ Q
    out_ok = sadl(H_good, Z_aligned)
    assert float(out_ok["k_tr"].item()) > 0.95
    assert float(out_ok["sadl_loss"].item()) < 1e-6, f"Expected exact one-sided 0 loss when supply >= demand, got {out_ok['sadl_loss']}"


def test_causal_multimodal_actor_separates_bimodal_actions():
    """4-slot CausalMultimodalActor separates +/-0.9 bimodal actions cleanly without averaging to 0."""
    torch.manual_seed(1)
    D, A, Ae = 24, 4, 16
    actor = CausalMultimodalActor(latent_dim=D, act_dim=A, act_emb_dim=Ae, n_modes=4, hidden_dim=96)
    z_t = torch.zeros(64, D)
    m_t = torch.ones(64, D) * 0.4
    a_prev = torch.zeros(64, Ae)
    target = torch.zeros(64, A)
    target[:32, 0] = 0.9
    target[32:, 0] = -0.9

    opt = torch.optim.Adam(actor.parameters(), lr=5e-3)
    for _ in range(180):
        loss = actor.mixture_nll(z_t, m_t, a_prev, target, mode_entropy_bonus=0.02)
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        _, means, _ = actor(z_t[:1], m_t[:1], a_prev[:1])  # (1, 4, A)
        m0 = means[0, :, 0]
    assert float(m0.max().item()) > 0.70 and float(m0.min().item()) < -0.70, f"Actor modes failed to split: {m0}"


def test_swm_sphere_intact_e2e_training_and_all_three_solver_modes():
    """Full end-to-end 8-frame training + BN projector + Conv1d action_encoder + Direct / Direct-M4 / Sphere-Guarded-A."""
    torch.manual_seed(2)
    B, T, D, raw_act, ab = 6, 8, 32, 2, 5
    act_dim = raw_act * ab  # 10, mirroring LeWM PushT/TwoRoom/Reacher action_block=5!

    class FakeViT(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, D))

        def forward(self, x, interpolate_pos_encoding=True):
            # Mirror HF ViT output contract: .last_hidden_state[:, 0]
            h = self.net(x)
            return SimpleNamespace(last_hidden_state=h.unsqueeze(1))

    class FakeConv1dActionEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(act_dim, D, kernel_size=1)

        def forward(self, a):
            # (B, T, act_dim) -> Conv1d expects (B, act_dim, T)
            return self.conv(a.transpose(1, 2)).transpose(1, 2)

    class FakePredictor(nn.Module):
        num_frames = 3

        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(D * 2, D)

        def forward(self, emb, act_emb):
            return emb + 0.1 * torch.tanh(self.lin(torch.cat([emb, act_emb], dim=-1)))

    projector = nn.Sequential(nn.Linear(D, D * 2), nn.BatchNorm1d(D * 2), nn.SiLU(), nn.Linear(D * 2, D))

    model = SphereIntactSWM(
        encoder=FakeViT(),
        predictor=FakePredictor(),
        action_encoder=FakeConv1dActionEncoder(),
        projector=projector,
        latent_dim=D,
        act_dim=act_dim,
        act_emb_dim=D,
        n_modes=4,
        actor_hidden=64,
        sphere_dim=12,
        n_states=16,
        n_basis=6,
        k_dyn=8,
        seed=2,
    )

    batch = {
        "pixels": torch.randn(B, T, 3, 8, 8),
        "action": torch.randn(B, T - 1, act_dim),
    }

    # Verify training step + gradients flowing into ViT encoder, predictor, and multimodal actor
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(3):
        out = model.compute_training_loss(batch)
        assert torch.isfinite(out["loss"])
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        enc_grad = sum(float(p.grad.abs().sum().item()) for p in model.encoder.parameters() if p.grad is not None)
        assert enc_grad > 1e-6
        opt.step()

    # Fit System 2 heads on encoded trajectories
    model.eval()
    with torch.no_grad():
        _, z_trajs = model.encode_with_preproj(torch.randn(12, 10, 3, 8, 8))
        a_trajs = torch.randn(12, 9, act_dim)
    s2 = model.fit_system2(z_trajs, a_trajs, sphere_steps=15, fiber_steps=15, seed=2)
    assert "geo_trust" in s2

    # Verify all 3 SWM Solver deployment modes with vectorized SWM action_space=(n_envs, raw_act)!
    n_envs, H = 4, 5
    cfg = SimpleNamespace(horizon=H, action_block=ab)
    act_space = SimpleNamespace(shape=(n_envs, raw_act))
    info = {
        "pixels": torch.randn(n_envs, 1, 3, 8, 8),
        "goal": torch.randn(n_envs, 1, 3, 8, 8),
    }

    costs_by_mode: dict[str, list[float]] = {}
    for mode in ("direct", "direct_m4", "sphere_guarded_a"):
        solver = SphereGuardedASolver(
            model, mode=mode, num_samples=16, n_steps=2, topk=4, batch_size=2, device="cpu", seed=2
        )
        solver.configure(act_space, n_envs=n_envs, config=cfg)
        assert solver.action_dim == act_dim
        res = solver.solve(info)
        assert tuple(res["actions"].shape) == (n_envs, H, act_dim)
        assert torch.isfinite(res["actions"]).all()
        assert solver._last_actions is not None and tuple(solver._last_actions.shape) == (n_envs, act_dim)
        costs_by_mode[mode] = res["costs"]

    # Monotonicity guarantee: Sphere-Guarded-A cost <= Direct-M4 cost for every single env!
    for i in range(n_envs):
        assert costs_by_mode["sphere_guarded_a"][i] <= costs_by_mode["direct_m4"][i] + 1e-5, (
            f"Guarded-A ({costs_by_mode['sphere_guarded_a'][i]}) must not be worse than Direct-M4 ({costs_by_mode['direct_m4'][i]})"
        )


def test_run_swm_intact_eval_all_four_arms_end_to_end(tmp_path, monkeypatch):
    """Verify full run_swm_intact_eval pipeline (harvest -> fit-s2 -> 4-arm SWM evaluate, 0% overlap)."""
    import importlib.machinery
    import sys
    from types import ModuleType

    import numpy as np

    import lewm_crown.swm_sphere_intact as swm_intact

    torch.manual_seed(3)
    n_eps, ep_steps, raw_act, ab, D, H = 14, 60, 2, 5, 24, 5
    act_dim = raw_act * ab

    class FakeViT(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, D))

        def forward(self, x, interpolate_pos_encoding=True):
            return SimpleNamespace(last_hidden_state=self.net(x).unsqueeze(1))

    class FakeActionEnc(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(act_dim, D, kernel_size=1)

        def forward(self, a):
            return self.conv(a.transpose(1, 2)).transpose(1, 2)

    class FakePred(nn.Module):
        num_frames = 3

        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(D * 2, D)

        def forward(self, emb, act_emb):
            return emb + 0.05 * torch.tanh(self.lin(torch.cat([emb, act_emb], dim=-1)))

    def _fake_build(act_dim, img_size=224, n_modes=4, seed=0, init_from_checkpoint="", use_prev_action=True):
        return SphereIntactSWM(
            encoder=FakeViT(),
            predictor=FakePred(),
            action_encoder=FakeActionEnc(),
            latent_dim=D,
            act_dim=act_dim,
            act_emb_dim=D,
            n_modes=n_modes,
            actor_hidden=48,
            sphere_dim=8,
            n_states=8,
            n_basis=4,
            k_dyn=8,
            use_prev_action=use_prev_action,
            seed=seed,
        )

    monkeypatch.setattr(swm_intact, "build_swm_sphere_intact", _fake_build)

    class FakeDataset:
        column_names = ["ep_idx", "step_idx", "action", "pos_agent", "pixels"]

        def __init__(self):
            rng = np.random.default_rng(0)
            self.ep = np.concatenate([np.full(ep_steps, i, dtype=np.int64) for i in range(n_eps)])
            self.step = np.concatenate([np.arange(ep_steps, dtype=np.int64) for _ in range(n_eps)])
            self.act = rng.uniform(-1.0, 1.0, size=(len(self.ep), raw_act)).astype(np.float32)
            self.pos = np.stack([self.ep.astype(np.float32) * 0.1, self.step.astype(np.float32) * 0.05], axis=-1)

        def get_col_data(self, col):
            return {"ep_idx": self.ep, "step_idx": self.step, "action": self.act, "pos_agent": self.pos}[col]

        def get_row_data(self, idxs):
            p = self.pos[idxs]
            pix = np.zeros((len(idxs), 3, 4, 4), dtype=np.float32)
            pix[:, 0] = p[:, 0, None, None]
            pix[:, 1] = p[:, 1, None, None]
            return {"pixels": torch.from_numpy(pix)}

    class FakeGoalMSE:
        def __init__(self, reduction="sum"):
            self.reduction = reduction

        def __call__(self, info_dict):
            pred = info_dict["predicted_emb"][:, :, -1, :]
            goal = info_dict["goal_emb"][:, -1, :]
            err = (pred - goal[:, None, :]).pow(2)
            return err.sum(dim=-1) if self.reduction == "sum" else err.mean(dim=-1)

    class FakePolicy:
        def __init__(self, solver, config, process, transform):
            self.solver = solver
            self.solver.configure(SimpleNamespace(shape=(4, raw_act)), n_envs=4, config=config)

    class FakeWorld:
        def __init__(self, env_name, **kwargs):
            self.policy = None

        def set_policy(self, policy):
            self.policy = policy

        def evaluate(self, dataset, start_steps, goal_offset, eval_budget, episodes_idx, callables, video=None):
            n = len(episodes_idx)
            info = {
                "pixels": torch.zeros((n, 1, 3, 4, 4), dtype=torch.float32),
                "goal": torch.ones((n, 1, 3, 4, 4), dtype=torch.float32),
            }
            out = self.policy.solver.solve(info)
            assert tuple(out["actions"].shape) == (n, H, act_dim)
            succ = [i % 2 == 0 for i in range(n)]
            return {"success_rate": 100.0 * sum(succ) / max(n, 1), "episode_successes": succ}

    class FakeScaler:
        def fit(self, x):
            return self

        def transform(self, x):
            return np.asarray(x, dtype=np.float32)

    def _mk(name):
        m = ModuleType(name)
        m.__spec__ = importlib.machinery.ModuleSpec(name, None)
        return m

    swm_mod = _mk("stable_worldmodel")
    swm_mod.data = SimpleNamespace(load_dataset=lambda name, keys_to_cache=None: FakeDataset())
    swm_mod.PlanConfig = lambda **kw: SimpleNamespace(**kw)
    swm_mod.World = FakeWorld
    swm_mod.planning = SimpleNamespace(GoalMSE=FakeGoalMSE)
    swm_mod.policy = SimpleNamespace(WorldModelPolicy=FakePolicy)

    spt_mod = _mk("stable_pretraining")
    spt_mod.data = SimpleNamespace(dataset_stats=SimpleNamespace(ImageNet={"mean": [0, 0, 0], "std": [1, 1, 1]}))

    skl_mod = _mk("sklearn")
    skl_pre = _mk("sklearn.preprocessing")
    skl_pre.StandardScaler = FakeScaler
    skl_mod.preprocessing = skl_pre

    tv_mod = _mk("torchvision")
    tv_tf = _mk("torchvision.transforms")
    tv_v2 = _mk("torchvision.transforms.v2")
    tv_v2.Compose = lambda fns: (lambda x: x)
    tv_v2.ToImage = lambda: (lambda x: x)
    tv_v2.ToDtype = lambda *a, **kw: (lambda x: x)
    tv_v2.Normalize = lambda **kw: (lambda x: x)
    tv_v2.Resize = lambda **kw: (lambda x: x)
    tv_tf.v2 = tv_v2
    tv_mod.transforms = tv_tf

    for name, mod in [
        ("stable_worldmodel", swm_mod),
        ("stable_pretraining", spt_mod),
        ("sklearn", skl_mod),
        ("sklearn.preprocessing", skl_pre),
        ("torchvision", tv_mod),
        ("torchvision.transforms", tv_tf),
        ("torchvision.transforms.v2", tv_v2),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    args = SimpleNamespace(
        mode="eval",
        dataset="tworoom",
        env_name="swm/TwoRoom-v1",
        checkpoint="",
        init_from_lewm="",
        cache_dir=str(tmp_path / "cache"),
        img_size=4,
        action_block=ab,
        n_modes=4,
        harvest_episodes=6,
        harvest_len=10,
        sphere_steps=10,
        fiber_steps=10,
        refit_s2=False,
        protocol="standard",
        num_eval=4,
        guarded_samples=12,
        guarded_steps=2,
        guarded_topk=4,
        guarded_std=0.25,
        cem_batch_size=2,
        arms=[
            "direct",
            "direct_m4_goal_mse",
            "direct_m4",
            "guarded_a_goal_mse",
            "guarded_a_lp2",
            "guarded_a_sphere_only",
            "guarded_a_fiber_only",
            "sphere_guarded_a",
        ],
        no_prev_action=False,
        device="cpu",
        seed=0,
        out=str(tmp_path / "out"),
    )
    res = swm_intact.run_swm_intact_eval(args)
    assert res["_eval_meta"]["overlap_eps"] == 0
    assert res["_eval_meta"]["use_prev_action"] is True
    assert "Sphere-INTACT Direct (0 ro)" in res
    assert "Sphere-INTACT Direct-M4 GoalMSE (4 ro, Ablation)" in res
    assert "Sphere-INTACT Direct-M4 (4 ro)" in res
    assert "INTACT Guarded-A GoalMSE (128x3)" in res
    assert "Sphere-INTACT Guarded-A LP2 (128x3, Ablation)" in res
    assert "Sphere-INTACT Guarded-A SphereOnly (128x3, Ablation)" in res
    assert "Sphere-INTACT Guarded-A FiberOnly (128x3, Ablation)" in res
    assert "Sphere-INTACT Guarded-A Hybrid (128x3, Ours)" in res
    assert "_paired" in res
    assert "_paired_all" in res

    # Verify use_prev_action=False makes CausalMultimodalActor completely invariant to act_prev_emb
    actor_no_pa = CausalMultimodalActor(latent_dim=16, act_dim=6, act_emb_dim=6, n_modes=4, hidden_dim=32, use_prev_action=False)
    actor_no_pa.eval()
    zt = torch.randn(3, 16)
    mt = torch.randn(3, 16)
    l1, m1, s1 = actor_no_pa(zt, mt, torch.zeros(3, 6))
    l2, m2, s2 = actor_no_pa(zt, mt, torch.randn(3, 6) * 5.0)
    assert torch.allclose(l1, l2) and torch.allclose(m1, m2) and torch.allclose(s1, s2)


def test_build_swm_sphere_intact_uses_upstream_predictor_not_arpredictor(monkeypatch):
    """Verify build_swm_sphere_intact works when stable_worldmodel exposes Predictor (no ARPredictor)."""
    import importlib.machinery
    import sys
    from types import ModuleType

    from lewm_crown.swm_sphere_intact import build_swm_sphere_intact

    def _mk(name):
        m = ModuleType(name)
        m.__spec__ = importlib.machinery.ModuleSpec(name, None)
        return m

    class FakePredictor(nn.Module):
        def __init__(self, **kw):
            super().__init__()
            self.input_dim = kw["input_dim"]
            self.num_frames = kw["num_frames"]
            self.lin = nn.Linear(kw["input_dim"], kw["output_dim"])

        def forward(self, x, c):
            return self.lin(x)

    class FakeEmbedder(nn.Module):
        def __init__(self, input_dim=10, smoothed_dim=10, emb_dim=10, mlp_scale=4):
            super().__init__()
            self.emb_dim = emb_dim
            self.lin = nn.Linear(input_dim, emb_dim)

        def forward(self, x):
            return self.lin(x)

    class FakeMLP(nn.Module):
        def __init__(self, inp, hid, out=None, norm_fn=None):
            super().__init__()
            self.output_dim = out or inp
            self.lin = nn.Linear(inp, self.output_dim)

        def forward(self, x):
            return self.lin(x)

    class FakeBaseLeWM(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(4, 192)
            self.predictor = FakePredictor(num_frames=3, depth=1, heads=2, mlp_dim=64, input_dim=192, hidden_dim=192, output_dim=192)
            self.action_encoder = FakeEmbedder(input_dim=10, smoothed_dim=10, emb_dim=10)
            self.projector = FakeMLP(192, 64, 192)
            self.pred_proj = FakeMLP(192, 64, 192)

    swm_mod = _mk("stable_worldmodel")
    swm_wm = _mk("stable_worldmodel.wm")
    swm_lewm = _mk("stable_worldmodel.wm.lewm")
    swm_lewm_mod = _mk("stable_worldmodel.wm.lewm.module")
    swm_lewm_mod.Predictor = FakePredictor
    swm_lewm_mod.Embedder = FakeEmbedder
    swm_lewm_mod.MLP = FakeMLP
    swm_lewm.module = swm_lewm_mod
    swm_wm.lewm = swm_lewm
    swm_wm.utils = SimpleNamespace(load_pretrained=lambda ckpt: FakeBaseLeWM())
    swm_mod.wm = swm_wm

    spt_mod = _mk("stable_pretraining")
    spt_mod.backbone = SimpleNamespace(utils=SimpleNamespace(vit_hf=lambda **kw: nn.Linear(4, 192)))

    for name, mod in [
        ("stable_worldmodel", swm_mod),
        ("stable_worldmodel.wm", swm_wm),
        ("stable_worldmodel.wm.lewm", swm_lewm),
        ("stable_worldmodel.wm.lewm.module", swm_lewm_mod),
        ("stable_pretraining", spt_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    # 1. Pretrained LeWM warm-start path (infers act_emb_dim=10, lat_dim=192, never imports ARPredictor)
    m_pre = build_swm_sphere_intact(act_dim=10, init_from_checkpoint="quentinll/lewm-pusht", seed=0)
    assert m_pre.latent_dim == 192 and m_pre.act_emb_dim == 10

    # 2. From-scratch path (uses Predictor, defaults act_emb_dim=192 matching intact.yaml & LeWM checkpoints)
    m_scr = build_swm_sphere_intact(act_dim=10, init_from_checkpoint="", seed=0)
    assert m_scr.latent_dim == 192 and m_scr.act_emb_dim == 192
    # 3. Explicit act_emb_dim override (used by eval checkpoint auto-inference)
    m_ovr = build_swm_sphere_intact(act_dim=10, init_from_checkpoint="", act_emb_dim=64, seed=0)
    assert m_ovr.latent_dim == 192 and m_ovr.act_emb_dim == 64


def test_swm_intact_fixes_scale_preservation_2call_pred_rollout2_straighten_history_and_rng():
    """Verify all 6 swm_sphere_intact.py fixes: no input LN, M=1 parity, 2-call pred, L2/straighten, action_history & persistent RNG."""
    torch.manual_seed(5)
    D, A, Ae, B, T = 24, 6, 12, 4, 8

    # 1. Removing input LayerNorm preserves displacement scale ||m_t||!
    actor_fixed = CausalMultimodalActor(latent_dim=D, act_dim=A, act_emb_dim=Ae, n_modes=4, hidden_dim=64, depth=3)
    actor_fixed.eval()
    z_zero = torch.zeros(2, D)
    a_zero = torch.zeros(2, Ae)
    m_dir = torch.ones(2, D)
    _, mu_small, _ = actor_fixed(z_zero, 0.1 * m_dir, a_zero)
    _, mu_large, _ = actor_fixed(z_zero, 2.0 * m_dir, a_zero)
    assert float((mu_large - mu_small).abs().max().item()) > 1e-3, "Displacement scale ||m_t|| must not be erased!"

    # 2. Unimodal M=1 parity works cleanly
    actor_m1 = CausalMultimodalActor(latent_dim=D, act_dim=A, act_emb_dim=Ae, n_modes=1, hidden_dim=48, depth=2)
    nll_m1 = actor_m1.mixture_nll(torch.randn(8, D), torch.randn(8, D), torch.randn(8, Ae), torch.randn(8, A))
    assert torch.isfinite(nll_m1)

    # 3. 2-call predict_adjacent_latents + rollout2_weight + straighten_weight + real action_history forwarding
    class CountingPred(nn.Module):
        num_frames = 3

        def __init__(self):
            super().__init__()
            self.calls = 0
            self.lin = nn.Linear(D + Ae, D)

        def forward(self, emb, act_emb):
            self.calls += 1
            return emb + 0.1 * torch.tanh(self.lin(torch.cat([emb, act_emb], dim=-1)))

    class TinyEnc(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, D))

        def forward(self, x, interpolate_pos_encoding=True):
            return SimpleNamespace(last_hidden_state=self.net(x).unsqueeze(1))

    class TinyActEnc(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(A, Ae)

        def forward(self, a):
            return self.lin(a)

    pred = CountingPred()
    model = SphereIntactSWM(
        encoder=TinyEnc(),
        predictor=pred,
        action_encoder=TinyActEnc(),
        latent_dim=D,
        act_dim=A,
        act_emb_dim=Ae,
        n_modes=4,
        actor_hidden=48,
        actor_depth=2,
        sphere_dim=8,
        n_states=8,
        n_basis=4,
        k_dyn=8,
        seed=5,
    )

    batch = {
        "pixels": torch.randn(B, T, 3, 4, 4),
        "action": torch.randn(B, T - 1, A),
        "prev_action": torch.randn(B, A),
    }
    pred.calls = 0
    out_base = model.compute_training_loss(batch, rollout2_weight=0.0, straighten_weight=0.0)
    assert pred.calls == 2, f"Expected exactly 2 Predictor calls on 8-frame clip, got {pred.calls}"
    assert float(out_base["rollout2_loss"].item()) == 0.0
    assert float(out_base["straighten_loss"].item()) == 0.0

    out_unlock = model.compute_training_loss(
        batch, rollout2_weight=0.25, straighten_weight=0.05, zero_action=torch.ones(A) * -0.3, zero_prev_prob=0.5
    )
    assert torch.isfinite(out_unlock["loss"])
    assert float(out_unlock["rollout2_loss"].item()) > 0.0
    assert abs(float(out_unlock["straighten_loss"].item())) > 1e-6
    out_unlock["loss"].backward()

    # Fit System 2 so state_centroids are populated for waypoint arm verification
    model.eval()
    with torch.no_grad():
        _, z_tr = model.encode_with_preproj(torch.randn(10, 10, 3, 4, 4))
        a_tr = torch.randn(10, 9, A)
    model.fit_system2(z_tr, a_tr, sphere_steps=10, fiber_steps=10, seed=5)
    assert bool(model.sphere_planner.has_state_centroids.item()) is True

    # 4. Solver forwards action_history, advances persistent RNG across calls, and supports waypoint mode
    solver = SphereGuardedASolver(
        model, mode="sphere_guarded_a", num_samples=12, n_steps=2, topk=4, batch_size=2, use_waypoint=True, seed=5
    )
    solver.configure(SimpleNamespace(shape=(2, 2)), n_envs=2, config=SimpleNamespace(horizon=5, action_block=3))
    info_h1 = {
        "pixels": torch.randn(2, 3, 3, 4, 4),
        "goal": torch.randn(2, 1, 3, 4, 4),
        "action_history": torch.zeros(2, 2, A),
    }
    info_h2 = {
        "pixels": info_h1["pixels"],
        "goal": info_h1["goal"],
        "action_history": torch.ones(2, 2, A) * 2.5,
    }
    res1 = solver.solve(info_h1)
    # Persistent RNG: calling solve again on identical input advances torch_gen (not reset to seed+17!)
    state_after_1 = solver.torch_gen.get_state().clone()
    res1_again = solver.solve(info_h1)
    state_after_2 = solver.torch_gen.get_state().clone()
    assert not torch.equal(state_after_1, state_after_2), "Solver torch_gen must persist and advance across calls!"

    # Action history actually influences direct mode & rollout predictions
    solver_d = SphereGuardedASolver(model, mode="direct", batch_size=2, seed=5)
    solver_d.configure(SimpleNamespace(shape=(2, 2)), n_envs=2, config=SimpleNamespace(horizon=5, action_block=3))
    a_d1 = solver_d.solve(info_h1)["actions"]
    a_d2 = solver_d.solve(info_h2)["actions"]
    assert float((a_d1 - a_d2).abs().max().item()) > 1e-4, "Real action_history must affect solver predictions!"
    assert tuple(res1["actions"].shape) == (2, 5, A) and tuple(res1_again["actions"].shape) == (2, 5, A)


def test_warmstart_warmup_scheduler_freezes_backbone_during_calibration():
    """Verify warm-start schedule freezes backbone for calib_steps with zero AdamW drift, then ramps smoothly."""
    from lewm_crown.swm_sphere_intact import make_warmup_cosine_scheduler

    torch.manual_seed(13)
    p_bb = nn.Parameter(torch.randn(8, 8))
    p_act = nn.Parameter(torch.randn(8, 8))
    opt = torch.optim.AdamW([{"params": [p_bb], "lr": 1e-4}, {"params": [p_act], "lr": 5e-4}])
    sched, calib = make_warmup_cosine_scheduler(opt, total_steps=1000, warmup_steps=200, is_warmstart=True)
    assert calib == 100
    # Step 0: backbone LR == 0.0 while actor LR > 0
    assert opt.param_groups[0]["lr"] == 0.0
    assert opt.param_groups[1]["lr"] > 0.0

    # Walk through calibration, ramp, and end of cosine schedule
    lrs_bb = []
    lrs_act = []
    for _ in range(1000):
        lrs_bb.append(opt.param_groups[0]["lr"])
        lrs_act.append(opt.param_groups[1]["lr"])
        opt.step()
        sched.step()
    assert all(lr == 0.0 for lr in lrs_bb[:100]), "Backbone LR must stay 0.0 throughout calibration"
    assert 0.0 < lrs_bb[100] < lrs_bb[199], "Backbone LR must ramp linearly after calibration"
    assert abs(lrs_bb[199] - 1e-4) < 1e-8
    assert abs(lrs_bb[-1] - 0.05e-4) < 1e-6
    assert abs(lrs_act[24] - 5e-4) < 1e-7

    # From-scratch schedule: no calibration freeze (calib == 0), both groups start > 0
    opt2 = torch.optim.AdamW([{"params": [p_bb], "lr": 1e-4}, {"params": [p_act], "lr": 5e-4}])
    sched2, calib2 = make_warmup_cosine_scheduler(opt2, total_steps=1000, warmup_steps=200, is_warmstart=False)
    assert calib2 == 0
    assert opt2.param_groups[0]["lr"] > 0.0 and opt2.param_groups[1]["lr"] > 0.0
    _ = sched2

    # End-to-end calibration step on SphereIntactSWM leaves backbone weights & AdamW state untouched
    D, A, Ae = 16, 4, 8
    enc = nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, D))

    class _MiniPred(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_frames = 3
            self.lin = nn.Linear(D + Ae, D)

        def forward(self, x, c):
            return self.lin(torch.cat([x, c], dim=-1))

    model = SphereIntactSWM(
        encoder=enc, predictor=_MiniPred(), action_encoder=nn.Linear(A, Ae),
        latent_dim=D, act_dim=A, act_emb_dim=Ae, n_modes=4, actor_hidden=32, actor_depth=2,
        n_states=8, sphere_dim=8, seed=13,
    )
    bb_params = [p for n, p in model.named_parameters() if not n.startswith(("actor.", "sphere_planner.", "fiber_qm.", "objective."))]
    act_params = [p for n, p in model.named_parameters() if n.startswith("actor.")]
    bb_snap = [p.detach().clone() for p in bb_params]
    act_snap = [p.detach().clone() for p in act_params]
    opt3 = torch.optim.AdamW([{"params": bb_params, "lr": 1e-4}, {"params": act_params, "lr": 5e-4}])
    for p in bb_params:
        p.requires_grad_(False)
    batch = {"pixels": torch.randn(3, 5, 3, 4, 4), "action": torch.randn(3, 4, A)}
    out = model.compute_training_loss(batch)
    opt3.zero_grad(set_to_none=True)
    out["loss"].backward()
    opt3.step()
    assert all(torch.equal(p.detach(), s) for p, s in zip(bb_params, bb_snap)), "Calibration must not modify backbone weights"
    assert all(p not in opt3.state for p in bb_params), "Calibration must not populate backbone AdamW state"
    assert any(not torch.equal(p.detach(), s) for p, s in zip(act_params, act_snap)), "Actor weights must update during calibration"


def test_official_intact_checkpoint_lossless_remapping_and_forward_parity():
    """Verify official zju3dv/INTACT-JEPA checkpoints remap losslessly (modulation->adaLN_modulation,
    condition_proj->cond_proj, intent_actor.net->actor.*) with bit-exact forward parity (<1e-6) and fail loud."""
    from lewm_crown.swm_sphere_intact import (
        extract_state_dict,
        infer_checkpoint_build_kwargs,
        is_official_intact_state_dict,
        remap_and_load_stage1_state_dict,
    )

    torch.manual_seed(11)
    D, A, Ae, H_act = 16, 6, 16, 32

    # Build a miniature module matching zju3dv/INTACT-JEPA's exact attribute names
    class _OfficialIntactPred(nn.Module):
        def __init__(self):
            super().__init__()
            self.pos_embedding = nn.Parameter(torch.randn(1, 3, D))
            layer0 = nn.Module()
            layer0.modulation = nn.Sequential(nn.SiLU(), nn.Linear(D, 6 * D))
            layer0.proj = nn.Linear(D, D)
            tr = nn.Module()
            tr.condition_proj = nn.Linear(Ae, D)
            tr.layers = nn.ModuleList([layer0])
            self.transformer = tr

        def forward(self, x, c):
            c_h = self.transformer.condition_proj(c)
            m = self.transformer.layers[0].modulation(c_h).chunk(6, dim=-1)[0]
            return self.transformer.layers[0].proj(x + self.pos_embedding[:, : x.size(1)] + m)

    class _TargetSWMPred(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_frames = 3
            self.pos_embedding = nn.Parameter(torch.zeros(1, 3, D))
            layer0 = nn.Module()
            layer0.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(D, 6 * D))
            layer0.proj = nn.Linear(D, D)
            tr = nn.Module()
            tr.cond_proj = nn.Linear(Ae, D)
            tr.layers = nn.ModuleList([layer0])
            self.transformer = tr

        def forward(self, x, c):
            c_h = self.transformer.cond_proj(c)
            m = self.transformer.layers[0].adaLN_modulation(c_h).chunk(6, dim=-1)[0]
            return self.transformer.layers[0].proj(x + self.pos_embedding[:, : x.size(1)] + m)

    class _OfficialIntactActor(nn.Module):
        def __init__(self):
            super().__init__()
            # Exact zju3dv/INTACT-JEPA IntentActionActor layout with Dropout slots (indices 3, 7)
            self.net = nn.Sequential(
                nn.Linear(3 * D + Ae, H_act),
                nn.LayerNorm(H_act),
                nn.GELU(),
                nn.Dropout(0.0),
                nn.Linear(H_act, H_act),
                nn.LayerNorm(H_act),
                nn.GELU(),
                nn.Dropout(0.0),
                nn.Linear(H_act, H_act),
                nn.LayerNorm(H_act),
                nn.GELU(),
                nn.Linear(H_act, 2 * A),
            )

        def forward(self, z, intent, prev_emb):
            mean, ls = self.net(torch.cat([z, intent, z * intent, prev_emb], dim=-1)).chunk(2, dim=-1)
            return mean, ls.clamp(-5.0, 2.0)

    class _OfficialIntactModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, D))
            self.predictor = _OfficialIntactPred()
            self.action_encoder = nn.Linear(A, Ae)
            self.projector = nn.Linear(D, D)
            self.pred_proj = nn.Linear(D, D)
            self.intent_actor = _OfficialIntactActor()

    official = _OfficialIntactModel().eval()
    raw_sd = {"model." + k: v for k, v in official.state_dict().items()}  # test Lightning prefix stripping too!
    clean_sd = extract_state_dict(raw_sd)
    assert is_official_intact_state_dict(clean_sd)

    kw = infer_checkpoint_build_kwargs(clean_sd, infer_n_modes=True)
    assert kw["n_modes"] == 1
    assert kw["actor_hidden"] == H_act
    assert kw["actor_depth"] == 3
    assert kw["input_layernorm"] is False
    assert kw["act_emb_dim"] == Ae

    # 1. Load into M=1 SphereIntactSWM -> 0 missing Stage-1 keys + bit-exact parity (<1e-6)!
    target_m1 = SphereIntactSWM(
        encoder=nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, D)),
        predictor=_TargetSWMPred(),
        action_encoder=nn.Linear(A, Ae),
        projector=nn.Linear(D, D),
        pred_proj=nn.Linear(D, D),
        latent_dim=D, act_dim=A, act_emb_dim=Ae, n_modes=1, actor_hidden=H_act, actor_depth=3,
        n_states=8, sphere_dim=8, seed=0,
    ).eval()
    info = remap_and_load_stage1_state_dict(target_m1, raw_sd, strict_stage1=True, seed=0)
    assert info["official_intact"] is True
    assert info["missing_stage1_keys"] == 0

    z = torch.randn(4, D)
    m = torch.randn(4, D)
    ae = torch.randn(4, Ae)
    mean_off, ls_off = official.intent_actor(z, m, ae)
    _, means_swm, ls_swm = target_m1.actor(z, m, ae)
    assert float((mean_off - means_swm.squeeze(1)).abs().max().item()) < 1e-6
    assert float((ls_off - ls_swm.squeeze(1)).abs().max().item()) < 1e-6

    z_seq, c_seq = torch.randn(2, 3, D), torch.randn(2, 3, Ae)
    p_off = official.pred_proj(official.predictor(z_seq, c_seq))
    p_swm = target_m1.predict(z_seq, c_seq)
    assert float((p_off - p_swm).abs().max().item()) < 1e-6

    # 2. Load into M=4 SphereIntactSWM -> mode 0 exact parity, modes 1..3 symmetry-broken!
    target_m4 = SphereIntactSWM(
        encoder=nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, D)),
        predictor=_TargetSWMPred(),
        action_encoder=nn.Linear(A, Ae),
        projector=nn.Linear(D, D),
        pred_proj=nn.Linear(D, D),
        latent_dim=D, act_dim=A, act_emb_dim=Ae, n_modes=4, actor_hidden=H_act, actor_depth=3,
        n_states=8, sphere_dim=8, seed=0,
    ).eval()
    info4 = remap_and_load_stage1_state_dict(target_m4, raw_sd, strict_stage1=True, seed=0)
    assert info4["missing_stage1_keys"] == 0
    _, means_m4, _ = target_m4.actor(z, m, ae)
    assert float((mean_off - means_m4[:, 0]).abs().max().item()) < 1e-6
    assert float((means_m4[:, 1] - means_m4[:, 0]).abs().max().item()) > 1e-5

    # 3. Fail-loud check: dropping a predictor key must raise RuntimeError!
    broken = {k: v for k, v in raw_sd.items() if "modulation" not in k}
    try:
        remap_and_load_stage1_state_dict(target_m1, broken, strict_stage1=True, seed=0)
        raise AssertionError("Expected RuntimeError when official INTACT Stage-1 keys are missing!")
    except RuntimeError as exc:
        assert "missing" in str(exc).lower()


def test_sadl_q_min_floor_prevents_scratch_collapse():
    """Even when early scratch SIGReg is huge (exp(-sig) ~ 0), SADL q_min wakes up on collapsed H
    while staying strictly silent (0.0) on healthy full-rank H."""
    torch.manual_seed(29)
    sadl = DemandSupplySADLLoss(gamma=1.0, q_min=0.15)
    N, D = 128, 48
    big_sig = torch.tensor(10.0)  # exp(-10) = 4.5e-5

    # 1. Collapsed 1%-rank H -> SADL must fire strictly positive penalty!
    H_col = torch.ones(N, D) + 1e-3 * torch.randn(N, D)
    Z_col = torch.ones(N, D) + 1e-3 * torch.randn(N, D)
    out_col = sadl(H_col, Z_col, demand_reg_val=big_sig)
    assert float(out_col["q_demand"].item()) >= 0.15 - 1e-6
    assert float(out_col["sadl_loss"].item()) > 1e-3, f"Expected SADL wakeup on collapsed H, got {out_col}"

    # 2. Healthy isotropic H & Z -> still 100% one-sided silent (loss == 0.0)!
    H_ok = torch.randn(N, D)
    Z_ok = H_ok @ torch.randn(D, D) / (D ** 0.5)
    out_ok = sadl(H_ok, Z_ok, demand_reg_val=big_sig)
    assert float(out_ok["sadl_loss"].item()) == 0.0


def test_official_intact_paper_e5_vit_v5_and_inverse_actor_delta_layout_parity():
    """Verify exact paper-e5-goal-v1 checkpoint remapping:
      1. HF ViT v5 encoder.layers.N.{attention.{q,k,v,o}_proj, mlp.{fc1,fc2}, layernorm_*}
         -> HF ViT v4 encoder.encoder.layer.N.{attention.attention.{query,key,value}, attention.output.dense, intermediate.dense, output.dense, layernorm_*}
      2. inverse_actor.net.* (5-slot delta_condition_product [z, delta, 0, z*delta, prev_act])
         -> 4-slot CausalMultimodalActor [z, delta, z*delta, prev_act] with bit-exact <1e-6 parity!
      3. Strict fail-loud guard fires even on unrecognized/partial non-official checkpoints.
    """
    import torch.nn.functional as F
    from lewm_crown.swm_sphere_intact import (
        extract_state_dict,
        infer_checkpoint_build_kwargs,
        is_official_intact_state_dict,
        remap_and_load_stage1_state_dict,
    )

    torch.manual_seed(37)
    D, A, Ae, H_act, H_mlp = 16, 6, 16, 32, 48

    # Mini ViT v5 (layers.0.{layernorm_before/after, attention.{q,k,v,o}_proj, mlp.{fc1,fc2}})
    class _MiniViTv5(nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = nn.Module()
            self.embeddings.cls_token = nn.Parameter(torch.randn(1, 1, D))
            layer = nn.Module()
            layer.layernorm_before = nn.LayerNorm(D)
            layer.layernorm_after = nn.LayerNorm(D)
            attn = nn.Module()
            attn.q_proj = nn.Linear(D, D)
            attn.k_proj = nn.Linear(D, D)
            attn.v_proj = nn.Linear(D, D)
            attn.o_proj = nn.Linear(D, D)
            layer.attention = attn
            mlp = nn.Module()
            mlp.fc1 = nn.Linear(D, H_mlp)
            mlp.fc2 = nn.Linear(H_mlp, D)
            layer.mlp = mlp
            self.layers = nn.ModuleList([layer])
            self.layernorm = nn.LayerNorm(D)

        def forward(self, x):
            h = self.layers[0].layernorm_before(x + self.embeddings.cls_token[:, 0])
            a = self.layers[0].attention
            h = h + a.o_proj(a.q_proj(h) + a.k_proj(h) + a.v_proj(h))
            m = self.layers[0].mlp
            h = h + m.fc2(F.gelu(m.fc1(self.layers[0].layernorm_after(h))))
            return self.layernorm(h)

    # Mini ViT v4 (encoder.layer.0.{layernorm_before/after, attention.attention.{query,key,value}, attention.output.dense, intermediate.dense, output.dense})
    class _MiniViTv4(nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = nn.Module()
            self.embeddings.cls_token = nn.Parameter(torch.zeros(1, 1, D))
            layer = nn.Module()
            layer.layernorm_before = nn.LayerNorm(D)
            layer.layernorm_after = nn.LayerNorm(D)
            inner_attn = nn.Module()
            inner_attn.query = nn.Linear(D, D)
            inner_attn.key = nn.Linear(D, D)
            inner_attn.value = nn.Linear(D, D)
            attn_out = nn.Module()
            attn_out.dense = nn.Linear(D, D)
            attn = nn.Module()
            attn.attention = inner_attn
            attn.output = attn_out
            layer.attention = attn
            inter = nn.Module()
            inter.dense = nn.Linear(D, H_mlp)
            out_m = nn.Module()
            out_m.dense = nn.Linear(H_mlp, D)
            layer.intermediate = inter
            layer.output = out_m
            enc_inner = nn.Module()
            enc_inner.layer = nn.ModuleList([layer])
            self.encoder = enc_inner
            self.layernorm = nn.LayerNorm(D)

        def forward(self, x):
            l0 = self.encoder.layer[0]
            h = l0.layernorm_before(x + self.embeddings.cls_token[:, 0])
            aa = l0.attention.attention
            h = h + l0.attention.output.dense(aa.query(h) + aa.key(h) + aa.value(h))
            h = h + l0.output.dense(F.gelu(l0.intermediate.dense(l0.layernorm_after(h))))
            return self.layernorm(h)

    # Exact paper-e5-goal-v1 InverseTransitionActor(feature_layout="delta_condition_product"): 4*D + Ae input!
    class _PaperE5InverseActor(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(4 * D + Ae, H_act),
                nn.LayerNorm(H_act),
                nn.GELU(),
                nn.Dropout(0.0),
                nn.Linear(H_act, H_act),
                nn.LayerNorm(H_act),
                nn.GELU(),
                nn.Dropout(0.0),
                nn.Linear(H_act, H_act),
                nn.LayerNorm(H_act),
                nn.GELU(),
                nn.Linear(H_act, 2 * A),
            )

        def forward(self, z, delta, prev_emb):
            feat = torch.cat([z, delta, torch.zeros_like(z), z * delta, prev_emb], dim=-1)
            mean, ls = self.net(feat).chunk(2, dim=-1)
            return mean, ls.clamp(-5.0, 2.0)

    class _PaperE5Checkpoint(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = _MiniViTv5()
            self.predictor = nn.Linear(D + Ae, D)
            self.action_encoder = nn.Linear(A, Ae)
            self.projector = nn.Linear(D, D)
            self.pred_proj = nn.Linear(D, D)
            self.inverse_actor = _PaperE5InverseActor()

    e5_src = _PaperE5Checkpoint().eval()
    sd = extract_state_dict(e5_src.state_dict())
    assert is_official_intact_state_dict(sd)
    kw = infer_checkpoint_build_kwargs(sd, infer_n_modes=True)
    assert kw == {
        "input_layernorm": False,
        "actor_hidden": H_act,
        "actor_depth": 3,
        "n_modes": 1,
        "act_emb_dim": Ae,
    }

    class _PredWrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_frames = 3
            self.weight = nn.Parameter(torch.zeros(D, D + Ae))
            self.bias = nn.Parameter(torch.zeros(D))

        def forward(self, x, c):
            return F.linear(torch.cat([x, c], dim=-1), self.weight, self.bias)

    target = SphereIntactSWM(
        encoder=_MiniViTv4(),
        predictor=_PredWrap(),
        action_encoder=nn.Linear(A, Ae),
        projector=nn.Linear(D, D),
        pred_proj=nn.Linear(D, D),
        latent_dim=D, act_dim=A, act_emb_dim=Ae, n_modes=1, actor_hidden=H_act, actor_depth=3,
        n_states=8, sphere_dim=8, seed=0,
    ).eval()

    info = remap_and_load_stage1_state_dict(target, sd, strict_stage1=True, seed=0)
    assert info["official_intact"] is True
    assert info["intact_actor_prefix"] == "inverse_actor.net."
    assert info["missing_stage1_keys"] == 0

    # Bit-exact parity (<1e-6) on BOTH ViT v5->v4 encoder AND 5-slot->4-slot actor!
    x_in = torch.randn(4, D)
    assert float((e5_src.encoder(x_in) - target.encoder(x_in)).abs().max().item()) < 1e-6

    z, delta, ae = torch.randn(4, D), torch.randn(4, D), torch.randn(4, Ae)
    m_off, ls_off = e5_src.inverse_actor(z, delta, ae)
    _, m_tgt, ls_tgt = target.actor(z, delta, ae)
    assert float((m_off - m_tgt.squeeze(1)).abs().max().item()) < 1e-6
    assert float((ls_off - ls_tgt.squeeze(1)).abs().max().item()) < 1e-6

    # Strict fail-loud guard must ALSO fire on partial non-official checkpoints!
    try:
        remap_and_load_stage1_state_dict(target, {"projector.weight": sd["projector.weight"]}, strict_stage1=True)
        raise AssertionError("Expected RuntimeError when Stage-1 keys are missing on any checkpoint!")
    except RuntimeError as exc:
        assert "missing" in str(exc).lower()


def test_cube_act_smoothed_dim_and_prestart_action_history():
    """Verify Cube action_encoder smoothed_dim=10 inference (act_dim=25) and init_prev_actions wiring."""
    from lewm_crown.swm_sphere_intact import (
        SphereGuardedASolver,
        SphereIntactSWM,
        infer_checkpoint_build_kwargs,
    )

    torch.manual_seed(77)
    # 1. Cube-like checkpoint: act_dim=25, smoothed_dim=10, act_emb_dim=192
    fake_cube_sd = {
        "action_encoder.patch_embed.weight": torch.randn(10, 25, 1),
        "action_encoder.patch_embed.bias": torch.randn(10),
        "action_encoder.embed.0.weight": torch.randn(768, 10),
        "action_encoder.embed.2.weight": torch.randn(192, 768),
        "inverse_actor.net.0.weight": torch.randn(1024, 4 * 192 + 192),
        "inverse_actor.net.3.weight": torch.randn(1024, 1024),
        "inverse_actor.net.7.weight": torch.randn(1024, 1024),
        "inverse_actor.net.11.weight": torch.randn(50, 1024),
    }
    kw = infer_checkpoint_build_kwargs(fake_cube_sd, infer_n_modes=True)
    assert kw["act_smoothed_dim"] == 10
    assert kw["act_emb_dim"] == 192
    assert kw["n_modes"] == 1

    # 2. Pre-start causal init_prev_actions overrides zero_action on step 0 of SphereGuardedASolver
    D, A, Ae = 16, 6, 8
    class _TinyEnc(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, D)
        def forward(self, x):
            return self.fc(x.reshape(x.size(0), -1)[:, :4])

    class _TinyPred(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_frames = 3
            self.fc = nn.Linear(D + Ae, D)
        def forward(self, z, c):
            return self.fc(torch.cat([z, c], dim=-1))

    model = SphereIntactSWM(
        encoder=_TinyEnc(),
        predictor=_TinyPred(),
        action_encoder=nn.Linear(A, Ae),
        latent_dim=D, act_dim=A, act_emb_dim=Ae, n_modes=1, actor_hidden=32, actor_depth=2,
        n_states=8, sphere_dim=8, seed=0,
    ).eval()

    z_emb = torch.randn(3, 1, D)
    g_emb = torch.randn(3, D)
    init_a = torch.randn(3, A) * 3.0
    zero_a = torch.zeros(A)

    s_zero = SphereGuardedASolver(model=model, mode="direct", zero_action=zero_a, init_prev_actions=None, seed=0)
    s_init = SphereGuardedASolver(model=model, mode="direct", zero_action=zero_a, init_prev_actions=init_a, seed=0)
    out_z = s_zero.solve({"emb": z_emb, "goal_emb": g_emb})["actions"]
    out_i = s_init.solve({"emb": z_emb, "goal_emb": g_emb})["actions"]
    assert float((out_z - out_i).abs().max().item()) > 1e-4, "init_prev_actions must condition step-0 actor!"


def test_platonic_rollout_refiner_and_1chunk_waypoint_gate():
    """Verify fit_rollout_refiner self-gating, solver refiner consistency, and wp_v_far/wp_v_basin defaults."""
    from lewm_crown.swm_sphere_intact import SphereGuardedASolver, SphereIntactSWM

    torch.manual_seed(123)
    D, A, Ae, N, L = 16, 4, 8, 50, 10
    # Construct a predictor that applies a systematic orthogonal rotation + scale drift at every step!
    M_rand = torch.randn(D, D)
    Q, _ = torch.linalg.qr(M_rand)
    if float(torch.linalg.det(Q).item()) < 0:
        Q[:, -1] = -Q[:, -1]
    R_drift = torch.linalg.matrix_exp(0.35 * (Q - Q.t()))  # proper rotation in SO(D)

    class _Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, D)
        def forward(self, x):
            return self.fc(x.reshape(x.size(0), -1)[:, :4])

    class _DriftingPred(nn.Module):
        def __init__(self, drift_mat: torch.Tensor, scale: float):
            super().__init__()
            self.num_frames = 3
            self.register_buffer("R", drift_mat)
            self.scale = float(scale)
            self.dummy = nn.Parameter(torch.zeros(1))
        def forward(self, z, c):
            return self.scale * (z @ self.R.t()) + 0.0 * c[..., :1] + 0.0 * self.dummy

    # Ground-truth trajectories evolve smoothly; predictor drifts systematically by R_drift * 0.85
    z_trajs = torch.randn(N, 1, D).repeat(1, L, 1) + 0.03 * torch.randn(N, L, D)
    a_trajs = torch.randn(N, L - 1, A)

    # 1. Drifting predictor -> self-gated refiner MUST activate and slash held-out val MSE!
    m_drift = SphereIntactSWM(
        encoder=_Enc(),
        predictor=_DriftingPred(R_drift, scale=0.85),
        action_encoder=nn.Linear(A, Ae),
        latent_dim=D, act_dim=A, act_emb_dim=Ae, n_modes=1, actor_hidden=32, actor_depth=2,
        n_states=8, sphere_dim=8, seed=0,
    ).eval()
    stats = m_drift.fit_rollout_refiner(z_trajs, a_trajs, horizon=5, history_len=3, rank_k=0, seed=0)
    assert stats["active"] is True, f"Expected refiner to activate on drifting predictor: {stats}"
    assert stats["mse_ratio"] < 0.15, f"Expected >6x MSE reduction, got {stats}"
    assert m_drift.rollout_refiner is not None and m_drift.rollout_refiner_active is True

    # Solver must refine imagined frames [H_hist:] while preserving real history [:H_hist] bit-for-bit!
    solver_pl = SphereGuardedASolver(model=m_drift, mode="sphere_guarded_a", num_samples=8, n_steps=1, topk=4, use_rollout_refiner=True, seed=0)
    assert solver_pl.wp_v_far == 0.72 and solver_pl.wp_v_basin == 0.90
    pred_raw = torch.randn(2, 4, 7, D)  # H_hist=2, H=5
    pred_ref = solver_pl._apply_rollout_refiner(pred_raw, hist_len=2)
    assert torch.allclose(pred_ref[:, :, :2, :], pred_raw[:, :, :2, :])
    assert float((pred_ref[:, :, 2:, :] - pred_raw[:, :, 2:, :]).abs().max().item()) > 1e-2

    # 2. Exact zero-drift predictor -> self-gated refiner MUST stay inactive!
    m_exact = SphereIntactSWM(
        encoder=_Enc(),
        predictor=_DriftingPred(torch.eye(D), scale=1.0),
        action_encoder=nn.Linear(A, Ae),
        latent_dim=D, act_dim=A, act_emb_dim=Ae, n_modes=1, actor_hidden=32, actor_depth=2,
        n_states=8, sphere_dim=8, seed=0,
    ).eval()
    z_const = torch.randn(N, 1, D).repeat(1, L, 1)
    stats_ex = m_exact.fit_rollout_refiner(z_const, a_trajs, horizon=5, history_len=3, rank_k=8, seed=0)
    assert stats_ex["active"] is False
    assert m_exact.rollout_refiner is None and m_exact.rollout_refiner_active is False


def test_m1_to_m4_resume_and_actor_only_grad_parity():
    """Verify M=1->M=4 INTACT split keeps Mode 0 bit-exact and actor_only=True yields identical actor grads."""
    from lewm_crown.swm_sphere_intact import (
        SphereIntactSWM,
        remap_and_load_stage1_state_dict,
    )

    torch.manual_seed(2026)
    D, A, Ae, H_act = 16, 6, 8, 32

    class _Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, D)
        def forward(self, x):
            return self.fc(x.reshape(x.size(0), -1)[:, :4])

    class _Pred(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_frames = 3
            self.fc = nn.Linear(D + Ae, D)
        def forward(self, z, c):
            return self.fc(torch.cat([z, c], dim=-1))

    # Build a synthetic M=1 official INTACT-like checkpoint (inverse_actor.net.* 5-slot layout)
    m1 = SphereIntactSWM(
        encoder=_Enc(), predictor=_Pred(), action_encoder=nn.Linear(A, Ae),
        latent_dim=D, act_dim=A, act_emb_dim=Ae, n_modes=1, actor_hidden=H_act, actor_depth=2,
        n_states=8, sphere_dim=8, seed=0,
    ).eval()
    src_sd = dict(m1.state_dict())
    # Re-package actor into official 5-slot inverse_actor.net.* layout
    w0_4 = src_sd.pop("actor.net.0.weight")
    w0_5 = torch.cat([w0_4[:, : 2 * D], torch.zeros(H_act, D), w0_4[:, 2 * D :]], dim=1)
    src_sd["inverse_actor.net.0.weight"] = w0_5
    src_sd["inverse_actor.net.0.bias"] = src_sd.pop("actor.net.0.bias")
    src_sd["inverse_actor.net.1.weight"] = src_sd.pop("actor.net.1.weight")
    src_sd["inverse_actor.net.1.bias"] = src_sd.pop("actor.net.1.bias")
    src_sd["inverse_actor.net.3.weight"] = src_sd.pop("actor.net.3.weight")
    src_sd["inverse_actor.net.3.bias"] = src_sd.pop("actor.net.3.bias")
    src_sd["inverse_actor.net.4.weight"] = src_sd.pop("actor.net.4.weight")
    src_sd["inverse_actor.net.4.bias"] = src_sd.pop("actor.net.4.bias")
    src_sd["inverse_actor.net.6.weight"] = torch.cat([src_sd.pop("actor.mean_head.weight"), src_sd.pop("actor.log_std_head.weight")], dim=0)
    src_sd["inverse_actor.net.6.bias"] = torch.cat([src_sd.pop("actor.mean_head.bias"), src_sd.pop("actor.log_std_head.bias")], dim=0)
    src_sd.pop("actor.mode_logits.weight")
    src_sd.pop("actor.mode_logits.bias")

    # 1. Load into M=4 target -> 0 missing keys, Mode 0 bit-exact to m1, Modes 1..3 distinct!
    m4 = SphereIntactSWM(
        encoder=_Enc(), predictor=_Pred(), action_encoder=nn.Linear(A, Ae),
        latent_dim=D, act_dim=A, act_emb_dim=Ae, n_modes=4, actor_hidden=H_act, actor_depth=2,
        n_states=8, sphere_dim=8, seed=1,
    ).eval()
    info = remap_and_load_stage1_state_dict(m4, src_sd, strict_stage1=True, seed=0)
    assert info["official_intact"] is True and info["missing_stage1_keys"] == 0

    z, dz, ae = torch.randn(4, D), torch.randn(4, D), torch.randn(4, Ae)
    _, mean1, _ = m1.actor(z, dz, ae)
    _, mean4, _ = m4.actor(z, dz, ae)
    assert float((mean1[:, 0] - mean4[:, 0]).abs().max().item()) < 1e-6, "Mode 0 must start bit-exact!"
    assert float((mean4[:, 1] - mean4[:, 0]).abs().max().item()) > 1e-3, "Modes 1..3 must break symmetry!"

    # 2. actor_only=True must produce identical actor gradients to actor_only=False with frozen backbone!
    for name, p in m4.named_parameters():
        p.requires_grad_(name.startswith("actor."))
    batch = {
        "pixels": torch.randn(3, 5, 4),
        "action": torch.randn(3, 4, A),
        "prev_action": torch.randn(3, 1, A),
    }
    m4.zero_grad()
    out_full = m4.compute_training_loss(batch, actor_only=False)
    out_full["loss"].backward()
    grads_full = {n: p.grad.detach().clone() for n, p in m4.named_parameters() if n.startswith("actor.")}

    m4.zero_grad()
    out_fast = m4.compute_training_loss(batch, actor_only=True)
    out_fast["loss"].backward()
    for n, p in m4.named_parameters():
        if n.startswith("actor."):
            diff = float((p.grad - grads_full[n]).abs().max().item())
            assert diff < 1e-6, f"actor_only grad mismatch on {n}: {diff}"


def test_colab_constant_lr_sigreg_proj_and_atomic_io(tmp_path) -> None:
    """Verify --constant-lr holds post-warmup LR=1.0, sigreg_proj=1024 wires cleanly, and atomic I/O roundtrips."""
    from lewm_crown.swm_sphere_intact import (
        SphereIntactSWM,
        _atomic_json_dump,
        _atomic_torch_save,
        _torch_load_compat,
        make_warmup_cosine_scheduler,
    )

    p1 = nn.Parameter(torch.zeros(4))
    p2 = nn.Parameter(torch.zeros(4))
    opt = torch.optim.AdamW([{"params": [p1], "lr": 5e-4}, {"params": [p2], "lr": 5e-4}])
    sched, calib = make_warmup_cosine_scheduler(
        opt, total_steps=100, warmup_steps=10, is_warmstart=False, constant_lr=True
    )
    assert calib == 0
    lrs = []
    for _ in range(50):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] < 5e-4, "Warmup should start below base LR"
    assert abs(lrs[10] - 5e-4) < 1e-9 and abs(lrs[-1] - 5e-4) < 1e-9, "constant_lr must stay flat after warmup"

    class _Enc(nn.Module):
        def forward(self, x):
            return x

    class _Pred(nn.Module):
        def forward(self, x, emb=None):
            return x + (emb if emb is not None else 0.0)

    m = SphereIntactSWM(
        encoder=_Enc(), predictor=_Pred(), action_encoder=nn.Linear(4, 8),
        latent_dim=8, act_dim=4, act_emb_dim=8, n_modes=4, actor_hidden=16, actor_depth=2,
        n_states=8, sphere_dim=8, sigreg_proj=1024, seed=0,
    )
    assert m.sigreg.num_proj == 1024
    out = m.compute_training_loss({"pixels": torch.randn(4, 4, 8), "action": torch.randn(4, 3, 4)})
    assert torch.isfinite(out["loss"])

    pt_path = tmp_path / "resume_latest.pt"
    payload = {"epoch": 3, "history": [{"epoch": 1.0, "loss": 0.25}], "model": m.state_dict()}
    _atomic_torch_save(payload, pt_path)
    assert pt_path.exists() and not pt_path.with_name(pt_path.name + ".tmp").exists()
    loaded = _torch_load_compat(pt_path, map_location="cpu")
    assert loaded["epoch"] == 3 and loaded["history"][0]["loss"] == 0.25

    js_path = tmp_path / "train_history.json"
    _atomic_json_dump(payload["history"], js_path)
    assert js_path.exists() and not js_path.with_name(js_path.name + ".tmp").exists()


def test_v95_untrusted_fiber_no_veto_and_dual_proposal_monotonicity() -> None:
    """Verify (1) fib_trust=0 never vetoes alpha_sph near the goal and (2) dual-proposal z_goal U z_wp is monotonic."""
    from lewm_crown.sphere_planner import SphereBellmanObjective
    from lewm_crown.swm_sphere_intact import SphereGuardedASolver, SphereIntactSWM

    torch.manual_seed(0)
    D, A, Ae = 16, 4, 8

    class _Enc(nn.Module):
        def forward(self, x):
            return x

    class _Pred(nn.Module):
        num_frames = 3
        def forward(self, x, emb=None):
            return x + 0.1 * (emb[..., :D] if emb is not None and emb.shape[-1] >= D else 0.0)

    class _ZeroDistFiber(nn.Module):
        """Untrusted fiber head (fib_trust=0) that maliciously outputs huge d_cur=10.0."""
        def __init__(self):
            super().__init__()
            self.register_buffer("fitted", torch.tensor(True))
            self.register_buffer("temporal_corr", torch.tensor(0.20))
            self.register_buffer("ambient_temporal_corr", torch.tensor(0.80))

        def encode(self, z):
            return z, z

        def distance_from_encoded(self, u1, u2):
            return torch.full(u1[0].shape[:-1], 10.0, device=u1[0].device, dtype=u1[0].dtype)

    m = SphereIntactSWM(
        encoder=_Enc(), predictor=_Pred(), action_encoder=nn.Linear(A, Ae),
        latent_dim=D, act_dim=A, act_emb_dim=Ae, n_modes=2, actor_hidden=16, actor_depth=2,
        n_states=8, sphere_dim=8, seed=0,
    ).eval()
    # Set trusted sphere (sph_trust=1.0) + untrusted fiber (fib_trust=0.0)
    m.sphere_planner.temporal_corr.fill_(0.95)
    m.sphere_planner.ambient_temporal_corr.fill_(0.50)
    m.sphere_planner.has_state_centroids.fill_(True)
    m.sphere_planner.state_centroids.copy_(torch.randn_like(m.sphere_planner.state_centroids))

    obj_no_fib = SphereBellmanObjective(planner=m.sphere_planner, fiber_qm=None, local_space="hybrid")
    obj_untrusted_fib = SphereBellmanObjective(planner=m.sphere_planner, fiber_qm=_ZeroDistFiber(), local_space="hybrid")

    st, ft, gt = obj_untrusted_fib.geo_trust()
    assert st > 0.99 and ft == 0.0 and gt > 0.99

    # Candidate trajectories starting right AT the goal (v_cur_norm == 1.0 -> alpha_sph == 1.0)
    z_g = torch.randn(2, D)
    pred = z_g[:, None, None, :].repeat(1, 3, 4, 1)
    pred[:, 1, -1, :] += 0.5  # candidate 1 drifts away from goal
    info = {"predicted_emb": pred, "goal_emb": z_g.unsqueeze(1), "action_candidates": torch.zeros(2, 3, 3, A)}
    c_no_fib = obj_no_fib(info)
    c_untrusted = obj_untrusted_fib(info)
    assert torch.allclose(c_no_fib, c_untrusted, atol=1e-5), (
        f"Untrusted fiber (fib_trust=0) vetoed local goal precision! diff={(c_no_fib - c_untrusted).abs().max().item()}"
    )

    # 2. Monotonic dual-proposal (z_goal U z_wp) in direct_m4 MUST be <= direct_m4 without waypoint!
    solver_no_wp = SphereGuardedASolver(model=m, objective=obj_no_fib, mode="direct_m4", use_waypoint=False, seed=0)
    solver_wp = SphereGuardedASolver(model=m, objective=obj_no_fib, mode="direct_m4", use_waypoint=True, seed=0)
    z_init = torch.randn(2, 1, D)
    info_s = {"emb": z_init, "goal_emb": z_g}
    out_no_wp = solver_no_wp.solve(info_s)
    out_wp = solver_wp.solve(info_s)
    for c_base, c_dual in zip(out_no_wp["costs"], out_wp["costs"]):
        assert c_dual <= c_base + 1e-5, f"Dual-proposal WP cost {c_dual} exceeded direct-goal cost {c_base}!"


def test_v96_causal_act_history_rollout_parity_and_winning_mode_guarded_a() -> None:
    """Verify (1) SphereGuardedASolver forwards real multi-step executed action_history to model.rollout
    (matching rollout_direct_modes to <1e-5 on H_hist=3) and (2) winning-mode-centered Guarded-A never
    averages opposite bimodal modes (e.g. +4 vs -4)."""
    from lewm_crown.swm_sphere_intact import SphereGuardedASolver, SphereIntactSWM

    class _GoalMSE(nn.Module):
        def forward(self, info: dict) -> torch.Tensor:
            pred = info["predicted_emb"][:, :, -1, :]
            goal = info["goal_emb"]
            if goal.ndim == 3 and goal.size(1) == 1:
                goal = goal.expand_as(pred)
            return (pred - goal).square().mean(dim=-1)

    torch.manual_seed(7)
    D, A, Ae = 16, 4, 8

    class _HistSensitivePred(nn.Module):
        num_frames = 3

        def __init__(self) -> None:
            super().__init__()
            self.w_z = nn.Linear(D, D)
            self.w_a = nn.Linear(Ae, D)

        def forward(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
            # Mixes ALL history frames so zero-padded past actions produce a clearly different output!
            ctx = (self.w_z(emb) + self.w_a(act_emb)).mean(dim=1, keepdim=True)
            return emb + 0.2 * torch.tanh(ctx.expand_as(emb))

    class _Enc(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    m = SphereIntactSWM(
        encoder=_Enc(),
        predictor=_HistSensitivePred(),
        action_encoder=nn.Linear(A, Ae),
        latent_dim=D,
        act_dim=A,
        act_emb_dim=Ae,
        n_modes=4,
        actor_hidden=32,
        actor_depth=2,
        n_states=8,
        sphere_dim=8,
        seed=7,
    ).eval()

    # 1. Sequential solves with H_hist=3: _act_hist_buf must supply exact executed actions to BOTH paths
    obj = _GoalMSE()
    solver_ga = SphereGuardedASolver(
        model=m, objective=obj, mode="sphere_guarded_a", num_samples=16, n_steps=2, topk=4, init_std=0.1, seed=7
    )
    solver_ga.configure(SimpleNamespace(shape=(2, 1)), n_envs=2, config=SimpleNamespace(horizon=5, receding_horizon=5, action_block=A))
    z0 = torch.randn(2, 1, D)
    zg = torch.randn(2, D)
    out0 = solver_ga.solve({"emb": z0, "goal_emb": zg})
    exec0 = out0["actions"]  # (2, 5, A)
    assert solver_ga._act_hist_buf is not None
    # Exact last 2 executed actions must sit at the tail of _act_hist_buf
    assert torch.allclose(solver_ga._act_hist_buf[:, -2:], exec0[:, -2:], atol=1e-6)

    # Now on step t=1 with H_hist=3, rollout_direct_modes and _score_batch must match bit-for-bit on mode_acts
    z1 = torch.randn(2, 3, D)
    a_hist_expected = exec0[:, -2:]
    m_acts, m_pred, _ = m.rollout_direct_modes(
        z1, zg, act_prev_init=exec0[:, -1], act_history=a_hist_expected, horizon=5
    )
    # _score_batch with same a_hist_expected must produce identical costs to direct scoring of m_pred
    c_direct = obj({"predicted_emb": m_pred, "goal_emb": zg.unsqueeze(1), "action_candidates": m_acts})
    c_rollout = solver_ga._score_batch(z1, zg, m_acts, act_history=a_hist_expected)
    assert torch.allclose(c_direct, c_rollout, atol=1e-5), (
        f"rollout_direct_modes vs _score_batch mismatch: {(c_direct - c_rollout).abs().max().item()}"
    )
    # And solver_ga.solve on H_hist=3 (without explicit action_history key) must beat or match best mode cost!
    out1 = solver_ga.solve({"emb": z1, "goal_emb": zg})
    best_mode_c = c_direct.min(dim=1).values.tolist()
    for c_ga, c_m in zip(out1["costs"], best_mode_c):
        assert c_ga <= c_m + 1e-5, f"Guarded-A cost {c_ga} exceeded Direct-M4 cost {c_m}!"

    # 2. Winning-mode-centered Guarded-A never averages opposite bimodal modes (+4 vs -4)
    class _BimodalModel(nn.Module):
        act_dim = 2
        n_modes = 2
        predictor = SimpleNamespace(num_frames=3)

        def rollout_direct_modes(self, z_init, z_goal, **kwargs):
            B, H_hist, D_ = z_init.shape
            H = int(kwargs.get("horizon", 5))
            # Mode 0 = +4.0 (slightly better basin), Mode 1 = -4.0 (opposite basin); midpoint 0.0 is HIGH cost!
            m0 = torch.full((B, 1, H, 2), 4.0, device=z_init.device)
            m1 = torch.full((B, 1, H, 2), -4.0, device=z_init.device)
            acts = torch.cat([m0, m1], dim=1)
            pred = torch.zeros(B, 2, H_hist + H, D_, device=z_init.device)
            probs = torch.full((B, 2), 0.5, device=z_init.device)
            return acts, pred, probs

        def rollout(self, info, action_sequence):
            B, K, H, _ = action_sequence.shape
            H_hist = info["emb"].size(2)
            D_ = info["emb"].size(-1)
            info["predicted_emb"] = torch.zeros(B, K, H_hist + H, D_, device=action_sequence.device)
            return info

    class _DoubleWellObj(nn.Module):
        def forward(self, info):
            # Two deep wells at a=+4.0 (cost=0.0) and a=-4.0 (cost=0.05), high barrier at a=0 (cost=16.0)
            a = info["action_candidates"]  # (B, K, H, 2)
            d_pos = (a - 4.0).square().mean(dim=(-2, -1))
            d_neg = (a + 4.0).square().mean(dim=(-2, -1)) + 0.05
            return torch.minimum(d_pos, d_neg)

    bm = _BimodalModel()
    solver_bm = SphereGuardedASolver(
        model=bm, objective=_DoubleWellObj(), mode="sphere_guarded_a",
        num_samples=64, n_steps=3, topk=16, init_std=0.25, seed=7,
    )
    solver_bm.configure(SimpleNamespace(shape=(2, 2)), n_envs=2, config=SimpleNamespace(horizon=5, receding_horizon=5, action_block=1))
    res_bm = solver_bm.solve({"emb": torch.zeros(2, 1, 8), "goal_emb": torch.zeros(2, 8)})
    mean_act = float(res_bm["actions"].mean().item())
    assert mean_act > 3.5, f"Guarded-A averaged opposite bimodal modes! mean_act={mean_act:.3f} (expected ~+4.0)"


class _MockSWMDatasetForPrevAction:
    def __init__(self, fs: int = 5) -> None:
        import numpy as np

        self.fs = fs
        self.offsets = np.array([0, 50], dtype=np.int64)
        # 8-frame clips (span=40) -> 11 clips/ep (vs only 6/ep with num_steps=9!)
        self.clip_indices = [(0, 0), (0, 2), (0, 7), (1, 0), (1, 6)]

    def __len__(self) -> int:
        return len(self.clip_indices)

    def __getitem__(self, idx: int) -> dict:
        return {"pixels": torch.zeros(8, 3, 4, 4), "action": torch.zeros(8, self.fs * 2)}


def test_v96_causal_prev_action_dataset_exact_alignment() -> None:
    """Verify _CausalPrevActionDataset attaches exact raw-zero-padded/interior causal prev_action blocks
    without dropping 5 clips/episode or wasting a 9th image frame, and survives pickle for DataLoader workers."""
    import pickle
    import numpy as np
    from lewm_crown.swm_sphere_intact import _CausalPrevActionDataset

    # Two 50-step episodes (like DMControl Reacher) with distinct per-step actions
    raw_a = np.arange(100 * 2, dtype=np.float32).reshape(100, 2)
    raw_a[10, 0] = np.nan  # verify NaN safety
    mean = np.array([10.0, 20.0], dtype=np.float32)
    std = np.array([2.0, 4.0], dtype=np.float32)
    fs = 5

    ds = _CausalPrevActionDataset(_MockSWMDatasetForPrevAction(fs), raw_a, mean, std, frameskip=fs)
    assert len(ds) == 5
    # Verify pickle round-trip (required by Linux spawn/fork DataLoader workers)
    ds_rt = pickle.loads(pickle.dumps(ds))

    # 1. Episode start (ep=0, start=0): all 5 raw slots are 0 -> normalized (-mean/std)
    z_single = (np.zeros((1, 2), dtype=np.float32) - mean) / std
    z_block = np.tile(z_single, (fs, 1)).reshape(-1)
    assert np.allclose(ds_rt[0]["prev_action"].numpy(), z_block, atol=1e-6)
    assert np.allclose(ds_rt[3]["prev_action"].numpy(), z_block, atol=1e-6)

    # 2. Partial start (ep=0, start=2): slots 0..2 are raw zero, slots 3..4 are rows [0, 1]
    exp_partial = np.zeros((fs, 2), dtype=np.float32)
    exp_partial[3:5] = raw_a[0:2]
    exp_partial = ((exp_partial - mean) / std).reshape(-1)
    assert np.allclose(ds_rt[1]["prev_action"].numpy(), exp_partial, atol=1e-6)

    # 3. Interior (ep=0, start=7): exact rows [2..6]
    exp_int0 = ((raw_a[2:7] - mean) / std).reshape(-1)
    assert np.allclose(ds_rt[2]["prev_action"].numpy(), exp_int0, atol=1e-6)

    # 4. Episode 1 interior (ep=1, start=6, offset=50): exact rows [51..55]
    exp_int1 = ((raw_a[51:56] - mean) / std).reshape(-1)
    assert np.allclose(ds_rt[4]["prev_action"].numpy(), exp_int1, atol=1e-6)


def test_v963_contact_trust_region_and_waypoint_trust_floor() -> None:
    """Verify v9.6.3 refinements:
      1. wp_trust_min=0.45 blocks weak noisy sph_trust=0.33 (Reacher) while allowing >=0.45 (Two-Room/Cube).
      2. Contact trust-region activates ONLY on SphereBellmanObjective with geo_trust < 0.45:
         - Baseline GoalMSEObjective stays (0.25, 0.0) untouched.
         - High-trust Two-Room (geo_trust=1.0) stays exact (0.25, 0.0) bit-identical.
         - Low-trust contact (geo_trust=0.0) tightens std -> 0.12 & adds reg=0.15 anchor,
           blocking off-manifold predictor hallucination far from ref_act!
    """
    from lewm_crown.sphere_planner import SphereBellmanObjective
    from lewm_crown.swm_sphere_intact import SphereGuardedASolver

    class _PlainGoalMSE(torch.nn.Module):
        def forward(self, info: dict) -> torch.Tensor:
            return (info["predicted_emb"][:, :, -1, :] - info["goal_emb"]).square().mean(dim=-1)

    class _DummyModel:
        act_dim = 4
        rollout_refiner = None
        rollout_refiner_active = False

        def __init__(self, obj: SphereBellmanObjective) -> None:
            self.objective = obj
            self.predictor = type("P", (), {"num_frames": 3})()
            self.sphere_planner = type(
                "SP",
                (),
                {
                    "has_state_centroids": torch.tensor(True),
                    "compute_geodesic_waypoint": lambda self, zc, zg, **kw: (zg + 1.0, None),
                },
            )()

        def rollout_direct_modes(self, z_init, z_goal, **kw):
            B, H = z_init.size(0), int(kw.get("horizon", 2))
            acts = torch.zeros(B, 1, H, 4)  # ref_act = 0 (true on-manifold mode)
            pred = z_init.unsqueeze(1).repeat(1, 1, 1 + H, 1)
            probs = torch.ones(B, 1)
            return acts, pred, probs

        def rollout(self, info, cands):
            B, K, H, _ = cands.shape
            z_init = info["emb"]
            D = z_init.size(-1)
            dist = cands.abs().mean(dim=(-2, -1))
            fake_close = (dist > 0.8).float()
            z_end = torch.where(fake_close[..., None] > 0.5, torch.full((B, K, D), 0.15), torch.full((B, K, D), 0.30))
            pred = torch.cat([z_init, z_end.unsqueeze(2).expand(B, K, H, D)], dim=2)
            info["predicted_emb"] = pred
            return info

    class _MockSphereObj(SphereBellmanObjective):
        def __init__(self, sph_t: float, geo_t: float) -> None:
            torch.nn.Module.__init__(self)
            self._st = sph_t
            self._gt = geo_t
            self.gamma = 0.95
            self.n_iters = 10
            self.obs_temp = 1.0
            self.fast_basis = None

        def geo_trust(self) -> tuple[float, float, float]:
            return self._st, 0.0, self._gt

        def forward(self, info: dict) -> torch.Tensor:
            return (info["predicted_emb"][:, :, -1, :] - info["goal_emb"]).square().mean(dim=-1)

    # 1. Waypoint floor wp_trust_min=0.45
    z_init = torch.zeros(1, 1, 8)
    z_goal = torch.zeros(1, 8)
    obj_weak = _MockSphereObj(sph_t=0.33, geo_t=0.33)
    solver_weak = SphereGuardedASolver(model=_DummyModel(obj_weak), objective=obj_weak, use_waypoint=True)
    assert torch.allclose(solver_weak._maybe_geodesic_waypoint(z_init, z_goal), z_goal)

    obj_strong = _MockSphereObj(sph_t=0.85, geo_t=0.85)
    solver_strong = SphereGuardedASolver(model=_DummyModel(obj_strong), objective=obj_strong, use_waypoint=True)
    assert torch.allclose(solver_strong._maybe_geodesic_waypoint(z_init, z_goal), z_goal + 1.0)

    # 2. Trust-region parameter checks across GoalMSE, high-trust Sphere, and low-trust contact Sphere
    goal_mse = _PlainGoalMSE()
    s_base = SphereGuardedASolver(model=_DummyModel(obj_weak), objective=goal_mse, init_std=0.25)
    assert s_base._contact_trust_region_params() == (0.25, 0.0)

    s_maze = SphereGuardedASolver(model=_DummyModel(obj_strong), objective=obj_strong, init_std=0.25)
    assert s_maze._contact_trust_region_params() == (0.25, 0.0)

    obj_contact = _MockSphereObj(sph_t=0.0, geo_t=0.0)
    s_contact = SphereGuardedASolver(
        model=_DummyModel(obj_contact),
        objective=obj_contact,
        mode="sphere_guarded_a",
        num_samples=64,
        n_steps=2,
        topk=8,
        init_std=0.25,
        seed=0,
    )
    eff_std, eff_reg = s_contact._contact_trust_region_params()
    assert abs(eff_std - 0.12) < 1e-6 and abs(eff_reg - 0.15) < 1e-6

    # 3. Verify contact trust-region blocks wild off-manifold hallucination (stays close to ref_act=0)
    s_contact._horizon = 2
    s_contact._receding_horizon = 2
    out = s_contact.solve({"emb": z_init, "goal_emb": z_goal})
    assert float(out["actions"].abs().max().item()) < 0.5, (
        f"Contact trust-region failed to block off-manifold hallucination: max|a|={out['actions'].abs().max().item():.3f}"
    )


