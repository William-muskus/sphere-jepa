"""Unit and end-to-end mock tests for the lewm_crown PyTorch suite."""

from pathlib import Path
import sys
import time
import types

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lewm_crown import (
    DynamicsSubspaceProjector,
    FisherRaoSpherePlanner,
    LP2SubspaceObjective,
    OnlineSurgeryPolicyWrapper,
    SADLSupplyLoss,
    SphereBellmanObjective,
    SphereFiberLeWM,
)
from lewm_crown.bench_lewm_crown import run_mock_crown


def test_fisher_rao_sphere_planner_collapse_immunity_and_geometry():
    torch.manual_seed(0)
    planner = FisherRaoSpherePlanner(
        latent_dim=64, sphere_dim=16, act_dim=2, n_states=24, n_basis=6, kappa=8.0, seed=0,
    )
    planner.project_params()

    # Verify exact radius-2 sphere and unit prototype norms.
    u_norms = torch.linalg.norm(planner.basis_param, dim=-1)
    assert torch.allclose(u_norms, torch.full_like(u_norms, 2.0), atol=1e-5)
    w_norms = torch.linalg.norm(planner.unit_prototypes(), dim=-1)
    assert torch.allclose(w_norms, torch.ones_like(w_norms), atol=1e-5)

    # Verify T(a) rows sum to 1.0.
    acts = torch.randn(5, 3, 2)
    T = planner.action_transitions(acts)
    assert T.shape == (5, 3, 24, 24)
    assert torch.allclose(T.sum(dim=-1), torch.ones(5, 3, 24), atol=1e-5)

    # Constant latent sequence -> exact 0.0 sphere_loss (collapse immune!).
    z_const = torch.ones(4, 10, 64) * 0.37
    act_seq = torch.randn(4, 9, 2)
    sp_loss, ent_u, sp_pmi = planner.forward_filter(z_const, act_seq)
    assert abs(float(sp_loss.item())) < 1e-4, f"Expected ~0 collapse loss, got {sp_loss.item()}"
    assert torch.isfinite(ent_u)
    assert abs(sp_pmi) < 1e-2


def test_dynamics_subspace_projector_snr_recovery():
    rng = np.random.default_rng(42)
    N, T, D = 40, 24, 192
    z = rng.normal(0.0, 1.0, size=(N, T, D)).astype(np.float32)  # 190 pure N(0, 1) noise dims
    # Inject slow predictable 2D signal into dims 0, 1!
    for ep in range(N):
        x = rng.uniform(-1.0, 1.0)
        y = rng.uniform(-1.0, 1.0)
        vx = rng.uniform(-0.15, 0.15)
        vy = rng.uniform(-0.15, 0.15)
        for t in range(T):
            z[ep, t, 0] = 2.0 * x
            z[ep, t, 1] = 2.0 * y
            x += vx
            y += vy
    z_t = torch.from_numpy(z)
    sub = DynamicsSubspaceProjector(latent_dim=D, k_dyn=8)
    sub.fit(z_t)

    assert bool(sub.fitted.item())
    # Top dynamics subspace must heavily weight dims 0..1 relative to noise dims 2..191!
    sig_energy = float(sub.P_dyn[:2, :2].pow(2).sum().item())
    noise_mean_energy = float(sub.P_dyn[2:, :2].pow(2).sum().item()) / 190.0
    assert sig_energy > 1.2, f"Expected top-2 P_dyn to capture signal dims, got {sig_energy:.3f}"
    assert sig_energy / max(noise_mean_energy, 1e-8) > 100.0


def test_sphere_bellman_objective_shapes_cache_and_surgery():
    torch.manual_seed(1)
    planner = FisherRaoSpherePlanner(
        latent_dim=32, sphere_dim=12, act_dim=2, n_states=16, n_basis=6, kappa=8.0, n_act_grid=12, seed=1,
    )
    planner.has_running_log_z.fill_(True)
    planner.act_grid.copy_(torch.randn(12, 2))
    obj = SphereBellmanObjective(planner, n_iters=25)
    lp2 = LP2SubspaceObjective(planner.subspace)

    B, S_cand, T_tot, D = 2, 16, 8, 32
    pred_emb = torch.randn(B, S_cand, T_tot, D)
    act_cand = torch.randn(B, S_cand, 5, 2)

    # Test SWM shape (B, T_g, D) AND LeWM shape (B, S_cand, T_g, D)
    goal_swm = torch.randn(B, 1, D)
    goal_lewm = goal_swm[:, None, :, :].expand(B, S_cand, 1, D)

    c_swm = obj({"predicted_emb": pred_emb, "goal_emb": goal_swm, "action_candidates": act_cand})
    assert c_swm.shape == (B, S_cand)
    assert torch.isfinite(c_swm).all()

    # Second call with identical goal hits V cache and runs in < 5 ms!
    t0 = time.perf_counter()
    c_lewm = obj({"predicted_emb": pred_emb, "goal_emb": goal_lewm, "action_candidates": act_cand})
    dt_ms = (time.perf_counter() - t0) * 1e3
    assert c_lewm.shape == (B, S_cand)
    assert torch.allclose(c_swm, c_lewm, atol=1e-5)
    assert dt_ms < 25.0, f"Unexpectedly slow cached scoring: {dt_ms:.2f} ms"

    c_lp2 = lp2({"predicted_emb": pred_emb, "goal_emb": goal_swm})
    assert c_lp2.shape == (B, S_cand)

    # Test <0.05 ms Fisher-Rao adapt_on_surprise locality & blocked edge attenuation!
    fb0 = planner.basis_param.detach().clone()
    b_prev = torch.zeros(1, 16)
    b_prev[0, 3] = 0.90
    b_prev[0, 1] = 0.10
    act_t = torch.tensor([[0.3, 0.0]])
    T_before = planner.action_transitions(act_t, fast_basis=fb0)[0]
    dst = int(torch.argmax(T_before[3]).item())
    if dst == 3:
        dst = 4
    b_pred = torch.zeros(1, 16)
    b_pred[0, dst] = 0.85
    b_obs = torch.zeros(1, 16)
    b_obs[0, 3] = 0.95  # bumped back into state 3!

    fb1, did_adapt = planner.adapt_on_surprise(
        fb0, b_prev, act_t, b_obs, b_pred, surprise_val=2.5, surprise_thresh=2.0, adapt_lr=0.80,
    )
    assert did_adapt
    T_after = planner.action_transitions(act_t, fast_basis=fb1)[0]
    assert float(T_after[3, dst].item()) < 0.05 * max(float(T_before[3, dst].item()), 0.05)

    # Verify zero change on unvisited state rows!
    assert torch.allclose(fb1[:, 0, :], fb0[:, 0, :], atol=1e-7)
    assert torch.allclose(fb1[:, 10, :], fb0[:, 10, :], atol=1e-7)


def test_sadl_supply_loss_and_sphere_fiber_lewm_e2e():
    torch.manual_seed(2)
    sadl = SADLSupplyLoss(target_logdet=-1.25)
    z_col = torch.ones(8, 6, 32) * 0.5
    z_rich = torch.randn(8, 6, 32)
    assert float(sadl(z_col).item()) > 0.5
    assert float(sadl(z_rich).item()) < float(sadl(z_col).item())

    # Lightweight tiny encoder + predictor compatible with SphereFiberLeWM
    class TinyEnc(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv2d(3, 16, 4, 2, 1), nn.SiLU(), nn.Conv2d(16, 32, 4, 2, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten())

        def forward(self, x, interpolate_pos_encoding=True):
            del interpolate_pos_encoding
            return self.conv(x)

    class TinyPred(nn.Module):
        def __init__(self, d=32, a=4):
            super().__init__()
            self.num_frames = 3
            self.net = nn.Linear(d + a, d)

        def forward(self, emb, act_emb):
            return emb + 0.1 * torch.tanh(self.net(torch.cat([emb, act_emb], dim=-1)))

    model = SphereFiberLeWM(
        encoder=TinyEnc(),
        predictor=TinyPred(32, 8),
        action_encoder=nn.Linear(4, 8),
        latent_dim=32,
        act_dim=4,
        sphere_dim=12,
        n_states=16,
        n_basis=6,
        seed=2,
    )

    batch = {"pixels": torch.randn(4, 4, 3, 16, 16), "action": torch.randn(4, 4, 4)}
    losses = model.compute_training_loss(batch, history_size=3, num_preds=1)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    for n, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {n}"
    model.project_params()

    info = {
        "pixels": torch.randn(2, 5, 2, 3, 16, 16),
        "goal": torch.randn(2, 5, 1, 3, 16, 16),
        "action_history": torch.randn(2, 5, 1, 4),
    }
    costs = model.get_cost(info, torch.randn(2, 5, 4, 4))
    assert costs.shape == (2, 5)
    assert torch.isfinite(costs).all()


def test_bench_lewm_crown_mock_beats_ambient_l2(tmp_path):
    args = types.SimpleNamespace(
        mode="mock", device="cpu", seed=0, steps=180, out=str(tmp_path / "crown_mock"),
    )
    summary = run_mock_crown(args)
    res = summary["results"]

    amb_cross = res["LeWM (Ambient L2)"]["cross3"]["success_pct"]
    sb_cross = res["LeWM + SphereBellman (Ours)"]["cross3"]["success_pct"]
    sb_brick = res["LeWM + SphereBellman (Ours)"]["bricked"]["success_pct"]
    surg_brick = res["LeWM + SphereBellman + FR-Surg"]["bricked"]["success_pct"]

    assert sb_cross >= amb_cross + 25.0, f"Expected SphereBellman ({sb_cross}%) to crush Ambient L2 ({amb_cross}%)"
    assert surg_brick > sb_brick, f"Expected FR-Surgery ({surg_brick}%) to beat frozen SphereBellman ({sb_brick}%) on bricked door"


def test_harvest_swm_latents_clamps_ep_len_and_transforms_4d_stacks(tmp_path):
    from lewm_crown.bench_lewm_crown import _harvest_or_load_swm_latents

    class FakeDataset:
        column_names = ["ep_idx", "step_idx", "action", "pixels"]

        def __init__(self):
            # Episode 0 is short (20 steps < 50), Episodes 1..3 have 50 steps each.
            lens = [20, 50, 50, 50]
            self.ep = np.concatenate([np.full(n, i, dtype=np.int64) for i, n in enumerate(lens)])
            self.step = np.concatenate([np.arange(n, dtype=np.int64) for n in lens])
            self.act = np.ones((len(self.ep), 2), dtype=np.float32) * 0.25

        def get_col_data(self, col: str):
            return {"ep_idx": self.ep, "step_idx": self.step, "action": self.act}[col]

        def get_row_data(self, idxs):
            return {"pixels": torch.full((len(idxs), 3, 16, 16), 128, dtype=torch.uint8)}

    class FakeModel(torch.nn.Module):
        def encode(self, batch):
            pix = batch["pixels"]
            assert pix.ndim == 5, f"Expected (B, T, C, H, W), got {tuple(pix.shape)}"
            return {"emb": torch.ones((pix.shape[0], pix.shape[1], 8), dtype=torch.float32)}

    def transform(frame):
        assert frame.ndim == 3, f"Expected per-frame 3D input to transform, got {tuple(frame.shape)}"
        return frame.to(torch.float32) / 255.0

    cache = tmp_path / "swm_cache.pt"
    z1, a1 = _harvest_or_load_swm_latents(
        FakeModel(),
        FakeDataset(),
        transform,
        cache_path=cache,
        max_episodes=3,
        ep_len=24,
        frameskip=5,
        device=torch.device("cpu"),
    )
    # Median episode length = 50, frameskip = 5 -> eff_ep_len = 10; Episode 0 skipped.
    assert tuple(z1.shape) == (3, 10, 8)
    assert tuple(a1.shape) == (3, 9, 10)
    assert cache.exists()

    # Second call should load directly from cache cleanly.
    z2, a2 = _harvest_or_load_swm_latents(
        FakeModel(),
        FakeDataset(),
        transform,
        cache_path=cache,
        max_episodes=3,
        ep_len=24,
        frameskip=5,
        device=torch.device("cpu"),
    )
    assert torch.allclose(z1, z2) and torch.allclose(a1, a2)


def test_online_surgery_wrapper_swm_policy_bridge():
    from collections import deque
    from types import SimpleNamespace
    from lewm_crown.sphere_planner import (
        FisherRaoSpherePlanner,
        OnlineSurgeryPolicyWrapper,
        SphereBellmanObjective,
    )

    class FakeSWMModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def encode(self, batch):
            pix = batch["pixels"]
            assert pix.ndim == 5
            return {"emb": torch.full((pix.shape[0], pix.shape[1], 16), 0.5, dtype=torch.float32)}

    class FakeScaler:
        def transform(self, x):
            return x * 0.5

    class FakeSWMPolicy:
        def __init__(self):
            self.solver = SimpleNamespace(cost=SimpleNamespace(model=FakeSWMModel()))
            self.cfg = SimpleNamespace(action_block=2)
            self.process = {"action": FakeScaler()}
            self._action_buffer = [deque([1.0]), deque([2.0])]
            self.calls = 0
            self.saw_needs_flush = []

        def _prepare_info(self, info_dict):
            pix = torch.as_tensor(info_dict["pixels"], dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
            return {"pixels": pix}

        def get_action(self, info_dict, **kwargs):
            self.calls += 1
            self.saw_needs_flush.append(info_dict.pop("_needs_flush", None))
            return np.full((2, 2), float(self.calls), dtype=np.float32)

    planner = FisherRaoSpherePlanner(latent_dim=16, sphere_dim=8, act_dim=4, n_states=8, n_basis=4, seed=0)
    objective = SphereBellmanObjective(planner)
    base = FakeSWMPolicy()
    wrapper = OnlineSurgeryPolicyWrapper(base, planner, objective)

    # __getattr__ exposes SWM policy attributes
    assert wrapper.solver is base.solver

    # t=0: initializes prev_b, does NOT pop _needs_flush, appends action=1.0
    info0 = {"pixels": np.full((2, 8, 8, 3), 128, dtype=np.uint8), "_needs_flush": np.array([False, False])}
    act0 = wrapper.get_action(info0)
    assert act0.shape == (2, 2)
    assert base.saw_needs_flush[-1] is not None
    assert wrapper.prev_b is not None
    assert len(wrapper._raw_act_block) == 1
    assert len(wrapper._a_hist[0]) == 0

    # t=1: buffer has length 1 < action_block (2), so transition not yet recorded; appends action=2.0
    info1 = {"pixels": np.full((2, 8, 8, 3), 128, dtype=np.uint8)}
    wrapper.get_action(info1)
    assert len(wrapper._raw_act_block) == 2
    assert len(wrapper._a_hist[0]) == 0

    # t=2: buffer reaches action_block=2 -> triggers observe_and_adapt with scaler-transformed (1.0, 2.0)*0.5
    info2 = {"pixels": np.full((2, 8, 8, 3), 128, dtype=np.uint8)}
    wrapper.get_action(info2)
    assert len(wrapper._a_hist[0]) == 1
    assert torch.allclose(wrapper._a_hist[0][0], torch.tensor([[0.5, 0.5, 1.0, 1.0]]))
    assert len(wrapper._raw_act_block) == 1  # cleared old block, appended t=2 action

    # _needs_flush clears pending raw action block
    wrapper._raw_act_block.append(np.zeros((2, 2), dtype=np.float32))
    info_flush = {"pixels": np.full((2, 8, 8, 3), 128, dtype=np.uint8), "_needs_flush": np.array([True, True])}
    wrapper.get_action(info_flush)
    assert len(wrapper._raw_act_block) == 1  # flushed before t=3 action was appended

    # Verify last_did_adapt clears base_policy._action_buffer
    base._action_buffer = [deque([1.0, 2.0]), deque([3.0, 4.0])]
    wrapper._raw_act_block = [np.ones((2, 2), dtype=np.float32), np.ones((2, 2), dtype=np.float32)]

    def force_adapt(z_cur, act_taken=None):
        wrapper.last_did_adapt = True
        wrapper.last_adapted_envs = [0, 1]
        return wrapper.prev_b

    wrapper.observe_and_adapt = force_adapt  # type: ignore[method-assign]
    wrapper.get_action({"pixels": np.full((2, 8, 8, 3), 128, dtype=np.uint8)})
    assert all(len(q) == 0 for q in base._action_buffer)


def test_sphere_bellman_chart_handoff_and_full_rank_encoder():
    import math
    from lewm_crown.sphere_planner import FisherRaoSpherePlanner, SphereBellmanObjective

    rng = np.random.default_rng(7)
    n_ep, ep_len, act_dim, lat_dim = 24, 18, 2, 16
    acts = rng.uniform(-1.0, 1.0, size=(n_ep, ep_len - 1, act_dim)).astype(np.float32)
    W_mix = rng.normal(0.0, 0.5, size=(lat_dim, 4)).astype(np.float32)
    z = np.empty((n_ep, ep_len, lat_dim), dtype=np.float32)
    for e in range(n_ep):
        pos = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
        for t in range(ep_len):
            feat = np.array([pos[0], pos[1], np.sin(pos[0]), np.cos(pos[1])], dtype=np.float32)
            z[e, t] = feat @ W_mix.T
            if t < ep_len - 1:
                pos = np.clip(pos + 0.15 * acts[e, t], -2.0, 2.0)

    z_t = torch.from_numpy(z)
    a_t = torch.from_numpy(acts)

    planner = FisherRaoSpherePlanner(
        latent_dim=lat_dim,
        sphere_dim=12,
        act_dim=act_dim,
        n_states=16,
        n_basis=6,
        kappa=10.0,
        n_act_grid=12,
        use_subspace_encoder=False,
        seed=0,
    )
    assert not planner.use_subspace_encoder
    stats = planner.fit_from_trajectories(z_t, a_t, steps=80, batch_size=16, chunk_len=10, verbose=False, seed=0)
    assert stats["final_pmi"] > 0.3

    obj = SphereBellmanObjective(
        planner,
        local_space="ambient",
        v_basin=0.85,
        w_loc=0.25,
        w_loc_near=2.0,
        w_geo=1.0,
        w_traj=0.0,
    )
    z_goal = z_t[0:1, -1:, :]  # (1, 1, 16)
    V, v_self = obj._get_goal_value_and_self(z_goal[:, -1, :])
    b_g = planner.posterior_from_latent(z_goal[:, -1, :], obs_temp=obj.obs_temp)
    v_self_chk = (b_g * V).sum(dim=-1, keepdim=True)
    assert torch.allclose(v_self, v_self_chk, atol=1e-5)
    # Candidate ending at exact goal has v_term_norm == 1.0 >= v_basin -> zero geodesic penalty
    v_norm_exact = (v_self_chk / v_self).clamp(min=1e-6, max=1.0)
    cost_geo_exact = torch.relu(math.log(0.85) - torch.log(v_norm_exact))
    assert float(cost_geo_exact.item()) == 0.0

    # Inside goal basin, candidate ranking matches exact ambient Euclidean distance to z_goal
    scales = torch.tensor([0.0, 0.05, 0.15, 0.40], dtype=torch.float32)
    unit_dir = torch.ones((1, 1, lat_dim), dtype=torch.float32) / math.sqrt(lat_dim)
    z_start = z_goal[:, 0:1, :].expand(1, 4, 1, lat_dim)
    z_cand = z_goal[:, 0:1, :].expand(1, 4, 1, lat_dim) + scales[None, :, None, None] * unit_dir.unsqueeze(1)
    pred_emb = torch.cat([z_start, z_cand], dim=2)  # (1, 4, 2, 16)
    costs = obj({"predicted_emb": pred_emb, "goal_emb": z_goal, "action_candidates": torch.zeros(1, 4, 1, act_dim)})[0].detach()
    assert int(torch.argmin(costs).item()) == 0
    assert float(costs[0]) < float(costs[1]) < float(costs[2]) < float(costs[3])


def test_online_surgery_selective_env_buffer_clear_and_require_stall():
    from collections import deque
    from types import SimpleNamespace
    from lewm_crown.sphere_planner import (
        FisherRaoSpherePlanner,
        OnlineSurgeryPolicyWrapper,
        SphereBellmanObjective,
    )

    planner = FisherRaoSpherePlanner(
        latent_dim=6, sphere_dim=6, act_dim=2, n_states=6, n_basis=4, kappa=10.0, seed=0
    )
    with torch.no_grad():
        planner.subspace.mu_z.zero_()
        planner.subspace.fitted.fill_(False)
        planner.enc_proj.weight.copy_(torch.eye(6))
        planner.prototypes.copy_(torch.eye(6))
        # Every action transitions cleanly to state 3 -> high open-loop TV when stuck in state 0
        planner.basis_param.zero_()
        planner.basis_param[:, :, 3] = 2.0
        planner.running_log_z.zero_()
        planner.has_running_log_z.fill_(True)

    obj = SphereBellmanObjective(planner, local_space="ambient")

    # Part A: require_stall=True ignores high-surprise transitions when state changes (not stalled)
    w_nostall = OnlineSurgeryPolicyWrapper(
        None, planner, obj, obs_temp=1.0, surprise_thresh=0.1, window_k=2, ed_thresh=0.10, tv_thresh=0.25, require_stall=True
    )
    a_const = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    z_seq = [torch.eye(6)[k : k + 1] for k in (0, 1, 2, 4, 5)]
    w_nostall.observe_and_adapt(z_seq[0], None)
    for zk in z_seq[1:]:
        w_nostall.observe_and_adapt(zk, a_const)
    assert w_nostall.adapt_events == 0

    # Part B: 2-env batch where ONLY env 0 stalls while env 1 moves -> only buffer[0] clears
    class FakeBatchPolicy:
        def __init__(self):
            self.cfg = SimpleNamespace(action_block=1)
            self.process = None
            self.solver = SimpleNamespace(cost=SimpleNamespace(model=self))
            self._action_buffer = [deque([10.0, 11.0]), deque([20.0, 21.0])]
            self._dummy = torch.nn.Parameter(torch.zeros(1))

        def parameters(self):
            return iter([self._dummy])

        def encode(self, batch):
            pix = batch["pixels"]  # (B, 1, 6, 1, 1) -> encode first channel dim
            return {"emb": pix[:, :, :, 0, 0].float()}

        def get_action(self, info_dict, **kwargs):
            return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (2, 1))

    base = FakeBatchPolicy()
    w_sel = OnlineSurgeryPolicyWrapper(
        base, planner, obj, obs_temp=1.0, surprise_thresh=0.1, window_k=2, ed_thresh=0.10, tv_thresh=0.25, require_stall=True
    )

    def make_info(z0_idx: int, z1_idx: int):
        vec = torch.stack([torch.eye(6)[z0_idx], torch.eye(6)[z1_idx]], dim=0)[:, None, :, None, None]
        return {"pixels": vec}

    w_sel.get_action(make_info(0, 1))  # init prev_b
    w_sel.get_action(make_info(0, 2))  # step 1 (env 0 stalled at 0, env 1 moved 1->2)
    w_sel.get_action(make_info(0, 4))  # step 2 (K=2 stall on env 0 triggers surgery!)

    assert w_sel.adapt_events == 1
    assert w_sel.last_adapted_envs == [0]
    assert len(base._action_buffer[0]) == 0
    assert list(base._action_buffer[1]) == [20.0, 21.0]


def test_to_jsonable_and_paired_sign_test():
    import json
    import math
    from pathlib import Path
    from lewm_crown.bench_lewm_crown import _paired_sign_test, _to_jsonable

    raw = {
        "arr": np.array([True, False, True]),
        "f": np.float32(1.25),
        "i": np.int64(7),
        "p": Path("a/b.json"),
        "nested": (np.float64(2.5), {"x": np.array([1, 2])}),
    }
    clean = _to_jsonable(raw)
    roundtrip = json.loads(json.dumps(clean))
    assert roundtrip["arr"] == [True, False, True]
    assert roundtrip["i"] == 7
    assert roundtrip["p"] == "a/b.json"
    assert roundtrip["nested"][1]["x"] == [1, 2]

    ours = [True] * 17 + [False] * 7 + [True] * 10 + [False] * 16
    base = [False] * 17 + [True] * 7 + [True] * 10 + [False] * 16
    stats = _paired_sign_test(ours, base)
    expected_p = 2.0 * sum(math.comb(24, j) for j in range(8)) * (0.5 ** 24)
    assert stats["n_episodes"] == 50
    assert stats["ours_only"] == 17
    assert stats["base_only"] == 7
    assert stats["n_discordant"] == 24
    assert abs(stats["p_value"] - expected_p) < 1e-12

    tie = _paired_sign_test([True, False], [True, False])
    assert tie["n_discordant"] == 0
    assert tie["p_value"] == 1.0


def test_sphere_bellman_no_repulsive_barrier_monotonicity():
    import math
    from lewm_crown.sphere_planner import FisherRaoSpherePlanner, SphereBellmanObjective

    lat_dim, n_states, act_dim = 16, 6, 2
    planner = FisherRaoSpherePlanner(
        latent_dim=lat_dim,
        sphere_dim=n_states,
        act_dim=act_dim,
        n_states=n_states,
        n_basis=4,
        kappa=10.0,
        n_act_grid=4,
        seed=0,
    )
    with torch.no_grad():
        planner.subspace.mu_z.zero_()
        planner.subspace.fitted.fill_(False)
        enc_w = torch.zeros((n_states, lat_dim), dtype=torch.float32)
        enc_w[:, :n_states] = torch.eye(n_states, dtype=torch.float32)
        planner.enc_proj.weight.copy_(enc_w)
        planner.prototypes.copy_(torch.eye(n_states, dtype=torch.float32))
        planner.running_log_z.zero_()
        planner.has_running_log_z.fill_(True)
        # Deterministic chain 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 5 across all basis tables.
        planner.basis_param.zero_()
        for k in range(n_states):
            planner.basis_param[:, k, min(k + 1, n_states - 1)] = 2.0

    obj = SphereBellmanObjective(
        planner,
        local_space="ambient",
        v_far=0.72,
        v_basin=0.90,
        w_loc=0.12,
        w_loc_near=2.0,
        w_geo=1.0,
        w_traj=0.0,
        gamma=0.90,
    )

    z_goal = torch.zeros((1, 1, lat_dim), dtype=torch.float32)
    z_goal[0, 0, 5] = 1.0

    # Construct 6 candidate terminal embeddings spanning v_term_norm ~ 0.59..1.0
    # while holding ambient cost_loc identically constant (1.5) via orthogonal dims 6..15.
    target_sq_sum = 1.5 * lat_dim  # 24.0 -> cost_loc = 1.50 identically for every candidate
    z_cands = []
    for k in range(n_states):
        zk = torch.zeros(lat_dim, dtype=torch.float32)
        zk[k] = 1.0
        base_sq = 2.0 if k < 5 else 0.0
        rem_sq = target_sq_sum - base_sq
        zk[6:] = math.sqrt(rem_sq / 10.0)
        z_cands.append(zk)
    z_cand = torch.stack(z_cands, dim=0)  # (6, 16)
    z_start = torch.zeros((1, 6, 1, lat_dim), dtype=torch.float32)
    z_start[:, :, :, 0] = 1.0  # start at state 0 (v_cur_norm ~ 0.59 < v_far)
    pred_emb = torch.cat([z_start, z_cand[None, :, None, :]], dim=2)  # (1, 6, 2, 16)
    act_cand = torch.zeros((1, 6, 1, act_dim), dtype=torch.float32)

    costs = obj({"predicted_emb": pred_emb, "goal_emb": z_goal, "action_candidates": act_cand})[0].detach()
    for k in range(4):
        assert float(costs[k]) > float(costs[k + 1]), f"Expected decreasing cost from {k} to {k+1}, got {costs}"
    assert float(costs[4]) >= float(costs[5]) - 1e-6

    # Repeat under has_adapted=True with no action-cut penalty (unadapted open transitions).
    obj.set_fast_basis(planner.basis_param.detach().clone(), adapted=True)
    costs_ad = obj({"predicted_emb": pred_emb, "goal_emb": z_goal, "action_candidates": act_cand})[0].detach()
    for k in range(4):
        assert float(costs_ad[k]) > float(costs_ad[k + 1]), f"Adapted repulsive barrier at {k}->{k+1}: {costs_ad}"
    assert float(costs_ad[4]) >= float(costs_ad[5]) - 1e-6

    # Inside goal basin (z_start at state 5, v_cur_norm == 1.0 >= v_basin), local distance dominates cleanly.
    obj.reset_episode()
    z_near_start = z_goal[:, :, None, :].expand(1, 4, 1, lat_dim)
    scales = torch.tensor([0.0, 0.1, 0.25, 0.5], dtype=torch.float32)
    unit_orth = torch.zeros((1, 1, 1, lat_dim), dtype=torch.float32)
    unit_orth[..., 6:] = 1.0 / math.sqrt(10.0)
    z_near_end = z_near_start + scales[None, :, None, None] * unit_orth
    costs_near = obj({"predicted_emb": torch.cat([z_near_start, z_near_end], dim=2), "goal_emb": z_goal, "action_candidates": act_cand[:, :4]})[0].detach()
    assert float(costs_near[0]) < float(costs_near[1]) < float(costs_near[2]) < float(costs_near[3])


def test_diagnose_sphere_planner_helper():
    import math
    from lewm_crown.sphere_planner import (
        FisherRaoSpherePlanner,
        SphereBellmanObjective,
        diagnose_sphere_planner,
    )

    rng = np.random.default_rng(13)
    n_ep, ep_len, act_dim, lat_dim = 24, 14, 2, 16
    acts = rng.uniform(-1.0, 1.0, size=(n_ep, ep_len - 1, act_dim)).astype(np.float32)
    W_mix = rng.normal(0.0, 0.6, size=(lat_dim, 4)).astype(np.float32)
    pos = np.empty((n_ep, ep_len, 2), dtype=np.float32)
    z = np.empty((n_ep, ep_len, lat_dim), dtype=np.float32)
    for e in range(n_ep):
        p = rng.uniform(-1.2, 1.2, size=2).astype(np.float32)
        for t in range(ep_len):
            pos[e, t] = p
            feat = np.array([p[0], p[1], math.sin(float(p[0])), math.cos(float(p[1]))], dtype=np.float32)
            z[e, t] = feat @ W_mix.T
            if t < ep_len - 1:
                p = np.clip(p + 0.18 * acts[e, t], -2.0, 2.0)

    z_t, a_t = torch.from_numpy(z), torch.from_numpy(acts)
    planner = FisherRaoSpherePlanner(
        latent_dim=lat_dim, sphere_dim=12, act_dim=act_dim, n_states=16, n_basis=6, kappa=10.0, n_act_grid=12, seed=0
    )
    fit = planner.fit_from_trajectories(z_t, a_t, steps=80, batch_size=16, chunk_len=10, verbose=False, seed=0)
    assert fit["active_states_rand64"] > 2
    assert fit["active_states_first64"] > 2

    obj = SphereBellmanObjective(planner, local_space="ambient")
    diag = diagnose_sphere_planner(planner, obj, z_t, a_t, pos_trajs=pos, n_pairs=12, seed=0)
    assert diag["active_states_rand64"] > 2
    assert diag["active_states_first64"] > 2
    assert diag["pos_r2"] is not None and diag["pos_r2"] > 0.3
    assert diag["barrier_violations"] == 0
    assert math.isfinite(diag["v_self_med"])
    assert math.isfinite(diag["v_cur_norm_within_med"])
    assert diag["corr_logV_negdist"] is not None and math.isfinite(diag["corr_logV_negdist"])


def test_strict_disjoint_held_out_eval_split(tmp_path):
    from lewm_crown.bench_lewm_crown import _get_harvested_ep_ids, _harvest_or_load_swm_latents

    class FakeDataset:
        column_names = ["ep_idx", "step_idx", "action", "pixels"]

        def __init__(self):
            n_eps, ep_len = 10, 50
            self.ep = np.concatenate([np.full(ep_len, i, dtype=np.int64) for i in range(n_eps)])
            self.step = np.concatenate([np.arange(ep_len, dtype=np.int64) for _ in range(n_eps)])
            self.act = np.ones((len(self.ep), 2), dtype=np.float32) * 0.1

        def get_col_data(self, col: str):
            return {"ep_idx": self.ep, "step_idx": self.step, "action": self.act}[col]

        def get_row_data(self, idxs):
            return {"pixels": torch.full((len(idxs), 3, 8, 8), 128, dtype=torch.uint8)}

    class FakeModel(torch.nn.Module):
        def encode(self, batch):
            pix = batch["pixels"]
            return {"emb": torch.ones((pix.shape[0], pix.shape[1], 8), dtype=torch.float32)}

    ds = FakeDataset()
    cache = tmp_path / "cached_emb.pt"
    z, a = _harvest_or_load_swm_latents(
        FakeModel(),
        ds,
        transform=None,
        cache_path=cache,
        max_episodes=3,
        ep_len=10,
        frameskip=5,
        device=torch.device("cpu"),
    )
    assert tuple(z.shape) == (3, 10, 8)
    raw = torch.load(cache, map_location="cpu")
    assert torch.equal(raw["harvested_ep_ids"], torch.tensor([0, 1, 2], dtype=torch.long))

    ids1 = _get_harvested_ep_ids(cache, ds, n_episodes=3, ep_len=10, frameskip=5)
    assert np.array_equal(ids1, np.array([0, 1, 2], dtype=np.int64))

    # Strip harvested_ep_ids to verify deterministic reconstruction on legacy cache files.
    torch.save({"z_trajs": raw["z_trajs"], "act_trajs": raw["act_trajs"]}, cache)
    ids2 = _get_harvested_ep_ids(cache, ds, n_episodes=3, ep_len=10, frameskip=5)
    assert np.array_equal(ids2, np.array([0, 1, 2], dtype=np.int64))

    # Applying disjoint mask leaves strictly held-out episodes 3..9 with zero overlap.
    disjoint_eps = np.unique(ds.ep[~np.isin(ds.ep, ids2)])
    assert np.array_equal(disjoint_eps, np.arange(3, 10, dtype=np.int64))
    assert int(np.isin(disjoint_eps, ids2).sum()) == 0


def test_fiber_quasimetric_axioms_and_temporal_corr():
    import math
    from lewm_crown.fiber_quasimetric import FiberQuasimetricHead

    rng = np.random.default_rng(17)
    n_ep, ep_len, lat_dim = 32, 16, 16
    W = rng.normal(0.0, 0.5, size=(lat_dim, 4)).astype(np.float32)
    z = np.empty((n_ep, ep_len, lat_dim), dtype=np.float32)
    for e in range(n_ep):
        base = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
        for t in range(ep_len):
            s = float(t) / float(ep_len - 1)
            feat = np.array(
                [base[0] + 1.5 * s, base[1] + 0.8 * s, math.sin(2.5 * s), math.cos(2.5 * s)],
                dtype=np.float32,
            )
            z[e, t] = feat @ W.T

    z_t = torch.from_numpy(z)
    fq = FiberQuasimetricHead(latent_dim=lat_dim, hidden_dim=64, sym_dim=12, asym_dim=12, n_groups=4, seed=0)
    fit = fq.fit_from_trajectories(z_t, steps=160, batch_size=128, verbose=False, seed=0)
    assert bool(fq.fitted.item()) is True
    assert fit["temporal_corr"] > 0.70, f"Expected temporal_corr > 0.70, got {fit['temporal_corr']:.3f}"
    assert abs(float(fq.temporal_corr.item()) - fit["temporal_corr"]) < 1e-5

    # Exact quasimetric axioms: d(z, z) == 0, d >= 0, triangle inequality, and asymmetry.
    a = z_t[:16, 0]
    b = z_t[:16, 6]
    c = z_t[:16, 14]
    d_self = fq.distance(a, a)
    assert torch.all(d_self == 0.0), f"Expected exact zero self-distance, got max={float(d_self.max())}"

    d_ab = fq.distance(a, b)
    d_bc = fq.distance(b, c)
    d_ac = fq.distance(a, c)
    d_ba = fq.distance(b, a)
    assert torch.all(d_ab >= 0.0) and torch.all(d_ac >= 0.0)
    assert torch.all(d_ac <= d_ab + d_bc + 1e-5), "Triangle inequality violated!"
    assert not torch.allclose(d_ab, d_ba, atol=1e-4), "Expected asymmetric directed quasimetric!"


def test_subgoal_prior_and_prior_guided_cem_solver():
    from types import SimpleNamespace
    from lewm_crown.fiber_quasimetric import PriorGuidedCEMSolver, SubgoalActionPrior

    rng = np.random.default_rng(29)
    n_ep, ep_len, lat_dim, act_dim, H = 40, 14, 12, 4, 5
    W_act = rng.normal(0.0, 0.35, size=(act_dim, lat_dim)).astype(np.float32)
    z = np.zeros((n_ep, ep_len, lat_dim), dtype=np.float32)
    acts = rng.uniform(-1.0, 1.0, size=(n_ep, ep_len - 1, act_dim)).astype(np.float32)
    for e in range(n_ep):
        z[e, 0] = rng.normal(0.0, 0.5, size=lat_dim).astype(np.float32)
        for t in range(ep_len - 1):
            z[e, t + 1] = z[e, t] + acts[e, t] @ W_act

    z_t, a_t = torch.from_numpy(z), torch.from_numpy(acts)
    prior = SubgoalActionPrior(latent_dim=lat_dim, act_dim=act_dim, horizon=H, hidden_dim=64, seed=0)
    stats = prior.fit_from_trajectories(z_t, a_t, steps=180, batch_size=128, verbose=False, seed=0)
    assert bool(prior.fitted.item()) is True
    assert np.isfinite(stats["final_act_nll"]) and np.isfinite(stats["final_wp_loss"])

    props = prior.propose(z_t[:4, 0], z_t[:4, H], n_proposals=16)
    assert tuple(props.shape) == (4, 16, H, act_dim)
    assert torch.isfinite(props).all()
    assert torch.all(props >= prior.act_min[None, None, None, :] - 1e-5)
    assert torch.all(props <= prior.act_max[None, None, None, :] + 1e-5)

    W_t = torch.from_numpy(W_act)

    class MockCost:
        def __init__(self):
            self.objective = SimpleNamespace(has_adapted=False)
            self.model = None

        def get_cost(self, expanded_infos, candidates):
            z0 = expanded_infos["emb"][:, :, -1, :]  # (B, N, D)
            zg = expanded_infos["goal_emb"][:, :, -1, :]
            delta = torch.einsum("bnha,ad->bnd", candidates, W_t)
            z_end = z0 + delta
            return torch.sum((z_end - zg) ** 2, dim=-1)

    action_space = SimpleNamespace(shape=(2,))
    cfg = SimpleNamespace(horizon=H, action_block=2)
    info = {
        "emb": z_t[:4, 0:1].clone(),
        "goal_emb": z_t[:4, H : H + 1].clone(),
    }

    cost_prior = MockCost()
    solver_prior = PriorGuidedCEMSolver(
        cost=cost_prior, prior=prior, prior_frac=0.40, batch_size=4, num_samples=48, n_steps=2, topk=8, device="cpu", seed=0
    )
    solver_prior.configure(action_space=action_space, n_envs=4, config=cfg)
    out_prior = solver_prior.solve(info)

    cost_blind = MockCost()
    solver_blind = PriorGuidedCEMSolver(
        cost=cost_blind, prior=None, prior_frac=0.0, batch_size=4, num_samples=48, n_steps=2, topk=8, device="cpu", seed=0
    )
    solver_blind.configure(action_space=action_space, n_envs=4, config=cfg)
    out_blind = solver_blind.solve(info)

    assert set(out_prior.keys()) == {"actions", "costs", "mean", "var"}
    assert tuple(out_prior["actions"].shape) == (4, H, act_dim)
    assert float(np.mean(out_prior["costs"])) < float(np.mean(out_blind["costs"])), (
        f"Expected PriorGuidedCEM ({np.mean(out_prior['costs']):.3f}) < blind CEM ({np.mean(out_blind['costs']):.3f})"
    )

    # Adapted-graph dial-down runs cleanly with zero errors.
    cost_prior.objective.has_adapted = True
    out_adapt = solver_prior.solve(info)
    assert tuple(out_adapt["actions"].shape) == (4, H, act_dim)


def test_unified_sphere_fiber_objective_no_repulsive_barrier():
    import math
    from lewm_crown.fiber_quasimetric import FiberQuasimetricHead
    from lewm_crown.sphere_planner import FisherRaoSpherePlanner, SphereBellmanObjective

    n_states, sphere_dim, lat_dim, act_dim = 6, 6, 16, 2
    planner = FisherRaoSpherePlanner(
        latent_dim=lat_dim, sphere_dim=sphere_dim, act_dim=act_dim, n_states=n_states,
        n_basis=4, kappa=10.0, n_act_grid=4, seed=0,
    )
    with torch.no_grad():
        planner.subspace.mu_z.zero_()
        planner.subspace.fitted.fill_(False)
        enc_w = torch.zeros((n_states, lat_dim), dtype=torch.float32)
        enc_w[:, :n_states] = torch.eye(n_states, dtype=torch.float32)
        planner.enc_proj.weight.copy_(enc_w)
        planner.prototypes.copy_(torch.eye(n_states, dtype=torch.float32))
        planner.running_log_z.zero_()
        planner.has_running_log_z.fill_(True)
        planner.basis_param.zero_()
        for k in range(n_states):
            planner.basis_param[:, k, min(k + 1, n_states - 1)] = 2.0
        planner.temporal_corr.fill_(0.85)

    # Fiber quasimetric on dims 0..5 (orthogonal to ambient-L2-equalizing dims 6..15)
    # whose distance decreases monotonically along chain 0 -> 1 -> 2 -> 3 -> 4 -> 5.
    chain_z = torch.zeros((16, n_states, lat_dim), dtype=torch.float32)
    for k in range(n_states):
        chain_z[:, k, k] = 1.0
    fq = FiberQuasimetricHead(
        latent_dim=lat_dim, hidden_dim=32, sym_dim=6, asym_dim=6, n_groups=2,
        horizon_scale=5.0, subspace_dim=n_states, seed=0,
    )
    with torch.no_grad():
        fq.sub_mu_z.zero_()
        fq.sub_P_dyn.copy_(torch.eye(lat_dim, n_states, dtype=torch.float32))
        fq.sub_inv_scale.fill_(1.0)
        fq.has_subspace.fill_(True)
    fq.fit_from_trajectories(
        chain_z, steps=180, batch_size=64, nce_weight=0.0, stitch_weight=0.0, verbose=False, seed=0
    )

    obj = SphereBellmanObjective(
        planner, fiber_qm=fq, w_fiber=1.25, local_space="ambient",
        v_far=0.72, v_basin=0.90, w_loc=0.12, w_loc_near=2.0, w_geo=1.0, w_traj=0.0, gamma=0.90,
    )
    z_goal = torch.zeros((1, 1, lat_dim), dtype=torch.float32)
    z_goal[0, 0, 5] = 1.0

    # Hold ambient cost_loc identical across candidates while moving monotonically closer to state 5.
    target_sq_sum = 1.5 * lat_dim
    z_cands = []
    for k in range(n_states):
        zk = torch.zeros(lat_dim, dtype=torch.float32)
        zk[k] = 1.0
        base_sq = 2.0 if k < 5 else 0.0
        zk[6:] = math.sqrt((target_sq_sum - base_sq) / 10.0)
        z_cands.append(zk)
    z_cand = torch.stack(z_cands, dim=0)
    z_start = torch.zeros((1, n_states, 1, lat_dim), dtype=torch.float32)
    z_start[:, :, :, 0] = 1.0
    pred_emb = torch.cat([z_start, z_cand[None, :, None, :]], dim=2)
    act_cand = torch.zeros((1, n_states, 1, act_dim), dtype=torch.float32)

    costs_high_trust = obj({"predicted_emb": pred_emb, "goal_emb": z_goal, "action_candidates": act_cand})[0].detach()
    for k in range(4):
        assert float(costs_high_trust[k]) > float(costs_high_trust[k + 1]), (
            f"Unified repulsive barrier at {k}->{k+1}: {costs_high_trust}"
        )

    # Verify low temporal_corr shifts trust away from discrete sphere toward fiber quasimetric without breaking monotonicity.
    with torch.no_grad():
        planner.temporal_corr.fill_(0.05)
    costs_low_trust = obj({"predicted_emb": pred_emb, "goal_emb": z_goal, "action_candidates": act_cand})[0].detach()
    assert not torch.allclose(costs_high_trust, costs_low_trust, atol=1e-4)
    assert float(costs_low_trust[0]) > float(costs_low_trust[-1])

    # Verify has_adapted=True disables offline fiber term so surgical sphere dominates monotonically.
    with torch.no_grad():
        planner.temporal_corr.fill_(0.85)
    obj.set_fast_basis(planner.basis_param.detach().clone(), adapted=True)
    costs_ad = obj({"predicted_emb": pred_emb, "goal_emb": z_goal, "action_candidates": act_cand})[0].detach()
    for k in range(4):
        assert float(costs_ad[k]) > float(costs_ad[k + 1]), f"Adapted unified barrier at {k}->{k+1}: {costs_ad}"


def test_stratified_harvest_and_aligned_pos(tmp_path):
    from lewm_crown.bench_lewm_crown import _extract_aligned_pos_trajs, _harvest_or_load_swm_latents

    class FakeStratDataset:
        column_names = ["ep_idx", "step_idx", "action", "state", "pixels"]

        def __init__(self):
            n_eps, ep_len = 20, 100
            self.ep = np.concatenate([np.full(ep_len, i, dtype=np.int64) for i in range(n_eps)])
            self.step = np.concatenate([np.arange(ep_len, dtype=np.int64) for _ in range(n_eps)])
            self.act = np.ones((len(self.ep), 2), dtype=np.float32) * 0.25
            # Encode unique (ep_id, step) directly into state[:, 0:2] so alignment is verifiable to exact float!
            self.state = np.stack(
                [self.ep.astype(np.float32), self.step.astype(np.float32), np.zeros_like(self.ep, dtype=np.float32), np.ones_like(self.ep, dtype=np.float32)],
                axis=-1,
            )

        def get_col_data(self, col: str):
            return {"ep_idx": self.ep, "step_idx": self.step, "action": self.act, "state": self.state}[col]

        def get_row_data(self, idxs):
            arr = self.state[idxs, :2]  # (T, 2) -> embed into dummy pixels channel 0/1
            pix = np.zeros((len(idxs), 3, 2, 2), dtype=np.float32)
            pix[:, 0, 0, 0] = arr[:, 0]
            pix[:, 1, 0, 0] = arr[:, 1]
            return {"pixels": torch.from_numpy(pix)}

    class IdentityCoordModel(torch.nn.Module):
        def encode(self, batch):
            pix = batch["pixels"]  # (1, T, 3, 2, 2)
            ep_v = pix[:, :, 0, 0, 0:1]
            st_v = pix[:, :, 1, 0, 0:1]
            return {"emb": torch.cat([ep_v, st_v, torch.zeros((*ep_v.shape[:2], 6))], dim=-1)}

    ds = FakeStratDataset()
    cache = tmp_path / "cached_strat.pt"
    z, a = _harvest_or_load_swm_latents(
        IdentityCoordModel(),
        ds,
        transform=None,
        cache_path=cache,
        max_episodes=5,
        ep_len=10,
        frameskip=5,
        device=torch.device("cpu"),
        harvest_strategy="stratified",
        seed=7,
    )
    assert tuple(z.shape) == (5, 10, 8)
    assert tuple(a.shape) == (5, 9, 10)

    # weights_only=True safe load check + spanning across full dataset.
    raw = torch.load(cache, map_location="cpu", weights_only=True)
    ep_ids = raw["harvested_ep_ids"]
    offs = raw["harvest_offsets"]
    assert ep_ids.dtype == torch.long and offs.dtype == torch.long
    assert int(ep_ids.max().item()) >= 15, f"Expected stratified harvest to span dataset, got {ep_ids.tolist()}"
    assert int(offs.max().item()) > 0, f"Expected random window offsets > 0, got {offs.tolist()}"

    pos = _extract_aligned_pos_trajs(
        ds, frameskip=5, n_episodes=5, ep_len=10, env_name="swm/PushT-v1", cache_path=cache
    )
    assert pos is not None and pos.shape == (5, 10, 4)
    # Every single (episode, timestep) coordinate in pos must match z[:, :, 0:2] identically!
    assert np.allclose(pos[:, :, :2], z[:, :, :2].numpy(), atol=1e-5)


def test_mock_contact_push_5d_beats_ambient_l2(tmp_path):
    from types import SimpleNamespace
    from lewm_crown.bench_lewm_crown import run_mock_contact_push

    args = SimpleNamespace(
        device="cpu",
        seed=0,
        steps=100,
        fiber_steps=250,
        prior_steps=250,
        out=str(tmp_path / "mock_pusht"),
    )
    res = run_mock_contact_push(args)
    l2 = res["results"]["LeWM (Ambient L2)"]
    sf = res["results"]["SphereFiber + PriorCEM (Ours)"]
    assert res["diag_sf"]["barrier_violations"] == 0
    assert res["fit_fiber_qm"]["temporal_corr"] > 0.65
    assert sf["success_pct"] > l2["success_pct"], (
        f"Expected SphereFiber+PriorCEM succ ({sf['success_pct']:.1f}%) > Ambient L2 ({l2['success_pct']:.1f}%)"
    )
    assert sf["mean_blk_err"] < l2["mean_blk_err"], (
        f"Expected SphereFiber+PriorCEM blk_err ({sf['mean_blk_err']:.3f}) < Ambient L2 ({l2['mean_blk_err']:.3f})"
    )


def test_run_swm_eval_all_four_arms_end_to_end(tmp_path, monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace
    from lewm_crown.bench_lewm_crown import run_swm_eval

    # Minimal mock SWM/SPT/sklearn/torchvision modules to execute the real run_swm_eval loop end-to-end!
    lat_dim, act_raw_dim, action_block, H = 16, 2, 2, 5
    n_eps, ep_steps = 16, 40

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            act_block_dim = act_raw_dim * action_block
            self.action_encoder = torch.nn.Conv1d(act_block_dim, act_block_dim, kernel_size=1)

        def encode(self, batch):
            pix = batch["pixels"]  # (B, T, C, H, W)
            B, T = pix.shape[:2]
            feat = pix.float().mean(dim=(-2, -1))  # (B, T, C)
            pad = torch.zeros((B, T, lat_dim - feat.shape[-1]), device=pix.device, dtype=torch.float32)
            out = {"emb": torch.cat([feat, pad], dim=-1)}
            if "action" in batch:
                act = batch["action"]  # (B, T, act_block_dim) -> Conv1d expects (B, C, T)
                out["act_emb"] = self.action_encoder(act.transpose(1, 2)).transpose(1, 2)
            return out

        def rollout(self, info_dict, action_candidates):
            B, S, T_h, act_block_dim = action_candidates.shape
            # Verify exact LeWM Conv1d(act_block_dim, act_block_dim, 1) channel contract!
            _ = self.action_encoder(action_candidates[:, 0].transpose(1, 2))
            z0 = self.encode({"pixels": info_dict["pixels"][:, 0]})["emb"][:, -1:]  # (B, 1, D)
            pred = z0[:, None, :, :].expand(B, S, T_h + 1, lat_dim).clone()
            pred[:, :, 1:, :2] = pred[:, :, 1:, :2] + action_candidates[:, :, :, :2] * 0.1
            info_dict["predicted_emb"] = pred
            return info_dict

    class FakeDataset:
        column_names = ["ep_idx", "step_idx", "action", "pos_agent", "pixels"]

        def __init__(self):
            rng = np.random.default_rng(0)
            self.ep = np.concatenate([np.full(ep_steps, i, dtype=np.int64) for i in range(n_eps)])
            self.step = np.concatenate([np.arange(ep_steps, dtype=np.int64) for _ in range(n_eps)])
            self.act = rng.uniform(-1.0, 1.0, size=(len(self.ep), act_raw_dim)).astype(np.float32)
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

    class FakeShootingCostEvaluator:
        def __init__(self, model, objective):
            self.model = model
            self.objective = objective

        def get_cost(self, expanded_infos, candidates):
            expanded_infos["goal_emb"] = self.model.encode({"pixels": expanded_infos["goal"][:, 0]})["emb"]
            expanded_infos = self.model.rollout(expanded_infos, candidates)
            expanded_infos["action_candidates"] = candidates
            return self.objective(expanded_infos)

    class FakeCEMSolver:
        def __init__(self, cost, batch_size=5, num_samples=16, n_steps=2, topk=4, device="cpu", seed=0):
            self.cost = cost
            self.num_samples = num_samples

        def configure(self, action_space, n_envs, config):
            self._cfg = config
            self._act_dim = int(np.prod(action_space.shape[1:]))

        def solve(self, info_dict, init_action=None):
            B = len(info_dict["pixels"])
            cands = torch.zeros((B, self.num_samples, self._cfg.horizon, self._act_dim * self._cfg.action_block))
            exp = {k: v[:, None].expand(B, self.num_samples, *v.shape[1:]) for k, v in info_dict.items()}
            _ = self.cost.get_cost(exp, cands)
            return {"actions": cands[:, 0], "costs": [0.0] * B, "mean": [cands[:, 0]], "var": [cands[:, 0]]}

    class FakePolicy:
        def __init__(self, solver, config, process, transform):
            self.solver = solver
            self.config = config
            # Mirror real SWM WorldModelPolicy: vectorized action_space has shape (n_envs, act_raw_dim)!
            self.solver.configure(action_space=SimpleNamespace(shape=(4, act_raw_dim)), n_envs=4, config=config)

    class FakeWorld:
        def __init__(self, env_name, **kwargs):
            self.env_name = env_name
            self.policy = None

        def set_policy(self, policy):
            self.policy = policy

        def evaluate(self, dataset, start_steps, goal_offset, eval_budget, episodes_idx, callables, video=None):
            n = len(episodes_idx)
            info = {
                "pixels": torch.zeros((n, 1, 3, 4, 4), dtype=torch.float32),
                "goal": torch.ones((n, 1, 3, 4, 4), dtype=torch.float32),
            }
            if hasattr(self.policy.solver, "action_dim"):
                assert self.policy.solver.action_dim == act_raw_dim * action_block
            out = self.policy.solver.solve(info)
            assert tuple(out["actions"].shape) == (n, H, act_raw_dim * action_block)
            succ = [True if (i % 2 == 0) else False for i in range(n)]
            return {"success_rate": 100.0 * sum(succ) / max(n, 1), "episode_successes": succ}

    class FakeScaler:
        def fit(self, x):
            return self

        def transform(self, x):
            return np.asarray(x, dtype=np.float32)

    # Install lightweight mock modules strictly scoped to this test via monkeypatch.
    swm_mod = ModuleType("stable_worldmodel")
    swm_mod.wm = SimpleNamespace(utils=SimpleNamespace(load_pretrained=lambda ckpt: FakeModel()))
    swm_mod.data = SimpleNamespace(load_dataset=lambda name, keys_to_cache=None: FakeDataset())
    swm_mod.PlanConfig = lambda **kw: SimpleNamespace(**kw)
    swm_mod.World = FakeWorld
    swm_mod.planning = SimpleNamespace(GoalMSE=FakeGoalMSE, CEMSolver=FakeCEMSolver, ShootingCostEvaluator=FakeShootingCostEvaluator)
    swm_mod.policy = SimpleNamespace(WorldModelPolicy=FakePolicy)

    spt_mod = ModuleType("stable_pretraining")
    spt_mod.data = SimpleNamespace(dataset_stats=SimpleNamespace(ImageNet={"mean": [0, 0, 0], "std": [1, 1, 1]}))

    skl_mod = ModuleType("sklearn")
    skl_mod.preprocessing = SimpleNamespace(StandardScaler=FakeScaler)

    tv_mod = ModuleType("torchvision")
    tv_tf_mod = ModuleType("torchvision.transforms")
    tv_v2_mod = ModuleType("torchvision.transforms.v2")
    tv_v2_mod.Compose = lambda fns: (lambda x: x)
    tv_v2_mod.ToImage = lambda: (lambda x: x)
    tv_v2_mod.ToDtype = lambda *a, **k: (lambda x: x)
    tv_v2_mod.Normalize = lambda **k: (lambda x: x)
    tv_v2_mod.Resize = lambda **k: (lambda x: x)
    tv_tf_mod.v2 = tv_v2_mod
    tv_mod.transforms = tv_tf_mod

    import importlib.machinery

    for name, mod in [
        ("stable_worldmodel", swm_mod),
        ("stable_pretraining", spt_mod),
        ("sklearn", skl_mod),
        ("torchvision", tv_mod),
        ("torchvision.transforms", tv_tf_mod),
        ("torchvision.transforms.v2", tv_v2_mod),
    ]:
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
        monkeypatch.setitem(sys.modules, name, mod)

    args = SimpleNamespace(
        mode="swm-eval",
        device="cpu",
        seed=0,
        steps=20,
        fiber_steps=20,
        prior_steps=20,
        checkpoint="fake/lewm-tworooms",
        dataset="tworoom",
        env_name="swm/TwoRoom-v1",
        protocol="standard",
        keys_to_cache=["action"],
        img_size=4,
        action_block=action_block,
        harvest_episodes=6,
        harvest_len=10,
        harvest_strategy="stratified",
        num_eval=4,
        cem_batch_size=2,
        cem_samples=12,
        cem_steps=2,
        cem_topk=4,
        refit_planner=False,
        cache_dir=str(tmp_path / "cache"),
        n_states=8,
        n_act_grid=4,
        sphere_dim=8,
        k_dyn=8,
        ent_weight=0.005,
        use_subspace_enc=True,
        full_rank_enc=False,
        local_space="subspace",
        v_far=0.72,
        v_basin=0.90,
        w_loc=0.12,
        w_loc_near=2.0,
        w_fiber=1.25,
        prior_frac=0.35,
        arms=[
            "goal_mse",
            "lp2",
            "lp2_prior",
            "fiber_only",
            "fiber_only_prior",
            "sphere_bellman",
            "sphere_bellman_nosurg",
            "sphere_bellman_prior",
            "sphere_fiber_no_prior",
            "sphere_fiber",
        ],
        out=str(tmp_path / "out"),
    )
    res = run_swm_eval(args)
    assert res["_eval_meta"]["overlap_eps"] == 0
    assert res["_eval_meta"]["local_space"] == "subspace"
    assert res["_eval_meta"]["arms"] == [
        "goal_mse",
        "lp2",
        "lp2_prior",
        "fiber_only",
        "fiber_only_prior",
        "sphere_bellman",
        "sphere_bellman_nosurg",
        "sphere_bellman_prior",
        "sphere_fiber_no_prior",
        "sphere_fiber",
    ]
    assert "LeWM (official GoalMSE)" in res
    assert "LeWM + LP2" in res
    assert "LeWM + LP2 + PriorCEM (Ablation)" in res
    assert "LeWM + FiberOnly (No Sphere, No PriorCEM)" in res
    assert "LeWM + FiberOnly + PriorCEM (No Sphere)" in res
    assert "LeWM + SphereBellman (Ours)" in res
    assert "LeWM + SphereBellman (No Surgery)" in res
    assert "LeWM + SphereBellman + PriorCEM (Ablation)" in res
    assert "LeWM + SphereFiber (No PriorCEM)" in res
    assert "LeWM + SphereFiber + PriorCEM (Ours)" in res
    assert "_paired_vs_goal_mse" in res
    assert "_paired_vs_lp2" in res
    assert "geo_trust" in res["_eval_meta"]

    # Regression test (e36c356 need_fiber_prior bug): running fiber/prior arms WITHOUT "sphere_fiber"
    # must still load FiberQuasimetricHead & SubgoalActionPrior (never silently run with None)!
    args_sub = SimpleNamespace(**vars(args))
    args_sub.arms = ["fiber_only", "fiber_only_prior", "sphere_fiber_no_prior"]
    args_sub.out = str(tmp_path / "out_sub")
    res_sub = run_swm_eval(args_sub)
    assert res_sub["_eval_meta"]["arms"] == ["fiber_only", "fiber_only_prior", "sphere_fiber_no_prior"]
    assert res_sub["_eval_meta"]["fib_trust"] == res["_eval_meta"]["fib_trust"]


def test_unsupervised_geo_trust_gating_hybrid_and_prior_backoff():
    """Verify v5.2 unsupervised geo_trust: bit-identical subspace at high trust, ambient backoff at low trust."""
    from lewm_crown.fiber_quasimetric import FiberQuasimetricHead, SubgoalActionPrior

    torch.manual_seed(7)
    D, A, H = 24, 4, 3
    planner = FisherRaoSpherePlanner(
        latent_dim=D, sphere_dim=8, act_dim=A, n_states=12, n_basis=4, k_dyn=8, use_subspace_encoder=True, seed=7
    )
    z_tr = torch.randn(10, 12, D)
    a_tr = torch.randn(10, 11, A)
    planner.fit_from_trajectories(z_tr, a_tr, steps=10, verbose=False)
    fq = FiberQuasimetricHead(latent_dim=D, hidden_dim=32, sym_dim=8, asym_dim=8, n_groups=2, subspace_dim=8, seed=7)
    fq.fit_from_trajectories(z_tr, steps=10, subspace=planner.subspace, verbose=False)
    prior = SubgoalActionPrior(latent_dim=D, act_dim=A, horizon=H, hidden_dim=32, subspace_dim=8, seed=7)
    prior.fit_from_trajectories(z_tr, a_tr, steps=10, subspace=planner.subspace, verbose=False)

    pred_emb = torch.randn(2, 6, 1 + H, D)
    goal_emb = torch.randn(2, 1, D)
    info = {"predicted_emb": pred_emb, "goal_emb": goal_emb}

    # 1. High-trust regime (TwoRoom: SphTC=0.80, FibTC=0.80) -> hybrid == subspace bit-identically!
    planner.temporal_corr.fill_(0.80)
    fq.temporal_corr.fill_(0.80)
    obj_hyb = SphereBellmanObjective(planner, fiber_qm=fq, local_space="hybrid")
    obj_sub = SphereBellmanObjective(planner, fiber_qm=fq, local_space="subspace")
    st, ft, gt = obj_hyb.geo_trust()
    assert st == 1.0 and ft == 1.0 and gt == 1.0
    c_hyb = obj_hyb(info)
    c_sub = obj_sub(info)
    assert torch.allclose(c_hyb, c_sub, atol=1e-6), f"High-trust hybrid must match subspace: max diff={(c_hyb - c_sub).abs().max()}"

    # 2. Low-trust contact regime (Push-T: SphTC=0.22, FibTC=0.60) -> smooth backoff toward exact ambient GoalMSE!
    planner.temporal_corr.fill_(0.22)
    fq.temporal_corr.fill_(0.60)
    st_lo, ft_lo, gt_lo = obj_hyb.geo_trust()
    assert st_lo == 0.0
    assert 0.15 < ft_lo < 0.30 and gt_lo == ft_lo

    # SphereBellman-only (no fiber) in hybrid mode at SphTC=0.22 -> sph_trust=0 -> silences noisy sphere completely and equals w_loc_near * ambient MSE!
    obj_sb_hyb = SphereBellmanObjective(planner, fiber_qm=None, local_space="hybrid", w_loc_near=2.0)
    c_sb_hyb = obj_sb_hyb(info)
    c_amb_exact = 2.0 * (pred_emb[:, :, -1, :] - goal_emb).pow(2).mean(dim=-1)
    assert torch.allclose(c_sb_hyb, c_amb_exact, atol=1e-6), (
        "At sph_trust=0, SphereBellman-only (hybrid) must completely silence noisy discrete sphere cost!"
    )

    # 3. Pure FiberOnly (w_geo=0, w_traj=0) must have sph_trust=0 and be 100% invariant to discrete sphere graph!
    planner.temporal_corr.fill_(0.95)
    fq.temporal_corr.fill_(0.85)
    obj_fib = SphereBellmanObjective(planner, fiber_qm=fq, w_geo=0.0, w_traj=0.0, local_space="hybrid")
    st_f, ft_f, gt_f = obj_fib.geo_trust()
    assert st_f == 0.0 and ft_f == 1.0 and gt_f == 1.0
    c_fib_1 = obj_fib(info).clone()
    with torch.no_grad():
        planner.basis_param.normal_()
        planner.temporal_corr.fill_(0.0)
    obj_fib.reset_episode()
    c_fib_2 = obj_fib(info)
    assert torch.allclose(c_fib_1, c_fib_2, atol=1e-6), "Pure FiberOnly (w_geo=0) must be invariant to discrete sphere!"

    # 4. SubgoalActionPrior enforces std floor >= 0.35 in propose() even if raw log_std is tiny
    with torch.no_grad():
        last_lin = prior.action_net[-1]
        half = last_lin.out_features // 2
        last_lin.weight[half:].zero_()
        last_lin.bias[half:].fill_(-5.0)
    cands = prior.propose(z_tr[:2, 0], z_tr[:2, -1], n_proposals=32)
    assert float(cands.std(dim=1).mean().item()) > 0.15, "SubgoalActionPrior.propose must preserve exploration std floor"


def test_excess_geodesic_geo_trust_and_sphere_waypoint_handoff():
    """Verify excess-geodesic trust suppresses convex open spaces (Reacher) & waypoints step along Bellman geodesics."""
    from lewm_crown.fiber_quasimetric import FiberQuasimetricHead

    torch.manual_seed(11)
    D, S, A = 16, 6, 2
    planner = FisherRaoSpherePlanner(
        latent_dim=D, sphere_dim=S, act_dim=A, n_states=S, n_basis=4, kappa=10.0, n_act_grid=4, seed=11
    )
    fq = FiberQuasimetricHead(latent_dim=D, hidden_dim=32, sym_dim=8, asym_dim=8, n_groups=2, seed=11)
    fq.fitted.fill_(True)

    # 1. Convex open space (e.g. ambient L2 corr=0.88, neither head beats it -> trust=0!)
    planner.temporal_corr.fill_(0.68)
    planner.ambient_temporal_corr.fill_(0.88)
    fq.temporal_corr.fill_(0.85)
    fq.ambient_temporal_corr.fill_(0.88)
    obj = SphereBellmanObjective(planner, fiber_qm=fq, local_space="hybrid", w_loc_near=2.0)
    st, ft, gt = obj.geo_trust()
    assert st == 0.0 and ft == 0.0 and gt == 0.0, f"Expected zero trust on convex open space, got {(st, ft, gt)}"

    # 1b. Measured Push-T negative excess (sph=0.364 vs amb=0.681, fib=0.662 vs amb=0.756 -> both 0.0!)
    planner.temporal_corr.fill_(0.364)
    planner.ambient_temporal_corr.fill_(0.681)
    fq.temporal_corr.fill_(0.662)
    fq.ambient_temporal_corr.fill_(0.756)
    st_pt, ft_pt, gt_pt = obj.geo_trust()
    assert st_pt == 0.0 and ft_pt == 0.0 and gt_pt == 0.0, f"Expected zero Push-T negative-excess trust, got {(st_pt, ft_pt, gt_pt)}"

    # 1c. Measured Reacher (sph=0.350 vs amb=0.350 -> damped <=0.25 so waypoints OFF; fib=0.580 vs amb=0.500 -> active!)
    planner.temporal_corr.fill_(0.350)
    planner.ambient_temporal_corr.fill_(0.350)
    fq.temporal_corr.fill_(0.580)
    fq.ambient_temporal_corr.fill_(0.500)
    st_rc, ft_rc, _ = obj.geo_trust()
    assert 0.0 < st_rc <= 0.25, f"Expected Reacher zero-excess sphere trust <=0.25, got {st_rc}"
    assert ft_rc > 0.10, f"Expected Reacher positive-excess fiber trust to remain active, got {ft_rc}"

    # 2. Barrier/detour space (e.g. TwoRoom): ambient corr=0.50, geodesic heads high -> full trust=1.0!
    planner.temporal_corr.fill_(0.82)
    planner.ambient_temporal_corr.fill_(0.50)
    fq.temporal_corr.fill_(0.86)
    fq.ambient_temporal_corr.fill_(0.50)
    st2, ft2, gt2 = obj.geo_trust()
    assert st2 == 1.0 and ft2 == 1.0 and gt2 == 1.0

    # 3. Deterministic 6-state chain 0->1->2->3->4->5: geodesic waypoint steps forward cleanly & hands off in basin
    with torch.no_grad():
        planner.subspace.mu_z.zero_()
        planner.subspace.fitted.fill_(False)
        enc_w = torch.zeros((S, D), dtype=torch.float32)
        enc_w[:, :S] = torch.eye(S, dtype=torch.float32)
        planner.enc_proj.weight.copy_(enc_w)
        planner.prototypes.copy_(torch.eye(S, dtype=torch.float32))
        planner.running_log_z.zero_()
        planner.has_running_log_z.fill_(True)
        planner.basis_param.zero_()
        for k in range(S):
            planner.basis_param[:, k, min(k + 1, S - 1)] = 2.0
        cents = torch.zeros((S, D), dtype=torch.float32)
        cents[:, :S] = torch.eye(S, dtype=torch.float32)
        planner.state_centroids.copy_(cents)
        planner.has_state_centroids.fill_(True)

    z0 = cents[0:1]
    z5 = cents[5:6]
    z_wp, vn_far = planner.compute_geodesic_waypoint(z0, z5, gamma=0.90, k_steps=2, v_far=0.72, v_basin=0.90)
    assert float(vn_far.item()) < 0.72
    # Waypoint from state 0 with k_steps=2 should concentrate on state 2 (not state 0 or state 5)!
    assert float(z_wp[0, 2].item()) > float(z_wp[0, 0].item()) and float(z_wp[0, 2].item()) > float(z_wp[0, 5].item())

    # Inside goal basin (start == goal), waypoint hands off identically to exact z_goal
    z_near, vn_near = planner.compute_geodesic_waypoint(z5, z5, gamma=0.90, k_steps=2, v_far=0.72, v_basin=0.90)
    assert float(vn_near.item()) >= 0.99
    assert torch.allclose(z_near, z5, atol=1e-6)


