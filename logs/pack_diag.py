"""Diagnose why SuffixRunner.prepare_pack falls back on Qwen4 (read-only, no repo changes)."""
import sys, traceback
sys.path.insert(0, ".")
import numpy as np
import mlx.core as mx
import probe

M = "mlx-community/Qwen4-35B-A3B-4bit"
model, tok, loader = probe.load_model(M, "mlx_vlm")
print("loaded via", loader)
layers = probe.get_layers(model)
L = len(layers) // 2


def describe(obj):
    if isinstance(obj, mx.array):
        return f"array{tuple(obj.shape)}:{obj.dtype}"
    if isinstance(obj, (tuple, list)):
        return type(obj).__name__ + "[" + ", ".join(describe(v) for v in obj) + "]"
    if isinstance(obj, dict):
        return "{" + ", ".join(f"{k}={describe(v)}" for k, v in obj.items()) + "}"
    return type(obj).__name__


def run(label, ids):
    print(f"\n===== {label}: ids {tuple(ids.shape)}, start_layer={L}")
    sr = probe.SuffixRunner(model, [ids])
    ok = sr.prepare(L)
    print("prepare (P=1 parity):", ok, "| norm:", type(sr.norm).__name__, "| all_captured:", sr._all_captured)
    if not ok:
        return
    h, metas = sr._get_h_and_meta(0, L)
    print("h entering layer", L, ":", describe(h))
    for j in (0, 1):
        ca, ck = metas[j]
        print(f"  layer {L+j} args={describe(ca)} kwargs={describe(ck)}")
    # P=1 diff for reference
    h1 = sr.forward_hidden_packed(0, L, pack_n=1, drop_last=False)
    d1 = float(mx.max(mx.abs(sr.lm_head(h1).astype(mx.float32) - sr._ref_logits0.astype(mx.float32))).item())
    print(f"P=1 max|dlogit| = {d1:.3e}")
    for P in (2, 4):
        try:
            hp = sr.forward_hidden_packed(0, L, pack_n=P, drop_last=False)
            lp = sr.lm_head(hp).astype(mx.float32)
            ref = mx.concatenate([sr._ref_logits0] * P, axis=0).astype(mx.float32)
            per_lane = [float(mx.max(mx.abs(lp[i] - ref[i])).item()) for i in range(lp.shape[0])]
            print(f"P={P} out {tuple(lp.shape)} max|dlogit| per lane: " + ", ".join(f"{d:.3e}" for d in per_lane)
                  + f"  -> {'PASS' if max(per_lane) <= 1e-3 else 'FAIL'} (threshold 1e-3)")
        except Exception:
            print(f"P={P} EXCEPTION:")
            traceback.print_exc()
    print("prepare_pack() returns:", sr.prepare_pack(L))


text = open("README.md").read()
toks = list(tok.encode(text))
run("check.py-style B=1", mx.array([toks[:256]]))
rng = np.random.default_rng(0)
need = 4 * 512
toks4 = (toks * (need // len(toks) + 1))[:need]
run("probe.py-style B=4x512", mx.array(np.array(toks4, dtype=np.int32).reshape(4, 512)))
