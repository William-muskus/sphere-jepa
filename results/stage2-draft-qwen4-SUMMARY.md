# Rocket C: Stage 2 speculative draft world model (code 8e724c1)

## Mock sanity check: passed

- Command: `python -u stage2_draft.py --mock --steps 80 --out results/stage2-draft-mock`.
- Wall clock: 1.3 s. Log: `logs/stage2-draft-mock.log`.
- This uses a mock backbone (V=128, D=64), so the numbers only show the pipeline runs end to end. They say nothing about Qwen4.

| Draft Arm | a1_G% | a1_S% | a4_S% | KL@1 | KL@4 | tau(4) | tau(8) | Live8 | Spd8 | Spd16 | ms/st | eRank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| EAGLE-MLP | 96.9 | 95.9 | 95.3 | 0.628 | 0.815 | 4.59 | 7.35 | 2.12 | 2.69x | 2.62x | 0.21 | 28.4 |
| GRU Latent | 100.0 | 97.2 | 91.8 | 0.420 | 0.784 | 4.52 | 7.09 | 1.88 | 2.56x | 2.98x | 0.26 | 30.5 |
| SB-Draft | 98.4 | 96.8 | 94.9 | 0.423 | 1.405 | 4.51 | 7.04 | 3.12 | 2.51x | 2.82x | 0.32 | 31.9 |

## Real Qwen4-35B-A3B-4bit: FAILED at the first forward pass (exit 1 after 5.2 s)

Log: `logs/stage2-draft-qwen4-wiki.log`. The model loaded fine via mlx_vlm in 4.7 s, and the log reports "native MTP attrs: none exposed". It then crashed in the harvest step:

```
File "stage2_draft.py", line 999, in main
    train_data = harvest_teacher_dataset(model, fit_batches, top_k=args.top_k)
File "stage2_draft.py", line 130, in harvest_teacher_dataset
    h = _extract_pre_head_hidden(model, x)  # (B, T, D)
File "stage2_draft.py", line 81, in _extract_pre_head_hidden
    h = inner(ids)
File ".../mlx_vlm/models/qwen4_exp/language.py", line 1732, in __call__
    hidden_states = layer(
File ".../mlx_vlm/models/qwen4_exp/language.py", line 1560, in __call__
    branch = self.self_attn(
File ".../mlx_vlm/models/qwen4_exp/language.py", line 1137, in __call__
    queries, keys, values, gate, mask = self._prepare_projected_qkv(
File ".../mlx_vlm/models/qwen3_5/language.py", line 1053, in _prepare_projected_qkv
    cache_offset = cache.offset
AttributeError: 'NoneType' object has no attribute 'offset'
```

**Cause:** this is a code-path bug, not memory or speed. `_extract_pre_head_hidden` calls the inner backbone (`text_model.model`) directly as `inner(ids)`, with no `cache` and no `position_ids`.

- In mlx-vlm's Qwen3.5/Qwen4 attention, when `position_ids is None`, the code reads `cache.offset` to build them (`qwen3_5/language.py:1052-1053`). With `cache=None` that crashes.
- The outer language-model wrapper, which probe.py goes through, normally supplies `position_ids` and a cache. Calling the inner model directly skips that.

**What would fix it (not applied, since code changes are the other agent's call):**
- pass explicit `position_ids`, e.g. `mx.arange(T)` tiled to shape (3, B, T) as the wrapper does;
- or pass a fresh cache from `model.make_cache()`;
- or reuse probe.py's existing capture path to get the pre-lm_head hidden states.

**Retry:** the suggested retry (`--train-batch 8 --steps 250`) was not run. The crash happens on the first harvest batch regardless of batch size or step count, so it would fail identically.

**Not produced yet:** the Qwen4 draft comparison (a1_G/a1_S/a4_S, KL@1/4, tau, Live8, Spd8/16, draft_step_ms, eRank/PR). The only Qwen4 fact established is that native MTP is not exposed by the mlx-vlm Qwen4 model ("native MTP attrs: none exposed").
