<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Tracks, Numeric Gates, and Independent Judge Signoff

## 1. Track-Specific Correctness & SOTA Bounds

| Track | Correctness Gate | Campaign SOTA Envelope | Notes |
| --- | --- | --- | --- |
| `forward_0ulp` | Exact `diff_bits == 0` (`zero_ulp == true`) | `<= 1.05x` best OSS SOTA (within 5% tax for `0-ULP`) | Cell-level benchmark certification still follows [`benchmark-invariant-kernels`](../../benchmark-invariant-kernels/SKILL.md) (`aa_band < 1.015x`, `<= 0.3 us` floor). |
| `backward_tol` | Bounded numerical tolerance (`bwd_tol == true`) | `<= 1.00x` best OSS SOTA (no `0-ULP` tax excuse) | Backward kernels are not constrained by bitwise `0-ULP` reduction order. |

## 2. Memory, `+1` Canary & Paired CI Redlines

- **Peak HBM**: `<= 1.05x` baseline (or delta `<= +64 MiB` for small decode tensors when raw bytes are reported).
- **Saved activations**: `<= 1.015x` baseline (or delta `<= +4 MiB` for small tensors when raw bytes are reported).
- **`+1` unaligned tail canary (2D)**: `<= 1.25x` aligned latency.
- **Paired ABBA CI (`round > 0`)**: `n_pairs >= 20`, emitted automatically by `round --from-kbench` and `tools.kernel_sol_opt.step3_auto_opt.comm_3d`.

## 3. Stopping States, Stepping-Stones & Hard Caps

- `DONE_SOL`: `SOL_practical >= target` (4-engine HBM/L2/TC/SIMT/SFU or 3D overlap ratio `<= 1.03x`/`1.05x`) with all hygiene & SOTA gates green.
- `DONE_LATENCY_FLOOR`: Small-M latency within `1.15x * max(T_floor, T_sol_prac)` with `<= 1` launch.
- `DONE_HEADROOM`: Allowed **only** when `e2e_share_source == "trace"` and remaining E2E headroom `< e2e_gain_floor_pct` with profiler & SOTA green.
- `DONE_WALL`: Allowed when `>= 2` distinct post-best hypotheses (including negative-gain attempts) backed by **distinct `profiler_artifact_sha` files** fail to beat `best * (1 + wall_delta)`, plus `fusion_audit` verified when `fusion_gap >= 15%`.
- `TIMEOUT_STOP`: Emitted when `max_total_attempts`, `max_consecutive_failures`, or `wall_clock_sec` is reached — safe for overnight GPU release via `verify stop --allow-timeout`, while keeping S3 merge blocked.
- `FLOOR_INVALIDATED`: Measured latency beats theoretical hardware ceiling — check FLOPs/bytes or `l2_regime="hot_l2"` before continuing.
- **Two-stage exploration**: Use `round --screen` (or `stepping_stone=true` / `--parent-round`) for fast non-monotonic stepping-stone trials; `state.json` keeps a Top-3 candidate archive (`top_candidates`) and `select_next` injects Top-3 `prior_lessons` from `dead_ends.jsonl` (recorded via `override dead-end`).

## 4. Mandatory Per-Round Live Dashboard & Offline Export

Every `init`, `round`, `override`, and `verify gate` call atomically refreshes `sol_opt_runs/board.json` and self-contained `sol_opt_runs/board_live.html` (4-GPU B200/GB300/H100/H20 switcher, 2D Log-Log Roofline + 4-layer capsule bars [Baseline / Measured / OSS SOTA ▼ / Unfused SOL ▲ / 100% Fused SOL], 3D overlap roof, Forward/Backward & Single/Fused filters, click-to-inspect per-round leap history, and interactive `2D <-> Models <-> 3D` butterfly topology). Never skip `round` submission after an optimization attempt; use the built-in **Download Offline HTML** / **Export CSV** buttons to share a self-contained single-file report. Open anytime with:

```bash
python -m tools.kernel_sol_opt board --config sol_opt_runs/sol_opt.json --open
```
