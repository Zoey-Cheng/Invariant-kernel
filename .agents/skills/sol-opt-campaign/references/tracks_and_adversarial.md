<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Accuracy Tracks, Stop Rules & Adversarial Review

## Accuracy Tracks & OSS SOTA Role

| Track | Correctness Requirement | OSS SOTA Floor |
|---|---|---|
| `forward_0ulp` | Strict bitwise equality (`diff_bits == 0` via `uint8` XOR) | `ratio_vs_oss_sota <= 1.05` (max 5% invariance tax) |
| `backward_tol` | Numerical tolerance (`allclose` + `cosine >= 0.9999`) | `ratio_vs_oss_sota <= 1.00` (must match or beat SOTA) |

- **SOTA is a floor, never a stop line**: Falling below SOTA blocks `DONE_SOL`. When `sota_required: true`, omitting `oss_sota` blocks `DONE_SOL`, `DONE_LATENCY_FLOOR`, and `DONE_WALL` unless an explicit `sota_exempt_reason` is recorded.
- **SOTA Provenance (Non-0-ULP Industry Libraries Included)**: External libraries (`DeepGEMM`, `cuDNN`, `cuBLAS`, `FlashMLA`, `FA3/FA4`, `FLA`, `QuACK`, `NCCL`) benchmarked on the same fixture count as valid SOTA even when `preserves_0ulp: false`. Never submit placeholders (`0.90`/`0.88`) or repo-internal baselines.
- **Two-Layer SOL Integrity**: Always report against the fixed calibrated chip Roofline SOL (`100%`) and pre-hoc `Unfused SOL`. Never normalize a post-hoc wall to `100%`.

## 1 Intercept + 3 Exits (Fail-Closed in `tools/sol_opt/judge.py`)

- **Pre-Check · Raw Accounting & `l2_regime`**:
  - Strict mode rejects 2D targets missing raw `flops`/`bytes_fused` (`MISSING_RAW_ACCOUNTING`).
  - Submitting `hot_l2` timings for a `cold_l2` target fails immediately (`L2_REGIME_MISMATCH`). Legal `hot_l2` decode targets are exempted from HBM-only `FLOOR_INVALIDATED` while still checked against TC/SIMT/SFU chip peaks.
- **Top Intercept · `FLOOR_INVALIDATED` (`EXIT=4`)**:
  - 2D theoretical SOL `> 100.5%` (computed without `t_floor`), OR 3D `ratio_vs_theo_floor < 0.995`.
  - Bumps per-item `floor_revision`, archives prior hypotheses, and forces re-anchoring.
- **Hard `REGRESSION` (`EXIT=2`)**:
  - Triggered whenever `min(vs_base_ci.hi, vs_prev_ci.hi) < 0.99`, Peak memory `> 1.05x`, Saved activation memory `> 1.015x`, or `+1` unaligned canary `> 1.25x`.
- **Exit 1 · `DONE_SOL` / `DONE_LATENCY_FLOOR`**:
  - 2D `>= 92%` calibrated `practical_*` ceiling + SOTA floor met; OR small-M launch-bound (`small_m_latency: true` or auto-detected below `small_m_knee_mb` with `t_sol <= small_m_knee_roof_us`) `<= 1.15x t_floor` (`DONE_LATENCY_FLOOR`); OR 3D `<= 1.03x` (`ce_sharp`) / `<= 1.05x` (`sm_only`).
  - **Mandatory proof**: existing local `ncu`/`nsys` artifact with matching SHA-256 (`compute-sanitizer` rejected) + `benchmark_receipt` when contracted.
- **Exit 2 · `DONE_WALL` (with Fail-Closed `fusion_audit` Gate)**:
  - History ledger + verified `dead_ends.jsonl` (filtered by `(target_id, gpu, floor_revision)`) prove `>= 2` distinct `hypothesis_id`s with `vs_prev_ci.hi` gain `< max(1.5%, e2e_gain_floor_pct / e2e_share)`, PLUS verified profiler SHA-256, PLUS independent Judge sign-off JSON (`signed: true, verdict: "DONE_WALL"`).
  - **Fail-Closed `fusion_audit`**: Whenever `unfused_sol_pct` is present, `fusion_gap_pct >= 15%`, and achieved efficiency has not exceeded `unfused_sol_pct + 3.0%`, `judge.py` blocks `DONE_WALL` unless a verified `fusion_audit` proves BOTH (1) non-fusibility (`non_fusible_reason_code` + `>=24`-char evidence) and (2) intra/inter-kernel overlap (`overlap_attempted: true` + verified `overlap_profiler_artifact` SHA-256).
- **Exit 3 · `DONE_BUDGET` / `BLOCKED_EXTERNAL`**:
  - Only `route_accepted: true` rounds consume budget. Non-P0 targets retire at cap as `DONE_BUDGET`.
  - **P0 targets cannot self-retire**: they emit `BUDGET_ESCALATE` and require human approval via `python -m tools.sol_opt override escalate --confirm-file <path>`.

## Isolated Proposer vs Judge Protocol

- Use two isolated agent contexts (separate `conversationId`s) when optimizing complex kernels or signing `DONE_WALL`.
- Feed only objective facts: hardware metrics, `ncu`/`nsys` summary (`<=5` lines), exact `file:line`, and `dead_ends.jsonl`—never conclusions.
- Rotate to a fresh Judge after 2 rounds or whenever live hardware results contradict a prior verdict.
- External multi-session scheduling, IDE context rotation, and interactive HTML/WebGL dashboards live outside this repository and consume `board.json` from `python -m tools.sol_opt export-board`.
