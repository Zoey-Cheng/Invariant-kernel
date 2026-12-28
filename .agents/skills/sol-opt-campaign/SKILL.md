---
name: sol-opt-campaign
description: End-to-end 2D+3D GPU kernel optimization campaign orchestrator and fail-closed Roofline loop backed by `python -m tools.sol_opt` and `python -m tools.bench_comm_3d`. Use when planning architecture/model/TP/EP candidate queues, running iterative profiler-driven 2D/3D kernel optimization against calibrated 4-engine hardware Speed-of-Light (SOL) ceilings, or executing post-merge 2D->3D coupling recheck and L0-L4 gates.
---

<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# sol-opt-campaign: Hardware-Grounded 2D+3D Kernel Optimization

Orchestrate 2D/3D kernel optimization through one pure-stdlib single-source contract (`sol_opt.json`) and one unified CLI (`python -m tools.sol_opt`). Every mutating step updates the canonical `state_<window>.json` ledger and atomically refreshes `board.json` (the single source of truth consumed by external HTML/WebGL dashboards). Hardware cluster scheduling and IDE-specific session handoff stay outside this repository.

## Non-Negotiable Invariants

1. **Live AST + topology + trace inventory**: Run `python -m tools.sol_opt plan` to compute Layer 1 Shared Base vs Layer 2 Model-Exclusive vs 2D/3D Fusion candidates across `forward_0ulp` and `backward_tol` tracks, preserving exact `precision`, `l2_regime`, `small_m_latency`, and `depends_files` (including upstream 2D files merged into coupled 3D targets).
2. **Real data only**: Every accuracy check and timing run must reference `project.real_data_manifest` (verified on disk via SHA-256) or real kernel fixtures; never fall back to silent synthetic placeholders.
3. **Accuracy tracks & SOTA provenance**: `forward_0ulp` requires bitwise `diff_bits == 0` (`<=1.05x` OSS SOTA tax max); `backward_tol` relaxes `0-ULP` and must match or beat OSS SOTA (`<=1.00x`). Non-0-ULP industry libraries (`DeepGEMM`, `cuDNN`, `cuBLAS`, `FlashMLA`, `FA3/FA4`, `FLA`, `QuACK`, `NCCL`) count as valid SOTA when benchmarked on the same fixture (`oss_sota: {lib, lat_us, preserves_0ulp}`). When `sota_required: true`, omitting `oss_sota` blocks `DONE_SOL` and `DONE_WALL` unless an explicit `sota_exempt_reason` is documented.
4. **4-Engine Fused SOL (100%) vs pre-hoc Unfused SOL**: Define fused SOL via `max(T_launch, T_TC, T_SFU/SIMT, T_HBM_min)` (`100%`) and pre-hoc analytical `Unfused SOL` (`SOLAR`). Enforce raw `flops`/`bytes_fused` accounting (`MISSING_RAW_ACCOUNTING` in strict mode), `l2_regime` matching (`L2_REGIME_MISMATCH`), Peak/Saved memory limits (`<=1.05x`/`<=1.015x`), `+1` unaligned canary (`<=1.25x`), `small_m_latency` floor exit (`DONE_LATENCY_FLOOR`), `require_benchmark_receipt`, and `fusion_audit` before `DONE_WALL` when `fusion_gap_pct >= 15%`.
5. **Single-writer lock & controlled candidate evolution**: Pass `--session <id>` on mutating commands (`round` acquires the window lock and checks the lease before running `judge_round`). Add newly mined trace candidates or update unlocked `QUEUED` metadata via `sync-plan` instead of editing locked contracts. Never push or open upstream PRs without explicit human approval.

## Stage Router (Load Only the Active Reference)

| Phase | Load Reference | Goal |
|---|---|---|
| Intake, AST/Trace Plan, R0 Bring-up, S1 Baseline, S2 2D/3D Loop | [workflow_s0_s2.md](references/workflow_s0_s2.md) | Generate `sol_opt.json`, bridge `kernel_benchmark` / `bench_comm_3d`, iterate until `Cleared N/N` |
| Accuracy Tracks, 1-Intercept + 3-Exits, Adversarial Review | [tracks_and_adversarial.md](references/tracks_and_adversarial.md) | Enforce fail-closed stop rules and isolated Proposer/Judge review |
| Hardware Profiling (`ncu` / `nsys`) | Independent skill `gpu-profiler-triage` | Diagnose 2D stall regimes and 3D multi-GPU comm bubbles |
| Merge, 2D->3D Coupling Recheck, L0-L4 Gates, Stop Check | [merge_s3_release.md](references/merge_s3_release.md) | Reopen coupled 3D bubbles, pass S3 gates at live `git_head`, verify `check-stop` |

## Unified `python -m tools.sol_opt` CLI Reference (13 Commands)

| Command | Purpose |
|---|---|
| `python -m tools.sol_opt plan --repo . --topology tools/sol_opt/topology.toml [--trace trace.json] --gpu b200 --out plan.json --emit-config sol_opt.json` | Live AST dependency scan + trace fusion mining -> ordered 2D/3D/Fuse queue & pure-JSON `sol_opt.json` |
| `python -m tools.sol_opt init --template [--out sol_opt.json]` | Scaffold single-source `sol_opt.json` v3 workspace contract |
| `python -m tools.sol_opt init --config sol_opt.json --window <tag> --session <id>` | Lock `contract_sha256`, acquire coordination lock, initialize `(target, gpu)` ledger |
| `python -m tools.sol_opt lease <acquire\|renew\|release\|handoff\|claim> --config sol_opt.json --window <tag> --session <id>` | Manage file-level single-writer coordination lock (no cluster hardware coupling) |
| `python -m tools.sol_opt next --config sol_opt.json --window <tag> [--session <id>]` | Inspect status, promote up to 2 `ACTIVE` targets, refresh `board.json` |
| `python -m tools.sol_opt kbench-import --input records.jsonl --gpu b200 --target-id <id> [--ops-meta meta.json] --out rN.json` | Bridge `tools/kernel_benchmark` receipts (exact `record.schema.json` memory/cache fields) to round JSON |
| `python -m tools.sol_opt round --config sol_opt.json --window <tag> --session <id> --input rN.json` | Lock & verify lease first, run fail-closed judge, sync ledger, atomically refresh `board.json` (`EXIT 0/2/3/4`) |
| `python -m tools.sol_opt sync-plan --config sol_opt.json --window <tag> --session <id> --plan plan.json` | Audited evolution: append new trace-mined candidates & update `QUEUED` metadata without `CONTRACT_TAMPERED` |
| `python -m tools.sol_opt gate --config sol_opt.json --level L0_STATIC..L4_E2E [--window <tag> --session <id>]` | Verify `real_data_manifest`, run declared gate command, record `git_head`, refresh `board.json` |
| `python -m tools.sol_opt audit --config sol_opt.json [--window <tag>]` | Enforce `owned_files`, `forbidden_files`, env prefixes, and anti-synthetic rules |
| `python -m tools.sol_opt export-board --config sol_opt.json [--plan plan.json] [--out board.json]` | Export canonical single-source `board.json` from `state_*.json` + `plan.json` + `gpu_specs.toml` |
| `python -m tools.sol_opt override <r0-ready\|reopen\|reopen-affected\|block\|escalate\|abort> ...` | Audited state overrides (reopen invalidates stale S3 gates & refreshes `board.json`) |
| `python -m tools.sol_opt check-stop --config sol_opt.json --window <tag>` | Fail-closed completion check (`EXIT=0` only when S2 cleared AND S3 gates valid at clean `git_head`) |
| `python -m tools.sol_opt sol --spec <op.toml\|op.json>` | Standalone 4-engine theoretical & practical SOL calculator |
