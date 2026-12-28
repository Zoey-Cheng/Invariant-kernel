---
name: sol-opt-campaign
description: End-to-end 2D+3D GPU kernel optimization campaign orchestrator and fail-closed Roofline loop backed by `python -m tools.sol_opt` and `python -m tools.bench_comm_3d`. Use when planning architecture/model/TP/EP candidate queues, running iterative profiler-driven 2D/3D kernel optimization against calibrated 4-engine hardware Speed-of-Light (SOL) ceilings, or executing post-merge 2D->3D coupling recheck and L0-L4 gates.
---

<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# sol-opt-campaign: Hardware-Grounded 2D+3D Kernel Optimization

Orchestrate 2D/3D/Fuse kernel optimization through one pure-stdlib single-source contract (`sol_opt.json`) and one unified CLI (`python -m tools.sol_opt`). Every mutating step updates the canonical `state_<window>.json` ledger and atomically refreshes both `board.json` and the self-contained live HTML Roofline dashboard (`board_live.html`, launchable with `--open`). Cluster schedulers, private job queues, and external restart/supervision panels stay outside this repository.

## Non-Negotiable Invariants

1. **Zero-Topology 3-Layer Derivation & Disjoint Windows**: `python -m tools.sol_opt plan` runs pure-stdlib 3-layer live derivation (`--topology` is optional/override-only): (a) live AST reverse-import graph (`kernel <-> model` fan-in + live AST `reopen-affected` closure when imports change), (b) static `forward()` AST SSA def-use 2D fusion mining + optional `--trace` hotspot mining, and (c) parallelism-driven 3D comm/fusion & `2D -> 3D` coupling derivation from `configs/rl/models/*.yaml`, `impact_test_selector.py`, and `integrations/` AST. Emits explicit `phase` (`1..5`), `depends_targets`, and `forbid_cross_window_overlap: true`.
2. **Real Data & Strict Measurement Hygiene**: Every accuracy and timing run must reference `project.real_data_manifest` (verified on disk via SHA-256). When `require_strict_hygiene: true`, retiring any target requires positive `forward_0ulp` proof (`zero_ulp=true` / `diff_bits=0`), Peak/Saved memory ratios (`<=1.05x`/`<=1.015x`), `+1` unaligned canary (`<=1.25x`), paired ABBA CI (`n_pairs >= 20`), and verified `benchmark_receipt` provenance (`gpu`, `target_id`, `manifest_sha256`, `git_head`/`source_sha256`).
3. **4-Engine SOL, Hot-L2, Small-M, and 3D Collective Accounting**: Compute 2D ceilings from `max(T_floor, T_TC, T_SIMT, T_SFU, T_mem)` using `l2_bw_practical_tb_s` for `hot_l2` and `hbm_bw_practical_tb_s` for `cold_l2`. Small-M knees (`<= 10 us`) use the unified floor `max(T_floor, T_sol_prac) * 1.15`. 3D `comm_3d` supports automatic topology derivation via `collective_op + world_size + payload_bytes` alongside pre-hoc `Unfused SOL` (`SOLAR`).
4. **Fail-Closed Stopping & Anti-Tampering**: `--allow-unverified` is forbidden on any state-mutating `round` (allowed only with `--dry-run`). `DONE_WALL` requires `>= 2` distinct hypotheses with **distinct** `profiler_artifact_sha` files, OSS SOTA compliance (`<=1.05x` fwd / `<=1.00x` bwd), independent Judge signoff (`judge_session_id != worker_session_id`, matching `profiler_artifact_sha`), and fail-closed `fusion_audit` when `fusion_gap_pct >= 15%` (unless `fusion_state: "already_fused"`). Human override `--confirm-file` must live outside the writable worktree (and inside `project.confirm_dir` if configured).
5. **Single-Writer Parent, Disjoint Slot Leases, and Auto-Launched Live HTML**: Pass `--session <id>` on mutating commands. When running parallel workers on multiple GPUs, bind each worker with `python -m tools.sol_opt slot acquire --slot ... --files ...` and validate diffs via `slot verify-diff` before the parent commits and runs `round`. Use `python -m tools.sol_opt board --config sol_opt.json --open` (or `--open` on `init`/`round`) to launch the live HTML dashboard. Never push or open upstream PRs without explicit human approval.

## Stage Router (Load Only the Active Reference)

| Phase | Load Reference | Goal |
|---|---|---|
| Intake, AST/Trace Plan, R0 Bring-up, S1 Baseline, S2 2D/3D Loop | [workflow_s0_s2.md](references/workflow_s0_s2.md) | Generate `sol_opt.json`, bridge `kernel_benchmark` / `bench_comm_3d`, iterate until `Cleared N/N` |
| Accuracy Tracks, 1-Intercept + 3-Exits, Adversarial Review | [tracks_and_adversarial.md](references/tracks_and_adversarial.md) | Enforce fail-closed stop rules and isolated Proposer/Judge review |
| Hardware Profiling (`ncu` / `nsys`) | Independent skill `gpu-profiler-triage` | Diagnose 2D stall regimes and 3D multi-GPU comm bubbles |
| Merge, 2D->3D Coupling Recheck, L0-L4 Gates, Stop Check | [merge_s3_release.md](references/merge_s3_release.md) | Reopen coupled 3D bubbles, pass S3 gates at live `git_head`, verify `check-stop` |

## Unified `python -m tools.sol_opt` CLI Reference (15 Commands)

| Command | Purpose |
|---|---|
| `python -m tools.sol_opt plan --repo . [--topology tools/sol_opt/topology.toml] [--trace trace.json] --gpu b200 --out plan.json --emit-config sol_opt.json` | 3-layer live AST + `forward()` fusion + parallelism 3D derivation (`--topology` optional) -> Phase 1–5 queue & pure-JSON `sol_opt.json` |
| `python -m tools.sol_opt init --template [--out sol_opt.json]` | Scaffold single-source `sol_opt.json` v3 workspace contract |
| `python -m tools.sol_opt init --config sol_opt.json --window <tag> --session <id> [--open]` | Lock `contract_sha256`, acquire coordination lock, initialize ledger, refresh & optionally launch `board_live.html` |
| `python -m tools.sol_opt lease <acquire\|renew\|release\|handoff\|claim> --config sol_opt.json --window <tag> --session <id>` | Manage file-level single-writer coordination lock (no cluster hardware coupling) |
| `python -m tools.sol_opt slot <acquire\|release\|list\|verify-diff> --config sol_opt.json --window <tag> ...` | Enforce disjoint GPU slot & file-ownership leases for parallel sub-agents under a single parent writer |
| `python -m tools.sol_opt next --config sol_opt.json --window <tag> [--session <id>]` | Inspect status, enforce `depends_targets` & Phase 1–5 promotion, refresh board |
| `python -m tools.sol_opt kbench-import --input records.jsonl --gpu b200 --target-id <id> [--ops-meta meta.json] --out rN.json` | Bridge `tools/kernel_benchmark` receipts (memory/cache/`zero_ulp`) to round JSON |
| `python -m tools.sol_opt round --config sol_opt.json --window <tag> --session <id> --input rN.json [--open]` | Lock & verify lease first, run fail-closed judge, sync ledger, atomically refresh `board.json` + `board_live.html` (`EXIT 0/2/3/4`) |
| `python -m tools.sol_opt sync-plan --config sol_opt.json --window <tag> --session <id> --plan plan.json` | Audited evolution: append new trace-mined candidates & update `QUEUED` metadata without `CONTRACT_TAMPERED` |
| `python -m tools.sol_opt gate --config sol_opt.json --level L0_STATIC..L4_E2E [--window <tag> --session <id>]` | Verify `real_data_manifest`, run declared gate command, record `git_head`, refresh board |
| `python -m tools.sol_opt audit --config sol_opt.json [--window <tag>]` | Enforce `owned_files`, `forbidden_files`, cross-window overlap, env prefixes, and anti-synthetic rules |
| `python -m tools.sol_opt board --config sol_opt.json [--plan plan.json] [--open] [--serve]` | Export canonical `board.json`, render self-contained `board_live.html`, and optionally launch browser |
| `python -m tools.sol_opt override <r0-ready\|reopen\|reopen-affected\|block\|escalate\|abort> [--all-windows] ...` | Audited state overrides (supports cross-window `reopen-affected --all-windows`; reopen invalidates stale S3 gates) |
| `python -m tools.sol_opt check-stop --config sol_opt.json --window <tag>` | Fail-closed completion check (`EXIT=0` only when S2 cleared AND S3 gates valid at clean `git_head`) |
| `python -m tools.sol_opt sol --spec <op.toml\|op.json>` | Standalone 4-engine theoretical, practical, Hot-L2 & 3D SOL calculator |
