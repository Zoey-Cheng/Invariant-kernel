<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Workflow S0 -> S2: Full Inventory, Two-Layer Split, Fusion Legality & 4-Engine SOL

## S0 · Full Op × Shape × Parallelism Inventory & Two-Layer Ownership

1. **Compute the live dependency & candidate plan**:
   - Run `python -m tools.sol_opt plan --repo . --topology tools/sol_opt/topology.toml [--trace layer_trace.json] --gpu b200 --out sol_opt_runs/plan.json --emit-config sol_opt.json` to extract AST shared-base fan-in, mine adjacent fusion pairs from real profiler traces, attach inherited `depends_files` to fusion candidates, merge coupled 2D files into 3D `depends_files`, and emit a pure-JSON v3 contract with `precision`, `track`, `l2_regime`, `small_m_latency`, `sota_required`, `require_unfused_accounting`, and `require_benchmark_receipt`.
   - Scan model specs, supported parallel topologies (`TP / EP`), and benchmark suites across **Prefill**, **Decode** (small-M), **Training Forward & Backward**, and **non-aligned (`+1` canary) shapes**.
   - **S0.5 Single-Layer Real Trace**: Profile 1 real decoder layer on the target GPU (`nsys` / CUDA events) to extract real `layer_us`, `e2e_share`, and adjacent fusion candidates; feed newly mined candidates into an active window cleanly via `python -m tools.sol_opt sync-plan`.
   - **R0 bring-up**: mark targets lacking a working backend or reduction tree with `needs_r0_bringup: true` (`R0_PENDING` until passing accuracy, then `python -m tools.sol_opt override r0-ready`).
2. **Split ownership into Two Layers**:
   - **Layer 1 · Shared Base** (*ON for new GPU arch bring-up; OFF when adding a model on an already-tuned GPU*): standalone big ops (`Linear`, `MoE`, `RMSNorm`, `FP8`), cross-model fused ops (`FA4`, `GDN`, `Small-M MoE`, `LogProb`), and shared 3D comm overlaps (`TP tree`, `EP All2All`, `Hier-EP`). Always-fused small ops (`base_class: "small_ref"`) remain **0-ULP reference only**.
   - **Layer 2 · Model-Specific Layer** (*always ON*): reuse Layer 1 first; tune only model-exclusive 2D/3D ops without polluting Layer 1.
3. **Initialize isolated worktrees & state**:
   - Create disjoint `git worktree`s (`owned_files`/`forbidden_files`), run `python -m tools.sol_opt init --config sol_opt.json --window <tag> --session <id>`, and confirm `python -m tools.sol_opt audit --config sol_opt.json` exits `0`.

## S1 · Broad Fusion Legality, Candidate Ranking & 4-Engine SOL

1. Verify `project.real_data_manifest` (`python -m tools.sol_opt gate --config sol_opt.json --level L0_STATIC --dry-run`).
2. **Broad Fusion Legality ("Default-Fusible" + 4 Hard Vetoes + Soft Reuse Boundary)**:
   - Adjacent subgraphs default to **Fusible** unless blocked by 4 hard vetoes: (1) Global sync / cross-CTA / comm hazard -> escalate to **3D Overlap** (`max(T_local, T_comm)`); (2) On-chip SMEM/TMEM/register overflow; (3) Unpreservable forward `0-ULP` semantics (*attempt Mode 1 glue fusion first; `backward_tol` is exempt*); (4) Empirical regression (`fused_prototype_slower` with profiler artifact or `fused_prototype: true` dead-end).
   - **Soft Engineering Boundary (`shared_base_reuse_boundary`)**: do not duplicate a Layer 1 shared base; declare `shared_base_target_id` in `fusion_audit`.
3. **Exact 4-Engine Candidate Selection (`python -m tools.sol_opt sol --spec <op.toml>`)**:
   - **4-Engine Fused SOL (100%)**: `T_SOL,fused = max(T_launch, T_TC, T_SFU/SIMT, T_HBM_min)` using calibrated `practical_*` ceilings (`DONE_SOL >= 92%`; theoretical peak without `t_floor` checks `FLOOR_INVALIDATED > 100.5%`).
   - **Same-Fixture OSS SOTA**: benchmark external industry libraries (`DeepGEMM`, `cuDNN`, `cuBLAS`, `FlashMLA`, `FA3/FA4`, `FLA`, `QuACK`, `NCCL`) on the exact same fixture (`oss_sota: {lib, lat_us, preserves_0ulp}`).

## S2 · Unified 4-Step Single-Op Loop (`Cleared X/N`)

Each round focuses on **1–2 active targets** from `python -m tools.sol_opt next`:

1. **R0 (Baseline + Pre-hoc SOL)**: verify accuracy (`0-ULP` or `backward_tol`), record R0 latency, `flops`, `bytes_fused`, `unfused_sol_pct`, `fusion_gap_pct`, and same-fixture `oss_sota`.
2. **R1+ Regime-Routed Optimization**:
   - **HBM / launch-bound chains** (`fusion_gap_pct >= 15%`, `bottleneck_engine in {hbm, launch}`): fuse directly on R1 + intra-kernel pipelining.
   - **Compute-bound Layer 1 bases** (`bottleneck_engine in {tc, sfu, simt}`): stabilize the main compute engine first, then fuse epilogues and overlap TMA/MMA/SFU via Warp-Specialization.
   - **3D comm / overlap ops**: benchmark real kernels via `torchrun --nproc_per_node=8 -m tools.bench_comm_3d --op <op> --gpu b200 --out rN.json` (isolated `t_local_us` + exact wire bytes + `--measure-nccl-sota`).
   - Decompose remaining gaps via `gpu-profiler-triage` into `dram_traffic_ratio > 1.0`, engine serialization, or micro-arch stalls. Assign a unique `hypothesis_id`.
3. **Bridge Measurements & Gate (`python -m tools.sol_opt round`)**:
   - For 2D ops measured with `tools/kernel_benchmark`, convert receipts via `python -m tools.sol_opt kbench-import --input records.jsonl --gpu b200 --target-id <id> --out rN.json` (pairs strictly by `(family, stage, case)` and reads `active_peak_bytes`/`saved_state_bytes`/`cache_policy`).
   - Run `python -m tools.sol_opt round --config sol_opt.json --window <tag> --session <id> --input rN.json` (`EXIT=0` cleared -> `merge_s3_release.md`; `EXIT=2` continue; `EXIT=3` incomplete; `EXIT=4` `FLOOR_INVALIDATED`). The command atomically updates `state_<window>.json` and refreshes single-source `board.json` for external dashboards.
