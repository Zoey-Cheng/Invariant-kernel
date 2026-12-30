<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->
---
name: kernel-sol-opt
description: End-to-end 2D+3D+Fuse GPU kernel SOL campaign orchestrator backed by `python -m tools.kernel_sol_opt` and `python -m tools.kernel_sol_opt.step3_auto_opt.comm_3d`: zero-topology AST/parallel planning with `--scope arch|model|parallel|diff`, 0-orphan coverage enforcement, 4-engine SOL fail-closed stopping gates, disjoint GPU slot leases, live HTML board, and explicit delegation to kernel authoring and benchmarking skills.
---

# `kernel-sol-opt` — 2D + 3D + Fuse SOL Orchestrator

Use this skill to **plan, schedule, gate, and audit** a multi-kernel or multi-GPU optimization campaign across B200 (`sm_100a`), GB300 (`sm_103a`), H100 (`sm_90a`), and H20 (`sm_90a`).

## Boundary & Explicit Skill Delegation

This skill owns **outer-loop orchestration** (dependency ordering, SOL ceilings, stop/reopen state, disjoint GPU slots, and S3 release gates). Always delegate inner-loop work to the repository's specialist skills:

- **Kernel arithmetic & `0-ULP` qualification** → delegate to [`optimize-invariant-kernels`](../optimize-invariant-kernels/SKILL.md) (our `S0–S3` maps onto its `Stage 1–5`: `S0–S2` = `Stage 1` kernel-boundary optimization, `S3` = `Stage 1` closure before handing off to `Stage 2–5` engine/SFT/RL qualification).
- **SM100 CuTe DSL physical schedules** (TMEM, `setmaxregister_increase/decrease`, 2-CTA `cluster=(2,1,1)`) → delegate to [`author-cute-sm100-kernels`](../author-cute-sm100-kernels/SKILL.md).
- **2D single-GPU benchmark campaigns & cold-L2 controls** → delegate to [`benchmark-invariant-kernels`](../benchmark-invariant-kernels/SKILL.md).
- **Pre-edit hardware bottleneck triage** (`ncu` / `nsys` 2D stall & 3D bubble diagnosis) → read [`references/profiler_triage.md`](references/profiler_triage.md) before modifying kernel code.

## Non-Negotiable Invariants

1. **Zero-topology 4-tier DAG, dual-window split & 0-orphan coverage**: `base_2d (P1/P2) || base_3d (P4) -> fused_2d (P3) -> fused_3d (P5)`. `plan --emit-config` splits disjoint `*_2d` and `*_3d` windows (`forbid_cross_window_overlap=true`, `*_3d` depends on `*_2d`). Never bypass upstream dependencies; enforce `--strict-coverage` so no kernel under `kernels/` or shared comm bridge under `integrations/` is silently dropped.
2. **Real data only**: Both 2D (`tools.kernel_benchmark`) and 3D (`tools.kernel_sol_opt.step3_auto_opt.comm_3d --input-pt <real.pt>`) require real checkpoints/activations. Synthetic `torch.randn` fallback is forbidden and fails `verify audit`.
3. **Hardware-grounded SOL provenance & fail-closed judging**: Clean-room implementation inspired by Roofline (Williams et al., CACM 2009), NVIDIA Nsight Compute SOL, NVIDIA SOLAR (`arXiv:2606.26383`, Fused vs Unfused bounds), NVIDIA SOL-ExecBench (`arXiv:2603.19173`, cold-L2 anti-reward-hacking & headroom budgeting), FlashAttention-4 (`arXiv:2603.05451`, 4-engine overlap), Meta KernelEvolve / OpenEvolve (non-monotonic Top-K stepping-stone archive & lesson feedback), and AutoKernel (two-stage `--screen` funnel & hard attempt/failure/wall-clock caps). Forward `0-ULP` (`diff_bits == 0`), backward tolerance (`bwd_tol == true` / `cosine >= 0.9999`), memory limits (`peak <= 1.05x` or `+64 MiB` slack; `saved <= 1.015x` or `+4 MiB` slack), `+1` unaligned canary (`<= 1.25x`), paired ABBA CI (`n_pairs >= 20`), and receipt provenance are mandatory. `--allow-unverified` is permitted only with `--dry-run`.
4. **Mandatory every-round HTML board reporting & offline sharing**: Every optimization iteration **must** be submitted through the single parent writer (`python -m tools.kernel_sol_opt round`), which atomically updates `sol_opt_runs/board.json` and `sol_opt_runs/board_live.html` (4-GPU switcher, 2D/3D Roofline, Fwd/Bwd & Single/Fused filters, 4-layer capsule bars, per-round leap history, and one-click standalone offline HTML / CSV export). Unrecorded kernel edits do not count toward progress.
5. **Evidence-backed `DONE_WALL`, auto-expiring TTL leases & safe S3/timeout release**: Stagnation locks require `>= 2` distinct post-best hypotheses backed by distinct `profiler_artifact_sha` files plus `fusion_audit` when `fusion_gap >= 15%`. Window leases use TTL + monotonic `generation` (expired handoff fences auto-clear, never deadlocking sibling windows). Hard stop caps (`max_total_attempts`, `max_consecutive_failures`, `wall_clock_sec`) emit `TIMEOUT_STOP` (safe GPU release via `verify stop --allow-timeout`, while blocking S3 merge); `verify stop` rejects release whenever active `slot` locks remain.
6. **Maintainability-first backend ladder & ROI closure**: Default to **Triton** for elementwise/norm/epilogue/routing fusions (portable across CUDA & PyTorch versions); reserve **CuTe DSL** for SM90/SM100 Tensor Core / TMEM / WGMMA workloads, always with lazy imports and a Triton/PyTorch fallback. Untraced static AST guesses (`L3_ast_rule`) stay deferred in `plan --html` until real `--trace` or `--force-opt` promotes them; shared bases under `--scope model` are read-only `verify_new_shapes_only` (clear on hard gates + profiler without 90% SOL re-tuning). In Step 4, low-ROI new fusions are rejected (`DROP_LOW_ROI`) and overtaken legacy fusions are surfaced as non-blocking `retire_candidates`.

## Core CLI Flow (`python -m tools.kernel_sol_opt`)

```bash
# 1. Plan by trigger scope (A=arch | B=model | C=parallel | D=diff) with 0-orphan gate + HTML panorama
python -m tools.kernel_sol_opt plan --repo . --gpu b200 --scope arch --strict-coverage \
  --out sol_opt_runs/plan.json --html sol_opt_runs/plan_panorama.html --emit-config sol_opt_runs/sol_opt.json
# Scoped examples:
#   --scope model --models deepseek_v41
#   --scope parallel --axis sp
#   --scope diff --changed-files src/invariant_kernel/kernels/common/rms_norm.py

# 2. Initialize window & open auto-refreshed local HTML board
python -m tools.kernel_sol_opt init --config sol_opt_runs/sol_opt.json --window plan_campaign_2d --session w1 --open

# 3. Acquire disjoint GPU slot -> import 2D/3D receipt -> judge round (auto-refreshes board_live.html)
python -m tools.kernel_sol_opt lock slot acquire --config sol_opt_runs/sol_opt.json --window plan_campaign_2d \
  --slot gpu0 --holder sub1 --target common_rms_norm --files src/invariant_kernel/kernels/common/rms_norm.py
python -m tools.kernel_sol_opt round --from-kbench --input runs/r1.jsonl --gpu b200 --target-id common_rms_norm --round-num 1 \
  --config sol_opt_runs/sol_opt.json --window plan_campaign_2d --session w1 --partial --out sol_opt_runs/r1.json

# 4. Cross-window AST reopen after shared-kernel edits; verify S3 & stop gate before releasing GPUs
python -m tools.kernel_sol_opt override reopen-affected --config sol_opt_runs/sol_opt.json --session w1 --all-windows --changed-files src/... --apply
python -m tools.kernel_sol_opt verify stop --config sol_opt_runs/sol_opt.json --window plan_campaign_2d
```

## Reference Playbooks

- [`references/workflow_s0_s2.md`](references/workflow_s0_s2.md) — S0–S2 execution loop, `lock slot` concurrency, and `init --sync-plan`.
- [`references/tracks_and_adversarial.md`](references/tracks_and_adversarial.md) — Forward vs backward tracks, SOTA/memory gates, and independent Judge signoff.
- [`references/merge_s3_release.md`](references/merge_s3_release.md) — Cross-window `reopen-affected`, S3 gates (`verify gate`), and `verify stop`.
- [`references/profiler_triage.md`](references/profiler_triage.md) — Hardware-first `ncu` / `nsys` 2D stall and 3D comm bubble diagnosis (SM90 / SM100 / SM103).
