<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->
---
name: sol-opt-campaign
description: End-to-end 2D+3D+Fuse GPU kernel SOL campaign orchestrator backed by `python -m tools.kernel_sol_opt` and `python -m tools.kernel_benchmark_3d`: zero-topology AST/parallel planning with `--scope arch|model|parallel|diff`, 0-orphan coverage enforcement, 4-engine SOL fail-closed stopping gates, disjoint GPU slot leases, live HTML board, and explicit delegation to kernel authoring and benchmarking skills.
---

# `sol-opt-campaign` — 2D + 3D + Fuse SOL Orchestrator

Use this skill to **plan, schedule, gate, and audit** a multi-kernel or multi-GPU optimization campaign across B200 (`sm_100a`), GB300 (`sm_103a`), H100 (`sm_90a`), and H20 (`sm_90a`).

## Boundary & Explicit Skill Delegation

This skill owns **outer-loop orchestration** (dependency ordering, SOL ceilings, stop/reopen state, disjoint GPU slots, and S3 release gates). Always delegate inner-loop work to the repository's specialist skills:

- **Kernel arithmetic & `0-ULP` qualification** → delegate to [`optimize-invariant-kernels`](../optimize-invariant-kernels/SKILL.md) (our `S0–S3` maps onto its `Stage 1–5`: `S0–S2` = `Stage 1` kernel-boundary optimization, `S3` = `Stage 1` closure before handing off to `Stage 2–5` engine/SFT/RL qualification).
- **SM100 CuTe DSL physical schedules** (TMEM, `setmaxregister_increase/decrease`, 2-CTA `cluster=(2,1,1)`) → delegate to [`author-cute-sm100-kernels`](../author-cute-sm100-kernels/SKILL.md).
- **2D single-GPU benchmark campaigns & cold-L2 controls** → delegate to [`benchmark-invariant-kernels`](../benchmark-invariant-kernels/SKILL.md).
- **Pre-edit hardware bottleneck triage** (`ncu` / `nsys` 2D stall & 3D bubble diagnosis) → read [`references/profiler_triage.md`](references/profiler_triage.md) before modifying kernel code.

## Non-Negotiable Invariants

1. **Zero-topology 4-tier DAG & 0-orphan coverage**: `base_2d (P1/P2) || base_3d (P4) -> fused_2d (P3) -> fused_3d (P5)`. Never bypass upstream dependencies; enforce `--strict-coverage` so no kernel under `kernels/` or shared comm bridge under `integrations/` is silently dropped.
2. **Real data only**: Both 2D (`tools.kernel_benchmark`) and 3D (`tools.kernel_benchmark_3d --input-pt <real.pt>`) require real checkpoints/activations. Synthetic `torch.randn` fallback is forbidden and fails `audit`.
3. **Fail-closed judging**: Forward `0-ULP` (`diff_bits == 0`), memory limits (`peak <= 1.05x` or `+64 MiB` small-tensor slack; `saved <= 1.015x` or `+4 MiB` slack), `+1` unaligned canary (`<= 1.25x`), paired ABBA CI (`n_pairs >= 20`), and receipt provenance are mandatory. `--allow-unverified` is permitted only with `--dry-run`.
4. **Independent `DONE_WALL` signoff & clean S3 release**: Stagnation locks require an independent Judge (`judge_session_id != worker_session_id`) with distinct profiler artifact SHAs. Release GPUs only when `check-stop` returns `EXIT=0` on a clean git HEAD.

## Core CLI Flow (`python -m tools.kernel_sol_opt`)

```bash
# 1. Plan by trigger scope (A=arch | B=model | C=parallel | D=diff) with 0-orphan gate
python -m tools.kernel_sol_opt plan --repo . --gpu b200 --scope arch --strict-coverage \
  --out sol_opt_runs/plan.json --emit-config sol_opt_runs/sol_opt.json
# Scoped examples:
#   --scope model --models deepseek_v41
#   --scope parallel --axis sp
#   --scope diff --changed-files src/invariant_kernel/kernels/common/rms_norm.py

# 2. Initialize window & open auto-refreshed local HTML board
python -m tools.kernel_sol_opt init --config sol_opt_runs/sol_opt.json --window plan_campaign_2d --session w1 --open

# 3. Acquire disjoint GPU slot -> import 2D/3D receipt -> judge round (auto-refreshes board_live.html)
python -m tools.kernel_sol_opt slot acquire --config sol_opt_runs/sol_opt.json --window plan_campaign_2d \
  --slot gpu0 --holder sub1 --target common_rms_norm --files src/invariant_kernel/kernels/common/rms_norm.py
python -m tools.kernel_sol_opt kbench-import --kbench-json runs/r1.jsonl --gpu b200 --target-id common_rms_norm --round 1 --out sol_opt_runs/r1.json
python -m tools.kernel_sol_opt round --config sol_opt_runs/sol_opt.json --window plan_campaign_2d --session w1 --input sol_opt_runs/r1.json

# 4. Cross-window AST reopen after shared-kernel edits; verify S3 & check-stop before releasing GPUs
python -m tools.kernel_sol_opt override reopen-affected --config sol_opt_runs/sol_opt.json --session w1 --all-windows --changed-files src/... --apply
python -m tools.kernel_sol_opt check-stop --config sol_opt_runs/sol_opt.json --window plan_campaign_2d
```

## Reference Playbooks

- [`references/workflow_s0_s2.md`](references/workflow_s0_s2.md) — S0–S2 execution loop, `slot` concurrency, and `sync-plan`.
- [`references/tracks_and_adversarial.md`](references/tracks_and_adversarial.md) — Forward vs backward tracks, SOTA/memory gates, and independent Judge signoff.
- [`references/merge_s3_release.md`](references/merge_s3_release.md) — Cross-window `reopen-affected`, S3 gates (`L0–L4`), and `check-stop`.
- [`references/profiler_triage.md`](references/profiler_triage.md) — Hardware-first `ncu` / `nsys` 2D stall and 3D comm bubble diagnosis (SM90 / SM100 / SM103).
