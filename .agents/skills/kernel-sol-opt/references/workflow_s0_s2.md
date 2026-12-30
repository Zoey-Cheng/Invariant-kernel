<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# S0–S2 Campaign Execution Loop

## S0 · Zero-Topology Planning & Window Setup

1. Derive the live 4-tier DAG (`base_2d || base_3d -> fused_2d -> fused_3d`) directly from repository AST, `forward()` dataflow, and RL/serving parallel configs:
   ```bash
   python -m tools.kernel_sol_opt plan --repo . --gpu b200 --scope arch --strict-coverage \
     --out sol_opt_runs/plan.json --emit-config sol_opt_runs/sol_opt.json
   ```
   - Use `--scope model --models <m>`, `--scope parallel --axis <tp|ep|sp|cp|fsdp2>`, or `--scope diff --changed-files <paths>` for incremental triggers.
   - Pass `--trace <trace.json>` to mine dynamic hotspots and verify zero unmapped `>=1%` kernels.
2. Initialize each window and launch the auto-refreshed live HTML dashboard (`board_live.html`):
   ```bash
   python -m tools.kernel_sol_opt init --config sol_opt_runs/sol_opt.json --window <win> --session <id> --open
   ```
3. Verify `real_data_manifest.json` before any GPU round (`python -m tools.kernel_sol_opt verify gate --config sol_opt_runs/sol_opt.json --level L1_OP_2D --dry-run`; `L0_STATIC` runs CPU-only contract checks without requiring GPU datasets).

## S1 · R0 Baseline Capture

- **2D targets**: run `tools.kernel_benchmark` per [`benchmark-invariant-kernels`](../../benchmark-invariant-kernels/SKILL.md), then convert to a strict-hygiene round JSON + receipt:
  ```bash
  python -m tools.kernel_sol_opt round --from-kbench --input <records.jsonl> --gpu b200 --target-id <id> --round-num 0 --out sol_opt_runs/r0.json
  ```
- **3D targets**: run `torchrun --nproc_per_node=8 -m tools.kernel_sol_opt.step3_auto_opt.comm_3d --op <op> --gpu b200 --input-pt <real_fixture.pt> --target-id <id> --round-num 0 --out sol_opt_runs/r0_3d.json`.
- Record R0 via `python -m tools.kernel_sol_opt round --config sol_opt_runs/sol_opt.json --window <win> --session <id> --input sol_opt_runs/r0.json --partial` (pass `--partial` for single-target slot submissions while sibling targets remain active; omit `--partial` when submitting all active targets together).

## S2 · Iterative Profiler-Driven Optimization

1. Select next ready targets (respecting upstream `depends_targets`): `python -m tools.kernel_sol_opt next --config sol_opt_runs/sol_opt.json --window <win>`.
2. For parallel multi-GPU workers inside one window, acquire disjoint GPU slot + file leases before editing:
   ```bash
   python -m tools.kernel_sol_opt lock slot acquire --config sol_opt_runs/sol_opt.json --window <win> --slot gpu0 --holder <worker> --target <id> --files <paths>
   ```
3. Diagnose stalls/bubbles with [`profiler_triage.md`](profiler_triage.md) before editing code; delegate kernel edits to [`optimize-invariant-kernels`](../../optimize-invariant-kernels/SKILL.md) and [`author-cute-sm100-kernels`](../../author-cute-sm100-kernels/SKILL.md).
4. Submit each measured round through the single parent writer (`round`), which automatically refreshes `board.json` and `board_live.html`.
5. If a new hotspot or fusion emerges mid-campaign, re-run `plan` and apply via `init --sync-plan <plan.json>` (never hand-edit `state_*.json`).
