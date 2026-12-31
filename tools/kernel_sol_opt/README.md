<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# `kernel_sol_opt` — 2D/3D SOL Planner, Judge & Live Board

`tools/kernel_sol_opt/` is a zero-dependency Python toolkit for planning, auditing, and iteratively optimizing 2D/3D GPU kernels across Hopper (`H100`/`H20`) and Blackwell (`B200`/`GB300`).

## Design Philosophy & Stopping Standard (Maintainability vs. Peak Speed)

This toolkit was built primarily to **maintain `Invariant-kernel`** as models, GPU architectures, and parallelism schemes evolve. Because repository maintainability, cross-shape generality, and `0-ULP` determinism come first, **we deliberately do not chase the last few percent of micro-architectural peak** with brittle, shape-specific code.

All default stopping thresholds live in [`opt_policy.toml`](opt_policy.toml) (separate from GPU hardware specs in [`gpu_specs.toml`](gpu_specs.toml)), grouped into **Tunable targets/budgets** and **Advanced quality guards** (the 5 shared memory & `+1`-canary guards auto-sync at load time from `tools.kernel_benchmark.campaign` so the two tools never drift). Defaults are intentionally **pragmatic and relatively relaxed**:

- **2D Single-Op & Fused SOL (`physical_sol_practical_pct = 90.0`)**: Stop once a kernel reaches **≥90% of calibrated practical hardware SOL** (roughly **~75%–81% of theoretical peak**, aligned with NVIDIA Nsight Compute `SpeedOfLight.py`'s `80%` high-utilization boundary) and clears the OSS SOTA floor (`sota_max_ratio_fwd = 1.05`, `sota_max_ratio_bwd = 1.00`).
- **3D Compute-Communication Overlap**: Stop at **`≤1.03×`** ideal overlap (`ce_sharp`) or **`≤1.05×`** (`sm_only`).
- **Fusion Priority (`fusion_gap_trigger_pct = 15.0`)**: For multi-op chains, compute both **Unfused SOL** (separate kernels with intermediate HBM round-trips or serial compute+comm) and **Fused SOL** (single kernel / overlapped comm). Fuse first whenever `100% − Unfused SOL ≥ 15%`; L2-resident chains are automatically downranked, and untraced static AST guesses (`L3_ast_rule`) stay visible in `plan --html` as deferred until `--trace` or `--force-opt` promotes them.
- **Maintainability & Backend Ladder**: Prefer **Triton** for elementwise / norm / activation / epilogue fusions (portable across CUDA/PyTorch/GPU generations); use **CuTe DSL** only when SM90/SM100 Tensor Core / TMEM / WGMMA hardware features are genuinely required, and always lazy-import optional backends while preserving a Triton/PyTorch fallback. Under `--scope model`, shared bases are strictly `verify_new_shapes_only` (read-only verification on new shapes, never re-tuned unless `--force-opt`).
- **Early Exit & ROI Closure**: Complex kernels retire via `DONE_WALL` (≥2 distinct hypotheses stalled with verified `ncu`/`nsys` evidence) or `DONE_HEADROOM` (trace-grounded remaining E2E gain `< 0.3%`), plus hard caps (`budget_accept_rounds_p0 = 6`, `budget_accept_rounds_p1 = 4`, `max_total_attempts = 12`, `max_consecutive_failures = 4`). In Step 4, newly mined fusions that fail statistical/E2E ROI with no memory win are rejected as `DROP_LOW_ROI`, and existing fused kernels overtaken by substitutable OSS SOTA are surfaced as non-blocking `retire_candidates`.

**Want to push for more extreme performance?** Zero code changes needed—override any tunable threshold in [`opt_policy.toml`](opt_policy.toml) by passing your own TOML file via `--specs-overlay <custom.toml>` (or `hardware.specs_overlay` in `sol_opt.json`) while keeping every `0-ULP`, cold-L2, memory, and `+1` canary gate intact:

```bash
python -m tools.kernel_sol_opt plan --repo . --scope model --models qwen35 \
  --specs-overlay my_policy.toml --emit-config sol_opt.json
```

## SOL Definition & References

- **Origins**: Roofline Model (Williams, Waterman & Patterson, *CACM* 2009) and [NVIDIA Nsight Compute Speed of Light (SOL)](https://docs.nvidia.com/nsight-compute/); Unfused vs. Fused hardware SOL bounds and hardware-grounded kernel optimization benchmarking follow NVIDIA [SOLAR (`arXiv:2606.26383`)](https://arxiv.org/abs/2606.26383) and [SOL-ExecBench (`arXiv:2603.19173`)](https://arxiv.org/abs/2603.19173).
- **Formula**: `T_sol = max(T_compute, T_mem, T_sfu, T_comm, T_floor)` and `SOL% = T_sol / T_measured × 100%`. Theoretical peaks gate accounting errors (`>100.5%` → `FLOOR_INVALIDATED`); calibrated practical ceilings gate completion (`≥90%` → `DONE_SOL`).
- **Single-Op vs. Fused**: Single-op targets have one SOL (optimize the slowest engine directly to `≥90%`). Multi-op / 3D chains expose both Unfused and Fused SOL so the planner tells you whether to fuse/overlap first before micro-tuning.

## Four-Stage Layout

1. **`step1_topology/`**: Live AST dependency graph, model discovery, and locked snapshot (`dependency_index.json`).
2. **`step2_fusion_plan/`**: 2D/3D fusion mining, 4-tier DAG ordering, placement recommendation, scope slicing, and interactive HTML panorama review (`plan --html <plan.html>`). Existing shared bases default to `verify_new_shapes_only` (read-only); untraced static AST guesses (`L3_ast_rule`) stay deferred for review until `--trace` or `--force-opt`; pass `--skip-fusion` to bypass Step 2 fusion mining entirely.
3. **`step3_auto_opt/`**: Fail-closed SOL judging, stopping FSM, single-writer leases/slots, `kernel_benchmark` bridge, 3D comm bench, and live HTML board.
4. **`step4_merge/`**: Accept / `DROP_LOW_ROI` / Hold decision, non-blocking `retire_candidates` advisory, folder placement check (`recommended_file`), L0–L4 gates, and `verify merge --update-index` to refresh both `step1_topology/dependency_index.json` and the structured `step4_merge/experience_ledger.json` (keyed by `pattern::arch`, `op_family::engine::arch` Top-3 tactics, and `target::arch` retire watch — reviewed directly in PR git diff with zero pending backlog; Step 2 auto-promotes verified fusions / skips same-arch rejected fusions, and Step 3 feeds matching winning tactics into `next`).

## Quick Start

```bash
# Step 1 + 2: Build topology & fusion plan + interactive HTML panorama (add --skip-fusion for base-only maintenance)
python -m tools.kernel_sol_opt plan --repo . --scope model --models qwen35 --strict-coverage \
  --html sol_opt_runs/plan_panorama.html --emit-config sol_opt.json

# Step 3: Initialize ledger, record verified rounds, and open live HTML board
python -m tools.kernel_sol_opt init --config sol_opt.json --window plan_campaign_2d --session w1 --open
python -m tools.kernel_sol_opt round --config sol_opt.json --window plan_campaign_2d --session w1 --input round.json

# Step 4: Verify accept/drop, placement, L0-L4 gates, and refresh Step 1 topology index
python -m tools.kernel_sol_opt verify merge --config sol_opt.json --window plan_campaign_2d --update-index
```

See [`.agents/skills/kernel-sol-opt/SKILL.md`](../../.agents/skills/kernel-sol-opt/SKILL.md) for the full agent orchestration workflow.
