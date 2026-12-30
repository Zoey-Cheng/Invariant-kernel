<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# `kernel_sol_opt` — 2D/3D SOL Planner, Judge & Live Board

`tools/kernel_sol_opt/` is a zero-dependency Python toolkit for planning, auditing, and iteratively optimizing 2D/3D GPU kernels across Hopper (`H100`/`H20`) and Blackwell (`B200`/`GB300`).

## Design Philosophy & Stopping Standard (Maintainability vs. Peak Speed)

This toolkit was built primarily to **maintain `Invariant-kernel`** as models, GPU architectures, and parallelism schemes evolve. Because repository maintainability, cross-shape generality, and `0-ULP` determinism come first, **we deliberately do not chase the last few percent of micro-architectural peak** with brittle, shape-specific code.

All default stopping thresholds live in [`opt_policy.toml`](opt_policy.toml) (separate from GPU hardware specs in [`gpu_specs.toml`](gpu_specs.toml)), grouped into **Tunable targets/budgets** and **Advanced quality guards** (the 5 shared memory & `+1`-canary guards auto-sync at load time from `tools.kernel_benchmark.campaign` so the two tools never drift). Defaults are intentionally **pragmatic and relatively relaxed**:

- **2D Single-Op & Fused SOL (`physical_sol_practical_pct = 90.0`)**: Stop once a kernel reaches **≥90% of calibrated practical hardware SOL** (roughly **~75%–81% of theoretical peak**, aligned with NVIDIA Nsight Compute `SpeedOfLight.py`'s `80%` high-utilization boundary) and clears the OSS SOTA floor (`sota_max_ratio_fwd = 1.05`, `sota_max_ratio_bwd = 1.00`).
- **3D Compute-Communication Overlap**: Stop at **`≤1.03×`** ideal overlap (`ce_sharp`) or **`≤1.05×`** (`sm_only`).
- **Fusion Priority (`fusion_gap_trigger_pct = 15.0`)**: For multi-op chains, compute both **Unfused SOL** (separate kernels with intermediate HBM round-trips or serial compute+comm) and **Fused SOL** (single kernel / overlapped comm). Fuse first whenever `100% − Unfused SOL ≥ 15%`.
- **Early Exit on Diminishing Returns**: Complex fused or sparse kernels retire cleanly via `DONE_WALL` (≥2 distinct hypotheses stalled with verified `ncu`/`nsys` evidence + independent Judge sign-off) or `DONE_HEADROOM` (trace-grounded remaining E2E gain `< 0.3%`), plus hard caps (`budget_accept_rounds_p0 = 6`, `budget_accept_rounds_p1 = 4`, `max_total_attempts = 12`, `max_consecutive_failures = 4`).

**Want to push for more extreme performance?** Zero code changes needed—switch to the bundled [`presets/aggressive.toml`](presets/aggressive.toml) overlay (`95%` practical SOL, `10%` fusion trigger, `0.1%` E2E floor, `2×` budget/attempt caps) or supply your own TOML overlay while keeping every `0-ULP`, cold-L2, memory, and `+1` canary gate intact:

```bash
python -m tools.kernel_sol_opt plan --repo . --scope model --models qwen35 \
  --specs-overlay tools/kernel_sol_opt/presets/aggressive.toml --emit-config sol_opt.json
```

## SOL Definition & References

- **Origins**: Roofline Model (Williams, Waterman & Patterson, *CACM* 2009) and [NVIDIA Nsight Compute Speed of Light (SOL)](https://docs.nvidia.com/nsight-compute/); Unfused vs. Fused hardware SOL bounds and hardware-grounded kernel optimization benchmarking follow NVIDIA [SOLAR (`arXiv:2606.26383`)](https://arxiv.org/abs/2606.26383) and [SOL-ExecBench (`arXiv:2603.19173`)](https://arxiv.org/abs/2603.19173).
- **Formula**: `T_sol = max(T_compute, T_mem, T_sfu, T_comm, T_floor)` and `SOL% = T_sol / T_measured × 100%`. Theoretical peaks gate accounting errors (`>100.5%` → `FLOOR_INVALIDATED`); calibrated practical ceilings gate completion (`≥90%` → `DONE_SOL`).
- **Single-Op vs. Fused**: Single-op targets have one SOL (optimize the slowest engine directly to `≥90%`). Multi-op / 3D chains expose both Unfused and Fused SOL so the planner tells you whether to fuse/overlap first before micro-tuning.

## Quick Start

```bash
# 1. Build 3-layer topology & 4-tier DAG plan (zero-orphan check)
python -m tools.kernel_sol_opt plan --repo . --scope model --models qwen35 --strict-coverage

# 2. Initialize single-writer campaign ledger & live HTML board
python -m tools.kernel_sol_opt init --plan sol_opt_runs/plan.json --gpu b200

# 3. Record each verified optimization round (refreshes board_live.html)
python -m tools.kernel_sol_opt round --target <target_id> --gpu b200 --input round.json

# 4. Open live Roofline & progress board
python -m tools.kernel_sol_opt board --open
```

See [`.agents/skills/kernel-sol-opt/SKILL.md`](../../.agents/skills/kernel-sol-opt/SKILL.md) for the full agent orchestration workflow.
