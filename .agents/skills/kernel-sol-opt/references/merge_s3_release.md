<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Cross-Window Coupling Recheck, S3 Gates, and GPU Release

## 1. Cross-Window `2D -> 3D` Reopen Closure

Whenever any shared 2D kernel or helper changes (Trigger D), run live-AST cross-window reopen so affected `fused_2d` and coupled `fused_3d` targets cannot stay falsely `LOCKED`:

```bash
python -m tools.kernel_sol_opt override reopen-affected \
  --config sol_opt_runs/sol_opt.json --session <id> --all-windows \
  --changed-files src/invariant_kernel/kernels/common/rms_norm.py --apply
```

## 2. S3 Release Gates (`L0–L4`) on Clean `git HEAD`

All required S3 gates must execute and pass on a **clean** worktree (`dirty == false`) matching the current `git HEAD`:

```bash
# Audit ownership, forbidden files, env prefixes, and zero synthetic samples
python -m tools.kernel_sol_opt verify audit --config sol_opt_runs/sol_opt.json --window <win>

# Execute declared S3 gates (L0_STATIC, L1_OP_2D / L2_OP_3D)
python -m tools.kernel_sol_opt verify gate --config sol_opt_runs/sol_opt.json --window <win> --session <id> --level L0_STATIC
python -m tools.kernel_sol_opt verify gate --config sol_opt_runs/sol_opt.json --window <win> --session <id> --level L1_OP_2D
```

## 3. Step 4 Merge Closure (`verify merge`) & Fail-Closed GPU Release (`verify stop`)

Before merging accepted kernels or releasing GPUs, run Step 4 merge closure (`step4_merge/`) to confirm per-target `ACCEPT` / `DROP_LOW_ROI` / `HOLD_OR_DROP` verdicts, inspect non-blocking `retire_candidates` (legacy fused kernels slower than substitutable OSS SOTA with no memory win), check that accepted kernels landed at their `recommended_file` folder (`kernels/common/...` vs `kernels/<model>/...`), and refresh `step1_topology/dependency_index.json`:

```bash
# Verify ROI + placement + retirement advisory + topology index closure
python -m tools.kernel_sol_opt verify merge --config sol_opt_runs/sol_opt.json --window <win> --update-index

# Fail-closed GPU release check (allow_gpu_release == true)
python -m tools.kernel_sol_opt verify stop --config sol_opt_runs/sol_opt.json --window <win>
python -m tools.kernel_sol_opt board --config sol_opt_runs/sol_opt.json --open
```

- Any `OPEN` / `REOPEN` / `REGRESSION` target, unverified S3 gate, dirty worktree, or unsatisfied `depends_windows` forces non-zero exit.
- `DROP_LOW_ROI` targets (newly fused kernels whose `vs_base_ci.lo <= 1.0` or trace-grounded E2E gain `< e2e_gain_floor_pct` with no memory win) are exempt from placement checks so you can revert/drop them cleanly without blocking merge or GPU release.
- `retire_candidates` is advisory-only (non-blocking): confirm across target GPUs and verify `0-ULP` / backward tolerance equivalence before retiring a legacy hand-written fused kernel.
- `verify merge --update-index` also updates `step4_merge/experience_ledger.json` in place (overwrite-by-key, Top-3 tactics per `(op_family, engine, arch_family)`, auto-pruning deleted files) so the experience delta is reviewed inside the PR diff with zero pending queue; Step 2 automatically consumes `verified`/`rejected_low_roi` outcomes per arch family, and Step 3 `next` surfaces matching `prior_winning_tactics`.
- Release any remaining `lock slot` leases (`lock slot release`) and run `lock lease release` only after `verify stop` passes.
