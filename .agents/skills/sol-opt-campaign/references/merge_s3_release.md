<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Merge, 2D->3D Coupling Recheck, L0-L4 Gates & Stop Check

Load this file ONLY after optimization windows reach `s2_cleared == true` (`Cleared N/N`).

## 1. Cross-Window Merge (Skip if Run Serially)

1. Verify every window is clean (`git status`) and passes `python -m tools.sol_opt audit --config sol_opt.json`.
2. Merge branches in order: shared infrastructure -> 2D single-GPU window(s) -> 3D multi-GPU window(s).
3. Consolidate `dead_ends.jsonl` across windows so future campaigns inherit dead-end knowledge.

## 2. Post-Merge 2D -> 3D Coupling Recheck

Accelerating 2D kernels shortens `T_local`, which can expose previously hidden communication bubbles inside 3D overlap kernels:
1. Run `python -m tools.sol_opt override reopen-affected --config sol_opt.json --window <3d_tag> --session <id> --changed-files <merged_2d_files> --apply` (matched via `depends_files`, which `plan --emit-config` automatically populates with coupled 2D files).
2. Re-measure affected 3D overlap kernels via `python -m tools.bench_comm_3d` and capture an `nsys` trace on the merged tree.
3. For 3D windows with `depends_windows` declared in `sol_opt.json`, `python -m tools.sol_opt check-stop` automatically blocks completion until prerequisite 2D windows reach `s2_cleared == true`.
4. If any 3D kernel regresses or exceeds `1.03x`/`1.05x`, reopen ONLY that target:
   ```bash
   python -m tools.sol_opt override reopen --config sol_opt.json --window <3d_tag> --session <id> \
     --target <id> --reason "Post-merge 2D speedup exposed comm bubble"
   ```
   Reopening rolls state back to `S2_SEARCH_LOOP`, invalidates prior S3 gates, and refreshes `board.json`.

## 3. Declarative L0 -> L4 Verification Ladder (`python -m tools.sol_opt gate`)

Run every gate declared in `sol_opt.json` (`gates{L0_STATIC..L4_E2E}`) on a clean git tree (all changes committed first):

```bash
python -m tools.sol_opt gate --config sol_opt.json --level L0_STATIC --window <tag> --session <id>
python -m tools.sol_opt gate --config sol_opt.json --level L1_OP_2D --window <tag> --session <id>
python -m tools.sol_opt gate --config sol_opt.json --level L2_OP_3D --window <tag> --session <id>
```

- `gate` verifies `project.real_data_manifest` SHA-256 on disk before running each command and records the live `git_head`.
- Any subsequent code edit or commit makes prior S3 gate records stale (`check-stop` rejects stale `git_head` or dirty worktrees).

## 4. Fail-Closed Completion Check (`python -m tools.sol_opt check-stop`)

```bash
python -m tools.sol_opt check-stop --config sol_opt.json --window <tag>
python -m tools.sol_opt export-board --config sol_opt.json
```

- `EXIT=0` confirms BOTH `s2_cleared == true` AND all `required_s3_gates` passed at the live clean `git_head`.
- Once `EXIT=0`, release the window coordination lock (`python -m tools.sol_opt lease release`) and follow your local host/cluster policy to release GPUs.
- Never push or open upstream PRs without explicit human approval.
