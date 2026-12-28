<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# 2D `ncu` Stall Playbook (Hopper SM90 & Blackwell SM100/SM103)

## Minimum Command Pattern

```bash
ncu --target-processes all --kernel-name-base demangled \
  --launch-skip 5 --launch-count 3 \
  --metrics gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_wait_per_issue_active.ratio,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,launch__registers_per_thread \
  -o profile_rN -- <real_bench_cmd>
```

## Counter-to-Fix Mapping

1. **High `long_scoreboard` (>30% of stalls) + low DRAM%**: Insufficient memory-level parallelism. Increase TMA pipeline stages, prefetch next tile earlier, or widen K-split / split-K reduction (respecting `0-ULP` fixed reduction order on forward tracks!).
2. **High `short_scoreboard` + SMEM bank conflicts**: Apply 128-byte swizzling (`SWIZZLE_128B`), check `ldmatrix`/`stmatrix` alignment, or move scalar accumulators out of shared memory.
3. **High `launch__registers_per_thread` (>168) or non-zero local memory spills**: Reduce live range of epilogue fragments, use `setmaxnreg` for warp-specialized producer/consumer split (producer 24–40 regs, consumer 232–240 regs on SM90/SM100).
4. **Tail wave quantization (`blocks % sm_count != 0`)**: Retile `BLOCK_M`/`BLOCK_N` or switch to persistent tile scheduling tuned to exact SM counts (`H20=78`, `H100=132`, `B200=148`, `GB300=152`).
5. **High SFU / transcendental time (Softmax, SiLU, RoPE)**: On `GB300 (SM103)` exploit 2x SFU throughput; on `H100/B200` fuse epilogue math into tensor-core overlap windows without breaking forward `0-ULP` rounding order.
6. **Launch-bound tiny M (`<15 us`)**: Enable CUDA Graphs and Programmatic Dependent Launch (PDL) on SM90+/SM100+ to overlap epilogue with next-kernel prologue.

## Overlap Reference Patterns (No Universal Auto-Search Exists)

Follow NVIDIA Nsight Compute's **Analysis-Driven Optimization (ADO)** loop (`SOL -> Stall -> Source line -> single targeted refactor -> absolute latency check`). No single open-source engine automatically discovers optimal intra-kernel overlap across all fused operators; select from established reference templates matching the NCU stall regime:

- **Compiler-level parameter sweep first**: Triton `num_stages` / `warp_specialize` (Meta TLX) or TileLang `autotuner` (`tile_shape x num_stages x warp layout`) before hand-writing low-level barriers.
- **Hand-written Hopper/Blackwell GEMM & fused schedules (NVIDIA CUTLASS 3.x `CollectiveBuilder`)**:
  - `KernelTmaWarpSpecialized`: producer TMA load warps decoupled from consumer MMA warps (fixes `long_scoreboard`).
  - `KernelTmaWarpSpecializedCooperative`: multiple math warpgroups cooperating on large output tiles (high data reuse at Large-M).
  - `KernelTmaWarpSpecializedPingpong`: persistent 1-producer / 2-consumer alternating schedule overlapping Tensor Core MMA with SFU/epilogue math (same core pattern used by **FlashAttention-3/4**, `arXiv:2603.05451`, paired with Blackwell TMEM).
- **Multi-GPU comm overlap**: offload communication to Copy Engines / SHARP / `multimem` (`DeepEP` / `NCCL`) so comm CTAs do not starve local compute SMs.
