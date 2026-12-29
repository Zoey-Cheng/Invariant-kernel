<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Hardware-First Profiler Triage (`ncu` & `nsys`, SM90 / SM100 / SM103)

Always extract concrete hardware counters before editing kernel code. For SM100 CuTe DSL physical schedule implementation details, hand off to [`author-cute-sm100-kernels`](../../author-cute-sm100-kernels/SKILL.md).

## 1. 2D Single-Kernel Stall Triage (`ncu`)

Capture kernel metrics on real data (`ncu --set full --replay-mode kernel ...`) and classify the dominant stall:

| Dominant Stall / Counter | Physical Cause | Action & Repo Rule |
| --- | --- | --- |
| `stall_long_scoreboard` + low L2 hit | HBM latency / uncoalesced or un-prefetched loads | Vectorize 16B loads, add TMA / `cp.async` multi-stage pipelining, fuse adjacent memory-bound ops. |
| `local_mem_spill > 0` or low occupancy | Register pressure / warpgroup reg ceiling | In SM100 CuTe DSL, use `cute.arch.setmaxregister_increase` / `setmaxregister_decrease` with 128-thread warpgroup alignment (never raw mismatched PTX `setmaxnreg`). |
| `stall_barrier` / `stall_wait` | Producer-consumer warp imbalance or redundant `syncthreads` | Balance MMA vs epilogue warps, overlap epilogue with next tile load, eliminate barrier-per-row loops. |
| `stall_mio_throttle` / bank conflicts | Shared memory bank conflicts or SFU saturation | Swizzle SMEM layout (`Swizzle<3,3,3>`), replace scalar `exp/rsqrt` chains with vectorized / fast paths that preserve `0-ULP`. |
| Low `sm__throughput` + tiny kernel (`<= 20 us`) | Launch / host overhead or tail-wave quantization | Check CUDA Graph capture, fuse launch-bound chain, or verify `small_m_latency` floor. |

## 2. 3D Multi-GPU Communication & Overlap Triage (`nsys`)

Capture multi-rank traces (`nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node ...`) and inspect `.sqlite`:

1. **Compute vs Comm bubble**: compare `T_end2end` against `max(T_local_compute, T_comm_wire)`. Exposed comm gaps > 5% indicate late dispatch or missing double-buffered wave split.
2. **SM contention during overlap**: on B200 (`sm_100a`, 148 SMs = 74 2-SM TPC pairs), reserve even TPC-aligned SM counts for `cluster=(2,1,1)` 2-CTA GEMMs (e.g., via `deep_gemm.set_num_sms` / `ep_sm_cap`) so comm CTAs never fragment 2-SM clusters.
3. **Interconnect tier check**:
   - Intra-node NVLink (B200/GB300 `900 GB/s`, H100 `450 GB/s`, H20 `450 GB/s`): verify SymmP2P / NVLS path is active without falling back to single-channel NCCL.
   - Cross-node IB/RoCE (`ep_hier`): verify intra-node NVLink gather completes before inter-node IB send and overlaps with local expert GEMM waves.
4. **Host launch gaps**: gaps > 50 us between consecutive GPU kernels in `nsys` indicate Python dispatch or `cudaStreamSynchronize` blocking — remove host syncs before tuning kernel math.
