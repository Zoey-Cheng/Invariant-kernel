---
name: gpu-profiler-triage
description: Hardware-first GPU kernel bottleneck diagnosis using NVIDIA Nsight Compute (`ncu`) and Nsight Systems (`nsys`) across Hopper (SM90: H100/H20) and Blackwell (SM100/SM103: B200/GB300). Standalone skill for classifying 2D stall regimes and 3D multi-GPU communication bubbles before editing kernel code.
---

<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# gpu-profiler-triage: Hardware-First Bottleneck Diagnosis

Always profile on real target hardware with real shapes before proposing kernel edits. Never confuse `compute-sanitizer` (correctness) with `ncu`/`nsys` (performance).

## Tool Selection

- **2D single-GPU kernels**: `ncu --set full` (or targeted `SpeedOfLight`, `WarpStateStats`, `MemoryWorkloadAnalysis`, `LaunchStats`). Always export `.ncu-rep` or CSV/JSON summary and record its SHA-256.
- **3D multi-GPU comm & overlap**: `nsys profile -t cuda,nvtx,osrt` across all ranks -> export `.sqlite` to measure per-rank stream overlap, barrier skew, and SM contention, then run `ncu` on the hottest kernel.

## 5-Regime Fast Triage

| Dominant Metric | Regime | First Lever |
|---|---|---|
| `dram__throughput >= 80%` | HBM Bandwidth Bound | Fuse elementwise/norm/quant stages; vectorize 128-bit loads; improve L2 persistence |
| `sm__pipe_tensor >= 80%` | Tensor Core Bound | Match MMA/WGMMA/UMMA tile shape; eliminate epilogue register spills; tune K-loop |
| `stall_long_scoreboard` / `stall_wait` | Memory / Barrier Latency | Deepen TMA async software pipeline (`num_stages`), split producer/consumer warps |
| `stall_short_scoreboard` / `l1tex` | SMEM Bank / Dependency | Swizzle SMEM layouts (`128B`), pad strides, reduce local memory spills |
| `Achieved Occupancy < 25%` or tiny grid | Wave Quantization / Launch Bound | Retile for exact SM count (e.g., 78/132/148/152 SMs), persistent kernels, PDL |

## Deep-Dive References

- 2D `ncu` stall counters & micro-architectural levers: [ncu_stall_playbook.md](references/ncu_stall_playbook.md)
- 3D Hopper vs Blackwell communication hardware & overlap patterns: [comm_arch_hopper_blackwell.md](references/comm_arch_hopper_blackwell.md)
