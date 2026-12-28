<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# 3D Multi-GPU Communication Architecture (Hopper vs Blackwell)

## Hardware Capabilities & Practical Ceilings

| GPU | Intra-Node Link | Theoretical / Practical Uni BW | Hardware Offload | Inter-Node NIC |
|---|---|---|---|---|
| **H20 (SM90, 78 SM)** | NVLink 4 | 450 / 300 GB/s | NVLS / CE | IB 50 / 36 GB/s |
| **H100 SXM (SM90, 132 SM)** | NVLink 4 | 450 / 320 GB/s | NVLS / SHARP v3 / CE | IB 50 / 36 GB/s |
| **B200 (SM100, 148 SM)** | NVLink 5 | 900 / 450 GB/s | NVLS / SHARP v4 / `multimem` / CE | IB 50 / 36 GB/s |
| **GB300 (SM103, 152 SM)** | NVLink 5 (NVL72) | 900 / 450 GB/s | NVLS / SHARP v4 / `multimem` / CE | NVL72 / IB 36 GB/s |

## `nsys` Multi-Rank Diagnosis Checklist

1. **Unmasked communication bubbles**: Inspect per-rank CUDA streams in `.sqlite`. Measure `non_overlapped_comm_us = total_step_us - max(t_local_us, t_comm_us)`.
2. **SM contention tax**: Compare standalone `t_local_us` vs overlapped `t_local_us`. If compute slows down >5% during comm, move comm off SMs onto Copy Engines (CE) / SHARP / `multimem`, or cap comm CTAs strictly.
3. **Hot-expert load skew (EP All-to-All)**: Check max-rank vs median-rank token count. Splitting hot experts across ranks or rebalancing per-SM waves can break an old skewed floor (triggers `FLOOR_INVALIDATED`, requiring floor re-anchoring).
4. **Cross-node deduplication**: For multi-node EP, deduplicate tokens per destination node before RDMA/IBGDA dispatch, then fan out over intra-node NVLink.
5. **Forward `0-ULP` symmetry**: AllReduce / Combine on `forward_0ulp` tracks must preserve fixed reduction tree topology (e.g., fixed k-leaf binary tree) so inference `TP=k` matches training forward bit-for-bit.
