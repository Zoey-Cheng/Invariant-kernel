# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Native SM90/SM100 D=256 zero-carrier split-K/V sparse backward for Qwen3.8 QSA.

No Parameters or activations are cached. Compilation is dynamic in B/S and
persisted to local NVMe via ``_cute_aot_cache``; each invocation allocates only
compact per-KV-group FP32 scratch (``2.125 KiB/tok``). First-order only.
"""
from __future__ import annotations

from ....common.arch import is_sm90
from ....common.arch_dispatch import ArchDispatcher
from .._cute_common import QWEN38_QSA_SUPPORTED_TRITON_HEAD_PAIRS

def _sm100_qsa_d256_backward(*args, **kwargs):
    # Look up run_qsa_d256_backward via module attribute so monkeypatch spies remain active across calls.
    from . import _bridge

    return _bridge.run_qsa_d256_backward(*args, **kwargs)


_QSA_BWD_DISPATCH = ArchDispatcher.from_convention(
    "invariant_kernel.kernels.qwen38.qsa.backward",
    "qsa_d256_backward",
    "run_qsa_d256_backward",
    name="qwen38.qsa.backward",
    by_sm={100: _sm100_qsa_d256_backward},
)


def qsa_backward(q, k, v, out, dout, lse, routes, counts, *, scale: float = 1.0 / 16.0):
    import torch

    if q.ndim != 4 or q.shape[3] != 256:
        raise ValueError("QSA backward requires Q [B,S,Hq,256]")
    b, s, hq, _ = q.shape
    if s == 0 or b == 0:
        raise ValueError("QSA backward does not accept empty batch/sequence dimensions")
    if k.ndim != 4 or k.shape[0] != b or k.shape[1] == 0 or k.shape[3] != 256 or v.shape != k.shape:
        raise ValueError("QSA backward requires split K/V [B,Skv,Hkv,256]")
    s_kv = k.shape[1]
    hkv = k.shape[2]
    if (hq, hkv) not in QWEN38_QSA_SUPPORTED_TRITON_HEAD_PAIRS:
        raise ValueError(
            f"QSA backward unsupported head pair ({hq}, {hkv}); expected (24, 2), (16, 2), (8, 1), or (6, 1)"
        )
    if routes.shape != (b, s, 2051) or counts.shape != (b, s):
        raise ValueError("QSA backward requires route width 2051 and per-row counts")
    if not q.is_cuda:
        raise ValueError("QSA backward requires CUDA tensors")
    if out.shape != q.shape or dout.shape != q.shape or lse.shape != q.shape[:-1]:
        raise ValueError("QSA backward O/dO/LSE shape mismatch")
    if any(t.dtype != torch.bfloat16 or t.device != q.device for t in (q, k, v, out, dout)):
        raise ValueError("QSA backward requires BF16 activations on one CUDA device")
    if lse.dtype != torch.float32 or lse.device != q.device:
        raise ValueError("QSA backward requires FP32 natural-log LSE")
    if any(t.dtype != torch.int32 or t.device != q.device for t in (routes, counts)):
        raise ValueError("QSA backward requires CUDA int32 routes/counts")
    runner = _QSA_BWD_DISPATCH.resolve(q.device)
    if s == 1 and s_kv == 1:
        dv = dout.reshape(b, 1, hkv, hq // hkv, 256).float().sum(3).to(v.dtype)
        return torch.zeros_like(q), torch.zeros_like(k), dv * (counts > 0)[..., None, None]
    if s_kv != s and not is_sm90(q.device):
        raise ValueError("SM100 QSA backward requires k.shape[1] == q.shape[1]")
    return runner(q, k, v, out, dout, lse, routes, counts, scale=scale)
