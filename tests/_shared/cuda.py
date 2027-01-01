# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared multi-arch CUDA availability checks and paged KV test tensor builders."""

from __future__ import annotations

import pytest
import torch

def has_sm100() -> bool:
    """Return True when CUDA is available and device 0 is SM100-family Blackwell (B200/GB300)."""
    if not torch.cuda.is_available():
        return False
    from invariant_kernel.kernels.common.arch import is_sm100

    return is_sm100(0, allow_cuda_init=True)


def has_supported_gpu() -> bool:
    """Return True when CUDA is available and device 0 matches any registered ``ArchProfile``."""
    if not torch.cuda.is_available():
        return False
    from invariant_kernel.kernels.common.arch import is_supported_sm

    return is_supported_sm(0, allow_cuda_init=True)


def require_supported_gpu(reason: str = "Supported CUDA GPU required") -> None:
    """Skip the active test unless CUDA device 0 matches a registered ``ArchProfile``."""
    if not has_supported_gpu():
        pytest.skip(reason)


def _check_model_support_gpu(profile: str):
    from invariant_kernel.kernels.common.arch import active_sm
    from invariant_kernel.support import check_support

    report = check_support(profile)
    if report.current_sm == 0:
        sm_val = active_sm(0, allow_cuda_init=True)
        if sm_val > 0:
            report = check_support(profile, sm=sm_val)
    return report


def has_model_support(profile: str) -> bool:
    """Return True when CUDA is available and ``support.check_support(profile)`` passes on device 0."""
    if not torch.cuda.is_available():
        return False
    return _check_model_support_gpu(profile).supported


def require_sm100(reason: str = "SM100 CUDA required", *, allow_newer: bool = False) -> None:
    """Skip the active test unless CUDA device 0 matches SM100-family (or ``>= 10`` if ``allow_newer``)."""
    if not torch.cuda.is_available():
        pytest.skip(reason)
    if allow_newer:
        major, _minor = torch.cuda.get_device_capability(0)
        ok = major >= 10
    else:
        from invariant_kernel.kernels.common.arch import is_sm100

        ok = is_sm100(0, allow_cuda_init=True)
    if not ok:
        pytest.skip(reason)


def require_model_supported(profile: str, *, reason: str | None = None) -> None:
    """Skip the active test unless ``support.check_support(profile)`` passes on the active GPU."""
    if not torch.cuda.is_available():
        pytest.skip(reason or f"CUDA required for model {profile!r}")
    report = _check_model_support_gpu(profile)
    if not report.supported:
        pytest.skip(reason or f"Model {profile!r} unsupported on sm_{report.current_sm}: {report.reason}")


def make_paged_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    page_size: int,
    seed: int = 0,
    seq_lens: list[int] | None = None,
    spare_pages: int = 0,
    scatter_pages: bool = True,
    poison_nan_tail: bool = False,
    bhsd_input: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack contiguous ``[B, (H|S), (S|H), D]`` KV tensors into shuffled physical pages.

    Returns ``(k_paged, v_paged, block_table)`` with ``k_paged``/``v_paged`` shaped
    ``[total_pages, page_size, H_kv, D]`` and ``block_table`` shaped ``[B, max_pages]``
    on ``k.device``.
    """
    device = k.device
    if bhsd_input:
        batch, hkv, max_len, hd = k.shape
    else:
        batch, max_len, hkv, hd = k.shape
    lengths = list(seq_lens) if seq_lens is not None else [max_len] * batch
    max_pages = max((sl + page_size - 1) // page_size for sl in lengths)
    total_pages = batch * max_pages + spare_pages

    kp = torch.empty((total_pages, page_size, hkv, hd), dtype=k.dtype, device=device)
    vp = torch.empty((total_pages, page_size, hkv, hd), dtype=v.dtype, device=device)
    if poison_nan_tail:
        kp.fill_(float("nan"))
        vp.fill_(float("nan"))
    else:
        kp.zero_()
        vp.zero_()

    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(total_pages, generator=gen, dtype=torch.int32) if scatter_pages else torch.arange(total_pages, dtype=torch.int32)
    bt = torch.full((batch, max_pages), -1, dtype=torch.int32)
    cursor = 0
    for b, sl in enumerate(lengths):
        n_pg = (sl + page_size - 1) // page_size
        for pg in range(n_pg):
            phys = int(perm[cursor].item())
            cursor += 1
            bt[b, pg] = phys
            s0 = pg * page_size
            s1 = min(sl, s0 + page_size)
            if bhsd_input:
                kp[phys, : s1 - s0] = k[b, :, s0:s1, :].transpose(0, 1)
                vp[phys, : s1 - s0] = v[b, :, s0:s1, :].transpose(0, 1)
            else:
                kp[phys, : s1 - s0] = k[b, s0:s1]
                vp[phys, : s1 - s0] = v[b, s0:s1]
    return kp, vp, bt.to(device)
