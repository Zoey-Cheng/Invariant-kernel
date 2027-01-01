# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Hopper SM90 (H20 / H100 / H800 / H200) architecture profile plugin."""

from __future__ import annotations

from . import ArchProfile


PROFILE = ArchProfile(
    sm=90,
    capability=(9, 0),
    arch_tag="sm_90a",
    fallback_sm=None,
    label="Hopper/SM90",
    family="hopper",
    supports_fp8_ue8m0=False,
    supports_fp8_backward=False,
    supports_256b_ldst=False,
)

__all__ = ["PROFILE"]
