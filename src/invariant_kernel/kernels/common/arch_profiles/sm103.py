# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Blackwell Ultra SM103 (B300 / GB300) architecture profile plugin."""

from __future__ import annotations

from . import ArchProfile


PROFILE = ArchProfile(
    sm=103,
    capability=(10, 3),
    arch_tag="sm_103a",
    fallback_sm=100,
    label="Blackwell/GB300",
    family="blackwell",
    supports_fp8_ue8m0=True,
    supports_fp8_backward=True,
    supports_256b_ldst=True,
)

__all__ = ["PROFILE"]
