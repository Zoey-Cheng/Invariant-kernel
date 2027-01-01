# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Blackwell SM100 (B200) architecture profile plugin."""

from __future__ import annotations

from . import ArchProfile


PROFILE = ArchProfile(
    sm=100,
    capability=(10, 0),
    arch_tag="sm_100a",
    fallback_sm=None,
    label="Blackwell/B200",
    family="blackwell",
)

__all__ = ["PROFILE"]
