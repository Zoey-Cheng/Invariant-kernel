# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Hopper SM90 backend for batch-invariant selected-token log-probabilities."""

from __future__ import annotations

import torch

from ..arch import is_sm90
from .sm100_selected import (
    DEFAULT_SPLIT_MAX_ROWS,
    launch_sm100_selected_logprobs,
    launch_sm100_tempered_selected_logprobs,
)


def launch_sm90_selected_logprobs(
    logits_2d: torch.Tensor,
    token_ids: torch.Tensor,
    output: torch.Tensor,
    *,
    num_token_ids: int,
    max_contiguous_4: bool,
    scalar_topk: bool,
    split_max_rows: int = DEFAULT_SPLIT_MAX_ROWS,
    precomputed_row_max: torch.Tensor | None = None,
    workspace: dict | None = None,
    softcap: float | None = None,
) -> torch.Tensor:
    """Launch the pure-Triton selected-token logprob kernel on Hopper SM90."""
    if not logits_2d.is_cuda or not is_sm90(logits_2d.device):
        raise RuntimeError(
            f"launch_sm90_selected_logprobs requires Hopper SM90 CUDA device, got {logits_2d.device}"
        )
    with torch.cuda.device(logits_2d.device):
        return launch_sm100_selected_logprobs(
            logits_2d,
            token_ids,
            output,
            num_token_ids=num_token_ids,
            max_contiguous_4=max_contiguous_4,
            scalar_topk=scalar_topk,
            split_max_rows=split_max_rows,
            precomputed_row_max=precomputed_row_max,
            workspace=workspace,
            softcap=softcap,
        )


def launch_sm90_tempered_selected_logprobs(
    logits_2d: torch.Tensor,
    token_ids: torch.Tensor,
    temperatures: torch.Tensor,
    output: torch.Tensor,
    *,
    split_max_rows: int = DEFAULT_SPLIT_MAX_ROWS,
    workspace: dict | None = None,
    softcap: float | None = None,
) -> torch.Tensor:
    """Launch the pure-Triton tempered selected-token logprob kernel on Hopper SM90."""
    if not logits_2d.is_cuda or not is_sm90(logits_2d.device):
        raise RuntimeError(
            f"launch_sm90_tempered_selected_logprobs requires Hopper SM90 CUDA device, got {logits_2d.device}"
        )
    with torch.cuda.device(logits_2d.device):
        return launch_sm100_tempered_selected_logprobs(
            logits_2d,
            token_ids,
            temperatures,
            output,
            split_max_rows=split_max_rows,
            workspace=workspace,
            softcap=softcap,
        )


# Convention-routed L3 aliases consumed by ArchDispatcher.from_convention(..., "selected", ...).
launch_selected_logprobs = launch_sm90_selected_logprobs
launch_tempered_selected_logprobs = launch_sm90_tempered_selected_logprobs

__all__ = [
    "launch_selected_logprobs",
    "launch_sm90_selected_logprobs",
    "launch_sm90_tempered_selected_logprobs",
    "launch_tempered_selected_logprobs",
]
