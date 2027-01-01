# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Architecture-neutral Level-3 entrypoint for routed SwiGLU/SiTU MoE forward & autograd.

Pure-Python and zero-CUDA at import time. Routes via ``ArchDispatcher`` to
``swiglu_sm<N>.py`` (and legacy ``sm100_swiglu.py``) so Hopper/Blackwell/future
backends plug in without injecting arch branches into Blackwell kernels.
"""

from __future__ import annotations

from typing import Any

from ..arch_dispatch import ArchDispatcher
from .swiglu_backward import (
    swiglu_moe_backward,
    swiglu_moe_backward_from_state,
)

_SWIGLU_FWD_DISPATCH = ArchDispatcher.from_convention(
    "invariant_kernel.kernels.common.moe",
    "swiglu",
    "swiglu_moe_forward",
    name="moe.swiglu_forward",
    by_sm={
        100: "invariant_kernel.kernels.common.moe.sm100_swiglu:sm100_swiglu_moe_forward",
    },
)
_SWIGLU_FWD_ROUTED_DISPATCH = ArchDispatcher.from_convention(
    "invariant_kernel.kernels.common.moe",
    "swiglu",
    "swiglu_moe_forward_routed",
    name="moe.swiglu_forward_routed",
    by_sm={
        100: "invariant_kernel.kernels.common.moe.sm100_swiglu:sm100_swiglu_moe_forward_routed",
    },
)
_SWIGLU_FWD_STATE_DISPATCH = ArchDispatcher.from_convention(
    "invariant_kernel.kernels.common.moe",
    "swiglu",
    "swiglu_moe_forward_with_state",
    name="moe.swiglu_forward_with_state",
    by_sm={
        100: "invariant_kernel.kernels.common.moe.sm100_swiglu:sm100_swiglu_moe_forward_with_state",
    },
)


def swiglu_moe_forward(
    hidden_states: Any,
    gate_up_weight: Any,
    down_weight: Any,
    topk_weights: Any,
    topk_ids: Any,
    **kwargs: Any,
) -> Any:
    """Run batch-invariant routed SwiGLU/SiTU MoE forward via L3 dispatch."""
    if not getattr(hidden_states, "is_cuda", False):
        raise ValueError("SwiGLU MoE forward requires CUDA hidden states")
    impl = _SWIGLU_FWD_DISPATCH.resolve(hidden_states.device)
    return impl(
        hidden_states,
        gate_up_weight,
        down_weight,
        topk_weights,
        topk_ids,
        **kwargs,
    )


def swiglu_moe_forward_routed(
    hidden_states: Any,
    gate_up_weight: Any,
    down_weight: Any,
    topk_ids: Any,
    **kwargs: Any,
) -> Any:
    """Run uncombined per-slot SwiGLU/SiTU MoE forward via L3 dispatch."""
    if not getattr(hidden_states, "is_cuda", False):
        raise ValueError("SwiGLU MoE routed forward requires CUDA hidden states")
    impl = _SWIGLU_FWD_ROUTED_DISPATCH.resolve(hidden_states.device)
    return impl(
        hidden_states,
        gate_up_weight,
        down_weight,
        topk_ids,
        **kwargs,
    )


def swiglu_moe_forward_with_state(
    hidden_states: Any,
    gate_up_weight: Any,
    down_weight: Any,
    topk_weights: Any,
    topk_ids: Any,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Run routed SwiGLU/SiTU MoE forward returning ``(out, state)`` via L3 dispatch."""
    if not getattr(hidden_states, "is_cuda", False):
        raise ValueError("SwiGLU MoE forward_with_state requires CUDA hidden states")
    impl = _SWIGLU_FWD_STATE_DISPATCH.resolve(hidden_states.device)
    return impl(
        hidden_states,
        gate_up_weight,
        down_weight,
        topk_weights,
        topk_ids,
        **kwargs,
    )


_AUTOGRAD_FN_CLS: Any = None


def _get_bf16_moe_autograd_fn() -> Any:
    global _AUTOGRAD_FN_CLS
    if _AUTOGRAD_FN_CLS is not None:
        return _AUTOGRAD_FN_CLS

    import torch

    class _Bf16MoEFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            hidden: torch.Tensor,
            w13: torch.Tensor,
            w2: torch.Tensor,
            topk_weights: torch.Tensor,
            topk_ids: torch.Tensor,
            expert_offset: int,
            ep_tree_leaves: int,
            act_id: int,
            gate_softcap: float,
            up_softcap: float,
        ) -> torch.Tensor:
            dev = hidden.device
            x_bf16 = (
                hidden
                if (hidden.dtype is torch.bfloat16 and hidden.is_contiguous())
                else hidden.to(torch.bfloat16).contiguous()
            )
            w13_b = (
                w13
                if (w13.dtype is torch.bfloat16 and w13.is_contiguous())
                else w13.to(torch.bfloat16).contiguous()
            )
            w2_b = (
                w2
                if (w2.dtype is torch.bfloat16 and w2.is_contiguous())
                else w2.to(torch.bfloat16).contiguous()
            )
            hidden_dim = int(x_bf16.shape[1])
            intermediate = int(w13_b.shape[1]) // 2
            top_k = int(topk_ids.shape[1])
            can_use_state = (
                hidden_dim >= 512
                and intermediate >= 256
                and (hidden_dim & 7) == 0
                and (intermediate & 7) == 0
                and top_k in (1, 2, 4, 8, 10)
            )
            ctx.expert_offset = expert_offset
            ctx.hidden_dtype = hidden.dtype
            ctx.w13_dtype = w13.dtype
            ctx.w2_dtype = w2.dtype
            ctx.weights_dtype = topk_weights.dtype
            ctx.act_name = "situ" if act_id == 2 else "swiglu"
            ctx.gate_softcap = float(gate_softcap)
            ctx.up_softcap = float(up_softcap)
            use_situ = act_id == 2
            with torch.cuda.device(dev):
                if can_use_state:
                    out, state = swiglu_moe_forward_with_state(
                        x_bf16,
                        w13_b,
                        w2_b,
                        topk_weights,
                        topk_ids,
                        expert_offset=expert_offset,
                        ep_tree_leaves=ep_tree_leaves,
                        activation=act_id,
                        gate_softcap=gate_softcap if use_situ else None,
                        up_softcap=up_softcap if use_situ else None,
                    )
                    ctx.use_state = True
                    ctx.save_for_backward(
                        state[0],
                        state[1],
                        state[2],
                        state[3],
                        state[4],
                        state[5],
                        state[6],
                        state[8],
                        state[9],
                    )
                else:
                    out = swiglu_moe_forward(
                        x_bf16,
                        w13_b,
                        w2_b,
                        topk_weights,
                        topk_ids,
                        expert_offset=expert_offset,
                        ep_tree_leaves=ep_tree_leaves,
                        activation=act_id,
                        gate_softcap=gate_softcap if use_situ else None,
                        up_softcap=up_softcap if use_situ else None,
                    )
                    ctx.use_state = False
                    ctx.save_for_backward(x_bf16, w13_b, w2_b, topk_weights, topk_ids)
            return out

        @staticmethod
        def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
            needs = (
                bool(ctx.needs_input_grad[0]),
                bool(ctx.needs_input_grad[1]),
                bool(ctx.needs_input_grad[2]),
                bool(ctx.needs_input_grad[3]),
            )
            if not any(needs):
                return (None,) * 10
            if grad_output.is_cuda:
                torch.cuda.set_device(grad_output.device)
            grad_bf16 = (
                grad_output
                if (grad_output.dtype is torch.bfloat16 and grad_output.is_contiguous())
                else grad_output.to(torch.bfloat16).contiguous()
            )
            if ctx.use_state:
                (
                    x_bf16,
                    w13_b,
                    w2_b,
                    weights_f32,
                    fc1_compact,
                    cu,
                    rows,
                    inverse_compact,
                    sorted_scores,
                ) = ctx.saved_tensors
                state = [
                    x_bf16,
                    w13_b,
                    w2_b,
                    weights_f32,
                    fc1_compact,
                    cu,
                    rows,
                    rows,
                    inverse_compact,
                    sorted_scores,
                    ctx.expert_offset,
                ]
                dw_dtype = (
                    torch.float32
                    if (
                        (needs[1] and ctx.w13_dtype == torch.float32)
                        or (needs[2] and ctx.w2_dtype == torch.float32)
                    )
                    else torch.bfloat16
                )
                droute_dtype = (
                    ctx.weights_dtype
                    if ctx.weights_dtype in (torch.bfloat16, torch.float32)
                    else torch.float32
                )
                dx, dw13, dw2, droute = swiglu_moe_backward_from_state(
                    state,
                    grad_bf16,
                    needs=needs,
                    dw_dtype=dw_dtype,
                    droute_dtype=droute_dtype,
                    release_state=True,
                    act=ctx.act_name,
                    gate_softcap=ctx.gate_softcap,
                    up_softcap=ctx.up_softcap,
                )
            else:
                x_bf16, w13_b, w2_b, topk_weights, topk_ids = ctx.saved_tensors
                weights_f32 = (
                    topk_weights
                    if (topk_weights.dtype is torch.float32 and topk_weights.is_contiguous())
                    else topk_weights.to(torch.float32).contiguous()
                )
                dx, dw13, dw2, droute = swiglu_moe_backward(
                    x_bf16,
                    w13_b,
                    w2_b,
                    weights_f32,
                    grad_bf16,
                    topk_ids,
                    needs=needs,
                    dw13_dtype=ctx.w13_dtype,
                    dw2_dtype=ctx.w2_dtype,
                    direct_accumulation=True,
                    expert_offset=ctx.expert_offset,
                    act=ctx.act_name,
                    gate_softcap=ctx.gate_softcap,
                    up_softcap=ctx.up_softcap,
                )
            if dx is not None and dx.dtype is not ctx.hidden_dtype:
                dx = dx.to(ctx.hidden_dtype)
            if dw13 is not None and dw13.dtype is not ctx.w13_dtype:
                dw13 = dw13.to(ctx.w13_dtype)
            if dw2 is not None and dw2.dtype is not ctx.w2_dtype:
                dw2 = dw2.to(ctx.w2_dtype)
            if droute is not None and droute.dtype is not ctx.weights_dtype:
                droute = droute.to(ctx.weights_dtype)
            return dx, dw13, dw2, droute, None, None, None, None, None, None

    _AUTOGRAD_FN_CLS = _Bf16MoEFn
    return _AUTOGRAD_FN_CLS


def swiglu_moe_autograd(
    hidden: Any,
    w13: Any,
    w2: Any,
    topk_weights: Any,
    topk_ids: Any,
    *,
    expert_offset: int = 0,
    ep_tree_leaves: int = 0,
    activation: int | str = 0,
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
) -> Any:
    """Apply L3-dispatched BF16 SwiGLU/SiTU MoE forward with state-reusing autograd."""
    import torch

    if isinstance(activation, int):
        act_id = activation
    else:
        name = str(activation).strip().lower()
        act_id = 0 if name == "swiglu" else (2 if name == "situ" else -1)
    if act_id not in (0, 2):
        raise ValueError(
            f"swiglu_moe_autograd supports SwiGLU/SiTU activations, got {activation!r}"
        )
    gate_cap = 0.0 if gate_softcap is None else float(gate_softcap)
    up_cap = 0.0 if up_softcap is None else float(up_softcap)
    requires_grad = torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad
        for t in (hidden, w13, w2, topk_weights)
    )
    if requires_grad:
        return _get_bf16_moe_autograd_fn().apply(
            hidden,
            w13,
            w2,
            topk_weights,
            topk_ids,
            expert_offset,
            ep_tree_leaves,
            act_id,
            gate_cap,
            up_cap,
        )
    return swiglu_moe_forward(
        hidden,
        w13,
        w2,
        topk_weights,
        topk_ids,
        expert_offset=expert_offset,
        ep_tree_leaves=ep_tree_leaves,
        activation=act_id,
        gate_softcap=gate_cap if act_id == 2 else None,
        up_softcap=up_cap if act_id == 2 else None,
    )


__all__ = [
    "swiglu_moe_autograd",
    "swiglu_moe_forward",
    "swiglu_moe_forward_routed",
    "swiglu_moe_forward_with_state",
]
