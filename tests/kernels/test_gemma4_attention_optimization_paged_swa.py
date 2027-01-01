# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Source-level, CPU dispatch, and GPU 0-ULP multi-page-size contracts for paged SWA."""
from __future__ import annotations

import inspect
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "src/invariant_kernel/kernels"


def test_paged_fusion_preserves_qualified_scalar_recurrence_verbatim():
    original = (ROOT / "gemma4/swa/fused.py").read_text()
    candidate = (ROOT / "gemma4/swa/paged_fused.py").read_text()
    start = "            scores = tl.zeros((BLOCK_M, 32), tl.float32)"
    stop = "    output_ptr = O"
    assert original[original.index(start):original.index(stop)] == candidate[candidate.index(start):candidate.index(stop)]
    rounding = "    scaled_m = tl.inline_asm_elementwise("
    assert original[original.index(rounding):original.index("\n\ndef gemma4_swa_contiguous_fused_forward")].strip() == candidate[candidate.index(rounding):candidate.index("\n\ndef gemma4_swa_paged_fused_forward")].strip()


def test_paged_offsets_widen_before_large_pointer_products():
    text = (ROOT / "gemma4/swa/paged_fused.py").read_text()
    for offset in (
        "physical_page[None, :].to(tl.int64) * stride_kb",
        "physical_page[:, None].to(tl.int64) * stride_vb",
        "q_token[:, None].to(tl.int64) * stride_qq",
        "q_token[:, None].to(tl.int64) * stride_oq",
        "q_token.to(tl.int64) * stride_lq",
    ):
        assert offset in text


def test_paged_swa_source_contracts_no_hardcoded_page16_in_fallback_or_unguarded_fast_decode():
    """Pure-Python source contract (runs without torch/triton) guarding page_size handling."""
    paged_fused_src = (ROOT / "gemma4/swa/paged_fused.py").read_text()
    assert "PAGE_SIZE: tl.constexpr = 16" in paged_fused_src
    assert "kv_pos // 16" not in paged_fused_src
    assert "kv_pos % 16" not in paged_fused_src
    assert "kv_pos // PAGE_SIZE" in paged_fused_src
    assert "kv_pos % PAGE_SIZE" in paged_fused_src

    vllm_fused_src = (ROOT.parent / "integrations/vllm/backends/gemma4_swa_fused.py").read_text()
    assert "PAGE_SIZE=page_size" in vllm_fused_src
    assert "num_blocks=int(key_cache.shape[0])" in vllm_fused_src

    triton_src = (ROOT / "gemma4/swa/triton.py").read_text()
    tma_guard = triton_src[
        triton_src.index("def _can_use_paged_decode_tma") : triton_src.index("_DECODE_KV_SMEM_LAYOUT_CACHE")
    ]
    assert "int(k.shape[1]) == _VLLM_BLOCK_SIZE" in tma_guard
    assert "int(v.shape[1]) == _VLLM_BLOCK_SIZE" in tma_guard

    decode_src = (ROOT / "gemma4/swa/decode_sm100.py").read_text()
    cute_guard = decode_src[
        decode_src.index("def _can_use_cute_swa_decode") : decode_src.index("if _HAS_CUTE_SM100:")
    ]
    assert "k.shape[1] == _VLLM_BLOCK_SIZE" in cute_guard
    assert "v.shape[1] == _VLLM_BLOCK_SIZE" in cute_guard


def test_paged_swa_parameterizes_page_size_and_guards_page16_fast_paths(monkeypatch):
    """Non-16 KV page sizes (e.g. vLLM 0.35 hybrid page_size=32) must never hit page16-only kernels."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from invariant_kernel.integrations.vllm.backends import gemma4_swa_fused as vllm_fused
    from invariant_kernel.kernels.gemma4.swa import (
        decode_sm100 as swa_decode,
        paged_fused as swa_paged_fused,
        triton as swa_triton,
    )

    # 1. No hardcoded // 16 or % 16 page addressing inside _gemma4_swa_paged_fused_canonical.
    src = inspect.getsource(swa_paged_fused._gemma4_swa_paged_fused_canonical.fn)
    assert "kv_pos // 16" not in src
    assert "kv_pos % 16" not in src
    assert "kv_pos // PAGE_SIZE" in src
    assert "kv_pos % PAGE_SIZE" in src
    sig = inspect.signature(swa_paged_fused._gemma4_swa_paged_fused_canonical.fn)
    assert sig.parameters["PAGE_SIZE"].default == 16

    # 2. Page16-only decode fast paths reject page_size != 16 on CPU.
    monkeypatch.setattr(swa_decode, "_HAS_CUTE_SM100", True)
    q = torch.empty((4, 16, 256), dtype=torch.bfloat16)
    out = torch.empty_like(q)
    lse = torch.empty((4, 16), dtype=torch.float32)
    for page_size, expected_tma in ((16, True), (32, False), (64, False)):
        k = torch.empty((8, page_size, 8, 256), dtype=torch.bfloat16)
        v = torch.empty((8, page_size, 8, 256), dtype=torch.bfloat16)
        assert swa_triton._can_use_paged_decode_tma(k, v) is expected_tma
        assert swa_decode._can_use_cute_swa_decode(q, k, v, out, lse) is expected_tma

    # 3. vLLM adapter forwards PAGE_SIZE and bounds args when page_size=32 falls back to Triton.
    captured: list[dict[str, object]] = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(*_args, **kwargs):
                captured.append({"grid": grid, **kwargs})
            return _launch

    class _NullCtx:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    monkeypatch.setattr(vllm_fused, "can_use_fa4_paged", lambda *_a, **_kw: False)
    monkeypatch.setattr(vllm_fused, "_gemma4_swa_paged_fused_canonical", _FakeKernel())
    monkeypatch.setattr(torch.cuda, "device", lambda _d: _NullCtx())

    k32 = torch.empty((12, 32, 8, 256), dtype=torch.bfloat16)
    v32 = torch.empty((12, 32, 8, 256), dtype=torch.bfloat16)
    qsl = torch.tensor([0, 4, 8], dtype=torch.int32)
    seqlens = torch.tensor([40, 36], dtype=torch.int32)
    bt = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    q_prefill = torch.empty((8, 16, 256), dtype=torch.bfloat16)
    vllm_fused.gemma4_swa_paged_fused_forward_vllm(
        q_prefill, k32, v32,
        query_start_loc=qsl, seq_lens=seqlens, block_table=bt,
        max_query_len=4, max_seq_len=40, scale=1.0,
    )
    assert len(captured) == 1
    assert captured[0]["PAGE_SIZE"] == 32
    assert captured[0]["num_reqs"] == 2
    assert captured[0]["table_width"] == 2
    assert captured[0]["num_blocks"] == 12

    # 4. Mismatched K/V page sizes fail closed on both vLLM entry points.
    k16 = torch.empty((12, 16, 8, 256), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="page_size"):
        vllm_fused.gemma4_swa_paged_fused_forward_vllm(
            q_prefill, k16, v32,
            query_start_loc=qsl, seq_lens=seqlens, block_table=bt,
            max_query_len=4, max_seq_len=40, scale=1.0,
        )
    with pytest.raises(ValueError, match="page_size"):
        swa_triton.gemma4_swa_paged_forward_vllm(
            q, k16, v32,
            query_start_loc=torch.arange(5, dtype=torch.int32),
            seq_lens=torch.full((4,), 40, dtype=torch.int32),
            block_table=torch.zeros((4, 2), dtype=torch.int32),
            max_query_len=1, max_seq_len=40, scale=1.0,
        )


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.full
@pytest.mark.parametrize("page_size", [16, 32, 64])
def test_gemma4_swa_paged_multi_page_size_prefill_and_decode_0ulp_gpu(page_size: int) -> None:
    """Prefill (paged_fused) and decode (paged_vllm) match contiguous oracle at 0-ULP for page_size 16/32/64."""
    torch = pytest.importorskip("torch")
    from _shared.cuda import make_paged_kv, require_sm100
    from _shared.numerics import diff_bits

    require_sm100()
    from invariant_kernel.integrations.vllm.backends.gemma4_swa_fused import (
        gemma4_swa_paged_fused_forward_vllm,
    )
    from invariant_kernel.kernels.gemma4.swa import (
        paged_fused as swa_paged_fused,
        triton as swa_triton,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(4000 + page_size)
    seq_lens = [37, 512, 1089, 129]
    q_lens = [37, 64, 33, 19]
    batch = len(seq_lens)
    max_seq = max(seq_lens)
    max_q = max(q_lens)

    k_dense = (torch.randn((batch, 8, max_seq, 256), generator=gen, dtype=torch.float32) * 0.4).bfloat16().to(device)
    v_dense = (torch.randn((batch, 8, max_seq, 256), generator=gen, dtype=torch.float32) * 0.4).bfloat16().to(device)
    kp, vp, bt = make_paged_kv(
        k_dense, v_dense, page_size=page_size, seq_lens=seq_lens,
        seed=5000 + page_size, spare_pages=4, poison_nan_tail=True, bhsd_input=True,
    )

    # 1. Ragged multi-request prefill: both standalone paged_fused and vLLM wrapper match contiguous oracle 0-ULP.
    q_rows = [
        (torch.randn((1, 16, ql, 256), generator=gen, dtype=torch.float32) * (256 ** -0.5)).bfloat16().to(device)
        for ql in q_lens
    ]
    q_flat = torch.cat([qr[0].transpose(0, 1) for qr in q_rows], dim=0).contiguous()
    qsl = torch.tensor([0, *torch.cumsum(torch.tensor(q_lens), dim=0).tolist()], dtype=torch.int32, device=device)
    sl_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)

    out_pf, lse_pf, _ = swa_paged_fused.gemma4_swa_paged_fused_forward(
        q_flat, kp, vp,
        query_start_loc=qsl, seq_lens=sl_t, block_table=bt,
        max_query_len=max_q, max_seq_len=max_seq, scale=1.0,
    )
    out_vllm, lse_vllm, _ = gemma4_swa_paged_fused_forward_vllm(
        q_flat, kp, vp,
        query_start_loc=qsl, seq_lens=sl_t, block_table=bt,
        max_query_len=max_q, max_seq_len=max_seq, scale=1.0,
    )
    torch.cuda.synchronize()

    offset = 0
    for b, (ql, sl) in enumerate(zip(q_lens, seq_lens)):
        ref_o, ref_l, _ = swa_triton.gemma4_swa_contiguous_forward(
            q_rows[b], k_dense[b : b + 1, :, :sl, :].contiguous(), v_dense[b : b + 1, :, :sl, :].contiguous(),
            query_start=sl - ql,
        )
        ref_o_flat = ref_o[0].transpose(0, 1).contiguous()
        ref_l_flat = ref_l[0].transpose(0, 1).contiguous()
        assert diff_bits(out_pf[offset : offset + ql], ref_o_flat) == 0
        assert diff_bits(lse_pf[offset : offset + ql], ref_l_flat) == 0
        assert diff_bits(out_vllm[offset : offset + ql], ref_o_flat) == 0
        assert diff_bits(lse_vllm[offset : offset + ql], ref_l_flat) == 0
        offset += ql

    # 2. Single-token decode across scattered pages (both standard NHD and vLLM LBNHC strided views)
    #    matches contiguous oracle 0-ULP.
    q_dec = (torch.randn((batch, 16, 256), generator=gen, dtype=torch.float32) * (256 ** -0.5)).bfloat16().to(device)
    qsl_dec = torch.arange(batch + 1, dtype=torch.int32, device=device)
    out_dec, lse_dec, _ = gemma4_swa_paged_fused_forward_vllm(
        q_dec, kp, vp,
        query_start_loc=qsl_dec, seq_lens=sl_t, block_table=bt,
        max_query_len=1, max_seq_len=max_seq, scale=1.0,
    )
    # Also exercise vLLM 0.35 packed LBNHC storage view: [blocks, Hkv, page_size, 2*D].transpose(1,2).split(D, -1)
    kv_lbnhc = torch.cat([kp.transpose(1, 2), vp.transpose(1, 2)], dim=-1).contiguous()
    kp_lbnhc, vp_lbnhc = kv_lbnhc.transpose(1, 2).split(256, dim=-1)
    out_pf_lbnhc, lse_pf_lbnhc, _ = gemma4_swa_paged_fused_forward_vllm(
        q_flat, kp_lbnhc, vp_lbnhc,
        query_start_loc=qsl, seq_lens=sl_t, block_table=bt,
        max_query_len=max_q, max_seq_len=max_seq, scale=1.0,
    )
    out_dec_lbnhc, lse_dec_lbnhc, _ = gemma4_swa_paged_fused_forward_vllm(
        q_dec, kp_lbnhc, vp_lbnhc,
        query_start_loc=qsl_dec, seq_lens=sl_t, block_table=bt,
        max_query_len=1, max_seq_len=max_seq, scale=1.0,
    )
    torch.cuda.synchronize()
    assert diff_bits(out_pf_lbnhc, out_vllm) == 0
    assert diff_bits(lse_pf_lbnhc, lse_vllm) == 0
    assert diff_bits(out_dec_lbnhc, out_dec) == 0
    assert diff_bits(lse_dec_lbnhc, lse_dec) == 0
    for b, sl in enumerate(seq_lens):
        ref_o, ref_l, _ = swa_triton.gemma4_swa_contiguous_forward(
            q_dec[b : b + 1].unsqueeze(2).contiguous(),
            k_dense[b : b + 1, :, :sl, :].contiguous(),
            v_dense[b : b + 1, :, :sl, :].contiguous(),
            query_start=sl - 1,
        )
        assert diff_bits(out_dec[b], ref_o[0, :, 0, :]) == 0
        assert diff_bits(lse_dec[b], ref_l[0, :, 0]) == 0
