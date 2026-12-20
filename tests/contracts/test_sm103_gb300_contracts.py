# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure-CPU AST and unit contract guardrails preventing SM103 (GB300) regressions in CI.

GitHub Actions CI (``.github/workflows/ci.yml``) runs exclusively on CPU with
``CUDA_VISIBLE_DEVICES=""``. These contracts lock the SM103/GB300 invariants so
future B200-developed PRs cannot silently re-introduce ``(10, 0)``-only checks,
hardcoded ``sm_100a`` CuTe AOT/compile options, or broken DeepGEMM/HCA fallbacks.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "invariant_kernel"


def _find_hardcoded_sm100_only_capability_checks(source: str, rel_path: str) -> list[str]:
    """Detect ``get_device_capability(...) == (10, 0)`` or ``!= (10, 0)`` in AST."""
    tree = ast.parse(source, filename=rel_path)
    hits: list[str] = []

    def _is_cap_call(node: ast.AST) -> bool:
        if not isinstance(node, ast.Call):
            return False
        fn = node.func
        name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
        return name in {"get_device_capability", "sm_capability"}

    def _is_sm100_tuple(node: ast.AST) -> bool:
        if not isinstance(node, ast.Tuple) or len(node.elts) != 2:
            return False
        a, b = node.elts
        return (
            isinstance(a, ast.Constant)
            and a.value == 10
            and isinstance(b, ast.Constant)
            and b.value == 0
        )

    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
            continue
        op = node.ops[0]
        if not isinstance(op, (ast.Eq, ast.NotEq)):
            continue
        left, right = node.left, node.comparators[0]
        if (_is_cap_call(left) and _is_sm100_tuple(right)) or (
            _is_sm100_tuple(left) and _is_cap_call(right)
        ):
            hits.append(f"{rel_path}:{node.lineno}: hardcoded (10, 0)-only capability check; use is_sm100() or BLACKWELL_SM100_FAMILY")
    return hits


def _find_hardcoded_sm100a_in_cute_aot_or_opts(source: str, rel_path: str) -> list[str]:
    """Detect hardcoded ``cuda_arch="sm_100a"`` in ``load_or_compile_cute_aot`` or ``--gpu-arch sm_100a``."""
    tree = ast.parse(source, filename=rel_path)
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            fn_name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if fn_name == "load_or_compile_cute_aot":
                for kw in node.keywords:
                    if (
                        kw.arg == "cuda_arch"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value == "sm_100a"
                    ):
                        hits.append(
                            f"{rel_path}:{kw.value.lineno}: hardcoded cuda_arch='sm_100a' in load_or_compile_cute_aot; omit to default to cute_arch_tag()"
                        )
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if "--gpu-arch sm_100a" in val or "--gpu-arch=sm_100a" in val:
                hits.append(
                    f"{rel_path}:{node.lineno}: hardcoded '--gpu-arch sm_100a' literal; use cute_compile_options()"
                )
    return hits


class TestSm103AstGuardrails:
    def test_synthetic_negative_controls_catch_sm103_regressions(self) -> None:
        bad_cap = "ok = torch.cuda.get_device_capability(dev) == (10, 0)\n"
        assert _find_hardcoded_sm100_only_capability_checks(bad_cap, "synthetic.py")

        bad_aot = 'load_or_compile_cute_aot(key_parts=("k",), cuda_arch="sm_100a", build_fn=fn)\n'
        assert _find_hardcoded_sm100a_in_cute_aot_or_opts(bad_aot, "synthetic.py")

        bad_opt = 'OPTS = "--opt-level 3 --gpu-arch sm_100a --enable-tvm-ffi"\n'
        assert _find_hardcoded_sm100a_in_cute_aot_or_opts(bad_opt, "synthetic.py")

    def test_no_hardcoded_sm100_only_capability_equality_in_src(self) -> None:
        violations: list[str] = []
        for py_path in sorted(SRC_ROOT.rglob("*.py")):
            rel = py_path.relative_to(REPO_ROOT).as_posix()
            violations.extend(
                _find_hardcoded_sm100_only_capability_checks(py_path.read_text(encoding="utf-8"), rel)
            )
        assert not violations, (
            "SM103/GB300 regression: hardcoded (10, 0)-only capability comparison in src/:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )

    def test_no_hardcoded_sm100a_in_aot_or_compile_options(self) -> None:
        violations: list[str] = []
        for py_path in sorted(SRC_ROOT.rglob("*.py")):
            rel = py_path.relative_to(REPO_ROOT).as_posix()
            violations.extend(
                _find_hardcoded_sm100a_in_cute_aot_or_opts(py_path.read_text(encoding="utf-8"), rel)
            )
        assert not violations, (
            "SM103/GB300 regression: hardcoded sm_100a in CuTe AOT or compile options:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )


class TestSm103CpuContracts:
    def test_arch_sm103_family_and_compile_options(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from invariant_kernel.kernels.common import arch

        arch._SM100_FAST_CACHE.clear()
        monkeypatch.setattr(arch, "sm_capability", lambda device=None: (10, 3))
        assert arch.is_sm100() is True
        assert arch.is_sm103() is True
        assert arch.cute_arch_tag() == "sm_103a"
        assert arch.cute_compile_options() == "--opt-level 3 --gpu-arch sm_103a --enable-tvm-ffi"

        monkeypatch.setattr(arch, "sm_capability", lambda device=None: (10, 0))
        assert arch.is_sm100() is True
        assert arch.is_sm103() is False
        assert arch.cute_arch_tag() == "sm_100a"
        assert arch.cute_compile_options() == "--opt-level 3 --gpu-arch sm_100a --enable-tvm-ffi"

        monkeypatch.setattr(arch, "sm_capability", lambda device=None: (9, 0))
        assert arch.is_sm100() is False
        assert arch.is_sm103() is False

    def test_device_require_supported_cuda_device_accepts_sm103(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from invariant_kernel import device as dev_mod

        assert {100, 103} <= set(dev_mod.SUPPORTED_CUDA_SMS)
        monkeypatch.setattr(dev_mod, "_device_index", lambda device=None: 0)
        monkeypatch.setattr(dev_mod, "effective_cuda_sm", lambda index=0: 103)
        monkeypatch.setattr(dev_mod.torch.cuda, "get_device_name", lambda index=0: "NVIDIA GB300")
        info = dev_mod.require_supported_cuda_device()
        assert info["sm"] == 103

        monkeypatch.setattr(dev_mod, "effective_cuda_sm", lambda index=0: 90)
        with pytest.raises(RuntimeError, match="sm_100 or sm_103"):
            dev_mod.require_supported_cuda_device()

    def test_aot_cache_isolates_sm100_and_sm103_and_respects_explicit_arch(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from invariant_kernel.kernels.common import cute_aot_cache as aot

        monkeypatch.setattr(aot, "cute_arch_tag", lambda device=None: "sm_103a")
        d100 = aot._compute_key_digest(
            key_parts=("k",), source_files=(), compile_options="", cuda_arch="sm_100a", enable_tvm_ffi=False
        )
        d103 = aot._compute_key_digest(
            key_parts=("k",), source_files=(), compile_options="", cuda_arch="sm_103a", enable_tvm_ffi=False
        )
        assert d100 != d103

        seen: list[str] = []
        orig_digest = aot._compute_key_digest

        def _spy_digest(**kwargs: Any) -> str:
            seen.append(str(kwargs["cuda_arch"]))
            return orig_digest(**kwargs)

        monkeypatch.setattr(aot, "_compute_key_digest", _spy_digest)
        aot.load_or_compile_cute_aot(
            key_parts=("explicit_test",),
            cuda_arch="sm_100a",
            cache_dir=tmp_path,
            build_fn=lambda: object(),
        )
        aot.load_or_compile_cute_aot(
            key_parts=("default_test",),
            cache_dir=tmp_path,
            build_fn=lambda: object(),
        )
        assert seen == ["sm_100a", "sm_103a"]

    def test_try_load_deep_gemm_distinguishes_missing_vs_version_mismatch(self) -> None:
        from invariant_kernel.kernels.common.linear.sm100_core import try_load_deep_gemm

        def _missing_import() -> Any:
            raise ImportError("No module named 'deep_gemm'")

        def _missing_wrapped() -> Any:
            try:
                raise ImportError("No module named 'deep_gemm'")
            except ImportError as exc:
                raise RuntimeError("requires DeepGEMM 2.6.1") from exc

        def _version_mismatch() -> Any:
            raise RuntimeError("requires DeepGEMM 2.6.1; found '2.5.0'")

        assert try_load_deep_gemm(_missing_import) is None
        assert try_load_deep_gemm(_missing_wrapped) is None
        with pytest.raises(RuntimeError, match="found '2.5.0'"):
            try_load_deep_gemm(_version_mismatch)

    def test_pin_local_rank_ib_hca_gb300_2to1_and_partial_host_guard(self, tmp_path: Path) -> None:
        from tools._common import pin_local_rank_ib_hca

        ib_root = tmp_path / "infiniband"
        for i in range(8):
            p = ib_root / f"mlx5_{i}" / "ports" / "1"
            p.mkdir(parents=True)
            (p / "state").write_text("4: ACTIVE\n")
            (p / "link_layer").write_text("InfiniBand\n")

        # Full 4-GPU GB300 host with 8 HCAs -> 2 HCAs per local rank
        env_gb300: dict[str, str] = {}
        chosen = pin_local_rank_ib_hca(
            env_gb300,
            local_rank=2,
            local_world_size=4,
            nnodes=4,
            ep_size=2,
            ib_root=ib_root,
            total_physical_gpus=4,
        )
        assert chosen == "mlx5_4,mlx5_5"
        assert env_gb300["NCCL_IB_HCA"] == "mlx5_4,mlx5_5"

        # Partial slice (4 GPUs on an 8-GPU B200 host) must NOT over-allocate neighbor HCAs
        env_partial: dict[str, str] = {}
        chosen_partial = pin_local_rank_ib_hca(
            env_partial,
            local_rank=0,
            local_world_size=4,
            nnodes=2,
            ep_size=2,
            ib_root=ib_root,
            total_physical_gpus=8,
        )
        assert chosen_partial is None
        assert "NCCL_IB_HCA" not in env_partial

    def test_fp8_deep_gemm_loader_allows_verified_versions_and_rejects_unknown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import types

        from invariant_kernel.kernels.common.linear import deep_gemm_loader as dgl

        # Direct import matching 2.6.1 and 2.8.1 succeeds; unverified 2.9.0 raises.
        for ver in ("2.6.1", "2.8.1"):
            fake = types.SimpleNamespace(__version__=ver)
            monkeypatch.setattr(dgl.importlib, "import_module", lambda name, m=fake: m)
            assert dgl.load_deep_gemm(required_version=("2.6.1", "2.8.1"), allow_vllm_vendored=True) is fake

        fake_bad = types.SimpleNamespace(__version__="2.9.0")
        monkeypatch.setattr(dgl.importlib, "import_module", lambda name, m=fake_bad: m)
        with pytest.raises(RuntimeError, match="2.6.1 or 2.8.1.*2.9.0"):
            dgl.load_deep_gemm(required_version=("2.6.1", "2.8.1"), allow_vllm_vendored=True)

        # Default BF16 contract stays strictly pinned to 2.6.1.
        fake_281 = types.SimpleNamespace(__version__="2.8.1")
        monkeypatch.setattr(dgl.importlib, "import_module", lambda name, m=fake_281: m)
        with pytest.raises(RuntimeError, match="requires DeepGEMM 2.6.1"):
            dgl.load_deep_gemm()

        # Vendored vllm.third_party.deep_gemm fallback works when allow_vllm_vendored=True.
        def _vendored_only(name: str) -> Any:
            if name == "deep_gemm":
                raise ImportError("no standalone deep_gemm")
            if name == "vllm.third_party.deep_gemm":
                return fake_281
            raise ImportError(name)

        monkeypatch.setattr(dgl.importlib, "import_module", _vendored_only)
        assert dgl.load_deep_gemm(required_version=("2.6.1", "2.8.1"), allow_vllm_vendored=True) is fake_281

    def test_run_deepgemm_nt_into_bypasses_deepgemm_on_sm103_only(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import types
        import torch

        from invariant_kernel.kernels.common.linear import sm100_core

        calls: list[str] = []
        fake_dg = types.SimpleNamespace(
            bf16_gemm_nt=lambda *a, **kw: calls.append("deepgemm_bf16"),
        )
        monkeypatch.setattr(sm100_core, "try_load_deep_gemm", lambda fn: fake_dg)
        monkeypatch.setattr(
            sm100_core,
            "_run_deepgemm_fallback_into",
            lambda *a, **kw: calls.append("quack_fallback"),
        )

        x = torch.zeros((4, 16), dtype=torch.bfloat16)
        w = torch.zeros((16, 16), dtype=torch.bfloat16)
        out = torch.zeros((4, 16), dtype=torch.bfloat16)

        monkeypatch.setattr(sm100_core, "is_sm103", lambda device=None: True)
        sm100_core.run_deepgemm_nt_into(x, w, out, load_deep_gemm_fn=lambda: fake_dg)
        assert calls == ["quack_fallback"]

        # _get_runner("dg_nk") must also respect SM103 routing via run_deepgemm_nt_into.
        calls.clear()
        sm100_core._get_runner("dg_nk", lambda: fake_dg)(x, w, out)
        assert calls == ["quack_fallback"]

        # On B200 (SM100), DeepGEMM BF16 path stays strictly fail-closed.
        calls.clear()
        monkeypatch.setattr(sm100_core, "is_sm103", lambda device=None: False)
        sm100_core.run_deepgemm_nt_into(x, w, out, load_deep_gemm_fn=lambda: fake_dg)
        assert calls == ["deepgemm_bf16"]

        def _missing_dg() -> Any:
            raise ImportError("no deep_gemm on B200")

        with pytest.raises(ImportError, match="no deep_gemm on B200"):
            sm100_core.run_deepgemm_nt_into(x, w, out, load_deep_gemm_fn=_missing_dg)

    def test_qwen38_moe_complete_resolves_all_dispatched_specs_including_large_m(self) -> None:
        from invariant_kernel.kernels.common.linear import sm100_core
        from invariant_kernel.kernels.qwen38 import linear_sm100, moe_complete

        known_specs = (
            set(sm100_core._LEAN_SPECS)
            | set(sm100_core._QUACK_SPECS)
            | set(linear_sm100._QWEN38_CUSTOM_LEAN_SPECS)
            | set(linear_sm100._QWEN38_CUSTOM_QUACK_SPECS)
            | {"deep_gemm", "deep_gemm_mnk"}
        )
        missing: list[str] = []
        for shape, table in linear_sm100.QWEN4_FAMILY_MOE_SHARED_SM100_DISPATCH.items():
            for _m_bound, spec in table:
                if spec not in known_specs:
                    missing.append(f"{shape}:{spec}")
        assert not missing, f"Unresolved specs in QWEN4_FAMILY_MOE_SHARED_SM100_DISPATCH: {missing}"

        # Ensure moe_complete.qwen38_moe_linear calls run_qwen38_sm100_spec_into (not base run_sm100_spec_into).
        src = (SRC_ROOT / "kernels" / "qwen38" / "moe_complete.py").read_text(encoding="utf-8")
        assert "run_qwen38_sm100_spec_into(" in src
        assert moe_complete.run_qwen38_sm100_spec_into is linear_sm100.run_qwen38_sm100_spec_into
        assert moe_complete.run_deepgemm_nt_into is sm100_core.run_deepgemm_nt_into

    def test_sm103_qk_gate_and_vllm_workspace_warmup_contracts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import types

        from invariant_kernel.integrations.vllm.qwen3_8 import moe_complete as vllm_moe
        from invariant_kernel.kernels.common import arch
        from invariant_kernel.kernels.common.fp8 import quant as fp8_quant
        from invariant_kernel.kernels.common.linear import sm100_core

        # 1) AST/source + PTX classifier contract: SM103 probes active Triton PTX lowering
        #    (f32x2 vs scalar vs fail-closed Triton) while keeping B200 SM100 untouched.
        from invariant_kernel.kernels.qwen38.qsa import qk_gate_sm100

        qsa_src = (SRC_ROOT / "kernels" / "qwen38" / "qsa" / "contiguous.py").read_text(encoding="utf-8")
        assert "resolve_sm103_qk_gate_inv_rms_mode" in qsa_src
        qk_sm100_src = (SRC_ROOT / "kernels" / "qwen38" / "qsa" / "qk_gate_sm100.py").read_text(encoding="utf-8")
        assert "_exact_inv_rms_256_warp_sm103" in qk_sm100_src
        assert "qwen38_qsa_qk_gate_sm103_f32x2_v1" in qk_sm100_src
        assert "qwen38_qsa_qk_gate_sm100_v2" in qk_sm100_src
        assert qk_gate_sm100._classify_triton_inv_rms_ptx(
            "mul.f32x2; fma.rn.f32x2; add.f32x2; div.full.f32; rsqrt.approx.ftz.f32"
        ) == "f32x2"
        assert qk_gate_sm100._classify_triton_inv_rms_ptx(
            "mul.rn.f32; fma.rn.f32; div.full.f32; rsqrt.approx.ftz.f32"
        ) == "scalar"
        assert qk_gate_sm100._classify_triton_inv_rms_ptx("unknown.op") == "triton"

        # 1b) Vendored DeepGEMM fast cache hit in fp8/linear._get_fp8_deepgemm_ops().
        import sys
        from invariant_kernel.kernels.common.fp8 import linear as fp8_linear

        load_count = 0
        fake_vendored = types.SimpleNamespace(
            __name__="vllm.third_party.deep_gemm",
            fp8_gemm_nt=lambda *a, **kw: None,
            get_pdl=None,
            set_pdl=None,
        )

        def _fake_loader() -> Any:
            nonlocal load_count
            load_count += 1
            return fake_vendored

        monkeypatch.setitem(sys.modules, "vllm.third_party.deep_gemm", fake_vendored)
        monkeypatch.setattr(fp8_linear, "_load_fp8_deep_gemm", _fake_loader)
        monkeypatch.setattr(fp8_linear, "_CACHED_DG_MOD", None)
        monkeypatch.setattr(fp8_linear, "_CACHED_DG_MOD_NAME", "")
        monkeypatch.setattr(fp8_linear, "_CACHED_DG_OPS", None)
        fp8_linear._get_fp8_deepgemm_ops()
        fp8_linear._get_fp8_deepgemm_ops()
        assert load_count == 1, "Vendored DeepGEMM must hit _CACHED_DG_OPS without re-loading"

        # 1c) _is_16b_aligned_row_major rejects stride(0)==0 broadcast views while allowing aligned slices.
        import torch

        base = torch.empty((16, 32), dtype=torch.bfloat16)
        assert sm100_core._is_16b_aligned_row_major(base[:, 8:24])
        assert not sm100_core._is_16b_aligned_row_major(base[:1, :16].expand(8, 16))

        # 1d) precompile_kernels.py bypasses DeepGEMM BF16 on SM103 and warms M=1088 for FP8.
        precompile_src = (REPO_ROOT / "tools" / "precompile_kernels.py").read_text(encoding="utf-8")
        assert "_select_deep_gemm_fallback_spec" in precompile_src
        assert "fp8_warm_ms = (64, 384, 1088) if is_sm103(device) else (64, 384)" in precompile_src

        # 2) FP8 loader stays strictly pinned to 2.6.1 on B200 (SM100) and allows 2.6.1/2.8.1 on SM103 only.
        assert fp8_quant._FP8_SM100_DEEP_GEMM_VERSION == "2.6.1"
        assert fp8_quant._FP8_SM103_DEEP_GEMM_VERSIONS == ("2.6.1", "2.8.1")
        sm100_tag, sm103_tag = object(), object()
        monkeypatch.setattr(fp8_quant, "_load_fp8_deep_gemm_sm100", lambda: sm100_tag)
        monkeypatch.setattr(fp8_quant, "_load_fp8_deep_gemm_sm103", lambda: sm103_tag)
        monkeypatch.setattr(arch, "is_sm103", lambda device=None: False)
        assert fp8_quant._load_fp8_deep_gemm() is sm100_tag
        monkeypatch.setattr(arch, "is_sm103", lambda device=None: True)
        assert fp8_quant._load_fp8_deep_gemm() is sm103_tag

        # 3) On SM103, _prepare_native_workspace warms DeepGEMM via fp8_gemm_nt instead of bf16_gemm_nt.
        calls: list[str] = []
        fake_dg = types.SimpleNamespace(
            fp8_gemm_nt=lambda *a, **kw: calls.append("fp8_gemm_nt"),
            bf16_gemm_nt=lambda *a, **kw: calls.append("bf16_gemm_nt"),
        )
        vllm_moe._PREPARED_DEVICES.clear()
        monkeypatch.setattr(vllm_moe.torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(arch, "is_sm103", lambda device=None: True)
        monkeypatch.setattr(sm100_core, "try_load_deep_gemm", lambda fn: fake_dg)
        monkeypatch.setattr(fp8_quant, "fp8_quantize_act_1x128", lambda x, **kw: (x, x))
        monkeypatch.setattr(fp8_quant, "fp8_quantize_weight_128x128", lambda w, **kw: (w, w))
        vllm_moe._prepare_native_workspace("cpu")
        assert calls == ["fp8_gemm_nt"]
        vllm_moe._PREPARED_DEVICES.clear()

    def test_sm103_all_five_models_routing_and_tuning_contracts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import importlib.util

        from invariant_kernel.kernels.common import arch
        from invariant_kernel.kernels.gemma4 import linear as g4_linear

        # 1) Gemma 4 deepgemm_status checks quack on SM103 while keeping B200 fail-closed on DeepGEMM 2.6.1.
        monkeypatch.setattr(arch, "is_sm103", lambda device=None: True)
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "quack" else None)
        st = g4_linear.gemma4_26b_a4b_deepgemm_status()
        assert st["available"] is True and st["version"] == "sm103-quack"
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
        st_missing = g4_linear.gemma4_26b_a4b_deepgemm_status()
        assert st_missing["available"] is False and "quack" in str(st_missing["error"])
        monkeypatch.setattr(arch, "is_sm103", lambda device=None: False)
        monkeypatch.setattr(g4_linear, "_load_deep_gemm", lambda: (_ for _ in ()).throw(RuntimeError("b200 strict")))
        st_b200 = g4_linear.gemma4_26b_a4b_deepgemm_status()
        assert st_b200["available"] is False and "b200 strict" in str(st_b200["error"])

        # 2) GLM-5 transformers & vLLM BF16 paths route via run_deepgemm_nt_into on SM103, keeping B200 intact.
        glm5_tf_src = (
            SRC_ROOT / "integrations" / "transformers" / "glm5" / "modeling.py"
        ).read_text(encoding="utf-8")
        assert "if is_sm103(dev):" in glm5_tf_src and "run_deepgemm_nt_into(" in glm5_tf_src
        glm5_vllm_src = (
            SRC_ROOT / "integrations" / "vllm" / "glm5" / "operators.py"
        ).read_text(encoding="utf-8")
        assert glm5_vllm_src.count("if is_sm103(x_2d.device):") >= 2
        assert "run_deepgemm_nt_into(" in glm5_vllm_src

        # 3) Shared FA4 producer defines SM103 tuning keys for D=256 (Qwen3.5) and D=512 (Gemma 4) with ex2_emu_freq=0.
        fa4_src = (SRC_ROOT / "kernels" / "common" / "fa4" / "producer.py").read_text(encoding="utf-8")
        for key in (
            "(True, False, 256, True)",
            "(True, True, 256, True)",
            "(True, False, 512, True)",
            "(True, True, 512, True)",
        ):
            assert key in fa4_src, f"Missing SM103 FA4 _TUNING_CONFIG key {key}"

        # 4) precompile_kernels.py has no hardcoded grid_ctas=148 and warms SM103 FP8 M=1088 for GLM-5.
        precompile_src = (REPO_ROOT / "tools" / "precompile_kernels.py").read_text(encoding="utf-8")
        assert "grid_ctas=148" not in precompile_src
        assert "fp8_probe_ms = (64, 512, 1088) if sm103_dev else (64, 512)" in precompile_src
        assert "_sm103_deep_gemm_fallback_probe_ms" in precompile_src

        # 5) Gemma 4 SWA backward_cute resolves arch from sm_capability (not hardcoded arch=100).
        swa_bwd_src = (SRC_ROOT / "kernels" / "gemma4" / "swa" / "backward_cute.py").read_text(encoding="utf-8")
        assert "arch=100," not in swa_bwd_src and "sm_capability(" in swa_bwd_src

        # 6) Shared SM103 4-elem Triton tl.sum PTX classifier + fail-closed contract.
        assert arch._classify_triton_4elem_sum_ptx("add.f32x2 %rd1, %rd2, %rd3; shfl.sync.bfly.b32") == "f32x2"
        assert arch._classify_triton_4elem_sum_ptx("add.rn.f32x2 %rd1, %rd2, %rd3; shfl.sync.bfly.b32") == "f32x2"
        assert arch._classify_triton_4elem_sum_ptx("add.f32 %r1, %r2, %r3; shfl.sync.bfly.b32") == "scalar"
        assert arch._classify_triton_4elem_sum_ptx("unknown.op") == "triton"
        monkeypatch.setattr(arch, "is_sm103", lambda device=None: False)
        assert arch.resolve_sm103_triton_4elem_sum_mode() == "scalar"

        # 7) qwen38_deep_gemm_runtime_info returns 4-key QuACK provenance on SM103, fail-closed on B200.
        import types
        from invariant_kernel.kernels.qwen38 import linear as q38_linear

        fake_quack = types.SimpleNamespace(__name__="quack", __file__="/fake/quack.py", __version__="0.6.5")
        monkeypatch.setattr(q38_linear, "is_sm103", lambda device=None: True)
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "quack" else None)
        monkeypatch.setattr(importlib, "import_module", lambda name: fake_quack)
        info = q38_linear.qwen38_deep_gemm_runtime_info()
        assert set(info.keys()) == {"module", "module_path", "version", "extension_path"}
        assert info["module"] == "quack"

        # 8) FP8 MoE alignment selects 256 on SM103 large-M while keeping B200 pinned at 128.
        from invariant_kernel.kernels.common.fp8 import moe as fp8_moe

        monkeypatch.setattr(fp8_moe, "is_sm103", lambda device=None: False)
        assert fp8_moe._select_fp8_moe_alignment(262144, 128) == 128
        monkeypatch.setattr(fp8_moe, "is_sm103", lambda device=None: True)
        assert fp8_moe._select_fp8_moe_alignment(262144, 128) == 256
        assert fp8_moe._select_fp8_moe_alignment(8192, 128) == 64

        # 9) SM103 BF16 fallback specs are all valid registered Lean/QuACK specs.
        from invariant_kernel.kernels.common.linear import sm100_core

        for n in (64, 128, 576, 2048, 6144, 12288, 154880):
            for m in sm100_core._sm103_deep_gemm_fallback_probe_ms(n):
                sp = sm100_core._select_deep_gemm_fallback_spec(m, n)
                assert sp in sm100_core._LEAN_SPECS or sp in sm100_core._QUACK_SPECS, (m, n, sp)
