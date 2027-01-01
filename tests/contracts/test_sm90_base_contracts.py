# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure-CPU AST and unit guardrails for Hopper SM90 (H20/H100) base support."""

from __future__ import annotations

import ast
from pathlib import Path
import re

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "invariant_kernel"

_SM90_SUPPORTED_MODELS = frozenset(
    {"qwen35", "gemma4", "qwen38", "qwen4_35b", "glm5", "inkling2", "deepseek_v41"}
)
_BLACKWELL_ONLY_TOKENS = (
    "tcgen05",
    "sm_100a",
    "sm_103a",
    "gl.nvidia.blackwell",
    "tmem_alloc",
    "tcgen05_mma",
)


def _iter_sm90_modules() -> list[Path]:
    return sorted(
        p
        for p in SRC_ROOT.rglob("*.py")
        if re.search(r"(?:^|_)sm90(?:_|\.py$)", p.name)
    )


@pytest.mark.contract
class TestSm90BaseContracts:
    def test_sm90_profile_discovery_exclusivity_and_mig_safe_sku(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from invariant_kernel.kernels.common import arch, cute_aot_cache as aot
        from invariant_kernel.kernels.common.arch_profiles import sm90 as sm90_profile

        profiles = arch.discover_arch_profiles(refresh=True)
        assert 90 in profiles
        p90 = profiles[90]
        assert p90.capability == (9, 0)
        assert p90.arch_tag == "sm_90a"
        assert p90.fallback_sm is None
        assert p90.family == "hopper"
        assert p90.supports_fp8_ue8m0 is False
        assert p90.supports_fp8_backward is False
        assert p90.supports_256b_ldst is False
        assert sm90_profile.PROFILE is p90
        assert arch.fallback_chain(90) == (90,)
        assert 90 in arch.registered_sms()

        arch.reset_active_arch()
        monkeypatch.setattr(arch, "sm_capability", lambda _d=None: (9, 0))
        assert arch.is_sm90() is True
        assert arch.is_supported_sm() is True
        assert arch.is_sm100() is False
        assert arch.is_sm103() is False
        assert arch.supports_fp8_ue8m0() is False
        assert arch.supports_fp8_backward() is False
        assert arch.supports_256b_ldst() is False
        assert arch.cute_arch_tag() == "sm_90a"
        assert arch.cute_compile_options() == "--opt-level 3 --gpu-arch sm_90a --enable-tvm-ffi"

        # Verify MIG-safe Hopper SKU classifier sunk into core_sm90.py via AST (0-torch).
        core_path = SRC_ROOT / "kernels" / "common" / "linear" / "core_sm90.py"
        core_tree = ast.parse(core_path.read_text(encoding="utf-8"), filename=str(core_path))
        sku_fn_node = next(
            n for n in core_tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_resolve_sm90_sku"
        )
        sku_mod = ast.Module(
            body=[
                ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations", asname=None)], level=0),
                sku_fn_node,
            ],
            type_ignores=[],
        )
        ast.fix_missing_locations(sku_mod)
        sku_ns: dict[str, object] = {}
        exec(compile(sku_mod, str(core_path), "exec"), sku_ns)
        resolve_sku = sku_ns["_resolve_sm90_sku"]
        assert callable(resolve_sku)
        for name, sms, expected in (
            ("NVIDIA H20", 78, "h20"),
            ("NVIDIA H20-3e", 78, "h20"),
            ("NVIDIA H100 80GB HBM3", 132, "h100"),
            ("NVIDIA H100 PCIe", 114, "h100"),
            ("NVIDIA H200", 132, "h100"),
            ("NVIDIA H800", 132, "h800"),
            ("NVIDIA H100 80GB HBM3 MIG 3g.40gb", 42, "sm90"),
            ("NVIDIA H20 MIG 1g.12gb", 0, "sm90"),
        ):
            assert resolve_sku(name.lower(), sms) == expected

        d90 = aot._compute_key_digest(
            key_parts=("k",), source_files=(), compile_options="", cuda_arch="sm_90a", enable_tvm_ffi=False
        )
        d100 = aot._compute_key_digest(
            key_parts=("k",), source_files=(), compile_options="", cuda_arch="sm_100a", enable_tvm_ffi=False
        )
        d103 = aot._compute_key_digest(
            key_parts=("k",), source_files=(), compile_options="", cuda_arch="sm_103a", enable_tvm_ffi=False
        )
        assert len({d90, d100, d103}) == 3

    def test_sm90_model_support_matrix_and_common_backend_resolution(self) -> None:
        from invariant_kernel import support
        from invariant_kernel.kernels.common import arch_dispatch

        assert set(support.MODEL_SUPPORT_MATRIX) == _SM90_SUPPORTED_MODELS
        for model in sorted(_SM90_SUPPORTED_MODELS):
            rep90 = support.check_support(model, sm=90)
            assert rep90.supported is True, f"{model} must be supported on SM90: {rep90}"
            assert rep90.supported_sms == (90, 100, 103)
            assert support.check_support(model, sm=100).supported is True
            assert support.check_support(model, sm=103).supported is True
            rep80 = support.check_support(model, sm=80)
            assert rep80.supported is False, f"{model} must fail closed on unregistered SM80"

        for pkg, op in (
            ("invariant_kernel.kernels.common.linear", "core"),
            ("invariant_kernel.kernels.common.logprob", "selected"),
            ("invariant_kernel.kernels.common.moe", "routing"),
            ("invariant_kernel.kernels.common.moe", "swiglu"),
            ("invariant_kernel.kernels.common.fp8", "moe"),
            ("invariant_kernel.kernels.common.fp8", "linear"),
            ("invariant_kernel.kernels.qwen35", "attention"),
            ("invariant_kernel.kernels.gemma4", "attention"),
            ("invariant_kernel.kernels.qwen38.qsa.backward", "qsa_d256_backward"),
        ):
            sms = arch_dispatch.probe_backend_sms(pkg, op)
            assert 90 in sms, f"Missing SM90 backend for {pkg}.{op}: {sms}"

    def test_sm90_bf16_linear_runtime_dispatch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from invariant_kernel.kernels.common import arch
        from invariant_kernel.kernels.common.linear import sm100_core

        monkeypatch.setattr(arch, "sm_capability", lambda _d=None: (9, 0))
        info90 = sm100_core.require_bf16_linear_runtime(
            "demo",
            lambda: (_ for _ in ()).throw(AssertionError("DeepGEMM must not be loaded for BF16 on SM90")),
        )
        assert info90["module"] == "invariant_kernel.kernels.common.linear.core_sm90"

    def test_sm90_bf16_linear_tile_selector_fixes_block_k_64_for_0ulp_parity(self) -> None:
        core_path = SRC_ROOT / "kernels" / "common" / "linear" / "core_sm90.py"
        tree = ast.parse(core_path.read_text(encoding="utf-8"), filename=str(core_path))
        fn_node = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "select_sm90_bf16_linear_tile"
        )
        future_node = ast.ImportFrom(
            module="__future__", names=[ast.alias(name="annotations", asname=None)], level=0
        )
        mod = ast.Module(body=[future_node, fn_node], type_ignores=[])
        ast.fix_missing_locations(mod)
        for prof, sms in (("h20", 78), ("h100", 132), ("h800", 132), ("sm90", 42), ("sm90", 0)):
            ns: dict[str, object] = {
                "hopper_sku": lambda _d=None, p=prof: p,
                "_arch_sm_count": lambda _d=None, s=sms: s,
            }
            exec(compile(mod, str(core_path), "exec"), ns)
            selector = ns["select_sm90_bf16_linear_tile"]
            assert callable(selector)
            for n in (0, 12, 64, 128, 320, 768, 2048, 2560, 6144, 8192, 248320):
                for m in (0, 1, 16, 32, 64, 128, 256, 2048, 8192):
                    cfg = selector(m, n, 2560, None)
                    bm, bn, bk, gm, nw, ns_stages = cfg
                    assert bk == 64, (
                        f"BLOCK_K must stay fixed at 64 for 0-ULP batch invariance, "
                        f"got {cfg} for prof={prof}, sms={sms}, m={m}, n={n}"
                    )
                    assert bm >= 64 and bn >= 64 and gm >= 1 and nw in (4, 8) and ns_stages >= 2

        # Verify H20 wave-efficiency selector differentiates large-M tile density from small-M.
        h20_ns: dict[str, object] = {
            "hopper_sku": lambda _d=None: "h20",
            "_arch_sm_count": lambda _d=None: 78,
        }
        exec(compile(mod, str(core_path), "exec"), h20_ns)
        h20_sel = h20_ns["select_sm90_bf16_linear_tile"]
        assert callable(h20_sel)
        assert h20_sel(1, 2560, 2560, None)[0] == 64
        assert h20_sel(4096, 6144, 2560, None)[:3] == (128, 256, 64)

    def test_sm90_modules_contain_zero_blackwell_only_isa(self) -> None:
        sm90_files = _iter_sm90_modules()
        assert len(sm90_files) >= 7, f"Expected >=7 SM90 modules, found {sm90_files}"

        # Pure-Triton kernels shared cleanly by SM90 L3 wrappers (zero QuACK/Blackwell ISA).
        _PURE_TRITON_ALLOWLIST = frozenset({"sm100_selected", "sm100_swiglu"})
        violations: list[str] = []
        for path in sm90_files:
            rel = path.relative_to(REPO_ROOT).as_posix()
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text, filename=rel)
            docstring_lines: set[int] = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if (
                        node.body
                        and isinstance(node.body[0], ast.Expr)
                        and isinstance(node.body[0].value, ast.Constant)
                        and isinstance(node.body[0].value.value, str)
                    ):
                        ds = node.body[0]
                        for ln in range(ds.lineno, (ds.end_lineno or ds.lineno) + 1):
                            docstring_lines.add(ln)
            for lineno, line in enumerate(text.splitlines(), 1):
                if lineno in docstring_lines:
                    continue
                code_part = line.split("#", 1)[0]
                for tok in _BLACKWELL_ONLY_TOKENS:
                    if tok in code_part:
                        violations.append(f"{rel}:{lineno}: Blackwell-only token {tok!r}")
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    mod_tail = node.module.rsplit(".", 1)[-1]
                    if (
                        "sm100" in node.module
                        and "arch" not in node.module
                        and mod_tail not in _PURE_TRITON_ALLOWLIST
                    ):
                        violations.append(f"{rel}:{node.lineno}: SM90 module imports {node.module}")
        assert not violations, "Blackwell-only leakage in SM90 modules:\n" + "\n".join(violations)

    def test_validation_guards_separate_sm100_only_from_supported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import torch

        from invariant_kernel.kernels.common import arch
        from invariant_kernel.ops import _validation

        if torch.cuda.is_available():
            fake = torch.empty((1,), device="cuda", dtype=torch.bfloat16)
        else:
            class _FakeCudaTensor(torch.Tensor):
                is_cuda = property(lambda _self: True)
                device = property(lambda _self: torch.device("cuda", 0))

            fake = torch.empty((1,), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
        monkeypatch.setattr(arch, "sm_capability", lambda _d=None: (9, 0))
        arch.reset_active_arch()

        _validation._require_supported_cuda(fake, "demo_op")
        with pytest.raises(arch.UnsupportedArchitectureError, match="SM100"):
            _validation._require_sm100_cuda(fake, "demo_sm100_only")

        monkeypatch.setattr(arch, "sm_capability", lambda _d=None: (8, 0))
        arch.reset_active_arch()
        with pytest.raises(arch.UnsupportedArchitectureError):
            _validation._require_supported_cuda(fake, "demo_op")

    def test_sm90_fp8_ssot_and_all7_moe_contracts(self) -> None:
        """Pure-CPU AST contracts locking SM90 FP8 UE8M0 SSoT, SiTU/swiglu_limit MoE, and L3 isolation."""
        quant_src = (SRC_ROOT / "kernels" / "common" / "fp8" / "quant.py").read_text(encoding="utf-8")
        assert "def resolve_fp8_ue8m0(" in quant_src
        assert "def resolve_fp8_backward(" in quant_src
        assert "use_ue8m0 = resolve_fp8_ue8m0(dev, use_ue8m0)" in quant_src

        fp8_moe_sm90_src = (SRC_ROOT / "kernels" / "common" / "fp8" / "moe_sm90.py").read_text(encoding="utf-8")
        assert "GATE_SOFTCAP: tl.constexpr" in fp8_moe_sm90_src
        assert "SWIGLU_LIMIT: tl.constexpr" in fp8_moe_sm90_src

        swiglu_sm90_src = (SRC_ROOT / "kernels" / "common" / "moe" / "swiglu_sm90.py").read_text(encoding="utf-8")
        assert "IS_SITU: tl.constexpr" in swiglu_sm90_src
        assert "SWIGLU_LIMIT: tl.constexpr" in swiglu_sm90_src

        fp8_moe_src = (SRC_ROOT / "kernels" / "common" / "fp8" / "moe.py").read_text(encoding="utf-8")
        assert "SM90 FP8 MoE currently supports only standard SwiGLU" not in fp8_moe_src
        assert "resolve_fp8_ue8m0(hidden.device, use_ue8m0)" in fp8_moe_src
        assert "resolve_fp8_backward(hidden.device, fp8_backward)" in fp8_moe_src
        assert "from ..sm90_ops" not in fp8_moe_src
        assert "from .moe_sm90" not in fp8_moe_src

        veomni_src = (SRC_ROOT / "integrations" / "veomni" / "_common.py").read_text(encoding="utf-8")
        assert 'additional[f"{fp8_config_prefix}_fp8_use_ue8m0"] = False' in veomni_src

        sparse_src = (SRC_ROOT / "kernels" / "deepseek_v41" / "sparse_mqa.py").read_text(encoding="utf-8")
        assert "if w_scale.dtype is torch.int32" in sparse_src

        ep_src = (SRC_ROOT / "kernels" / "common" / "moe" / "ep_all2all.py").read_text(encoding="utf-8")
        assert "if not fp8_use_ue8m0 and not is_sm90():" not in ep_src
