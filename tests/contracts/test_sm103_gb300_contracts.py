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
