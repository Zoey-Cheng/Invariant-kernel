# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure-CPU AST and unit guardrails preventing SM103 (B300/GB300) regressions in base kernels."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "invariant_kernel"
# Files that legitimately define the SM100 profile / tag string itself.
_SM100_TAG_ALLOWLIST = frozenset({
    "src/invariant_kernel/kernels/common/arch.py",
    "src/invariant_kernel/kernels/common/arch_profiles/sm100.py",
})


def find_sm100_hardcodes_in_source(source: str, rel_path: str) -> list[str]:
    """Scan Python source for hardcoded ``sm_100a`` literals or ``(10, 0)`` capability compares."""
    tree = ast.parse(source, filename=rel_path)
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value == "sm_100a" or "--gpu-arch sm_100a" in node.value or "--gpu-arch=sm_100a" in node.value:
                hits.append(f"{rel_path}:{node.lineno}: hardcoded sm_100a")
        elif isinstance(node, ast.Compare):
            for side in (node.left, *node.comparators):
                if (
                    isinstance(side, ast.Tuple)
                    and len(side.elts) == 2
                    and all(isinstance(e, ast.Constant) for e in side.elts)
                    and (side.elts[0].value, side.elts[1].value) == (10, 0)
                ):
                    hits.append(f"{rel_path}:{node.lineno}: hardcoded (10, 0) capability compare")
    return hits


def find_sm100_hardcodes_in_paths(paths: tuple[Path, ...], *, rel_base: Path) -> list[str]:
    """Scan files or directories recursively for SM100-only hardcodes."""
    hits: list[str] = []
    for root in paths:
        py_files = [root] if root.is_file() else (sorted(root.rglob("*.py")) if root.is_dir() else [])
        for py in py_files:
            rel = py.relative_to(rel_base).as_posix()
            hits.extend(find_sm100_hardcodes_in_source(py.read_text(encoding="utf-8"), rel))
    return hits


def _is_sm103_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    fn = node.func
    return (isinstance(fn, ast.Name) and fn.id == "is_sm103") or (
        isinstance(fn, ast.Attribute) and fn.attr == "is_sm103"
    )


def _cond_is_sm103_true(test: ast.AST) -> bool:
    if _is_sm103_call(test):
        return True
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(_cond_is_sm103_true(v) for v in test.values)
    return False


def _cond_is_sm103_false(test: ast.AST) -> bool:
    return isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not) and _is_sm103_call(test.operand)


def _body_always_exits(stmts: list[ast.stmt]) -> bool:
    return any(isinstance(s, (ast.Return, ast.Raise)) for s in stmts)


def _expr_gets_bf16_gemm_nt(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Attribute) and expr.attr == "bf16_gemm_nt":
        return True
    if isinstance(expr, ast.Call):
        fn = expr.func
        if isinstance(fn, ast.Name) and "bf16_gemm_nt" in fn.id:
            return True
        if isinstance(fn, ast.Attribute) and "bf16_gemm_nt" in fn.attr:
            return True
    return False


def _is_bf16_gemm_nt_call(call: ast.Call, bound_names: set[str]) -> bool:
    fn = call.func
    if isinstance(fn, ast.Attribute) and fn.attr == "bf16_gemm_nt":
        return True
    if isinstance(fn, ast.Name) and fn.id in bound_names:
        return True
    if isinstance(fn, ast.Call) and _expr_gets_bf16_gemm_nt(fn):
        return True
    return False


def _collect_sm100_only_dispatcher_targets(tree: ast.Module) -> set[str]:
    """Return function names exclusively bound to SM100 inside an ``ArchDispatcher`` that overrides SM103."""
    candidates: set[str] = set()
    sm103_targets: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        is_disp = (isinstance(fn, ast.Name) and fn.id == "ArchDispatcher") or (
            isinstance(fn, ast.Attribute) and fn.attr == "ArchDispatcher"
        )
        if not is_disp:
            continue
        by_sm_node: ast.Dict | None = None
        for kw in node.keywords:
            if kw.arg == "by_sm" and isinstance(kw.value, ast.Dict):
                by_sm_node = kw.value
                break
        if by_sm_node is None and len(node.args) >= 2 and isinstance(node.args[1], ast.Dict):
            by_sm_node = node.args[1]
        if by_sm_node is None:
            continue
        entries: dict[int, ast.AST] = {}
        for k, v in zip(by_sm_node.keys, by_sm_node.values):
            if isinstance(k, ast.Constant) and isinstance(k.value, int):
                entries[int(k.value)] = v
        t100 = entries.get(100)
        t103 = entries.get(103)
        fallback_node = next((kw.value for kw in node.keywords if kw.arg == "fallback"), None)
        if isinstance(t100, ast.Name) and t103 is not None:
            if isinstance(fallback_node, ast.Name) and fallback_node.id == t100.id:
                continue
            if isinstance(t103, ast.Name):
                if t103.id == t100.id:
                    continue
                sm103_targets.add(t103.id)
            elif not (isinstance(t103, ast.Constant) and isinstance(t103.value, str) and ":" in t103.value):
                continue
            candidates.add(t100.id)

    candidates -= sm103_targets
    if not candidates:
        return set()
    directly_called: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in candidates:
                directly_called.add(node.func.id)
    return candidates - directly_called


def find_unguarded_bf16_gemm_nt_in_source(source: str, rel_path: str) -> list[str]:
    """Find calls to DeepGEMM ``bf16_gemm_nt`` not guarded away from SM103 via ``is_sm103`` or ``ArchDispatcher``."""
    tree = ast.parse(source, filename=rel_path)
    sm100_only_fns = _collect_sm100_only_dispatcher_targets(tree)
    hits: list[str] = []

    def _check_expr(expr: ast.AST | None, *, excluded: bool, bound_names: set[str]) -> None:
        if excluded or expr is None:
            return
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Call) and _is_bf16_gemm_nt_call(sub, bound_names):
                hits.append(f"{rel_path}:{sub.lineno}: unguarded bf16_gemm_nt call")

    def _scan_stmts(stmts: list[ast.stmt], *, sm103_excluded: bool, bound_names: set[str]) -> None:
        excluded = sm103_excluded
        for stmt in stmts:
            if isinstance(stmt, ast.Assign) and _expr_gets_bf16_gemm_nt(stmt.value):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        bound_names.add(tgt.id)
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None and _expr_gets_bf16_gemm_nt(stmt.value):
                if isinstance(stmt.target, ast.Name):
                    bound_names.add(stmt.target.id)

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_excluded = stmt.name in sm100_only_fns
                _scan_stmts(stmt.body, sm103_excluded=fn_excluded, bound_names=set(bound_names))
                continue
            if isinstance(stmt, ast.ClassDef):
                _scan_stmts(stmt.body, sm103_excluded=False, bound_names=set(bound_names))
                continue
            if isinstance(stmt, ast.If):
                _check_expr(stmt.test, excluded=excluded, bound_names=bound_names)
                if _cond_is_sm103_true(stmt.test):
                    _scan_stmts(stmt.body, sm103_excluded=False, bound_names=bound_names)
                    is_bare_sm103 = _is_sm103_call(stmt.test)
                    else_excl = is_bare_sm103 or excluded
                    _scan_stmts(stmt.orelse, sm103_excluded=else_excl, bound_names=bound_names)
                    if is_bare_sm103 and _body_always_exits(stmt.body):
                        excluded = True
                elif _cond_is_sm103_false(stmt.test):
                    _scan_stmts(stmt.body, sm103_excluded=True, bound_names=bound_names)
                    _scan_stmts(stmt.orelse, sm103_excluded=excluded, bound_names=bound_names)
                else:
                    _scan_stmts(stmt.body, sm103_excluded=excluded, bound_names=bound_names)
                    _scan_stmts(stmt.orelse, sm103_excluded=excluded, bound_names=bound_names)
                continue
            if isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    _check_expr(item.context_expr, excluded=excluded, bound_names=bound_names)
                _scan_stmts(stmt.body, sm103_excluded=excluded, bound_names=bound_names)
                continue
            if isinstance(stmt, (ast.For, ast.AsyncFor)):
                _check_expr(stmt.iter, excluded=excluded, bound_names=bound_names)
                _scan_stmts(stmt.body, sm103_excluded=excluded, bound_names=bound_names)
                _scan_stmts(stmt.orelse, sm103_excluded=excluded, bound_names=bound_names)
                continue
            if isinstance(stmt, ast.While):
                _check_expr(stmt.test, excluded=excluded, bound_names=bound_names)
                _scan_stmts(stmt.body, sm103_excluded=excluded, bound_names=bound_names)
                _scan_stmts(stmt.orelse, sm103_excluded=excluded, bound_names=bound_names)
                continue
            if isinstance(stmt, ast.Try):
                _scan_stmts(stmt.body, sm103_excluded=excluded, bound_names=bound_names)
                for h in stmt.handlers:
                    _scan_stmts(h.body, sm103_excluded=excluded, bound_names=bound_names)
                _scan_stmts(stmt.orelse, sm103_excluded=excluded, bound_names=bound_names)
                _scan_stmts(stmt.finalbody, sm103_excluded=excluded, bound_names=bound_names)
                continue

            _check_expr(stmt, excluded=excluded, bound_names=bound_names)

    _scan_stmts(tree.body, sm103_excluded=False, bound_names=set())
    return hits


def find_unguarded_bf16_gemm_nt_in_paths(paths: tuple[Path, ...], *, rel_base: Path) -> list[str]:
    """Scan files or directories recursively for unguarded ``bf16_gemm_nt`` calls."""
    hits: list[str] = []
    for root in paths:
        py_files = [root] if root.is_file() else (sorted(root.rglob("*.py")) if root.is_dir() else [])
        for py in py_files:
            rel = py.relative_to(rel_base).as_posix()
            hits.extend(find_unguarded_bf16_gemm_nt_in_source(py.read_text(encoding="utf-8"), rel))
    return hits


@pytest.mark.contract
class TestSm103BaseContracts:
    def test_no_sm100_only_hardcodes_across_src(self) -> None:
        # Negative controls prove AST scan catches all 3 regression patterns.
        assert find_sm100_hardcodes_in_source("ok = torch.cuda.get_device_capability(d) == (10, 0)\n", "neg.py")
        assert find_sm100_hardcodes_in_source('load_or_compile_cute_aot(cuda_arch="sm_100a")\n', "neg.py")
        assert find_sm100_hardcodes_in_source('OPTS = "--opt-level 3 --gpu-arch sm_100a"\n', "neg.py")

        hits = [
            h for h in find_sm100_hardcodes_in_paths((SRC_ROOT,), rel_base=REPO_ROOT)
            if h.split(":", 1)[0] not in _SM100_TAG_ALLOWLIST
        ]
        assert not hits, "SM103 regression: SM100-only hardcodes in src/:\n" + "\n".join(hits)

    def test_no_unguarded_bf16_gemm_nt_calls_across_src(self) -> None:
        # Negative controls: direct dg.bf16_gemm_nt and cached getter without is_sm103 must fail.
        assert find_unguarded_bf16_gemm_nt_in_source(
            "def f(x, w, o):\n    dg.bf16_gemm_nt(x, w, o, compiled_dims='nk')\n",
            "neg_direct.py",
        )
        assert find_unguarded_bf16_gemm_nt_in_source(
            "def f(x, w, o):\n    _get_bf16_gemm_nt()(x, w, o, compiled_dims='nk')\n",
            "neg_getter.py",
        )
        assert find_unguarded_bf16_gemm_nt_in_source(
            "def f(x, w, o):\n    fn = _get_bf16_gemm_nt()\n    fn(x, w, o)\n",
            "neg_alias.py",
        )
        assert find_unguarded_bf16_gemm_nt_in_source(
            "def f(x, w, o):\n    if True:\n        fn = _get_bf16_gemm_nt()\n    fn(x, w, o)\n",
            "neg_cross_block.py",
        )
        # Negative control: conjunction early-return can fall through on SM103 when left operand is False.
        assert find_unguarded_bf16_gemm_nt_in_source(
            "def f(x, w, o):\n    if x.is_cuda and is_sm103(x.device):\n        return run_deepgemm_nt_into(x, w, o)\n    dg.bf16_gemm_nt(x, w, o)\n",
            "neg_conjunction_early.py",
        )
        # Positive controls: explicit bare is_sm103 early-return, if/else, and ArchDispatcher guards pass.
        assert not find_unguarded_bf16_gemm_nt_in_source(
            "def f(x, w, o):\n    if is_sm103(x.device):\n        return run_deepgemm_nt_into(x, w, o)\n    dg.bf16_gemm_nt(x, w, o)\n",
            "pos_early.py",
        )
        assert not find_unguarded_bf16_gemm_nt_in_source(
            "def f(x, w, o):\n    if is_sm103(x.device):\n        run_deepgemm_nt_into(x, w, o)\n    else:\n        _get_bf16_gemm_nt()(x, w, o)\n",
            "pos_else.py",
        )
        assert not find_unguarded_bf16_gemm_nt_in_source(
            "def _b200(x, w, o):\n    dg.bf16_gemm_nt(x, w, o)\n"
            "def _sm103(x, w, o):\n    run_deepgemm_nt_into(x, w, o)\n"
            "DISP = ArchDispatcher('demo', by_sm={100: _b200, 103: _sm103})\n"
            "def f(x, w, o):\n    DISP.resolve(x.device)(x, w, o)\n",
            "pos_dispatcher.py",
        )
        # Negative controls for ArchDispatcher: missing SM103 override, fallback escape to SM100-only,
        # or direct call bypass must fail.
        assert find_unguarded_bf16_gemm_nt_in_source(
            "def _b200(x, w, o):\n    dg.bf16_gemm_nt(x, w, o)\n"
            "DISP = ArchDispatcher('demo', by_sm={100: _b200})\n",
            "neg_dispatcher_no_sm103.py",
        )
        assert find_unguarded_bf16_gemm_nt_in_source(
            "def _b200(x, w, o):\n    dg.bf16_gemm_nt(x, w, o)\n"
            "def _sm103(x, w, o):\n    run_deepgemm_nt_into(x, w, o)\n"
            "DISP = ArchDispatcher('demo', by_sm={100: _b200, 103: _sm103}, fallback=_b200)\n",
            "neg_dispatcher_fallback_escape.py",
        )
        assert find_unguarded_bf16_gemm_nt_in_source(
            "def _b200(x, w, o):\n    dg.bf16_gemm_nt(x, w, o)\n"
            "def _sm103(x, w, o):\n    run_deepgemm_nt_into(x, w, o)\n"
            "DISP = ArchDispatcher('demo', by_sm={100: _b200, 103: _sm103})\n"
            "def bypass(x, w, o):\n    _b200(x, w, o)\n",
            "neg_dispatcher_bypass.py",
        )

        hits = find_unguarded_bf16_gemm_nt_in_paths(
            (
                SRC_ROOT,
                REPO_ROOT / "tools" / "precompile_kernels.py",
                REPO_ROOT / "tools" / "kernel_benchmark",
                REPO_ROOT / "tests" / "_shared" / "refs.py",
                REPO_ROOT / "tests" / "contracts" / "test_plus1_eligibility_contracts.py",
            ),
            rel_base=REPO_ROOT,
        )
        assert not hits, (
            "SM103 regression: direct DeepGEMM bf16_gemm_nt calls missing is_sm103 guard:\n"
            + "\n".join(hits)
        )

    def test_arch_device_and_aot_cache_isolate_sm100_vs_sm103(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from invariant_kernel import device as dev_mod
        from invariant_kernel.kernels.common import arch, cute_aot_cache as aot

        arch.reset_active_arch()
        monkeypatch.setattr(arch, "sm_capability", lambda device=None: (10, 3))
        assert arch.is_sm100() and arch.is_sm103() and arch.cute_arch_tag() == "sm_103a"
        assert arch.cute_compile_options() == "--opt-level 3 --gpu-arch sm_103a --enable-tvm-ffi"

        monkeypatch.setattr(arch, "sm_capability", lambda device=None: (10, 0))
        assert arch.is_sm100() and not arch.is_sm103() and arch.cute_arch_tag() == "sm_100a"

        assert {100, 103} <= set(dev_mod.SUPPORTED_CUDA_SMS)
        monkeypatch.setattr(dev_mod, "_device_index", lambda device=None: 0)
        monkeypatch.setattr(dev_mod, "effective_cuda_sm", lambda index=0: 103)
        monkeypatch.setattr(dev_mod.torch.cuda, "get_device_name", lambda index=0: "NVIDIA GB300")
        assert dev_mod.require_supported_cuda_device()["sm"] == 103

        monkeypatch.setattr(aot, "cute_arch_tag", lambda device=None, **_kw: "sm_103a")
        d100 = aot._compute_key_digest(key_parts=("k",), source_files=(), compile_options="", cuda_arch="sm_100a", enable_tvm_ffi=False)
        d103 = aot._compute_key_digest(key_parts=("k",), source_files=(), compile_options="", cuda_arch="sm_103a", enable_tvm_ffi=False)
        assert d100 != d103

        seen: list[str] = []
        orig = aot._compute_key_digest
        monkeypatch.setattr(aot, "_compute_key_digest", lambda **kw: (seen.append(str(kw["cuda_arch"])), orig(**kw))[1])
        aot.load_or_compile_cute_aot(key_parts=("a",), cuda_arch="sm_100a", cache_dir=tmp_path, build_fn=object)
        aot.load_or_compile_cute_aot(key_parts=("b",), cache_dir=tmp_path, build_fn=object)
        assert seen == ["sm_100a", "sm_103a"]

    def test_fa4_producer_sm103_tuning_keys_present(self) -> None:
        fa4_path = SRC_ROOT / "kernels" / "common" / "fa4" / "producer.py"
        tree = ast.parse(fa4_path.read_text(encoding="utf-8"), filename=str(fa4_path))
        tuning_dict = next(
            (
                n.value
                for n in ast.walk(tree)
                if (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_TUNING_CONFIG" for t in n.targets) and isinstance(n.value, ast.Dict))
                or (isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id == "_TUNING_CONFIG" and isinstance(n.value, ast.Dict))
            ),
            None,
        )
        assert tuning_dict is not None
        keys = {ast.literal_eval(k) for k in tuning_dict.keys if k is not None}
        for exp in ((True, False, 256, True), (True, True, 256, True), (True, False, 512, True), (True, True, 512, True)):
            assert exp in keys

    def test_triton_4elem_sum_ptx_classifier(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from invariant_kernel.kernels.common import arch, triton_ptx_math

        assert triton_ptx_math._classify_triton_4elem_sum_ptx("add.f32x2 %rd1, %rd2, %rd3; shfl.sync.bfly.b32") == "f32x2"
        assert triton_ptx_math._classify_triton_4elem_sum_ptx("add.rn.f32x2 %rd1, %rd2, %rd3; shfl.sync.bfly.b32") == "f32x2"
        assert triton_ptx_math._classify_triton_4elem_sum_ptx("add.f32 %r1, %r2, %r3; shfl.sync.bfly.b32") == "scalar"
        assert triton_ptx_math._classify_triton_4elem_sum_ptx("unknown.op") == "triton"
        monkeypatch.setattr(arch, "is_sm103", lambda device=None: False)
        assert triton_ptx_math.resolve_sm103_triton_4elem_sum_mode() == "scalar"

    def test_pin_local_rank_ib_hca_gb300_4gpu_2to1_symmetry(self, tmp_path: Path) -> None:
        from tools._common import pin_local_rank_ib_hca

        ib_root = tmp_path / "infiniband"
        for i in range(8):
            p = ib_root / f"mlx5_{i}" / "ports" / "1"
            p.mkdir(parents=True)
            (p / "state").write_text("4: ACTIVE\n")
            (p / "link_layer").write_text("InfiniBand\n")

        for nnodes, ep_size in ((2, 8), (4, 8), (4, 4), (4, 2)):
            assigned: list[set[str]] = []
            for local_rank in range(4):
                hca = pin_local_rank_ib_hca(
                    {}, local_rank=local_rank, local_world_size=4,
                    nnodes=nnodes, ep_size=ep_size, ib_root=ib_root, total_physical_gpus=4,
                )
                assert hca is not None
                pair = set(hca.split(","))
                assert len(pair) == 2
                assigned.append(pair)
            assert len(set().union(*assigned)) == 8

    def test_fp8_moe_alignment_and_bf16_deep_gemm_fallback_specs(self) -> None:
        moe_path = SRC_ROOT / "kernels" / "common" / "fp8" / "moe.py"
        tree = ast.parse(moe_path.read_text(encoding="utf-8"), filename=str(moe_path))
        fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_select_fp8_moe_alignment")
        mod = ast.Module(body=[fn_node], type_ignores=[])
        ast.fix_missing_locations(mod)
        ns: dict[str, Any] = {"FP8_BLOCK_SIZE": 128}
        exec(compile(mod, str(moe_path), "exec"), ns)
        fn = ns["_select_fp8_moe_alignment"]

        # DeepGEMM 2.6.1 hits static_assert(kNumCols <= 512) at BLOCK_M=256; both SM100 and SM103 cap at 128.
        assert fn(num_route_slots=65536, num_local_experts=64) == 128
        assert fn(num_route_slots=4096, num_local_experts=64) == 64

        from invariant_kernel.kernels.common.linear import sm100_core

        for n in (64, 128, 1024, 2560, 6144, 8192, 12288):
            probes = sm100_core._sm103_deep_gemm_fallback_probe_ms(n)
            if n > 128:
                assert 768 in probes
            for m in probes:
                assert sm100_core.is_valid_spec_key(sm100_core._select_deep_gemm_fallback_spec(m, n))

        # Verify m=768 covers SM103 152-SM GLM-5/8192 LT_* fallback specs and runner cache is bounded.
        assert sm100_core._select_sm_aware_fallback_spec(768, 6144, sm_count=152).startswith("LT_256x256_")
        assert sm100_core._select_sm_aware_fallback_spec(768, 8192, sm_count=152).startswith("LT_256x128_")
        assert (sm100_core._get_sm103_fallback_runner.cache_info().maxsize or 0) > 0

        # Verify sm103_vit_fa4_config uses a small bounded cache (boolean regime, not raw max_seqlen ints).
        from invariant_kernel.kernels.common import vit_fa4

        assert 0 < (vit_fa4._build_sm103_vit_fa4_config.cache_info().maxsize or 0) <= 16

    def test_cute_aot_cache_exports_and_fp8_bwd_vendored_cache(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import sys
        from types import SimpleNamespace

        from invariant_kernel.kernels.common import cute_aot_cache as aot

        for sym in aot.__all__:
            assert hasattr(aot, sym), f"cute_aot_cache.__all__ lists undefined symbol {sym!r}"

        # Verify fp8/backward.py validates vendored DeepGEMM by module __name__ rather than hardcoded "deep_gemm".
        bwd_path = SRC_ROOT / "kernels" / "common" / "fp8" / "backward.py"
        tree = ast.parse(bwd_path.read_text(encoding="utf-8"), filename=str(bwd_path))
        fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_get_fp8_bwd_deepgemm_ops")
        mod_ast = ast.Module(body=[fn_node], type_ignores=[])
        ast.fix_missing_locations(mod_ast)

        vendored = SimpleNamespace(
            __name__="vllm.third_party.deep_gemm",
            fp8_gemm_nt="nt",
            fp8_gemm_nn="nn",
            fp8_gemm_tn="tn",
        )
        loads = 0

        def _fake_load() -> Any:
            nonlocal loads
            loads += 1
            return vendored

        ns: dict[str, Any] = {
            "sys": sys,
            "_CACHED_DG_MOD": None,
            "_CACHED_DG_BWD_OPS": None,
            "_load_fp8_deep_gemm": _fake_load,
        }
        exec(compile(mod_ast, str(bwd_path), "exec"), ns)
        monkeypatch.setitem(sys.modules, "vllm.third_party.deep_gemm", vendored)
        assert ns["_get_fp8_bwd_deepgemm_ops"]()[:3] == ("nt", "nn", "tn")
        assert ns["_get_fp8_bwd_deepgemm_ops"]()[:3] == ("nt", "nn", "tn")
        assert loads == 1, "vendored DeepGEMM cache missed on second call"

    def test_sm103_fp8_lean_threshold_pdl_and_ptx_classifiers(self) -> None:
        from types import SimpleNamespace

        # 1. fp8/linear.py: SM103 raises Lean FP8 max M to 1024 and disables DeepGEMM PDL toggling.
        lin_src = (SRC_ROOT / "kernels" / "common" / "fp8" / "linear.py").read_text(encoding="utf-8")
        lin_tree = ast.parse(lin_src, filename="fp8/linear.py")
        consts = {
            n.target.id: ast.literal_eval(n.value)
            for n in lin_tree.body
            if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.value is not None
            and n.target.id in ("_LEAN_FP8_GEMM_MAX_M", "_SM103_LEAN_FP8_GEMM_MAX_M", "_FP8_LINEAR_PDL_MAX_MACS")
        }
        assert consts["_LEAN_FP8_GEMM_MAX_M"] == 256
        assert consts["_SM103_LEAN_FP8_GEMM_MAX_M"] == 1024
        disp_node = next(n for n in lin_tree.body if isinstance(n, ast.FunctionDef) and n.name == "_dispatch_fp8_gemm")
        disp_ast = ast.Module(body=[disp_node], type_ignores=[])
        ast.fix_missing_locations(disp_ast)
        pdl_seen: list[bool] = []
        lean_seen: list[int] = []
        fake_t = SimpleNamespace(device="cuda:0")
        ns_lin: dict[str, Any] = {
            "_LEAN_FP8_GEMM_MAX_M": consts["_LEAN_FP8_GEMM_MAX_M"],
            "_SM103_LEAN_FP8_GEMM_MAX_M": consts["_SM103_LEAN_FP8_GEMM_MAX_M"],
            "_LEAN_FP8_GEMM_MAX_N": 16384,
            "_FP8_LINEAR_PDL_MAX_MACS": consts["_FP8_LINEAR_PDL_MAX_MACS"],
            "is_sm103": lambda _d: True,
            "_can_use_lean_fp8_gemm": lambda *a, **kw: True,
            "_run_lean_fp8_gemm": lambda _x, _xs, _w, _ws, _o, m, _n, _k: lean_seen.append(m),
            "_get_fp8_deepgemm_ops": lambda: ("dg", None, None),
            "_call_fp8_gemm_nt": lambda _fn, _g, _s, _x, _xs, _w, _ws, _o, pdl: pdl_seen.append(bool(pdl)),
        }
        exec(compile(disp_ast, "fp8/linear.py", "exec"), ns_lin)
        ns_lin["_dispatch_fp8_gemm"](fake_t, fake_t, fake_t, fake_t, fake_t, 512, 1024, 1024, x_aligned=False)
        ns_lin["_dispatch_fp8_gemm"](fake_t, fake_t, fake_t, fake_t, fake_t, 2048, 1024, 1024, x_aligned=False)
        assert lean_seen == [512] and pdl_seen == [False]
        ns_lin["is_sm103"] = lambda _d: False
        ns_lin["_dispatch_fp8_gemm"](fake_t, fake_t, fake_t, fake_t, fake_t, 512, 1024, 1024, x_aligned=False)
        assert pdl_seen == [False, True]

        # 2. inv_rms PTX classifier (pure-Python in triton_ptx_math) handles f32x2 / scalar / triton fallback.
        from invariant_kernel.kernels.common.triton_ptx_math import _classify_triton_inv_rms_ptx as clf

        assert clf("rsqrt.approx.ftz.f32; div.full.f32; mul.f32x2; fma.rn.f32x2; add.f32x2") == "f32x2"
        assert clf("rsqrt.approx.ftz.f32; fma.rn.f32") == "scalar"
        assert clf("rsqrt.approx.ftz.f32; div.full.f32; fma.rn.f32") == "triton"
        assert clf("rsqrt.approx.ftz.f32; mul.f32") == "triton"
        assert clf("unknown.op") == "triton"

        # 3. AOT tag isolation for SM103 pairwise_f32x2 variants across routing and GR backward.
        for rel, tag_sm103, tag_sm100 in (
            ("kernels/common/moe/sm100_routing.py", "sm100_moe_route_gemma4_128_k8_sm103_f32x2_v1", "sm100_moe_route_gemma4_128_k8_v1"),
            ("kernels/qwen38/gr/fused_ops.py", "qwen38_gr_rms_bwd_4cta_sm103_f32x2_v1", "qwen38_gr_rms_bwd_4cta_sm100_v2"),
            ("kernels/qwen38/gr/fused_ops.py", "qwen38_gr_inj_bwd_pdl_sm103_f32x2_v1", "qwen38_gr_inj_bwd_pdl_sm100_v2"),
            ("kernels/qwen38/qsa/qk_gate_sm100.py", "qwen38_qsa_qk_gate_sm103_f32x2_v1", "qwen38_qsa_qk_gate_sm100_v2"),
        ):
            txt = (SRC_ROOT / rel).read_text(encoding="utf-8")
            assert tag_sm103 in txt and tag_sm100 in txt, f"Missing SM103/SM100 AOT tag pair in {rel}"

    def test_qwen38_b200_dispatch_zero_drift_and_sm103_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from invariant_kernel.kernels.common import arch
        from invariant_kernel.kernels.common.linear import sm100_core as _core

        # Parse dispatch tables directly so this contract stays triton-free on CPU CI.
        lin_src = (SRC_ROOT / "kernels" / "qwen38" / "linear_sm100.py").read_text(encoding="utf-8")
        tree = ast.parse(lin_src, filename="qwen38/linear_sm100.py")
        b200_table_node = next(
            n.value
            for n in tree.body
            if isinstance(n, ast.AnnAssign)
            and isinstance(n.target, ast.Name)
            and n.target.id == "QWEN38_SM100_DISPATCH"
            and isinstance(n.value, ast.Dict)
        )
        ns_eval: dict[str, Any] = {"_INF": _core._INF}
        shape_3584_sched = next(
            eval(compile(ast.Expression(v), "linear_sm100.py", "eval"), ns_eval)
            for k, v in zip(b200_table_node.keys, b200_table_node.values)
            if k is not None and ast.literal_eval(k) == (3584, 2560)
        )
        assert (2048, "deep_gemm") in shape_3584_sched
        sm103_ovr_node = next(
            n.value
            for n in tree.body
            if isinstance(n, ast.AnnAssign)
            and isinstance(n.target, ast.Name)
            and n.target.id == "QWEN4_FAMILY_SM103_DISPATCH_OVERRIDES"
            and isinstance(n.value, ast.Dict)
        )
        ns_ovr: dict[str, Any] = {"QWEN38_SM100_DISPATCH": {(3584, 2560): shape_3584_sched}}
        sm103_3584_sched = next(
            eval(compile(ast.Expression(v), "linear_sm100.py", "eval"), ns_ovr)
            for k, v in zip(sm103_ovr_node.keys, sm103_ovr_node.values)
            if k is not None and ast.literal_eval(k) == (3584, 2560)
        )
        assert (2048, "Q_256x256_c21_clc_z16H_s6e2") in sm103_3584_sched

        disp = _core.Sm100LinearDispatcher(
            model_name="test_qwen38",
            dispatch_by_nk={(3584, 2560): shape_3584_sched},
            default_spec=_core.DEFAULT_SPEC,
            is_supported_layout=lambda _t, _n, _k: True,
            default_load_deep_gemm_fn=lambda: None,
            dispatch_by_sm={103: {(3584, 2560): sm103_3584_sched}},
        )
        monkeypatch.setattr(arch, "sm_capability", lambda _d=None: (10, 0))
        assert disp.select_spec(3584, 2560, 2048, device="cuda:0") == "deep_gemm"
        monkeypatch.setattr(arch, "sm_capability", lambda _d=None: (10, 3))
        assert disp.select_spec(3584, 2560, 2048, device="cuda:0") == "Q_256x256_c21_clc_z16H_s6e2"
        monkeypatch.setattr(arch, "sm_capability", lambda _d=None: (8, 0))
        with pytest.raises(arch.UnsupportedArchitectureError):
            disp.select_spec(3584, 2560, 2048, device="cuda:0")

    def test_portable_cpu_offload_isa_cache_and_sm103_guards(self) -> None:
        # 1. fsdp2_cpu_offload_opt.py loads unified standalone csrc/cpu_offload.c (packaged in pyproject.toml)
        #    with collision-safe unique temp filenames and clean #if IK_HAS_AVX512 isolation for ARM64/portable.
        offload_src = (SRC_ROOT / "integrations" / "veomni" / "fsdp2_cpu_offload_opt.py").read_text(encoding="utf-8")
        assert "platform.machine()" in offload_src and "uuid.uuid4()" in offload_src
        assert "cpu_offload.c" in offload_src
        csrc_path = SRC_ROOT / "integrations" / "veomni" / "csrc" / "cpu_offload.c"
        assert csrc_path.is_file(), f"Missing unified CPU offload C source {csrc_path}"
        csrc_txt = csrc_path.read_text(encoding="utf-8")
        assert "#if defined(__AVX512F__) && defined(__AVX512BW__)" in csrc_txt
        portable_branch = csrc_txt.split("#else /* !IK_HAS_AVX512", 1)[1].split("#endif /* IK_HAS_AVX512", 1)[0]
        assert "immintrin.h" not in portable_branch and "_mm512_" not in portable_branch
        assert "512LL * 1024LL" in csrc_txt
        pyproject_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        assert '"csrc/*.c"' in pyproject_txt

        # 2. qk_gate_sm100 delegates SM103 PTX probe to triton_ptx_math (short-circuits on non-SM103);
        #    glm5 sparse_mla retains mb_all_pv_done barrier.
        qk_src = (SRC_ROOT / "kernels" / "qwen38" / "qsa" / "qk_gate_sm100.py").read_text(encoding="utf-8")
        ptx_src = (SRC_ROOT / "kernels" / "common" / "triton_ptx_math.py").read_text(encoding="utf-8")
        assert "resolve_sm103_triton_inv_rms_mode(device)" in qk_src
        assert "if not is_sm103(device):" in ptx_src
        mla_src = (SRC_ROOT / "kernels" / "glm5" / "sparse_mla.py").read_text(encoding="utf-8")
        assert "mb_all_pv_done" in mla_src

    def test_require_bf16_linear_runtime_dispatches_per_sm_and_fails_closed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import importlib
        import importlib.util as _iu
        from types import SimpleNamespace

        from invariant_kernel.kernels.common import arch
        from invariant_kernel.kernels.common.linear import sm100_core

        fake_dg = SimpleNamespace(
            __name__="deep_gemm",
            __file__="/fake/deep_gemm/__init__.py",
            __version__="2.6.1",
            _C=SimpleNamespace(__file__="/fake/deep_gemm/_C.so"),
        )
        fake_quack = SimpleNamespace(__name__="quack", __file__="/fake/quack/__init__.py", __version__="0.6.5")

        # CPU / no-CUDA (sm=0) and B200 (sm=100) both route through DeepGEMM loader.
        for cap in ((0, 0), (10, 0)):
            monkeypatch.setattr(arch, "sm_capability", lambda _d=None, c=cap: c)
            info = sm100_core.require_bf16_linear_runtime("demo", lambda: fake_dg)
            assert info["module"] == "deep_gemm" and info["version"] == "2.6.1"

        # GB300 (sm=103) routes to quack without invoking DeepGEMM loader.
        monkeypatch.setattr(arch, "sm_capability", lambda _d=None: (10, 3))
        monkeypatch.setattr(_iu, "find_spec", lambda name: object() if name == "quack" else None)
        monkeypatch.setattr(importlib, "import_module", lambda name: fake_quack if name == "quack" else None)
        info103 = sm100_core.require_bf16_linear_runtime(
            "demo", lambda: (_ for _ in ()).throw(AssertionError("DeepGEMM must not be loaded on SM103"))
        )
        assert info103["module"] == "quack"

        # Unsupported GPU (sm=90 / sm=80) fails closed with UnsupportedArchitectureError.
        for bad_cap in ((8, 0), (9, 0)):
            monkeypatch.setattr(arch, "sm_capability", lambda _d=None, c=bad_cap: c)
            with pytest.raises(arch.UnsupportedArchitectureError):
                sm100_core.require_bf16_linear_runtime("demo", lambda: fake_dg)

    def test_slim_container_gdn_pin_and_causal_wy_and_vllm_flag_refresh(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from types import SimpleNamespace
        import torch

        from invariant_kernel.integrations.vllm import gdn_v2_common
        from invariant_kernel.kernels.common import arch
        from invariant_kernel.kernels.gdn import batch_invariant as gdn_bi

        # 1. GDN autotune pinning: pre-init NVML miss preserves orig configs and defers lock until CUDA init.
        class _DummyAT:
            def __init__(self, cfgs: list[SimpleNamespace]) -> None:
                self.configs = list(cfgs)
                self.cache = {"warm": 1}
                self.keys = ["D", "W", "NB"]

            def run(self, *args, **kwargs):
                return kwargs

        chunk_cfgs = [SimpleNamespace(kwargs={"BK": 32 + i}, num_warps=2, num_stages=3) for i in range(12)]
        conv_cfgs = [
            SimpleNamespace(kwargs={"BD": 16}, num_warps=2, num_stages=3),
            SimpleNamespace(kwargs={"BD": 64}, num_warps=4, num_stages=3),
            SimpleNamespace(kwargs={"BD": 32}, num_warps=4, num_stages=3),
        ]
        fake_chunk_at = _DummyAT(chunk_cfgs)
        fake_conv_mod = SimpleNamespace(
            causal_conv1d_fwd_kernel=SimpleNamespace(fn=_DummyAT(conv_cfgs)),
            causal_conv1d_bwd_kernel=SimpleNamespace(fn=_DummyAT(conv_cfgs)),
            causal_conv1d_update_kernel=SimpleNamespace(fn=_DummyAT(conv_cfgs)),
        )
        orig_pin_conv = gdn_bi.pin_fla_conv_autotune_configs
        monkeypatch.setattr(gdn_bi, "_pinned", False)
        monkeypatch.setattr(gdn_bi, "_conv_pinned_default", False)
        monkeypatch.setattr(gdn_bi, "_conv_pinned_aux_ids", set())
        monkeypatch.setattr(
            gdn_bi,
            "pin_fla_conv_autotune_configs",
            lambda conv_module=None, *, device=None: (
                0 if conv_module is None else orig_pin_conv(conv_module, device=device)
            ),
        )
        monkeypatch.setattr(
            gdn_bi,
            "_autotuner",
            lambda _m, k: fake_chunk_at if k == "chunk_scaled_dot_kkt_fwd_kernel" else None,
        )
        monkeypatch.setattr(gdn_bi, "is_sm100", lambda _d=None: False)
        monkeypatch.setattr(gdn_bi, "active_sm", lambda _d=None: 0)
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)

        assert gdn_bi.pin_fla_autotune_configs() >= 1
        assert gdn_bi._pinned is False and gdn_bi._conv_pinned_default is False
        assert fake_chunk_at.configs == [chunk_cfgs[0]]
        assert gdn_bi.pin_fla_conv_autotune_configs(fake_conv_mod) == 3
        assert fake_conv_mod.causal_conv1d_fwd_kernel.fn.configs == [conv_cfgs[0]]
        assert gdn_bi.pin_fla_conv_autotune_configs(fake_conv_mod) == 0

        # Post CUDA-init on SM103: upgrades both chunk and conv from saved orig configs and locks.
        monkeypatch.setattr(gdn_bi, "is_sm100", lambda _d=None: True)
        monkeypatch.setattr(gdn_bi, "active_sm", lambda _d=None: 103)
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
        assert gdn_bi.pin_fla_autotune_configs() >= 1
        assert gdn_bi._pinned is True
        assert fake_chunk_at.configs == [chunk_cfgs[10]]
        assert gdn_bi.pin_fla_conv_autotune_configs(fake_conv_mod) == 3
        assert fake_conv_mod.causal_conv1d_fwd_kernel.fn.configs[0].kwargs["BD"] == 64
        assert fake_conv_mod.causal_conv1d_bwd_kernel.fn.configs[0].kwargs["BD"] == 32
        assert gdn_bi.pin_fla_conv_autotune_configs(fake_conv_mod) == 0

        # 2. is_causal_wy_compact_mamba_state: slim-container NVML miss falls back cleanly without breaking mocks.
        arch.reset_active_arch()
        monkeypatch.setattr(arch, "probe_cuda_sm_no_init", lambda _d=None: 0)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (10, 3))
        assert gdn_v2_common.is_causal_wy_compact_mamba_state() is True
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (9, 0))
        assert gdn_v2_common.is_causal_wy_compact_mamba_state() is False
        monkeypatch.setattr(arch, "is_sm100", lambda _d=None: False)
        assert gdn_v2_common.is_causal_wy_compact_mamba_state() is False

        # 3. vLLM plugin compile flags stay unresolved on pre-init NVML miss and refresh once CUDA initializes.
        for rel in (
            "integrations/vllm/symm_p2p.py",
            "integrations/vllm/qwen3_8/linear_configs.py",
            "integrations/vllm/qwen3_8/gr.py",
        ):
            src = (SRC_ROOT / rel).read_text(encoding="utf-8")
            assert "_refresh_sm100_" in src and "_RESOLVED" in src, f"{rel} missing deferred SM100 refresh"

        if hasattr(torch, "library") and hasattr(torch.library, "custom_op"):
            from invariant_kernel.integrations.vllm import symm_p2p
            from invariant_kernel.integrations.vllm.qwen3_8 import gr as q38_gr
            from invariant_kernel.kernels.qwen38.gr import virtual as q38_gr_virtual

            mods = [symm_p2p]
            if hasattr(torch, "_C"):
                from invariant_kernel.integrations.vllm.qwen3_8 import linear_configs as q38_lc

                mods.append(q38_lc)

            for mod in mods:
                monkeypatch.setattr(mod, "_SM100_DEVICE", mod._SM100_DEVICE)
                monkeypatch.setattr(mod, "_SM100_DEVICE_RESOLVED", mod._SM100_DEVICE_RESOLVED)
                monkeypatch.setattr(mod, "is_sm100", lambda _d=None: False)
                monkeypatch.setattr(mod, "active_sm", lambda _d=None: 0)
                monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
                assert mod._refresh_sm100_device() is False
                assert mod._SM100_DEVICE is False and mod._SM100_DEVICE_RESOLVED is False

                monkeypatch.setattr(mod, "is_sm100", lambda _d=None: True)
                monkeypatch.setattr(mod, "active_sm", lambda _d=None: 103)
                monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
                assert mod._refresh_sm100_device(torch.device("cpu")) is True
                assert mod._SM100_DEVICE is True and mod._SM100_DEVICE_RESOLVED is True

            pdl_calls: list[bool] = []
            monkeypatch.setattr(q38_gr, "_FUSED_GLUE", q38_gr._FUSED_GLUE)
            monkeypatch.setattr(q38_gr, "_PDL_GLUE", q38_gr._PDL_GLUE)
            monkeypatch.setattr(q38_gr, "_SM100_POLICY_RESOLVED", q38_gr._SM100_POLICY_RESOLVED)
            monkeypatch.setattr(q38_gr_virtual, "configure_pdl", lambda flag: pdl_calls.append(bool(flag)))
            monkeypatch.setattr(q38_gr, "_is_sm100", lambda _d=None: False)
            monkeypatch.setattr(q38_gr, "_active_sm", lambda _d=None: 0)
            monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
            assert q38_gr._refresh_sm100_policy() is False
            assert q38_gr._FUSED_GLUE is False and q38_gr._PDL_GLUE is False and q38_gr._SM100_POLICY_RESOLVED is False

            monkeypatch.setattr(q38_gr, "_is_sm100", lambda _d=None: True)
            monkeypatch.setattr(q38_gr, "_active_sm", lambda _d=None: 103)
            monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
            assert q38_gr._refresh_sm100_policy(torch.device("cpu")) is True
            assert q38_gr._FUSED_GLUE is True and q38_gr._PDL_GLUE is True and q38_gr._SM100_POLICY_RESOLVED is True
            assert pdl_calls == [False, True]


@pytest.mark.contract
def test_l3_ops_and_dispatch_import_isolation() -> None:
    """Public ops/ and logprob/dispatch must stay free of top-level SM100 backend imports."""
    forbidden_top_level = (
        ("kernels/common/logprob/dispatch.py", ("sm100_selected",)),
        ("ops/logprob.py", ("sm100_selected", "sm100_selected_aux", "softmax_backward", "vocab_ops", "ops.linear")),
        ("ops/moe.py", ("fp8.moe", "ep_all2all", "sm100_swiglu")),
        ("ops/attention.py", ("glm5.sparse_mla", "attention_ops", "flash_attn.cute")),
        ("ops/gemma4.py", ("gemma4.moe", "gemma4.swa", "bwd_sm100")),
    )
    for rel, bad_tokens in forbidden_top_level:
        tree = ast.parse((SRC_ROOT / rel).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for tok in bad_tokens:
                    assert tok not in mod, f"{rel}:{node.lineno} eagerly imports SM100 backend {mod!r}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    for tok in bad_tokens:
                        assert tok not in alias.name, f"{rel}:{node.lineno} eagerly imports {alias.name!r}"

    attn_src = (SRC_ROOT / "ops/attention.py").read_text(encoding="utf-8")
    g4_src = (SRC_ROOT / "ops/gemma4.py").read_text(encoding="utf-8")
    assert "flash_attn.cute" not in attn_src and "qwen35_ragged_attention_backward" in attn_src
    assert "bwd_sm100" not in g4_src and "gemma4_d512_varlen_backward" in g4_src


@pytest.mark.contract
def test_sm103_ptx_probe_nvml_negative_cache_and_cold_compile_arch_tag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify PTX probe invalid-device fail-closed, epoch NVML negative cache, and cold-compile allow_cuda_init."""
    import ctypes as _ctypes
    from invariant_kernel.kernels.common import arch, triton_ptx_math

    monkeypatch.setattr(arch, "is_sm103", lambda _d=None, **_kw: True)
    assert triton_ptx_math.resolve_sm103_triton_inv_rms_mode("cpu") == "triton"
    assert triton_ptx_math.resolve_sm103_triton_inv_rms_mode("not-a-device") == "triton"

    # _parse_device_arg fails closed on bool and malformed "cuda*" strings.
    for bad_dev in (False, True, -1, "cuda_foo", "cuda:abc", "cuda:-1"):
        assert arch._parse_device_arg(bad_dev) == (False, None)
        assert arch.supports_fp8_ue8m0(bad_dev, requested=True) is False

    # Epoch-scoped NVML negative cache avoids repeated dlopen("libnvidia-ml.so.1") on slim/CPU hosts,
    # invalidates on reset_active_arch(), and drops stale writes from a superseded epoch.
    import threading as _threading

    orig_cdll = _ctypes.CDLL

    def _nvml_only(handler: Any) -> Any:
        def _wrapped(name: Any, *a: Any, **kw: Any) -> Any:
            s_name = str(name).lower()
            if "nvidia-ml" in s_name or "nvml" in s_name:
                return handler(name)
            return orig_cdll(name, *a, **kw)

        return _wrapped

    cdll_calls = 0

    def _missing_nvml(_name: str) -> Any:
        nonlocal cdll_calls
        cdll_calls += 1
        raise OSError("libnvidia-ml.so.1 missing")

    with monkeypatch.context() as mp_nvml:
        mp_nvml.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        arch.reset_active_arch()
        mp_nvml.setattr(_ctypes, "CDLL", _nvml_only(_missing_nvml))
        assert arch._probe_cuda_sm_via_nvml(0) == 0
        assert arch._probe_cuda_sm_via_nvml(0) == 0
        assert cdll_calls == 1
        arch.reset_active_arch()
        assert arch._probe_cuda_sm_via_nvml(0) == 0
        assert cdll_calls == 2

        entered_ev = _threading.Event()
        release_ev = _threading.Event()

        def _slow_missing_nvml(_name: str) -> Any:
            entered_ev.set()
            release_ev.wait(timeout=2.0)
            raise OSError("stale epoch")

        arch.reset_active_arch()
        mp_nvml.setattr(_ctypes, "CDLL", _nvml_only(_slow_missing_nvml))
        t_nvml = _threading.Thread(target=lambda: arch._probe_cuda_sm_via_nvml(0))
        t_nvml.start()
        assert entered_ev.wait(timeout=2.0)
        arch.reset_active_arch()
        release_ev.set()
        t_nvml.join(timeout=2.0)
        assert arch._NVML_SM_CACHE == {}

        # _probe_cuda_sm_via_nvml must tolerate mocked ctypes.CDLL objects lacking nvmlInit_v2 (e.g. _FakeCDLL).
        class _FakeNoNvmlCDLL:
            def __init__(self, _path: str) -> None:
                pass

        arch.reset_active_arch()
        mp_nvml.setattr(_ctypes, "CDLL", _nvml_only(_FakeNoNvmlCDLL))
        assert arch._probe_cuda_sm_via_nvml(0) == 0
    arch.reset_active_arch()

    # TorchDynamo fullgraph=True contract: hot-path metadata helpers and ArchDispatcher binding helpers
    # are marked _dynamo_marked_constant so os.getpid()/RLock/importlib never break torch.compile(fullgraph=True).
    from invariant_kernel.kernels.common import arch_dispatch
    from invariant_kernel.kernels.common.moe import swiglu_backward as moe_swiglu_bwd

    for helper in (
        arch.arch_bind_token,
        arch._active_sm_for_cuda_idx,
        arch._sm_capability_for_cuda_idx,
        arch._sm_count_for_cuda_idx,
        arch._blackwell_sms_tuple,
        arch._registered_sms_tuple,
        arch._profile_capability_for_cuda_idx,
        arch._arch_tag_for_sm,
        arch_dispatch.ArchDispatcher._bind_const_slot,
        arch_dispatch.ArchDispatcher._bind_const_sm,
        triton_ptx_math._resolve_4elem_sum_mode_const,
        triton_ptx_math._resolve_inv_rms_mode_const,
        moe_swiglu_bwd._impl_accepts_swiglu_limit,
    ):
        assert getattr(helper, "_dynamo_marked_constant", False) is True

    # _parse_device_arg must unwrap Tensor-like objects via .device before touching sys.modules
    # (real torch.Tensor has a bound method .type, not a str).
    class _TensorLike:
        device = SimpleNamespace(type="cuda", index=2)

        def type(self) -> str:
            return "torch.cuda.BFloat16Tensor"

    assert arch._parse_device_arg(_TensorLike()) == (True, 2)

    # arch_bind_token() must invalidate when arch.active_sm is monkeypatched and when restored.
    ep_before = arch.arch_bind_token()
    monkeypatch.setattr(arch, "active_sm", lambda d=None, **_kw: 103 if str(d) == "cuda:1" else 100)
    assert arch.arch_bind_token() > ep_before
    bias_100, bias_103, bias_cpu = 1.0, 2.0, 3.0

    def fn_100(x):
        return x + bias_100

    def fn_103(x):
        return x + bias_103

    def fn_cpu(x):
        return x + bias_cpu

    d_dyn = arch_dispatch.ArchDispatcher(
        name="dynamo_test", by_sm={100: fn_100, 103: fn_103}, cpu_fallback=fn_cpu
    )
    assert d_dyn.resolve("cuda:0") is fn_100
    assert d_dyn.resolve("cuda:1") is fn_103
    assert d_dyn.resolve("cpu") is fn_cpu
    assert d_dyn.resolve(sm=100) is fn_100
    assert d_dyn.resolve(sm=103) is fn_103
    assert isinstance(d_dyn._bind_const_slot(True, 0), str)
    assert isinstance(d_dyn._bind_const_sm(103), str)

    import sys as _sys_tc

    torch_real = _sys_tc.modules.get("torch")
    if torch_real is not None and callable(getattr(torch_real, "compile", None)):
        def _fullgraph_probe(x):
            ok = arch.is_sm100("cuda:0") and arch.is_sm103("cuda:1")
            f0 = d_dyn.resolve("cuda:0")
            f1 = d_dyn.resolve("cuda:1")
            fc = d_dyn.resolve(x.device)
            fs = d_dyn.resolve(sm=103)
            return fs(fc(f1(f0(x)))) if ok else x

        compiled_probe = torch_real.compile(_fullgraph_probe, fullgraph=True, backend="eager")
        out = compiled_probe(torch_real.zeros(2))
        assert float(out[0].item()) == 8.0

    # Compile-time cute_arch_tag/cute_compile_options distinguish allow_cuda_init=False vs True
    # WITHOUT patching arch.sm_capability (so active_sm's allow_cuda_init branch is genuinely exercised).
    import sys as _sys

    monkeypatch.undo()
    arch.reset_active_arch()
    # Real unpatched fullgraph=True probe: exercises Tensor-arg _parse_device_arg, real active_sm,
    # cute_arch_tag, and triton_ptx_math without monkeypatch bypassing arch.active_sm.
    if torch_real is not None and callable(getattr(torch_real, "compile", None)):
        def _unpatched_fullgraph_probe(x):
            _ = arch.is_sm100(x)
            _ = arch.cute_arch_tag(x.device)
            _ = triton_ptx_math.resolve_sm103_triton_4elem_sum_mode(x.device)
            return x + 1.0

        compiled_unpatched = torch_real.compile(_unpatched_fullgraph_probe, fullgraph=True, backend="eager")
        out_u = compiled_unpatched(torch_real.zeros(2))
        assert float(out_u[0].item()) == 1.0

    # _probe_sm103_bf16_runtime tolerates a mocked sys.modules["quack"] lacking __spec__/__name__.
    if torch_real is not None:
        from invariant_kernel.kernels.common.linear import sm100_core as _sm100_core

        monkeypatch.setitem(_sys.modules, "quack", SimpleNamespace())
        info_mock_q = _sm100_core._probe_sm103_bf16_runtime("test", lambda: None)
        assert info_mock_q["module"] == "SimpleNamespace"
        monkeypatch.undo()
        arch.reset_active_arch()
    with monkeypatch.context() as mp_cold:
        mp_cold.setattr(arch, "probe_cuda_sm_no_init", lambda _d=None: 0)
        torch_mod = _sys.modules.get("torch")
        cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
        if cuda_mod is not None:
            if hasattr(cuda_mod, "is_initialized"):
                mp_cold.setattr(cuda_mod, "is_initialized", lambda: False)
            mp_cold.setattr(cuda_mod, "is_available", lambda: True)
            mp_cold.setattr(cuda_mod, "get_device_capability", lambda _d=0: (10, 3))
            arch.reset_active_arch()
            assert arch.cute_arch_tag(allow_cuda_init=False) == "sm_100a"
            assert arch.is_sm103(allow_cuda_init=False) is False
            assert arch.cute_arch_tag(allow_cuda_init=True) == "sm_103a"
            assert "--gpu-arch sm_103a" in arch.cute_compile_options("--enable-tvm-ffi", allow_cuda_init=True)
            assert arch.is_sm103(allow_cuda_init=True) is True
    arch.reset_active_arch()


@pytest.mark.contract
def test_bench_veomni_peak_tflops_zero_cuda_init_and_nvml_device_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """bench_veomni_train_standalone peak_tflops stays 0-CUDA-init and honors logical device index."""
    import ctypes as _ctypes
    import importlib.util
    import sys as _sys
    from invariant_kernel.kernels.common import arch

    bench_src = (REPO_ROOT / "tools" / "bench_veomni_train_standalone.py").read_text(encoding="utf-8")
    tree = ast.parse(bench_src)
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_detect_default_peak_tflops")
    for sub in ast.walk(fn_node):
        if isinstance(sub, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in sub.names] if isinstance(sub, ast.Import) else [sub.module or ""]
            assert all(not n.startswith("torch") for n in names), "_detect_default_peak_tflops must not import torch"

    spec = importlib.util.spec_from_file_location("_bench_veomni_probe_test", REPO_ROOT / "tools" / "bench_veomni_train_standalone.py")
    assert spec is not None and spec.loader is not None
    bench_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench_mod)

    monkeypatch.setattr(arch, "active_sm", lambda _d=None, **_kw: 103)
    monkeypatch.setattr(bench_mod, "_probe_gpu0_name_no_init", lambda _d=None: "NVIDIA GB300 NVL")
    assert bench_mod._detect_default_peak_tflops() == bench_mod.GB300_NVL_PEAK_TFLOPS
    assert bench_mod._detect_default_peak_tflops("cuda:1") == bench_mod.GB300_NVL_PEAK_TFLOPS
    monkeypatch.setattr(bench_mod, "_probe_gpu0_name_no_init", lambda _d=None: "NVIDIA B200")
    assert bench_mod._detect_default_peak_tflops() == bench_mod.DEFAULT_PEAK_TFLOPS
    monkeypatch.setattr(arch, "active_sm", lambda _d=None, **_kw: 100)
    assert bench_mod._detect_default_peak_tflops() == bench_mod.DEFAULT_PEAK_TFLOPS
    monkeypatch.setattr(arch, "active_sm", lambda _d=None, **_kw: 0)
    assert bench_mod._detect_default_peak_tflops() == bench_mod.DEFAULT_PEAK_TFLOPS

    assert 'if getattr(args, "peak_tflops", None) is not None' in bench_src
    worker_src = bench_src[bench_src.index("def _run_worker_slice("):]
    sync_pos = worker_src.index("torch.cuda.synchronize(device)")
    reresolve_pos = worker_src.index('cfg["peak_tflops"] = _detect_default_peak_tflops(device)')
    build_pos = worker_src.index("_build_veomni_model_and_optimizer(")
    assert sync_pos < reresolve_pos < build_pos
    assert 'plan["config"]["peak_tflops"] = float(res_peak)' in bench_src

    monkeypatch.undo()
    assert bench_mod._probe_gpu0_name_no_init("cpu") == ""
    seen_phys: list[int] = []

    class _FakeNVML:
        def nvmlInit_v2(self) -> int:
            return 0

        def nvmlDeviceGetHandleByIndex_v2(self, idx: Any, _out: Any) -> int:
            seen_phys.append(int(idx.value))
            return 0

        def nvmlDeviceGetName(self, _h: Any, buf: Any, _n: Any) -> int:
            buf.value = b"NVIDIA GB300 NVL"
            return 0

        def nvmlShutdown(self) -> int:
            return 0

    torch_mod = _sys.modules.get("torch")
    cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
    if cuda_mod is not None and hasattr(cuda_mod, "is_initialized"):
        monkeypatch.setattr(cuda_mod, "is_initialized", lambda: False)
    orig_cdll_bench = _ctypes.CDLL

    def _nvml_only_bench(name: Any, *a: Any, **kw: Any) -> Any:
        s_name = str(name).lower()
        if "nvidia-ml" in s_name or "nvml" in s_name:
            return _FakeNVML()
        return orig_cdll_bench(name, *a, **kw)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    monkeypatch.setattr(_ctypes, "CDLL", _nvml_only_bench)
    assert bench_mod._probe_gpu0_name_no_init("cuda:1") == "NVIDIA GB300 NVL"
    assert seen_phys == [5]
    assert bench_mod._probe_gpu0_name_no_init("cuda:9") == ""
    if cuda_mod is not None and hasattr(cuda_mod, "is_initialized") and hasattr(cuda_mod, "get_device_properties"):
        monkeypatch.setattr(cuda_mod, "is_initialized", lambda: True)
        monkeypatch.setattr(cuda_mod, "get_device_properties", lambda d=0: type("_P", (), {"name": f"GPU-{d}"})())
        assert bench_mod._probe_gpu0_name_no_init("cuda:1") == "GPU-1"
