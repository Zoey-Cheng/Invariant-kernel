# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure-CPU contracts for arch_profiles plugins, ArchDispatcher, check_support(), and CI matrix."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import warnings

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.contract
class TestArchProfilesAndConventionRouting:
    def test_arch_profiles_auto_discovers_sm90_sm100_and_sm103(self) -> None:
        from invariant_kernel.kernels.common import arch

        profiles = arch.discover_arch_profiles(refresh=True)
        assert {90, 100, 103} <= set(profiles)
        assert profiles[90].arch_tag == "sm_90a" and profiles[90].fallback_sm is None
        assert profiles[100].arch_tag == "sm_100a" and profiles[100].fallback_sm is None
        assert profiles[103].arch_tag == "sm_103a" and profiles[103].fallback_sm == 100
        assert arch.fallback_chain(90) == (90,)
        assert arch.fallback_chain(103) == (103, 100)
        assert arch.fallback_chain(100) == (100,)
        assert arch.fallback_chain(80) == ()

    def test_probe_and_convention_dispatcher_plugin_registration_and_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from invariant_kernel.kernels.common import arch, arch_dispatch

        pkg, op = "invariant_kernel.kernels.common.linear", "core"
        assert {90, 100, 103} <= set(arch_dispatch.probe_backend_sms(pkg, op))

        # New arch plugin registers dynamically without touching arch.py / device.py.
        sm80 = arch.ArchProfile(
            sm=80,
            capability=(8, 0),
            arch_tag="sm_80",
            fallback_sm=None,
            label="Ampere/SM80",
            family="ampere",
        )
        disp = arch_dispatch.ArchDispatcher.from_convention(pkg, op, "run_deepgemm_nt_into")
        arch.register_arch_profile(sm80)
        try:
            assert 80 in arch.registered_sms() and 80 not in arch_dispatch.probe_backend_sms(pkg, op)
            with pytest.raises(arch.UnsupportedArchitectureError) as exc:
                disp.resolve(sm=80)
            assert exc.value.current_sm == 80 and {90, 100, 103} <= set(exc.value.supported_sms)
        finally:
            arch.unregister_arch_profile(80)

        # SM103 falls back cleanly to sm100_core via convention routing.
        imported: list[str] = []
        sentinel_fn = lambda *a, **kw: "ok"
        sentinel = SimpleNamespace(run_deepgemm_nt_into=sentinel_fn)
        monkeypatch.setattr(arch_dispatch.importlib, "import_module", lambda name: (imported.append(name), sentinel)[1])
        assert disp.resolve(sm=103) is sentinel_fn
        assert imported == [f"{pkg}.sm100_{op}"]


@pytest.mark.contract
class TestModelSupportPreflightAndPolicies:
    def test_model_support_matrix_and_source_anti_drift(self) -> None:
        from invariant_kernel import support
        from invariant_kernel.kernels.common import arch
        from invariant_kernel.kernels.common.arch_dispatch import probe_backend_sms
        from invariant_kernel.vllm import VALID_MODEL_PROFILES

        assert set(support.MODEL_SUPPORT_MATRIX) == set(VALID_MODEL_PROFILES)
        for profile, spec in support.MODEL_SUPPORT_MATRIX.items():
            assert spec.profile == profile
            effective_sms = spec.resolved_supported_sms()
            for pkg, op in spec.required_ops:
                assert effective_sms <= probe_backend_sms(pkg, op), f"Drift in {profile}: {pkg}.{op}"
            for fam, fam_ops in spec.required_ops_by_family.items():
                fam_sms = frozenset(
                    s
                    for s in effective_sms
                    if (p := arch.get_arch_profile(s)) is not None and p.family == fam
                )
                for pkg, op in fam_ops:
                    assert fam_sms <= probe_backend_sms(pkg, op), (
                        f"Family drift in {profile}[{fam}]: {pkg}.{op}"
                    )

    def test_support_module_zero_torch_fresh_subprocess(self) -> None:
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
        code = (
            "import json, sys; from invariant_kernel.support import check_support; "
            "print(json.dumps({'torch': 'torch' in sys.modules, "
            "'s100': check_support('qwen35', sm=100).supported, "
            "'s103': check_support('qwen35', sm=103).supported, "
            "'s90': check_support('qwen35', sm=90).supported, "
            "'s80': check_support('qwen35', sm=80).supported, "
            "'ink90': check_support('inkling2', sm=90).supported, "
            "'dsv90': check_support('deepseek_v41', sm=90).supported}))"
        )
        out = subprocess.run([sys.executable, "-S", "-c", code], env=env, capture_output=True, text=True, check=True)
        payload = json.loads(out.stdout.strip())
        assert payload == {
            "torch": False,
            "s100": True,
            "s103": True,
            "s90": True,
            "s80": False,
            "ink90": True,
            "dsv90": True,
        }

    def test_check_support_and_single_arch_spec(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import invariant_kernel as ik
        from invariant_kernel import support

        assert ik.check_support("qwen35", sm=90).supported is True
        assert ik.check_support("qwen35", sm=100).supported is True
        assert ik.check_support("Qwen/Qwen3.5-35B-A3B", sm=103).supported is True
        no_ampere = ik.check_support("qwen35", sm=80)
        assert not no_ampere.supported and no_ampere.supported_sms == (90, 100, 103) and no_ampere.missing_ops
        assert ik.check_support("inkling2", sm=90).supported is True
        assert ik.check_support("deepseek_v41", sm=90).supported is True

        b200_only = support.ModelSupportSpec(
            "community_b200_only", frozenset({100}), (("invariant_kernel.kernels.common.linear", "core"),)
        )
        monkeypatch.setitem(support.MODEL_SUPPORT_MATRIX, "community_b200_only", b200_only)
        assert ik.check_support("community_b200_only", sm=100).supported is True
        r103 = ik.check_support("community_b200_only", sm=103)
        assert not r103.supported and r103.supported_sms == (100,) and "supported_sms=(100,)" in r103.reason

    def test_enforce_policy_and_all_three_facades(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from invariant_kernel import support, transformers as ik_tf, veomni as ik_veomni, vllm as ik_vllm

        monkeypatch.setattr(support, "active_sm", lambda device=None: 80)
        monkeypatch.delenv(support.ON_UNSUPPORTED_ENV_VAR, raising=False)

        with pytest.raises(support.UnsupportedArchitectureError) as exc:
            support.enforce_model_support("qwen35", sm=80)
        assert isinstance(exc.value, RuntimeError) and "on_unsupported='fallback'" in str(exc.value)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            rep = support.enforce_model_support("qwen35", sm=80, on_unsupported="fallback")
        assert rep is not None and not rep.supported and any("non-0-ULP" in str(x.message) for x in w)

        monkeypatch.setenv(support.ON_UNSUPPORTED_ENV_VAR, "fallback")
        with warnings.catch_warnings(record=True) as w_env:
            warnings.simplefilter("always")
            assert support.enforce_model_support("qwen35", sm=80) is not None and len(w_env) == 1
        with pytest.raises(support.UnsupportedArchitectureError):
            support.enforce_model_support("qwen35", sm=80, on_unsupported="strict")

        monkeypatch.delenv(support.ON_UNSUPPORTED_ENV_VAR, raising=False)
        fake_hf = SimpleNamespace(
            config=SimpleNamespace(model_type="qwen3_5_moe", architectures=["Qwen3_5MoeForCausalLM"]),
            modules=lambda: (),
        )
        # vLLM, VeRL, Transformers, and VeOmni facades all enforce strict by default and warn+bypass on fallback.
        for fn in (
            lambda **kw: ik_vllm.vllm_engine_kwargs("Qwen/Qwen3.5-35B-A3B", configure_env=False, **kw),
            lambda **kw: ik_vllm.vllm_serve_args("Qwen/Qwen3.5-35B-A3B", **kw),
            lambda **kw: ik_vllm.verl_hydra_overrides("qwen35", **kw),
            lambda **kw: ik_tf.apply_invariant_kernel(fake_hf, backend="transformers", **kw),
            lambda **kw: ik_tf.apply_invariant_kernel_to_qwen35(fake_hf, **kw),
            lambda **kw: ik_veomni.apply_invariant_kernel_to_veomni(fake_hf, **kw),
        ):
            with pytest.raises(support.UnsupportedArchitectureError):
                fn()
            with warnings.catch_warnings(record=True) as wf:
                warnings.simplefilter("always")
                res = fn(on_unsupported="fallback")
            assert any("non-0-ULP" in str(x.message) for x in wf)
            if isinstance(res, dict):
                assert res.get("applied") is False or "compilation_config" not in res
            elif isinstance(res, list):
                assert res == []
            else:
                env_fb, cmd_fb = res
                assert env_fb == {"VLLM_BATCH_INVARIANT": "0", "VLLM_PLUGINS": ""} and "--compilation-config" not in cmd_fb

        # Fallback preserves native caller flags (including --enforce-eager & --kernel-config) verbatim
        # and keeps --trust-remote-code for models requiring it while isolating invariant env vars.
        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
        monkeypatch.setenv("VLLM_PLUGINS", "invariant_kernel")
        with warnings.catch_warnings(record=True) as w_fb_flags:
            warnings.simplefilter("always")
            env_fb, cmd_fb = ik_vllm.vllm_serve_args(
                "Qwen/Qwen3.5-35B-A3B",
                extra_argv=("--enforce-eager", "--kernel-config", '{"foo":1}'),
                on_unsupported="fallback",
            )
            env_glm, cmd_glm = ik_vllm.vllm_serve_args("zai-org/GLM-5.3-Flash", on_unsupported="fallback")
            kw_glm = ik_vllm.vllm_engine_kwargs("zai-org/GLM-5.3-Flash", on_unsupported="fallback")
        assert os.environ.get("VLLM_BATCH_INVARIANT") == "0"
        assert os.environ.get("VLLM_PLUGINS") == ""
        assert env_fb == {"VLLM_BATCH_INVARIANT": "0", "VLLM_PLUGINS": ""}
        assert env_glm == {"VLLM_BATCH_INVARIANT": "0", "VLLM_PLUGINS": ""}
        assert "--trust-remote-code" in cmd_glm and kw_glm.get("trust_remote_code") is True
        assert "--enforce-eager" in cmd_fb and "--kernel-config" in cmd_fb
        assert '{"foo":1}' in cmd_fb and any("non-0-ULP" in str(x.message) for x in w_fb_flags)

        # Fallback strips only invariant_* plugins and preserves unrelated third-party vLLM plugins.
        monkeypatch.setenv("VLLM_PLUGINS", "custom_plugin,invariant_kernel,other_plugin")
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            env_keep, _ = ik_vllm.vllm_serve_args("Qwen/Qwen3.5-35B-A3B", on_unsupported="fallback")
            ik_vllm.vllm_engine_kwargs("Qwen/Qwen3.5-35B-A3B", on_unsupported="fallback")
        assert env_keep == {"VLLM_BATCH_INVARIANT": "0", "VLLM_PLUGINS": "custom_plugin,other_plugin"}
        assert os.environ.get("VLLM_PLUGINS") == "custom_plugin,other_plugin"

        # CLI forwards --on-unsupported for both serve and verl-args.
        with pytest.raises(support.UnsupportedArchitectureError):
            ik_vllm.cli_main(["verl-args", "qwen35"])
        with warnings.catch_warnings(record=True) as w_cli:
            warnings.simplefilter("always")
            assert ik_vllm.cli_main(["verl-args", "qwen35", "--on-unsupported", "fallback"]) == 0
            assert ik_vllm.cli_main(["serve", "Qwen/Qwen3.5-35B-A3B", "--print-cmd", "--on-unsupported", "fallback"]) == 0
        assert len(w_cli) >= 2


@pytest.mark.contract
class TestDeviceGuardReachabilityAndPytestArch:
    def test_require_supported_cuda_device_blocks_sm90_unless_allowed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from invariant_kernel import device as dev_mod
        from invariant_kernel.kernels.common import arch

        assert 90 in arch.registered_sms()
        monkeypatch.setattr(dev_mod, "_device_index", lambda device=None: 0)
        monkeypatch.setattr(dev_mod, "effective_cuda_sm", lambda index=0: 90)
        monkeypatch.setattr(dev_mod.torch.cuda, "get_device_name", lambda index=0: "NVIDIA H100")
        with pytest.raises(arch.UnsupportedArchitectureError):
            dev_mod.require_supported_cuda_device()
        assert dev_mod.require_supported_cuda_device(allowed_sms=arch.registered_sms())["sm"] == 90

    def test_dynamic_reachability_handles_suffix_prefix_and_rejects_orphans(self) -> None:
        from _shared.arch_reachability import ARCH_PROFILES_PKG, iter_dynamic_arch_edges

        sources = {
            ARCH_PROFILES_PKG: "",
            f"{ARCH_PROFILES_PKG}.sm100": "",
            f"{ARCH_PROFILES_PKG}.sm103": "",
            "invariant_kernel.kernels.common.demo.ep": "ArchDispatcher.from_convention(__package__, 'ep', 'run')",
            "invariant_kernel.kernels.common.demo.ep_sm90": "",
            "invariant_kernel.kernels.common.demo.sm100_ep": "",
            # Non-matching caller module names (mirrors logprob/dispatch.py, moe/routing.py, qsa/backward/__init__.py)
            "invariant_kernel.kernels.common.logprob.dispatch": (
                "ArchDispatcher.from_convention('invariant_kernel.kernels.common.logprob', 'selected', 'launch')"
            ),
            "invariant_kernel.kernels.common.logprob.selected_sm90": "",
            "invariant_kernel.kernels.common.moe.routing": (
                "ArchDispatcher.from_convention(__package__ or 'invariant_kernel.kernels.common.moe', 'routing', 'run')"
            ),
            "invariant_kernel.kernels.common.moe.routing_sm90": "",
            "invariant_kernel.kernels.qwen38.qsa.backward": (
                "ArchDispatcher.from_convention('invariant_kernel.kernels.qwen38.qsa.backward', 'qsa_d256_backward', 'run')"
            ),
            "invariant_kernel.kernels.qwen38.qsa.backward.qsa_d256_backward_sm90": "",
            "invariant_kernel.kernels.common.demo.static_only": "def f(): pass",
            "invariant_kernel.kernels.common.demo.static_only_sm90": "",
            "invariant_kernel.kernels.common.demo.orphan": "",
        }
        edges = set(iter_dynamic_arch_edges(sources, get_source=sources.__getitem__))
        assert (ARCH_PROFILES_PKG, f"{ARCH_PROFILES_PKG}.sm100") in edges
        assert (ARCH_PROFILES_PKG, f"{ARCH_PROFILES_PKG}.sm103") in edges
        assert ("invariant_kernel.kernels.common.demo.ep", "invariant_kernel.kernels.common.demo.ep_sm90") in edges
        assert ("invariant_kernel.kernels.common.demo.ep", "invariant_kernel.kernels.common.demo.sm100_ep") in edges
        assert (
            "invariant_kernel.kernels.common.logprob.dispatch",
            "invariant_kernel.kernels.common.logprob.selected_sm90",
        ) in edges
        assert (
            "invariant_kernel.kernels.common.moe.routing",
            "invariant_kernel.kernels.common.moe.routing_sm90",
        ) in edges
        assert (
            "invariant_kernel.kernels.qwen38.qsa.backward",
            "invariant_kernel.kernels.qwen38.qsa.backward.qsa_d256_backward_sm90",
        ) in edges
        assert all("static_only_sm90" not in c and "orphan" not in c for _, c in edges)

    def test_conftest_arch_markers_and_cli_filter(self) -> None:
        import conftest as tests_conftest
        from invariant_kernel.kernels.common import arch

        class _Item:
            def __init__(self, name: str, marks: tuple[str, ...]) -> None:
                self.name = name
                self.path = REPO_ROOT / "tests" / "kernels" / f"{name}.py"
                self.fspath = str(self.path)
                self._marks = [SimpleNamespace(name=m) for m in marks]

            def iter_markers(self):
                return iter(self._marks)

            def add_marker(self, mark) -> None:
                self._marks.append(mark)

            @property
            def names(self) -> set[str]:
                return {m.name for m in self._marks}

        arch.register_arch_profile(arch.ArchProfile(90, (9, 0), "sm_90a", None, "Hopper/SM90", family="hopper"))
        try:
            ini_markers = ["sm100: existing"]
            fake_cfg = SimpleNamespace(
                getini=lambda k: ini_markers if k == "markers" else [],
                addinivalue_line=lambda k, v: ini_markers.append(v),
            )
            tests_conftest.pytest_configure(fake_cfg)
            reg_names = [line.split(":", 1)[0].strip() for line in ini_markers]
            assert reg_names.count("sm100") == 1
            assert {"sm90", "sm90_only", "hopper", "sm103", "blackwell"} <= set(reg_names)
            for m in ("blackwell", "hopper", "sm90", "sm100", "sm100_only", "sm103"):
                it = _Item(f"test_{m}_demo", (m,))
                tests_conftest.pytest_collection_modifyitems(None, [it])
                assert {"gpu", "kernel"} <= it.names

            def _filter(arch_opt: str) -> tuple[list[str], list[str]]:
                items = [
                    _Item("generic", ("gpu",)),
                    _Item("bw", ("blackwell",)),
                    _Item("b200", ("sm100",)),
                    _Item("b200_strict", ("sm100_only",)),
                    _Item("b300", ("sm103",)),
                    _Item("hp", ("hopper",)),
                    _Item("sm90", ("sm90",)),
                ]
                des: list[str] = []
                cfg = SimpleNamespace(
                    getoption=lambda k, default=None: arch_opt if k == "--arch" else default,
                    hook=SimpleNamespace(pytest_deselected=lambda items: des.extend(i.name for i in items)),
                )
                tests_conftest.pytest_collection_modifyitems(cfg, items)
                return [i.name for i in items], des

            assert _filter("sm103") == (["generic", "bw", "b200", "b300"], ["b200_strict", "hp", "sm90"])
            assert _filter("sm100") == (["generic", "bw", "b200", "b200_strict"], ["b300", "hp", "sm90"])
            assert _filter("sm90") == (["generic", "hp", "sm90"], ["bw", "b200", "b200_strict", "b300"])
            assert _filter("all")[1] == []
        finally:
            arch.unregister_arch_profile(90)

        # Compound markers use conjunctive subset semantics (never OR-intersection).
        def _filter_compound(arch_opt: str) -> tuple[list[str], list[str]]:
            items = [
                _Item("bw_b200_strict", ("blackwell", "sm100_only")),
                _Item("bw_b300", ("sm100", "sm103")),
            ]
            des: list[str] = []
            cfg = SimpleNamespace(
                getoption=lambda k, default=None: arch_opt if k == "--arch" else default,
                hook=SimpleNamespace(pytest_deselected=lambda items: des.extend(i.name for i in items)),
            )
            tests_conftest.pytest_collection_modifyitems(cfg, items)
            return [i.name for i in items], des

        assert _filter_compound("sm103") == (["bw_b300"], ["bw_b200_strict"])
        assert _filter_compound("sm100") == (["bw_b200_strict"], ["bw_b300"])

        # On a CPU-only host (sm_capability == (0, 0)), --arch auto must not deselect arch-marked tests.
        from invariant_kernel.kernels.common import arch as _ik_arch

        orig_cap = _ik_arch.sm_capability
        _ik_arch.sm_capability = lambda device=None: (0, 0)  # type: ignore[assignment]
        try:
            assert tests_conftest._resolve_applicable_arch_markers("auto") is None
            assert _filter("auto")[1] == []
        finally:
            _ik_arch.sm_capability = orig_cap  # type: ignore[assignment]

    def test_convention_dispatcher_supports_legacy_prefix_and_blocks_unregistered_sm(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import importlib
        import sys

        from invariant_kernel.kernels.common import arch, arch_dispatch

        pkg_root = tmp_path / "_ik_legacy_backend_pkg"
        pkg_root.mkdir()
        (pkg_root / "__init__.py").write_text("", encoding="utf-8")
        (pkg_root / "sm80_demo.py").write_text("def run(): return 80\n", encoding="utf-8")

        monkeypatch.syspath_prepend(str(tmp_path))
        importlib.invalidate_caches()
        disp = arch_dispatch.ArchDispatcher.from_convention("_ik_legacy_backend_pkg", "demo", "run")
        # Unregistered SM80 must fail closed even though sm80_demo.py exists on disk.
        with pytest.raises(arch.UnsupportedArchitectureError):
            disp.resolve(sm=80)

        arch.register_arch_profile(
            arch.ArchProfile(80, (8, 0), "sm_80", None, "Ampere/SM80", family="ampere")
        )
        try:
            assert 80 in arch_dispatch.probe_backend_sms("_ik_legacy_backend_pkg", "demo")
            assert disp.resolve(sm=80)() == 80
        finally:
            arch.unregister_arch_profile(80)
            for k in list(sys.modules):
                if k == "_ik_legacy_backend_pkg" or k.startswith("_ik_legacy_backend_pkg."):
                    sys.modules.pop(k, None)

    def test_require_model_supported_and_multi_gpu_guards(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from _shared import cuda as shared_cuda
        from invariant_kernel import support

        monkeypatch.setattr(shared_cuda.torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(support, "active_sm", lambda device=None: 103)
        assert shared_cuda.has_model_support("qwen35") is True
        shared_cuda.require_model_supported("qwen35")

        monkeypatch.setattr(support, "active_sm", lambda device=None: 90)
        assert shared_cuda.has_model_support("qwen35") is True
        shared_cuda.require_model_supported("qwen35")
        assert shared_cuda.has_model_support("inkling2") is True
        shared_cuda.require_model_supported("inkling2")
        assert shared_cuda.has_model_support("deepseek_v41") is True
        shared_cuda.require_model_supported("deepseek_v41")

        monkeypatch.setattr(support, "active_sm", lambda device=None: 80)
        assert shared_cuda.has_model_support("qwen35") is False
        with pytest.raises(pytest.skip.Exception, match="sm_80"):
            shared_cuda.require_model_supported("qwen35")


@pytest.mark.contract
class TestActiveArchAndBindOnceDispatcher:
    def test_active_sm_zero_torch_fork_invalidation_and_cpu_safety(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from invariant_kernel.kernels.common import arch

        # 1. Fresh subprocess: probe_cuda_sm_no_init / active_sm / active_arch_profile never import torch.
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "CUDA_VISIBLE_DEVICES": ""}
        code = (
            "import json, sys; "
            "from invariant_kernel.kernels.common.arch import active_sm, active_arch_profile, probe_cuda_sm_no_init; "
            "print(json.dumps({'probe': probe_cuda_sm_no_init(), 'sm': active_sm(), 'prof': active_arch_profile(), "
            "'torch': 'torch' in sys.modules}))"
        )
        out = subprocess.run([sys.executable, "-S", "-c", code], env=env, capture_output=True, text=True, check=True)
        assert json.loads(out.stdout.strip()) == {"probe": 0, "sm": 0, "prof": None, "torch": False}

        # 2. Pre-init NVML miss returning 0 must never permanently poison _ACTIVE_SM_CACHE.
        probe_val = 0
        monkeypatch.setattr(arch, "probe_cuda_sm_no_init", lambda _d=None: probe_val)
        arch.reset_active_arch()
        assert arch.active_sm("cuda:0") == 0
        probe_val = 103
        assert arch.active_sm("cuda:0") == 103

        # 3. Process-level cache hits once per pid/env and re-probes immediately after fork (pid change) or monkeypatch.
        calls = 0
        pid = 1001

        def _cap(_d=None):
            nonlocal calls
            calls += 1
            return (10, 0) if pid == 1001 else (10, 3)

        monkeypatch.setattr(arch, "sm_capability", _cap)
        monkeypatch.setattr(os, "getpid", lambda: pid)
        arch.reset_active_arch()
        assert arch.active_sm("cuda:0") == 100
        assert arch.active_sm("cuda:0") == 100
        assert calls == 1
        assert arch.active_arch_profile("cuda:0").arch_tag == "sm_100a"
        # Explicit CPU device never pollutes GPU cache.
        assert arch.active_sm("cpu") == 0 and arch.active_arch_profile("cpu") is None
        assert arch.active_sm("cuda:0") == 100 and calls == 1

        # Simulate fork into child process with a new PID.
        pid = 2002
        assert arch.active_sm("cuda:0") == 103
        assert calls == 2
        assert arch.active_arch_profile("cuda:0").arch_tag == "sm_103a"

    def test_arch_dispatcher_bind_once_hopper_plugin_and_lazy_import_isolation(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from invariant_kernel.kernels.common import arch, arch_dispatch

        # Build two synthetic lazy backend modules to verify Hopper never imports Blackwell and vice versa.
        pkg_dir = tmp_path / "_synthetic_arch_pkg"
        pkg_dir.mkdir()
        (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
        (pkg_dir / "linear_sm90.py").write_text(
            "IMPORTED_TAG = 'sm90'\ndef run(x): return ('sm90', x)\n", encoding="utf-8"
        )
        (pkg_dir / "sm100_linear.py").write_text(
            "IMPORTED_TAG = 'sm100'\ndef run(x): return ('sm100', x)\n", encoding="utf-8"
        )
        (pkg_dir / "decode_sm90.py").write_text(
            "def run(x): return ('decode_sm90', x)\n", encoding="utf-8"
        )
        monkeypatch.syspath_prepend(str(tmp_path))

        sm90_prof = arch.ArchProfile(
            sm=90,
            capability=(9, 0),
            arch_tag="sm_90a",
            fallback_sm=None,
            label="Hopper/SM90",
            family="hopper",
        )
        arch.register_arch_profile(sm90_prof)
        try:
            # 1. Explicit lazy by_sm + plugin register(90): SM90 never imports sm100_linear.
            disp = arch_dispatch.ArchDispatcher(
                name="demo.linear",
                by_sm={100: "_synthetic_arch_pkg.sm100_linear:run"},
                fallback=lambda x: ("cpu", x),
            )
            disp.register(90, "_synthetic_arch_pkg.linear_sm90:run")

            monkeypatch.setattr(arch, "sm_capability", lambda _d=None: (9, 0))
            assert disp.resolve("cuda:0")(7) == ("sm90", 7)
            assert "_synthetic_arch_pkg.linear_sm90" in sys.modules
            assert "_synthetic_arch_pkg.sm100_linear" not in sys.modules
            # CPU device hits fallback directly without replacing GPU bound function.
            assert disp.resolve("cpu")(3) == ("cpu", 3)
            assert disp.resolve("cuda:0")(8) == ("sm90", 8)

            # Switch to SM103 -> inherits SM100 via fallback_sm=100 and rebinds automatically.
            monkeypatch.setattr(arch, "sm_capability", lambda _d=None: (10, 3))
            assert disp.resolve("cuda:0")(9) == ("sm100", 9)
            assert "_synthetic_arch_pkg.sm100_linear" in sys.modules

            # 2. Convention routing via ArchDispatcher.from_convention (covers <op>_sm90 and legacy sm100_<op>).
            conv_lin = arch_dispatch.ArchDispatcher.from_convention("_synthetic_arch_pkg", "linear", "run")
            monkeypatch.setattr(arch, "sm_capability", lambda _d=None: (9, 0))
            assert conv_lin.resolve("cuda:0")(1) == ("sm90", 1)
            monkeypatch.setattr(arch, "sm_capability", lambda _d=None: (10, 3))
            assert conv_lin.resolve("cuda:0")(2) == ("sm100", 2)

            conv_dec = arch_dispatch.ArchDispatcher.from_convention("_synthetic_arch_pkg", "decode", "run")
            assert conv_dec.resolve(sm=90)(4) == ("decode_sm90", 4)
            with pytest.raises(arch.UnsupportedArchitectureError):
                conv_dec.resolve(sm=100)
        finally:
            arch.unregister_arch_profile(90)
            for mod_name in list(sys.modules):
                if mod_name.startswith("_synthetic_arch_pkg"):
                    sys.modules.pop(mod_name, None)

    def test_arch_dispatcher_fail_closed_multi_slot_and_future_sm110(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import invariant_kernel as ik
        from invariant_kernel import support
        from invariant_kernel.kernels.common import arch, arch_dispatch

        # 1. Public API minimalism: user-facing preflight & active_sm exported at root.
        assert ik.active_sm is arch.active_sm
        assert ik.check_support is support.check_support
        assert ik.UnsupportedArchitectureError is arch.UnsupportedArchitectureError

        # 2. Multi-device slot isolation, cpu_fallback vs CUDA fail-closed, and __call__ preserving device kwarg.
        def _cap_by_dev(dev=None):
            return (10, 3) if str(dev) == "cuda:1" else (10, 0)

        monkeypatch.setattr(arch, "sm_capability", _cap_by_dev)
        seen_kw: list[Any] = []
        disp = arch_dispatch.ArchDispatcher(
            name="demo.strict",
            by_sm={
                100: lambda x, *, device=None: (seen_kw.append(device), ("sm100", x))[1],
                103: lambda x, *, device=None: (seen_kw.append(device), ("sm103", x))[1],
            },
            cpu_fallback=lambda x, *, device=None: ("cpu", x),
        )
        assert disp(1, device="cuda:0") == ("sm100", 1)
        assert disp(2, device="cuda:1") == ("sm103", 2)
        assert disp(4) == ("sm100", 4)
        assert disp(5, device="cuda") == ("sm100", 5)
        assert seen_kw == ["cuda:0", "cuda:1", None, "cuda"]
        assert disp(3, device="cpu") == ("cpu", 3)
        # Unsupported CUDA SM (e.g. SM80/SM110) must fail closed, never silently hit cpu_fallback.
        with pytest.raises(arch.UnsupportedArchitectureError):
            disp.resolve(sm=80)
        with pytest.raises(arch.UnsupportedArchitectureError):
            disp.resolve(sm=110)

        # 3. Future SM110 architecture works with zero edits to arch.py or conftest.py.
        monkeypatch.setattr(arch, "sm_capability", lambda _d=None: (11, 0))
        monkeypatch.setattr(arch, "sm_count", lambda _d=None: 160)
        assert arch.cute_arch_tag("cuda:0") == "sm_110a"
        sm110 = arch.ArchProfile(
            sm=110,
            capability=(11, 0),
            arch_tag="sm_110a",
            fallback_sm=None,
            label="Future/SM110",
            family="rubin",
        )
        arch.register_arch_profile(sm110)
        try:
            from conftest import _all_arch_gpu_markers, _resolve_applicable_arch_markers

            assert {"sm110", "sm110_only", "rubin"} <= _all_arch_gpu_markers()
            assert _resolve_applicable_arch_markers("sm110") == frozenset({"sm110", "sm110_only", "rubin"})
        finally:
            arch.unregister_arch_profile(110)

        # 4. ArchDispatcher prefers exact-SM convention over fallback-SM by_sm entry.
        fn100 = lambda: 100
        fn103 = lambda: 103
        d_prec = arch_dispatch.ArchDispatcher.from_convention("demo.pkg", "op", "run", by_sm={100: fn100})
        monkeypatch.setattr(arch_dispatch, "_safe_find_spec", lambda name: object() if name == "demo.pkg.op_sm103" else None)
        monkeypatch.setattr(arch_dispatch.importlib, "import_module", lambda name: SimpleNamespace(run=fn103))
        assert d_prec.resolve(sm=103) is fn103

    def test_extra_facades_fail_closed_and_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from invariant_kernel import support, veomni as ik_veomni, vllm as ik_vllm

        monkeypatch.setattr(support, "active_sm", lambda device=None: 80)
        with pytest.raises(support.UnsupportedArchitectureError):
            ik_veomni.veomni_eager_ops_config("qwen35")
        with pytest.raises(support.UnsupportedArchitectureError):
            ik_veomni.veomni_eager_ops_config()
        with warnings.catch_warnings(record=True) as w_ve:
            warnings.simplefilter("always")
            assert ik_veomni.veomni_eager_ops_config("qwen35", on_unsupported="fallback") is None
            assert ik_veomni.veomni_eager_ops_config(on_unsupported="fallback") is None
        assert any("non-0-ULP" in str(x.message) for x in w_ve)

        with pytest.raises(support.UnsupportedArchitectureError):
            ik_vllm.vllm_runtime_env("qwen35")
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            fb_env = ik_vllm.vllm_runtime_env("qwen35", on_unsupported="fallback")
        assert fb_env["VLLM_BATCH_INVARIANT"] == "0"

        with pytest.raises(support.UnsupportedArchitectureError):
            with ik_veomni.veomni_fp32_param_context(SimpleNamespace(_invariant_kernel_profile="qwen35")):
                pass
        entered = False
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            with ik_veomni.veomni_fp32_param_context(
                SimpleNamespace(_invariant_kernel_profile="qwen35"), on_unsupported="fallback"
            ):
                entered = True
        assert entered is True

    def test_tier2_dispatchers_nvml_miss_and_dynamic_blackwell_sms(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from invariant_kernel import support
        from invariant_kernel.kernels.common import arch, arch_dispatch
        from invariant_kernel.kernels.common.linear import core as lin_core
        from invariant_kernel.kernels.common.moe import swiglu_backward as moe_swiglu_bwd
        from invariant_kernel.kernels.gemma4 import attention as g4_attn
        from invariant_kernel.kernels.qwen38.qsa import backward as qsa_bwd

        tier2_files = (
            "src/invariant_kernel/kernels/common/linear/core.py",
            "src/invariant_kernel/kernels/common/moe/routing.py",
            "src/invariant_kernel/kernels/common/moe/swiglu_backward.py",
            "src/invariant_kernel/kernels/common/logprob/dispatch.py",
            "src/invariant_kernel/kernels/qwen35/attention.py",
            "src/invariant_kernel/kernels/gemma4/attention/__init__.py",
            "src/invariant_kernel/kernels/qwen38/qsa/backward/__init__.py",
        )
        for rel in tier2_files:
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            assert "ArchDispatcher" in txt, f"Tier-2 domain {rel} must wire ArchDispatcher"

        sched_disp = lin_core.build_schedule_dispatcher(
            "demo", {(1, 1): ((1, "s100"),)}, dispatch_by_sm={103: {(1, 1): ((1, "s103"),)}}
        )
        assert sched_disp is not None
        for disp_obj in (
            sched_disp,
            lin_core._BF16_LINEAR_INTO_DISPATCH,
            lin_core._BF16_KTREE_LINEAR_INTO_DISPATCH,
            moe_swiglu_bwd._SWIGLU_BWD_DISPATCH,
            moe_swiglu_bwd._SWIGLU_BWD_FROM_STATE_DISPATCH,
            g4_attn._GEMMA4_VARLEN_DISPATCH,
            g4_attn._GEMMA4_VARLEN_PAGED_DISPATCH,
            g4_attn._GEMMA4_D512_BWD_DISPATCH,
            qsa_bwd._QSA_BWD_DISPATCH,
        ):
            assert frozenset({100, 103}) <= disp_obj.supported_sms()
            with pytest.raises(arch.UnsupportedArchitectureError):
                disp_obj.resolve(sm=80)

        # ArchDispatcher.resolve() must NOT poison _bound_attr_by_slot when pre-init NVML returns 0.
        sm_seq = iter((0, 103))
        monkeypatch.setattr(arch, "active_sm", lambda _d=None: next(sm_seq))
        fb_fn = lambda: "fallback"
        b300_fn = lambda: "b300"
        d_nvml = arch_dispatch.ArchDispatcher(name="nvml_miss_test", by_sm={103: b300_fn}, fallback=fb_fn)
        assert d_nvml.resolve("cuda:0") is fb_fn
        assert d_nvml._bound_attr_by_slot == {}
        assert d_nvml.resolve("cuda:0") is b300_fn
        bound_attr = d_nvml._bound_attr_by_slot.get(0)
        assert bound_attr is not None and getattr(d_nvml, bound_attr) is b300_fn

        # blackwell_sms() derives dynamically from arch_profiles/ and updates on plugin registration.
        assert frozenset({100, 103}) <= arch.blackwell_sms()
        sm105 = arch.ArchProfile(105, (10, 5), "sm_105a", 100, "Blackwell/SM105", "blackwell")
        arch.register_arch_profile(sm105)
        try:
            assert 105 in arch.blackwell_sms()
        finally:
            arch.unregister_arch_profile(105)
        assert 105 not in arch.blackwell_sms()

        # Family-scoped required_ops_by_family does not block a future Hopper SM90 plugin on Blackwell ops.
        assert "blackwell" in support.MODEL_SUPPORT_MATRIX["qwen35"].required_ops_by_family
        assert all("fa4" not in pkg for pkg, _ in support.MODEL_SUPPORT_MATRIX["qwen35"].required_ops)
        assert all("fa4" not in pkg for pkg, _ in support.MODEL_SUPPORT_MATRIX["gemma4"].required_ops)
        assert all("_cute" not in op for _, op in support.MODEL_SUPPORT_MATRIX["inkling2"].required_ops)

    def test_ops_and_integrations_l3_boundary_ast_guard(self) -> None:
        import ast

        src_root = REPO_ROOT / "src" / "invariant_kernel"
        forbidden_modules = (
            "invariant_kernel.kernels.common.moe.sm100_swiglu_backward",
            "invariant_kernel.kernels.gemma4.attention.bwd_sm100",
        )
        forbidden_selected = (
            "launch_sm100_selected_logprobs",
            "launch_sm100_tempered_selected_logprobs",
        )
        legacy_fa4_bwd_allow = {"src/invariant_kernel/integrations/transformers/qwen3_5/attention_backward.py"}
        violations: list[str] = []
        for sub_dir in (src_root / "ops", src_root / "integrations"):
            for py_file in sorted(sub_dir.rglob("*.py")):
                rel_posix = py_file.relative_to(REPO_ROOT).as_posix()
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.module:
                        if node.module in forbidden_modules:
                            violations.append(f"{rel_posix}:{node.lineno}: direct import from {node.module}")
                        elif node.module == "invariant_kernel.kernels.common.logprob.sm100_selected":
                            for alias in node.names:
                                if alias.name in forbidden_selected:
                                    violations.append(f"{rel_posix}:{node.lineno}: direct import {alias.name}")
                        elif (
                            node.module == "flash_attn.cute.interface"
                            and rel_posix not in legacy_fa4_bwd_allow
                            and any(a.name == "_flash_attn_bwd" for a in node.names)
                        ):
                            violations.append(f"{rel_posix}:{node.lineno}: direct _flash_attn_bwd import")
        assert not violations, "ops/integrations bypassed L3 ArchDispatcher:\n" + "\n".join(violations)
        for rel_lin in ("kernels/qwen38/linear.py", "kernels/gemma4/linear.py"):
            assert "sm100_core" not in (src_root / rel_lin).read_text(encoding="utf-8")

    def test_l1_capability_flags_l2_families_and_l3_linear_swiglu_contracts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from invariant_kernel import support
        from invariant_kernel.kernels.common import arch
        from invariant_kernel.kernels.common.linear import core as lin_core
        from invariant_kernel.kernels.common.moe import swiglu_backward as moe_swiglu_bwd

        for sm_val in (100, 103):
            prof = arch.get_arch_profile(sm_val)
            assert prof is not None and prof.supports_fp8_ue8m0 and prof.supports_fp8_backward and prof.supports_256b_ldst
        sm90_cap = arch.ArchProfile(90, (9, 0), "sm_90a", None, "Hopper/SM90", family="hopper")
        assert not (sm90_cap.supports_fp8_ue8m0 or sm90_cap.supports_fp8_backward or sm90_cap.supports_256b_ldst)
        sm105_cap = arch.ArchProfile(105, (10, 5), "sm_105a", 100, "Blackwell/SM105", family="blackwell")
        sm_empty_fam = arch.ArchProfile(120, (12, 0), "sm_120a", None, "EmptyFam", family="")
        arch.register_arch_profile(sm90_cap)
        arch.register_arch_profile(sm105_cap)
        arch.register_arch_profile(sm_empty_fam)
        try:
            monkeypatch.setattr(arch, "active_sm", lambda _d=None, **_kw: 90)
            assert arch.is_supported_sm() is True
            assert arch.supports_fp8_ue8m0(requested=True) is False
            assert arch.supports_fp8_backward(requested=True) is False
            assert arch.supports_256b_ldst(requested=True) is False
            # Unregistered SM (e.g. A100 SM80) must fail-closed (False), NOT mimic NVML miss.
            monkeypatch.setattr(arch, "active_sm", lambda _d=None, **_kw: 80)
            assert arch.is_supported_sm() is False
            assert arch.supports_fp8_ue8m0(requested=True) is False
            assert arch.supports_fp8_backward(requested=True) is False
            assert arch.supports_256b_ldst(requested=True) is False
            # Non-CUDA device ("cpu") must always return False even if active_sm returns 0.
            monkeypatch.setattr(arch, "active_sm", lambda _d=None, **_kw: 0)
            assert arch.supports_fp8_ue8m0("cpu", requested=True) is False
            assert arch.supports_fp8_backward("cpu", requested=True) is False
            assert arch.supports_256b_ldst("cpu", requested=True) is False
            # CUDA NVML miss (sm==0) preserves bool(requested) instead of silently turning off UE8M0.
            assert arch.is_supported_sm() is False
            assert arch.supports_fp8_ue8m0(requested=True) is True
            assert arch.supports_fp8_ue8m0(requested=False) is False
            assert arch.supports_fp8_backward(requested=True) is True
            assert arch.supports_256b_ldst(requested=True) is True

            # L2 supported_families merges explicit + family SMs, ignores empty family="",
            # updates dynamic Blackwell registration, and propagates into enforce_model_support(None, auto).
            fam_spec = support.ModelSupportSpec("demo", frozenset({100}), supported_families=frozenset({"hopper", ""}))
            assert fam_spec.resolved_supported_sms() == frozenset({90, 100})
            assert 120 not in fam_spec.resolved_supported_sms()
            assert support.check_support("qwen35", sm=105).supported is True
            assert support.enforce_model_support(None, sm=105).supported is True
            pure_hopper = support.ModelSupportSpec("pure_hopper_demo", frozenset(), supported_families=frozenset({"hopper"}))
            monkeypatch.setitem(support.MODEL_SUPPORT_MATRIX, "pure_hopper_demo", pure_hopper)
            assert support.enforce_model_support(None, sm=90).supported is True

            # L3 linear/core.py: bf16_linear_into / bf16_ktree_linear_into real dispatch & fail-closed checks.
            cuda_x = SimpleNamespace(is_cuda=True, device="cuda:0")
            cpu_x = SimpleNamespace(is_cuda=False, device="cpu")
            monkeypatch.setattr(arch, "active_sm", lambda _d=None, **_kw: 100)
            for fn in (lin_core.bf16_linear_into, lin_core.bf16_ktree_linear_into):
                with pytest.raises(ValueError, match="CUDA"):
                    fn(cpu_x, cpu_x, cpu_x)
                with pytest.raises(ValueError, match="sm100_fn"):
                    fn(cuda_x, cuda_x, cuda_x)
                with pytest.raises(TypeError, match="callable"):
                    fn(cuda_x, cuda_x, cuda_x, sm100_fn=123)
                seen: list[tuple[Any, ...]] = []
                assert fn(cuda_x, "w", "o", sm100_fn=lambda x, w, o, **kw: (seen.append((x, w, o, kw)), "ok")[1], alpha=2) == "ok"
                assert seen == [(cuda_x, "w", "o", {"alpha": 2})]
            arch.reset_active_arch()
            monkeypatch.setattr(arch, "active_sm", lambda _d=None, **_kw: 80)
            with pytest.raises(arch.UnsupportedArchitectureError):
                lin_core.bf16_linear_into(cuda_x, "w", "o", sm100_fn=lambda *a, **kw: None)
            with pytest.raises(arch.UnsupportedArchitectureError):
                lin_core.bf16_ktree_linear_into(cuda_x, "w", "o", sm100_fn=lambda *a, **kw: None)
            arch.reset_active_arch()

            # L3 moe/swiglu_backward.py: swiglu_limit validation, hot-path 0.0 omission,
            # SM100 non-zero NotImplementedError, and SM90 passthrough.
            def _fake_sm100_bwd(h, w13, w2, wt, go, ids, needs, *, dw13_dtype=None, dw2_dtype=None, token_chunk=None, direct_accumulation=True, expert_offset=0, act="swiglu", gate_softcap=None, up_softcap=None):
                return ("sm100",)

            def _fake_sm100_state(state, go, needs, *, dw_dtype=None, droute_dtype=None, release_state=False, act="swiglu", gate_softcap=None, up_softcap=None):
                return ("sm100_state",)

            sm90_calls: list[dict[str, Any]] = []
            def _fake_sm90_bwd(*args, **kwargs):
                sm90_calls.append(kwargs)
                return ("sm90",)

            monkeypatch.setattr(moe_swiglu_bwd._SWIGLU_BWD_DISPATCH, "resolve", lambda _dev: _fake_sm100_bwd)
            monkeypatch.setattr(moe_swiglu_bwd._SWIGLU_BWD_FROM_STATE_DISPATCH, "resolve", lambda _dev: _fake_sm100_state)
            assert moe_swiglu_bwd.swiglu_moe_backward(cuda_x, None, None, None, None, None, swiglu_limit=0.0) == ("sm100",)
            assert moe_swiglu_bwd.swiglu_moe_backward_from_state([cuda_x], None, swiglu_limit=0.0) == ("sm100_state",)
            for bad_lim in (-1.0, float("nan"), float("inf"), True):
                with pytest.raises(ValueError, match="swiglu_limit"):
                    moe_swiglu_bwd.swiglu_moe_backward(cuda_x, None, None, None, None, None, swiglu_limit=bad_lim)
                with pytest.raises(ValueError, match="swiglu_limit"):
                    moe_swiglu_bwd.swiglu_moe_backward_from_state([cuda_x], None, swiglu_limit=bad_lim)
            with pytest.raises(NotImplementedError, match="swiglu_limit"):
                moe_swiglu_bwd.swiglu_moe_backward(cuda_x, None, None, None, None, None, swiglu_limit=7.0)
            with pytest.raises(NotImplementedError, match="swiglu_limit"):
                moe_swiglu_bwd.swiglu_moe_backward_from_state([cuda_x], None, swiglu_limit=7.0)
            monkeypatch.setattr(moe_swiglu_bwd._SWIGLU_BWD_DISPATCH, "resolve", lambda _dev: _fake_sm90_bwd)
            monkeypatch.setattr(moe_swiglu_bwd._SWIGLU_BWD_FROM_STATE_DISPATCH, "resolve", lambda _dev: _fake_sm90_bwd)
            assert moe_swiglu_bwd.swiglu_moe_backward(cuda_x, None, None, None, None, None, swiglu_limit=7.0) == ("sm90",)
            assert moe_swiglu_bwd.swiglu_moe_backward_from_state([cuda_x], None, swiglu_limit=7.5) == ("sm90",)
            assert [c["swiglu_limit"] for c in sm90_calls] == [7.0, 7.5]

            # L4 tests/_shared/cuda.py: real behavioral check of has_supported_gpu / require_supported_gpu.
            from _shared import cuda as shared_cuda

            monkeypatch.setattr(shared_cuda.torch.cuda, "is_available", lambda: True)
            monkeypatch.setattr(arch, "is_supported_sm", lambda _d=None, **_kw: True)
            assert shared_cuda.has_supported_gpu() is True
            shared_cuda.require_supported_gpu()
            monkeypatch.setattr(arch, "is_supported_sm", lambda _d=None, **_kw: False)
            assert shared_cuda.has_supported_gpu() is False
            with pytest.raises(pytest.skip.Exception):
                shared_cuda.require_supported_gpu("no supported gpu")
        finally:
            arch.unregister_arch_profile(90)
            arch.unregister_arch_profile(105)
            arch.unregister_arch_profile(120)

    def test_transformers_loader_on_unsupported_and_ops_ordered_topk_guard(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import ast
        from invariant_kernel import support, transformers as ik_tf
        from invariant_kernel.kernels.common import arch
        from invariant_kernel.ops import _validation as ops_val

        tf_path = REPO_ROOT / "src" / "invariant_kernel" / "transformers.py"
        tf_tree = ast.parse(tf_path.read_text(encoding="utf-8"), filename=str(tf_path))
        load_fn = next(
            n for n in tf_tree.body if isinstance(n, ast.FunctionDef) and n.name == "_load_invariant_hf_model"
        )
        checked_calls = {
            "prepare_invariant_hf_load",
            "apply_invariant_kernel_to_qwen35",
            "apply_invariant_kernel_to_gemma4",
            "apply_invariant_kernel_to_glm5",
            "apply_invariant_kernel_to_inkling2",
            "apply_invariant_kernel_to_deepseek_v41",
            "apply_qwen4_fn",
        }
        seen_passthrough: set[str] = set()
        for node in ast.walk(load_fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "_apply_qwen4_family_hf", (
                    "_load_invariant_hf_model must route qwen38/qwen4_35b through public apply_invariant_kernel_to_*"
                )
                if node.func.id in checked_calls:
                    assert any(kw.arg == "on_unsupported" for kw in node.keywords), (
                        f"_load_invariant_hf_model missed on_unsupported passthrough to {node.func.id}"
                    )
                    seen_passthrough.add(node.func.id)
        assert seen_passthrough == checked_calls

        dummy_model = SimpleNamespace(parameters=lambda: iter(()))
        monkeypatch.setattr(support, "active_sm", lambda device=None: 80)
        for fn_name in (
            "apply_invariant_kernel_to_qwen35",
            "apply_invariant_kernel_to_gemma4",
            "apply_invariant_kernel_to_qwen38",
            "apply_invariant_kernel_to_qwen4_35b",
            "apply_invariant_kernel_to_glm5",
            "apply_invariant_kernel_to_inkling2",
            "apply_invariant_kernel_to_deepseek_v41",
        ):
            apply_fn = getattr(ik_tf, fn_name)
            with pytest.raises(support.UnsupportedArchitectureError):
                apply_fn(dummy_model, on_unsupported="strict")
            with warnings.catch_warnings(record=True) as w_apply:
                warnings.simplefilter("always")
                res = apply_fn(dummy_model, on_unsupported="fallback")
            assert res["applied"] is False and res["fallback"] is True
            assert any("non-0-ULP" in str(x.message) for x in w_apply)

        class _FakeCudaT:
            is_cuda = True
            device = "cuda:0"

        monkeypatch.setattr(ops_val, "torch", SimpleNamespace(Tensor=_FakeCudaT))
        monkeypatch.setattr(ops_val, "is_supported_sm", lambda _d=None: False)
        monkeypatch.setattr(ops_val, "active_sm", lambda _d=None: 80)
        with pytest.raises(arch.UnsupportedArchitectureError):
            ops_val._require_supported_cuda(_FakeCudaT(), "ordered_topk")
        monkeypatch.setattr(ops_val, "is_supported_sm", lambda _d=None: True)
        ops_val._require_supported_cuda(_FakeCudaT(), "ordered_topk")




