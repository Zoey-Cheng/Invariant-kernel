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
    def test_arch_profiles_auto_discovers_sm100_and_sm103(self) -> None:
        from invariant_kernel.kernels.common import arch

        profiles = arch.discover_arch_profiles(refresh=True)
        assert {100, 103} <= set(profiles)
        assert profiles[100].arch_tag == "sm_100a" and profiles[100].fallback_sm is None
        assert profiles[103].arch_tag == "sm_103a" and profiles[103].fallback_sm == 100
        assert arch.fallback_chain(103) == (103, 100)
        assert arch.fallback_chain(100) == (100,)
        assert arch.fallback_chain(80) == ()

    def test_probe_and_convention_dispatcher_plugin_registration_and_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from invariant_kernel.kernels.common import arch, arch_dispatch

        pkg, op = "invariant_kernel.kernels.common.linear", "core"
        assert {100, 103} <= set(arch_dispatch.probe_backend_sms(pkg, op))

        # New arch plugin registers dynamically without touching arch.py / device.py.
        sm90 = arch.ArchProfile(
            sm=90,
            capability=(9, 0),
            arch_tag="sm_90a",
            fallback_sm=None,
            label="Hopper/SM90",
            family="hopper",
        )
        disp = arch_dispatch.ArchDispatcher.from_convention(pkg, op, "run_deepgemm_nt_into")
        arch.register_arch_profile(sm90)
        try:
            assert 90 in arch.registered_sms() and 90 not in arch_dispatch.probe_backend_sms(pkg, op)
            with pytest.raises(arch.UnsupportedArchitectureError) as exc:
                disp.resolve(sm=90)
            assert exc.value.current_sm == 90 and {100, 103} <= set(exc.value.supported_sms)
        finally:
            arch.unregister_arch_profile(90)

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
        from invariant_kernel.kernels.common.arch_dispatch import probe_backend_sms
        from invariant_kernel.vllm import VALID_MODEL_PROFILES

        assert set(support.MODEL_SUPPORT_MATRIX) == set(VALID_MODEL_PROFILES)
        for profile, spec in support.MODEL_SUPPORT_MATRIX.items():
            assert spec.profile == profile
            for pkg, op in spec.required_ops:
                assert spec.supported_sms <= probe_backend_sms(pkg, op), f"Drift in {profile}: {pkg}.{op}"

    def test_support_module_zero_torch_fresh_subprocess(self) -> None:
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
        code = (
            "import json, sys; from invariant_kernel.support import check_support; "
            "print(json.dumps({'torch': 'torch' in sys.modules, "
            "'s100': check_support('qwen35', sm=100).supported, "
            "'s103': check_support('qwen35', sm=103).supported, "
            "'s90': check_support('qwen35', sm=90).supported}))"
        )
        out = subprocess.run([sys.executable, "-S", "-c", code], env=env, capture_output=True, text=True, check=True)
        payload = json.loads(out.stdout.strip())
        assert payload == {"torch": False, "s100": True, "s103": True, "s90": False}

    def test_check_support_and_single_arch_spec(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import invariant_kernel as ik
        from invariant_kernel import support

        assert ik.check_support("qwen35", sm=100).supported is True
        assert ik.check_support("Qwen/Qwen3.5-35B-A3B", sm=103).supported is True
        no_hopper = ik.check_support("qwen35", sm=90)
        assert not no_hopper.supported and no_hopper.supported_sms == (100, 103) and no_hopper.missing_ops

        b200_only = support.ModelSupportSpec(
            "community_b200_only", frozenset({100}), (("invariant_kernel.kernels.common.linear", "core"),)
        )
        monkeypatch.setitem(support.MODEL_SUPPORT_MATRIX, "community_b200_only", b200_only)
        assert ik.check_support("community_b200_only", sm=100).supported is True
        r103 = ik.check_support("community_b200_only", sm=103)
        assert not r103.supported and r103.supported_sms == (100,) and "supported_sms=(100,)" in r103.reason

    def test_enforce_policy_and_all_three_facades(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from invariant_kernel import support, transformers as ik_tf, veomni as ik_veomni, vllm as ik_vllm

        monkeypatch.setattr(support, "active_sm", lambda device=None: 90)
        monkeypatch.delenv(support.ON_UNSUPPORTED_ENV_VAR, raising=False)

        with pytest.raises(support.UnsupportedArchitectureError) as exc:
            support.enforce_model_support("qwen35", sm=90)
        assert isinstance(exc.value, RuntimeError) and "on_unsupported='fallback'" in str(exc.value)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            rep = support.enforce_model_support("qwen35", sm=90, on_unsupported="fallback")
        assert rep is not None and not rep.supported and any("non-0-ULP" in str(x.message) for x in w)

        monkeypatch.setenv(support.ON_UNSUPPORTED_ENV_VAR, "fallback")
        with warnings.catch_warnings(record=True) as w_env:
            warnings.simplefilter("always")
            assert support.enforce_model_support("qwen35", sm=90) is not None and len(w_env) == 1
        with pytest.raises(support.UnsupportedArchitectureError):
            support.enforce_model_support("qwen35", sm=90, on_unsupported="strict")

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

        arch.register_arch_profile(
            arch.ArchProfile(90, (9, 0), "sm_90a", None, "Hopper/SM90", family="hopper")
        )
        monkeypatch.setattr(dev_mod, "_device_index", lambda device=None: 0)
        monkeypatch.setattr(dev_mod, "effective_cuda_sm", lambda index=0: 90)
        monkeypatch.setattr(dev_mod.torch.cuda, "get_device_name", lambda index=0: "NVIDIA H100")
        try:
            with pytest.raises(arch.UnsupportedArchitectureError):
                dev_mod.require_supported_cuda_device()
            assert dev_mod.require_supported_cuda_device(allowed_sms=arch.registered_sms())["sm"] == 90
        finally:
            arch.unregister_arch_profile(90)

    def test_dynamic_reachability_handles_suffix_prefix_and_rejects_orphans(self) -> None:
        from _shared.arch_reachability import ARCH_PROFILES_PKG, iter_dynamic_arch_edges

        sources = {
            ARCH_PROFILES_PKG: "",
            f"{ARCH_PROFILES_PKG}.sm100": "",
            f"{ARCH_PROFILES_PKG}.sm103": "",
            "invariant_kernel.kernels.common.demo.ep": "ArchDispatcher.from_convention(__package__, 'ep', 'run')",
            "invariant_kernel.kernels.common.demo.ep_sm90": "",
            "invariant_kernel.kernels.common.demo.sm100_ep": "",
            "invariant_kernel.kernels.common.demo.static_only": "def f(): pass",
            "invariant_kernel.kernels.common.demo.static_only_sm90": "",
            "invariant_kernel.kernels.common.demo.orphan": "",
        }
        edges = set(iter_dynamic_arch_edges(sources, get_source=sources.__getitem__, require_resolve_backend=True))
        assert (ARCH_PROFILES_PKG, f"{ARCH_PROFILES_PKG}.sm100") in edges
        assert (ARCH_PROFILES_PKG, f"{ARCH_PROFILES_PKG}.sm103") in edges
        assert ("invariant_kernel.kernels.common.demo.ep", "invariant_kernel.kernels.common.demo.ep_sm90") in edges
        assert ("invariant_kernel.kernels.common.demo.ep", "invariant_kernel.kernels.common.demo.sm100_ep") in edges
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
        (pkg_root / "sm90_demo.py").write_text("def run(): return 90\n", encoding="utf-8")

        monkeypatch.syspath_prepend(str(tmp_path))
        importlib.invalidate_caches()
        disp = arch_dispatch.ArchDispatcher.from_convention("_ik_legacy_backend_pkg", "demo", "run")
        # Unregistered SM90 must fail closed even though sm90_demo.py exists on disk.
        with pytest.raises(arch.UnsupportedArchitectureError):
            disp.resolve(sm=90)

        arch.register_arch_profile(
            arch.ArchProfile(90, (9, 0), "sm_90a", None, "Hopper/SM90", family="hopper")
        )
        try:
            assert 90 in arch_dispatch.probe_backend_sms("_ik_legacy_backend_pkg", "demo")
            assert disp.resolve(sm=90)() == 90
        finally:
            arch.unregister_arch_profile(90)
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
        assert shared_cuda.has_model_support("qwen35") is False
        with pytest.raises(pytest.skip.Exception, match="sm_90"):
            shared_cuda.require_model_supported("qwen35")


@pytest.mark.contract
def test_impact_selector_arch_profiles_support_hub_and_dynamic_propagation(tmp_path: Path) -> None:
    from tools import impact_test_selector as its

    assert its.infer_target_backends(["src/invariant_kernel/kernels/common/arch_profiles/sm90.py"], requires_gpu_regression=True) == ("sm90",)
    assert its.infer_target_backends(["src/invariant_kernel/kernels/common/arch_profiles/sm103.py"], requires_gpu_regression=True) == ("sm103",)
    assert its.infer_target_backends(["src/invariant_kernel/kernels/common/arch_profiles/sm100.py"], requires_gpu_regression=True) == ("sm100", "sm103")

    supported = its._load_model_supported_backends(REPO_ROOT)
    assert set(supported) == set(its.MODEL_FAMILIES) and supported["qwen35"] == ("sm100", "sm103")
    assert its.compute_model_backend_matrix(
        ("qwen35", "b200_only"), its.BACKEND_QUEUES, {"qwen35": ("sm100", "sm103"), "b200_only": ("sm100",)}
    ) == {"qwen35": ("sm100", "sm103"), "b200_only": ("sm100",)}

    rep_sm103 = its.analyze_impact(REPO_ROOT, ["src/invariant_kernel/kernels/common/arch_profiles/sm103.py"])
    assert len(rep_sm103.affected_models) == len(its.MODEL_FAMILIES) and rep_sm103.target_backends == ("sm103",)

    rep_sup = its.analyze_impact(REPO_ROOT, ["src/invariant_kernel/support.py"])
    assert set(rep_sup.affected_models) == set(its.MODEL_FAMILIES)
    assert rep_sup.touched_vllm and rep_sup.touched_trainer_integrations
    assert {"vllm", "trainer"} <= set(rep_sup.layer1_gpu_tests) and "layer3_standalone" in rep_sup.commands
    assert "Model-backend matrix:" in its.format_text_report(rep_sup)

    # Dynamic convention backend propagates to dependent models without static import.
    for sub in ("src/invariant_kernel/kernels/common/demo", "src/invariant_kernel/kernels/qwen35", "tests/kernels"):
        (tmp_path / sub).mkdir(parents=True)
    (tmp_path / "src/invariant_kernel/__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "src/invariant_kernel/kernels/common/demo/__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "src/invariant_kernel/kernels/common/demo/ep.py").write_text(
        "from invariant_kernel.kernels.common.arch_dispatch import ArchDispatcher\n"
        "run = ArchDispatcher.from_convention(__package__, 'ep', 'run')\n",
        encoding="utf-8",
    )
    (tmp_path / "src/invariant_kernel/kernels/common/demo/ep_sm90.py").write_text("def run(): return 90\n", encoding="utf-8")
    (tmp_path / "src/invariant_kernel/kernels/qwen35/moe_block.py").write_text(
        "from invariant_kernel.kernels.common.demo import ep\n", encoding="utf-8"
    )
    (tmp_path / "tests/kernels/test_qwen35_demo_ep.py").write_text(
        "import pytest\nfrom invariant_kernel.kernels.qwen35 import moe_block\n@pytest.mark.sm90\ndef test_ep(): assert moe_block\n",
        encoding="utf-8",
    )
    rep = its.analyze_impact(tmp_path, ["src/invariant_kernel/kernels/common/demo/ep_sm90.py"])
    assert "invariant_kernel.kernels.common.demo.ep" in rep.reachable_src_modules
    assert "qwen35" in rep.affected_models and "tests/kernels/test_qwen35_demo_ep.py" in rep.layer1_marked_gpu_files
    assert rep.target_backends == ("sm90",)


@pytest.mark.contract
class TestActiveArchAndBindOnceDispatcher:
    def test_active_sm_zero_torch_fork_invalidation_and_cpu_safety(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from invariant_kernel.kernels.common import arch

        # 1. Fresh subprocess: importing arch and calling active_sm() / active_arch_profile() never imports torch.
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "CUDA_VISIBLE_DEVICES": ""}
        code = (
            "import json, sys; "
            "from invariant_kernel.kernels.common.arch import active_sm, active_arch_profile; "
            "print(json.dumps({'sm': active_sm(), 'prof': active_arch_profile(), "
            "'torch': 'torch' in sys.modules}))"
        )
        out = subprocess.run([sys.executable, "-S", "-c", code], env=env, capture_output=True, text=True, check=True)
        assert json.loads(out.stdout.strip()) == {"sm": 0, "prof": None, "torch": False}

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

    def test_arch_dispatcher_fail_closed_multi_slot_and_future_sm110_zero_framework_edit(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import invariant_kernel as ik
        from invariant_kernel import support, veomni as ik_veomni
        from invariant_kernel.kernels.common import arch, arch_dispatch
        from tools import impact_test_selector as its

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
        # Unsupported CUDA SM (e.g. SM90/SM110) must fail closed, never silently hit cpu_fallback.
        with pytest.raises(arch.UnsupportedArchitectureError):
            disp.resolve(sm=90)
        with pytest.raises(arch.UnsupportedArchitectureError):
            disp.resolve(sm=110)

        # 3. Future SM110 architecture works with zero edits to arch.py, conftest.py, or impact_test_selector.py.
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

        # 4. impact_test_selector dynamically discovers sm110 profile, cute_sm90_*, and lazy 'pkg.mod:attr' edges.
        for sub in (
            "src/invariant_kernel/kernels/common/arch_profiles",
            "src/invariant_kernel/kernels/common/demo",
            "src/invariant_kernel/kernels/qwen35",
            "tests/kernels",
        ):
            (tmp_path / sub).mkdir(parents=True)
        (tmp_path / "src/invariant_kernel/__init__.py").write_text("", encoding="utf-8")
        (tmp_path / "src/invariant_kernel/kernels/common/arch_profiles/sm110.py").write_text(
            "PROFILE = ArchProfile(sm=110, capability=(11, 0), arch_tag='sm_110a', fallback_sm=None, label='SM110', family='rubin')\n",
            encoding="utf-8",
        )
        assert "sm110" in its.infer_target_backends(
            ["src/invariant_kernel/kernels/common/arch_profiles/sm110.py"],
            requires_gpu_regression=True,
            repo_root=tmp_path,
        )
        rep_sm110 = its.analyze_impact(
            tmp_path, ["src/invariant_kernel/kernels/common/arch_profiles/sm110.py"]
        )
        assert "sm110" in rep_sm110.target_backends
        (tmp_path / "src/invariant_kernel/kernels/common/demo/__init__.py").write_text("", encoding="utf-8")
        (tmp_path / "src/invariant_kernel/kernels/common/demo/op.py").write_text(
            "from invariant_kernel.kernels.common.arch import ArchDispatcher\n"
            "D = ArchDispatcher('d', by_sm={90: 'invariant_kernel.kernels.common.demo.lazy_sm90:run'})\n",
            encoding="utf-8",
        )
        (tmp_path / "src/invariant_kernel/kernels/common/demo/lazy_sm90.py").write_text("def run(): return 90\n", encoding="utf-8")
        (tmp_path / "src/invariant_kernel/kernels/qwen35/block.py").write_text(
            "from invariant_kernel.kernels.common.demo import op\n", encoding="utf-8"
        )
        rep_lazy = its.analyze_impact(tmp_path, ["src/invariant_kernel/kernels/common/demo/lazy_sm90.py"])
        assert "invariant_kernel.kernels.common.demo.op" in rep_lazy.reachable_src_modules
        assert "qwen35" in rep_lazy.affected_models and rep_lazy.target_backends == ("sm90",)

        # 5. veomni_eager_ops_config (both explicit model and default model="auto"),
        #    vllm_runtime_env, and veomni_fp32_param_context enforce support fail-closed.
        monkeypatch.setattr(support, "active_sm", lambda device=None: 90)
        with pytest.raises(support.UnsupportedArchitectureError):
            ik_veomni.veomni_eager_ops_config("qwen35")
        with pytest.raises(support.UnsupportedArchitectureError):
            ik_veomni.veomni_eager_ops_config()
        with warnings.catch_warnings(record=True) as w_ve:
            warnings.simplefilter("always")
            assert ik_veomni.veomni_eager_ops_config("qwen35", on_unsupported="fallback") is None
            assert ik_veomni.veomni_eager_ops_config(on_unsupported="fallback") is None
        assert any("non-0-ULP" in str(x.message) for x in w_ve)

        from invariant_kernel import vllm as ik_vllm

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

        # 6. Dynamic SM110+ GPU marker/family detection, docstring non-leak, and all-models contracts hygiene.
        m_110, _ = its._inspect_test_gpu_flags(
            "@pytest.mark.sm110\ndef test_x(): pass\n",
            extra_family_markers=frozenset({"rubin"}),
        )
        m_fam, _ = its._inspect_test_gpu_flags(
            "@pytest.mark.rubin\ndef test_x(): pass\n",
            extra_family_markers=frozenset({"rubin"}),
        )
        _, g_110 = its._inspect_test_gpu_flags("def test_x():\n    require_sm110()\n")
        assert m_110 and m_fam and g_110
        assert "sm90" not in its.infer_target_backends(
            ["src/invariant_kernel/kernels/gdn/sm100_backward.py"],
            requires_gpu_regression=True,
            repo_root=REPO_ROOT,
        )
        all_rep = its.analyze_all_models(REPO_ROOT)
        assert "tests/contracts/test_arch_support_contracts.py" not in all_rep.layer1_gpu_tests.get("contracts", ())

        # 7. ArchDispatcher prefers exact-SM convention over fallback-SM by_sm entry.
        from invariant_kernel.kernels.common import arch_dispatch

        fn100 = lambda: 100
        fn103 = lambda: 103
        d_prec = arch_dispatch.ArchDispatcher.from_convention("demo.pkg", "op", "run", by_sm={100: fn100})
        monkeypatch.setattr(arch_dispatch, "_safe_find_spec", lambda name: object() if name == "demo.pkg.op_sm103" else None)
        monkeypatch.setattr(arch_dispatch.importlib, "import_module", lambda name: SimpleNamespace(run=fn103))
        assert d_prec.resolve(sm=103) is fn103

        # 8. All 6 Tier-2 hardware-forked operator domains expose arch-neutral ArchDispatcher entrypoints.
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

        # Pure-Python lazy Tier-2 entrypoints stay zero-torch & fail closed on unregistered SM.
        from invariant_kernel.kernels.common.linear import core as lin_core
        from invariant_kernel.kernels.common.moe import swiglu_backward as moe_swiglu_bwd
        from invariant_kernel.kernels.gemma4 import attention as g4_attn
        from invariant_kernel.kernels.qwen38.qsa import backward as qsa_bwd

        assert lin_core._LINEAR_CORE_DISPATCH.supported_sms() == frozenset({100, 103})
        assert moe_swiglu_bwd._SWIGLU_BWD_DISPATCH.supported_sms() == frozenset({100, 103})
        assert moe_swiglu_bwd._SWIGLU_BWD_FROM_STATE_DISPATCH.supported_sms() == frozenset({100, 103})
        assert g4_attn._GEMMA4_VARLEN_DISPATCH.supported_sms() == frozenset({100, 103})
        assert g4_attn._GEMMA4_VARLEN_PAGED_DISPATCH.supported_sms() == frozenset({100, 103})
        assert qsa_bwd._QSA_BWD_DISPATCH.supported_sms() == frozenset({100, 103})
        for disp_obj in (
            lin_core._LINEAR_CORE_DISPATCH,
            moe_swiglu_bwd._SWIGLU_BWD_DISPATCH,
            g4_attn._GEMMA4_VARLEN_DISPATCH,
            qsa_bwd._QSA_BWD_DISPATCH,
        ):
            with pytest.raises(arch.UnsupportedArchitectureError):
                disp_obj.resolve(sm=90)




