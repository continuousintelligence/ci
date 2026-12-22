"""Automatic CPU dispatch, portable fallbacks and numerical accuracy for the native scan."""

import json
import os
import subprocess
from unittest.mock import Mock

import pytest
import torch

from continuousintelligence import load_model
from continuousintelligence.ci_proto import _cpu
from continuousintelligence.ci_proto._mamba import Mamba3, Mamba3Reference
from continuousintelligence.ci_proto._model import Model


@pytest.mark.parametrize(
    ("system", "machine", "compiler", "filename", "flags"),
    [
        ("Windows", "AMD64", "clang++", "scan.dll", ["-shared", "-march=native"]),
        ("Darwin", "arm64", "c++", "scan.dylib", ["-dynamiclib"]),
        ("Darwin", "x86_64", "c++", "scan.dylib", ["-dynamiclib", "-march=native"]),
    ],
)
def test_native_build_settings(system, machine, compiler, filename, flags, monkeypatch):
    monkeypatch.setattr(_cpu.platform, "system", lambda: system)
    monkeypatch.setattr(_cpu.platform, "machine", lambda: machine)
    assert _cpu._supported_cpu()
    default, output, options = _cpu._build_settings()
    assert (default, output) == (compiler, filename)
    assert set(flags) <= set(options)
    assert "-fopenmp" not in options
    assert not any(option.startswith("-mavx512") for option in options)


@pytest.mark.parametrize("system", ["Linux", "Windows", "FreeBSD"])
def test_unsupported_cpu_never_compiles(system, monkeypatch):
    monkeypatch.setattr(_cpu.platform, "system", lambda: system)
    monkeypatch.setattr(_cpu.platform, "machine", lambda: "arm64")
    build = Mock(side_effect=AssertionError("unexpected native build"))
    monkeypatch.setattr(_cpu.subprocess, "run", build)
    assert _cpu._library.__wrapped__() is None
    build.assert_not_called()


def test_windows_finds_visual_studio_or_uses_explicit_compiler(monkeypatch, tmp_path):
    monkeypatch.setattr(_cpu.platform, "system", lambda: "Windows")
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path))
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    fallback = tmp_path / "clang++.exe"
    fallback.touch()
    fallback.chmod(0o755)
    compiler = tmp_path / "Visual Studio" / "clang++.exe"
    compiler.parent.mkdir()
    compiler.touch()
    locate = Mock(return_value=Mock(stdout=f"{compiler}\r\n"))
    monkeypatch.setattr(_cpu.subprocess, "run", locate)
    assert _cpu._compiler("clang++") == str(compiler)
    monkeypatch.setenv("CXX", str(fallback))
    assert _cpu._compiler("clang++") == str(fallback)
    locate.assert_called_once()
    monkeypatch.delenv("CXX")
    locate.side_effect = FileNotFoundError
    assert _cpu._compiler("clang++") == str(fallback)


@pytest.mark.parametrize("override", [None, "custom-clang", "custom-clang.exe"])
def test_windows_searches_only_absolute_path_entries(monkeypatch, tmp_path, override):
    monkeypatch.setattr(_cpu.platform, "system", lambda: "Windows")
    monkeypatch.delenv("ProgramFiles(x86)", raising=False)
    monkeypatch.delenv("CXX", raising=False)
    if override:
        monkeypatch.setenv("CXX", override)
    filename = "custom-clang.exe" if override else "clang++.exe"
    monkeypatch.chdir(tmp_path)
    (tmp_path / filename).touch()
    directory = tmp_path / "Program Files"
    directory.mkdir()
    compiler = directory / filename
    compiler.touch()
    monkeypatch.setenv("PATH", os.pathsep.join(["", ".", "Program Files", str(directory)]))
    assert _cpu._compiler("clang++") == str(compiler)
    monkeypatch.setenv("PATH", os.pathsep.join(["", ".", "Program Files"]))
    assert _cpu._compiler("clang++") is None


@pytest.mark.parametrize(
    "failure",
    [
        FileNotFoundError(),
        subprocess.CalledProcessError(1, "xcode-select"),
        subprocess.TimeoutExpired("xcode-select", 5),
        None,
    ],
)
def test_macos_skips_compiler_shim_without_developer_tools(monkeypatch, failure):
    monkeypatch.setattr(_cpu.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(_cpu.platform, "machine", lambda: "arm64")
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setattr(_cpu.shutil, "which", lambda name: "/usr/bin/c++")
    run = Mock(side_effect=failure, return_value=Mock(stdout=b"\n"))
    monkeypatch.setattr(_cpu.subprocess, "run", run)
    assert _cpu._library.__wrapped__() is None
    run.assert_called_once()
    assert run.call_args.args[0] == ["/usr/bin/xcode-select", "--print-path"]


def test_macos_uses_configured_tools_and_respects_custom_compilers(monkeypatch):
    monkeypatch.setattr(_cpu.platform, "system", lambda: "Darwin")
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setattr(
        _cpu.shutil, "which", lambda name: "/usr/bin/c++" if name == "c++" else name
    )
    run = Mock(return_value=Mock(stdout=b"/Library/Developer/CommandLineTools\n"))
    monkeypatch.setattr(_cpu.subprocess, "run", run)
    assert _cpu._compiler("c++") == "/usr/bin/c++"
    run.assert_called_once()
    monkeypatch.setenv("CXX", "/opt/llvm/bin/clang++")
    assert _cpu._compiler("c++") == "/opt/llvm/bin/clang++"
    run.assert_called_once()


@pytest.fixture
def cell():
    """The released MIMO geometry with non-trivial rank weights but no checkpoint."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        block = Mamba3(640, d_state=128, headdim=64, is_mimo=True, mimo_rank=4).eval()
        with torch.no_grad():
            for name in ("mimo_x", "mimo_z", "mimo_o", "B_bias", "C_bias", "D"):
                getattr(block, name).normal_()
        yield block


def test_ineligible_models_never_compile(release_files, monkeypatch):
    build = Mock(side_effect=AssertionError("unexpected native build"))
    monkeypatch.setattr(_cpu, "_library", build)
    for bf16 in (True, False):
        model = load_model(*release_files, device="cpu", tta_overrides={"bfloat16": bf16})
        assert model.backend == "torch"
    build.assert_not_called()


@pytest.mark.parametrize("reason", ["cpu", "compiler", "build", "timeout"])
def test_unavailable_native_library_falls_back(reason, monkeypatch):
    monkeypatch.setattr(_cpu, "_supported_cpu", lambda: reason != "cpu")
    monkeypatch.setattr(_cpu, "_compiler", lambda name: None if reason == "compiler" else name)
    error = (
        subprocess.TimeoutExpired("c++", 30)
        if reason == "timeout"
        else subprocess.CalledProcessError(1, "c++")
    )
    run = Mock(side_effect=error)
    monkeypatch.setattr(_cpu.subprocess, "run", run)
    # Bypass the process cache without replacing a real, already loaded library.
    assert _cpu._library.__wrapped__() is None
    assert run.call_count == int(reason in ("build", "timeout"))


def test_missing_scan_symbol_falls_back(monkeypatch):
    """A successful build can still hide the entry point with -fvisibility=hidden."""
    monkeypatch.setattr(_cpu, "_supported_cpu", lambda: True)
    monkeypatch.setattr(_cpu, "_compiler", lambda name: name)
    monkeypatch.setattr(_cpu.subprocess, "run", Mock())
    load = Mock(return_value=object())
    monkeypatch.setattr(_cpu.ctypes, "CDLL", load)
    assert _cpu._library.__wrapped__() is None
    load.assert_called_once()


def test_native_workspace_failure_uses_reference(cell, monkeypatch):
    lib = Mock()
    lib.ci_mamba3_scan.return_value = False
    monkeypatch.setattr(_cpu, "_library", lambda: lib)
    _cpu.configure_backend(cell)
    assert cell.backend == "mamba3_cpu"
    x = torch.randn(1, 3, 640)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.equal(cell(x), Mamba3Reference.forward(cell, x))
    lib.ci_mamba3_scan.assert_called_once()


def test_training_gradients_and_float32_use_reference(cell, monkeypatch):
    cell.fused_cpu = True
    monkeypatch.setattr(
        _cpu, "_library", Mock(side_effect=AssertionError("unexpected native call"))
    )
    x = torch.randn(1, 3, 640)
    with torch.no_grad():
        assert torch.equal(cell(x), Mamba3Reference.forward(cell, x))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert cell(x).requires_grad
        cell.train()
        with torch.no_grad():
            assert torch.equal(cell(x), Mamba3Reference.forward(cell, x))


def _assert_bf16_close(actual, expected):
    """Use the same relative RMS error limit as the fused CUDA BF16 cell."""
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    error = (actual.float() - expected.float()).norm()
    assert error <= 0.01 * expected.float().norm()


@pytest.fixture
def native_scan(monkeypatch, caplog):
    """Fail accuracy tests if the native scan silently falls back to PyTorch."""
    monkeypatch.delenv("CONTINUOUSINTELLIGENCE_DISABLE_CPU_KERNEL", raising=False)
    caplog.set_level("DEBUG", logger=_cpu.__name__)
    lib = _cpu._library()
    if lib is None:
        if os.environ.get("CI_REQUIRE_CPU_SCAN") == "1":
            pytest.fail("This runner must build and load the native CPU scan")
        pytest.skip("Native CPU scan unavailable")
    scan = lib.ci_mamba3_scan

    def checked(*args):
        ok = scan(*args)
        assert ok, "Native scan failed and would fall back to PyTorch"
        return ok

    spy = Mock(side_effect=checked)
    monkeypatch.setattr(lib, "ci_mamba3_scan", spy)
    return spy


def test_fused_cpu_without_onednn(cell, native_scan, monkeypatch):
    """Exercise a reference path that can accumulate BF16 products in a different order."""
    monkeypatch.setattr(torch.backends.mkldnn, "enabled", False)
    _cpu.configure_backend(cell)
    assert cell.fused_cpu
    x = torch.randn(22, 12, 640)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        expected = Mamba3Reference.forward(cell, x)
        _assert_bf16_close(cell(x), expected)
    native_scan.assert_called_once()


def test_fused_cpu_matches_reference_and_reuses_library(cell, native_scan):
    """Cover single series, longer sequences and covariate/augmentation batches."""
    _cpu.configure_backend(cell)
    assert cell.backend == "mamba3_cpu"
    lib = _cpu._library()
    cases = [(1, 3), (9, 17), (15, 138), (16, 5), (17, 7), (30, 7), (34, 7), (51, 7), (102, 7)]
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        for batch, length in cases:
            x = torch.randn(batch, length, 640)
            expected = Mamba3Reference.forward(cell, x)
            _assert_bf16_close(cell(x), expected)
    assert _cpu._library() is lib
    assert native_scan.call_count == len(cases)


def test_scan_is_identical_across_worker_counts(cell, native_scan, monkeypatch):
    """Exercise the pooled path even on single-core runners, including uneven work."""
    _cpu.configure_backend(cell)
    x = torch.randn(1, 5, 640)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
        expected = cell(x)
        monkeypatch.setattr(torch, "get_num_threads", lambda: 3)
        for _ in range(2):
            assert torch.equal(cell(x), expected)
    assert [call.args[3] for call in native_scan.call_args_list] == [1, 3, 3]


@pytest.fixture
def cpu_checkpoint(release_files):
    """One full-size Mamba block with BF16 enabled like the released checkpoint."""
    path, tta = release_files
    tta.write_text(json.dumps(json.loads(tta.read_text()) | {"bfloat16": True}))
    payload = torch.load(path, weights_only=True)
    config = payload["hyper_parameters"]["model"]
    config["embedding_dim"] = 640
    config["stack_config"]["templates"]["mamba"]["time_mixer"].update(
        num_heads=20, mamba_rank=4, mamba_state_dim=128
    )
    payload["state_dict"] = Model(config).state_dict()
    torch.save(payload, path)
    return path, tta


def test_float32_cpu_fallback_loads_weights_once(cpu_checkpoint, monkeypatch):
    monkeypatch.delenv("CONTINUOUSINTELLIGENCE_DISABLE_CPU_KERNEL", raising=False)
    library = Mock(return_value=None)
    monkeypatch.setattr(_cpu, "_library", library)
    read = Mock(wraps=torch.load)
    monkeypatch.setattr(torch, "load", read)
    overrides = {"tta_sign_flip": False}
    model = load_model(*cpu_checkpoint, device="cpu", tta_overrides=overrides)
    library.assert_called_once()
    read.assert_called_once()
    assert model.backend == "torch"
    assert model._tta["bfloat16"] is False
    assert model._tta["tta_sign_flip"] is False
    assert overrides == {"tta_sign_flip": False}


@pytest.mark.parametrize("disabled", [True, False])
def test_lazy_long_model_keeps_cpu_kernel_setting(cpu_checkpoint, monkeypatch, disabled):
    path, tta = cpu_checkpoint
    bundle = tta.parent
    path.rename(bundle / "model.ckpt")
    (bundle / "model-long.ckpt").hardlink_to(bundle / "model.ckpt")
    library = Mock(return_value=object())
    monkeypatch.setattr(_cpu, "_library", library)
    flag = "CONTINUOUSINTELLIGENCE_DISABLE_CPU_KERNEL"
    if disabled:
        monkeypatch.setenv(flag, "1")
    else:
        monkeypatch.delenv(flag, raising=False)
    model = load_model(bundle, device="cpu")
    assert model.backend == ("torch" if disabled else "mamba3_cpu")
    assert model._tta["bfloat16"] is (not disabled)

    if disabled:
        monkeypatch.delenv(flag)
    else:
        monkeypatch.setenv(flag, "1")
    assert model._long_model().backend == model.backend
    assert model._long_model()._tta["bfloat16"] == model._tta["bfloat16"]
    if disabled:
        library.assert_not_called()


def test_loader_selects_cpu_scan_and_preserves_forecast_accuracy(
    cpu_checkpoint, monkeypatch, native_scan
):
    """Exercise the public API with sign flip, covariates and a single full-size Mamba block."""
    path, tta = cpu_checkpoint

    monkeypatch.setenv("CONTINUOUSINTELLIGENCE_DISABLE_CPU_KERNEL", "1")
    portable = load_model(path, tta, device="cpu", tta_overrides={"bfloat16": True})
    assert portable.backend == "torch"
    monkeypatch.delenv("CONTINUOUSINTELLIGENCE_DISABLE_CPU_KERNEL")
    assert load_model(path, tta, device="cpu", tta_overrides={"bfloat16": False}).backend == "torch"
    fused = load_model(path, tta, device="cpu")
    assert fused._tta == portable._tta and fused._tta["tta_sign_flip"]
    assert fused.backend == "mamba3_cpu"
    history = torch.randn(1, 13)
    known = torch.randn(2, 18)
    expected = portable.forecast(history, horizon=5, future_covariates=known)
    native_scan.reset_mock()

    # A stream on the same model needs continuation state. Batch scans must stay enabled.
    stream = fused.stream(history[:, :-4])
    stream.update(history[:, -4:])
    assert stream.backend == "torch"
    assert stream.forecast(horizon=5).isfinite().all()
    native_scan.assert_not_called()
    assert fused.backend == "mamba3_cpu"
    actual = fused.forecast(history, horizon=5, future_covariates=known)
    native_scan.assert_called_once()
    _assert_bf16_close(actual, expected)
