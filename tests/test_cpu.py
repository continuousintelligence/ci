"""Automatic CPU dispatch, portable fallbacks and numerical parity for the native scan."""

import subprocess
from unittest.mock import Mock

import pytest
import torch

from continuousintelligence import load_model
from continuousintelligence.ci_proto import _cpu
from continuousintelligence.ci_proto._mamba import Mamba3, Mamba3Reference
from continuousintelligence.ci_proto._model import Model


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


def test_ineligible_models_never_compile(release_files, cell, monkeypatch):
    build = Mock(side_effect=AssertionError("unexpected native build"))
    monkeypatch.setattr(_cpu, "_library", build)
    for bf16 in (True, False):
        model = load_model(*release_files, device="cpu", tta_overrides={"bfloat16": bf16})
        assert model.backend == "torch"
    monkeypatch.setenv("CONTINUOUSINTELLIGENCE_DISABLE_CPU_KERNEL", "1")
    _cpu.configure_backend(cell)
    assert cell.backend == "torch" and not cell.fused_cpu
    build.assert_not_called()


@pytest.mark.parametrize("reason", ["cpu", "compiler", "build", "timeout"])
def test_unavailable_native_library_falls_back(reason, monkeypatch):
    monkeypatch.setattr(_cpu, "_supported_cpu", lambda: reason != "cpu")
    monkeypatch.setattr(_cpu.shutil, "which", lambda name: None if reason == "compiler" else name)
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


def test_unrecognised_arithmetic_uses_reference(cell, monkeypatch):
    monkeypatch.setattr(_cpu, "_library", object)
    monkeypatch.setattr(_cpu, "_compatible", lambda: False)
    _cpu.configure_backend(cell)
    assert cell.backend == "torch"
    monkeypatch.delenv("CONTINUOUSINTELLIGENCE_DISABLE_CPU_KERNEL", raising=False)
    monkeypatch.setattr(_cpu, "_compatible", lambda: True)
    monkeypatch.setattr(_cpu, "_mix_order", lambda batch, threads: 0 if batch == 17 else None)
    _cpu.configure_backend(cell)
    assert cell.backend == "mamba3_cpu"
    x = torch.randn(1, 3, 640)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.equal(cell(x), Mamba3Reference.forward(cell, x))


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


def test_fused_cpu_matches_reference_and_reuses_library(cell, monkeypatch):
    """Cover single series, the short-row boundary and covariate/augmentation batches."""
    _cpu.configure_backend(cell)
    if cell.backend != "mamba3_cpu":
        pytest.skip("Needs Linux x86-64, AVX-512 BF16, OpenMP and compatible PyTorch arithmetic")
    lib = _cpu._library()
    native = Mock(wraps=lib.ci_mamba3_scan)
    monkeypatch.setattr(lib, "ci_mamba3_scan", native)
    cases = [(1, 3), (9, 17), (15, 138), (16, 5), (17, 7), (30, 7), (34, 7), (51, 7), (102, 7)]
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        for batch, length in cases:
            x = torch.randn(batch, length, 640)
            expected = Mamba3Reference.forward(cell, x)
            torch.testing.assert_close(cell(x), expected, atol=0, rtol=0)
    assert _cpu._library() is lib
    assert native.call_count == len(cases)


def test_loader_selects_cpu_scan_without_changing_forecasts(release_files, monkeypatch):
    """Exercise the public API with sign flip, covariates and a single full-size Mamba block."""
    path, tta = release_files
    payload = torch.load(path, weights_only=True)
    config = payload["hyper_parameters"]["model"]
    config["embedding_dim"] = 640
    config["stack_config"]["templates"]["mamba"]["time_mixer"].update(
        num_heads=20, mamba_rank=4, mamba_state_dim=128
    )
    payload["state_dict"] = Model(config).state_dict()
    torch.save(payload, path)

    monkeypatch.setenv("CONTINUOUSINTELLIGENCE_DISABLE_CPU_KERNEL", "1")
    portable = load_model(path, tta, device="cpu", tta_overrides={"bfloat16": True})
    assert portable.backend == "torch"
    monkeypatch.delenv("CONTINUOUSINTELLIGENCE_DISABLE_CPU_KERNEL")
    assert load_model(path, tta, device="cpu").backend == "torch"
    fused = load_model(path, tta, device="cpu", tta_overrides={"bfloat16": True})
    assert fused._tta == portable._tta and fused._tta["tta_sign_flip"]
    if fused.backend != "mamba3_cpu":
        pytest.skip("This host uses the portable CPU path")
    history = torch.randn(1, 13)
    known = torch.randn(2, 18)
    expected = portable.forecast(history, horizon=5, future_covariates=known)
    actual = fused.forecast(history, horizon=5, future_covariates=known)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
