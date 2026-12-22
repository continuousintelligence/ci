"""Optional native Mamba-3 scan for CPU batch inference."""

from __future__ import annotations

import ctypes
import logging
import os
import platform
import shutil
import subprocess
import tempfile
import weakref
from contextlib import ExitStack
from functools import cache
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._mamba import Mamba3

_log = logging.getLogger(__name__)


def _supported_cpu() -> bool:
    """Only the Linux build unconditionally emits AVX-512 BF16 instructions."""
    system, machine = platform.system(), platform.machine().lower()
    if system == "Windows":
        return machine in ("amd64", "x86_64")
    if system == "Darwin":
        return machine in ("arm64", "x86_64")
    if system != "Linux" or machine != "x86_64":
        return False
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
    except OSError:
        return False
    flags = [set(line.split()[2:]) for line in lines if line.startswith("flags")]
    required = {"avx512f", "avx512bw", "avx512vl", "avx512_bf16"}
    return bool(flags) and all(required <= features for features in flags)


def _build_settings() -> tuple[str, str, list[str]]:
    system = platform.system()
    if system == "Windows":
        # Use the local CPU's instructions and the Windows SDK with LLVM's linker.
        return "clang++", "scan.dll", ["-shared", "-march=native", "-fuse-ld=lld", "-fexceptions"]
    if system == "Darwin":
        flags = ["-dynamiclib"]
        if platform.machine() == "x86_64":
            flags.append("-march=native")
        return "c++", "scan.dylib", flags
    return (
        "c++",
        "scan.so",
        [
            "-fopenmp",
            "-fPIC",
            "-shared",
            "-mavx512f",
            "-mavx512bw",
            "-mavx512vl",
            "-mavx512bf16",
        ],
    )


def _windows_compiler(default: str) -> str | None:
    """Prefer Visual Studio's Clang unless the user specified a compiler."""
    command = os.environ.get("CXX", default)
    if not command:
        return None
    if os.path.dirname(command):
        return shutil.which(command)
    root = os.environ.get("ProgramFiles(x86)")
    if "CXX" not in os.environ and root and Path(root).is_absolute():
        vswhere = Path(root) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
        try:
            result = subprocess.run(
                [
                    str(vswhere),
                    "-utf8",
                    "-latest",
                    "-products",
                    "*",
                    "-find",
                    r"VC\Tools\Llvm\x64\bin\clang++.exe",
                ],
                check=True,
                capture_output=True,
                encoding="utf-8-sig",
                timeout=5,
            )
            path = Path(result.stdout.strip())
            if path.is_absolute() and path.is_file():
                return str(path)
        except (OSError, subprocess.SubprocessError, UnicodeError):
            pass

    # On Windows shutil.which can implicitly search the working directory first.
    filename = command if command.lower().endswith(".exe") else f"{command}.exe"
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        directory = Path(entry.strip('"'))
        if directory.is_absolute() and (directory / filename).is_file():
            return str(directory / filename)
    return None


def _compiler(default: str) -> str | None:
    """Resolve a compiler without triggering an installation prompt on macOS."""
    system = platform.system()
    if system == "Windows":
        return _windows_compiler(default)
    compiler = shutil.which(os.environ.get("CXX", default))
    if system != "Darwin" or compiler is None:
        return compiler

    # Apple's /usr/bin shims can exist even without the Command Line Tools.
    try:
        if Path(compiler).resolve().parent != Path("/usr/bin").resolve():
            return compiler
        tools = subprocess.run(
            ["/usr/bin/xcode-select", "--print-path"],
            check=True,
            capture_output=True,
            timeout=5,
        )
    except (OSError, RuntimeError, subprocess.SubprocessError):
        return None
    return compiler if tools.stdout.strip() else None


@cache
def _library() -> ctypes.CDLL | None:
    """Compile the bundled source once per process, retaining only the loaded library."""
    if not _supported_cpu():
        return None
    default, filename, flags = _build_settings()
    compiler = _compiler(default)
    if compiler is None:
        _log.debug("CPU compiler unavailable: %s", os.environ.get("CXX", default))
        return None
    try:
        with ExitStack() as cleanup:
            directory = cleanup.enter_context(tempfile.TemporaryDirectory(prefix="ci-mamba3-"))
            output = Path(directory) / filename
            subprocess.run(
                [
                    str(Path(compiler).absolute()),
                    "-std=c++17",
                    "-O3",
                    *flags,
                    "-ffp-contract=off",
                    str(Path(__file__).resolve().with_name("_cpu_scan.cc")),
                    "-o",
                    str(output),
                ],
                cwd=directory,
                check=True,
                capture_output=True,
                timeout=30,
            )
            lib = ctypes.CDLL(str(output))
            if os.name == "nt":
                # Windows locks a loaded DLL. Unload it before deleting its directory.
                from _ctypes import FreeLibrary

                cleanup.callback(FreeLibrary, lib._handle)
                weakref.finalize(lib, cleanup.pop_all().close)
            scan = lib.ci_mamba3_scan
    except (OSError, subprocess.SubprocessError, AttributeError) as error:
        _log.debug("Could not load CPU scan: %s %s", error, getattr(error, "stderr", b""))
        return None
    scan.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 15
    scan.restype = ctypes.c_bool
    return lib


def configure_backend(model: nn.Module) -> None:
    """Select the native scan only for the released rank-four MIMO geometry."""
    model.backend = "torch"
    cells = [cell for cell in model.modules() if isinstance(cell, Mamba3)]
    for cell in cells:
        cell.fused_cpu = False
    if not cells:
        return
    if any(
        cell.in_proj.weight.device.type != "cpu"
        or not cell.is_mimo
        or (cell.nheads, cell.mimo_rank, cell.headdim, cell.d_state, cell.num_rope_angles)
        != (20, 4, 64, 128, 32)
        for cell in cells
    ):
        return
    if _library() is None:
        return
    for cell in cells:
        cell.fused_cpu = True
    model.backend = "mamba3_cpu"


def mamba3_forward(cell: Mamba3, u: Tensor) -> Tensor | None:
    """Run the native BF16 recurrence for eligible inference calls."""
    if (
        not torch.is_autocast_enabled("cpu")
        or torch.get_autocast_dtype("cpu") != torch.bfloat16
        or u.ndim != 3
        or not u.numel()
        or torch.compiler.is_compiling()
    ):
        return None
    b, length, _ = u.shape
    h = cell.nheads
    # Offsets in the native loop use signed 32-bit indices.
    if b * length * h * 512 >= 2**31:
        return None
    lib = _library()
    if lib is None:
        return None
    z, x, k, q, alpha, beta, gamma, theta = cell._project(u)
    gates = F.silu(z.unsqueeze(-2) * cell.mimo_z.float(), inplace=True)
    # Match the pointer order in _cpu_scan.cc. Hold the converted tensors until
    # the synchronous native call returns and check every buffer before entry.
    rows = b * length
    items = rows * h
    inputs = (
        (k, rows * 512),
        (q, rows * 512),
        (cell.B_bias, h * 512),
        (cell.C_bias, h * 512),
        (theta.cos(), items * 32),
        (theta.sin(), items * 32),
        (x, items * 64),
        (cell.mimo_x, h * 256),
        (alpha, items),
        (beta, items),
        (gamma, items),
        (cell.D, h),
        (gates, items * 256),
        (cell.mimo_o, h * 256),
    )
    args = []
    for t, size in inputs:
        if t.device.type != "cpu" or t.numel() != size or t.layout != torch.strided:
            raise ValueError("Invalid buffer for rank-4 scan")
        args.append(t.float().contiguous())
    out = torch.empty((b, length, h * 64), device="cpu", dtype=torch.bfloat16)
    ok = lib.ci_mamba3_scan(
        b,
        length,
        h,
        torch.get_num_threads(),
        *(t.data_ptr() for t in args),
        out.data_ptr(),
    )
    if not ok:  # Could not allocate the native per-thread workspace.
        return None
    return cell.out_proj(out.to(u.dtype))
