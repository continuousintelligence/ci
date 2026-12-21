"""Optional, inference-only Mamba-3 scan for Linux x86-64 CPUs with AVX-512 BF16."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._mamba import Mamba3


def _supported_cpu() -> bool:
    """Check all processors before loading any code compiled for AVX-512."""
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        return False
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
    except OSError:
        return False
    flags = [set(line.split()[2:]) for line in lines if line.startswith("flags")]
    required = {"avx512f", "avx512bw", "avx512vl", "avx512_bf16"}
    return bool(flags) and all(required <= features for features in flags)


@cache
def _library() -> ctypes.CDLL | None:
    """Compile the bundled source once per process, retaining only the loaded library."""
    if not _supported_cpu():
        return None
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None:
        return None
    try:
        # Use a private build directory. Linux keeps the mapping alive after unlink.
        with tempfile.TemporaryDirectory(prefix="ci-mamba3-") as directory:
            output = Path(directory) / "scan.so"
            subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    "-O3",
                    "-fopenmp",
                    "-fPIC",
                    "-shared",
                    "-mavx512f",
                    "-mavx512bw",
                    "-mavx512vl",
                    "-mavx512bf16",
                    "-ffp-contract=off",
                    str(Path(__file__).with_name("_cpu_scan.cc")),
                    "-o",
                    str(output),
                ],
                check=True,
                capture_output=True,
                timeout=30,
            )
            lib = ctypes.CDLL(str(output))
        scan = lib.ci_mamba3_scan
    except (OSError, subprocess.SubprocessError, AttributeError):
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
    if not cells or os.environ.get("CONTINUOUSINTELLIGENCE_DISABLE_CPU_KERNEL") == "1":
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
