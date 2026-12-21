"""Automatic selection and inference wrapper for the bundled Mamba-3 MIMO kernels.

Includes Mamba-3 forward integration adapted by Continuous Intelligence:
https://github.com/state-spaces/mamba/tree/a14b1dff0454a3bc27d9eb31355dc01e4b2490ec

Copyright (c) 2026, Dao AI Lab, Goombalab.
Upstream portions are licensed under Apache-2.0; see NOTICE.
"""

from __future__ import annotations

import warnings

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn

from ._mamba import Mamba3, MambaState, _rotate_pairs


def configure_backend(model: nn.Module) -> None:
    """Enable fused inference only for supported hardware and cell geometry."""
    model.backend = "torch"
    device = next(model.parameters()).device
    if device.type != "cuda" or torch.version.hip is not None:
        return
    cells = [cell for cell in model.modules() if isinstance(cell, Mamba3)]
    if torch.cuda.get_device_capability(device)[0] < 8 or not cells:
        return
    # Float32 tiles need more shared memory than bf16. Use smaller chunks on
    # Ampere and consumer GPUs.
    chunk_budget = (
        64
        if torch.cuda.get_device_properties(device).shared_memory_per_block_optin >= 196608
        else 32
    )
    if any(
        not cell.is_mimo
        or cell.mimo_rank not in (1, 2, 4, 8)
        or cell.d_state not in (32, 64, 128)
        or cell.headdim not in (32, 64, 128)
        or max(8, chunk_budget // cell.mimo_rank) * cell.mimo_rank > chunk_budget
        for cell in cells
    ):
        return
    try:
        from .._vendor.mamba3.mamba3_mimo_fwd import mamba_mimo_forward  # noqa: F401
    except (ImportError, OSError) as error:
        warnings.warn(
            f"Fused Mamba-3 is unavailable; using portable PyTorch on CUDA: {error}",
            RuntimeWarning,
            stacklevel=2,
        )
        return
    for cell in cells:
        cell.chunk_size = max(8, chunk_budget // cell.mimo_rank)
        cell.fused = True
    model.backend = "mamba3"


def mamba3_forward(cell: Mamba3, u: Tensor) -> Tensor:
    """Run the forward path, including rank-scaled chunk padding."""
    from .._vendor.mamba3.angle_dt import angle_dt_fwd
    from .._vendor.mamba3.layernorm_gated import _layer_norm_fwd
    from .._vendor.mamba3.mamba3_mimo_fwd import mamba_mimo_forward
    from .._vendor.mamba3.mamba3_mimo_utils import compute_dacs_segsum_triton

    seq = u.shape[1]
    chunk = cell.chunk_size
    u = F.pad(u, (0, 0, 0, (-seq) % chunk))
    bc = cell.d_state * cell.mimo_rank
    z, x, B, C, dd_dt, dd_A, trap, angles = torch.split(
        cell.in_proj(u),
        [
            cell.d_inner,
            cell.d_inner,
            bc,
            bc,
            cell.nheads,
            cell.nheads,
            cell.nheads,
            cell.num_rope_angles,
        ],
        dim=-1,
    )
    x = rearrange(x, "b l (h p) -> b l h p", p=cell.headdim)
    z = rearrange(z, "b l (h p) -> b l h p", p=cell.headdim)
    B = rearrange(B, "b l (r g n) -> b l r g n", r=cell.mimo_rank, g=1)
    C = rearrange(C, "b l (r g n) -> b l r g n", r=cell.mimo_rank, g=1)
    # Keep the kernel's reduction and rounding order, including 1 / sqrt.
    B = _layer_norm_fwd(
        B.reshape(-1, cell.d_state),
        cell.B_norm.weight,
        None,
        cell.B_norm.eps,
        is_rms_norm=True,
    )[0].view_as(B)
    C = _layer_norm_fwd(
        C.reshape(-1, cell.d_state),
        cell.C_norm.weight,
        None,
        cell.C_norm.eps,
        is_rms_norm=True,
    )[0].view_as(C)
    A = (-F.softplus(dd_A.float())).clamp(max=-1e-4)
    dt = F.softplus(dd_dt + cell.dt_bias)
    adt = rearrange(A * dt, "b l h -> b h l").contiguous()
    dt = rearrange(dt, "b l h -> b h l").contiguous()
    angles = angles[:, :, None].expand(-1, -1, cell.nheads, -1).float().contiguous()
    with torch.cuda.device(u.device):
        cumulative, _ = angle_dt_fwd(angles, dt, chunk_size=chunk, return_output_state=True)
        da_cs, da_cs_rev, segsum = compute_dacs_segsum_triton(adt, chunk)
        y, _, _ = mamba_mimo_forward(
            C.contiguous(),
            B.contiguous(),
            x.contiguous(),
            cell.C_bias,
            cell.B_bias,
            cell.mimo_x,
            cell.mimo_o,
            z.contiguous(),
            cell.D,
            cell.mimo_z,
            cumulative,
            da_cs,
            da_cs_rev,
            dt,
            rearrange(trap, "b l h -> b h l").contiguous(),
            segsum,
            chunk_size=chunk,
            rotary_dim_divisor=4,
            dtype=x.dtype,
        )
    return cell.out_proj(rearrange(y, "b l h p -> b l (h p)").to(u.dtype))[:, :seq]


def configure_streaming(model: nn.Module) -> str:
    """Use the upstream CuTe decode kernel on supported Hopper cells.

    Selection is independent of the batch backend. CPU, other GPU architectures
    and unsupported cell geometry retain the portable continuation path.
    """
    cells = [cell for cell in model.modules() if isinstance(cell, Mamba3)]
    for cell in cells:
        cell.streaming = False
    device = next(model.parameters()).device
    if device.type != "cuda" or torch.version.hip is not None or not cells:
        return "torch"
    # Upstream's decode path is validated on H100. Keep other architectures on
    # the portable path until their kernel tests have been run.
    if torch.cuda.get_device_capability(device)[0] != 9 or any(
        # Upstream's 32-state decode failed numerical agreement on H100.
        cell.d_state not in (64, 128)
        or cell.headdim not in (64, 128)
        # The upstream fake-tensor launcher assumes 16-byte aligned head strides.
        or cell.nheads % 4
        or cell.mimo_rank not in (1, 2, 4, 8)
        for cell in cells
    ):
        return "torch"
    try:
        from .._vendor.mamba3.mamba3_step_fn import mamba3_step_fn  # noqa: F401
    except (ImportError, OSError) as error:
        warnings.warn(
            "Mamba-3 CUDA streaming is unavailable; install "
            f"continuousintelligence[cuda-streaming]. Using PyTorch: {error}",
            RuntimeWarning,
            stacklevel=2,
        )
        return "torch"
    for cell in cells:
        cell.streaming = True
    return "mamba3-step"


def mamba3_decode(cell: Mamba3, u: Tensor, state: MambaState | None) -> tuple[Tensor, MambaState]:
    """Continue complete tokens using upstream's out-of-place CuTe SSM update."""
    from .._vendor.mamba3.mamba3_step_fn import mamba3_step_fn

    batch, length, _ = u.shape
    if length < 1:
        raise ValueError("Mamba continuation requires at least one token")
    bc = cell.d_state * cell.mimo_rank
    z, x, B, C, dd_dt, dd_A, trap, angles = torch.split(
        cell.in_proj(u),
        [
            cell.d_inner,
            cell.d_inner,
            bc,
            bc,
            cell.nheads,
            cell.nheads,
            cell.nheads,
            cell.num_rope_angles,
        ],
        dim=-1,
    )
    x = rearrange(x, "b l (h p) -> b l h p", p=cell.headdim).float()
    z = rearrange(z, "b l (h p) -> b l h p", p=cell.headdim).float()
    B = rearrange(B, "b l (r n) -> b l r 1 n", r=cell.mimo_rank)
    C = rearrange(C, "b l (r n) -> b l r 1 n", r=cell.mimo_rank)
    k = cell.B_norm(B).float() + rearrange(cell.B_bias, "h r n -> r h n")
    q = cell.C_norm(C).float() + rearrange(cell.C_bias, "h r n -> r h n")
    A = (-F.softplus(dd_A.float())).clamp(max=-1e-4)
    dt = F.softplus(dd_dt.float() + cell.dt_bias)
    trap = trap.float().sigmoid()
    phase = torch.cumsum(torch.tanh(angles.float())[:, :, None] * dt[..., None] * torch.pi, dim=1)
    if state is None:
        state = MambaState(
            u.new_zeros(batch, cell.nheads, cell.headdim, cell.d_state),
            u.new_zeros(batch, cell.mimo_rank, cell.nheads, cell.d_state),
            u.new_zeros(batch, cell.nheads, cell.headdim),
            u.new_zeros(batch, cell.nheads, cell.num_rope_angles),
        )
    phase = phase + state.phase[:, None]
    cos, sin = phase[:, :, None].cos(), phase[:, :, None].sin()
    k = _rotate_pairs(k, cos, sin, interleaved=not cell.is_mimo)
    q = _rotate_pairs(q, cos, sin, interleaved=not cell.is_mimo)
    projections = (
        tuple(
            rearrange(p, "h r d -> r h d").contiguous()
            for p in (cell.mimo_x, cell.mimo_o, cell.mimo_z)
        )
        if cell.is_mimo
        else (u.new_ones(1, cell.nheads, cell.headdim),) * 3
    )
    xproj, outproj, zproj = projections
    memory, key, value = state.ssm, state.key, state.value
    outputs = []
    with torch.cuda.device(u.device):
        for index in range(length):
            next_memory = torch.empty_like(memory)
            next_key = k[:, index].contiguous()
            next_value = x[:, index].contiguous()
            out = torch.empty_like(next_value)
            mamba3_step_fn(
                memory,
                key,
                value,
                A[:, index].contiguous(),
                next_key,
                q[:, index].contiguous(),
                cell.D,
                next_value,
                dt[:, index].contiguous(),
                trap[:, index].contiguous(),
                xproj,
                outproj=outproj,
                state_out=next_memory,
                out=out,
                z=z[:, index].contiguous(),
                zproj=zproj,
                tile_D=min(64, cell.headdim),
                num_warps=4,
            )
            memory, key, value = next_memory, next_key, next_value
            outputs.append(out)
    # Copy K/V and phase to prevent slices from retaining the input token batch.
    updated = MambaState(memory, key.clone(), value.clone(), phase[:, -1].clone())
    y = rearrange(torch.stack(outputs, dim=1), "b l h p -> b l (h p)")
    return cell.out_proj(y.to(u.dtype)), updated
