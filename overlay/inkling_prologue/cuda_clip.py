"""JIT loader and Python wrapper for the fused SM120 CUDA q_l2_clip + rel_l2_clip kernel."""

import hashlib
import os

import torch

USE_QR_CUDA = os.environ.get("INKLING_PROLOGUE_QR_CUDA", "1").strip().lower() not in ("", "0", "off", "false", "no")
_EXT_CACHE = {}
_SM12_CACHE = {}


def _is_sm12(device) -> bool:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    v = _SM12_CACHE.get(idx)
    if v is None:
        v = device.type == "cuda" and torch.cuda.get_device_capability(idx)[0] == 12
        _SM12_CACHE[idx] = v
    return v


def load(device=None, cache_dir=None):
    if not USE_QR_CUDA:
        return None
    if device is not None and not _is_sm12(device):
        return None
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "qr_clip_sm120.cu")
    with open(src, "rb") as f:
        tag = hashlib.sha256(f.read()).hexdigest()[:16]
    ext = _EXT_CACHE.get(tag)
    if ext is not None:
        return ext
    if torch.cuda.is_current_stream_capturing():
        return None
    root = cache_dir or os.environ.get("INKLING_PROLOGUE_CACHE") or os.path.join(
        os.path.expanduser("~"), ".cache", "inkling-prologue"
    )
    build_dir = os.path.join(root, f"qr_clip_{tag}")
    os.makedirs(build_dir, exist_ok=True)
    from torch.utils import cpp_extension

    ext = cpp_extension.load(
        name=f"inkling_prologue_qr_{tag}",
        sources=[src],
        build_directory=build_dir,
        extra_cuda_cflags=["-O3", "-std=c++20"],
        verbose=False,
    )
    _EXT_CACHE[tag] = ext
    return ext


def _aligned_3d(x: torch.Tensor, dim: int) -> bool:
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() == 3
        and x.size(2) == dim
        and x.stride(2) == 1
        and (x.stride(0) & 7) == 0
        and (x.stride(1) & 7) == 0
        and (x.data_ptr() & 15) == 0
    )


def _scale_ok(scale, heads: int, dim: int, device) -> bool:
    if scale is None:
        return True
    return (
        scale.is_cuda
        and scale.dtype == torch.bfloat16
        and scale.is_contiguous()
        and scale.device == device
        and (scale.shape == (dim,) or scale.shape == (heads, dim))
    )


def fused_qr_l2_clip(q, r, q_clip, r_clip, output_scale=None):
    """Run q_l2_clip(q, output_scale) and rel_l2_clip(r, output_scale) in one SM120 CUDA kernel.

    Returns (q_out, r_out) or None if the inputs are ineligible (caller falls back to stock).
    """
    if not USE_QR_CUDA or torch.is_grad_enabled() or torch.compiler.is_compiling():
        return None
    if not (_aligned_3d(q, 128) and _aligned_3d(r, 16) and q.device == r.device):
        return None
    if q.size(0) != r.size(0) or q.size(1) != r.size(1):
        return None
    dev = q.device
    if not _is_sm12(dev):
        return None
    heads = int(q.size(1))
    qs = getattr(q_clip, "scale", None)
    rs = getattr(r_clip, "scale", None)
    if not (_scale_ok(qs, heads, 128, dev) and _scale_ok(rs, heads, 16, dev)):
        return None
    if output_scale is not None:
        if not (
            output_scale.is_cuda
            and output_scale.dtype == torch.float32
            and output_scale.is_contiguous()
            and output_scale.device == dev
            and output_scale.numel() >= q.size(0)
        ):
            return None
    ext = load(dev)
    if ext is None:
        return None
    q_out = torch.empty(q.shape, dtype=torch.bfloat16, device=dev)
    r_out = torch.empty(r.shape, dtype=torch.bfloat16, device=dev)
    ext.fused_qr_l2_clip_cuda(
        q, qs, float(q_clip.threshold), float(q_clip.eps), q_out,
        r, rs, float(r_clip.threshold), float(r_clip.eps), r_out,
        output_scale,
    )
    return q_out, r_out
