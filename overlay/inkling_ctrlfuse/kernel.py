"""JIT loader and static per-device workspace management for inkling_ctrlfuse."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

_MOD = None
_WORKSPACES: dict[int, tuple] = {}
_SM_COUNTS: dict[int, int] = {}

D = 2304
R = 64
MAX_M = 64
MAX_NUM = 3


def _src_path() -> Path:
    return Path(__file__).resolve().parent / "csrc" / "ctrlfuse_sm120.cu"


def source_hash() -> str:
    return hashlib.sha256(_src_path().read_bytes()).hexdigest()[:12]


def _cache_dir() -> Path:
    base = os.environ.get("INKLING_CTRLFUSE_CACHE_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "inkling_ctrlfuse"
    )
    d = Path(base) / source_hash()
    d.mkdir(parents=True, exist_ok=True)
    return d


def module():
    global _MOD
    if _MOD is not None:
        return _MOD
    from torch.utils.cpp_extension import load

    src = _src_path()
    build_dir = _cache_dir()
    name = f"inkling_ctrlfuse_sm120_{source_hash()}"
    _MOD = load(
        name=name,
        sources=[str(src)],
        build_directory=str(build_dir),
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-arch=sm_120a",
            "-lineinfo",
            "--expt-relaxed-constexpr",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_BFLOAT16_OPERATORS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        ],
        verbose=False,
    )
    return _MOD


def prepare(torch, device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _SM_COUNTS:
        _SM_COUNTS[idx] = int(torch.cuda.get_device_properties(idx).multi_processor_count)
    ws = _WORKSPACES.get(idx)
    if ws is None:
        ws_ss = torch.zeros(MAX_NUM * MAX_M * 2, dtype=torch.float32, device=device)
        ws_h = torch.zeros(MAX_NUM * MAX_M * R, dtype=torch.float32, device=device)
        ws_cnt = torch.zeros(MAX_NUM * 3, dtype=torch.int32, device=device)
        ws = (ws_ss, ws_h, ws_cnt)
        _WORKSPACES[idx] = ws
    return ws, _SM_COUNTS[idx]


def choose_cols_per_cta(num: int, sm_count: int) -> int | None:
    """Pick smallest kC in (16, 32, 48) such that (D/kC) * num <= sm_count (guaranteed co-resident)."""
    for kc in (16, 32, 48):
        if (D // kc) * num <= sm_count:
            return kc
    return None


def forward(torch, dests, msgs, down, gain, forget, eps: float = 1e-6):
    ws, sms = prepare(torch, down.device)
    kc = choose_cols_per_cta(len(dests), sms)
    if kc is None:
        return None
    ws_ss, ws_h, ws_cnt = ws
    return module().ctrlfuse_forward(dests, msgs, down, gain, forget, ws_ss, ws_h, ws_cnt, float(eps), kc)
