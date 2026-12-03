"""JIT build and dispatch for inkling_moefuse SM120 kernels via FlashInfer JIT."""

from __future__ import annotations

import hashlib
import os
import threading

CSRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc")
WORKSPACE_BYTES = 8 << 20

_lock = threading.Lock()
_module = None
_workspaces = {}
_sm_counts = {}


def _sources():
    names = sorted(f for f in os.listdir(CSRC) if f.endswith((".cu", ".cuh", ".hpp", ".h")))
    return [os.path.join(CSRC, f) for f in names]


def source_hash() -> str:
    h = hashlib.sha256()
    for path in _sources():
        h.update(os.path.basename(path).encode())
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]


def module():
    global _module
    if _module is not None:
        return _module
    with _lock:
        if _module is None:
            from flashinfer.jit import core as jit_core

            ctx = jit_core.current_compilation_context
            flags = ctx.get_nvcc_flags_list(supported_major_versions=[12])
            spec = jit_core.gen_jit_spec(
                "inkling_moefuse_" + source_hash(),
                [p for p in _sources() if p.endswith(".cu")],
                extra_cuda_cflags=flags + ["-DCUTLASS_ENABLE_GDC_FOR_SM100=1"],
                extra_include_paths=[CSRC],
            )
            _module = spec.build_and_load()
    return _module


def prepare(torch, device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _workspaces:
        _workspaces[idx] = (
            torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=device),
            torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=device),
        )
    if idx not in _sm_counts:
        _sm_counts[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _workspaces[idx], _sm_counts[idx]


def swiglu_quant_1152(torch, acc, acc_amax, w_amax, w_denom, gammas, offsets, gate_cap, up_cap):
    dev = acc.device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sm = _sm_counts.get(idx)
    if sm is None:
        _, sm = prepare(torch, dev)
    rows = acc.shape[0]
    experts = offsets.shape[0] - 1
    n = 1152
    scale_k = 72  # (1152 + 63) // 64 * 4
    padded_rows = ((rows + experts * 127) // 128 + 1) * 128
    values = torch.empty((rows, n // 2), dtype=torch.uint8, device=dev)
    x_scales = torch.empty((padded_rows, scale_k), dtype=torch.uint8, device=dev)
    amax_out = torch.empty(rows, dtype=torch.float32, device=dev)
    blocks = min(rows, sm * 8)
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    module().fast_swiglu_quant_1152(
        acc, acc_amax, w_amax, w_denom, gammas, offsets,
        float(gate_cap), float(up_cap), values, x_scales, amax_out,
        int(blocks), stream_ptr,
    )
    return values, x_scales, amax_out


W2_MODE = os.environ.get("INKLING_MOEFUSE_W2_MODE", "auto").strip().lower() or "auto"


def _resolve_w2_tile_mode(tokens: int, tile_mode: int | None = None) -> int:
    if tile_mode is not None:
        return int(tile_mode)
    if W2_MODE in ("0", "noswap", "128"):
        return 0
    if W2_MODE in ("1", "swap64"):
        return 1
    if W2_MODE in ("2", "swap128"):
        return 2
    # auto: RTX PRO 6000 Blackwell measured winners after epilogue hoist:
    #   T <= 1024: swap64 (169us @1K vs 177us noswap128)
    #   T > 1024:  noswap128 (201us @2K, 316us @4K, 597us @7936 skewed / 654us uniform)
    if tokens <= 1024:
        return 1
    return 0


def w13_swiglu_quant_1152(torch, values, scales, weight, weight_scales, offsets,
                          acc_amax, w_amax, w_denom, gammas, gate_cap, up_cap):
    dev = values.device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    ws = _workspaces.get(idx)
    sm = _sm_counts.get(idx)
    if ws is None or sm is None:
        ws, sm = prepare(torch, dev)
    int_ws, flt_ws = ws
    rows = values.shape[0]
    experts = offsets.shape[0] - 1
    n = 1152
    scale_k = 72  # (1152 + 63) // 64 * 4
    padded_rows = ((rows + experts * 127) // 128 + 1) * 128
    swiglu_bf16 = torch.empty((rows, n), dtype=torch.bfloat16, device=dev)
    amax_out = torch.zeros(rows, dtype=torch.float32, device=dev)
    out_values = torch.empty((rows, n // 2), dtype=torch.uint8, device=dev)
    x_scales = torch.empty((padded_rows, scale_k), dtype=torch.uint8, device=dev)
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    w_sf_flat = weight_scales.view(torch.uint8).reshape(weight.shape[0], -1)
    a_sf = scales.view(torch.uint8)
    mod = module()
    mod.w13_swiglu_bf16_sm120(
        int_ws, flt_ws, values, weight, a_sf, w_sf_flat, offsets,
        acc_amax, w_amax, w_denom, gammas, float(gate_cap), float(up_cap),
        swiglu_bf16, amax_out, int(idx), stream_ptr,
    )
    blocks = min(rows, sm * 8)
    mod.fast_quant_known_amax_1152(
        swiglu_bf16, amax_out, offsets, out_values, x_scales, int(blocks), stream_ptr,
    )
    return out_values, x_scales, amax_out


def w2_combine_bf16(torch, values, scales, weight, weight_scales, offsets, acc_amax, w_amax, w_denom, dst2src, top_k, tokens,
                    tile_mode: int | None = None):
    dev = values.device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    ws = _workspaces.get(idx)
    if ws is None:
        ws, _ = prepare(torch, dev)
    int_ws, flt_ws = ws
    hidden = weight.shape[1]
    out = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=dev)
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    w_sf_flat = weight_scales.view(torch.uint8).reshape(weight.shape[0], -1)
    a_sf = scales.view(torch.uint8)
    mode = _resolve_w2_tile_mode(tokens, tile_mode)
    module().w2_combine_bf16_sm120(
        int_ws, flt_ws, values, weight, a_sf, w_sf_flat, offsets,
        acc_amax, w_amax, w_denom, dst2src, int(top_k), out, int(mode), int(idx), stream_ptr,
    )
    return out
