"""JIT build and call of the scale-code NVFP4 grouped GEMM + SM120 decode MoE glue (csrc/), through FlashInfer's own
JIT (same nvcc flags, include paths and TVM-FFI binding as its gemm_sm120 module; output cached under FlashInfer's
cache dir)."""

import hashlib
import os
import threading

CSRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc")
TILES = ((32, 128), (32, 256), (64, 128), (64, 256), (128, 128))  # 128x256 needs more smem than stock
WORKSPACE_BYTES = 8 << 20
DESC_SLOT_BYTES = 64 << 10   # 64 KiB per CUTLASS grouped-GEMM descriptor set (~26 KiB needed for E=128)
NUM_DESC_PAIR_SLOTS = (WORKSPACE_BYTES // DESC_SLOT_BYTES) // 2  # 64 disjoint (w13, w2) pairs (> 44 layers/step!)
ROUTER_SPLITK = 6
ROUTER_MAX_TOKENS = 64
ROUTER_EXPERTS = 128

_lock = threading.Lock()
_module = None
_workspaces = {}
_pair_cursors = {}
_sm_counts = {}
_decode_scratch = {}


def decode_swizzled(torch, codes, bases, esc_map, esc_words, expert_stride, experts, n, k, dtype):
    """Expand compact (codes, bases, esc_map, esc_words) into a shared 1-layer [E, n * k/16] swizzled scale buffer."""
    need = experts * n * (k // 16)
    dev = codes.device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    buf = _decode_scratch.get(idx)
    if buf is None or buf.numel() < need:
        buf = torch.empty(need, dtype=torch.uint8, device=dev)
        _decode_scratch[idx] = buf
    out_u8 = buf[:need]
    module().scodes_decode_swizzled(codes, bases, esc_map, esc_words, out_u8, experts, n, k, expert_stride)
    return out_u8.view(dtype).view(experts, n * (k // 16))


def sources():
    names = sorted(f for f in os.listdir(CSRC) if f.endswith((".cu", ".cuh", ".hpp", ".h")))
    return [os.path.join(CSRC, f) for f in names]


def source_hash():
    h = hashlib.sha256()
    for path in sources():
        h.update(os.path.basename(path).encode())
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]


def module():
    """The loaded TVM-FFI module (built on first use; the build is cached by source hash)."""
    global _module
    if _module is not None:
        return _module
    with _lock:
        if _module is None:
            from flashinfer.jit import core as jit_core

            ctx = jit_core.current_compilation_context
            flags = ctx.get_nvcc_flags_list(supported_major_versions=[12])
            spec = jit_core.gen_jit_spec(
                "inkling_scodes_" + source_hash(),
                [p for p in sources() if p.endswith(".cu")],
                extra_cuda_cflags=flags + ["-DCUTLASS_ENABLE_GDC_FOR_SM100=1"],
                extra_include_paths=[CSRC],
            )
            _module = spec.build_and_load()
    return _module


def _workspace(torch, device):
    # Same policy as FlashInfer's own grouped GEMM (_get_stream_cache_buf): one argument/tensormap/partials workspace
    # per (device, stream). Calls on one stream (and graphs replayed on one stream) are ordered; two graphs captured on
    # the same stream must not be replayed concurrently on different streams (true for SGLang and for stock).
    stream = torch.cuda.current_stream(device).cuda_stream
    key = (device.index, stream)
    ws = _workspaces.get(key)
    if ws is None:
        int_ws = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=device)
        float_ws = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=device)
        partials = torch.empty((ROUTER_SPLITK, ROUTER_MAX_TOKENS, ROUTER_EXPERTS), dtype=torch.float32, device=device)
        ids_scratch = torch.empty(ROUTER_MAX_TOKENS * 8, dtype=torch.int32, device=device)
        weights_scratch = torch.empty(ROUTER_MAX_TOKENS * 8, dtype=torch.float32, device=device)
        dummy_u8 = torch.empty(16, dtype=torch.uint8, device=device)
        dummy_f32 = torch.empty(1, dtype=torch.float32, device=device)
        ws = (int_ws, float_ws, partials, ids_scratch, weights_scratch, dummy_u8, dummy_f32)
        _workspaces[key] = ws
        _pair_cursors[key] = 0
    return ws, key


def sm_count(torch, device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cnt = _sm_counts.get(idx)
    if cnt is None:
        cnt = torch.cuda.get_device_properties(idx).multi_processor_count
        _sm_counts[idx] = cnt
    return cnt


def prepare(torch, device):
    """Allocate the current stream's workspace outside graph capture (called at weight-load time)."""
    _workspace(torch, device)
    sm_count(torch, device)


def alloc_pair_slots(torch, device):
    """Return two disjoint 64 KiB int_ws slices (for w13 & w2) plus float_ws, route scratch, and dummy buffers."""
    (int_ws, float_ws, partials, ids_scratch, weights_scratch, dummy_u8, dummy_f32), key = _workspace(torch, device)
    idx = _pair_cursors[key]
    _pair_cursors[key] = (idx + 1) % NUM_DESC_PAIR_SLOTS
    base = idx * 2 * DESC_SLOT_BYTES
    w13_ws = int_ws[base : base + DESC_SLOT_BYTES]
    w2_ws = int_ws[base + DESC_SLOT_BYTES : base + 2 * DESC_SLOT_BYTES]
    return w13_ws, w2_ws, float_ws, partials, ids_scratch, weights_scratch, dummy_u8, dummy_f32


def grouped_gemm(torch, values, scales, weight, weight_scales, offsets, codes, bases, expert_stride,
                 tile_n, tile_k, out, esc_map=None, esc_words=None):
    """out[rows, n] (BF16) = raw accumulators of the swap_ab grouped NVFP4 GEMM, weight scales from the codes.

    values [rows, k/2] u8, scales: activation scales as for FlashInfer, weight [E, n, k/2] u8, weight_scales: the
    stock swizzled scales (or 1-byte stub when esc_map/esc_words provided), offsets int32 [E+1]."""
    if (tile_n, tile_k) not in TILES:
        raise ValueError(f"inkling_scodes: no instantiation for tile {tile_n}x{tile_k}")
    experts, n, half_k = weight.shape
    k = half_k * 2
    dev = values.device
    for name, t, dtype in (("values", values, torch.uint8), ("weight", weight, torch.uint8),
                           ("codes", codes, torch.uint8), ("bases", bases, torch.uint8),
                           ("offsets", offsets, torch.int32), ("out", out, torch.bfloat16)):
        if t.device != dev or t.dtype != dtype or not t.is_contiguous():
            raise ValueError(f"inkling_scodes: {name} must be a contiguous {dtype} tensor on {dev}")
    if (tuple(bases.shape) != (experts, n) or codes.numel() < experts * expert_stride + 640
            or expert_stride != (n // 128) * (k // 128) * 640 or offsets.numel() != experts + 1
            or tuple(out.shape) != (values.shape[0], n)):
        raise ValueError("inkling_scodes: inconsistent shapes for the scale-code GEMM")
    (int_ws, float_ws, *_), _ = _workspace(torch, dev)
    if esc_map is not None and esc_words is not None:
        module().scodes_group_gemm_nvfp4_compact(
            int_ws, float_ws, values, weight, scales, weight_scales.view(torch.uint8), out, offsets,
            codes, bases, esc_map, esc_words, n, k, tile_n, tile_k, expert_stride, 0)
        return out
    # The stock swizzled scales are read for escape words: same device, contiguous bytes, whole and aligned.
    if (weight_scales.device != dev or weight_scales.element_size() != 1 or not weight_scales.is_contiguous()
            or weight_scales.numel() != experts * n * (k // 16) or weight_scales.data_ptr() % 16):
        raise ValueError("inkling_scodes: weight_scales must be the contiguous swizzled [E, n * k/16] scale bytes")
    module().scodes_group_gemm_nvfp4(
        int_ws, float_ws, values, weight, scales, weight_scales.view(torch.uint8), out, offsets,
        codes, bases, n, k, tile_n, tile_k, expert_stride)
    return out


def grouped_gemm_precomputed(torch, int_ws_slot, float_ws, values, scales, weight, weight_scales, offsets, codes,
                             bases, expert_stride, n, k, tile_n, tile_k, out, esc_map=None, esc_words=None):
    """Run ScodesGroupGemm directly from precomputed CUTLASS descriptors in int_ws_slot (zero args kernel launch)."""
    if esc_map is not None and esc_words is not None:
        module().scodes_group_gemm_nvfp4_compact(
            int_ws_slot, float_ws, values, weight, scales, weight_scales.view(torch.uint8), out, offsets,
            codes, bases, esc_map, esc_words, n, k, tile_n, tile_k, expert_stride, 1)
        return out
    module().scodes_group_gemm_nvfp4_precomputed(
        int_ws_slot, float_ws, values, weight, scales, weight_scales.view(torch.uint8), out, offsets,
        codes, bases, n, k, tile_n, tile_k, expert_stride)
    return out


def decode_route_and_args(torch, x, gate_weight, gate_bias, global_scale, route_scale,
                          w13_spec=None, w2_spec=None):
    """Fused SM120 decode router GEMM + exact _route_topk + stable counting sort (+ optional w13/w2 scodes args)."""
    dev = x.device
    tokens = x.shape[0]
    rows = tokens * 8
    w13_ws, w2_ws, float_ws, partials, ids_scratch, weights_scratch, dummy_u8, dummy_f32 = alloc_pair_slots(torch, dev)
    src2dst = torch.empty(rows, dtype=torch.int32, device=dev)
    dst2src = torch.empty(rows, dtype=torch.int32, device=dev)
    gammas = torch.empty(rows, dtype=torch.float32, device=dev)
    offsets = torch.empty(ROUTER_EXPERTS + 1, dtype=torch.int32, device=dev)
    has_bias = 1 if gate_bias is not None else 0
    bias_arg = gate_bias if gate_bias is not None else dummy_f32
    emit = 1 if (w13_spec is not None and w2_spec is not None) else 0
    if emit:
        w13_w, w13_a, w13_wsf, w13_asf, w13_out, w13_n, w13_k = w13_spec
        w2_w, w2_a, w2_wsf, w2_asf, w2_out, w2_n, w2_k = w2_spec
    else:
        w13_w = w13_a = w13_wsf = w13_asf = w13_out = dummy_u8
        w2_w = w2_a = w2_wsf = w2_asf = w2_out = dummy_u8
        w13_n = w13_k = w2_n = w2_k = 0
    module().scodes_decode_route_and_args(
        x, gate_weight, bias_arg, has_bias, global_scale, float(route_scale), partials,
        ids_scratch, weights_scratch,
        src2dst, dst2src, gammas, offsets, emit,
        w13_ws, w13_w, w13_a, w13_wsf, w13_asf, w13_out, w13_n, w13_k,
        w2_ws, w2_w, w2_a, w2_wsf, w2_asf, w2_out, w2_n, w2_k,
    )
    return src2dst, dst2src, gammas, offsets, w13_ws, w2_ws, float_ws
