"""Host dispatch for SM120 native CUDA prefill fusion in inkling_pfuse / inkling_phoist."""

import os
import torch

D = 2304
MAX_SOURCES = 6
MAX_CHUNK_ROWS = 1984
_ENABLED = os.environ.get("INKLING_PFUSE_CUDA_PREFILL", "1").strip().lower() not in ("0", "off", "false", "no")

_EXT = None
_PDL = None
_TMP_FP32 = {}
_CHUNK_ROWS = {}


def _max_chunk_rows(device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _CHUNK_ROWS.get(idx)
    if cached is not None:
        return cached
    props = torch.cuda.get_device_properties(idx)
    sms = int(props.multi_processor_count)
    l2_bytes = int(getattr(props, "L2_cache_size", 0) or 0)
    bytes_per_64rows = 3 * 64 * D * 4
    l2_tiles = int((l2_bytes * 45 // 100) // bytes_per_64rows) if l2_bytes > 0 else 31
    wave_tiles = max(4, sms // 6)
    rows = max(4, min(31, l2_tiles, wave_tiles)) * 64
    _CHUNK_ROWS[idx] = rows
    return rows


def enabled(device):
    if not _ENABLED or not device.type == "cuda":
        return False
    from . import decode_ops

    return decode_ops.is_sm12x(device)


def ensure_loaded():
    global _EXT, _PDL
    if _EXT is None:
        from sglang.kernels.jit.utils import is_arch_support_pdl

        from . import prefill_build

        _EXT = prefill_build.load()
        _PDL = bool(is_arch_support_pdl())
    return _EXT


def _tmp_fp32_buf(device, tokens):
    cap_rows = _max_chunk_rows(device)
    rows = min(tokens, cap_rows)
    stream = torch.cuda.current_stream(device).cuda_stream
    key = (device.index, stream)
    buf = _TMP_FP32.get(key)
    if buf is None or buf.size(1) < rows:
        alloc_rows = max(rows, cap_rows)
        buf = torch.empty((3, alloc_rows, D), dtype=torch.float32, device=device)
        if not torch.cuda.is_current_stream_capturing():
            _TMP_FP32[key] = buf
    return buf


def _aligned_bf16(tensors, align=16):
    for t in tensors:
        if t is None:
            continue
        if t.dtype != torch.bfloat16 or not t.is_contiguous() or (t.data_ptr() & (align - 1)) != 0:
            return False
    return True


def stats_dest_eligible(sources, addend, queries):
    if not sources or len(sources) > MAX_SOURCES:
        return False
    dev = sources[0].device
    if not enabled(dev):
        return False
    if queries.shape[0] not in (1, 3) or queries.shape[1] != D or not queries.is_contiguous():
        return False
    return _aligned_bf16((*sources, addend), 8)


def stats_dest_prefill(sources, addend, queries, eps_ar, eps_ctrl, normalize_values):
    ext = ensure_loaded()
    return ext.stats_dest_prefill_cuda(
        list(sources), addend, queries, float(eps_ar), float(eps_ctrl), bool(normalize_values)
    )


def mix3_eligible(sources, addend, bank, gain, forget, wn, rank, nm, tokens):
    if addend is not None or nm != 3 or rank != 64 or tokens < 512:
        return False
    if not sources or len(sources) > MAX_SOURCES or len(bank) != 2:
        return False
    dev = sources[0].device
    if not enabled(dev):
        return False
    return _aligned_bf16((*sources, *bank, gain, forget), 16) and _aligned_bf16((wn,), 8)


def mix3_norm_prefill(sources, bank, sp, si, bp, bi, part, p34, gain, forget, wn, shared, eps_norm):
    ext = ensure_loaded()
    tokens = sources[0].shape[0]
    tmp = _tmp_fp32_buf(sources[0].device, tokens)
    return ext.mix3_norm_prefill_cuda(
        list(sources),
        list(bank),
        sp,
        si,
        bp,
        bi,
        part,
        p34,
        gain,
        forget,
        wn,
        tmp,
        bool(shared),
        float(eps_norm),
        bool(_PDL),
    )
