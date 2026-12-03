"""Python entry point of the inkling_attn kernel (imported on the GPU path only)."""

from . import build

D_REL = 16
HEAD_DIM = 128


import os
import weakref

WARPS = int(os.environ.get("INKLING_ATTN_WARPS", "4"))  # 4: BM 64, 2 CTAs / SM; 8: BM 128, 1 CTA / SM
PACKED_PROJ = True  # repack proj once per layer weight so each lane loads its B fragment with one 8-byte load
CACHE_PROJP = os.environ.get("INKLING_ATTN_CACHE_PROJP", "1").strip().lower() not in ("", "0", "off", "false", "no")
# Global layers with WARPS 4 (BF16 and packed KV): a request whose prefix holds >= W8_FROM keys runs on 8 warps
# (BM 128), the others on 4 (two launches, requests picked on the device). BM 64 holds ~71 TF/s up to ~256K prefix
# keys in isolation (~150K in serving) and falls to ~47 TF/s at 512K-1M; BM 128 holds ~69 TF/s at every prefix and
# is ~3-5 % slower below 256K. Bit-identical rows either way. 0 = off.
W8_FROM = int(os.environ.get("INKLING_ATTN_W8_FROM", "131072"))
# SM120 native MXFP8 prefill attention for global causal layers (wl < 0, T >= MXFP8_MIN_Q):
#   INKLING_ATTN_MXFP8_PV=1 : 2a — exact BF16 QK^T + exact rel_bias + exact lse/sink + SM120 MXFP8 PV (+15-16%, cos=0.99959)
#   INKLING_ATTN_MXFP8_QK=1 : 2b test candidate — SM120 MXFP8 QK^T + exact rel_bias + SM120 MXFP8 PV (+43-45%)
#   INKLING_ATTN_MXFP8_QK_SMOOTH=1 : batch-wide K-mean smoothing + exact LSE/gate_sink correction when MXFP8_QK=1
#   INKLING_ATTN_MXFP8_DIRECT_KV12S=1 : direct kv12s -> MXFP8 V (+ K) CUDA unpack, skipping BF16 V scratch round-trip
MXFP8_QK = os.environ.get("INKLING_ATTN_MXFP8_QK", "").strip().lower() in ("1", "on", "true", "yes")
MXFP8_PV = MXFP8_QK or os.environ.get("INKLING_ATTN_MXFP8_PV", "").strip().lower() in ("1", "on", "true", "yes")
MXFP8_QK_SMOOTH = os.environ.get("INKLING_ATTN_MXFP8_QK_SMOOTH", "1").strip().lower() not in ("", "0", "off", "false", "no")
MXFP8_DIRECT_KV12S = os.environ.get("INKLING_ATTN_MXFP8_DIRECT_KV12S", "1").strip().lower() not in ("", "0", "off", "false", "no")
MXFP8_MIN_Q = int(os.environ.get("INKLING_ATTN_MXFP8_MIN_Q", "1024"))
_MX_BUF = {}
_PROJP_CACHE = {}


def get_packed_proj(ext, proj, packed=True):
    """Return (projp, projp_ready). Caches pre-packed projp outside CUDA graph capture to avoid 48 pack_proj launches/chunk."""
    import torch

    if not packed:
        return None, False
    if CACHE_PROJP and hasattr(ext, "pack_proj_only"):
        key = (proj.data_ptr(), proj._version, tuple(proj.shape), proj.device.index)
        cached = _PROJP_CACHE.get(key)
        if cached is not None:
            ref, buf = cached
            if ref() is proj:
                return buf, True
        if not torch.cuda.is_current_stream_capturing():
            buf = torch.empty(((proj.shape[1] + 1) * D_REL,), dtype=torch.bfloat16, device=proj.device)
            ext.pack_proj_only(proj, buf)
            # One-time sync per unique static layer weight so any stream / CUDA graph capture sees materialized bytes.
            torch.cuda.synchronize(proj.device)
            if len(_PROJP_CACHE) > 256:
                _PROJP_CACHE.clear()
            _PROJP_CACHE[key] = (weakref.ref(proj), buf)
            return buf, True
    return torch.empty(((proj.shape[1] + 1) * D_REL,), dtype=torch.bfloat16, device=proj.device), False


def _mx_scratch(device, num_pages, page_size, hkv, need_k):
    import torch

    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, page_size, hkv)
    entry = _MX_BUF.get(key)
    if entry is not None and entry["pages"] >= num_pages and (not need_k or entry["k_fp8"] is not None):
        return entry["v_fp8"], entry["v_sf"], entry["k_fp8"], entry["k_sf"], entry["k_mean"], entry["k_mean_ws"]
    if torch.cuda.is_current_stream_capturing():
        return None
    pages = max(num_pages, entry["pages"] if entry is not None else 0)
    v_fp8 = torch.empty((pages, page_size // 32, hkv, HEAD_DIM, 32), dtype=torch.uint8, device=device)
    # Initialize v_sf/k_sf to 1 (2^-126) so UE8M0 NaN (0xFF) can never linger in untouched/tail blocks.
    v_sf = torch.ones((pages, page_size // 32, hkv, HEAD_DIM), dtype=torch.uint8, device=device)
    k_fp8 = torch.empty((pages, page_size, hkv, HEAD_DIM), dtype=torch.uint8, device=device) if need_k else None
    k_sf = torch.ones((pages, page_size // 64, hkv, 64, 4), dtype=torch.uint8, device=device) if need_k else None
    k_mean = torch.zeros((hkv, HEAD_DIM), dtype=torch.float32, device=device) if need_k else None
    k_mean_ws = torch.empty((16, hkv, HEAD_DIM + 1), dtype=torch.float32, device=device) if need_k else None
    _MX_BUF[key] = {
        "pages": pages, "v_fp8": v_fp8, "v_sf": v_sf, "k_fp8": k_fp8, "k_sf": k_sf,
        "k_mean": k_mean, "k_mean_ws": k_mean_ws,
    }
    return v_fp8, v_sf, k_fp8, k_sf, k_mean, k_mean_ws


def use_direct_kv12s_mx(q_tokens):
    return bool(MXFP8_PV and MXFP8_DIRECT_KV12S and PACKED_PROJ and q_tokens >= MXFP8_MIN_Q)


def prefill_attention(q, k_cache, v_cache, page_table, cu_seqlens_q, seqused_k, r, proj, softmax_scale,
                      window_left, out=None, packed=None, warps=None, w8_from=None, lse=None, gate=None, sinks=None,
                      y=None, zero_tail=True):
    """FA4-compatible (out, lse) of the Inkling prefill attention with the relative bias computed in-kernel.

    q [T, H, 128] bf16; k_cache / v_cache [pages, page_size, H_kv, 128] bf16; page_table [B, max_pages] int32;
    cu_seqlens_q [n_req + 1] int32; seqused_k [n_req] int32 (prefix + new tokens); r [T, H, 16] bf16 (after the
    rel L2 clip, the RelLogitsProj input); proj [16, rel_extent] bf16; window_left: the layer's left window
    (sliding-window layers, rel_extent == window_left + 1) or None / negative (global causal layers).
    Returns out [T, H, 128] fp32 and lse [H, T] fp32 (FA4's varlen layout). Rows past cu_seqlens_q[-1] are not
    written. With gate [T, H*128] / sinks [T, H] / y [T, H*128] (any layer): the kernel writes
    y = bf16(out * sigmoid(gate) * sigmoid(lse - sink)) (SGLang's gate_sink on these values) instead of out and
    returns (y, lse). It first zeroes y's rows past cu_seqlens_q[-1] on the device; zero_tail=False skips that
    for a second launch into the same y (whose first launch already did it).
    """
    import torch

    ext = build.load()
    t, heads, _ = q.shape
    if out is None:
        out = torch.empty((t, heads, HEAD_DIM), dtype=torch.float32, device=q.device)
    if lse is None:
        lse = torch.empty((heads, t), dtype=torch.float32, device=q.device)
    wl = -1 if window_left is None or window_left < 0 else int(window_left)
    if r.stride(-1) != 1:
        r = r.contiguous()
    packed = PACKED_PROJ if packed is None else packed
    projp, projp_ready = get_packed_proj(ext, proj, packed=packed)
    if (
        MXFP8_PV
        and wl < 0
        and t >= MXFP8_MIN_Q
        and packed
        and k_cache.size(1) % 64 == 0
        and hasattr(ext, "fwd_mx")
    ):
        scratch = _mx_scratch(
            q.device, int(k_cache.size(0)), int(k_cache.size(1)), int(k_cache.size(2)), MXFP8_QK
        )
        if scratch is not None:
            v_fp8, v_sf, k_fp8, k_sf, k_mean, k_mean_ws = scratch
            ext.fwd_mx(
                q, k_cache, v_cache, page_table, cu_seqlens_q, seqused_k, r, proj, out, lse, float(softmax_scale),
                projp, v_fp8, v_sf, k_fp8=k_fp8, k_sf=k_sf,
                k_mean=(k_mean if (MXFP8_QK and MXFP8_QK_SMOOTH) else None),
                gate=gate, sinks=sinks, y=y, zero_tail=bool(zero_tail), projp_ready=projp_ready,
                k_mean_ws=(k_mean_ws if (MXFP8_QK and MXFP8_QK_SMOOTH) else None),
            )
            return (out, lse) if y is None else (y, lse)
    ext.fwd(q, k_cache, v_cache, page_table, cu_seqlens_q, seqused_k, r, proj, out, lse, float(softmax_scale), wl,
            projp, WARPS if warps is None else int(warps),
            w8_from_keys=W8_FROM if w8_from is None else int(w8_from), gate=gate, sinks=sinks, y=y,
            zero_tail=bool(zero_tail), projp_ready=projp_ready)
    return (out, lse) if y is None else (y, lse)


def prefill_attention_mx_packed(q, layer, ids, ends, num_dst, k_bf16, local_page_table, cu_seqlens_q, seqused_k,
                                r, proj, softmax_scale, *, out=None, lse=None, gate=None, sinks=None, y=None,
                                zero_tail=True, mx_qk=None, smooth_k=None):
    """Direct kv12s -> MXFP8 global prefill attention (skips BF16 V scratch round-trip completely)."""
    import torch

    ext = build.load()
    if not hasattr(ext, "fwd_mx_packed"):
        return None
    use_qk = MXFP8_QK if mx_qk is None else bool(mx_qk)
    use_smooth = (MXFP8_QK_SMOOTH if smooth_k is None else bool(smooth_k)) and use_qk
    scratch = _mx_scratch(q.device, int(num_dst), 128, int(layer.heads), use_qk)
    if scratch is None:
        return None
    v_fp8, v_sf, k_fp8, k_sf, k_mean, k_mean_ws = scratch
    t, heads, _ = q.shape
    if out is None:
        out = torch.empty((t, heads, HEAD_DIM), dtype=torch.float32, device=q.device)
    if lse is None:
        lse = torch.empty((heads, t), dtype=torch.float32, device=q.device)
    if r.stride(-1) != 1:
        r = r.contiguous()
    projp, projp_ready = get_packed_proj(ext, proj, packed=True)
    planes = [*layer.planes, layer.stage, layer.overflow]
    ext.fwd_mx_packed(
        q, planes, ids, ends, int(num_dst),
        None if use_qk else k_bf16,
        local_page_table, cu_seqlens_q, seqused_k, r, proj, out, lse, float(softmax_scale),
        projp, v_fp8, v_sf,
        k_fp8=k_fp8 if use_qk else None,
        k_sf=k_sf if use_qk else None,
        k_mean=k_mean if use_smooth else None,
        gate=gate, sinks=sinks, y=y, zero_tail=bool(zero_tail), projp_ready=projp_ready,
        k_mean_ws=k_mean_ws if use_smooth else None,
    )
    return (out, lse) if y is None else (y, lse)


def swa_mxfp8_prefill_attention(q, layer, page_table, cu_seqlens_q, seqused_k, softmax_scale, window_left, *,
                                r, proj, out=None, lse=None, warps=None, w8_from=None, gate=None, sinks=None, y=None,
                                zero_tail=True):
    """Fused projected-bias sliding-window prefill reading page-major MXFP8 SWA KV directly."""
    import torch

    t, heads, _ = q.shape
    if out is None:
        out = torch.empty((t, heads, HEAD_DIM), dtype=torch.float32, device=q.device)
    if lse is None:
        lse = torch.empty((heads, t), dtype=torch.float32, device=q.device)
    if r.stride(-1) != 1:
        r = r.contiguous()
    ext = build.load()
    projp, projp_ready = get_packed_proj(ext, proj, packed=PACKED_PROJ)
    planes = [layer.fp8, layer.sf]
    wl = int(window_left)
    ext.fwd(q, layer.raw, layer.raw, page_table, cu_seqlens_q, seqused_k, r, proj, out, lse,
            float(softmax_scale), wl, projp, WARPS if warps is None else int(warps), planes,
            W8_FROM if w8_from is None else int(w8_from), gate=gate, sinks=sinks, y=y, zero_tail=bool(zero_tail),
            projp_ready=projp_ready)
    return (out, lse) if y is None else (y, lse)


def packed_prefill_attention(q, layer, page_table, cu_seqlens_q, seqused_k, softmax_scale, *,
                             r, proj, out=None, warps=None, w8_from=None, gate=None, sinks=None, y=None,
                             zero_tail=True):
    """Run fused projected-bias prefill with exact KV reconstructed in shared memory."""
    import torch

    from inkling_kv12s.storage import validate_paged

    validate_paged(q, layer, page_table, seqused_k, cu_seqlens_q)
    t, heads, _ = q.shape
    if out is None:
        out = torch.empty((t, heads, HEAD_DIM), dtype=torch.float32, device=q.device)
    lse = torch.empty((heads, t), dtype=torch.float32, device=q.device)
    if r.stride(-1) != 1:
        r = r.contiguous()
    ext = build.load()
    projp, projp_ready = get_packed_proj(ext, proj, packed=PACKED_PROJ)
    planes = [*layer.planes, layer.stage, layer.overflow]
    ext.fwd(q, layer.raw, layer.raw, page_table, cu_seqlens_q, seqused_k, r, proj, out, lse,
            float(softmax_scale), -1, projp, WARPS if warps is None else int(warps), planes,
            W8_FROM if w8_from is None else int(w8_from), gate=gate, sinks=sinks, y=y, zero_tail=bool(zero_tail),
            projp_ready=projp_ready)
    return (out, lse) if y is None else (y, lse)
