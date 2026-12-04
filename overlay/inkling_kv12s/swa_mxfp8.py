"""Page-major per-32 UE8M0 MXFP8 target sliding-window (SWA) KV cache pool (INKLING_SWA_KV_FP8=1).

Stores the 40 target SWA layers in per-32 UE8M0 MXFP8 (FP8 E4M3 data + 1 UE8M0 scale byte per 32 dims):
  - Per visit per token: 2 * 8 * (128 + 4) = 2,112 B (vs 4,096 B BF16 -> 1.939x smaller)
  - Across 40 visits:    84,480 B/tok (vs 163,840 B/tok BF16 -> reclaims ~3.9-6.5 GiB VRAM!)
  - Page-major per-visit layout inside one contiguous arena (`[pages][40 visits][2][128][8][128+4]`),
    preserving zero TLB-miss locality for 1,024-key window scans.
  - Writes: fused SM120 CUDA `swa_quant_mxfp8_cuda` (no staging/overflow, zero alloc, CUDA-graph safe).
  - Decode / verify reads: SM120 CUDA `swa_partials_cuda` (kv_mode=3, both table bias c1-c4 and
    in-kernel bias c5-c8, half the GDDR7 bandwidth of BF16 SWA).
  - Prefill reads: SM120 CUDA `inkling_attn` (`kv_mode=3`, 4-warp & 8-warp, gated epilogue enabled).
"""

import logging
import os

import torch

from .storage import DIM, PAGE

LOG = logging.getLogger("inkling_kv12s")

SWA_KV_FP8 = os.environ.get("INKLING_SWA_KV_FP8", "").strip().lower() in ("1", "on", "true", "yes")
_CUDA_EXT = []
_SM_COUNTS: dict[int, int] = {}


def _ext():
    if not _CUDA_EXT:
        from . import build

        _CUDA_EXT.append(build.load(cache_dir=os.environ.get("INKLING_KV12S_CACHE") or None))
    return _CUDA_EXT[0]


def visit_token_bytes(heads=8, dim=DIM):
    """Per-visit per-token MXFP8 bytes: K+V FP8 data + per-32 UE8M0 scales (2,112 B for 8x128)."""
    return 2 * heads * (dim + dim // 32)


def visit_page_bytes(heads=8, dim=DIM):
    """Per-visit per-128-token-page MXFP8 bytes (270,336 B for 8x128; exact 128-byte aligned)."""
    return PAGE * visit_token_bytes(heads, dim)


class MXFP8SWALayer:
    """One SWA layer's page-major MXFP8 view inside StaticMXFP8SWAPool.raw."""

    is_inkling_swa_mxfp8 = True

    def __init__(self, raw, heads, page_stride, offset, num_pages):
        self.raw = raw
        self.heads = heads
        self.dim = DIM
        self.page_stride = page_stride
        self.offset = offset
        self.num_pages = num_pages
        self.limit = num_pages * PAGE
        self.device = raw.device
        fp8_bytes = 2 * PAGE * heads * DIM
        self.fp8 = torch.as_strided(
            raw,
            (num_pages, 2, PAGE, heads, DIM),
            (page_stride, PAGE * heads * DIM, heads * DIM, DIM, 1),
            offset,
        )
        self.sf = torch.as_strided(
            raw,
            (num_pages, 2, PAGE, heads, DIM // 32),
            (page_stride, PAGE * heads * (DIM // 32), heads * (DIM // 32), DIM // 32, 1),
            offset + fp8_bytes,
        )

    def write(self, loc, cache_k, cache_v):
        loc = loc.reshape(-1)
        if not loc.numel():
            return
        if not loc.is_contiguous():
            loc = loc.contiguous()
        if cache_k.dtype != torch.bfloat16:
            cache_k = cache_k.to(torch.bfloat16)
        if cache_v.dtype != torch.bfloat16:
            cache_v = cache_v.to(torch.bfloat16)
        cache_k = cache_k.reshape(-1, self.heads, self.dim)
        cache_v = cache_v.reshape(-1, self.heads, self.dim)
        if cache_k.stride(-1) != 1:
            cache_k = cache_k.contiguous()
        if cache_v.stride(-1) != 1:
            cache_v = cache_v.contiguous()
        _ext().swa_quant_mxfp8_cuda(
            loc, cache_k, cache_v, self.fp8, self.sf, self.limit, self.page_stride, self.heads
        )


def _choose_swa_splits(batch, heads_k, window_left, device, qlen=8):
    """Choose split count for SWA decode/verify.

    For low batch (B <= 2, work <= 16), capping at 16 splits leaves SMs idle and forces 3 tiles/CTA
    across a 1024-key (33-34 tile) window; allowing 17-18 splits drops work to <= 2 tiles/CTA
    while staying well inside 1 SM wave on RTX PRO 6000 (188 SMs).
    """
    max_keys = max(128, int(window_left) + max(8, int(qlen)))
    tiles = (max_keys + 31) // 32
    idx = device.index if getattr(device, "index", None) is not None else torch.cuda.current_device()
    sms = _SM_COUNTS.get(idx)
    if sms is None:
        sms = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNTS[idx] = sms
    work = max(1, batch * heads_k)
    # 2 tiles/CTA needs ceil(tiles / 2) splits (17 for 33-34 tiles); use it when work * cap <= 2 * sms.
    two_tile_splits = (tiles + 1) // 2
    cap = two_tile_splits if (work <= 16 and work * two_tile_splits <= sms * 2) else 16
    want = max(1, min(cap, (sms * 2 + work - 1) // work, tiles))
    return want


def partials(layer, q, page_table, seqused_k, rel_bias, softmax_scale, *,
             window_size_left, proj=None, cu_q=None, qmax=None):
    """SM120 CUDA split-KV MXFP8 SWA decode/verify partials (external or in-kernel rel_bias)."""
    tokens, heads_q, _ = q.shape
    batch = int(seqused_k.numel())
    group = heads_q // layer.heads
    ragged = cu_q is not None
    qlen = int(qmax) if ragged else (tokens // batch)
    extent = int(proj.shape[1]) if proj is not None else int(rel_bias.shape[-1])
    splits = _choose_swa_splits(batch, layer.heads, window_size_left, q.device, qlen=qlen)
    o_partial = torch.empty((splits, tokens, 1, heads_q, DIM), dtype=torch.float32, device=q.device)
    m_partial = torch.empty((splits, tokens, 1, heads_q), dtype=torch.float32, device=q.device)
    l_partial = torch.empty((splits, tokens, 1, heads_q), dtype=torch.float32, device=q.device)
    cu = cu_q if ragged else seqused_k  # unused when ragged=False
    _ext().swa_partials_cuda(
        q, layer.fp8, layer.sf, page_table, seqused_k, cu, rel_bias, proj,
        o_partial, m_partial, l_partial, float(softmax_scale),
        layer.page_stride, layer.num_pages, layer.heads, qlen, group, extent,
        splits, int(window_size_left), ragged, True,
    )
    return o_partial, m_partial, l_partial


def dispatch_swa_mxfp8_fa4(stock, layer, kwargs):
    """Run SM120 CUDA inkling_attn on page-major MXFP8 SWA KV (including gated epilogue)."""
    from inkling_attn import ops as attn_ops
    from inkling_attn.patch import STATS, gate_begin, gate_commit, packed_rel_projection
    from .patch import _FORWARD

    q = kwargs["q"]
    out = kwargs.get("out")
    table = kwargs["page_table"]
    seq_k = kwargs.get("cache_seqlens")
    if seq_k is None:
        seq_k = kwargs.get("seqused_k")
    cu_q = kwargs.get("cu_seqlens_q")
    context = _FORWARD.get()
    if cu_q is None and context is not None:
        cu_q = context.cu_q
    bias = kwargs.get("rel_bias")
    window = kwargs.get("window_size")
    wl = int(window[0]) if window is not None else 1023
    proj = packed_rel_projection(bias) if bias is not None else None
    if proj is None or cu_q is None or seq_k is None or not kwargs.get("causal", True):
        raise RuntimeError(
            f"inkling_kv12s(swa_mxfp8): unsupported FA4 SWA call (proj={proj is not None}, "
            f"cu_q={cu_q is not None}, seq_k={seq_k is not None}, causal={kwargs.get('causal')}, wl={wl})"
        )
    g = gate_begin(q, out, local=True) if kwargs.get("return_softmax_lse") else None
    gk = {"gate": g["gate"], "sinks": g["sinks"], "y": g["y"]} if g else {}
    res = attn_ops.swa_mxfp8_prefill_attention(
        q, layer, table, cu_q, seq_k, kwargs["softmax_scale"], wl,
        r=bias, proj=proj, out=out, w8_from=1, **gk,
    )
    if g:
        gate_commit(g, out)
        res = (out, res[1])
    STATS["kernel"] += 1
    return res if kwargs.get("return_softmax_lse") else res[0]


def make_swa_mxfp8_pool_class():
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, unwrap_write_loc
    from .swa_layout import _NoRowView

    class StaticMXFP8SWAPool(MHATokenToKVPool):
        """Target sliding-window sub-pool stored in page-major per-32 UE8M0 MXFP8."""

        is_inkling_swa_mxfp8 = True
        device_owned = True
        page_major = False

        def __init__(self, **kwargs):
            kwargs["enable_kv_cache_copy"] = False
            super().__init__(**kwargs)

        def _create_buffers(self):
            if self.page_size != PAGE or self.head_dim != DIM or self.v_head_dim != DIM:
                raise RuntimeError("inkling_kv12s(swa_mxfp8): expects 128-token pages and head_dim=128")
            heads = self.head_num
            v_bytes = visit_page_bytes(heads, DIM)
            self.num_pages = (self.size + self.page_size) // self.page_size
            self.page_bytes = v_bytes * self.layer_num
            self.raw = torch.zeros(self.num_pages * self.page_bytes, dtype=torch.uint8, device=self.device)
            self.layers = tuple(
                MXFP8SWALayer(self.raw, heads, self.page_bytes, i * v_bytes, self.num_pages)
                for i in range(self.layer_num)
            )
            self.k_buffer = _NoRowView([None] * self.layer_num)
            self.v_buffer = _NoRowView([None] * self.layer_num)
            # Pre-build CUDA extension outside CUDA graph capture
            _ext()
            LOG.info(
                "inkling_kv12s: MXFP8 SWA pool allocated: %d visits x %d pages (%d tokens), "
                "%d B/token (%.2f GiB vs %.2f GiB BF16)",
                self.layer_num, self.num_pages, self.size,
                self.page_bytes // PAGE,
                self.raw.numel() / 2**30,
                (self.num_pages * PAGE * self.layer_num * 2 * heads * DIM * 2) / 2**30,
            )

        def get_kv_size_bytes(self):
            return self.raw.numel(), 0

        def get_device_pool_infos(self):
            from sglang.srt.mem_cache.device_pool_info import (
                DevicePoolInfo,
                KVBufferLayout,
                KVBuffers,
                MHABufferInfo,
                PageEnvelopeBufferInfo,
            )
            from sglang.srt.mem_cache.hicache_storage import PoolName

            empty = tuple(
                torch.empty((0,), dtype=self.store_dtype, device=self.device)
                for _ in range(self.layer_num)
            )
            ptrs = torch.tensor([t.data_ptr() for t in empty], dtype=torch.int64, device=self.device)
            envelope = PageEnvelopeBufferInfo(
                allocation=self.raw,
                registration_bytes=self.raw.nbytes,
                pages=self.raw.view(self.num_pages, self.page_bytes),
                page_size=self.page_size,
                grow_direction="up",
            )
            layer_ids = (
                tuple(self.model_layer_ids)
                if getattr(self, "model_layer_ids", None)
                else tuple(range(self.start_layer, self.start_layer + self.layer_num))
            )
            return (
                DevicePoolInfo(
                    pool_name=PoolName.SWA,
                    indices_from_pool=PoolName.SWA,
                    layer_ids=layer_ids,
                    buffer_info=MHABufferInfo(
                        buffers=KVBuffers(
                            k=empty, v=empty, k_data_ptrs=ptrs, v_data_ptrs=ptrs, layout=KVBufferLayout.NHD,
                        ),
                        page_size=self.page_size,
                        head_num=self.head_num,
                        head_dim=DIM,
                        v_head_dim=DIM,
                        dtype=self.store_dtype,
                        device=self.device,
                        page_envelope=envelope,
                    ),
                ),
            )

        def get_v_head_dim(self):
            return DIM

        def _index(self, layer, layer_id_override):
            if layer_id_override is not None:
                return layer_id_override
            return self.model_layer_ids.index(layer.layer_id)

        def set_kv_buffer(self, layer, loc_info, cache_k, cache_v, k_scale=None, v_scale=None,
                          layer_id_override=None, dcp_kv_mask=None):
            if dcp_kv_mask is not None:
                raise RuntimeError("inkling_kv12s(swa_mxfp8): unsharded writes only")
            loc, _, _ = unwrap_write_loc(loc_info)
            if cache_k.dtype != torch.bfloat16:
                if k_scale is not None:
                    cache_k = cache_k.div(k_scale)
                if v_scale is not None:
                    cache_v = cache_v.div(v_scale)
            self.layers[self._index(layer, layer_id_override)].write(loc, cache_k, cache_v)

        def set_kv_buffer_prefix_valid(self, layer, loc_2d, commit_lens, cache_k, cache_v,
                                       k_scale=None, v_scale=None, layer_id_override=None):
            valid = torch.arange(loc_2d.shape[1], device=loc_2d.device)[None, :] < commit_lens[:, None]
            loc = torch.where(valid, loc_2d, 0)
            if cache_k.dtype != torch.bfloat16:
                if k_scale is not None:
                    cache_k = cache_k.div(k_scale)
                if v_scale is not None:
                    cache_v = cache_v.div(v_scale)
            self.layers[self._index(layer, layer_id_override)].write(loc, cache_k, cache_v)

        def clear(self):
            pass

    return StaticMXFP8SWAPool


_POOL_CLASS = []


def pool_class():
    if not _POOL_CLASS:
        _POOL_CLASS.append(make_swa_mxfp8_pool_class())
    return _POOL_CLASS[0]
