"""Host dispatch for SM120 native CUDA decode fusion in inkling_pfuse.

Provides bit-exact (0 differing bits vs stock SGLang) decode/target-verify fusion for T <= 64, D = 2304:
  - resnorm_decode:  single-launch attn_res + rms_norm (1.30x-2.13x vs stock)
  - loop_mix_decode: single-launch attn_res(state) + attn_res(bank) + _controller_norm,
                     decode-tiled _controller_down (16x16x256 up to T=64, 2.20x-2.42x at T=32/64),
                     stock _controller_mix, and fused 3-weight RMSNorm for global layers (3.3x)

All buffers come from the PyTorch caching allocator with zero host-device syncs: CUDA-graph safe.
"""

import os
import torch
import triton

D = 2304
MAX_TOKENS = 64
MAX_SOURCES = 6
NBP = 2
EPS_ATTN_RES = 1e-6
EPS_CTRL = 1e-6
_USE_CUDA_MIX = os.environ.get("INKLING_PFUSE_CUDA_MIX", "1").strip().lower() not in ("0", "off", "false", "no")

_SM12X_CACHE = {}
_EXT = None
_K = {}


def is_sm12x(device):
    idx = device.index if isinstance(device, torch.device) else int(device)
    if idx is None:
        idx = torch.cuda.current_device()
    cached = _SM12X_CACHE.get(idx)
    if cached is None:
        major, _ = torch.cuda.get_device_capability(idx)
        cached = major == 12
        _SM12X_CACHE[idx] = cached
    return cached


def ensure_loaded():
    global _EXT
    if _EXT is None:
        from . import decode_build

        _EXT = decode_build.load()
    return _EXT


def _kernels():
    if not _K:
        from sglang.kernels.ops.elementwise import inkling2_loop
        from sglang.kernels.ops.layernorm.inkling2_rms_norm import rms_norm

        _K.update(
            down=inkling2_loop._controller_down,
            mix=inkling2_loop._controller_mix,
            sm_count=inkling2_loop._sm_count,
            rms_norm=rms_norm,
            pdl=bool(inkling2_loop.is_arch_support_pdl()),
        )
    return _K


def check_sources(sources, extra=()):
    if not sources or len(sources) > MAX_SOURCES:
        return False
    base = sources[0]
    if base.ndim != 2 or base.dtype != torch.bfloat16 or not base.is_cuda:
        return False
    tokens, width = base.shape
    if width != D or tokens < 1 or tokens > MAX_TOKENS:
        return False
    for t in (*sources, *extra):
        if t is None:
            continue
        if (
            t.shape != base.shape
            or t.dtype != torch.bfloat16
            or t.device != base.device
            or not t.is_contiguous()
            or (t.data_ptr() & 15) != 0
        ):
            return False
    return True


def resnorm_decode(sources, addend, queries, norm_weights, eps_norm, normalize_values):
    ext = ensure_loaded()
    k = _kernels()
    return ext.resnorm_decode_cuda(
        list(sources),
        addend,
        queries,
        list(norm_weights),
        EPS_ATTN_RES,
        float(eps_norm),
        bool(normalize_values),
        k["pdl"],
    )


def loop_mix_decode(
    sources,
    addend,
    state_queries,
    normalize_values,
    bank,
    bank_queries,
    down,
    gain,
    forget,
    norm_weights,
    eps_norm,
):
    ext = ensure_loaded()
    k = _kernels()
    pdl = k["pdl"]
    launch = {"launch_pdl": True} if pdl else {}

    # 1. Single-launch fused attn_res(state) + attn_res(bank) + _controller_norm
    dest, msg, normed = ext.loop_prep_decode_cuda(
        list(sources),
        addend,
        state_queries,
        list(bank),
        bank_queries,
        EPS_ATTN_RES,
        EPS_CTRL,
        bool(normalize_values),
        pdl,
    )

    num, rank, width2 = down.shape
    tokens = sources[0].shape[0]
    width = D
    groups = triton.cdiv(width2, 1024)
    # Stock uses 16x16x256 only for tokens <= 16 and switches to 64x64x128 for T=17..64,
    # launching only 5-15 CTAs on 188 SMs. Keeping 16x16x256 through T <= 64 is bit-exact
    # (0 FP32 diffs) and 2.20x-2.42x faster on SM120.
    partials = torch.empty((num, groups, tokens, rank), dtype=torch.float32, device=dest.device)
    k["down"][(triton.cdiv(tokens, 16), triton.cdiv(rank, 16), num * groups)](
        normed,
        down,
        partials,
        tokens,
        rank,
        width2,
        True,
        16,
        16,
        256,
        pdl,
        num_warps=4,
        num_stages=3,
        enable_fp_fusion=False,
        **launch,
    )

    if (
        _USE_CUDA_MIX
        and rank == 64
        and groups == 5
        and width == D
        and num in (1, 3)
        and not (tokens == 16 and num == 3)
        and gain.dtype == torch.bfloat16
        and forget.dtype == torch.bfloat16
        and gain.is_contiguous()
        and forget.is_contiguous()
        and (gain.data_ptr() & 15) == 0
        and (forget.data_ptr() & 15) == 0
    ):
        out = ext.controller_mix_decode_cuda(partials, gain, forget, dest, msg, pdl)
    else:
        out = torch.empty((num, tokens, width), dtype=torch.float32, device=dest.device)
        # 16x64/w4 is bit-exact and faster for T<=16, num==1 (T<=64), and T>=48; 32x64/w8 wins num==3 at T=17..47.
        dec_mix = (tokens <= 16) or (num == 1) or (tokens >= 48)
        mix_m, mix_n = (16, 64) if dec_mix else (32, 64)
        row_blocks, col_tiles = triton.cdiv(tokens, mix_m), triton.cdiv(width, mix_n)
        tiles_per_program = (
            1
            if dec_mix
            else max(1, col_tiles * row_blocks * num // (12 * k["sm_count"](dest.device.index)))
        )
        dest_stride = 0 if dest.shape[0] == 1 else tokens * width
        msg_stride = tokens * width
        k["mix"][(row_blocks, num, triton.cdiv(col_tiles, tiles_per_program))](
            partials,
            gain,
            forget,
            dest,
            msg,
            out,
            tokens,
            dest_stride,
            msg_stride,
            width,
            rank,
            max(16, triton.next_power_of_2(rank)),
            groups,
            mix_m,
            mix_n,
            tiles_per_program * mix_n,
            1 if dec_mix else 3,
            pdl,
            num_warps=4 if dec_mix else 8,
            enable_fp_fusion=False,
            **launch,
        )

    if len(norm_weights) in (1, 3) and all(
        w.dtype == torch.bfloat16 and w.is_contiguous() and (w.data_ptr() & 7) == 0 for w in norm_weights
    ):
        return ext.rms_norm_decode_bf16_cuda(out, list(norm_weights), float(eps_norm), pdl)
    if len(norm_weights) == 1:
        return k["rms_norm"](out[0], norm_weights[0], eps=eps_norm, output_dtype=torch.bfloat16)
    return ext.rms_norm_multi3_bf16_cuda(
        out, norm_weights[0], norm_weights[1], norm_weights[2], float(eps_norm), pdl
    )
