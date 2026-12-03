"""`w8gemv` (EXPERIMENTAL, not recommended: on GB10 it streams at 140-200 GB/s, below `w8tile`'s Triton launch on
the narrow-N shapes; kept as a bit-exact CUDA base for later work): the draftmx8 (MXFP8) draft linears at 1-16 rows
through csrc/w8gemv.cu, a CUDA weight-streaming GEMV
with the Triton kernel's per-output arithmetic (one ascending-k MMA chain per output, Triton's kWidth-4 operand
order inside each MMA, exact dequant to BF16, FP32 accumulation, + bias, one rounding): the same bits as _w8_mm_kernel, at a higher streaming rate on the narrow-N
shapes. Built with torch.utils.cpp_extension at draft prepare (before any CUDA graph capture) into
INKLING_DRAFT_W8GEMV_CACHE (default ~/.cache/inkling-draftbytes-w8gemv/<tag>); a later start with the same
inputs only imports the built .so.

Variant (cfg = MT * 1000 + WPC * 100 + D * 10 + XD): MT n-tiles of 8 weight rows per warp, WPC warps per CTA, D
steps of 64 bytes of weights a lane keeps in flight, XD steps of activations. INKLING_DRAFT_W8GEMV_CFG forces one variant for every shape; by default
choose_cfg() picks per shape (the GB10 table below).
"""

from __future__ import annotations

import hashlib
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "csrc", "w8gemv.cu")
NAME = "inkling_draftbytes_w8gemv"
VARIANTS = (1142, 1144, 1182, 1184, 1242, 1244, 1282, 1284, 1442, 1444, 1482, 1484)
MAX_ROWS = 16

_EXT = None
_SM120_WS: dict[int, object] = {}
_SM120_OK: dict[int, bool] = {}
_SM_COUNTS: dict[int, int] = {}
INFO: dict = {}

# (N, K) -> cfg, from the GB10 microbenchmark (2026-11-22); other shapes: DEFAULT_CFG
TABLE: dict = {}
DEFAULT_CFG = 1242  # best or within 3 % of best on every draft shape at 1-16 rows (GB10, 2026-11-22)

# Pre-allocated L2 split-K FP32 workspace capacity (elements): covers hot8 (sk=2, M=64, N=16384) and o_proj/down (sk=5, M=32, N=2304).
SM120_WS_ELEMS = 2 * 64 * 16384


def sm120_enabled() -> bool:
    return os.environ.get("INKLING_DRAFT_W8GEMV_SM120", "1").strip().lower() not in ("0", "off", "false", "no")


def sm120_supported(device) -> bool:
    if not sm120_enabled():
        return False
    import torch

    if not torch.cuda.is_available():
        return False
    idx = device.index if getattr(device, "index", None) is not None else torch.cuda.current_device()
    ok = _SM120_OK.get(idx)
    if ok is None:
        major, _ = torch.cuda.get_device_capability(idx)
        ok = (major == 12)
        _SM120_OK[idx] = ok
    return ok


def prepare_sm120(device, cache_dir: str | None = None):
    """Eagerly load the SM120 CUDA extension and allocate the split-K workspace before CUDA graph capture."""
    if not sm120_supported(device):
        return None
    import torch

    ext = load(cache_dir=cache_dir)
    idx = device.index if getattr(device, "index", None) is not None else torch.cuda.current_device()
    if idx not in _SM120_WS:
        _SM120_WS[idx] = torch.empty(SM120_WS_ELEMS, dtype=torch.float32, device=device)
    return ext


def sm120_pack_eligible(pack) -> bool:
    """Return True if pack layout is eligible for SM120 GEMV kernels (does not require N % 128 == 0)."""
    from .quant import SCALE_E8M0, SCALE_FP32

    if pack is None or pack.k % 128 != 0 or pack.n % 16 != 0:
        return False
    if pack.q.element_size() != 1 or not pack.q.is_contiguous() or pack.q.data_ptr() % 16 != 0:
        return False
    if pack.scale is None or not pack.scale.is_contiguous():
        return False
    if pack.scale_kind == SCALE_E8M0 and pack.group == 32:
        return pack.scale.data_ptr() % 4 == 0
    if pack.scale_kind == SCALE_FP32 and pack.group == pack.k and pack.scale.numel() == pack.n:
        return pack.scale.data_ptr() % 16 == 0
    return False


def _device_sms(device) -> int:
    import torch

    idx = device.index if getattr(device, "index", None) is not None else torch.cuda.current_device()
    sms = _SM_COUNTS.get(idx)
    if sms is None:
        sms = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNTS[idx] = sms
    return sms


def _sm120_plan(pack, rows: int, sms: int = 188):
    """Return (kind, args) for SM120 fast path where it beats b12x / Triton / old w8gemv, else None.

    Verified cold-L2 CUDA-graphed SM120 winners on RTX PRO 6000 (0.000000 cosine error vs FP32 dequant ref):
      - conv_proj (576x2304, N%128!=0): 8.19us vs 20.48-22.53us old w8gemv (2.5-2.75x) and 10.24us bf16 @ M=32
      - o_proj (2304x4096) & down (2304x6912): 1.38x-2.00x vs b12x across M=1..32
      - qkv (6144x2304): narrow(1,8) @ M<=8 (18.4us), b12x @ M=9..32 (18.4us)
      - gate_up (13824x2304): narrow(1,8) @ M<=8, narrow(2,4) @ M=9..16 (30.7us), b12x @ M=17..32
      - hot8 (16384x2304 FP8 row-scaled): 1.01x-1.24x vs Triton across M=1..64
    On <128 SM SM120 GPUs (RTX PRO 4500, 82 SMs), cap smem split-K to sk<=4 so narrow-N linears
    stay within 1 resident wave (144 CTAs <= 2*82) without extra split-K reduction traffic.
    """
    from .quant import SCALE_E8M0, SCALE_FP32

    if rows <= 0 or not sm120_pack_eligible(pack):
        return None

    n, k = pack.n, pack.k
    sk_cap = 6 if sms >= 128 else 4
    if pack.scale_kind == SCALE_E8M0 and pack.group == 32:
        if n <= 2304 and k >= 4096:
            if rows <= 8:
                return ("narrow", (1, 8)) if k <= 4096 else ("smem", (min(6, sk_cap), 8, 1))
            if rows <= 16:
                return ("smem", (min(4 if k <= 4096 else 5, sk_cap), 8, 1))
            if rows <= 32:
                return ("smem", (min(5, sk_cap), 4, 2))
            return None
        if n <= 1024:
            if rows <= 8:
                return ("narrow", (1, 8)) if n < 1024 else ("narrow", (1, 4))
            if rows <= 32:
                return ("smem", (min(6 if n < 1024 else 4, sk_cap), 4, 1))
            return None
        if rows <= 8:
            return ("narrow", (1, 8))
        if rows <= 16:
            if n <= 4096:
                return ("narrow", (1, 4))
            if n <= 8192:
                return None  # b12x wins on qkv (6144x2304) at M=9..16
            return ("narrow", (2, 4))
        if rows <= 32 and n <= 4096:
            return ("narrow", (1, 4))
        return None

    if pack.scale_kind == SCALE_FP32 and pack.group == k and pack.scale.numel() == n:
        if rows <= 8:
            return ("smem", (1, 8, 1))
        if rows <= 16:
            return ("narrow", (1, 2))
        if rows <= 32:
            return ("narrow", (2, 1))
        if rows <= 64 and 2 * rows * n <= SM120_WS_ELEMS:
            return ("smem", (2, 8, 1))
    return None


def sm120_eligible(pack, rows: int, device) -> bool:
    return _EXT is not None and sm120_supported(device) and _sm120_plan(pack, rows, _device_sms(device)) is not None


def linear_sm120(x, pack, bias=None, *, pdl: bool = True, out=None):
    """x[..., K] (BF16) @ dequant(pack)^T (+ bias) -> BF16 [..., N] via SM120 zero-shuffle split-K kernels."""
    import torch

    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    rows = int(x2.shape[0])
    plan = _sm120_plan(pack, rows, _device_sms(x2.device))
    if plan is None:
        return None
    if x2.stride(-1) != 1 or (rows > 1 and (x2.stride(0) % 8 != 0 or x2.stride(0) < x2.shape[1])):
        x2 = x2.contiguous()
    if x2.data_ptr() % 16 != 0:
        x2 = x2.clone()
    out_direct = (
        out is not None
        and out.is_cuda
        and out.device == x2.device
        and out.dtype == torch.bfloat16
        and out.dim() == 2
        and out.shape == (rows, pack.n)
        and out.stride(1) == 1
        and (rows == 1 or (out.stride(0) % 2 == 0 and out.stride(0) >= pack.n))
        and out.data_ptr() % 4 == 0
    )
    y = out if out_direct else torch.empty((rows, pack.n), dtype=torch.bfloat16, device=x2.device)
    kind, params = plan
    if kind == "narrow":
        mt, wk = params
        _EXT.w8gemv_narrow_sm120(x2, pack.q, pack.scale, bias, y, pack.scale_kind, mt, wk, pdl)
    else:
        sk, wpc, mt = params
        idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
        ws = _SM120_WS.get(idx) if sk > 1 else None
        if sk > 1 and (ws is None or ws.numel() < sk * rows * pack.n):
            ws = torch.empty(max(SM120_WS_ELEMS, sk * rows * pack.n), dtype=torch.float32, device=x2.device)
            _SM120_WS[idx] = ws
        _EXT.w8gemv_smem_sm120(x2, pack.q, pack.scale, bias, y, ws, pack.scale_kind, sk, wpc, mt, pdl)
    if out is not None and not out_direct:
        out.copy_(y.view_as(out))
        return out
    return y if out_direct else y.view(*lead, pack.n)


def cuda_flags(arch: str = "120a"):
    return [f"-gencode=arch=compute_{arch},code=sm_{arch}", "-O3", "-std=c++20", "-lineinfo",
            "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__"]


def load(cache_dir: str | None = None, verbose: bool = False):
    global _EXT
    if _EXT is not None:
        return _EXT
    import torch
    from torch.utils import cpp_extension

    flags = cuda_flags()
    h = hashlib.sha256()
    with open(SOURCE, "rb") as f:
        h.update(f.read())
    h.update("\0".join(flags).encode() + f"\0{torch.__version__}\0{torch.version.cuda}".encode())
    cache_dir = cache_dir or os.environ.get("INKLING_DRAFT_W8GEMV_CACHE", "").strip() or os.path.join(
        os.path.expanduser("~"), ".cache", "inkling-draftbytes-w8gemv")
    build_dir = os.path.join(cache_dir, h.hexdigest()[:16])
    os.makedirs(build_dir, exist_ok=True)
    cached = any(f.endswith(".so") and f.startswith(NAME) for f in os.listdir(build_dir))
    t0 = time.monotonic()
    ext = cpp_extension.load(name=NAME, sources=[SOURCE], extra_cuda_cflags=flags, build_directory=build_dir,
                             verbose=verbose)
    if not callable(getattr(ext, "w8gemv", None)):
        raise RuntimeError(f"inkling_draftbytes: w8gemv extension in {build_dir} lacks w8gemv()")
    INFO.update(build_dir=build_dir, cached=cached, seconds=time.monotonic() - t0)
    _EXT = ext
    return ext


def choose_cfg(n: int, k: int, forced: int = 0) -> int:
    if forced:
        return forced
    return TABLE.get((n, k), DEFAULT_CFG)


def eligible_pack(pack) -> bool:
    """MX packs (e8m0 scales per 32) whose shape the kernel takes."""
    from .quant import SCALE_E8M0

    return (
        pack.scale_kind == SCALE_E8M0
        and pack.group == 32
        and pack.q.element_size() == 1
        and pack.q.is_contiguous()
        and pack.scale is not None
        and pack.scale.is_contiguous()
        and pack.k % 64 == 0
        and pack.n % 16 == 0
    )


def bias_ok(bias, n: int) -> bool:
    """The kernel adds a BF16 bias in FP32, as the Triton kernel does with a BF16 bias; anything else: Triton."""
    import torch

    return bias is None or (bias.dtype == torch.bfloat16 and bias.dim() == 1 and bias.shape[0] == n
                            and bias.is_contiguous())


def linear(x, pack, bias, cfg: int):
    """x[..., K] (BF16, 1-16 rows) @ dequant(pack)^T (+ bias) -> BF16 [..., N]."""
    import torch

    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if x2.stride(-1) != 1 or (x2.shape[0] > 1 and (x2.stride(0) % 4 or x2.stride(0) < x2.shape[1])):
        x2 = x2.contiguous()
    if x2.data_ptr() % 8:
        x2 = x2.clone()
    out = torch.empty((x2.shape[0], pack.n), dtype=torch.bfloat16, device=x2.device)
    _EXT.w8gemv(x2, pack.q, pack.scale, bias, out, cfg)
    return out.view(*lead, pack.n)
