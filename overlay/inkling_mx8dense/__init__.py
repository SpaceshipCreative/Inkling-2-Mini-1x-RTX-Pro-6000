"""SM120 b12x MXFP8 dense projections (qkvr, o_proj) for large-M prefill.

On RTX PRO 6000 Blackwell (sm_120), FlashInfer's b12x MXFP8 block-scaled GEMM
(UE8M0 per-32 block scales) runs ~1.22x-1.36x faster than cuBLAS BF16 (including
dynamic activation quantization) at prefill batch sizes while using less energy
per FLOP under a 280 W Max-Q cap.

Weight layout deduplication:
  When q/k/v split sizes are multiples of 128 (Inkling-2-Mini: q=3072, k=1024,
  v=1024, rest=3480->3584), qkvr is packed once as a single 128-row-aligned
  buffer [q | rest_pad | k | v] (8704 rows). Because b12x's 128x4 swizzled
  scales are tile-independent per 128 rows, both single-source (full) and
  3-source ([q|rest], k, v) GEMMs slice the exact same MXFP8 buffer zero-copy,
  reclaiming ~491 MB VRAM across 24 layers with identical quantized bytes.

Below the SM120 crossover thresholds (decode, verify, and small prefills), calls
fall straight through to the existing BF16 / inkling_prefill / inkling_pico12
paths with zero overhead.

Env:
  INKLING_MX8DENSE               comma list: qkvr, oproj, all (unset/0 = off)
  INKLING_MX8DENSE_MIN_SPLIT     min M for full 3-source MXFP8 qkvr (default 2304)
  INKLING_MX8DENSE_MIN_SPLIT_QR  min M for hybrid 3-source ([q|rest] MXFP8 + k/v BF16 cuBLAS; default = MIN_SPLIT)
  INKLING_MX8DENSE_MIN_SINGLE    min M for single-source qkvr (default 1792)
  INKLING_MX8DENSE_MIN_OPROJ     min M for wo_ud o_proj (default 2048)
"""

from __future__ import annotations

import os
import sys

MARK_QKVR = "_inkling_mx8dense_qkvr"
MARK_OPROJ = "_inkling_mx8dense_oproj"
STATE = {"installed": False, "parts": (), "packed_qkvr": 0, "packed_oproj": 0}


def _log(msg: str) -> None:
    print(f"[inkling_mx8dense pid={os.getpid()}] {msg}", file=sys.stderr, flush=True)


def _parse_parts(raw: str) -> tuple[str, ...]:
    raw = (raw or "").strip().lower()
    if not raw or raw in ("0", "false", "off", "none"):
        return ()
    if raw in ("1", "true", "on", "all"):
        return ("qkvr", "oproj")
    out = []
    for tok in raw.split(","):
        tok = tok.strip()
        if tok in ("qkvr", "oproj") and tok not in out:
            out.append(tok)
    return tuple(out)


def _pad_rows(w, align: int = 32):
    import torch

    n = w.shape[0]
    rem = n % align
    if rem == 0:
        return w.contiguous(), n
    pad = align - rem
    return torch.cat([w, torch.zeros((pad, w.shape[1]), dtype=w.dtype, device=w.device)], dim=0), n


def _slice_swizzled_sf(sf, row0: int, row1: int, total_rows: int, scale_k: int):
    """Zero-copy row-tile slice into a 128x4 swizzled UE8M0 scale buffer (1D or 2D)."""
    if row0 % 128 != 0 or row1 % 128 != 0 or total_rows % 128 != 0:
        return None
    if sf.ndim == 1 and sf.numel() == total_rows * scale_k:
        return sf[row0 * scale_k : row1 * scale_k]
    if sf.ndim == 2 and sf.shape == (total_rows, scale_k):
        return sf[row0:row1]
    return None


def _pack_qkvr(layer, split_sizes):
    """Pre-quantize qkvr weight into b12x MXFP8 slices (cached on module outside graph capture).

    Uses a single deduplicated 128-row-aligned buffer [q | rest_pad | k | v] whenever
    q/k/v are multiples of 128 and sf matches 128x4 tile layout, saving ~491 MB across 24 layers.
    """
    import torch
    from flashinfer import mxfp8_quantize

    w = layer.weight
    if w.ndim != 2 or w.dtype != torch.bfloat16 or not w.is_cuda or w.shape[1] % 128 != 0:
        return None
    w_ptr, w_ver = w.data_ptr(), w._version
    if w.stride() == (0, 0):
        pico_pack = layer.__dict__.get("_pico12")
        if pico_pack is None:
            return None
        from inkling_pico12 import ops as pico_ops

        w = pico_ops.materialize(pico_pack)
    q_sz, k_sz, v_sz = split_sizes[0], split_sizes[1], split_sizes[2]
    n_total = w.shape[0]
    if sum(split_sizes) != n_total or len(split_sizes) < 6:
        return None
    rest_lo = q_sz + k_sz + v_sz
    rest_sz = n_total - rest_lo
    scale_k = w.shape[1] // 32

    if q_sz % 128 == 0 and k_sz % 128 == 0 and v_sz % 128 == 0:
        w_qr_p, _ = _pad_rows(torch.cat([w[:q_sz], w[rest_lo:]], dim=0), align=128)
        qr_pad = w_qr_p.shape[0]
        w_unified = torch.cat([w_qr_p, w[q_sz : q_sz + k_sz], w[q_sz + k_sz : rest_lo]], dim=0).contiguous()
        total_pad = w_unified.shape[0]
        uni_q, uni_sf = mxfp8_quantize(w_unified, is_sf_swizzled_layout=True)
        qr_sf = _slice_swizzled_sf(uni_sf, 0, qr_pad, total_pad, scale_k)
        k_sf = _slice_swizzled_sf(uni_sf, qr_pad, qr_pad + k_sz, total_pad, scale_k)
        v_sf = _slice_swizzled_sf(uni_sf, qr_pad + k_sz, total_pad, total_pad, scale_k)
        if qr_sf is not None and k_sf is not None and v_sf is not None:
            STATE["packed_qkvr"] += 1
            return {
                "ver": w_ver,
                "ptr": w_ptr,
                "q_sz": q_sz,
                "k_sz": k_sz,
                "v_sz": v_sz,
                "rest_lo": rest_lo,
                "rest_sz": rest_sz,
                "n_total": n_total,
                "unified": True,
                "qr_pad": qr_pad,
                "full": (uni_q, uni_sf),
                "qr": (uni_q[:qr_pad], qr_sf),
                "k": (uni_q[qr_pad : qr_pad + k_sz], k_sf),
                "v": (uni_q[qr_pad + k_sz : total_pad], v_sf),
            }

    # Fallback: separate full + split packs for non-128-aligned shapes
    w_full_p, _ = _pad_rows(w, align=32)
    full_q, full_sf = mxfp8_quantize(w_full_p, is_sf_swizzled_layout=True)
    w_qr_p, _ = _pad_rows(torch.cat([w[:q_sz], w[rest_lo:]], dim=0), align=32)
    qr_q, qr_sf = mxfp8_quantize(w_qr_p, is_sf_swizzled_layout=True)
    w_k_p, _ = _pad_rows(w[q_sz : q_sz + k_sz], align=32)
    k_q, k_sf = mxfp8_quantize(w_k_p, is_sf_swizzled_layout=True)
    w_v_p, _ = _pad_rows(w[q_sz + k_sz : rest_lo], align=32)
    v_q, v_sf = mxfp8_quantize(w_v_p, is_sf_swizzled_layout=True)

    STATE["packed_qkvr"] += 1
    return {
        "ver": w_ver,
        "ptr": w_ptr,
        "q_sz": q_sz,
        "k_sz": k_sz,
        "v_sz": v_sz,
        "rest_lo": rest_lo,
        "rest_sz": rest_sz,
        "n_total": n_total,
        "unified": False,
        "qr_pad": 0,
        "full": (full_q, full_sf),
        "qr": (qr_q, qr_sf),
        "k": (k_q, k_sf),
        "v": (v_q, v_sf),
    }


def _pack_oproj(layer):
    import torch
    from flashinfer import mxfp8_quantize

    w = layer.weight
    if w.ndim != 2 or w.dtype != torch.bfloat16 or not w.is_cuda or w.shape[1] % 128 != 0:
        return None
    w_ptr, w_ver = w.data_ptr(), w._version
    if w.stride() == (0, 0):
        pico_pack = layer.__dict__.get("_pico12")
        if pico_pack is None:
            return None
        from inkling_pico12 import ops as pico_ops

        w = pico_ops.materialize(pico_pack)
    w_p, orig_n = _pad_rows(w, align=32)
    wq, wsf = mxfp8_quantize(w_p, is_sf_swizzled_layout=True)
    STATE["packed_oproj"] += 1
    return {"ver": w_ver, "ptr": w_ptr, "orig_n": orig_n, "q": wq, "sf": wsf}


def _patch_attn(attn_mod, parts, cfg):
    import torch
    from flashinfer import mm_mxfp8, mxfp8_quantize

    cls = getattr(attn_mod, "Inkling2Attention", None)
    if cls is None:
        return

    if "qkvr" in parts:
        prev = cls._project_sources
        if getattr(prev, MARK_QKVR, None) is None:
            min_split = cfg["min_split"]
            min_split_qr = cfg["min_split_qr"]
            min_single = cfg["min_single"]

            def _project_sources_mx8(self, sources):
                q_src, k_src, v_src = sources.q, sources.k, sources.v
                m = q_src.shape[0]
                n_distinct = len({id(q_src), id(k_src), id(v_src)})
                if n_distinct == 3:
                    if m < min_split_qr:
                        return prev(self, sources)
                elif n_distinct == 1:
                    if m < min_single:
                        return prev(self, sources)
                else:
                    return prev(self, sources)

                layer = self.qkvr
                if (
                    q_src.ndim != 2
                    or q_src.dtype != torch.bfloat16
                    or not q_src.is_cuda
                    or getattr(layer, "bias", None) is not None
                    or torch.compiler.is_compiling()
                ):
                    return prev(self, sources)

                pack = self.__dict__.get("_inkling_mx8_qkvr")
                w = layer.weight
                if pack is None or pack["ptr"] != w.data_ptr() or pack["ver"] != w._version:
                    if torch.cuda.is_current_stream_capturing():
                        return prev(self, sources)
                    pack = _pack_qkvr(layer, list(self.split_sizes))
                    if pack is None:
                        return prev(self, sources)
                    self.__dict__["_inkling_mx8_qkvr"] = pack

                q_sz = pack["q_sz"]
                k_sz = pack["k_sz"]
                v_sz = pack["v_sz"]
                rest_sz = pack["rest_sz"]

                if n_distinct == 1:
                    aq, asf = mxfp8_quantize(q_src.contiguous(), is_sf_swizzled_layout=True)
                    wq, wsf = pack["full"]
                    proj = mm_mxfp8(aq, wq.t(), asf, wsf, out_dtype=torch.bfloat16, backend="b12x")
                    if pack["unified"]:
                        qr_pad = pack["qr_pad"]
                        q_out = proj[:, :q_sz]
                        r_out, gate_out, sinks_out = proj[:, q_sz : q_sz + rest_sz].split(
                            self.split_sizes[3:], dim=-1
                        )[:3]
                        k_out = proj[:, qr_pad : qr_pad + k_sz]
                        v_out = proj[:, qr_pad + k_sz : qr_pad + k_sz + v_sz]
                        return q_out, k_out, v_out, r_out, gate_out, sinks_out
                    if proj.shape[1] != pack["n_total"]:
                        proj = proj[:, : pack["n_total"]]
                    return proj.split(self.split_sizes, dim=-1)[:6]

                # 3 distinct sources: [q|rest] on b12x MXFP8; k/v on b12x (>= min_split) or BF16 cuBLAS (hybrid)
                aq, asfq = mxfp8_quantize(q_src.contiguous(), is_sf_swizzled_layout=True)
                wqr_q, wqr_sf = pack["qr"]
                oqr = mm_mxfp8(aq, wqr_q.t(), asfq, wqr_sf, out_dtype=torch.bfloat16, backend="b12x")
                if m >= min_split or w.stride() == (0, 0):
                    ak, asfk = mxfp8_quantize(k_src.contiguous(), is_sf_swizzled_layout=True)
                    av, asfv = mxfp8_quantize(v_src.contiguous(), is_sf_swizzled_layout=True)
                    wk_q, wk_sf = pack["k"]
                    wv_q, wv_sf = pack["v"]
                    ok = mm_mxfp8(ak, wk_q.t(), asfk, wk_sf, out_dtype=torch.bfloat16, backend="b12x")
                    ov = mm_mxfp8(av, wv_q.t(), asfv, wv_sf, out_dtype=torch.bfloat16, backend="b12x")
                    k_out = ok[:, :k_sz] if ok.shape[1] != k_sz else ok
                    v_out = ov[:, :v_sz] if ov.shape[1] != v_sz else ov
                else:
                    rest_lo = pack["rest_lo"]
                    k_out = torch.nn.functional.linear(k_src, w[q_sz : q_sz + k_sz])
                    v_out = torch.nn.functional.linear(v_src, w[q_sz + k_sz : rest_lo])
                q_out = oqr[:, :q_sz]
                rest = oqr[:, q_sz : q_sz + rest_sz]
                r_out, gate_out, sinks_out = rest.split(self.split_sizes[3:], dim=-1)[:3]
                return q_out, k_out, v_out, r_out, gate_out, sinks_out

            _project_sources_mx8.__wrapped__ = prev
            setattr(_project_sources_mx8, MARK_QKVR, cfg)
            for attr in ("inkling_cfg", "inkling_pico12", "inkling_prefill_qkvr_split"):
                if hasattr(prev, attr):
                    setattr(_project_sources_mx8, attr, getattr(prev, attr))
            cls._project_sources = _project_sources_mx8

    if "oproj" in parts:
        # Wrap Inkling2Attention.__init__ so each wo_ud gets a lightweight forward wrapper
        prev_init = cls.__init__
        if getattr(prev_init, MARK_OPROJ, None) is None:
            min_oproj = cfg["min_oproj"]

            def _init_mx8(self, *args, **kwargs):
                prev_init(self, *args, **kwargs)
                wo = getattr(self, "wo_ud", None)
                if wo is None or getattr(wo, "tp_size", 1) != 1 or getattr(wo, "bias", None) is not None:
                    return
                orig_fwd = wo.forward

                def _wo_fwd(x, output_tensor=None, *a, **kw):
                    if (
                        a
                        or kw
                        or x.ndim != 2
                        or x.shape[0] < min_oproj
                        or x.dtype != torch.bfloat16
                        or not x.is_cuda
                        or torch.compiler.is_compiling()
                    ):
                        return orig_fwd(x, output_tensor=output_tensor, *a, **kw) if (output_tensor is not None or a or kw) else orig_fwd(x)

                    pack = wo.__dict__.get("_inkling_mx8_oproj")
                    w = wo.weight
                    if pack is None or pack["ptr"] != w.data_ptr() or pack["ver"] != w._version:
                        if torch.cuda.is_current_stream_capturing():
                            return orig_fwd(x, output_tensor=output_tensor) if output_tensor is not None else orig_fwd(x)
                        pack = _pack_oproj(wo)
                        if pack is None:
                            return orig_fwd(x, output_tensor=output_tensor) if output_tensor is not None else orig_fwd(x)
                        wo.__dict__["_inkling_mx8_oproj"] = pack

                    ax, asf = mxfp8_quantize(x.contiguous(), is_sf_swizzled_layout=True)
                    out_buf = output_tensor if (output_tensor is not None and output_tensor.shape[1] == pack["q"].shape[0]) else None
                    y = mm_mxfp8(ax, pack["q"].t(), asf, pack["sf"], out=out_buf, out_dtype=torch.bfloat16, backend="b12x")
                    if y.shape[1] != pack["orig_n"]:
                        y = y[:, : pack["orig_n"]]
                    if output_tensor is not None and y.data_ptr() != output_tensor.data_ptr():
                        output_tensor.copy_(y)
                        return output_tensor, None
                    return y, None

                wo.forward = _wo_fwd

            _init_mx8.__wrapped__ = prev_init
            setattr(_init_mx8, MARK_OPROJ, cfg)
            cls.__init__ = _init_mx8

    # Weight pre-packing is hooked from install() before sglang.srt.models.inkling2 finishes exec_module.


def _hook_weight_pack(parts):
    """Pre-pack qkvr/o_proj weights right after load_weights so CUDA graph capture always hits packed weights."""
    from . import _hook

    def _wrap_model(model_mod):
        for cls_name in ("Inkling2LoopForConditionalGeneration", "Inkling2ForConditionalGeneration", "Inkling2CausalLLM"):
            cls = getattr(model_mod, cls_name, None)
            orig_load = getattr(cls, "load_weights", None) if cls is not None else None
            if orig_load is None or getattr(orig_load, "_inkling_mx8_load", False):
                continue

            def _make_load(orig):
                def _load_and_pack(self, *args, **kwargs):
                    res = orig(self, *args, **kwargs)
                    import torch

                    if not torch.cuda.is_available():
                        return res
                    unified = 0
                    for m in self.modules():
                        if type(m).__name__ == "Inkling2Attention":
                            if "qkvr" in parts and hasattr(m, "qkvr") and m.qkvr.weight.is_cuda:
                                if "_inkling_mx8_qkvr" not in m.__dict__:
                                    p = _pack_qkvr(m.qkvr, list(m.split_sizes))
                                    if p is not None:
                                        m.__dict__["_inkling_mx8_qkvr"] = p
                                        if p.get("unified"):
                                            unified += 1
                            if "oproj" in parts and hasattr(m, "wo_ud") and m.wo_ud.weight.is_cuda:
                                if "_inkling_mx8_oproj" not in m.wo_ud.__dict__:
                                    p = _pack_oproj(m.wo_ud)
                                    if p is not None:
                                        m.wo_ud.__dict__["_inkling_mx8_oproj"] = p
                    _log(
                        f"packed weights at load: qkvr={STATE['packed_qkvr']} (unified_dedup={unified}) "
                        f"oproj={STATE['packed_oproj']}"
                    )
                    return res

                _load_and_pack._inkling_mx8_load = True
                return _load_and_pack

            cls.load_weights = _make_load(orig_load)

    _hook.when_imported("sglang.srt.models.inkling2", _wrap_model)


def install() -> bool:
    if STATE["installed"]:
        return True
    parts = _parse_parts(os.environ.get("INKLING_MX8DENSE", ""))
    if not parts:
        return False
    min_split = int(os.environ.get("INKLING_MX8DENSE_MIN_SPLIT", "2304") or 2304)
    min_split_qr = int(os.environ.get("INKLING_MX8DENSE_MIN_SPLIT_QR", "") or min_split)
    min_split_qr = min(min_split_qr, min_split)
    cfg = {
        "min_split": min_split,
        "min_split_qr": min_split_qr,
        "min_single": int(os.environ.get("INKLING_MX8DENSE_MIN_SINGLE", "1792") or 1792),
        "min_oproj": int(os.environ.get("INKLING_MX8DENSE_MIN_OPROJ", "2048") or 2048),
    }
    from . import _hook

    _hook.when_imported(
        "sglang.srt.models.inkling_common.inkling2_attn",
        lambda mod: _patch_attn(mod, parts, cfg),
    )
    _hook_weight_pack(parts)
    STATE["installed"] = True
    STATE["parts"] = parts
    _log(
        f"enabled {','.join(parts)} "
        f"(min_split={cfg['min_split']}, min_split_qr={cfg['min_split_qr']}, "
        f"min_single={cfg['min_single']}, min_oproj={cfg['min_oproj']})"
    )
    return True
