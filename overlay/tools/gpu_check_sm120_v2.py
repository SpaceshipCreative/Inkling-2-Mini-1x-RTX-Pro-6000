#!/usr/bin/env python3
"""GPU verification, CUDA-graph replay, and A/B microbenchmark suite for SM120 v2 kernel patches.

Run inside the SGLang container on RTX PRO 6000 Blackwell (sm_120), no model weights needed:
    PYTHONPATH=/opt/inkling-overlay python3 /opt/inkling-overlay/tools/gpu_check_sm120_v2.py
    PYTHONPATH=/opt/inkling-overlay python3 /opt/inkling-overlay/tools/gpu_check_sm120_v2.py --only mxfp8,direct_kv12s,moefuse
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import traceback

import torch
import torch.nn.functional as F


FAILURES = []


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()


def bench_us(fn, reps: int = 20, warmup: int = 5, flush: torch.Tensor | None = None) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        if flush is not None:
            flush.fill_(1.0)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)
    return statistics.median(times)


def check(name: str, ok: bool, detail: str) -> None:
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {name}: {detail}", flush=True)
    if not ok:
        FAILURES.append(f"{name}: {detail}")


def ref_attention_single(q, k_seq, v_seq, r, proj, scale, window_left=None, gate=None, sinks=None):
    """Exact FP32 PyTorch reference matching Inkling-2-Mini prefill attention + optional gate_sink."""
    # q: [sq, H, 128], k_seq/v_seq: [sk, H_kv, 128], r: [sq, H, 16], proj: [16, ext]
    sq, H, _ = q.shape
    sk, hkv, _ = k_seq.shape
    group = H // hkv
    off = sk - sq
    k_exp = k_seq.repeat_interleave(group, dim=1).float()  # [sk, H, 128]
    v_exp = v_seq.repeat_interleave(group, dim=1).float()
    qf = q.float()
    scores = torch.einsum("qhd,khd->hqk", qf, k_exp) * scale
    # Relative bias: bf16(r @ proj)
    bias_all = torch.einsum("qhe,ed->qhd", r.float(), proj.float()).to(torch.bfloat16).float()
    ext = proj.shape[1]
    q_pos = torch.arange(off, off + sq, device=q.device)[:, None]
    k_pos = torch.arange(0, sk, device=q.device)[None, :]
    dist = q_pos - k_pos  # [sq, sk]
    valid = dist >= 0
    if window_left is not None and window_left >= 0:
        valid = valid & (dist <= window_left)
    in_ext = valid & (dist < ext)
    idx = dist.clamp(0, ext - 1)  # [sq, sk]
    # bias_all: [sq, H, ext] -> gather along ext
    b_gather = bias_all.permute(1, 0, 2).gather(2, idx.unsqueeze(0).expand(H, sq, sk))
    scores = scores + torch.where(in_ext.unsqueeze(0), b_gather, torch.zeros_like(b_gather))
    scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)  # [H, sq]
    p = torch.softmax(scores, dim=-1).to(torch.bfloat16).float()
    out = torch.einsum("hqk,khd->qhd", p, v_exp)  # [sq, H, 128]
    if gate is not None and sinks is not None:
        sig_g = torch.sigmoid(gate.float().view(sq, H, 128))
        sig_s = torch.sigmoid(lse.transpose(0, 1) - sinks.float()).unsqueeze(-1)
        y = (out * sig_g * sig_s).to(torch.bfloat16).reshape(sq, H * 128)
        return y, lse
    return out, lse


def test_swa(dev, flush, reps):
    print("\n=== 1. SWA Pipelined + Scale-Folded Attention + projp Cache (inkling_attn) ===", flush=True)
    from inkling_attn import build, ops

    ext = build.load()
    print(f"  built/reused inkling_attn: {build.INFO.get('build_dir')}", flush=True)
    H, HKV, D, PAGE, WL = 24, 8, 128, 128, 1024
    scale = 1.0 / math.sqrt(D)
    torch.manual_seed(11)

    # Accuracy check (ungated + gated) against exact FP32 reference on non-aligned sq/sk
    sq, sk = 317, 2345
    pages = (sk + PAGE - 1) // PAGE + 2
    q = (torch.randn(sq, H, D, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    k_cache = (torch.randn(pages, PAGE, HKV, D, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    v_cache = (torch.randn(pages, PAGE, HKV, D, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    pt = torch.arange(1, pages, device=dev, dtype=torch.int32).unsqueeze(0)
    cu_q = torch.tensor([0, sq], device=dev, dtype=torch.int32)
    seq_k = torch.tensor([sk], device=dev, dtype=torch.int32)
    r = (torch.randn(sq, H, 16, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    proj = (torch.randn(16, WL + 1, device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
    gate = (torch.randn(sq, H * D, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    sinks = (torch.randn(sq, H, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()

    k_flat = k_cache[pt[0]].reshape(-1, HKV, D)[:sk]
    v_flat = v_cache[pt[0]].reshape(-1, HKV, D)[:sk]
    ref_out, ref_lse = ref_attention_single(q, k_flat, v_flat, r, proj, scale, window_left=WL)
    ref_y, _ = ref_attention_single(q, k_flat, v_flat, r, proj, scale, window_left=WL, gate=gate, sinks=sinks)

    out, lse = ops.prefill_attention(q, k_cache, v_cache, pt, cu_q, seq_k, r, proj, scale, WL)
    out_np, lse_np = ops.prefill_attention(q, k_cache, v_cache, pt, cu_q, seq_k, r, proj, scale, WL, packed=False)
    y = torch.empty_like(gate)
    y_got, lse_g = ops.prefill_attention(q, k_cache, v_cache, pt, cu_q, seq_k, r, proj, scale, WL, gate=gate, sinks=sinks, y=y)

    check("swa_ungated_acc", cos_sim(out, ref_out) > 0.99999 and (lse - ref_lse).abs().max().item() < 2e-3,
          f"cos={cos_sim(out, ref_out):.7f} max_out={(out - ref_out).abs().max().item():.2e} max_lse={(lse - ref_lse).abs().max().item():.2e}")
    check("swa_projp_cache_bit_exact", torch.equal(out, out_np) and torch.equal(lse, lse_np),
          f"max_diff={(out - out_np).abs().max().item():.2e}")
    check("swa_gated_acc", cos_sim(y_got, ref_y) > 0.9999 and (y_got.float() - ref_y.float()).abs().max().item() < 2e-2,
          f"cos={cos_sim(y_got, ref_y):.7f} max_y={(y_got.float() - ref_y.float()).abs().max().item():.2e}")

    # Benchmark SWA at serving prefill chunk sizes
    for T in (1024, 4096, 7936):
        sk_b = T + 4096
        np_b = (sk_b + PAGE - 1) // PAGE + 1
        qb = torch.randn(T, H, D, device=dev, dtype=torch.bfloat16)
        kb = torch.randn(np_b, PAGE, HKV, D, device=dev, dtype=torch.bfloat16)
        vb = torch.randn(np_b, PAGE, HKV, D, device=dev, dtype=torch.bfloat16)
        ptb = torch.arange(1, np_b, device=dev, dtype=torch.int32).unsqueeze(0)
        cuqb = torch.tensor([0, T], device=dev, dtype=torch.int32)
        seqkb = torch.tensor([sk_b], device=dev, dtype=torch.int32)
        rb = torch.randn(T, H, 16, device=dev, dtype=torch.bfloat16)
        gb = torch.randn(T, H * D, device=dev, dtype=torch.bfloat16)
        sb = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
        yb = torch.empty_like(gb)
        outb = torch.empty(T, H, D, device=dev, dtype=torch.float32)
        lseb = torch.empty(H, T, device=dev, dtype=torch.float32)
        us = bench_us(lambda: ops.prefill_attention(qb, kb, vb, ptb, cuqb, seqkb, rb, proj, scale, WL,
                                                    out=outb, lse=lseb, gate=gb, sinks=sb, y=yb), reps=reps, flush=flush)
        print(f"  [BENCH] SWA gated T={T:4d} ctx={sk_b}: {us:7.1f} us (x40 visits = {us * 40 / 1000:.2f} ms)", flush=True)


def test_mxfp8(dev, flush, reps):
    print("\n=== 2. Coalesced MXFP8 V + K-Mean Smoothed MXFP8 QK + Exact gate_sink LSE ===", flush=True)
    from inkling_attn import build, ops

    ext = build.load()
    H, HKV, D, PAGE, EXT = 24, 8, 128, 128, 1024
    scale = 1.0 / math.sqrt(D)
    torch.manual_seed(22)

    # Include strong per-channel DC outlier offsets in K (mimicking real RoPE/noPE LLM keys!)
    sq, sk = 1024, 4096
    pages = (sk + PAGE - 1) // PAGE + 2
    q = (torch.randn(sq, H, D, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    k_dc = torch.zeros(1, 1, HKV, D, device=dev, dtype=torch.float32)
    k_dc[..., :8] = torch.randn(1, 1, HKV, 8, device=dev) * 6.0  # strong DC channel outliers
    k_cache = (torch.randn(pages, PAGE, HKV, D, device=dev) * 0.4 + k_dc).to(torch.bfloat16).contiguous()
    v_cache = (torch.randn(pages, PAGE, HKV, D, device=dev) * 0.5).to(torch.bfloat16).contiguous()
    pt = torch.arange(1, pages, device=dev, dtype=torch.int32).unsqueeze(0)
    cu_q = torch.tensor([0, sq], device=dev, dtype=torch.int32)
    seq_k = torch.tensor([sk], device=dev, dtype=torch.int32)
    r = (torch.randn(sq, H, 16, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    proj = (torch.randn(16, EXT, device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
    gate = (torch.randn(sq, H * D, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    sinks = (torch.randn(sq, H, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()

    # Exact BF16 kernel reference (ungated + gated)
    out_bf, lse_bf = torch.empty(sq, H, D, device=dev, dtype=torch.float32), torch.empty(H, sq, device=dev, dtype=torch.float32)
    projp, ready = ops.get_packed_proj(ext, proj, packed=True)
    ext.fwd(q, k_cache, v_cache, pt, cu_q, seq_k, r, proj, out_bf, lse_bf, scale, -1, projp, 8, None, 0,
            None, None, None, True, ready)
    y_bf = torch.empty_like(gate)
    lse_bf_g = torch.empty_like(lse_bf)
    ext.fwd(q, k_cache, v_cache, pt, cu_q, seq_k, r, proj, out_bf, lse_bf_g, scale, -1, projp, 8, None, 0,
            gate, sinks, y_bf, True, ready)

    v_fp8, v_sf, k_fp8, k_sf, k_mean = ops._mx_scratch(dev, pages, PAGE, HKV, need_k=True)

    # 2a: MXFP8 PV (exact QK + exact LSE)
    out_pv, lse_pv = torch.empty_like(out_bf), torch.empty_like(lse_bf)
    ext.fwd_mx(q, k_cache, v_cache, pt, cu_q, seq_k, r, proj, out_pv, lse_pv, scale, projp, v_fp8, v_sf,
               None, None, None, None, None, None, True, ready)
    y_pv, lse_pv_g = torch.empty_like(gate), torch.empty_like(lse_bf)
    ext.fwd_mx(q, k_cache, v_cache, pt, cu_q, seq_k, r, proj, out_pv, lse_pv_g, scale, projp, v_fp8, v_sf,
               None, None, None, gate, sinks, y_pv, True, ready)
    check("mxfp8_pv_coalesced_acc",
          cos_sim(out_pv, out_bf) > 0.999 and (lse_pv - lse_bf).abs().max().item() < 1e-4 and cos_sim(y_pv, y_bf) > 0.999,
          f"cos_out={cos_sim(out_pv, out_bf):.6f} max_lse={(lse_pv - lse_bf).abs().max().item():.2e} cos_y={cos_sim(y_pv, y_bf):.6f}")

    # 2b unsmoothed vs 2b K-mean smoothed (with exact LSE correction!)
    out_qk_raw, lse_qk_raw = torch.empty_like(out_bf), torch.empty_like(lse_bf)
    ext.fwd_mx(q, k_cache, v_cache, pt, cu_q, seq_k, r, proj, out_qk_raw, lse_qk_raw, scale, projp, v_fp8, v_sf,
               k_fp8, k_sf, None, None, None, None, True, ready)
    out_qk_sm, lse_qk_sm = torch.empty_like(out_bf), torch.empty_like(lse_bf)
    ext.fwd_mx(q, k_cache, v_cache, pt, cu_q, seq_k, r, proj, out_qk_sm, lse_qk_sm, scale, projp, v_fp8, v_sf,
               k_fp8, k_sf, k_mean, None, None, None, True, ready)
    y_qk_sm, lse_qk_sm_g = torch.empty_like(gate), torch.empty_like(lse_bf)
    ext.fwd_mx(q, k_cache, v_cache, pt, cu_q, seq_k, r, proj, out_qk_sm, lse_qk_sm_g, scale, projp, v_fp8, v_sf,
               k_fp8, k_sf, k_mean, gate, sinks, y_qk_sm, True, ready)

    cos_raw, lse_raw_err = cos_sim(out_qk_raw, out_bf), (lse_qk_raw - lse_bf).abs().max().item()
    cos_sm, lse_sm_err = cos_sim(out_qk_sm, out_bf), (lse_qk_sm - lse_bf).abs().max().item()
    cos_y_sm = cos_sim(y_qk_sm, y_bf)
    check("mxfp8_qk_smoothed_beats_raw_and_preserves_lse",
          cos_sm >= cos_raw - 1e-4 and cos_sm > 0.995 and cos_y_sm > 0.995 and lse_sm_err < 0.5,
          f"raw(cos={cos_raw:.6f}, lse_err={lse_raw_err:.3f}) -> smooth(cos={cos_sm:.6f}, lse_err={lse_sm_err:.3f}, cos_y={cos_y_sm:.6f})")

    # CUDA graph capture + replay check
    g = torch.cuda.CUDAGraph()
    y_cg, lse_cg = torch.empty_like(gate), torch.empty_like(lse_bf)
    with torch.cuda.graph(g):
        ext.fwd_mx(q, k_cache, v_cache, pt, cu_q, seq_k, r, proj, out_qk_sm, lse_cg, scale, projp, v_fp8, v_sf,
                   k_fp8, k_sf, k_mean, gate, sinks, y_cg, True, ready)
    g.replay()
    torch.cuda.synchronize()
    check("mxfp8_qk_smooth_cuda_graph", torch.equal(y_cg, y_qk_sm) and torch.equal(lse_cg, lse_qk_sm_g),
          f"max_y_diff={(y_cg.float() - y_qk_sm.float()).abs().max().item():.2e}")

    # Speed benchmark at T=7936 across contexts
    for ctx in (16384, 65536):
        T = 7936
        np_c = (ctx + PAGE - 1) // PAGE + 1
        qc = torch.randn(T, H, D, device=dev, dtype=torch.bfloat16)
        kc = torch.randn(np_c, PAGE, HKV, D, device=dev, dtype=torch.bfloat16)
        vc = torch.randn(np_c, PAGE, HKV, D, device=dev, dtype=torch.bfloat16)
        ptc = torch.arange(1, np_c, device=dev, dtype=torch.int32).unsqueeze(0)
        cuqc = torch.tensor([0, T], device=dev, dtype=torch.int32)
        seqkc = torch.tensor([ctx], device=dev, dtype=torch.int32)
        rc = torch.randn(T, H, 16, device=dev, dtype=torch.bfloat16)
        gc = torch.randn(T, H * D, device=dev, dtype=torch.bfloat16)
        sc = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
        yc = torch.empty_like(gc)
        outc = torch.empty(T, H, D, device=dev, dtype=torch.float32)
        lsec = torch.empty(H, T, device=dev, dtype=torch.float32)
        vf, vs, kf, ks, km = ops._mx_scratch(dev, np_c, PAGE, HKV, need_k=True)
        t_bf = bench_us(lambda: ext.fwd(qc, kc, vc, ptc, cuqc, seqkc, rc, proj, outc, lsec, scale, -1, projp, 8, None, 0,
                                        gc, sc, yc, True, ready), reps=reps, flush=flush)
        t_pv = bench_us(lambda: ext.fwd_mx(qc, kc, vc, ptc, cuqc, seqkc, rc, proj, outc, lsec, scale, projp, vf, vs,
                                           None, None, None, gc, sc, yc, True, ready), reps=reps, flush=flush)
        t_qk = bench_us(lambda: ext.fwd_mx(qc, kc, vc, ptc, cuqc, seqkc, rc, proj, outc, lsec, scale, projp, vf, vs,
                                           kf, ks, km, gc, sc, yc, True, ready), reps=reps, flush=flush)
        print(f"  [BENCH] Global T={T} ctx={ctx:6d}: bf16={t_bf:7.0f}us | mx_pv={t_pv:7.0f}us ({(1-t_pv/t_bf)*100:+5.1f}%) | mx_qk_sm={t_qk:7.0f}us ({(1-t_qk/t_bf)*100:+5.1f}%)", flush=True)


def _make_kv12s_layer(dev, total_tokens: int, hkv: int = 8, seed: int = 33):
    from inkling_kv12s.storage import PAGE, Layer

    torch.manual_seed(seed)
    n_pages = (total_tokens + PAGE - 1) // PAGE
    layer = Layer.standalone(n_pages + 4, hkv, staging_pages=8, overflow_heads=128, device=dev)
    # Include DC outliers + occasional escape exponents so escape paths are exercised too
    k_all = (torch.randn(total_tokens, hkv, 128, device=dev) * 0.5).to(torch.bfloat16)
    v_all = (torch.randn(total_tokens, hkv, 128, device=dev) * 0.5).to(torch.bfloat16)
    k_all[::97, :, :4] = 1e-6  # forces exponent escape entries (< EXP_LO)
    v_all[::89, :, :4] = 64.0  # forces exponent escape entries (>= EXP_LO + 15)
    locs = list(range(PAGE, PAGE + total_tokens))  # physical pages 1..n_pages (last may be partial staged!)
    layer.write(locs, k_all, v_all)
    pt = torch.arange(1, n_pages + 1, device=dev, dtype=torch.int32).unsqueeze(0)
    return layer, pt, k_all, v_all


def test_direct_kv12s(dev, flush, reps):
    print("\n=== 3. Direct kv12s -> MXFP8 Unpack (Zero BF16 V Round-Trip) ===", flush=True)
    from inkling_attn import build, ops
    from inkling_kv12s.attention import PrefixScratch
    from inkling_kv12s.storage import PAGE

    ext = build.load()
    H, HKV, D, EXT = 24, 8, 128, 1024
    scale = 1.0 / math.sqrt(D)
    sq, sk = 1024, 4160  # 32 full packed pages + 64 rows in a partial staged page!
    layer, pt, _, _ = _make_kv12s_layer(dev, sk, hkv=HKV, seed=33)
    cap = 64
    scratch = PrefixScratch(cap, HKV, dev)
    torch.manual_seed(34)
    q = torch.randn(sq, H, D, device=dev, dtype=torch.bfloat16)
    r = torch.randn(sq, H, 16, device=dev, dtype=torch.bfloat16)
    proj = (torch.randn(16, EXT, device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
    gate = torch.randn(sq, H * D, device=dev, dtype=torch.bfloat16)
    sinks = torch.randn(sq, H, device=dev, dtype=torch.bfloat16)
    cu_q = torch.tensor([0, sq], device=dev, dtype=torch.int32)
    seq_k = torch.tensor([sk], device=dev, dtype=torch.int32)
    projp, ready = ops.get_packed_proj(ext, proj, packed=True)
    vf, vs, kf, ks, km = ops._mx_scratch(dev, cap, PAGE, HKV, need_k=True)

    # Reference: gather_captured (Triton BF16 K+V) + fwd_mx (PV)
    k_g, v_g, local_g, fits_g = scratch.gather_captured(layer, pt, seq_k)
    out_ref = torch.empty(sq, H, D, device=dev, dtype=torch.float32)
    lse_ref = torch.empty(H, sq, device=dev, dtype=torch.float32)
    y_ref = torch.empty_like(gate)
    ext.fwd_mx(q, k_g, v_g, local_g, cu_q, seq_k, r, proj, out_ref, lse_ref, scale, projp, vf, vs,
               None, None, None, gate, sinks, y_ref, True, ready)

    # Direct: gather_meta_captured + prefill_attention_mx_packed (PV)
    ids, ends, num_dst, k_buf, local_d, fits_d = scratch.gather_meta_captured(layer, pt, seq_k)
    y_dir = torch.empty_like(gate)
    y_dir_res, lse_dir = ops.prefill_attention_mx_packed(
        q, layer, ids, ends, num_dst, k_buf, local_d, cu_q, seq_k, r, proj, scale,
        gate=gate, sinks=sinks, y=y_dir, mx_qk=False,
    )
    check("direct_kv12s_mx_pv_bit_exact",
          torch.equal(y_dir_res, y_ref) and torch.equal(lse_dir, lse_ref),
          f"max_y={(y_dir_res.float() - y_ref.float()).abs().max().item():.2e} max_lse={(lse_dir - lse_ref).abs().max().item():.2e}")

    # Direct MXFP8 QK+PV smoothed vs scratch MXFP8 QK+PV smoothed
    y_ref_qk = torch.empty_like(gate)
    lse_ref_qk = torch.empty_like(lse_ref)
    ext.fwd_mx(q, k_g, v_g, local_g, cu_q, seq_k, r, proj, out_ref, lse_ref_qk, scale, projp, vf, vs,
               kf, ks, km, gate, sinks, y_ref_qk, True, ready)
    y_dir_qk = torch.empty_like(gate)
    y_dir_qk_res, lse_dir_qk = ops.prefill_attention_mx_packed(
        q, layer, ids, ends, num_dst, None, local_d, cu_q, seq_k, r, proj, scale,
        gate=gate, sinks=sinks, y=y_dir_qk, mx_qk=True, smooth_k=True,
    )
    check("direct_kv12s_mx_qk_smooth_acc",
          cos_sim(y_dir_qk_res, y_ref_qk) > 0.999 and (lse_dir_qk - lse_ref_qk).abs().max().item() < 5e-2,
          f"cos_y={cos_sim(y_dir_qk_res, y_ref_qk):.6f} max_lse={(lse_dir_qk - lse_ref_qk).abs().max().item():.2e}")

    # CUDA graph capture + replay for direct_kv12s_mx_pv
    cg = torch.cuda.CUDAGraph()
    y_cg = torch.empty_like(gate)
    lse_cg = torch.empty_like(lse_ref)
    none_cu = torch.zeros_like(cu_q)
    with torch.cuda.graph(cg):
        ids_c, ends_c, cap_c, kbuf_c, loc_c, fits_c = scratch.gather_meta_captured(layer, pt, seq_k)
        ops.prefill_attention_mx_packed(
            q, layer, ids_c, ends_c, cap_c, kbuf_c, loc_c, torch.where(fits_c, cu_q, none_cu), seq_k,
            r, proj, scale, lse=lse_cg, gate=gate, sinks=sinks, y=y_cg, mx_qk=False,
        )
    cg.replay()
    torch.cuda.synchronize()
    check("direct_kv12s_cuda_graph", torch.equal(y_cg, y_ref) and torch.equal(lse_cg, lse_ref),
          f"max_y={(y_cg.float() - y_ref.float()).abs().max().item():.2e}")

    # Benchmark end-to-end gather + attention at 32K, 64K, and 128K context
    for ctx in (32768, 65536, 131072):
        T = 7936
        lay_b, pt_b, _, _ = _make_kv12s_layer(dev, ctx, hkv=HKV, seed=35)
        cap_b = (ctx + PAGE - 1) // PAGE + 4
        scr_b = PrefixScratch(cap_b, HKV, dev)
        qb = torch.randn(T, H, D, device=dev, dtype=torch.bfloat16)
        rb = torch.randn(T, H, 16, device=dev, dtype=torch.bfloat16)
        gb = torch.randn(T, H * D, device=dev, dtype=torch.bfloat16)
        sb = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
        yb = torch.empty_like(gb)
        outb = torch.empty(T, H, D, device=dev, dtype=torch.float32)
        lseb = torch.empty(H, T, device=dev, dtype=torch.float32)
        cuqb = torch.tensor([0, T], device=dev, dtype=torch.int32)
        seqkb = torch.tensor([ctx], device=dev, dtype=torch.int32)
        vf_b, vs_b, kf_b, ks_b, km_b = ops._mx_scratch(dev, cap_b, PAGE, HKV, need_k=True)

        def run_old_pv():
            k1, v1, l1, _ = scr_b.gather_captured(lay_b, pt_b, seqkb)
            ext.fwd_mx(qb, k1, v1, l1, cuqb, seqkb, rb, proj, outb, lseb, scale, projp, vf_b, vs_b,
                       None, None, None, gb, sb, yb, True, ready)

        def run_direct_pv():
            ids1, ends1, cap1, kbuf1, l1, _ = scr_b.gather_meta_captured(lay_b, pt_b, seqkb)
            ops.prefill_attention_mx_packed(qb, lay_b, ids1, ends1, cap1, kbuf1, l1, cuqb, seqkb, rb, proj, scale,
                                            out=outb, lse=lseb, gate=gb, sinks=sb, y=yb, mx_qk=False)

        def run_direct_qk():
            ids1, ends1, cap1, _, l1, _ = scr_b.gather_meta_captured(lay_b, pt_b, seqkb)
            ops.prefill_attention_mx_packed(qb, lay_b, ids1, ends1, cap1, None, l1, cuqb, seqkb, rb, proj, scale,
                                            out=outb, lse=lseb, gate=gb, sinks=sb, y=yb, mx_qk=True, smooth_k=True)

        t_old = bench_us(run_old_pv, reps=reps, flush=flush)
        t_dpv = bench_us(run_direct_pv, reps=reps, flush=flush)
        t_dqk = bench_us(run_direct_qk, reps=reps, flush=flush)
        print(f"  [BENCH] kv12s T={T} ctx={ctx:6d}: gather+mx_pv={t_old:7.0f}us -> direct_pv={t_dpv:7.0f}us ({(1-t_dpv/t_old)*100:+5.1f}%, x8={(t_old-t_dpv)*8/1000:+.2f}ms) | direct_qk={t_dqk:7.0f}us ({(1-t_dqk/t_old)*100:+5.1f}%)", flush=True)


def _swizzle_blockscale(scale):
    b, m, k = scale.shape
    return scale.reshape(b, m // 128, 4, 32, k // 4, 4).permute(0, 1, 4, 3, 2, 5).contiguous().reshape(b, m, k)


def test_moefuse(dev, flush, reps):
    print("\n=== 4. inkling_moefuse: swap_ab w2_combine + zero-SMEM w13_swiglu + skip src2dst ===", flush=True)
    from flashinfer.gemm import group_gemm_nvfp4_nt_groupwise
    from sglang.kernels.ops.moe import inkling2_experts_sm120 as exp120
    from sglang.kernels.ops.moe.inkling2_moe import routed_partial
    from sglang.kernels.ops.moe.inkling_moe import compute_grouped_gemm_metadata, get_src2dst
    from inkling_moefuse import kernel as mf_kernel

    mf_kernel.module()
    mf_kernel.prepare(torch, dev)
    print(f"  built/reused inkling_moefuse (hash={mf_kernel.source_hash()})", flush=True)

    E, TOPK, H, INTER = 128, 8, 2304, 1152
    torch.manual_seed(44)
    w13 = torch.randint(0, 256, (E, 2 * INTER, H // 2), dtype=torch.uint8, device=dev)
    w13_sf_3d = _swizzle_blockscale((torch.rand((E, 2 * INTER, H // 16), device=dev) * 1.5 + 0.25).to(torch.float8_e4m3fn)).view(torch.uint8)
    w13_amax = torch.rand(E, dtype=torch.float32, device=dev) * 2.0 + 0.5
    w13_denom = torch.tensor([1.0], dtype=torch.float32, device=dev)

    w2 = torch.randint(0, 256, (E, H, INTER // 2), dtype=torch.uint8, device=dev)
    w2_sf_3d = _swizzle_blockscale((torch.rand((E, H, INTER // 16), device=dev) * 1.5 + 0.25).to(torch.float8_e4m3fn)).view(torch.uint8)
    w2_amax = torch.rand(E, dtype=torch.float32, device=dev) * 2.0 + 0.5
    w2_denom = torch.tensor([1.0], dtype=torch.float32, device=dev)

    for T in (1024, 2048, 4096, 7936):
        torch.manual_seed(100 + T)
        ids = torch.randint(0, E, (T, TOPK), dtype=torch.int32, device=dev)
        weights = torch.softmax(torch.randn(T, TOPK, dtype=torch.float32, device=dev), dim=-1)
        sorted_ids, dst2src = torch.sort(ids.flatten().to(torch.int16), stable=True)
        dst2src = dst2src.int()
        src2dst = get_src2dst(dst2src)
        _, offs, _, _ = compute_grouped_gemm_metadata(sorted_ids, E, block_size_m=128)
        gammas = weights.flatten()[dst2src].contiguous()
        x = torch.randn(T, H, dtype=torch.bfloat16, device=dev) * 0.5
        a1, a1_sf, a1_amax = exp120.nvfp4_routed_quantize(x, dst2src, TOPK, offs)
        rows = T * TOPK

        # Reference w13 + fast_swiglu_quant_1152
        gate_up = torch.empty((rows, 2 * INTER), dtype=torch.bfloat16, device=dev)
        def run_w13_split():
            group_gemm_nvfp4_nt_groupwise(a1, w13, a1_sf, w13_sf_3d, offs, tile_n=128, tile_k=256, swap_ab=False, out=gate_up)
            return mf_kernel.swiglu_quant_1152(torch, gate_up, a1_amax, w13_amax, w13_denom, gammas, offs, 4.0, 25.0)
        v2_ref, s2_ref, am2_ref = run_w13_split()

        # Zero-SMEM fused w13 + fast_quant_known_amax_1152
        def run_w13_fused():
            return mf_kernel.w13_swiglu_quant_1152(torch, a1, a1_sf, w13, w13_sf_3d, offs, a1_amax, w13_amax, w13_denom, gammas, 4.0, 25.0)
        v2_f, s2_f, am2_f = run_w13_fused()
        torch.cuda.synchronize()

        # Reference w2 + routed_partial
        down_st = torch.empty((rows, H), dtype=torch.bfloat16, device=dev)
        def run_w2_stock():
            group_gemm_nvfp4_nt_groupwise(v2_ref, w2, s2_ref, w2_sf_3d, offs, tile_n=128, tile_k=128, swap_ab=True, out=down_st)
            return routed_partial(down_st, offs, src2dst, TOPK, nvfp4_scales=(am2_ref, w2_amax, w2_denom)).to(torch.bfloat16)
        out2_ref = run_w2_stock()

        out2_m0 = mf_kernel.w2_combine_bf16(torch, v2_ref, s2_ref, w2, w2_sf_3d, offs, am2_ref, w2_amax, w2_denom, dst2src, TOPK, T, tile_mode=0)
        out2_m1 = mf_kernel.w2_combine_bf16(torch, v2_ref, s2_ref, w2, w2_sf_3d, offs, am2_ref, w2_amax, w2_denom, dst2src, TOPK, T, tile_mode=1)
        out2_m2 = mf_kernel.w2_combine_bf16(torch, v2_ref, s2_ref, w2, w2_sf_3d, offs, am2_ref, w2_amax, w2_denom, dst2src, TOPK, T, tile_mode=2)
        out2_e2e = mf_kernel.w2_combine_bf16(torch, v2_f, s2_f, w2, w2_sf_3d, offs, am2_f, w2_amax, w2_denom, dst2src, TOPK, T, tile_mode=1)
        torch.cuda.synchronize()
        if T == 1024:
            am_err = (am2_ref - am2_f).abs().max().item()
            rel_am_err = am_err / max(am2_ref.abs().max().item(), 1e-6)
            val_eq = (v2_ref == v2_f).float().mean().item() * 100.0
            e2e_cos = cos_sim(out2_e2e, out2_ref)
            check("moefuse_w13_zero_smem_acc", rel_am_err < 1e-2 and val_eq > 95.0 and e2e_cos > 0.999,
                  f"rel_amax_err={rel_am_err:.2e} amax_err={am_err:.2e} val_eq={val_eq:.2f}% e2e_cos={e2e_cos:.6f}")
            for name, got in (("noswap128", out2_m0), ("swap64", out2_m1), ("swap128", out2_m2)):
                c = cos_sim(got, out2_ref)
                err = (got.float() - out2_ref.float()).abs().max().item()
                check(f"moefuse_w2_{name}_acc", c > 0.9995, f"cos={c:.6f} max_err={err:.2e}")
            # CUDA graph check for swap64 + zero-SMEM w13
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                vg, sg, amg = mf_kernel.w13_swiglu_quant_1152(torch, a1, a1_sf, w13, w13_sf_3d, offs, a1_amax, w13_amax, w13_denom, gammas, 4.0, 25.0)
                og = mf_kernel.w2_combine_bf16(torch, vg, sg, w2, w2_sf_3d, offs, amg, w2_amax, w2_denom, dst2src, TOPK, T, tile_mode=1)
            cg.replay()
            torch.cuda.synchronize()
            check("moefuse_v2_cuda_graph", cos_sim(og, out2_ref) > 0.999, f"cos={cos_sim(og, out2_ref):.6f}")

        t3_sp = bench_us(run_w13_split, reps=reps, flush=flush)
        t3_fu = bench_us(run_w13_fused, reps=reps, flush=flush)
        t4_st = bench_us(run_w2_stock, reps=reps, flush=flush)
        t4_m0 = bench_us(lambda: mf_kernel.w2_combine_bf16(torch, v2_ref, s2_ref, w2, w2_sf_3d, offs, am2_ref, w2_amax, w2_denom, dst2src, TOPK, T, tile_mode=0), reps=reps, flush=flush)
        t4_m1 = bench_us(lambda: mf_kernel.w2_combine_bf16(torch, v2_ref, s2_ref, w2, w2_sf_3d, offs, am2_ref, w2_amax, w2_denom, dst2src, TOPK, T, tile_mode=1), reps=reps, flush=flush)
        t4_m2 = bench_us(lambda: mf_kernel.w2_combine_bf16(torch, v2_ref, s2_ref, w2, w2_sf_3d, offs, am2_ref, w2_amax, w2_denom, dst2src, TOPK, T, tile_mode=2), reps=reps, flush=flush)
        t_s2d = bench_us(lambda: get_src2dst(dst2src), reps=reps, flush=flush)
        print(f"  [BENCH] MoE T={T:4d} | w13+sw: split={t3_sp:6.0f}us vs zero_smem={t3_fu:6.0f}us ({(1-t3_fu/t3_sp)*100:+5.1f}%, x40={(t3_sp-t3_fu)*40/1000:+.2f}ms) | skip_src2dst={t_s2d:4.0f}us (x40={t_s2d*40/1000:.2f}ms)", flush=True)
        print(f"                  | w2+cmb: stock={t4_st:6.0f}us | noswap128={t4_m0:6.0f}us | swap64={t4_m1:6.0f}us | swap128={t4_m2:6.0f}us", flush=True)


def test_pico12(dev, flush, reps):
    print("\n=== 5. inkling_pico12 wo_ud (N=2304, K=3072) mt=1 vs mt=2 on 188 SMs ===", flush=True)
    from inkling_pico12 import build, ops

    ops.EXT = build.load()
    torch.manual_seed(55)
    w = (torch.randn(2304, 3072, device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
    pack = ops.encode(w, "layer.0.attn.wo_ud")
    check("pico12_default_wo_mt", pack.mt == 2, f"sms={ops._sm_count()} default_mt={pack.mt}")
    for M in (1, 4, 8, 16):
        x = (torch.randn(M, 3072, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
        out1 = torch.empty((M, 2304), device=dev, dtype=torch.bfloat16)
        out2 = torch.empty((M, 2304), device=dev, dtype=torch.bfloat16)
        ops.EXT.gemv(x, pack.buf, 2304, 3072, out1, 1, 16, True)
        ops.EXT.gemv(x, pack.buf, 2304, 3072, out2, 2, 16, True)
        torch.cuda.synchronize()
        if M == 8:
            check("pico12_wo_mt1_vs_mt2_bit_exact", torch.equal(out1, out2), f"M={M}")
        t1 = bench_us(lambda: ops.EXT.gemv(x, pack.buf, 2304, 3072, out1, 1, 16, True), reps=reps * 2, flush=flush)
        t2 = bench_us(lambda: ops.EXT.gemv(x, pack.buf, 2304, 3072, out2, 2, 16, True), reps=reps * 2, flush=flush)
        print(f"  [BENCH] pico12 wo_ud M={M:2d}: mt=2 {t2:5.1f}us -> mt=1 {t1:5.1f}us ({(1-t1/t2)*100:+5.1f}%, x48={(t2-t1)*48/1000:+.3f}ms)", flush=True)


def test_kv12s_decode(dev, flush, reps):
    print("\n=== 6. inkling_kv12s In-Kernel rel_bias Verify Partials & Split-KV Sweep ===", flush=True)
    from inkling_kv12s.attention import inkernel_bias_partials, partials
    from inkling_kv12s.storage import PAGE

    H, HKV, D, EXT = 24, 8, 128, 1024
    scale = 1.0 / math.sqrt(D)
    sk = 16448  # 128 packed pages + 64 staged rows
    layer, pt1, _, _ = _make_kv12s_layer(dev, sk, hkv=HKV, seed=66)
    torch.manual_seed(67)
    proj = (torch.randn(16, EXT, device=dev, dtype=torch.bfloat16) * 0.25).contiguous()

    # Accuracy check: uniform (bs=2, qlen=8) AND ragged (bs=2, cu_q=[0, 5, 13], qmax=8)
    for ragged in (False, True):
        bs = 2
        pt = pt1.repeat(bs, 1).contiguous()
        seq_k = torch.tensor([sk, sk - 37], device=dev, dtype=torch.int32)
        if ragged:
            cu_q = torch.tensor([0, 5, 13], device=dev, dtype=torch.int32)
            T, qmax = 13, 8
        else:
            cu_q = None
            T, qmax = bs * 8, None
        q = torch.randn(T, H, D, device=dev, dtype=torch.bfloat16)
        r = torch.zeros(T, H, 128, device=dev, dtype=torch.bfloat16)
        r[..., :16] = torch.randn(T, H, 16, device=dev, dtype=torch.bfloat16) * 0.5
        rel_bias = torch.einsum("thd,de->the", r[..., :16], proj).contiguous()
        o_ref, m_ref, l_ref = partials(layer, q, pt, seq_k, rel_bias, scale, cu_q=cu_q, qmax=qmax, device_metadata=True)
        o_ik, m_ik, l_ik = inkernel_bias_partials(layer, q, pt, seq_k, r, proj, scale, cu_q=cu_q, qmax=qmax, device_metadata=True)
        torch.cuda.synchronize()
        max_o = (o_ref - o_ik).abs().max().item()
        max_m = torch.where(torch.isfinite(m_ref), (m_ref - m_ik).abs(), torch.zeros_like(m_ref)).max().item()
        max_l = (l_ref - l_ik).abs().max().item()
        check(f"kv12s_inkernel_bias_{'ragged' if ragged else 'uniform'}",
              max_o < 5e-3 and max_m < 1e-4 and max_l < 1e-3,
              f"max_o={max_o:.2e} max_m={max_m:.2e} max_l={max_l:.2e}")

    # Sweep (split_mult, block_n) and compare materialized einsum+partials vs in-kernel bias
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    for bs in (1, 4):
        T = bs * 8
        pt = pt1.repeat(bs, 1).contiguous()
        seq_k = torch.full((bs,), sk, device=dev, dtype=torch.int32)
        q = torch.randn(T, H, D, device=dev, dtype=torch.bfloat16)
        r = torch.zeros(T, H, 128, device=dev, dtype=torch.bfloat16)
        r[..., :16] = torch.randn(T, H, 16, device=dev, dtype=torch.bfloat16) * 0.5
        rel_bias = torch.einsum("thd,de->the", r[..., :16], proj).contiguous()
        t_mat = bench_us(lambda: partials(layer, q, pt, seq_k, torch.einsum("thd,de->the", r[..., :16], proj), scale, device_metadata=True), reps=reps, flush=flush)
        span = pt.shape[1] * PAGE
        sp64 = max(1, min(2 * sms // max(1, bs * HKV), 64, (span + 63) // 64))
        t_ik32 = bench_us(lambda: inkernel_bias_partials(layer, q, pt, seq_k, r, proj, scale, device_metadata=True), reps=reps, flush=flush)
        t_ik64 = bench_us(lambda: inkernel_bias_partials(layer, q, pt, seq_k, r, proj, scale, config=(sp64, 64), device_metadata=True), reps=reps, flush=flush)
        print(f"  [BENCH] kv12s verify bs={bs} ctx={sk}: einsum+p32={t_mat:6.1f}us | ik_bn32={t_ik32:6.1f}us ({(1-t_ik32/t_mat)*100:+5.1f}%) | ik_bn64={t_ik64:6.1f}us ({(1-t_ik64/t_mat)*100:+5.1f}%)", flush=True)
        row = []
        for sm_m, bn in ((2, 32), (2, 64), (2, 128), (3, 64), (4, 64)):
            sp = max(1, min(sm_m * sms // max(1, bs * HKV), 64, (span + bn - 1) // bn))
            t_c = bench_us(lambda sp=sp, bn=bn: partials(layer, q, pt, seq_k, rel_bias, scale, config=(sp, bn), device_metadata=True), reps=reps, flush=flush)
            row.append(f"m{sm_m}/bn{bn}(s={sp})={t_c:.0f}us")
        print(f"  [SWEEP] kv12s bs={bs} ctx={sk}: " + " | ".join(row), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", default="", help="Comma list: swa,mxfp8,direct_kv12s,moefuse,pico12,kv12s_decode")
    p.add_argument("--reps", type=int, default=15)
    args = p.parse_args()

    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    print(f"GPU: {props.name} (cc {props.major}.{props.minor}, {props.multi_processor_count} SMs, "
          f"{props.total_memory / (1024**3):.1f} GiB)", flush=True)
    flush = torch.empty(192 * 1024 * 1024 // 4, dtype=torch.float32, device=dev)

    tests = [
        ("swa", test_swa),
        ("mxfp8", test_mxfp8),
        ("direct_kv12s", test_direct_kv12s),
        ("moefuse", test_moefuse),
        ("pico12", test_pico12),
        ("kv12s_decode", test_kv12s_decode),
    ]
    wanted = {t.strip().lower() for t in args.only.split(",") if t.strip()} if args.only else None
    for name, fn in tests:
        if wanted is not None and name not in wanted:
            continue
        try:
            fn(dev, flush, args.reps)
        except Exception:  # noqa: BLE001
            FAILURES.append(f"{name}: exception")
            traceback.print_exc()

    print("\n" + "=" * 72, flush=True)
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}):", flush=True)
        for f in FAILURES:
            print(f"  - {f}", flush=True)
        return 1
    print("ALL SM120 v2 KERNEL CHECKS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
