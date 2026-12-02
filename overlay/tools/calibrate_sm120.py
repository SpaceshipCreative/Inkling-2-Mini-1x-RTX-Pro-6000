#!/usr/bin/env python3
"""One-shot SM120 (RTX PRO 6000 Blackwell, 188 SMs, 128 MiB L2) calibration suite.

Sweeps all remaining zero-code / config calibration knobs with cold-L2 timing (256 MiB
flush) and exactness checks, and prints copy-pasteable `scripts/launch.sh` overrides:

  1. wide     : INKLING_WIDE_SPLITK & INKLING_WIDE_MAX_M_KIND (qkvr, wo_ud, lm_head vs cuBLAS)
  2. pico     : INKLING_PICO12_WK (4/8/16), INKLING_PICO12_STACK1_FUSE (0/1), STACK1_KV_MT (1/2)
  3. moe2     : INKLING_MOE2_MXFP8 (layers 20-23 FlashInfer CuTe tactics, bitwise exact)
  4. ctx8     : DFLASH_CTX8 (b12x MXFP8 vs BF16 torch.mm on fc [2304,9216] + kv [10240,2304])
  5. accept   : DFLASH_FUSED_ACCEPT & DFLASH_FUSED_MIN_BS (sparse-q Triton vs real stock accept_sampling)
  6. mx8dense : INKLING_MX8DENSE_MIN_{SINGLE,SPLIT_QR,SPLIT,OPROJ} + unified dedup bit-exactness check

Usage (inside the SGLang container, server stopped, ~5 GiB VRAM):
  docker run --rm --gpus all --ipc=host \\
    -v "$PWD/overlay:/opt/inkling-overlay:ro" \\
    -v "$HOME/.cache/inkling2-mini:/root/.cache" \\
    -e PYTHONPATH=/opt/inkling-overlay \\
    --entrypoint python3 \\
    lmsysorg/sglang@sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de \\
    /opt/inkling-overlay/tools/calibrate_sm120.py --json /tmp/sm120_calibration.json
"""

import argparse
import json
import os
import statistics
import sys
import traceback

OVERLAY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if OVERLAY not in sys.path:
    sys.path.insert(0, OVERLAY)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def make_l2_flusher(device, mib=256):
    buf = torch.ones(mib * (1 << 20) // 4, dtype=torch.float32, device=device)
    sink = torch.empty((), dtype=torch.float32, device=device)

    def flush():
        sink.copy_(buf.sum(dtype=torch.float32))

    return flush


def bench_us(fn, flush, warmup=5, iters=25):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    st = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    en = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        flush()
        st[i].record()
        fn()
        en[i].record()
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) * 1000.0 for s, e in zip(st, en))


def cos_sim(a, b):
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    return float(F.cosine_similarity(af, bf, dim=0).item())


# ---------------------------------------------------------------------------
# 1. inkling_wide: Split-K and cuBLAS cutoff sweep on 188 SMs
# ---------------------------------------------------------------------------
def calibrate_wide(dev, sms, flush, iters):
    print("\n=== 1. inkling_wide: Split-K & cuBLAS Cutoff Sweep (188 SMs) ===", flush=True)
    from inkling_pico12 import build as pico_build, ops as pico_ops
    from inkling_wide import build as wide_build, ops as wide_ops

    pico_ops.EXT = pico_build.load()
    wext = wide_build.load()
    wext.prepare(dev.index or 0)
    wide_ops.EXT = wext
    wide_ops.SET.sms = sms
    wide_ops.SET.scope = "all"
    wide_ops.SET.min_m = 17
    wide_ops.SET.max_m = 256
    wide_ops.SET.max_m_kind = {"qkvr": 256, "wo": 256, "head": 256}

    g = torch.Generator(device=dev).manual_seed(11)
    # Inkling-2-Mini real dense shapes: qkvr [8600, 2304] (splits [3072, 1024, 1024, 384, 3072, 24]), wo [2304, 3072]
    w_qkvr = (torch.randn(8600, 2304, device=dev, generator=g) * 0.02).to(torch.bfloat16).contiguous()
    w_wo = (torch.randn(2304, 3072, device=dev, generator=g) * 0.02).to(torch.bfloat16).contiguous()
    w_head = (torch.randn(201024, 2304, device=dev, generator=g) * 0.02).to(torch.bfloat16).contiguous()

    p_qkvr = pico_ops.encode(w_qkvr, "qkvr")
    p_wo = pico_ops.encode(w_wo, "wo_ud")
    p_head = pico_ops.encode(w_head, "lm_head")

    e_qkvr = wide_ops.make(w_qkvr, "qkvr", "qkvr", p_qkvr)
    e_wo = wide_ops.make(w_wo, "wo_ud", "wo", p_wo)
    e_head = wide_ops.make(w_head, "lm_head", "head", p_head)
    wide_ops.ensure_workspace([e_qkvr, e_wo, e_head], 17, 256, dev, grow=True, floats=16 * 256 * 8704)

    res = {"qkvr": {}, "qkvr_stacked": {}, "wo": {}, "head": {}}
    auto_splits = {
        "qkvr_m32": wide_ops.choose_split(e_qkvr.n, e_qkvr.k, 32, "qkvr"),
        "wo_m32": wide_ops.choose_split(e_wo.n, e_wo.k, 32, "wo"),
        "head_m32": wide_ops.choose_split(e_head.n, e_head.k, 32, "head"),
    }
    print(f"  Current auto split-K on {sms} SMs @ M=32: {auto_splits}", flush=True)

    # Plain qkvr & wo_ud
    for kind, w, entry, ms, splits in [
        ("qkvr", w_qkvr, e_qkvr, (24, 32, 48, 64, 96, 128), (1, 2, 3, 4, 6)),
        ("wo", w_wo, e_wo, (24, 32, 48, 64, 96), (1, 2, 3, 4, 6, 8, 11)),
    ]:
        for m in ms:
            x = torch.randn(m, entry.k, device=dev, generator=g).to(torch.bfloat16).contiguous()
            ref = F.linear(x, w)
            t_cublas = bench_us(lambda: F.linear(x, w), flush, iters=iters)
            row = {"cublas_us": round(t_cublas, 2), "splits": {}}
            best_s, best_t = None, 1e18
            for s in splits:
                wide_ops.SET.splitk = {kind: s}
                out = wide_ops.linear(x, entry, torch.bfloat16)
                err = float((out.float() - ref.float()).abs().max().item())
                assert err < 0.08, f"wide {kind} M={m} s={s} err={err}"
                t_s = bench_us(lambda: wide_ops.linear(x, entry, torch.bfloat16), flush, iters=iters)
                row["splits"][str(s)] = round(t_s, 2)
                if t_s < best_t:
                    best_s, best_t = s, t_s
            wide_ops.SET.splitk = {}
            res[kind][str(m)] = row
            sp_str = " ".join(f"s{k}={v:.1f}" for k, v in row["splits"].items())
            gain = (t_cublas - best_t) / t_cublas * 100.0
            print(f"  wide {kind:4s} M={m:3d}: cuBLAS={t_cublas:6.1f}us | {sp_str} | best=s{best_s} ({gain:+.1f}% vs cuBLAS)",
                  flush=True)

    # Stacked qkvr (3 sources of M rows each, regions=(3072, 4096, 5120))
    regions = (3072, 4096, 5120)
    for m in (24, 32, 48, 64, 96):
        q = torch.randn(m, 2304, device=dev, generator=g).to(torch.bfloat16).contiguous()
        k = torch.randn(m, 2304, device=dev, generator=g).to(torch.bfloat16).contiguous()
        v = torch.randn(m, 2304, device=dev, generator=g).to(torch.bfloat16).contiguous()
        cat = torch.cat([q, k, v], dim=0)
        t_cublas = bench_us(lambda: F.linear(cat, w_qkvr), flush, iters=iters)
        row = {"cublas_3M_us": round(t_cublas, 2), "splits": {}}
        best_s, best_t = None, 1e18
        for s in (1, 2, 3, 4):
            wide_ops.SET.splitk = {"qkvr": s}
            t_s = bench_us(lambda: wide_ops.stacked_project(q, k, v, e_qkvr, regions), flush, iters=iters)
            row["splits"][str(s)] = round(t_s, 2)
            if t_s < best_t:
                best_s, best_t = s, t_s
        wide_ops.SET.splitk = {}
        res["qkvr_stacked"][str(m)] = row
        sp_str = " ".join(f"s{k}={v:.1f}" for k, v in row["splits"].items())
        gain = (t_cublas - best_t) / t_cublas * 100.0
        print(f"  wide qkvr_st M={m:2d}: cuBLAS(3M)={t_cublas:6.1f}us | {sp_str} | best=s{best_s} ({gain:+.1f}%)",
              flush=True)

    # LM head (FP32 output)
    for m in (24, 32, 64, 128, 256):
        x = torch.randn(m, 2304, device=dev, generator=g).to(torch.bfloat16).contiguous()
        t_cublas = bench_us(lambda: F.linear(x, w_head).float(), flush, iters=max(10, iters // 2))
        wide_ops.SET.splitk = {"head": 1}
        t_w = bench_us(lambda: wide_ops.linear(x, e_head, torch.float32), flush, iters=max(10, iters // 2))
        wide_ops.SET.splitk = {}
        gain = (t_cublas - t_w) / t_cublas * 100.0
        res["head"][str(m)] = {"cublas_us": round(t_cublas, 2), "wide_s1_us": round(t_w, 2)}
        print(f"  wide head M={m:3d}: cuBLAS+fp32={t_cublas:6.1f}us | wide(s1)={t_w:6.1f}us ({gain:+.1f}%)", flush=True)

    # Derive recommended INKLING_WIDE_SPLITK & INKLING_WIDE_MAX_M_KIND
    def best_split_at(tbl, m_list):
        cands = list(tbl[str(m_list[0])]["splits"].keys())
        return min(cands, key=lambda s: sum(tbl[str(m)]["splits"][s] for m in m_list))

    rec_qkvr_s = int(best_split_at(res["qkvr"], [24, 32]))
    rec_wo_s = int(best_split_at(res["wo"], [24, 32]))

    def max_m_beating(tbl, s_str, ref_key="cublas_us"):
        # Return 16 (< min_m=17) to cleanly disable inkling_wide for a kind when cuBLAS beats it at all M>=24.
        best_m = 16
        for m_s, row in sorted(tbl.items(), key=lambda kv: int(kv[0])):
            if row["splits"][s_str] < row[ref_key]:
                best_m = int(m_s)
        return best_m

    rec_qkvr_max = max(
        max_m_beating(res["qkvr"], str(rec_qkvr_s), "cublas_us"),
        max_m_beating(res["qkvr_stacked"], str(rec_qkvr_s), "cublas_3M_us"),
    )
    rec_wo_max = max_m_beating(res["wo"], str(rec_wo_s), "cublas_us")
    raw_head_max = max(
        (int(m_s) for m_s, r in res["head"].items() if r["wide_s1_us"] < r["cublas_us"]),
        default=16,
    )
    # INKLING_CERT_WIDE=1 requires wide head split-K == 1 (else exit 78) and head >= 128 (else cert_wide disables!).
    rec_head_max = max(128, raw_head_max)
    rec = {
        "INKLING_WIDE_SPLITK": f"qkvr={rec_qkvr_s},wo={rec_wo_s},head=1",
        "INKLING_WIDE_MAX_M_KIND": f"qkvr={rec_qkvr_max},wo={rec_wo_max},head={rec_head_max}",
    }
    if raw_head_max < 128:
        print(f"  [NOTE] cuBLAS beat full wide head above M={raw_head_max}, clamping head={rec_head_max} to keep INKLING_CERT_WIDE=1 active",
              flush=True)
    print(f"  => Recommended: {rec}", flush=True)
    del w_qkvr, w_wo, w_head, p_qkvr, p_wo, p_head, e_qkvr, e_wo, e_head
    torch.cuda.empty_cache()
    return {"details": res, "recommended": rec}


# ---------------------------------------------------------------------------
# 2. inkling_pico12: WK (4/8/16), STACK1_FUSE (0/1), STACK1_KV_MT (1/2)
# ---------------------------------------------------------------------------
def calibrate_pico(dev, flush, iters):
    print("\n=== 2. inkling_pico12: WK, STACK1_FUSE & STACK1_KV_MT Sweep ===", flush=True)
    from inkling_pico12 import build as pico_build, ops as pico_ops

    pico_ops.EXT = pico_build.load()
    pico_ops.RANGE_EXT = pico_build.load_range()
    pico_ops.SET.stack1 = True
    pico_ops.SET.wo_mt = 2

    g = torch.Generator(device=dev).manual_seed(22)
    w_qkvr = (torch.randn(8600, 2304, device=dev, generator=g) * 0.02).to(torch.bfloat16).contiguous()
    w_wo = (torch.randn(2304, 3072, device=dev, generator=g) * 0.02).to(torch.bfloat16).contiguous()
    w_head = (torch.randn(201024, 2304, device=dev, generator=g) * 0.02).to(torch.bfloat16).contiguous()
    p_qkvr = pico_ops.encode(w_qkvr, "qkvr")
    p_wo = pico_ops.encode(w_wo, "wo_ud")
    p_head = pico_ops.encode(w_head, "lm_head")

    wk_res = {}
    for name, pack, dtype in [
        ("qkvr", p_qkvr, torch.bfloat16),
        ("wo_ud", p_wo, torch.bfloat16),
        ("head", p_head, torch.float32),
    ]:
        wk_res[name] = {}
        for m in (1, 8, 16):
            x = torch.randn(m, pack.k, device=dev, generator=g).to(torch.bfloat16).contiguous()
            pico_ops.SET.wk = 16
            ref = pico_ops.linear(x, pack, dtype)
            row = {}
            for wk in (4, 8, 16):
                pico_ops.SET.wk = wk
                out = pico_ops.linear(x, pack, dtype)
                assert cos_sim(out, ref) > 0.999999, f"pico {name} M={m} wk={wk} mismatch"
                t = bench_us(lambda: pico_ops.linear(x, pack, dtype), flush, iters=iters)
                row[str(wk)] = round(t, 2)
            wk_res[name][str(m)] = row
            print(f"  pico {name:5s} M={m:2d}: wk4={row['4']:6.1f}us | wk8={row['8']:6.1f}us | wk16={row['16']:6.1f}us",
                  flush=True)

    # Sweep stack1_fuse & stack1_kv_mt across every wk so c1 step weighting uses real 20x plain + 28x stacked + 48x wo_ud
    plan = pico_ops.QkvrPlan(p_qkvr, None, 3072, 5120)
    st_by_wk = {}
    greedy_totals = {}
    sampled_totals = {}
    for wk in (4, 8, 16):
        pico_ops.SET.wk = wk
        st_wk = {}
        for m in (8, 16):
            stacked = torch.randn(3 * m, 2304, device=dev, generator=g).to(torch.bfloat16).contiguous()
            pico_ops.SET.stack1_fuse = False
            pico_ops.SET.stack1_kv_mt = 1
            ref = pico_ops.stacked_project(stacked, m, plan)
            row = {}
            for fuse, kv_mt in [(False, 1), (False, 2)] + ([(True, 1)] if m <= 8 else []):
                pico_ops.SET.stack1_fuse = fuse
                pico_ops.SET.stack1_kv_mt = kv_mt
                out = pico_ops.stacked_project(stacked, m, plan)
                assert torch.equal(out[:m, :3072].view(torch.int16), ref[:m, :3072].view(torch.int16))
                assert torch.equal(out[:m, 5120:].view(torch.int16), ref[:m, 5120:].view(torch.int16))
                assert torch.equal(out[m:, 3072:5120].view(torch.int16), ref[m:, 3072:5120].view(torch.int16))
                t = bench_us(lambda: pico_ops.stacked_project(stacked, m, plan), flush, iters=iters)
                row[f"fuse{int(fuse)}_kvmt{kv_mt}"] = round(t, 2)
            st_wk[str(m)] = row
            print(f"  pico stack1 wk={wk:2d} M={m:2d}: " + " | ".join(f"{k}={v:.1f}us" for k, v in row.items()), flush=True)
        st_by_wk[str(wk)] = st_wk
        best_st8 = min(st_wk["8"].values())
        g_tot = 20 * wk_res["qkvr"]["8"][str(wk)] + 28 * best_st8 + 48 * wk_res["wo_ud"]["8"][str(wk)]
        greedy_totals[wk] = g_tot
        sampled_totals[wk] = g_tot + wk_res["head"]["8"][str(wk)]

    best_wk = min(greedy_totals, key=greedy_totals.get)
    print(f"  pico c1 (M=8) greedy step (20x plain + 28x stack1 + 48x wo): "
          f"wk4={greedy_totals[4]/1e3:.3f}ms | wk8={greedy_totals[8]/1e3:.3f}ms | wk16={greedy_totals[16]/1e3:.3f}ms -> best=wk{best_wk}",
          flush=True)
    print(f"  pico c1 (M=8) sampled step (+1x full head):                  "
          f"wk4={sampled_totals[4]/1e3:.3f}ms | wk8={sampled_totals[8]/1e3:.3f}ms | wk16={sampled_totals[16]/1e3:.3f}ms",
          flush=True)

    st_res = st_by_wk[str(best_wk)]
    rec_fuse = 1 if st_res["8"]["fuse1_kvmt1"] < min(st_res["8"]["fuse0_kvmt1"], st_res["8"]["fuse0_kvmt2"]) else 0
    rec_kvmt = 2 if (st_res["8"]["fuse0_kvmt2"] + st_res["16"]["fuse0_kvmt2"]) < (st_res["8"]["fuse0_kvmt1"] + st_res["16"]["fuse0_kvmt1"]) else 1
    rec = {
        "INKLING_PICO12_WK": str(best_wk),
        "INKLING_PICO12_STACK1_FUSE": str(rec_fuse),
        "INKLING_PICO12_STACK1_KV_MT": str(rec_kvmt),
    }
    print(f"  => Recommended: {rec}", flush=True)
    del w_qkvr, w_wo, w_head, p_qkvr, p_wo, p_head
    torch.cuda.empty_cache()
    return {"wk": wk_res, "stack1_by_wk": st_by_wk, "recommended": rec}


# ---------------------------------------------------------------------------
# 3. inkling_moe2 MXFP8 (Layers 20-23) bitwise-exact tactic sweep
# ---------------------------------------------------------------------------
def calibrate_moe2_mxfp8(dev, flush, iters):
    print("\n=== 3. inkling_moe2 MXFP8 (Layers 20-23) Tactic Sweep ===", flush=True)
    from flashinfer.grouped_mm.cute_sm120_mxfp8_groupwise.core import get_gemm_sm120_module_cute_mxfp8
    from sglang.kernels.ops.gemm.inkling2_grouped_sm120 import mxfp8_expert_matmul
    from sglang.kernels.ops.moe.inkling2_experts_sm120 import mxfp8_routed_quantize
    from sglang.kernels.ops.moe.inkling2_route import route_metadata
    from sglang.kernels.ops.quantization.inkling2_mxfp8_scales_sm120 import mxfp8_weight_scales
    from inkling_moe2 import tiles as moe2_tiles

    mod = get_gemm_sm120_module_cute_mxfp8()
    E, TOPK = 128, 8
    tactics = list(moe2_tiles.MX_TACTICS)
    # (tokens, distinct_experts) spanning decode c1..c8 + prefill up to 7936
    scenarios = [
        (1, 8), (8, 32), (16, 56), (32, 88), (64, 112),
        (128, 128), (256, 128), (512, 128), (1024, 128), (2048, 128), (4096, 128), (7936, 128),
    ]
    g = torch.Generator(device=dev).manual_seed(33)
    details = {}
    rule_parts = []

    for name, n, k in [("w13", 2304, 2304), ("w2", 2304, 1152)]:
        weight = (torch.randn((E, n, k), device=dev, generator=g) * 0.5).to(torch.float8_e4m3fn)
        ue8m0 = torch.randint(122, 130, (E, n, k // 32), dtype=torch.uint8, device=dev, generator=g)
        wscale = mxfp8_weight_scales(ue8m0)
        details[name] = {}
        wins = []  # (rows, best_tac, gain_pct)
        for t, u in scenarios:
            rows = t * TOPK
            pool = torch.randperm(E, device=dev, generator=g)[:u].to(torch.int32)
            idx = torch.arange(rows, device=dev, dtype=torch.int64) % u
            ids = pool[idx].view(t, TOPK)
            wts = torch.ones((t, TOPK), device=dev, dtype=torch.float32) / TOPK
            if rows <= 4096:
                _, dst2src, _, _, offsets, *_ = route_metadata(ids.flatten(), wts.flatten(), 0, E, E)
            else:
                flat = ids.flatten().to(torch.int64)
                dst2src = torch.argsort(flat, stable=True).to(torch.int32)
                counts = torch.bincount(flat, minlength=E).to(torch.int32)
                offsets = torch.zeros(E + 1, dtype=torch.int32, device=dev)
                offsets[1:] = torch.cumsum(counts, dim=0)
            if name == "w13":
                x = torch.randn((t, k), device=dev, generator=g).to(torch.bfloat16)
                vals, sc = mxfp8_routed_quantize(x=x, dst2src=dst2src, top_k=TOPK, offsets=offsets)
            else:
                x = torch.randn((rows, k), device=dev, generator=g).to(torch.bfloat16)
                ident = torch.arange(rows, dtype=torch.int32, device=dev)
                vals, sc = mxfp8_routed_quantize(x=x, dst2src=ident, top_k=1, offsets=offsets)

            ref = mxfp8_expert_matmul(vals, sc, weight, wscale, offsets)
            n_it = max(10, iters // 2) if t >= 2048 else iters
            t_stock = bench_us(lambda: mxfp8_expert_matmul(vals, sc, weight, wscale, offsets), flush, iters=n_it)

            out = torch.empty((rows, n), dtype=torch.bfloat16, device=dev)
            tac_times = {}
            best_tac, best_t = None, t_stock
            for tm, tn in tactics:
                try:
                    mod.moe_gemm_mxfp8_nt_groupwise_tuned(vals, weight, sc, wscale, offsets, out, "MN", 1, 1, 32, False, tm, tn)
                    torch.cuda.synchronize()
                    exact = bool(torch.equal(out.view(torch.int16), ref.view(torch.int16)))
                    if not exact:
                        tac_times[f"{tm}x{tn}"] = "non_exact"
                        continue
                    t_c = bench_us(
                        lambda tm=tm, tn=tn: mod.moe_gemm_mxfp8_nt_groupwise_tuned(
                            vals, weight, sc, wscale, offsets, out, "MN", 1, 1, 32, False, tm, tn
                        ),
                        flush, iters=n_it,
                    )
                    tac_times[f"{tm}x{tn}"] = round(t_c, 2)
                    if t_c < best_t:
                        best_tac, best_t = (tm, tn), t_c
                except Exception as exc:  # noqa: BLE001
                    tac_times[f"{tm}x{tn}"] = f"err:{type(exc).__name__}"

            gain = (t_stock - best_t) / t_stock * 100.0
            details[name][str(rows)] = {"tokens": t, "stock_us": round(t_stock, 2), "tactics": tac_times, "best": best_tac, "gain_pct": round(gain, 2)}
            ts = " ".join(f"{k}={v:.1f}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in tac_times.items())
            print(f"  moe2_mx {name} T={t:4d} (rows={rows:5d}): stock={t_stock:6.1f}us | {ts} | best={best_tac} ({gain:+.1f}%)",
                  flush=True)
            wins.append((rows, best_tac if gain >= 2.0 else None))
        del weight, ue8m0, wscale
        torch.cuda.empty_cache()

        # Coalesce adjacent winning row bands into INKLING_MOE2_MXFP8 rules
        i = 0
        while i < len(wins):
            rows_i, tac_i = wins[i]
            if tac_i is None:
                i += 1
                continue
            lo = 1 if i == 0 else (wins[i - 1][0] + rows_i) // 2 + 1
            j = i
            while j + 1 < len(wins) and wins[j + 1][1] == tac_i:
                j += 1
            hi = 65536 if j == len(wins) - 1 else (wins[j][0] + wins[j + 1][0]) // 2
            rule_parts.append(f"{lo}-{hi}@{n}x{k}:tile_m={tac_i[0]},tile_n={tac_i[1]}")
            i = j + 1

    spec = ";".join(rule_parts) if rule_parts else "none"
    if spec != "none":
        moe2_tiles.parse_mxfp8(spec)  # validate grammar
    print(f"  => Recommended: INKLING_MOE2_MXFP8={spec!r}", flush=True)
    return {"details": details, "recommended": {"INKLING_MOE2_MXFP8": spec}}


# ---------------------------------------------------------------------------
# 4. inkling_dfbytes DFLASH_CTX8 (b12x MXFP8 vs BF16 torch.mm)
# ---------------------------------------------------------------------------
def calibrate_ctx8(dev, flush, iters):
    print("\n=== 4. inkling_dfbytes: DFLASH_CTX8 (b12x MXFP8 vs BF16) ===", flush=True)
    from inkling_dfbytes import ctx8

    g = torch.Generator(device=dev).manual_seed(44)
    w_fc = (torch.randn(2304, 9216, device=dev, generator=g) * 0.02).to(torch.bfloat16).contiguous()
    w_kv = (torch.randn(10240, 2304, device=dev, generator=g) * 0.02).to(torch.bfloat16).contiguous()
    c_fc = ctx8.build(w_fc)
    c_kv = ctx8.build(w_kv)

    res = {}
    for m in (1, 4, 8, 16, 32, 64):
        x_fc = torch.randn(m, 9216, device=dev, generator=g).to(torch.bfloat16).contiguous()
        x_kv = torch.randn(m, 2304, device=dev, generator=g).to(torch.bfloat16).contiguous()
        out_kv = torch.empty((m, 10240), dtype=torch.bfloat16, device=dev)

        ref_fc = torch.mm(x_fc, w_fc.t())
        ref_kv = torch.mm(x_kv, w_kv.t())
        mx_fc = ctx8.gemm(x_fc, c_fc)
        mx_kv = ctx8.gemm(x_kv, c_kv, out=out_kv)

        t_bf = bench_us(lambda: (torch.mm(x_fc, w_fc.t()), torch.mm(x_kv, w_kv.t(), out=out_kv)), flush, iters=iters)
        t_mx = bench_us(lambda: (ctx8.gemm(x_fc, c_fc), ctx8.gemm(x_kv, c_kv, out=out_kv)), flush, iters=iters)
        gain = (t_bf - t_mx) / t_bf * 100.0
        res[str(m)] = {
            "bf16_us": round(t_bf, 2),
            "ctx8_us": round(t_mx, 2),
            "gain_pct": round(gain, 2),
            "cos_fc": round(cos_sim(mx_fc, ref_fc), 6),
            "cos_kv": round(cos_sim(mx_kv, ref_kv), 6),
        }
        print(f"  ctx8 M={m:2d}: BF16={t_bf:6.1f}us | b12x_MXFP8={t_mx:6.1f}us ({gain:+.1f}%) | "
              f"cos_fc={res[str(m)]['cos_fc']:.5f} cos_kv={res[str(m)]['cos_kv']:.5f}", flush=True)

    rec_on = 1 if res["4"]["ctx8_us"] < res["4"]["bf16_us"] and res["16"]["ctx8_us"] < res["16"]["bf16_us"] else 0
    print(f"  => Recommended: DFLASH_CTX8={rec_on} (also A/B against DFLASH_AUX_GRAPH=1 in live serving)", flush=True)
    del w_fc, w_kv, c_fc, c_kv
    torch.cuda.empty_cache()
    return {"details": res, "recommended": {"DFLASH_CTX8": str(rec_on)}}


# ---------------------------------------------------------------------------
# 5. inkling_dfaccept: sparse-q fused sampled accept crossover (MIN_BS)
# ---------------------------------------------------------------------------
def calibrate_accept(dev, flush, iters):
    print("\n=== 5. inkling_dfaccept: Sparse-q Fused Sampled Accept Crossover ===", flush=True)
    from types import SimpleNamespace
    from inkling_dfaccept.core import TritonPrims, accept_core_sparse

    try:
        from sglang.kernels.ops.speculative.dspark.dspark_accept import accept_sampling
    except Exception as exc:  # noqa: BLE001
        print(f"  [WARN] real sglang accept_sampling unavailable ({exc!r}); using approximate fallback", flush=True)
        accept_sampling = None

    V, S, G, K = 201024, 8, 7, 16
    prims = TritonPrims()
    g = torch.Generator(device=dev).manual_seed(55)
    res = {}
    first_win = None

    for bs in (1, 2, 4, 8, 16):
        logits = (torch.randn((bs * S, V), device=dev, generator=g) * 3.0).to(torch.float32).contiguous()
        cand_ids = torch.randint(0, V - 966, (bs, G, K), device=dev, generator=g, dtype=torch.int64)
        q_raw = torch.softmax(torch.randn((bs, G, K), device=dev, generator=g), dim=-1)
        drafts = cand_ids[:, :, 0]
        candidates = torch.cat([torch.zeros((bs, 1), dtype=torch.int64, device=dev), drafts], dim=1)
        temps = torch.full((bs,), 0.8, dtype=torch.float32, device=dev)
        coins = torch.rand((bs, G), dtype=torch.float32, device=dev, generator=g)
        dense_q = torch.zeros((bs, G, V), dtype=torch.float32, device=dev)
        si = SimpleNamespace(
            need_top_k_sampling=False, need_top_p_sampling=False, need_min_p_sampling=False,
            temperatures=temps.view(-1, 1), is_all_greedy=False,
        )
        di = SimpleNamespace(max_top_k=None, uniform_top_k_value=None)

        if accept_sampling is not None:
            def stock_dense():
                dense_q.scatter_(-1, cand_ids, q_raw)
                out = accept_sampling(
                    candidates=candidates, target_logits=logits, draft_probs=dense_q,
                    sampling_info=si, draft_input=di, gamma=G, verify_num_draft_tokens=S,
                    block_verification=True,
                )
                dense_q.scatter_(-1, cand_ids, 0.0)
                return out
        else:
            def stock_dense():
                dense_q.zero_()
                dense_q.scatter_(2, cand_ids, q_raw)
                p = torch.softmax(logits.view(bs, S, V) / temps[:, None, None], dim=-1)
                return p[:, :G].gather(2, drafts[..., None]), dense_q.gather(2, drafts[..., None])

        def sparse_fused():
            return accept_core_sparse(
                prims, candidates=candidates, target_logits=logits, cand_ids=cand_ids,
                q_rows=q_raw, t_temps=temps, live_lens=None, block_verification=True, coins=coins,
            )

        t_stock = bench_us(stock_dense, flush, warmup=3, iters=max(10, iters // 2))
        t_fused = bench_us(sparse_fused, flush, warmup=3, iters=max(10, iters // 2))
        gain = (t_stock - t_fused) / t_stock * 100.0
        res[str(bs)] = {
            "stock_dense_us": round(t_stock, 1),
            "fused_sparse_us": round(t_fused, 1),
            "gain_pct": round(gain, 1),
            "real_accept_sampling": accept_sampling is not None,
        }
        tag = "real" if accept_sampling is not None else "approx"
        print(f"  dfaccept bs={bs:2d} ({tag}): stock_dense={t_stock:7.1f}us | fused_sparse={t_fused:7.1f}us ({gain:+.1f}%)",
              flush=True)
        if first_win is None and t_fused < t_stock:
            first_win = bs
        del logits, dense_q
        torch.cuda.empty_cache()

    rec = {
        "DFLASH_FUSED_ACCEPT": "1" if first_win is not None else "0",
        "DFLASH_FUSED_MIN_BS": str(first_win or 16),
    }
    print(f"  => Recommended: {rec}", flush=True)
    return {"details": res, "recommended": rec}


# ---------------------------------------------------------------------------
# 6. inkling_mx8dense: unified single-copy dedup check + low-M threshold sweep
# ---------------------------------------------------------------------------
def calibrate_mx8dense(dev, flush, iters):
    print("\n=== 6. inkling_mx8dense: Unified Dedup Check & Low-M Cutoff Sweep ===", flush=True)
    from types import SimpleNamespace
    from flashinfer import mm_mxfp8, mxfp8_quantize
    import inkling_mx8dense as mx8

    split_sizes = [3072, 1024, 1024, 384, 3072, 24]
    q_sz, k_sz, v_sz = split_sizes[0], split_sizes[1], split_sizes[2]
    rest_lo = q_sz + k_sz + v_sz
    rest_sz = sum(split_sizes) - rest_lo
    g = torch.Generator(device=dev).manual_seed(66)
    w_qkvr = (torch.randn(8600, 2304, device=dev, generator=g) * 0.02).to(torch.bfloat16).contiguous()
    w_wo = (torch.randn(2304, 3072, device=dev, generator=g) * 0.02).to(torch.bfloat16).contiguous()

    pack = mx8._pack_qkvr(SimpleNamespace(weight=w_qkvr), split_sizes)
    assert pack is not None and pack["unified"], "expected unified 128-row-aligned qkvr dedup pack"
    wo_pack = mx8._pack_oproj(SimpleNamespace(weight=w_wo))
    assert wo_pack is not None

    # Verify unified zero-copy slices are bit-identical to separate mxfp8_quantize calls!
    x_chk = (torch.randn(256, 2304, device=dev, generator=g) * 0.5).to(torch.bfloat16).contiguous()
    aq_chk, asf_chk = mxfp8_quantize(x_chk, is_sf_swizzled_layout=True)
    for label, w_slice, (pq, psf) in [
        ("qr", torch.cat([w_qkvr[:q_sz], w_qkvr[rest_lo:]], dim=0), pack["qr"]),
        ("k", w_qkvr[q_sz : q_sz + k_sz], pack["k"]),
        ("v", w_qkvr[q_sz + k_sz : rest_lo], pack["v"]),
    ]:
        wp, _ = mx8._pad_rows(w_slice, align=128)
        sq, ssf = mxfp8_quantize(wp, is_sf_swizzled_layout=True)
        assert torch.equal(pq.view(torch.uint8), sq.view(torch.uint8)), f"dedup q mismatch on {label}"
        assert torch.equal(psf.view(torch.uint8), ssf.view(torch.uint8)), f"dedup sf mismatch on {label}"
        y_uni = mm_mxfp8(aq_chk, pq.t(), asf_chk, psf, out_dtype=torch.bfloat16, backend="b12x")
        y_sep = mm_mxfp8(aq_chk, sq.t(), asf_chk, ssf, out_dtype=torch.bfloat16, backend="b12x")
        assert torch.equal(y_uni.view(torch.int16), y_sep.view(torch.int16)), f"dedup GEMM mismatch on {label}"
    # Check unified full GEMM matches qr/k/v slices bit-exact
    full_q, full_sf = pack["full"]
    y_full = mm_mxfp8(aq_chk, full_q.t(), asf_chk, full_sf, out_dtype=torch.bfloat16, backend="b12x")
    y_qr = mm_mxfp8(aq_chk, pack["qr"][0].t(), asf_chk, pack["qr"][1], out_dtype=torch.bfloat16, backend="b12x")
    y_k = mm_mxfp8(aq_chk, pack["k"][0].t(), asf_chk, pack["k"][1], out_dtype=torch.bfloat16, backend="b12x")
    y_v = mm_mxfp8(aq_chk, pack["v"][0].t(), asf_chk, pack["v"][1], out_dtype=torch.bfloat16, backend="b12x")
    qr_pad = pack["qr_pad"]
    assert cos_sim(y_full[:, :q_sz], y_qr[:, :q_sz]) > 0.999999
    assert cos_sim(y_full[:, q_sz : q_sz + rest_sz], y_qr[:, q_sz : q_sz + rest_sz]) > 0.999999
    assert cos_sim(y_full[:, qr_pad : qr_pad + k_sz], y_k) > 0.999999
    assert cos_sim(y_full[:, qr_pad + k_sz : qr_pad + k_sz + v_sz], y_v) > 0.999999
    print("  [PASS] unified qkvr dedup: bit-exact weights/scales/GEMM vs separate packs (-491 MB VRAM across 24 layers)",
          flush=True)

    ms = (256, 512, 768, 1024, 1280, 1536, 1792, 2048, 2304, 3072, 4096)
    res = {"single": {}, "split3": {}, "oproj": {}}
    w_qr_bf = torch.cat([w_qkvr[:q_sz], w_qkvr[rest_lo:]], dim=0).contiguous()
    w_k_bf = w_qkvr[q_sz : q_sz + k_sz].contiguous()
    w_v_bf = w_qkvr[q_sz + k_sz : rest_lo].contiguous()

    min_single = 2304
    min_split_qr = 2304
    min_split = 2304
    min_oproj = 2048
    got_single = got_sqr = got_split = got_oproj = False

    for m in ms:
        n_it = max(10, iters // 2) if m >= 2048 else iters
        xq = torch.randn(m, 2304, device=dev, generator=g).to(torch.bfloat16).contiguous()
        xk = torch.randn(m, 2304, device=dev, generator=g).to(torch.bfloat16).contiguous()
        xv = torch.randn(m, 2304, device=dev, generator=g).to(torch.bfloat16).contiguous()
        xo = torch.randn(m, 3072, device=dev, generator=g).to(torch.bfloat16).contiguous()

        # 1-source qkvr
        t_s_bf = bench_us(lambda: F.linear(xq, w_qkvr), flush, iters=n_it)
        def run_s_mx():
            aq, asf = mxfp8_quantize(xq, is_sf_swizzled_layout=True)
            return mm_mxfp8(aq, full_q.t(), asf, full_sf, out_dtype=torch.bfloat16, backend="b12x")
        t_s_mx = bench_us(run_s_mx, flush, iters=n_it)
        res["single"][str(m)] = {"bf16_us": round(t_s_bf, 1), "mx8_us": round(t_s_mx, 1)}
        if not got_single and t_s_mx < t_s_bf:
            min_single, got_single = m, True

        # 3-source qkvr: BF16 vs hybrid ([q|rest] MXFP8 + k/v BF16) vs full MXFP8
        t_3_bf = bench_us(lambda: (F.linear(xq, w_qr_bf), F.linear(xk, w_k_bf), F.linear(xv, w_v_bf)), flush, iters=n_it)
        def run_3_hyb():
            aq, asf = mxfp8_quantize(xq, is_sf_swizzled_layout=True)
            oqr = mm_mxfp8(aq, pack["qr"][0].t(), asf, pack["qr"][1], out_dtype=torch.bfloat16, backend="b12x")
            return oqr, F.linear(xk, w_k_bf), F.linear(xv, w_v_bf)
        def run_3_mx():
            aq, asfq = mxfp8_quantize(xq, is_sf_swizzled_layout=True)
            ak, asfk = mxfp8_quantize(xk, is_sf_swizzled_layout=True)
            av, asfv = mxfp8_quantize(xv, is_sf_swizzled_layout=True)
            return (
                mm_mxfp8(aq, pack["qr"][0].t(), asfq, pack["qr"][1], out_dtype=torch.bfloat16, backend="b12x"),
                mm_mxfp8(ak, pack["k"][0].t(), asfk, pack["k"][1], out_dtype=torch.bfloat16, backend="b12x"),
                mm_mxfp8(av, pack["v"][0].t(), asfv, pack["v"][1], out_dtype=torch.bfloat16, backend="b12x"),
            )
        t_3_hyb = bench_us(run_3_hyb, flush, iters=n_it)
        t_3_mx = bench_us(run_3_mx, flush, iters=n_it)
        res["split3"][str(m)] = {"bf16_us": round(t_3_bf, 1), "hybrid_us": round(t_3_hyb, 1), "mx8_us": round(t_3_mx, 1)}
        if not got_sqr and min(t_3_hyb, t_3_mx) < t_3_bf:
            min_split_qr, got_sqr = m, True
        if not got_split and t_3_mx < min(t_3_bf, t_3_hyb):
            min_split, got_split = m, True

        # wo_ud o_proj
        t_o_bf = bench_us(lambda: F.linear(xo, w_wo), flush, iters=n_it)
        def run_o_mx():
            ao, asf = mxfp8_quantize(xo, is_sf_swizzled_layout=True)
            return mm_mxfp8(ao, wo_pack["q"].t(), asf, wo_pack["sf"], out_dtype=torch.bfloat16, backend="b12x")
        t_o_mx = bench_us(run_o_mx, flush, iters=n_it)
        res["oproj"][str(m)] = {"bf16_us": round(t_o_bf, 1), "mx8_us": round(t_o_mx, 1)}
        if not got_oproj and t_o_mx < t_o_bf:
            min_oproj, got_oproj = m, True

        print(
            f"  mx8dense M={m:4d}: single bf={t_s_bf:5.1f} mx={t_s_mx:5.1f} | "
            f"split3 bf={t_3_bf:5.1f} hyb={t_3_hyb:5.1f} mx={t_3_mx:5.1f} | "
            f"oproj bf={t_o_bf:5.1f} mx={t_o_mx:5.1f}",
            flush=True,
        )

    min_split_qr = min(min_split_qr, min_split)
    rec = {
        "INKLING_MX8DENSE_MIN_SINGLE": str(min_single),
        "INKLING_MX8DENSE_MIN_SPLIT_QR": str(min_split_qr),
        "INKLING_MX8DENSE_MIN_SPLIT": str(min_split),
        "INKLING_MX8DENSE_MIN_OPROJ": str(min_oproj),
    }
    print(f"  => Recommended: {rec}", flush=True)
    del w_qkvr, w_wo, w_qr_bf, w_k_bf, w_v_bf, pack, wo_pack
    torch.cuda.empty_cache()
    return {"details": res, "recommended": rec}


def main():
    ap = argparse.ArgumentParser(description="SM120 calibration suite for Inkling-2-Mini")
    ap.add_argument("--only", default="wide,pico,moe2,ctx8,accept,mx8dense", help="Comma-separated sections to run")
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--flush-mib", type=int, default=256)
    ap.add_argument("--json", default="", help="Optional JSON output path")
    args = ap.parse_args()

    dev = torch.device("cuda", torch.cuda.current_device())
    prop = torch.cuda.get_device_properties(dev)
    sms = int(prop.multi_processor_count)
    print(f"GPU: {prop.name} (cc {prop.major}.{prop.minor}, {sms} SMs, {prop.total_memory / (1<<30):.1f} GiB)", flush=True)
    flush = make_l2_flusher(dev, args.flush_mib)

    sections = [s.strip().lower() for s in args.only.split(",") if s.strip()]
    out = {"gpu": prop.name, "sms": sms, "sections": {}, "recommended": {}}

    runners = {
        "wide": lambda: calibrate_wide(dev, sms, flush, args.iters),
        "pico": lambda: calibrate_pico(dev, flush, args.iters),
        "moe2": lambda: calibrate_moe2_mxfp8(dev, flush, args.iters),
        "ctx8": lambda: calibrate_ctx8(dev, flush, args.iters),
        "accept": lambda: calibrate_accept(dev, flush, args.iters),
        "mx8dense": lambda: calibrate_mx8dense(dev, flush, args.iters),
    }

    for name in sections:
        if name not in runners:
            raise SystemExit(f"Unknown section: {name}")
        try:
            r = runners[name]()
            out["sections"][name] = r
            out["recommended"].update(r.get("recommended", {}))
        except Exception as exc:  # noqa: BLE001
            print(f"  [ERROR] section {name} failed: {exc}", flush=True)
            traceback.print_exc()
            out["sections"][name] = {"error": str(exc)}

    print("\n" + "=" * 72, flush=True)
    print("RECOMMENDED SM120 LAUNCH.SH OVERRIDES:", flush=True)
    for k, v in out["recommended"].items():
        print(f"  {k}={v!r}", flush=True)
    print("=" * 72, flush=True)

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"Saved -> {args.json}", flush=True)


if __name__ == "__main__":
    main()
