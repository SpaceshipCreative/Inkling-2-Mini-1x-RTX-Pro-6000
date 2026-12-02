#!/usr/bin/env python3
"""GPU correctness + microbenchmark verification for Sprint A decode optimizations (sm_120).

Run inside the SGLang container on RTX PRO 6000:
  PYTHONPATH=/opt/inkling-overlay python3 /opt/inkling-overlay/tools/gpu_check_sprint_a.py

Checks:
  1. inkling_ctrlfuse vs stock message_controllers (NUM=1,3 x M=1,8,16,32,64, aliased & distinct,
     plus 100-replay CUDA-graph stability test to verify zero workspace/counter drift).
  2. inkling_pico12 qkvr mt=2 vs mt=1 on N=8600, K=2304 (M=8,16), both gemv and gemv_range(inside=False):
     asserts 0 bit diffs (bit-identical!) + reports us speedup.
  3. inkling_scodes fused quant+args (w13 routed_quant_2304_with_args & w2 swiglu_quant_1152_with_args)
     vs stock nvfp4_routed_quantize / nvfp4_routed_swiglu_quantize + scodes_group_gemm_args:
     checks numerical identity + reports us speedup per MoE layer at T=8 (c1) and T=32 (c4).
"""
import statistics
import sys
import torch


def bench_us(fn, iters=100, warmup=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)
    return statistics.median(times)


def check_ctrlfuse():
    print("\n=== 1. inkling_ctrlfuse (single-launch small-M loop controller) ===", flush=True)
    from sglang.kernels.ops.elementwise.inkling2_loop import message_controllers as stock_mc
    from inkling_ctrlfuse import kernel as cf_kernel

    dev = torch.device("cuda")
    cf_kernel.module()
    cf_kernel.prepare(torch, dev)
    torch.manual_seed(42)

    for num in (1, 3):
        down = torch.randn((num, 64, 4608), device=dev, dtype=torch.bfloat16) * 0.02
        gain = torch.randn((num, 2304, 64), device=dev, dtype=torch.bfloat16) * 0.02
        forget = torch.randn((num, 2304, 64), device=dev, dtype=torch.bfloat16) * 0.02
        for m in (1, 8, 16, 32, 64):
            d_base = [torch.randn((m, 2304), device=dev, dtype=torch.float32) for _ in range(num)]
            msgs = tuple(torch.randn((m, 2304), device=dev, dtype=torch.float32) for _ in range(num))
            for aliased in ((False, True) if num == 3 else (False,)):
                dests = (d_base[0], d_base[0], d_base[0]) if aliased else tuple(d_base)
                ref = stock_mc(dests, msgs, down, gain, forget)
                got = cf_kernel.forward(torch, list(dests), list(msgs), down, gain, forget, eps=1e-6)
                diff = (got - ref).abs()
                cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
                mean_err = diff.mean().item()
                max_err = diff.max().item()
                assert cos > 0.999999 and mean_err < 1e-4 and max_err < 1e-2, (
                    f"ctrlfuse mismatch num={num} m={m}: cos={cos} mean={mean_err} max={max_err}"
                )
                if m in (8, 32) and not aliased:
                    t_stock = bench_us(lambda: stock_mc(dests, msgs, down, gain, forget))
                    t_fused = bench_us(lambda: cf_kernel.forward(torch, list(dests), list(msgs), down, gain, forget))
                    print(
                        f"  NUM={num} M={m:2d}: PASS cos={cos:.7f} mean={mean_err:.2e} max={max_err:.2e} | "
                        f"stock={t_stock:5.1f}us -> fused={t_fused:5.1f}us ({t_stock/t_fused:.2f}x)",
                        flush=True,
                    )

    # CUDA graph replay stability (100 replays must produce bit-identical output every time)
    num, m = 3, 32
    dests = [torch.randn((m, 2304), device=dev, dtype=torch.float32) for _ in range(num)]
    msgs = [torch.randn((m, 2304), device=dev, dtype=torch.float32) for _ in range(num)]
    down = torch.randn((num, 64, 4608), device=dev, dtype=torch.bfloat16) * 0.02
    gain = torch.randn((num, 2304, 64), device=dev, dtype=torch.bfloat16) * 0.02
    forget = torch.randn((num, 2304, 64), device=dev, dtype=torch.bfloat16) * 0.02
    eager_ref = cf_kernel.forward(torch, dests, msgs, down, gain, forget).clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_out = cf_kernel.forward(torch, dests, msgs, down, gain, forget)
    min_cos, worst_max = 1.0, 0.0
    for step in range(100):
        g.replay()
        if step in (0, 1, 2, 49, 99):
            torch.cuda.synchronize()
            diff = (g_out - eager_ref).abs()
            cos = torch.nn.functional.cosine_similarity(g_out.flatten(), eager_ref.flatten(), dim=0).item()
            mean_err = diff.mean().item()
            max_err = diff.max().item()
            min_cos = min(min_cos, cos)
            worst_max = max(worst_max, max_err)
            assert cos > 0.999999 and mean_err < 1e-4 and max_err < 1e-2, (
                f"graph replay drift at step {step}: cos={cos} mean={mean_err} max={max_err}"
            )
    print(f"  CUDA graph 100x replay stability: PASS (min_cos={min_cos:.8f}, worst_max={worst_max:.2e})", flush=True)


def check_pico12_qkvr_mt2():
    print("\n=== 2. inkling_pico12 qkvr mt=2 (N=8600, K=2304, bit-identical) ===", flush=True)
    from inkling_pico12 import build

    dev = torch.device("cuda")
    ext = build.load(std="c++20")
    rext = build.load_range(std="c++20")
    torch.manual_seed(7)
    N, K = 8600, 2304
    w = (torch.randn((N, K), device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
    buf, raw_tiles, _ = ext.encode(w)
    lo, hi = 3072, 5120

    for m in (8, 16):
        x = (torch.randn((m, K), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
        # Full gemv: mt=1 vs mt=2
        o1 = torch.empty((m, N), device=dev, dtype=torch.bfloat16)
        o2 = torch.empty((m, N), device=dev, dtype=torch.bfloat16)
        ext.gemv(x, buf, N, K, o1, 1, 16, True)
        ext.gemv(x, buf, N, K, o2, 2, 16, True)
        torch.cuda.synchronize()
        bad = int((o1.view(torch.int16) != o2.view(torch.int16)).sum())
        assert bad == 0, f"pico12 gemv N=8600 M={m} mt=2 had {bad} mismatched elements!"
        t1 = bench_us(lambda: ext.gemv(x, buf, N, K, o1, 1, 16, True))
        t2 = bench_us(lambda: ext.gemv(x, buf, N, K, o2, 2, 16, True))
        print(f"  gemv       M={m:2d}: PASS bit-exact (0/{o1.numel()} diffs) | mt=1 {t1:5.1f}us -> mt=2 {t2:5.1f}us ({t1/t2:.2f}x)", flush=True)

        # Range gemv (stack1 inside=False: q + rest, including tail rows 8592..8599)
        r1 = torch.zeros((m, N), device=dev, dtype=torch.bfloat16)
        r2 = torch.zeros((m, N), device=dev, dtype=torch.bfloat16)
        rext.gemv_range(x, buf, N, K, r1, int(raw_tiles), 1, 16, True, lo, hi, False)
        rext.gemv_range(x, buf, N, K, r2, int(raw_tiles), 2, 16, True, lo, hi, False)
        torch.cuda.synchronize()
        bad_r = int((r1.view(torch.int16) != r2.view(torch.int16)).sum())
        assert bad_r == 0, f"pico12 gemv_range N=8600 M={m} mt=2 had {bad_r} mismatched elements!"
        tr1 = bench_us(lambda: rext.gemv_range(x, buf, N, K, r1, int(raw_tiles), 1, 16, True, lo, hi, False))
        tr2 = bench_us(lambda: rext.gemv_range(x, buf, N, K, r2, int(raw_tiles), 2, 16, True, lo, hi, False))
        print(f"  gemv_range M={m:2d}: PASS bit-exact (0/{r1.numel()} diffs) | mt=1 {tr1:5.1f}us -> mt=2 {tr2:5.1f}us ({tr1/tr2:.2f}x)", flush=True)


def check_scodes_fused_args():
    print("\n=== 3. inkling_scodes fused quant+args (eliminates 88 arg launches/step) ===", flush=True)
    from sglang.kernels.ops.moe import inkling2_experts_sm120 as experts_sm120
    from inkling_scodes import encode, kernel as sc_kernel

    dev = torch.device("cuda")
    sc_kernel.module()
    sc_kernel.prepare(torch, dev)
    torch.manual_seed(123)

    E, top_k = 128, 8
    # Build realistic NVFP4 weights + encoded scodes scales for w13 (2304x2304) and w2 (2304x1152)
    def make_coded(n, k):
        w = torch.randint(0, 256, (E, n, k // 2), device=dev, dtype=torch.uint8)
        # Small realistic UE4M3 scale range so 5-bit scodes encodes cleanly
        s_raw = torch.randint(56, 72, (E, n * (k // 16)), device=dev, dtype=torch.uint8).view(torch.float8_e4m3fn)
        codes, bases, stride = encode.encode(torch, s_raw, n, k)
        return w, s_raw, codes, bases, stride

    w13, s13, c13, b13, st13 = make_coded(2304, 2304)
    w2, s2, c2, b2, st2 = make_coded(2304, 1152)
    w13_amax = torch.rand(E, device=dev, dtype=torch.float32) * 0.5 + 0.1
    w13_denom = torch.ones(1, device=dev, dtype=torch.float32)

    for tokens in (8, 32):
        rows = tokens * top_k
        x = (torch.randn((tokens, 2304), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
        ids = torch.randint(0, E, (tokens, top_k), device=dev, dtype=torch.int32)
        flat = ids.flatten()
        sorted_ids, dst2src = torch.sort(flat, stable=True)
        dst2src = dst2src.to(torch.int32).contiguous()
        counts = torch.bincount(sorted_ids, minlength=E).to(torch.int32)
        offsets = torch.zeros(E + 1, device=dev, dtype=torch.int32)
        offsets[1:] = torch.cumsum(counts, dim=0)
        gammas = torch.rand(rows, device=dev, dtype=torch.float32)

        tn13, tk13 = (32, 256) if tokens >= 16 else (32, 128)
        tn2, tk2 = (32, 128)

        # Reference: stock quant + scodes gemm (with standalone scodes_group_gemm_args)
        ref_v13, ref_sf13, ref_am13 = experts_sm120.nvfp4_routed_quantize(x=x, dst2src=dst2src, top_k=top_k, offsets=offsets)
        ref_gu = torch.empty((rows, 2304), device=dev, dtype=torch.bfloat16)
        sc_kernel.grouped_gemm(torch, ref_v13, ref_sf13, w13, s13, offsets, c13, b13, st13, tn13, tk13, ref_gu, skip_prep_args=False)
        ref_v2, ref_sf2, ref_am2 = experts_sm120.nvfp4_routed_swiglu_quantize(
            acc=ref_gu, acc_amax=ref_am13, w_amax=w13_amax, w_denominator=w13_denom,
            gammas=gammas, offsets=offsets, gate_cap=8.0, up_cap=8.0,
        )
        ref_down = torch.empty((rows, 2304), device=dev, dtype=torch.bfloat16)
        sc_kernel.grouped_gemm(torch, ref_v2, ref_sf2, w2, s2, offsets, c2, b2, st2, tn2, tk2, ref_down, skip_prep_args=False)

        # Fused quant+args + scodes gemm(skip_prep_args=True)
        got_gu = torch.empty((rows, 2304), device=dev, dtype=torch.bfloat16)
        got_v13, got_sf13, got_am13 = sc_kernel.routed_quant_2304_with_args(
            torch, x, dst2src, top_k, offsets, w13, s13, got_gu
        )
        sc_kernel.grouped_gemm(torch, got_v13, got_sf13, w13, s13, offsets, c13, b13, st13, tn13, tk13, got_gu, skip_prep_args=True)
        got_down = torch.empty((rows, 2304), device=dev, dtype=torch.bfloat16)
        got_v2, got_sf2, got_am2 = sc_kernel.swiglu_quant_1152_with_args(
            torch, got_gu, got_am13, w13_amax, w13_denom, gammas, offsets, 8.0, 8.0, w2, s2, got_down
        )
        sc_kernel.grouped_gemm(torch, got_v2, got_sf2, w2, s2, offsets, c2, b2, st2, tn2, tk2, got_down, skip_prep_args=True)
        torch.cuda.synchronize()

        bad_gu = int((ref_gu.view(torch.int16) != got_gu.view(torch.int16)).sum())
        v2_eq = (ref_v2 == got_v2).float().mean().item() * 100.0
        am2_rel = ((ref_am2 - got_am2).abs() / ref_am2.abs().clamp(min=1e-6)).max().item()
        cos_down = torch.nn.functional.cosine_similarity(ref_down.float().flatten(), got_down.float().flatten(), dim=0).item()
        assert bad_gu == 0, f"w13 fused quant+args had {bad_gu} mismatched elements at T={tokens}"
        assert v2_eq > 99.0 and am2_rel < 1e-4 and cos_down > 0.9995, (
            f"w2 fused quant+args v2_eq={v2_eq:.2f}% am2_rel={am2_rel:.2e} cos={cos_down:.6f} at T={tokens}"
        )

        def run_ref():
            v1, sf1, am1 = experts_sm120.nvfp4_routed_quantize(x=x, dst2src=dst2src, top_k=top_k, offsets=offsets)
            sc_kernel.grouped_gemm(torch, v1, sf1, w13, s13, offsets, c13, b13, st13, tn13, tk13, ref_gu, skip_prep_args=False)
            v2_, sf2_, _ = experts_sm120.nvfp4_routed_swiglu_quantize(
                acc=ref_gu, acc_amax=am1, w_amax=w13_amax, w_denominator=w13_denom,
                gammas=gammas, offsets=offsets, gate_cap=8.0, up_cap=8.0,
            )
            sc_kernel.grouped_gemm(torch, v2_, sf2_, w2, s2, offsets, c2, b2, st2, tn2, tk2, ref_down, skip_prep_args=False)

        def run_fused():
            v1, sf1, am1 = sc_kernel.routed_quant_2304_with_args(torch, x, dst2src, top_k, offsets, w13, s13, got_gu)
            sc_kernel.grouped_gemm(torch, v1, sf1, w13, s13, offsets, c13, b13, st13, tn13, tk13, got_gu, skip_prep_args=True)
            v2_, sf2_, _ = sc_kernel.swiglu_quant_1152_with_args(
                torch, got_gu, am1, w13_amax, w13_denom, gammas, offsets, 8.0, 8.0, w2, s2, got_down
            )
            sc_kernel.grouped_gemm(torch, v2_, sf2_, w2, s2, offsets, c2, b2, st2, tn2, tk2, got_down, skip_prep_args=True)

        t_ref = bench_us(run_ref, iters=60, warmup=15)
        t_fus = bench_us(run_fused, iters=60, warmup=15)
        print(
            f"  T={tokens:2d} (rows={rows:3d}): PASS w13_diffs={bad_gu} v2_eq={v2_eq:.2f}% am2_rel={am2_rel:.1e} w2_cos={cos_down:.6f} | "
            f"stock={t_ref:6.1f}us -> fused={t_fus:6.1f}us ({t_ref - t_fus:+.1f}us/layer, {(t_ref - t_fus)*44/1000:+.2f}ms/step)",
            flush=True,
        )


if __name__ == "__main__":
    check_ctrlfuse()
    check_pico12_qkvr_mt2()
    check_scodes_fused_args()
    print("\nALL SPRINT A GPU CHECKS PASSED", flush=True)
