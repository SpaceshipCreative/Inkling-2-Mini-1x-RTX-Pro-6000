#!/usr/bin/env python3
"""Analyze Nsight Systems (.sqlite) exports + nvidia-smi CSVs for Inkling-2-Mini (sm_120).

Usage:
  python3 bench/analyze_nsys.py profiles/nsys-20261201-233000
  python3 bench/analyze_nsys.py c1_decode.sqlite prefill_117k.sqlite --out report.md

Produces a concise Markdown report (stdout + report.md) and summary.json with:
  - Wall span vs merged GPU-active time vs idle bubbles (and gap distribution)
  - CUDA Graph vs Eager kernel split + cudaStreamSynchronize / D2H copy stalls
  - Subsystem rollup tailored to Inkling-2-Mini SM120 overlays
  - Top-25 individual GPU kernels (count, total ms, mean/median/p95 us, % GPU, % wall)
  - Correlated 280 W Max-Q power, SM clock, and sw_power_cap throttle stats
  - Ready-to-run `ncu --kernel-name regex:...` next-step hints
"""
import argparse
import collections
import csv
import json
import re
import sqlite3
import statistics
import sys
from pathlib import Path

# Ordered, first-match-wins subsystem classification tailored to Inkling-2-Mini sm_120 overlays.
SUBSYSTEM_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "inkling_attn (prefill)",
        re.compile(
            r"prefill_fwd_mx|prefill_fwd\b|unpack_kv12s_kv_|compute_k_mean_|"
            r"quantize_active_[kv]_mxfp8|pack_proj|zero_tail_rows",
            re.I,
        ),
    ),
    (
        "kv12s (packed KV)",
        re.compile(
            r"_packed_partials|_packed_inkernel_bias_partials|_gather_active|"
            r"_mark_pages|_collect_pages|_reserve\b|_scatter\b|_pack\b|_publish\b|kv12",
            re.I,
        ),
    ),
    (
        "vattn (verify attn)",
        re.compile(r"vattn|rel_bias|verify_rel_bias", re.I),
    ),
    (
        "moefuse (swiglu/w2)",
        re.compile(
            r"fast_swiglu_quant_1152|fast_quant_known_amax_1152|FusedW2Combine|"
            r"prep_args_noswap|prep_args_swap|moefuse",
            re.I,
        ),
    ),
    (
        "moe_glue (route/quant)",
        re.compile(
            r"scodes_group_gemm_args|inkling_scodes::|k_scodes_decode_swizzled|k_route_meta_scodes|"
            r"route_metadata_kernel|_zero_tails|_compute_src2dst_kernel|_compute_expert_offsets_kernel|"
            r"_compute_block_metadata_kernel|_memset_block_metadata_kernel|_compute_num_tokens_per_expert|"
            r"nvfp4_quantize_routed|nvfp4_swiglu_quantize_routed|inkling2_routed_quant_sm120|"
            r"_routed_partial_bf16|quantize_with_block_size|act_and_mul_kernel|"
            r"_route_metadata|_route_topk|_gather_routed|_remap_mask_kernel|silu_and_mul|"
            r"permute_tokens|unpermute",
            re.I,
        ),
    ),
    (
        "moe_gemm (NVFP4/MXFP8)",
        re.compile(
            r"GroupProblemShape|SM120BlockScaled|cute_sm12x_gemm|grouped_gemm|group_gemm|"
            r"BlockScaled.*Group|bmm_fp4|moe_|fused_moe",
            re.I,
        ),
    ),
    (
        "mx8dense/b12x (MXFP8)",
        re.compile(r"b12x|dense_blockscaled_gemm|mxf8|mx8|fp8_blockwise|nvfp8", re.I),
    ),
    (
        "pico12/wide (BF16x)",
        re.compile(
            r"wide::|k_gemv16|k_wide\b|k_bf16x_|k_tile_bf16|k_decode\b|k_decode_bf16x|k_validate_certwide",
            re.I,
        ),
    ),
    (
        "cert_head (6-bit LM)",
        re.compile(
            r"k_screen|k_exact8|k_exact16|k_rowmax|k_select\b|k_norm\b|"
            r"k_threshold|k_candidates|k_finish\b",
            re.I,
        ),
    ),
    (
        "dflash (drafter/w8)",
        re.compile(
            r"k_w8gemv|k_w8_narrow_sm120|k_w8_smem_sm120|k_w8_reduce_fp32_to_bf16|"
            r"dflash|hotvocab|_mass_kernel|_race_kernel",
            re.I,
        ),
    ),
    (
        "pfuse/phoist/ctrl",
        re.compile(
            r"pfuse_decode_sm120::|pfuse_prefill_sm120::|_bank_down_kernel|"
            r"_mix1_hoist_kernel|_stats_dest_kernel|_down_visit_kernel|_bank_stats_kernel|"
            r"_controller_mix|_controller_down|_controller_norm|_loop_mix|_loop_stats|"
            r"_resnorm_kernel|_sconv_residual|_qkvr_split_gemv|inkling2_attn_res|"
            r"rmsnorm|rms_norm|fused_add_rms",
            re.I,
        ),
    ),
    (
        "attn_glue (sconv/gate/kv)",
        re.compile(
            r"_attention_prologue|prologue|qr_clip_sm120::|_sconv_post_kernel|update_sconv_cache_kernel|"
            r"k_paired_dyn_proj_sm120|inkling2_sconv|sconv_kernel|short_conv|causal_conv|"
            r"_combine_gate_sink_kernel|store_kvcache_kernel|inkling2_qk_l2_clip",
            re.I,
        ),
    ),
    (
        "fa4/flashattn",
        re.compile(r"flash_fwd|fmha|flash::|fa4|BatchDecode|BatchPrefill", re.I),
    ),
    (
        "cublas/bf16_gemm",
        re.compile(r"nvjet|cublas|cutlass_80_|cutlass::|gemm|gemv|splitK", re.I),
    ),
    (
        "elementwise/reduce/copy",
        re.compile(
            r"at::native|vectorized_elementwise|unrolled_elementwise|reduce_kernel|"
            r"DeviceRadixSort|RadixTopKKernel|"
            r"CatArray|indexSelect|indexPut|scatter|gather|softmax|arange|fill_kernel|"
            r"copy_kernel|direct_copy|transpose|triton_",
            re.I,
        ),
    ),
]


def classify_kernel(name: str) -> str:
    for label, rx in SUBSYSTEM_RULES:
        if rx.search(name):
            return label
    return "other"


def _summarize_cutlass_moe(full: str) -> str | None:
    """Turn giant CUTLASS 3.x grouped/block-scaled template names into compact, distinct labels."""
    if "GroupProblemShape" not in full and "SM120BlockScaled" not in full:
        return None
    tags = []
    if "FusedW2Combine" in full:
        tags.append("FusedW2Combine")
    elif "SM120BlockScaled" in full:
        tags.append("SM120BlockScaled")
    else:
        tags.append("GroupGemm")
    if "float_e2m1" in full or "nv_float4" in full or "mx_float4" in full:
        tags.append("fp4")
    elif "float_e4m3" in full or "mx_float8" in full:
        tags.append("fp8")
    if "scodes" in full.lower():
        tags.append("scodes")
    # Extract CTA tile shape cute::tuple<cute::C<M>, cute::C<N>, cute::C<K>>, skipping ClusterShape<1,1,1>
    tile_matches = re.findall(
        r"C<(?:\(int\)\s*)?(\d+)>\s*,\s*(?:cute::)?C<(?:\(int\)\s*)?(\d+)>\s*,\s*(?:cute::)?C<(?:\(int\)\s*)?(\d+)>",
        full,
    )
    cta_tile = next(((a, b, c) for (a, b, c) in tile_matches if int(a) >= 16 or int(b) >= 16 or int(c) >= 16), None)
    if cta_tile:
        tags.append(f"{cta_tile[0]}x{cta_tile[1]}x{cta_tile[2]}")
    else:
        # Fallback for numeric template params like SM120BlockScaledBuilder<128, 8, ...>
        m2 = re.search(r"SM120BlockScaled\w*<([^>]{1,36})>", full)
        if m2:
            nums = re.findall(r"\d+", m2.group(1))
            if nums:
                tags.append("x".join(nums[:4]))
    if "SwapAB" in full or "RowMajor" in full and "ColumnMajor" in full:
        if "SwapAB" in full:
            tags.append("swapAB")
    if "Pingpong" in full:
        tags.append("pingpong")
    elif "Cooperative" in full:
        tags.append("coop")
    return "cutlass:" + "_".join(tags)


def shorten_kernel_name(name: str, max_len: int = 72) -> str:
    """Strip noisy C++ namespaces/parameter lists while keeping template discriminators legible."""
    s = name.strip()
    summary = _summarize_cutlass_moe(s)
    if summary is not None:
        return summary
    # Strip trailing argument list "(...)" at top-level parens
    depth = 0
    cut = len(s)
    for i, ch in enumerate(s):
        if ch == "<":
            depth += 1
        elif ch == ">" and depth > 0:
            depth -= 1
        elif ch == "(" and depth == 0:
            cut = i
            break
    s = s[:cut].strip()
    # Drop leading return type like "void "
    if s.startswith("void "):
        s = s[5:].strip()
    # Compress long namespaces
    s = s.replace("at::native::", "at::").replace("cutlass::device_kernel<", "cutlass<")
    s = s.replace("flashinfer::", "fi::").replace("c10::", "")
    # Collapse whitespace
    s = re.sub(r"\s+", " ", s)
    if len(s) > max_len:
        s = s[: max_len - 3] + "..."
    return s


def suggest_ncu_regex(name: str) -> str:
    """Return a clean token suitable for `ncu --kernel-name regex:<token>`."""
    for tok in ("FusedW2Combine", "SM120BlockScaled", "GroupProblemShape"):
        if tok in name:
            return tok
    s = name.strip()
    if s.startswith("void "):
        s = s[5:].strip()
    head = s.split("(", 1)[0].split("<", 1)[0].split("::")[-1].strip()
    head = re.sub(r"[^A-Za-z0-9_]", "", head)
    return head or "kernel"


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    intervals.sort()
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def table_cols(conn: sqlite3.Connection, name: str) -> set[str]:
    return {r[1] for r in conn.execute(f"PRAGMA table_info({name})").fetchall()}


def analyze_sqlite(sqlite_path: Path) -> dict:
    conn = sqlite3.connect(str(sqlite_path))
    try:
        if not table_exists(conn, "CUPTI_ACTIVITY_KIND_KERNEL"):
            return {"error": f"No CUPTI_ACTIVITY_KIND_KERNEL table in {sqlite_path.name}"}

        strings: dict[int, str] = {}
        if table_exists(conn, "StringIds"):
            for sid, val in conn.execute("SELECT id, value FROM StringIds"):
                strings[sid] = val

        kcols = table_cols(conn, "CUPTI_ACTIVITY_KIND_KERNEL")
        name_col = "demangledName" if "demangledName" in kcols else "shortName"
        short_col = "shortName" if "shortName" in kcols else name_col
        graph_col = (
            "graphNodeId"
            if "graphNodeId" in kcols
            else ("graphId" if "graphId" in kcols else None)
        )
        has_grid = {"gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ"}.issubset(kcols)
        has_reg = "registersPerThread" in kcols

        sel = [f"start", f"end", name_col, short_col]
        sel.append(graph_col if graph_col else "0")
        if has_grid:
            sel += ["gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ"]
        else:
            sel += ["0", "0", "0", "0", "0", "0"]
        sel.append("registersPerThread" if has_reg else "0")

        rows = conn.execute(f"SELECT {', '.join(sel)} FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
        if not rows:
            return {"error": f"0 GPU kernels recorded in {sqlite_path.name}"}

        all_intervals: list[tuple[int, int]] = []
        kernel_stats: dict[str, dict] = {}
        subsys_stats: dict[str, dict] = collections.defaultdict(
            lambda: {"calls": 0, "ns": 0, "graph_ns": 0, "eager_ns": 0}
        )
        total_kernel_ns = 0
        graph_kernel_calls = 0
        graph_kernel_ns = 0
        eager_kernel_calls = 0
        eager_kernel_ns = 0

        for row in rows:
            s, e, nid, sid, gid, gx, gy, gz, bx, by, bz, regs = row
            dur = max(0, e - s)
            all_intervals.append((s, e))
            total_kernel_ns += dur
            full_name = strings.get(nid) or strings.get(sid) or f"kernel_{nid}"
            is_graph = bool(gid and gid != 0)
            if is_graph:
                graph_kernel_calls += 1
                graph_kernel_ns += dur
            else:
                eager_kernel_calls += 1
                eager_kernel_ns += dur

            sub = classify_kernel(full_name)
            st = subsys_stats[sub]
            st["calls"] += 1
            st["ns"] += dur
            if is_graph:
                st["graph_ns"] += dur
            else:
                st["eager_ns"] += dur

            ks = kernel_stats.get(full_name)
            if ks is None:
                ks = {
                    "full_name": full_name,
                    "short": shorten_kernel_name(full_name),
                    "subsystem": sub,
                    "calls": 0,
                    "ns": 0,
                    "durs_us": [],
                    "graph_calls": 0,
                    "eager_calls": 0,
                    "grid_sum": 0,
                    "block_sum": 0,
                    "regs": regs,
                }
                kernel_stats[full_name] = ks
            ks["calls"] += 1
            ks["ns"] += dur
            ks["durs_us"].append(dur / 1000.0)
            if is_graph:
                ks["graph_calls"] += 1
            else:
                ks["eager_calls"] += 1
            ks["grid_sum"] += int(gx) * max(1, int(gy)) * max(1, int(gz))
            ks["block_sum"] += int(bx) * max(1, int(by)) * max(1, int(bz))

        # Include memcpy / memset in GPU busy intervals & subsystem rollup
        memcpy_ns = 0
        memcpy_calls = 0
        if table_exists(conn, "CUPTI_ACTIVITY_KIND_MEMCPY"):
            for s, e in conn.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY"):
                dur = max(0, e - s)
                memcpy_ns += dur
                memcpy_calls += 1
                all_intervals.append((s, e))
        memset_ns = 0
        memset_calls = 0
        if table_exists(conn, "CUPTI_ACTIVITY_KIND_MEMSET"):
            for s, e in conn.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMSET"):
                dur = max(0, e - s)
                memset_ns += dur
                memset_calls += 1
                all_intervals.append((s, e))
        if memcpy_calls or memset_calls:
            st = subsys_stats["memcpy/memset"]
            st["calls"] += memcpy_calls + memset_calls
            st["ns"] += memcpy_ns + memset_ns
            st["eager_ns"] += memcpy_ns + memset_ns

        merged = merge_intervals(all_intervals)
        span_start = merged[0][0]
        span_end = merged[-1][1]
        wall_ns = max(1, span_end - span_start)
        busy_ns = sum(e - s for s, e in merged)
        idle_ns = max(0, wall_ns - busy_ns)

        gaps_us = [
            (merged[i][0] - merged[i - 1][1]) / 1000.0
            for i in range(1, len(merged))
            if merged[i][0] > merged[i - 1][1]
        ]
        gap_summary = {
            "count": len(gaps_us),
            "gt_10us_count": sum(1 for g in gaps_us if g > 10.0),
            "gt_50us_count": sum(1 for g in gaps_us if g > 50.0),
            "gt_200us_count": sum(1 for g in gaps_us if g > 200.0),
            "gt_1ms_count": sum(1 for g in gaps_us if g > 1000.0),
            "gt_50us_ms": round(sum(g for g in gaps_us if g > 50.0) / 1000.0, 2),
            "gt_200us_ms": round(sum(g for g in gaps_us if g > 200.0) / 1000.0, 2),
            "gt_1ms_ms": round(sum(g for g in gaps_us if g > 1000.0) / 1000.0, 2),
            "median_us": round(statistics.median(gaps_us), 2) if gaps_us else 0.0,
            "p95_us": round(percentile(gaps_us, 95), 2) if gaps_us else 0.0,
            "max_ms": round(max(gaps_us) / 1000.0, 3) if gaps_us else 0.0,
            "top_5_ms": [round(g / 1000.0, 3) for g in sorted(gaps_us, reverse=True)[:5]],
        }

        # CUDA runtime API hotspots (syncs, graph launches, memcpy)
        runtime_summary: list[dict] = []
        graph_launches = 0
        graph_launch_period_ms = None
        if table_exists(conn, "CUPTI_ACTIVITY_KIND_RUNTIME"):
            rcols = table_cols(conn, "CUPTI_ACTIVITY_KIND_RUNTIME")
            if "nameId" in rcols:
                rt_agg: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
                gl_starts: list[int] = []
                for s, e, nid in conn.execute(
                    "SELECT start, end, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME"
                ):
                    rname = strings.get(nid, f"rt_{nid}")
                    dur = max(0, e - s)
                    rt_agg[rname][0] += 1
                    rt_agg[rname][1] += dur
                    if "cudaGraphLaunch" in rname:
                        gl_starts.append(s)
                graph_launches = len(gl_starts)
                if len(gl_starts) >= 2:
                    gl_starts.sort()
                    diffs = [(gl_starts[i] - gl_starts[i - 1]) / 1e6 for i in range(1, len(gl_starts))]
                    graph_launch_period_ms = round(statistics.median(diffs), 3)
                for rname, (cnt, ns) in sorted(rt_agg.items(), key=lambda kv: -kv[1][1])[:10]:
                    runtime_summary.append({
                        "api": rname,
                        "calls": cnt,
                        "total_ms": round(ns / 1e6, 2),
                        "mean_us": round((ns / max(1, cnt)) / 1e3, 1),
                    })

        total_gpu_sum_ns = max(1, total_kernel_ns + memcpy_ns + memset_ns)
        subsystems = []
        for sub, st in sorted(subsys_stats.items(), key=lambda kv: -kv[1]["ns"]):
            subsystems.append({
                "subsystem": sub,
                "calls": st["calls"],
                "total_ms": round(st["ns"] / 1e6, 2),
                "pct_gpu": round(100.0 * st["ns"] / total_gpu_sum_ns, 2),
                "pct_wall": round(100.0 * st["ns"] / wall_ns, 2),
                "pct_graphed": round(100.0 * st["graph_ns"] / max(1, st["ns"]), 1),
            })

        top_kernels = []
        for ks in sorted(kernel_stats.values(), key=lambda x: -x["ns"])[:25]:
            durs = ks["durs_us"]
            top_kernels.append({
                "name": ks["short"],
                "full_name": ks["full_name"],
                "ncu_regex": suggest_ncu_regex(ks["full_name"]),
                "subsystem": ks["subsystem"],
                "calls": ks["calls"],
                "total_ms": round(ks["ns"] / 1e6, 2),
                "mean_us": round(sum(durs) / max(1, len(durs)), 1),
                "median_us": round(statistics.median(durs), 1),
                "p95_us": round(percentile(durs, 95), 1),
                "pct_gpu": round(100.0 * ks["ns"] / total_gpu_sum_ns, 2),
                "pct_wall": round(100.0 * ks["ns"] / wall_ns, 2),
                "avg_ctas": round(ks["grid_sum"] / max(1, ks["calls"]), 1),
                "avg_threads": round(ks["block_sum"] / max(1, ks["calls"]), 1),
                "regs": ks["regs"],
                "dispatch": (
                    "graph"
                    if ks["eager_calls"] == 0
                    else ("eager" if ks["graph_calls"] == 0 else f"mix({ks['graph_calls']}g/{ks['eager_calls']}e)")
                ),
            })

        return {
            "file": sqlite_path.name,
            "wall_ms": round(wall_ns / 1e6, 2),
            "gpu_busy_ms": round(busy_ns / 1e6, 2),
            "gpu_busy_pct": round(100.0 * busy_ns / wall_ns, 2),
            "gpu_idle_ms": round(idle_ns / 1e6, 2),
            "gpu_idle_pct": round(100.0 * idle_ns / wall_ns, 2),
            "kernel_sum_ms": round(total_kernel_ns / 1e6, 2),
            "overlap_ratio": round(total_gpu_sum_ns / max(1, busy_ns), 3),
            "total_kernel_calls": len(rows),
            "graph_kernel_calls": graph_kernel_calls,
            "graph_kernel_ms": round(graph_kernel_ns / 1e6, 2),
            "graph_kernel_pct": round(100.0 * graph_kernel_ns / max(1, total_kernel_ns), 1),
            "eager_kernel_calls": eager_kernel_calls,
            "eager_kernel_ms": round(eager_kernel_ns / 1e6, 2),
            "eager_kernel_pct": round(100.0 * eager_kernel_ns / max(1, total_kernel_ns), 1),
            "cuda_graph_launches": graph_launches,
            "graph_launch_median_period_ms": graph_launch_period_ms,
            "memcpy_calls": memcpy_calls,
            "memcpy_ms": round(memcpy_ns / 1e6, 2),
            "memset_calls": memset_calls,
            "memset_ms": round(memset_ns / 1e6, 2),
            "gaps": gap_summary,
            "runtime_top": runtime_summary,
            "subsystems": subsystems,
            "top_kernels": top_kernels,
        }
    finally:
        conn.close()


def parse_gpu_csv(csv_path: Path) -> dict | None:
    if not csv_path.exists():
        return None
    pwrs, sm_clks, mem_clks, gutils, temps = [], [], [], [], []
    pwr_cap_hits = 0
    thermal_hits = 0
    n_rows = 0
    with open(csv_path, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header:
            return None
        for row in reader:
            if len(row) < 7:
                continue
            n_rows += 1
            try:
                pwrs.append(float(row[1].strip()))
                sm_clks.append(float(row[2].strip()))
                mem_clks.append(float(row[3].strip()))
                gutils.append(float(row[4].strip()))
                temps.append(float(row[6].strip()))
            except ValueError:
                continue
            reason = row[7].strip().lower() if len(row) > 7 else ""
            # nvidia-smi active bitmask: bit 0x4 = sw_power_cap, 0x40/0x20 = thermal
            if reason.startswith("0x"):
                try:
                    bits = int(reason, 16)
                    if bits & 0x4:
                        pwr_cap_hits += 1
                    if bits & (0x20 | 0x40):
                        thermal_hits += 1
                except ValueError:
                    pass
            elif "power" in reason:
                pwr_cap_hits += 1
    if not pwrs:
        return None
    return {
        "samples": n_rows,
        "power_med_w": round(statistics.median(pwrs), 1),
        "power_p95_w": round(percentile(pwrs, 95), 1),
        "power_max_w": round(max(pwrs), 1),
        "sm_clock_med_mhz": round(statistics.median(sm_clks), 0),
        "sm_clock_min_mhz": round(min(sm_clks), 0),
        "sm_clock_max_mhz": round(max(sm_clks), 0),
        "mem_clock_med_mhz": round(statistics.median(mem_clks), 0),
        "gpu_util_med_pct": round(statistics.median(gutils), 1),
        "temp_max_c": round(max(temps), 0),
        "sw_power_cap_pct": round(100.0 * pwr_cap_hits / max(1, n_rows), 1),
        "thermal_throttle_pct": round(100.0 * thermal_hits / max(1, n_rows), 1),
    }


def render_markdown(entries: list[dict]) -> str:
    lines: list[str] = ["# Inkling-2-Mini (`sm_120`) Nsight Systems Profiling Report", ""]

    # High-level overview table
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(
        "| Scenario | Serving Metric | Trace Wall | GPU Busy | Idle Bubbles | Graphed % | Eager ms | Power (med/p95) | SM Clock (med/min) | 280W Cap % |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ent in entries:
        sc = ent["scenario"]
        a = ent["analysis"]
        t = ent.get("telemetry")
        m = ent.get("serving_metrics") or {}
        if "prefill_tps" in m and sc.startswith("prefill"):
            s_str = f"{m.get('prompt_tokens', '?')} tok, {m['prefill_tps']:.0f} tok/s (TTFT {m['ttft_s']:.2f}s)"
        elif "agg_decode_tps" in m:
            s_str = f"{m['agg_decode_tps']:.1f} agg tok/s"
        elif "decode_tps" in m:
            s_str = f"{m['decode_tps']:.1f} tok/s (TTFT {m['ttft_s']*1000:.0f}ms)"
        else:
            s_str = "-"
        if "error" in a:
            lines.append(f"| `{sc}` | {s_str} | ERROR: {a['error']} | - | - | - | - | - | - | - |")
            continue
        p_str = f"{t['power_med_w']} / {t['power_p95_w']} W" if t else "-"
        c_str = f"{int(t['sm_clock_med_mhz'])} / {int(t['sm_clock_min_mhz'])} MHz" if t else "-"
        cap_str = f"{t['sw_power_cap_pct']}%" if t else "-"
        lines.append(
            f"| `{sc}` | {s_str} | {a['wall_ms']:.1f} ms | "
            f"**{a['gpu_busy_pct']:.1f}%** ({a['gpu_busy_ms']:.1f} ms) | "
            f"{a['gpu_idle_pct']:.1f}% ({a['gpu_idle_ms']:.1f} ms) | "
            f"{a['graph_kernel_pct']:.1f}% | {a['eager_kernel_ms']:.1f} ms | "
            f"{p_str} | {c_str} | {cap_str} |"
        )
    lines.append("")

    # Per-scenario detailed tables
    for ent in entries:
        sc = ent["scenario"]
        a = ent["analysis"]
        t = ent.get("telemetry")
        lines.append(f"---")
        lines.append(f"## Scenario: `{sc}`")
        lines.append("")
        if "error" in a:
            lines.append(f"> **Error:** {a['error']}")
            lines.append("")
            continue

        g = a["gaps"]
        lines.append(
            f"- **Timeline:** wall `{a['wall_ms']:.2f} ms`, GPU busy `{a['gpu_busy_ms']:.2f} ms` "
            f"(`{a['gpu_busy_pct']:.1f}%`), idle `{a['gpu_idle_ms']:.2f} ms` (`{a['gpu_idle_pct']:.1f}%`), "
            f"stream overlap `{a['overlap_ratio']:.2f}x`"
        )
        lines.append(
            f"- **Dispatch:** `{a['total_kernel_calls']}` kernels — "
            f"`{a['graph_kernel_calls']}` graphed (`{a['graph_kernel_ms']:.2f} ms`, `{a['graph_kernel_pct']:.1f}%`), "
            f"`{a['eager_kernel_calls']}` eager (`{a['eager_kernel_ms']:.2f} ms`, `{a['eager_kernel_pct']:.1f}%`), "
            f"`{a['cuda_graph_launches']}` `cudaGraphLaunch` calls"
            + (
                f" (median period `{a['graph_launch_median_period_ms']:.3f} ms`)"
                if a["graph_launch_median_period_ms"] is not None
                else ""
            )
        )
        lines.append(
            f"- **Idle Gaps:** `{g['gt_50us_count']}` gaps >50 µs (`{g['gt_50us_ms']:.2f} ms`), "
            f"`{g['gt_200us_count']}` >200 µs (`{g['gt_200us_ms']:.2f} ms`), "
            f"`{g['gt_1ms_count']}` >1 ms (`{g['gt_1ms_ms']:.2f} ms`), "
            f"max `{g['max_ms']:.3f} ms`, top-5 `{g['top_5_ms']}` ms"
        )
        if t:
            lines.append(
                f"- **280 W Max-Q Telemetry ({t['samples']} samples):** "
                f"power med `{t['power_med_w']} W` / p95 `{t['power_p95_w']} W` / max `{t['power_max_w']} W`, "
                f"SM clock med `{int(t['sm_clock_med_mhz'])} MHz` (min `{int(t['sm_clock_min_mhz'])}`, max `{int(t['sm_clock_max_mhz'])}`), "
                f"mem `{int(t['mem_clock_med_mhz'])} MHz`, max temp `{int(t['temp_max_c'])} °C`, "
                f"`sw_power_cap` active `{t['sw_power_cap_pct']}%` of samples"
            )
        lines.append("")

        # Subsystem rollup
        lines.append("### Subsystem Rollup")
        lines.append("")
        lines.append("| Subsystem | Calls | Total GPU ms | % GPU | % Wall | Graphed % |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for sub in a["subsystems"]:
            if sub["pct_gpu"] < 0.1 and sub["total_ms"] < 0.2:
                continue
            lines.append(
                f"| `{sub['subsystem']}` | {sub['calls']} | {sub['total_ms']:.2f} | "
                f"**{sub['pct_gpu']:.1f}%** | {sub['pct_wall']:.1f}% | {sub['pct_graphed']:.0f}% |"
            )
        lines.append("")

        # Top 20 kernels
        lines.append("### Top 20 GPU Kernels")
        lines.append("")
        lines.append("| # | Kernel | Subsystem | Calls | Total ms | Mean µs | Med µs | p95 µs | % GPU | CTAs | Thr | Reg | Dispatch |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for i, k in enumerate(a["top_kernels"][:20], 1):
            lines.append(
                f"| {i} | `{k['name']}` | {k['subsystem']} | {k['calls']} | "
                f"{k['total_ms']:.2f} | {k['mean_us']:.1f} | {k['median_us']:.1f} | {k['p95_us']:.1f} | "
                f"**{k['pct_gpu']:.1f}%** | {k['avg_ctas']:.0f} | {k['avg_threads']:.0f} | {k['regs']} | {k['dispatch']} |"
            )
        lines.append("")

        # Top CUDA runtime calls (syncs / copies)
        if a["runtime_top"]:
            lines.append("### Top CUDA Runtime API Calls (Host)")
            lines.append("")
            lines.append("| API | Calls | Total ms | Mean µs |")
            lines.append("|---|---:|---:|---:|")
            for rt in a["runtime_top"][:8]:
                lines.append(f"| `{rt['api']}` | {rt['calls']} | {rt['total_ms']:.2f} | {rt['mean_us']:.1f} |")
            lines.append("")

    # Actionable signals + ncu next-step targets
    lines.append("---")
    lines.append("## Automatic Signals & Recommended `ncu` Targets")
    lines.append("")
    for ent in entries:
        sc = ent["scenario"]
        a = ent["analysis"]
        t = ent.get("telemetry")
        if "error" in a:
            continue
        notes = []
        if a["gpu_idle_pct"] >= 12.0:
            notes.append(
                f"**Host/sync bubbles = {a['gpu_idle_pct']:.1f}% of wall time** "
                f"({a['gaps']['gt_200us_count']} gaps >200 µs totaling {a['gaps']['gt_200us_ms']:.1f} ms) — "
                f"check `profile_eager.py` and CUDA runtime syncs."
            )
        if t and t["sw_power_cap_pct"] >= 30.0:
            notes.append(
                f"**280 W power cap active {t['sw_power_cap_pct']}% of samples** "
                f"(SM clock median {int(t['sm_clock_med_mhz'])} MHz, min {int(t['sm_clock_min_mhz'])} MHz) — "
                f"prioritize byte/DRAM-traffic reductions over higher SM occupancy."
            )
        top3 = a["top_kernels"][:3]
        if top3:
            regex_union = "|".join(dict.fromkeys(k["ncu_regex"] for k in top3))
            top_desc = ", ".join(f"`{k['ncu_regex']}` ({k['pct_gpu']:.1f}%)" for k in top3)
            notes.append(f"Top 3 kernels: {top_desc} → `ncu --set full --kernel-name regex:\"{regex_union}\" --launch-skip 5 --launch-count 1 ...`")
        lines.append(f"- **`{sc}`:** " + " ".join(notes))
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="Profile directory (containing *.sqlite) or explicit .sqlite files")
    ap.add_argument("--out", help="Optional Markdown output path (default: <dir>/report.md if dir given)")
    ap.add_argument("--json-out", help="Optional JSON summary path (default: <dir>/summary.json if dir given)")
    args = ap.parse_args()

    entries: list[dict] = []
    out_md: Path | None = Path(args.out) if args.out else None
    out_json: Path | None = Path(args.json_out) if args.json_out else None

    if len(args.inputs) == 1 and Path(args.inputs[0]).is_dir():
        d = Path(args.inputs[0])
        out_md = out_md or (d / "report.md")
        out_json = out_json or (d / "summary.json")
        manifest_path = d / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            for sc_info in manifest.get("nsys_scenarios", []):
                sc = sc_info["name"]
                sq = d / f"{sc}.sqlite"
                if not sq.exists():
                    continue
                csv_name = sc_info.get("gpu_metrics_csv")
                telem = parse_gpu_csv(d / csv_name) if csv_name else None
                entries.append({
                    "scenario": sc,
                    "serving_metrics": sc_info.get("metrics"),
                    "telemetry": telem,
                    "analysis": analyze_sqlite(sq),
                })
        # Fallback: pick up any unindexed .sqlite files in the directory
        seen = {e["scenario"] for e in entries}
        for sq in sorted(d.glob("*.sqlite")):
            if sq.stem in seen:
                continue
            csv_cand = d / f"gpu_metrics_{sq.stem}.csv"
            entries.append({
                "scenario": sq.stem,
                "serving_metrics": None,
                "telemetry": parse_gpu_csv(csv_cand),
                "analysis": analyze_sqlite(sq),
            })
    else:
        for p_str in args.inputs:
            sq = Path(p_str)
            csv_cand = sq.parent / f"gpu_metrics_{sq.stem}.csv"
            entries.append({
                "scenario": sq.stem,
                "serving_metrics": None,
                "telemetry": parse_gpu_csv(csv_cand),
                "analysis": analyze_sqlite(sq),
            })

    if not entries:
        print("No .sqlite files found to analyze.", file=sys.stderr)
        sys.exit(1)

    md = render_markdown(entries)
    print(md)
    if out_md:
        out_md.write_text(md + "\n")
        print(f"\n[saved] Markdown report -> {out_md}", file=sys.stderr)
    if out_json:
        out_json.write_text(json.dumps(entries, indent=2) + "\n")
        print(f"[saved] JSON summary    -> {out_json}", file=sys.stderr)


if __name__ == "__main__":
    main()
