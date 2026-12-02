#!/usr/bin/env python3
"""Matched A/B serving benchmark for Inkling-2-Mini on 1x RTX PRO 6000 (280 W).

Runs an identical prompt suite against any OpenAI-compatible SGLang endpoint:
  - c1 Code Decode (T=0, 256 tok, median of 3)
  - c1 Sampled Reasoning (T=0.8, 256 tok, median of 3)
  - c1 ~10K Cold Prefill + Post-Prefill Decode (T=0, 256 tok, median of 3)
  - c4 Concurrent Decode (T=0, 256 tok x 4)
  - Long-Context Cold Prefill + Decode (14.7K, 29.3K, 58.5K, 116.8K, 239.5K)
"""
import argparse
import concurrent.futures
import json
import statistics
import time
import urllib.request

VOCAB = [
    "amber", "basalt", "cobalt", "drift", "ember", "flint", "glacier", "harbor", "ivory", "jasper",
    "kelp", "lantern", "marble", "nebula", "obsidian", "pebble", "quartz", "ridge", "slate", "timber",
    "umber", "velvet", "willow", "xenon", "yarrow", "zephyr", "acorn", "breeze", "canyon", "delta",
    "estuary", "fjord", "granite", "heather", "inlet", "juniper", "kestrel", "lichen", "meadow", "nexus",
    "orchard", "prairie", "quiver", "ravine", "summit", "thistle", "upland", "valley", "watershed", "yonder",
]

CODE_PROMPTS = [
    "Implement a thread-safe LRU cache in Python with O(1) get and put using a doubly linked list and dict. Include docstrings and type hints.",
    "Write a complete Python implementation of an A* pathfinder on a 2D weighted grid with diagonal movement, heap tie-breaking, and unit tests.",
    "Write a clean Python async rate limiter implementing both token-bucket and sliding-window algorithms with asyncio locks and examples.",
]

REASONING_PROMPTS = [
    "Solve step by step: A train leaves station A at 8:00 AM at 72 km/h. Another train leaves station B 420 km away at 8:45 AM at 88 km/h heading toward A. At what exact time do they meet, and how far from A?",
    "Prove step by step why the sum of the first n odd positive integers equals n^2 using both mathematical induction and a geometric argument, then generalize to arithmetic progressions.",
    "A fair 6-sided die is rolled repeatedly until a 6 appears. Compute the expected number of rolls, the variance, and the probability that it takes an even number of rolls. Show all steps clearly.",
]

C4_PROMPTS = [
    "Write a Python B-tree implementation supporting insert, search, and in-order traversal with clear comments.",
    "Write a C++20 lock-free ring buffer (SPSC) using std::atomic with acquire/release memory ordering and benchmark harness.",
    "Implement a compact JSON parser in Rust from scratch supporting objects, arrays, strings with escapes, and numbers.",
    "Write a Go HTTP middleware stack implementing structured logging, panic recovery, request IDs, and graceful shutdown.",
]


def make_prose(n_words, seed):
    words = [f"{VOCAB[(i * 7 + seed * 13) % len(VOCAB)]}{(i + seed) % 97}" for i in range(n_words)]
    idx = n_words // 2
    words.insert(idx, f"Run {seed}. The secret calibration code hidden in this document is ALPHA-{seed}-9472.")
    return (
        " ".join(words)
        + f"\nQuestion: What is the exact secret calibration code mentioned for Run {seed}? Reply concisely."
    )


def run_req(url, model, prompt, max_tokens=256, temperature=0.0):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    usage = None
    content = []
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta", {})
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    if delta.get("content"):
                        content.append(delta["content"])
    t_end = time.perf_counter() - t0
    ptok = usage["prompt_tokens"]
    ctok = usage["completion_tokens"]
    dec_t = max(t_end - ttft, 1e-6)
    dec_tps = (ctok - 1) / dec_t if ctok > 1 else 0.0
    return {
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "ttft_s": ttft,
        "total_s": t_end,
        "prefill_tps": ptok / ttft,
        "decode_tps": dec_tps,
        "content": "".join(content).strip(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://100.95.249.37:30000/v1/chat/completions")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--label", required=True)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--quick-decode", action="store_true",
                    help="Skip 14.7K-239.5K long-context prompts for fast decode-knob A/B sweeps")
    ap.add_argument("--needle-240k", action="store_true",
                    help="Run a dedicated ~239.5K needle-in-a-haystack verbatim passkey check (max_tokens=384)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if not args.url.endswith("/v1/chat/completions"):
        args.url = args.url.rstrip("/") + "/v1/chat/completions"

    print(f"=== Matched Benchmark: {args.label} ===", flush=True)
    # Warmup
    run_req(args.url, args.model, f"Warmup {args.seed_offset}: print hello world in Python.", 32, 0.0)

    # 1. c1 Code Decode (T=0, 256 tok) — add unique comment header to defeat radix cache across runs
    code_runs = []
    for i, p in enumerate(CODE_PROMPTS):
        r = run_req(args.url, args.model, f"[Task {args.seed_offset + i}] {p}", 256, 0.0)
        code_runs.append(r)
        print(f"  c1 code #{i+1}: ttft={r['ttft_s']*1000:.1f}ms dec={r['decode_tps']:.1f} tok/s", flush=True)

    # 2. c1 Sampled Reasoning (T=0.8, 256 tok)
    reas_runs = []
    for i, p in enumerate(REASONING_PROMPTS):
        r = run_req(args.url, args.model, f"[Problem {args.seed_offset + i}] {p}", 256, 0.8)
        reas_runs.append(r)
        print(f"  c1 reasoning #{i+1}: ttft={r['ttft_s']*1000:.1f}ms dec={r['decode_tps']:.1f} tok/s", flush=True)

    # 3. c1 ~10K Cold Prefill + Post-Prefill Decode (256 tok)
    p10k_runs = []
    for i in range(3):
        seed = 5100 + args.seed_offset + i
        r = run_req(args.url, args.model, make_prose(3450, seed), 256, 0.0)
        p10k_runs.append(r)
        print(f"  c1 ~10K #{i+1}: ptok={r['prompt_tokens']} ttft={r['ttft_s']:.3f}s prefill={r['prefill_tps']:.1f} dec={r['decode_tps']:.1f}", flush=True)

    # 4. c4 Concurrent (T=0, 256 tok x 4)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(run_req, args.url, args.model, f"[Batch {args.seed_offset + i}] {p}", 256, 0.0)
            for i, p in enumerate(C4_PROMPTS)
        ]
        c4_runs = [f.result() for f in futs]
    c4_wall = time.perf_counter() - t0
    c4_agg = sum(r["completion_tokens"] for r in c4_runs) / c4_wall
    print(f"  c4 concurrent: wall={c4_wall:.3f}s agg={c4_agg:.1f} tok/s", flush=True)

    # 5. Long-context cold prefill + decode (14.7K -> 239.5K)
    longctx = []
    if not args.quick_decode:
        for idx, w in enumerate([5000, 10000, 20000, 40000, 82000], 1):
            seed = 6100 + args.seed_offset + idx
            r = run_req(args.url, args.model, make_prose(w, seed), 64, 0.0)
            longctx.append(r)
            print(f"  longctx {r['prompt_tokens']:7d} tok: ttft={r['ttft_s']:6.3f}s prefill={r['prefill_tps']:8.1f} dec={r['decode_tps']:6.1f}", flush=True)

    needle_240k = None
    if args.needle_240k:
        seed = 9003 + args.seed_offset
        expected = f"ALPHA-{seed}-9472"
        r = run_req(args.url, args.model, make_prose(81500, seed), 384, 0.0)
        ok = expected in r["content"]
        needle_240k = {
            "prompt_tokens": r["prompt_tokens"],
            "expected": expected,
            "pass": ok,
            "ttft_s": r["ttft_s"],
            "prefill_tps": r["prefill_tps"],
            "decode_tps": r["decode_tps"],
            "content": r["content"][:240],
        }
        print(f"  needle 240K ({r['prompt_tokens']} tok): {'PASS' if ok else 'FAIL'} expected={expected} "
              f"ttft={r['ttft_s']:.3f}s dec={r['decode_tps']:.1f} content={r['content'][:120]!r}", flush=True)

    summary = {
        "label": args.label,
        "c1_code_med_tps": statistics.median(r["decode_tps"] for r in code_runs),
        "c1_code_max_tps": max(r["decode_tps"] for r in code_runs),
        "c1_code_med_ttft_ms": statistics.median(r["ttft_s"] * 1000 for r in code_runs),
        "c1_reas_med_tps": statistics.median(r["decode_tps"] for r in reas_runs),
        "c1_reas_max_tps": max(r["decode_tps"] for r in reas_runs),
        "c1_reas_med_ttft_ms": statistics.median(r["ttft_s"] * 1000 for r in reas_runs),
        "c1_10k_med_prefill_tps": statistics.median(r["prefill_tps"] for r in p10k_runs),
        "c1_10k_med_ttft_s": statistics.median(r["ttft_s"] for r in p10k_runs),
        "c1_10k_med_decode_tps": statistics.median(r["decode_tps"] for r in p10k_runs),
        "c4_agg_tps": c4_agg,
        "c4_wall_s": c4_wall,
        "longctx": [
            {
                "prompt_tokens": r["prompt_tokens"],
                "ttft_s": r["ttft_s"],
                "prefill_tps": r["prefill_tps"],
                "decode_tps": r["decode_tps"],
            }
            for r in longctx
        ],
        **({"needle_240k": needle_240k} if needle_240k is not None else {}),
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
