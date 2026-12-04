#!/usr/bin/env python3
"""Matched A/B serving benchmark for Inkling-2-Mini on 1x RTX PRO 6000 (280 W).

Runs an identical prompt suite against any OpenAI-compatible SGLang endpoint:
  - c1 Code Decode (T=0, 256 tok, median of 3)
  - c1 Sampled Reasoning (T=0.8, 256 tok, median of 3)
  - c1 Open-Ended Prose (T=0.7, 512 tok, median of 3)
  - c1 Sustained 1024-Token Decode (T=0.7 prose + T=0 code)
  - c1 ~10K Cold Prefill + Post-Prefill Decode (T=0, 256 tok, median of 3)
  - c4 & c8 Concurrent Decode (T=0, 256 tok x 4 and x 8)
  - Warm ~32K Prefix-Cache Multi-Turn (c1 sequential x3 + c4 concurrent, exercises inkling_dftail)
  - ~16K Code Edit / Refactor (T=0, 512 tok, exercises INKLING_DFLASH_PCOPY=12)
  - Long-Context Cold Prefill + Decode (14.7K, 29.3K, 58.5K, 116.8K, 239.5K) + optional 240K needle

Captures SSE inter-token chunk latency (p50/p95 ITL), OpenAI cached_tokens, and DFlash2
mean accepted tokens/step (accept_len) & step latency from SGLang /metrics when available.
"""
import argparse
import concurrent.futures
import json
import re
import statistics
import time
import urllib.parse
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

PROSE_PROMPTS = [
    "Write a thorough, engaging essay explaining how ocean currents regulate global climate patterns, why the Atlantic Meridional Overturning Circulation matters, and how paleoclimate records reveal past shifts.",
    "Describe the historical evolution of maritime navigation from Polynesian wayfinding and dead reckoning to John Harrison's marine chronometer and modern satellite positioning, focusing on the human and economic stakes.",
    "Write an evocative short story set in a coastal lighthouse town during an unusually quiet autumn storm, exploring the relationship between a retired cartographer and a young acoustic engineer.",
]

SUSTAINED_PROSE_PROMPT = (
    "Write an in-depth, well-structured long-form essay examining how modern cities balance historic preservation, "
    "transit density, energy resilience, and affordable housing. Cover concrete architectural, fiscal, and social "
    "trade-offs across at least four distinct eras of urban planning."
)

SUSTAINED_CODE_PROMPT = (
    "Write a complete, production-quality Python implementation of an in-memory time-series database supporting "
    "append-only Gorilla-style delta compression, tag-based inverted indexing, range aggregation queries "
    "(avg, min, max, p95), downsampling retention policies, and a thorough unit test suite."
)

C4_PROMPTS = [
    "Write a Python B-tree implementation supporting insert, search, and in-order traversal with clear comments.",
    "Write a C++20 lock-free ring buffer (SPSC) using std::atomic with acquire/release memory ordering and benchmark harness.",
    "Implement a compact JSON parser in Rust from scratch supporting objects, arrays, strings with escapes, and numbers.",
    "Write a Go HTTP middleware stack implementing structured logging, panic recovery, request IDs, and graceful shutdown.",
]

C8_EXTRA_PROMPTS = [
    "Implement a write-ahead log (WAL) with CRC32 framing, torn-write recovery, and log compaction in Python.",
    "Write a minimal TypeScript fine-grained reactive signals library supporting signals, computed memos, effects, and batching.",
    "Implement a fast UTF-8 validator and codepoint counter in C11 with explicit state transitions and edge-case tests.",
    "Write a clean Python implementation of Raft log replication RPCs (AppendEntries, conflict backtracking, and commit index advancement).",
]


def make_prose(n_words, seed):
    words = [f"{VOCAB[(i * 7 + seed * 13) % len(VOCAB)]}{(i + seed) % 97}" for i in range(n_words)]
    idx = n_words // 2
    words.insert(idx, f"Run {seed}. The secret calibration code hidden in this document is ALPHA-{seed}-9472.")
    return (
        " ".join(words)
        + f"\nQuestion: What is the exact secret calibration code mentioned for Run {seed}? Reply concisely."
    )


def make_codebase(n_modules, seed):
    """Build a realistic multi-module Python codebase (~245 tok/module) for warm-prefix & pcopy edit tests."""
    chunks = [
        f"# Distributed Telemetry & Pipeline Repository (build_seed={seed})\n"
        "# Contains service registry, retry policies, circuit breakers, and worker modules.\n\n"
    ]
    for i in range(n_modules):
        a = VOCAB[(i * 3 + seed) % len(VOCAB)]
        b = VOCAB[(i * 5 + seed + 7) % len(VOCAB)]
        cap = 128 + (i * 37 + seed) % 896
        timeout = 50 + (i * 19 + seed) % 450
        chunks.append(
            f"class ServiceNode_{i:04d}:\n"
            f'    """Handles {a}-{b} telemetry stage {i:04d} with bounded queue and backoff."""\n'
            f"    REGION = '{a}-{b}'\n"
            f"    MAX_INFLIGHT = {cap}\n"
            f"    TIMEOUT_MS = {timeout}\n\n"
            f"    def __init__(self, endpoint: str, retries: int = 3) -> None:\n"
            f"        self.endpoint = endpoint\n"
            f"        self.retries = retries\n"
            f"        self.completed = 0\n"
            f"        self.dropped = 0\n\n"
            f"    def dispatch_{a}_{i:04d}(self, payload: dict, priority: int = 1) -> dict:\n"
            f"        if len(payload) > self.MAX_INFLIGHT:\n"
            f"            self.dropped += 1\n"
            f"            return {{'ok': False, 'reason': 'capacity', 'node': {i}}}\n"
            f"        self.completed += 1\n"
            f"        return {{'ok': True, 'region': self.REGION, 'timeout_ms': self.TIMEOUT_MS, 'priority': priority}}\n\n"
        )
    return "".join(chunks)


def metrics_base_url(chat_url):
    p = urllib.parse.urlsplit(chat_url)
    return f"{p.scheme}://{p.netloc}"


def read_metrics(base_url):
    """Scrape cumulative speculative verify calls & accept length gauge from SGLang /metrics."""
    try:
        req = urllib.request.Request(f"{base_url}/metrics")
        with urllib.request.urlopen(req, timeout=5) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return None
    out = {}
    for key, pat in (
        ("verify_calls", r'^sglang:spec_verify_calls_total\{[^}]*\}\s+([0-9eE.+\-]+)'),
        ("gen_tokens", r'^sglang:generation_tokens_total\{[^}]*\}\s+([0-9eE.+\-]+)'),
        ("accept_len_gauge", r'^sglang:spec_accept_length\{[^}]*\}\s+([0-9eE.+\-]+)'),
    ):
        matches = re.findall(pat, text, flags=re.MULTILINE)
        if matches:
            out[key] = sum(float(x) for x in matches) if key != "accept_len_gauge" else float(matches[0])
    return out or None


def percentile(vals, pct):
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return s[idx]


def run_req(url, model, prompt, max_tokens=256, temperature=0.0, messages=None, base_url=None):
    msgs = messages if messages is not None else [{"role": "user", "content": prompt}]
    body = json.dumps({
        "model": model,
        "messages": msgs,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    m0 = read_metrics(base_url) if base_url else None
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    last_tok_t = None
    chunk_gaps_ms = []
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
                    now = time.perf_counter()
                    if ttft is None:
                        ttft = now - t0
                    elif last_tok_t is not None:
                        chunk_gaps_ms.append((now - last_tok_t) * 1000.0)
                    last_tok_t = now
                    if delta.get("content"):
                        content.append(delta["content"])
    t_end = time.perf_counter() - t0
    m1 = read_metrics(base_url) if base_url else None
    ptok = usage["prompt_tokens"]
    ctok = usage["completion_tokens"]
    cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    dec_t = max(t_end - (ttft or t_end), 1e-6)
    dec_tps = (ctok - 1) / dec_t if ctok > 1 else 0.0

    verify_calls = None
    accept_len = None
    step_ms = None
    if m0 and m1 and "verify_calls" in m0 and "verify_calls" in m1:
        dv = m1["verify_calls"] - m0["verify_calls"]
        if dv > 0:
            verify_calls = int(round(dv))
            accept_len = ctok / dv
            step_ms = (dec_t * 1000.0) / dv

    return {
        "prompt_tokens": ptok,
        "cached_tokens": int(cached_tokens),
        "completion_tokens": ctok,
        "ttft_s": ttft or t_end,
        "total_s": t_end,
        "prefill_tps": ptok / (ttft or t_end),
        "decode_tps": dec_tps,
        "itl_p50_ms": percentile(chunk_gaps_ms, 50),
        "itl_p95_ms": percentile(chunk_gaps_ms, 95),
        "verify_calls": verify_calls,
        "accept_len": accept_len,
        "step_ms": step_ms,
        "content": "".join(content).strip(),
    }


def fmt_spec(r):
    parts = []
    if r.get("accept_len") is not None:
        parts.append(f"acc={r['accept_len']:.2f}")
    if r.get("step_ms") is not None:
        parts.append(f"step={r['step_ms']:.2f}ms")
    if r.get("itl_p95_ms") is not None:
        parts.append(f"itl_p95={r['itl_p95_ms']:.2f}ms")
    return (" " + " ".join(parts)) if parts else ""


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
    ap.add_argument("--skip-c8", action="store_true",
                    help="Skip c8 concurrent benchmark (e.g. on 32 GiB GPUs with MAX_RUNNING_REQUESTS=4)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if not args.url.endswith("/v1/chat/completions"):
        args.url = args.url.rstrip("/") + "/v1/chat/completions"
    base_url = metrics_base_url(args.url)

    print(f"=== Matched Benchmark: {args.label} ===", flush=True)
    # Warmup
    run_req(args.url, args.model, f"Warmup {args.seed_offset}: print hello world in Python.", 32, 0.0)

    # 1. c1 Code Decode (T=0, 256 tok) — add unique comment header to defeat radix cache across runs
    code_runs = []
    for i, p in enumerate(CODE_PROMPTS):
        r = run_req(args.url, args.model, f"[Task {args.seed_offset + i}] {p}", 256, 0.0, base_url=base_url)
        code_runs.append(r)
        print(f"  c1 code #{i+1}: ttft={r['ttft_s']*1000:.1f}ms dec={r['decode_tps']:.1f} tok/s{fmt_spec(r)}", flush=True)

    # 2. c1 Sampled Reasoning (T=0.8, 256 tok)
    reas_runs = []
    for i, p in enumerate(REASONING_PROMPTS):
        r = run_req(args.url, args.model, f"[Problem {args.seed_offset + i}] {p}", 256, 0.8, base_url=base_url)
        reas_runs.append(r)
        print(f"  c1 reasoning #{i+1}: ttft={r['ttft_s']*1000:.1f}ms dec={r['decode_tps']:.1f} tok/s{fmt_spec(r)}", flush=True)

    # 3. c1 Open-Ended Prose (T=0.7, 512 tok) — realistic lower-bound DFlash2 acceptance on natural prose
    prose_runs = []
    for i, p in enumerate(PROSE_PROMPTS):
        r = run_req(args.url, args.model, f"[Essay {args.seed_offset + i}] {p}", 512, 0.7, base_url=base_url)
        prose_runs.append(r)
        print(f"  c1 prose #{i+1} (512t): ttft={r['ttft_s']*1000:.1f}ms dec={r['decode_tps']:.1f} tok/s{fmt_spec(r)}", flush=True)

    # 4. c1 Sustained 1024-Token Decode (steady-state 280W thermal & post-thinking pacing)
    sustained_prose = run_req(
        args.url, args.model, f"[LongEssay {args.seed_offset}] {SUSTAINED_PROSE_PROMPT}", 1024, 0.7, base_url=base_url
    )
    print(f"  c1 sustained prose (1024t): ctok={sustained_prose['completion_tokens']} ttft={sustained_prose['ttft_s']*1000:.1f}ms "
          f"dec={sustained_prose['decode_tps']:.1f} tok/s{fmt_spec(sustained_prose)}", flush=True)
    sustained_code = run_req(
        args.url, args.model, f"[LongCode {args.seed_offset}] {SUSTAINED_CODE_PROMPT}", 1024, 0.0, base_url=base_url
    )
    print(f"  c1 sustained code  (1024t): ctok={sustained_code['completion_tokens']} ttft={sustained_code['ttft_s']*1000:.1f}ms "
          f"dec={sustained_code['decode_tps']:.1f} tok/s{fmt_spec(sustained_code)}", flush=True)

    # 5. c1 ~10K Cold Prefill + Post-Prefill Decode (256 tok)
    p10k_runs = []
    for i in range(3):
        seed = 5100 + args.seed_offset + i
        r = run_req(args.url, args.model, make_prose(3450, seed), 256, 0.0, base_url=base_url)
        p10k_runs.append(r)
        print(f"  c1 ~10K #{i+1}: ptok={r['prompt_tokens']} ttft={r['ttft_s']:.3f}s prefill={r['prefill_tps']:.1f} "
              f"dec={r['decode_tps']:.1f}{fmt_spec(r)}", flush=True)

    # 6. c4 Concurrent (T=0, 256 tok x 4)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(run_req, args.url, args.model, f"[Batch4 {args.seed_offset + i}] {p}", 256, 0.0)
            for i, p in enumerate(C4_PROMPTS)
        ]
        c4_runs = [f.result() for f in futs]
    c4_wall = time.perf_counter() - t0
    c4_agg = sum(r["completion_tokens"] for r in c4_runs) / c4_wall
    c4_per_med = statistics.median(r["decode_tps"] for r in c4_runs)
    c4_ttft_med = statistics.median(r["ttft_s"] * 1000 for r in c4_runs)
    print(f"  c4 concurrent: wall={c4_wall:.3f}s agg={c4_agg:.1f} tok/s per_req_med={c4_per_med:.1f} tok/s "
          f"ttft_med={c4_ttft_med:.1f}ms", flush=True)

    # 7. c8 Concurrent (T=0, 256 tok x 8) — exercises MAX_RUNNING_REQUESTS=8, VATTN & inkernel bias
    c8_summary = None
    if not args.skip_c8:
        c8_prompts = C4_PROMPTS + C8_EXTRA_PROMPTS
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [
                ex.submit(run_req, args.url, args.model, f"[Batch8 {args.seed_offset + i}] {p}", 256, 0.0)
                for i, p in enumerate(c8_prompts)
            ]
            c8_runs = [f.result() for f in futs]
        c8_wall = time.perf_counter() - t0
        c8_agg = sum(r["completion_tokens"] for r in c8_runs) / c8_wall
        c8_per_med = statistics.median(r["decode_tps"] for r in c8_runs)
        c8_ttft_med = statistics.median(r["ttft_s"] * 1000 for r in c8_runs)
        c8_itl_p95 = statistics.median(r["itl_p95_ms"] for r in c8_runs if r["itl_p95_ms"] is not None)
        c8_summary = {
            "agg_tps": c8_agg,
            "per_req_med_tps": c8_per_med,
            "wall_s": c8_wall,
            "med_ttft_ms": c8_ttft_med,
            "med_itl_p95_ms": c8_itl_p95,
        }
        print(f"  c8 concurrent: wall={c8_wall:.3f}s agg={c8_agg:.1f} tok/s per_req_med={c8_per_med:.1f} tok/s "
              f"ttft_med={c8_ttft_med:.1f}ms itl_p95={c8_itl_p95:.2f}ms", flush=True)

    # 8. Warm ~32K Prefix-Cache Multi-Turn (c1 sequential x3 + c4 concurrent, exercises inkling_dftail)
    repo_32k = make_codebase(130, seed=7100 + args.seed_offset)
    prime = run_req(
        args.url, args.model, None, 32, 0.0,
        messages=[
            {"role": "system", "content": repo_32k},
            {"role": "user", "content": "Acknowledge you have read the repository in one sentence."},
        ],
        base_url=base_url,
    )
    print(f"  warm32k prime (cold): ptok={prime['prompt_tokens']} ttft={prime['ttft_s']:.3f}s "
          f"prefill={prime['prefill_tps']:.1f} tok/s", flush=True)
    warm_c1_questions = [
        "Explain how ServiceNode_0020 and ServiceNode_0095 differ in MAX_INFLIGHT, TIMEOUT_MS, and REGION, and propose a shared base class.",
        "Write a unit test suite using pytest that exercises capacity drops and priority routing on ServiceNode_0055 and ServiceNode_0115.",
        "Refactor ServiceNode_0075 to add exponential backoff jitter and structured metrics counters without breaking dispatch signature.",
    ]
    warm_c1_runs = []
    for i, q in enumerate(warm_c1_questions):
        r = run_req(
            args.url, args.model, None, 256, 0.0,
            messages=[{"role": "system", "content": repo_32k}, {"role": "user", "content": q}],
            base_url=base_url,
        )
        warm_c1_runs.append(r)
        print(f"  warm32k c1 #{i+1}: ptok={r['prompt_tokens']} cached={r['cached_tokens']} "
              f"ttft={r['ttft_s']*1000:.1f}ms dec={r['decode_tps']:.1f} tok/s{fmt_spec(r)}", flush=True)

    warm_c4_questions = [
        "Write a health-check wrapper for ServiceNode_0010 and ServiceNode_0011.",
        "Add circuit-breaker state transitions to ServiceNode_0045.",
        "Implement async batching over ServiceNode_0080 with a semaphore.",
        "Write a Prometheus metrics exporter for ServiceNode_0110.",
    ]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(
                run_req, args.url, args.model, None, 256, 0.0,
                [{"role": "system", "content": repo_32k}, {"role": "user", "content": q}],
            )
            for q in warm_c4_questions
        ]
        warm_c4_runs = [f.result() for f in futs]
    warm_c4_wall = time.perf_counter() - t0
    warm_c4_agg = sum(r["completion_tokens"] for r in warm_c4_runs) / warm_c4_wall
    warm_c4_per_med = statistics.median(r["decode_tps"] for r in warm_c4_runs)
    warm_c4_ttft_med = statistics.median(r["ttft_s"] * 1000 for r in warm_c4_runs)
    warm_c4_cached_min = min(r["cached_tokens"] for r in warm_c4_runs)
    print(f"  warm32k c4 concurrent: wall={warm_c4_wall:.3f}s agg={warm_c4_agg:.1f} tok/s "
          f"per_req_med={warm_c4_per_med:.1f} tok/s ttft_med={warm_c4_ttft_med:.1f}ms cached>={warm_c4_cached_min}",
          flush=True)

    # 9. ~16K Long-Context Code Edit / Quoting (512 tok, T=0, exercises INKLING_DFLASH_PCOPY=12)
    repo_16k = make_codebase(65, seed=8200 + args.seed_offset)
    edit_prompt = (
        repo_16k
        + "\nTask: Output the complete updated Python code for ServiceNode_0020, ServiceNode_0021, and ServiceNode_0022 "
          "verbatim with their existing REGION, MAX_INFLIGHT, TIMEOUT_MS, __init__, and dispatch methods preserved, "
          "adding a `reset_stats(self) -> None` method and a `latency_budget_ms` parameter to each class. Output code only."
    )
    code_edit = run_req(args.url, args.model, edit_prompt, 512, 0.0, base_url=base_url)
    print(f"  c1 ~16K code edit (pcopy, 512t): ptok={code_edit['prompt_tokens']} ttft={code_edit['ttft_s']:.3f}s "
          f"prefill={code_edit['prefill_tps']:.1f} dec={code_edit['decode_tps']:.1f} tok/s{fmt_spec(code_edit)}",
          flush=True)

    # 10. Long-context cold prefill + decode (14.7K -> 239.5K)
    longctx = []
    if not args.quick_decode:
        for idx, w in enumerate([5000, 10000, 20000, 40000, 82000], 1):
            seed = 6100 + args.seed_offset + idx
            r = run_req(args.url, args.model, make_prose(w, seed), 64, 0.0, base_url=base_url)
            longctx.append(r)
            print(f"  longctx {r['prompt_tokens']:7d} tok: ttft={r['ttft_s']:6.3f}s prefill={r['prefill_tps']:8.1f} "
                  f"dec={r['decode_tps']:6.1f}{fmt_spec(r)}", flush=True)

    needle_240k = None
    if args.needle_240k:
        seed = 9003 + args.seed_offset
        expected = f"ALPHA-{seed}-9472"
        r = run_req(args.url, args.model, make_prose(81500, seed), 384, 0.0, base_url=base_url)
        ok = expected in r["content"]
        needle_240k = {
            "prompt_tokens": r["prompt_tokens"],
            "expected": expected,
            "pass": ok,
            "ttft_s": r["ttft_s"],
            "prefill_tps": r["prefill_tps"],
            "decode_tps": r["decode_tps"],
            "accept_len": r["accept_len"],
            "content": r["content"][:240],
        }
        print(f"  needle 240K ({r['prompt_tokens']} tok): {'PASS' if ok else 'FAIL'} expected={expected} "
              f"ttft={r['ttft_s']:.3f}s dec={r['decode_tps']:.1f}{fmt_spec(r)} content={r['content'][:120]!r}",
              flush=True)

    def med_opt(runs, key):
        vals = [r[key] for r in runs if r.get(key) is not None]
        return statistics.median(vals) if vals else None

    summary = {
        "label": args.label,
        "c1_code_med_tps": statistics.median(r["decode_tps"] for r in code_runs),
        "c1_code_max_tps": max(r["decode_tps"] for r in code_runs),
        "c1_code_med_ttft_ms": statistics.median(r["ttft_s"] * 1000 for r in code_runs),
        "c1_code_med_accept_len": med_opt(code_runs, "accept_len"),
        "c1_code_med_step_ms": med_opt(code_runs, "step_ms"),
        "c1_reas_med_tps": statistics.median(r["decode_tps"] for r in reas_runs),
        "c1_reas_max_tps": max(r["decode_tps"] for r in reas_runs),
        "c1_reas_med_ttft_ms": statistics.median(r["ttft_s"] * 1000 for r in reas_runs),
        "c1_reas_med_accept_len": med_opt(reas_runs, "accept_len"),
        "c1_reas_med_step_ms": med_opt(reas_runs, "step_ms"),
        "c1_prose_med_tps": statistics.median(r["decode_tps"] for r in prose_runs),
        "c1_prose_max_tps": max(r["decode_tps"] for r in prose_runs),
        "c1_prose_med_ttft_ms": statistics.median(r["ttft_s"] * 1000 for r in prose_runs),
        "c1_prose_med_accept_len": med_opt(prose_runs, "accept_len"),
        "c1_prose_med_step_ms": med_opt(prose_runs, "step_ms"),
        "c1_prose_med_itl_p95_ms": med_opt(prose_runs, "itl_p95_ms"),
        "c1_sustained_1024": {
            "prose": {
                "completion_tokens": sustained_prose["completion_tokens"],
                "ttft_ms": sustained_prose["ttft_s"] * 1000,
                "decode_tps": sustained_prose["decode_tps"],
                "accept_len": sustained_prose["accept_len"],
                "step_ms": sustained_prose["step_ms"],
                "itl_p50_ms": sustained_prose["itl_p50_ms"],
                "itl_p95_ms": sustained_prose["itl_p95_ms"],
            },
            "code": {
                "completion_tokens": sustained_code["completion_tokens"],
                "ttft_ms": sustained_code["ttft_s"] * 1000,
                "decode_tps": sustained_code["decode_tps"],
                "accept_len": sustained_code["accept_len"],
                "step_ms": sustained_code["step_ms"],
                "itl_p50_ms": sustained_code["itl_p50_ms"],
                "itl_p95_ms": sustained_code["itl_p95_ms"],
            },
        },
        "c1_10k_med_prefill_tps": statistics.median(r["prefill_tps"] for r in p10k_runs),
        "c1_10k_med_ttft_s": statistics.median(r["ttft_s"] for r in p10k_runs),
        "c1_10k_med_decode_tps": statistics.median(r["decode_tps"] for r in p10k_runs),
        "c1_10k_med_accept_len": med_opt(p10k_runs, "accept_len"),
        "c4_agg_tps": c4_agg,
        "c4_per_req_med_tps": c4_per_med,
        "c4_wall_s": c4_wall,
        "c4_med_ttft_ms": c4_ttft_med,
        **({"c8": c8_summary} if c8_summary is not None else {}),
        "warm_32k_prefix": {
            "prompt_tokens": prime["prompt_tokens"],
            "cold_prime_ttft_s": prime["ttft_s"],
            "cold_prime_prefill_tps": prime["prefill_tps"],
            "c1_cached_tokens_min": min(r["cached_tokens"] for r in warm_c1_runs),
            "c1_med_ttft_ms": statistics.median(r["ttft_s"] * 1000 for r in warm_c1_runs),
            "c1_med_decode_tps": statistics.median(r["decode_tps"] for r in warm_c1_runs),
            "c1_med_accept_len": med_opt(warm_c1_runs, "accept_len"),
            "c4_cached_tokens_min": warm_c4_cached_min,
            "c4_med_ttft_ms": warm_c4_ttft_med,
            "c4_agg_tps": warm_c4_agg,
            "c4_per_req_med_tps": warm_c4_per_med,
            "c4_wall_s": warm_c4_wall,
        },
        "code_edit_16k_pcopy": {
            "prompt_tokens": code_edit["prompt_tokens"],
            "completion_tokens": code_edit["completion_tokens"],
            "ttft_s": code_edit["ttft_s"],
            "prefill_tps": code_edit["prefill_tps"],
            "decode_tps": code_edit["decode_tps"],
            "accept_len": code_edit["accept_len"],
            "step_ms": code_edit["step_ms"],
            "itl_p95_ms": code_edit["itl_p95_ms"],
        },
        "longctx": [
            {
                "prompt_tokens": r["prompt_tokens"],
                "ttft_s": r["ttft_s"],
                "prefill_tps": r["prefill_tps"],
                "decode_tps": r["decode_tps"],
                "accept_len": r["accept_len"],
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
