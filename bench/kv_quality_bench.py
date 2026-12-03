#!/usr/bin/env python3
"""Deterministic KV-Cache Quality & Fidelity Benchmark for Inkling-2-Mini.

Measures KV-cache quality across 5 orthogonal axes against a pure BF16 reference:
  1. Tail-Window Perplexity (PPL) & per-token logprob drift at 4K, 16K, and 64K
     (scores the final 512 tokens attending over the full preceding KV cache).
  2. Greedy Generation Agreement (T=0, 256 tok) on coding & math prompts
     (exact token match %, first divergence index, mean |delta logprob| vs ref).
  3. Multi-Depth & Multi-Needle Verbatim Passkey Retrieval (NIAH):
     16K (10%/50%/90%), 64K (10%/50%/90%), 128K 3-needle, and 238K deep needle.
  4. Long-Context Multi-Fact Arithmetic & Code-Symbol Retrieval (64K).
  5. Multi-Turn Prefix-Cache Reuse (32K shared prefix across 3 follow-up turns).

Usage:
  # 1. Capture BF16 reference baseline
  python3 bench/kv_quality_bench.py --url http://100.95.249.37:30000 --label bf16_ref --out /tmp/kv_bf16_ref.json

  # 2. Evaluate candidate KV mode and compare directly against BF16 reference
  python3 bench/kv_quality_bench.py --url http://100.95.249.37:30000 --label kv8m --compare /tmp/kv_bf16_ref.json --out /tmp/kv_kv8m.json
"""

import argparse
import json
import math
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

GREEDY_PROMPTS = [
    (
        "code_lru",
        "Implement a thread-safe LRU cache in Python with O(1) get and put using a doubly linked list and dict. Keep it concise.",
    ),
    (
        "code_astar",
        "Write a concise Python implementation of A* pathfinding on a 2D grid with 4-way movement and Manhattan heuristic.",
    ),
    (
        "math_trains",
        "Solve step by step: Train A leaves at 8:00 AM at 72 km/h. Train B leaves 420 km away at 8:45 AM at 88 km/h heading toward Train A. At what exact time do they meet, and how far from A's start?",
    ),
    (
        "math_die",
        "A fair 6-sided die is rolled until a 6 appears. Compute the exact expected number of rolls and the exact probability that the number of rolls is even. Show concise steps.",
    ),
]


def http_json(url, payload, timeout=600):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode())
    return data, time.perf_counter() - t0


def make_code_doc(n_modules, seed):
    """Generate deterministic structured Python modules + tail summary referencing early symbols."""
    blocks = [f"# Deterministic Technical Corpus (seed={seed})\n"]
    facts = []
    for i in range(n_modules):
        const_val = ((i * 73 + seed * 19) % 8999) + 1000
        w0 = VOCAB[(i * 5 + seed) % len(VOCAB)]
        w1 = VOCAB[(i * 11 + seed * 3) % len(VOCAB)]
        fn_name = f"compute_{w0}_{w1}_{i:04d}"
        if i in (3, n_modules // 4, n_modules // 2, (3 * n_modules) // 4, max(0, n_modules - 4)):
            facts.append((i, fn_name, const_val))
        blocks.append(
            f"class Module_{i:04d}:\n"
            f"    TAG = '{w0}-{w1}-{i:04d}'\n"
            f"    LIMIT = {const_val}\n"
            f"    def {fn_name}(self, x: int, scale: int = {(i % 7) + 2}) -> int:\n"
            f"        \"\"\"Return bounded telemetry score for sector {w0}/{w1} #{i}.\"\"\"\n"
            f"        acc = (x * scale + self.LIMIT) ^ {(i * 31) % 251}\n"
            f"        return acc % (self.LIMIT + 17)\n\n"
        )
    # Tail section references early definitions so tail logprobs depend on long-range KV retrieval
    tail_lines = ["# Cross-Module Audit Summary\n"]
    for idx, fn_name, const_val in facts:
        tail_lines.append(
            f"# Verified Module_{idx:04d}: method {fn_name} enforces LIMIT={const_val} "
            f"and returns (x * scale + {const_val}) ^ {(idx * 31) % 251} mod {const_val + 17}.\n"
        )
    tail_lines.append(
        "def run_audit_suite():\n"
        "    results = {}\n"
    )
    for idx, fn_name, const_val in facts:
        tail_lines.append(
            f"    m_{idx} = Module_{idx:04d}()\n"
            f"    assert m_{idx}.LIMIT == {const_val}\n"
            f"    results['{fn_name}'] = m_{idx}.{fn_name}(42)\n"
        )
    tail_lines.append("    return results\n")
    return "".join(blocks) + "".join(tail_lines), facts


def make_haystack(n_words, needles, seed):
    """Build deterministic prose haystack with one or more (depth_frac, text) needles."""
    words = [f"{VOCAB[(i * 7 + seed * 13) % len(VOCAB)]}{(i + seed) % 97}" for i in range(n_words)]
    for depth, needle_text in sorted(needles, key=lambda x: x[0], reverse=True):
        idx = max(1, min(len(words) - 1, int(len(words) * depth)))
        words.insert(idx, needle_text)
    return " ".join(words)


def eval_tail_ppl(base_url, text, tail_tokens=512):
    """Score exact teacher-forced logprobs over the last `tail_tokens` tokens of `text`."""
    # First probe token count with max_new_tokens=1, logprob_start_len=0 is avoided for huge texts;
    # instead use a negative-free 2-step or direct /tokenize call.
    tok_resp, _ = http_json(f"{base_url}/tokenize", {"prompt": text})
    total_toks = tok_resp.get("count") or len(tok_resp.get("tokens", []))
    start_len = max(1, total_toks - tail_tokens)
    resp, dt = http_json(
        f"{base_url}/generate",
        {
            "text": text,
            "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
            "return_logprob": True,
            "logprob_start_len": start_len,
        },
    )
    mi = resp.get("meta_info", {})
    raw_lps = mi.get("input_token_logprobs", [])
    lps = [float(x[0]) for x in raw_lps if x and x[0] is not None]
    tids = [int(x[1]) for x in raw_lps if x and x[0] is not None]
    mean_nll = -sum(lps) / max(1, len(lps))
    ppl = math.exp(min(mean_nll, 50.0))
    return {
        "prompt_tokens": mi.get("prompt_tokens", total_toks),
        "scored_tokens": len(lps),
        "mean_nll": mean_nll,
        "ppl": ppl,
        "latency_s": dt,
        "token_ids": tids,
        "logprobs": lps,
    }


def eval_chat_greedy(base_url, model, prompt, max_tokens=256, return_logprobs=False):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if return_logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 5
    resp, dt = http_json(f"{base_url}/v1/chat/completions", payload)
    ch = resp["choices"][0]
    msg = ch["message"]
    usage = resp.get("usage", {})
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    lp_items = (ch.get("logprobs") or {}).get("content") or []
    tokens = [x.get("token", "") for x in lp_items]
    lps = [float(x.get("logprob", 0.0)) for x in lp_items]
    ptok = usage.get("prompt_tokens", 0)
    ctok = usage.get("completion_tokens", 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return {
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "cached_tokens": cached,
        "latency_s": dt,
        "content": content,
        "reasoning": reasoning,
        "full_text": (reasoning + "\n" + content).strip(),
        "tokens": tokens,
        "logprobs": lps,
    }


def compare_against_ref(cur, ref):
    print("\n" + "=" * 78)
    print(f"QUALITY COMPARISON: {cur['label']}  vs  BF16 REF ({ref['label']})")
    print("=" * 78)

    # 1. Tail PPL & exact token-level logprob drift
    print("\n[1] Tail-Window Perplexity (512-tok tail attending over full KV prefix):")
    ppl_deltas = []
    for k in cur["ppl"]:
        c, r = cur["ppl"][k], ref["ppl"].get(k)
        if not r:
            continue
        dppl = c["ppl"] - r["ppl"]
        rel_ppl = (dppl / r["ppl"]) * 100.0 if r["ppl"] else 0.0
        n = min(len(c["logprobs"]), len(r["logprobs"]))
        diffs = [abs(c["logprobs"][i] - r["logprobs"][i]) for i in range(n)]
        mae = sum(diffs) / max(1, n)
        p99 = sorted(diffs)[int(0.99 * (n - 1))] if n else 0.0
        mx = max(diffs) if diffs else 0.0
        ppl_deltas.append((k, r["ppl"], c["ppl"], rel_ppl, mae, p99, mx))
        print(
            f"  {k:6s} ({c['prompt_tokens']:6d} tok): "
            f"PPL {r['ppl']:.4f} -> {c['ppl']:.4f} ({rel_ppl:+.3f}%) | "
            f"|dLP| mean={mae:.5f} p99={p99:.4f} max={mx:.4f}"
        )

    # 2. Greedy token agreement
    print("\n[2] Greedy Generation Token Agreement (T=0, 256 tok):")
    matches = []
    for k in cur["greedy"]:
        c, r = cur["greedy"][k], ref["greedy"].get(k)
        if not r:
            continue
        ct, rt = c["tokens"], r["tokens"]
        n = min(len(ct), len(rt))
        eq = sum(1 for i in range(n) if ct[i] == rt[i])
        first_diff = next((i for i in range(n) if ct[i] != rt[i]), n)
        pct = 100.0 * eq / max(1, n)
        matches.append(pct)
        print(f"  {k:12s}: exact_match={eq}/{n} ({pct:5.1f}%) first_diff_tok={first_diff}")

    # 3. NIAH
    c_pass = sum(1 for x in cur["niah"] if x["pass"])
    r_pass = sum(1 for x in ref["niah"] if x["pass"])
    print(f"\n[3] Multi-Depth / Multi-Needle NIAH: {c_pass}/{len(cur['niah'])} PASS (ref: {r_pass}/{len(ref['niah'])})")
    for x in cur["niah"]:
        if not x["pass"]:
            print(f"  [FAIL] {x['name']} ({x['prompt_tokens']} tok): expected={x['expected']} got={x['content'][:100]!r}")

    # 4. Long-ctx reasoning
    cr_pass = sum(1 for x in cur["reasoning"] if x["pass"])
    rr_pass = sum(1 for x in ref["reasoning"] if x["pass"])
    print(f"[4] 64K Multi-Fact & Code Reasoning: {cr_pass}/{len(cur['reasoning'])} PASS (ref: {rr_pass}/{len(ref['reasoning'])})")

    # 5. Multi-turn prefix cache
    cm_pass = sum(1 for x in cur["multiturn"] if x["pass"])
    rm_pass = sum(1 for x in ref["multiturn"] if x["pass"])
    hits = [x["cached_tokens"] for x in cur["multiturn"][1:]]
    print(f"[5] 32K Multi-Turn Prefix Cache: {cm_pass}/{len(cur['multiturn'])} PASS (ref: {rm_pass}/{len(ref['multiturn'])}) | cached_tokens={hits}")
    print("=" * 78)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://100.95.249.37:30000")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--label", required=True)
    ap.add_argument("--compare", default="", help="Path to BF16 baseline JSON for diff report")
    ap.add_argument("--skip-238k", action="store_true", help="Skip 238K needle (for <=128K KV pools)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base = args.url.rstrip("/")
    if base.endswith("/v1/chat/completions"):
        base = base[: -len("/v1/chat/completions")]

    print(f"=== KV Cache Quality Benchmark: {args.label} ({base}) ===", flush=True)
    out = {"label": args.label, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    # 1. Tail-window PPL at 4K, 16K, 64K
    print("\n--- [1/5] Tail-Window Perplexity (512-tok tail) ---", flush=True)
    out["ppl"] = {}
    for name, n_mod, seed in [("4K", 55, 101), ("16K", 220, 202), ("64K", 880, 303)]:
        doc, _ = make_code_doc(n_mod, seed)
        res = eval_tail_ppl(base, doc, tail_tokens=512)
        out["ppl"][name] = res
        print(
            f"  PPL {name:4s} ({res['prompt_tokens']:6d} tok, scored={res['scored_tokens']}): "
            f"ppl={res['ppl']:.4f} nll={res['mean_nll']:.5f} ({res['latency_s']:.2f}s)",
            flush=True,
        )

    # 2. Greedy Generation Agreement
    print("\n--- [2/5] Greedy Generation (T=0, 256 tok, logprobs) ---", flush=True)
    out["greedy"] = {}
    for name, prompt in GREEDY_PROMPTS:
        res = eval_chat_greedy(base, args.model, prompt, max_tokens=256, return_logprobs=True)
        out["greedy"][name] = {
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "latency_s": res["latency_s"],
            "tokens": res["tokens"],
            "logprobs": res["logprobs"],
            "content_preview": res["content"][:200],
        }
        print(
            f"  greedy {name:12s}: gen={res['completion_tokens']:3d} tok "
            f"({res['latency_s']:.2f}s) mean_lp={statistics.mean(res['logprobs']) if res['logprobs'] else 0:.4f}",
            flush=True,
        )

    # 3. Multi-Depth & Multi-Needle NIAH
    print("\n--- [3/5] Multi-Depth & Multi-Needle NIAH ---", flush=True)
    niah_cases = [
        ("16K_d10", 5200, [(0.10, "CALIBRATION-KEY-A: ZETA-1610-4821.")], ["ZETA-1610-4821"], 401),
        ("16K_d50", 5200, [(0.50, "CALIBRATION-KEY-B: ZETA-1650-7392.")], ["ZETA-1650-7392"], 402),
        ("16K_d90", 5200, [(0.90, "CALIBRATION-KEY-C: ZETA-1690-2914.")], ["ZETA-1690-2914"], 403),
        ("64K_d10", 21500, [(0.10, "CALIBRATION-KEY-D: OMEGA-6410-5508.")], ["OMEGA-6410-5508"], 404),
        ("64K_d50", 21500, [(0.50, "CALIBRATION-KEY-E: OMEGA-6450-8173.")], ["OMEGA-6450-8173"], 405),
        ("64K_d90", 21500, [(0.90, "CALIBRATION-KEY-F: OMEGA-6490-6049.")], ["OMEGA-6490-6049"], 406),
        (
            "128K_3needle",
            43000,
            [
                (0.15, "VAULT-ALPHA code is SIGMA-1281-3319."),
                (0.50, "VAULT-BETA code is SIGMA-1282-6742."),
                (0.85, "VAULT-GAMMA code is SIGMA-1283-9185."),
            ],
            ["SIGMA-1281-3319", "SIGMA-1282-6742", "SIGMA-1283-9185"],
            407,
        ),
    ]
    if not args.skip_238k:
        niah_cases.append(
            ("238K_d50", 81500, [(0.50, "FINAL-PASSKEY: ALPHA-2380-9472.")], ["ALPHA-2380-9472"], 408)
        )

    out["niah"] = []
    for name, n_words, needles, expected_list, seed in niah_cases:
        hay = make_haystack(n_words, needles, seed)
        if len(expected_list) == 1:
            q = "\nQuestion: What is the exact calibration/passkey code hidden in the document above? Reply with ONLY the code."
        else:
            q = "\nQuestion: List the exact VAULT-ALPHA, VAULT-BETA, and VAULT-GAMMA codes hidden in the document above. Reply concisely with all three codes."
        res = eval_chat_greedy(base, args.model, hay + q, max_tokens=768)
        ok = all(exp in res["full_text"] for exp in expected_list)
        rec = {
            "name": name,
            "prompt_tokens": res["prompt_tokens"],
            "expected": expected_list,
            "pass": ok,
            "latency_s": res["latency_s"],
            "content": res["content"][:200],
        }
        out["niah"].append(rec)
        print(
            f"  NIAH {name:12s} ({res['prompt_tokens']:6d} tok): {'PASS' if ok else 'FAIL'} "
            f"({res['latency_s']:.2f}s) -> {res['content'][:80]!r}",
            flush=True,
        )

    # 4. 64K Multi-Fact Arithmetic & Code-Symbol Retrieval
    print("\n--- [4/5] 64K Multi-Fact Arithmetic & Code Retrieval ---", flush=True)
    out["reasoning"] = []
    # 4a. 5 scattered numbers -> sum = 137 + 284 + 91 + 415 + 73 = 1000
    arith_needles = [
        (0.12, "LEDGER-ENTRY-1: 137 units."),
        (0.31, "LEDGER-ENTRY-2: 284 units."),
        (0.52, "LEDGER-ENTRY-3: 91 units."),
        (0.71, "LEDGER-ENTRY-4: 415 units."),
        (0.89, "LEDGER-ENTRY-5: 73 units."),
    ]
    hay_a = make_haystack(21500, arith_needles, 501)
    q_a = "\nQuestion: Find all five LEDGER-ENTRY values (1 through 5) in the document above, compute their exact sum, and state the final integer sum clearly."
    ra = eval_chat_greedy(base, args.model, hay_a + q_a, max_tokens=1024)
    ok_a = "1000" in ra["full_text"] or "1,000" in ra["full_text"]
    out["reasoning"].append({"name": "64K_5fact_sum", "prompt_tokens": ra["prompt_tokens"], "expected": "1000", "pass": ok_a, "content": ra["content"][:200]})
    print(f"  64K_5fact_sum ({ra['prompt_tokens']:6d} tok): {'PASS' if ok_a else 'FAIL'} -> {ra['content'][:90]!r}", flush=True)

    # 4b. 64K multi-module codebase symbol retrieval
    code_doc, facts = make_code_doc(880, 502)
    target_idx, target_fn, target_val = facts[1]  # ~25% depth
    q_b = f"\nQuestion: In the codebase above, what is the exact integer value of Module_{target_idx:04d}.LIMIT and its method name? Reply concisely."
    rb = eval_chat_greedy(base, args.model, code_doc + q_b, max_tokens=384)
    ok_b = (str(target_val) in rb["full_text"]) and (target_fn in rb["full_text"])
    out["reasoning"].append({"name": "64K_code_symbol", "prompt_tokens": rb["prompt_tokens"], "expected": f"{target_fn}={target_val}", "pass": ok_b, "content": rb["content"][:200]})
    print(f"  64K_code_symbol ({rb['prompt_tokens']:6d} tok): {'PASS' if ok_b else 'FAIL'} -> {rb['content'][:90]!r}", flush=True)

    # 5. 32K Multi-Turn Prefix-Cache Reuse
    print("\n--- [5/5] 32K Multi-Turn Prefix-Cache Reuse ---", flush=True)
    mt_needles = [
        (0.20, "PROJECT-CODENAME: HYPERION-77."),
        (0.55, "BUDGET-CAP-USD: 482500."),
        (0.85, "LAUNCH-WINDOW: OCTOBER-19."),
    ]
    mt_base = make_haystack(10800, mt_needles, 601)
    mt_turns = [
        ("turn1_codename", "\nQuestion 1: What is the exact PROJECT-CODENAME?", "HYPERION-77"),
        ("turn2_budget", "\nQuestion 2: What is the exact BUDGET-CAP-USD number?", "482500"),
        ("turn3_launch", "\nQuestion 3: What is the exact LAUNCH-WINDOW?", "OCTOBER-19"),
    ]
    out["multiturn"] = []
    for tname, tq, texp in mt_turns:
        rt = eval_chat_greedy(base, args.model, mt_base + tq, max_tokens=256)
        ok_t = texp in rt["full_text"] or texp.replace("482500", "482,500") in rt["full_text"]
        out["multiturn"].append({
            "name": tname,
            "prompt_tokens": rt["prompt_tokens"],
            "cached_tokens": rt["cached_tokens"],
            "latency_s": rt["latency_s"],
            "expected": texp,
            "pass": ok_t,
            "content": rt["content"][:120],
        })
        print(
            f"  {tname:15s} (ptok={rt['prompt_tokens']:5d} cached={rt['cached_tokens']:5d}): "
            f"{'PASS' if ok_t else 'FAIL'} ({rt['latency_s']:.2f}s) -> {rt['content'][:60]!r}",
            flush=True,
        )

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {args.out}", flush=True)

    if args.compare:
        with open(args.compare) as f:
            ref = json.load(f)
        compare_against_ref(out, ref)


if __name__ == "__main__":
    main()
