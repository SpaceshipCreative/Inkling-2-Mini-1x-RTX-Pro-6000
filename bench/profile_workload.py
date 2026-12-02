#!/usr/bin/env python3
"""Steady-state workload driver for Nsight Systems (nsys) + SGLang profiling.

Drives targeted decode and cold-prefill scenarios against an SGLang server
launched under `nsys profile --capture-range=cudaProfilerApi --capture-range-end=repeat`,
triggering `/start_profile` (`activities: ["CUDA_PROFILER"]`) per scenario while
logging 250 ms `nvidia-smi` power/clock/throttle telemetry.

Optionally captures one short PyTorch Kineto trace (`activities: ["CPU", "GPU"]`)
so `overlay/tools/profile_eager.py` can attribute any eager (non-graphed) decode
kernels back to Python stacks.
"""
import argparse
import concurrent.futures
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

VOCAB = [
    "amber", "basalt", "cobalt", "drift", "ember", "flint", "glacier", "harbor", "ivory", "jasper",
    "kelp", "lantern", "marble", "nebula", "obsidian", "pebble", "quartz", "ridge", "slate", "timber",
    "umber", "velvet", "willow", "xenon", "yarrow", "zephyr", "acorn", "breeze", "canyon", "delta",
    "estuary", "fjord", "granite", "heather", "inlet", "juniper", "kestrel", "lichen", "meadow", "nexus",
    "orchard", "prairie", "quiver", "ravine", "summit", "thistle", "upland", "valley", "watershed", "yonder",
]

CODE_PROMPT = (
    "Implement a thread-safe LRU cache in Python with O(1) get and put using a doubly linked list "
    "and dict. Include docstrings, type hints, TTL expiration support, and thorough unit tests."
)

C4_PROMPTS = [
    "Write a Python B-tree implementation supporting insert, search, deletion, and in-order traversal with clear comments.",
    "Write a C++20 lock-free ring buffer (SPSC) using std::atomic with acquire/release memory ordering and benchmark harness.",
    "Implement a compact JSON parser in Rust from scratch supporting objects, arrays, strings with escapes, and numbers.",
    "Write a Go HTTP middleware stack implementing structured logging, panic recovery, request IDs, and graceful shutdown.",
]


def make_prose(n_words: int, seed: int) -> str:
    words = [f"{VOCAB[(i * 7 + seed * 13) % len(VOCAB)]}{(i + seed) % 97}" for i in range(n_words)]
    idx = n_words // 2
    words.insert(idx, f"Run {seed}. The secret calibration code hidden in this document is ALPHA-{seed}-9472.")
    return (
        " ".join(words)
        + f"\nQuestion: What is the exact secret calibration code mentioned for Run {seed}? Reply concisely."
    )


def http_json(
    url: str,
    payload: dict | None = None,
    timeout: float = 60.0,
    bearer: str | None = None,
) -> tuple[int, str]:
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    if bearer:
        headers["Authorization"] = f"Bearer {bearer}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")
    except Exception as e:
        return 0, str(e)


def wait_ready(base_url: str, timeout_s: int) -> None:
    t0 = time.monotonic()
    last_err = ""
    while time.monotonic() - t0 < timeout_s:
        code, body = http_json(f"{base_url}/v1/models", payload=None, timeout=5.0)
        if code == 200:
            print(f"[ready] {base_url} healthy after {time.monotonic() - t0:.1f}s", flush=True)
            return
        last_err = f"code={code} {body[:120]}"
        time.sleep(2.0)
    raise RuntimeError(f"Server at {base_url} not ready after {timeout_s}s ({last_err})")


def run_chat(base_url: str, model: str, prompt: str, max_tokens: int = 256, temperature: float = 0.0) -> dict:
    url = f"{base_url}/v1/chat/completions"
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
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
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
                if delta.get("content") or delta.get("reasoning_content"):
                    if ttft is None:
                        ttft = time.perf_counter() - t0
    t_end = time.perf_counter() - t0
    ptok = (usage or {}).get("prompt_tokens", 0)
    ctok = (usage or {}).get("completion_tokens", 0)
    if ttft is None:
        ttft = t_end
    dec_t = max(t_end - ttft, 1e-6)
    dec_tps = (ctok - 1) / dec_t if ctok > 1 else 0.0
    return {
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "ttft_s": round(ttft, 4),
        "total_s": round(t_end, 4),
        "prefill_tps": round(ptok / max(ttft, 1e-6), 1),
        "decode_tps": round(dec_tps, 1),
    }


def start_gpu_telemetry(csv_path: Path, gpu_index: int = 0) -> subprocess.Popen | None:
    query = (
        "timestamp,power.draw,clocks.current.sm,clocks.current.memory,"
        "utilization.gpu,utilization.memory,temperature.gpu,clocks_event_reasons.active"
    )
    cmd = [
        "nvidia-smi",
        f"--id={gpu_index}",
        f"--query-gpu={query}",
        "--format=csv,nounits",
        "--loop-ms=250",
    ]
    try:
        fh = open(csv_path, "w")
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.DEVNULL)
        proc._fh = fh  # type: ignore[attr-defined]
        return proc
    except FileNotFoundError:
        return None


def stop_gpu_telemetry(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=3)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    fh = getattr(proc, "_fh", None)
    if fh is not None:
        fh.close()


def trigger_start_profile(base_url: str, payload: dict, admin_key: str | None = None) -> tuple[int, str]:
    code, body = http_json(f"{base_url}/start_profile", payload=payload, timeout=30.0, bearer=admin_key)
    if code != 200:
        print(f"  [warn] /start_profile returned {code}: {body[:200]}", flush=True)
    return code, body


def trigger_stop_profile(base_url: str, admin_key: str | None = None) -> tuple[int, str]:
    return http_json(f"{base_url}/stop_profile", payload={}, timeout=60.0, bearer=admin_key)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--admin-api-key", default=os.environ.get("ADMIN_API_KEY", ""), help="Bearer token for /start_profile")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--scenarios",
        default="c1_decode,c4_decode,prefill_15k,prefill_117k",
        help="Comma-separated ordered list of nsys capture scenarios",
    )
    ap.add_argument("--decode-steps", type=int, default=20, help="num_steps for decode nsys captures")
    ap.add_argument("--decode-start-step", type=int, default=3, help="start_step to skip prefill on decode captures")
    ap.add_argument("--run-torch-eager", action="store_true", help="Also capture a short CPU+GPU PyTorch trace")
    ap.add_argument("--gpu-index", type=int, default=0)
    ap.add_argument("--ready-timeout", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=int(time.time()) % 100000)
    args = ap.parse_args()

    base_url = args.base_url.rstrip("/")
    admin_key = args.admin_api_key or None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]

    wait_ready(base_url, args.ready_timeout)

    print("[warmup] Running short decode + small prefill warmup...", flush=True)
    w1 = run_chat(base_url, args.model, f"[Warmup {args.seed}] Print hello world in Python.", max_tokens=32)
    w2 = run_chat(base_url, args.model, make_prose(1400, args.seed + 1), max_tokens=16)
    print(
        f"[warmup] done: short dec={w1['decode_tps']} tok/s, ~4K prefill={w2['prefill_tps']} tok/s",
        flush=True,
    )

    manifest = {
        "base_url": base_url,
        "model": args.model,
        "seed": args.seed,
        "nsys_scenarios": [],
        "torch_eager": None,
    }

    for idx, sc in enumerate(scenarios):
        print(f"\n[scenario {idx + 1}/{len(scenarios)}] {sc}", flush=True)
        csv_path = out_dir / f"gpu_metrics_{sc}.csv"
        telem = start_gpu_telemetry(csv_path, gpu_index=args.gpu_index)
        t_wall0 = time.perf_counter()

        try:
            if sc == "c1_decode":
                trigger_start_profile(base_url, {
                    "activities": ["CUDA_PROFILER"],
                    "start_step": args.decode_start_step,
                    "num_steps": args.decode_steps,
                }, admin_key=admin_key)
                res = run_chat(
                    base_url,
                    args.model,
                    f"[Profile {args.seed}-c1] {CODE_PROMPT}",
                    max_tokens=384,
                    temperature=0.0,
                )
                # Ensure range is closed even if generation finished early
                trigger_stop_profile(base_url, admin_key=admin_key)
                metrics = res
                print(
                    f"  c1_decode: ptok={res['prompt_tokens']} ctok={res['completion_tokens']} "
                    f"ttft={res['ttft_s']*1000:.1f}ms dec={res['decode_tps']:.1f} tok/s",
                    flush=True,
                )

            elif sc == "c4_decode":
                trigger_start_profile(base_url, {
                    "activities": ["CUDA_PROFILER"],
                    "start_step": args.decode_start_step,
                    "num_steps": args.decode_steps,
                }, admin_key=admin_key)
                t0 = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    futs = [
                        ex.submit(
                            run_chat,
                            base_url,
                            args.model,
                            f"[Profile {args.seed}-c4-{i}] {p}",
                            384,
                            0.0,
                        )
                        for i, p in enumerate(C4_PROMPTS)
                    ]
                    runs = [f.result() for f in futs]
                wall = time.perf_counter() - t0
                trigger_stop_profile(base_url, admin_key=admin_key)
                agg = sum(r["completion_tokens"] for r in runs) / max(wall, 1e-6)
                metrics = {
                    "wall_s": round(wall, 4),
                    "agg_decode_tps": round(agg, 1),
                    "total_completion_tokens": sum(r["completion_tokens"] for r in runs),
                    "per_request": runs,
                }
                print(f"  c4_decode: wall={wall:.3f}s agg={agg:.1f} tok/s", flush=True)

            elif sc == "prefill_15k":
                trigger_start_profile(base_url, {"activities": ["CUDA_PROFILER"]}, admin_key=admin_key)
                res = run_chat(
                    base_url,
                    args.model,
                    make_prose(5000, args.seed + 101),
                    max_tokens=16,
                    temperature=0.0,
                )
                trigger_stop_profile(base_url, admin_key=admin_key)
                metrics = res
                print(
                    f"  prefill_15k: ptok={res['prompt_tokens']} ttft={res['ttft_s']:.3f}s "
                    f"prefill={res['prefill_tps']:.1f} tok/s dec={res['decode_tps']:.1f}",
                    flush=True,
                )

            elif sc == "prefill_117k":
                trigger_start_profile(base_url, {"activities": ["CUDA_PROFILER"]}, admin_key=admin_key)
                res = run_chat(
                    base_url,
                    args.model,
                    make_prose(40000, args.seed + 202),
                    max_tokens=16,
                    temperature=0.0,
                )
                trigger_stop_profile(base_url, admin_key=admin_key)
                metrics = res
                print(
                    f"  prefill_117k: ptok={res['prompt_tokens']} ttft={res['ttft_s']:.3f}s "
                    f"prefill={res['prefill_tps']:.1f} tok/s dec={res['decode_tps']:.1f}",
                    flush=True,
                )

            elif sc == "prefill_240k":
                trigger_start_profile(base_url, {"activities": ["CUDA_PROFILER"]}, admin_key=admin_key)
                res = run_chat(
                    base_url,
                    args.model,
                    make_prose(82000, args.seed + 303),
                    max_tokens=16,
                    temperature=0.0,
                )
                trigger_stop_profile(base_url, admin_key=admin_key)
                metrics = res
                print(
                    f"  prefill_240k: ptok={res['prompt_tokens']} ttft={res['ttft_s']:.3f}s "
                    f"prefill={res['prefill_tps']:.1f} tok/s dec={res['decode_tps']:.1f}",
                    flush=True,
                )

            else:
                raise ValueError(f"Unknown scenario: {sc}")
        finally:
            stop_gpu_telemetry(telem)

        manifest["nsys_scenarios"].append({
            "index": idx,
            "name": sc,
            "wall_s": round(time.perf_counter() - t_wall0, 4),
            "gpu_metrics_csv": csv_path.name if csv_path.exists() else None,
            "metrics": metrics,
        })
        # Brief pause so CUDA profiler stop settles cleanly before next scenario
        time.sleep(1.5)

    if args.run_torch_eager:
        print("\n[torch_eager] Capturing 10-step CPU+GPU PyTorch trace for eager-kernel attribution...", flush=True)
        (out_dir / "torch").mkdir(parents=True, exist_ok=True)
        code, body = trigger_start_profile(base_url, {
            "output_dir": "/profiles/torch",
            "start_step": 2,
            "num_steps": 10,
            "activities": ["CPU", "GPU"],
        }, admin_key=admin_key)
        res = run_chat(
            base_url,
            args.model,
            f"[TorchEager {args.seed}] {CODE_PROMPT}",
            max_tokens=256,
            temperature=0.0,
        )
        # Allow SGLang background trace writer to flush gzip JSON
        time.sleep(3.0)
        manifest["torch_eager"] = {"start_status": code, "metrics": res}
        print(
            f"  torch_eager: ctok={res['completion_tokens']} dec={res['decode_tps']:.1f} tok/s",
            flush=True,
        )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\n[done] Wrote manifest -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
