# Inkling-2-Mini on 1x NVIDIA RTX PRO 6000 Blackwell (`sm_120`)

An SGLang serving recipe for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) adapted for a single **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GiB GDDR7 ECC, x86_64) — combining the **DFlash2** block-diffusion drafter, **lossless 12-bit packed global KV** (`inkling_kv12s`), **prefill CUDA graphs ON**, and the SM 120-ported runtime overlay stack.

> **Upstream attribution:** Adapted from [`knapcio/Inkling-2-Mini-1x-DGX-Spark`](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark) (v2.9.4, commit `63fc11a3e52bd40433b14c8c58fda829777cbe11`, MIT License, Copyright (c) 2026 Zbigniew Majewski). Uses the [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) drafter (Apache-2.0) and `pico`'s BF16x weight coding (MIT, Andy Shu).

---

## Why This Adaptation Exists (RTX PRO 6000 `sm_120` vs DGX Spark GB10 `sm_121`)

The upstream recipe targets DGX Spark (GB10, `sm_121`, ARM64, 128 GiB unified LPDDR5X at ~273 GB/s). Moving it cleanly to an **RTX PRO 6000 Blackwell** (`sm_120`, x86_64, 96 GiB discrete GDDR7 at ~1.8 TB/s) requires four deliberate changes:

1. **Port hardcoded `sm_121a` / `(12, 1)` guards to `sm_120a` / `(12, 0)`**
   Every CUDA kernel in `overlay/` uses standard SM80/SM90/SM120 instructions (`mma.sync m16n8k16`, `cp.async`, PDL, and FlashInfer's SM120 CUTLASS NVFP4 grouped GEMM) — there are no GB10-only instructions. Only nvcc's architecture-accelerated suffix (`sm_121a` vs `sm_120a`, which is not binary-compatible across minor compute capabilities) and two runtime capability checks blocked `sm_120`.
   The exact 7-file diff is recorded in [`patches/sm120-adaptation.patch`](patches/sm120-adaptation.patch):
   - `arch="121a"` → `arch="120a"` in `inkling_pico12/build.py`, `inkling_wide/build.py`, `inkling_cert/build.py`, `inkling_attn/build.py`, and `inkling_draftbytes/w8gemv.py`
   - Relax `(12, 1)` check to `in ((12, 0), (12, 1))` in `inkling_attn/patch.py` and `inkling_kv12s/patch.py`
   - `inkling_scodes` uses FlashInfer's JIT (`supported_major_versions=[12]`) and auto-compiles for `sm_120f` without edits.

2. **Keep stock SM 120 (RTX 5090-tuned) MoE tiles**
   `INKLING_KERNELS=moe_tiles` and `INKLING_MOE2=tiles` are intentionally **disabled**. SGLang's stock SM120 NVFP4 MoE tile table (`swap_ab=True, tile_n=32, tile_k=128`) was already tuned on RTX 5090 (`sm_120`, high SM count, ~1.8 TB/s GDDR7), which closely matches RTX PRO 6000 Blackwell. Upstream's tile overrides were tuned away from RTX 5090 specifically for GB10's small SM count and 1/7th memory bandwidth.

3. **Disable GB10 bandwidth-wall verify capping and unified-memory workarounds**
   - `INKLING_VERIFY_CAP` / `DFCAP` (`df-SLDF2x.json`) is left **off** by default because its stopping price `theta` was fitted to GB10's ~240 GB/s bandwidth floor.
   - `LOAD_NOMMAP=1` (`--weight-loader-disable-mmap`, `MALLOC_MMAP_THRESHOLD_`) and `memguard.sh` are omitted because discrete-VRAM systems do not suffer from GB10's unified-memory page-cache OOM trap (weights load in ~1.2 s with mmap).

4. **Text-only mode + right-sized SWA + prefill CUDA graphs ON**
   - `--enable-multimodal` is omitted (required by `inkling_kv12s` and `inkling_prefill` `bias_layout`).
   - `--swa-full-tokens-ratio 0.025` replaces the default `0.1` (reclaiming ~4 GiB of over-allocated sliding-window KV while still keeping 26,112 SWA tokens — more than 2x what 4 concurrent requests need).
   - Prefill CUDA graphs remain **ON** (`58` buckets up to `--max-prefill-tokens 8192`, `6.59 GiB`).

---

## Verified Results on RTX PRO 6000 Blackwell Max-Q (96 GiB)

Tested live on **NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition** (`sm_120`, driver `595.99.02`, x86_64) sharing the GPU with ~24.3 GiB of co-resident models, pinned image `lmsysorg/sglang@sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de`:

| Metric | Baseline (Stock DSpark, BF16 KV, 524K) | This Recipe (DFlash2 + `kv12s` + SM120 Overlays) | Delta |
|---|---:|---:|---:|
| **Lossless Global KV Capacity** | 524,288 tokens | **1,048,576 tokens** | **+100% (2.0×)** |
| **Target SWA KV** | 52,352 tok (8.00 GiB) | 26,112 tok (4.00 GiB) | -4.00 GiB |
| **Draft KV Pool** | 2.40 GiB (scales w/ pool) | **0.22 GiB** (fixed ring) | -2.18 GiB |
| **Prefill CUDA Graphs** | ON (7.58 GiB @ 16K) | **ON (6.59 GiB @ 8K)** | -0.99 GiB |
| **Total Inkling VRAM** | 57,488 MiB | 64,946 MiB (7,936 MiB free) | +7.3 GiB for 2× KV |
| **c1 Code Decode (`T=0`, 256 tok)** | 203.5 tok/s (TTFT 49 ms) | **291.1 tok/s** (TTFT 40 ms) | **+43%** |
| **c1 Sampled Reasoning (`T=0.8`, 256 tok)** | 265.5 tok/s (TTFT 49 ms) | **460.4 tok/s** (TTFT 56 ms) | **+73%** |
| **c1 ~10K Cold Prefill** | 14,478 tok/s (TTFT 0.699 s) | **20,571 tok/s** (TTFT 0.492 s) | **+42%** |
| **c1 Decode After 10K Prefill** | 309.9 tok/s | **403.9 tok/s** | **+30%** |
| **c4 Concurrent (`T=0`, 256 tok × 4)** | 478.8 agg tok/s | **570.3 agg tok/s** (peak 658.8) | **+19%** |

- `inkling_kv12s` is **bit-identical** to BF16 (`24,864 B/token` across 8 global visits; post-benchmark side-slot watermarks: stage 3/18, overflow 0/2048, fallback 0/64).
- `inkling_phoist` passed its 144-call startup self-test; `inkling_scodes` runs with bitwise warm-up self-checks enabled.

---

## Quickstart

### 1. Download Weights (Pinned Revisions + SHA-256 Verified)

```bash
# Downloads thinkingmachines/Inkling-2-Mini (~21 GB) and incoai/Inkling-2-Mini-DFlash2 (~945 MB)
./scripts/download.sh
```

Or specify custom paths:

```bash
MODEL_DIR=/opt/models/Inkling-2-Mini DFLASH2_DIR=/opt/models/Inkling-2-Mini-DFlash2 ./scripts/download.sh
```

### 2. Launch SGLang

```bash
chmod +x scripts/launch.sh
./scripts/launch.sh
```

First startup takes ~12–18 minutes while `inkling_attn`, `inkling_scodes`, `inkling_pico12`, `inkling_wide`, `inkling_cert`, and `w8gemv` compile for `sm_120a`/`sm_120f` into `CACHE_DIR` (`~/.cache/inkling2-mini` by default). Every subsequent restart reuses the cached `.so` files.

### 3. Common Tuning Knobs

| Env Var | Default | Notes |
|---|---:|---|
| `HOST` / `PORT` | `127.0.0.1` / `30000` | Bind address and port on the host |
| `MODEL_DIR` | `~/models/Inkling-2-Mini` | Target checkpoint path |
| `DFLASH2_DIR` | `~/models/Inkling-2-Mini-DFlash2` | DFlash2 drafter path |
| `CACHE_DIR` | `~/.cache/inkling2-mini` | Persistent JIT cache for compiled `sm_120` extensions |
| `MAX_RUNNING_REQUESTS` | `4` | Set to `8` for higher concurrency (`INKLING_VATTN=1` is already armed for `bs > 4`) |
| `MAX_TOTAL_TOKENS` | `1048576` | Sized for shared-GPU use (~65 GiB). On a dedicated 96 GiB card, unset (`""`) or raise to `1800000+` |
| `MEM_FRACTION` | `0.86` | Raise to `0.88` on a dedicated card |
| `CONTEXT_LENGTH` | `524288` | Max per-request context (`inkling_kv12s` prefill scratch scales with this: ~2.03 GiB at 512K, ~1.03 GiB at 256K) |
| `SWA_RATIO` | `0.025` | 26K SWA tokens at 1M global tokens; raise to `0.035–0.04` if running 8 concurrent requests |

---

## Enabled Overlays

| Switch | Role |
|---|---|
| `INKLING_KV12S=1` (`static`) | Lossless 12-bit packed global KV (+33% capacity, 1.33× faster long-context KV reads) |
| `INKLING_ATTN=prefill_swa,prefill_global` + `INKLING_ATTN_GATE=all` | Fused relative-position bias + gated epilogue for prefill (ported to `sm_120a`) |
| `INKLING_PREFILL=qkvr_split,bias_layout,quant_once,partial_bf16` | Eliminates redundant QKVR rows, quantizes MoE activations once per token, writes BF16 directly |
| `INKLING_PFUSE=all`, `INKLING_PFUSE_HOIST=1`, `INKLING_PROLOGUE=1` | Fused prefill loop-message mixes, RMSNorm, and SWA short-conv prologues |
| `INKLING_PICO12=dense,lmhead,stack1` | Exact 12-bit weight coding for small-M BF16 GEMVs (`<= 16` rows, ported to `sm_120a`) |
| `INKLING_WIDE=dense,lmhead` (`verify`) | Weight-streaming BF16 GEMM for `17..256` rows (ported to `sm_120a`) |
| `INKLING_CERT_HEAD=1`, `INKLING_CERT_WIDE=1` | Certified 6-bit LM-head pre-screen for greedy verify steps (ported to `sm_120a`) |
| `INKLING_SCODES=1` | Lossless 5-bit NVFP4 expert scale codes via FlashInfer JIT (auto-targets `sm_120f`) |
| `INKLING_VATTN=1` | Compact split-KV verify attention above 32 rows (ready if bumping to `MAX_RUNNING_REQUESTS=8`) |
| `INKLING_DFLASH_BYTES=mx8,mx8w,hot8` | MXFP8 drafter layers + 64K FP8 hot-vocab candidate head (ported to `sm_120a`) |
| `INKLING_DFLASH_PREFIX_TAIL=2048` + `SNAPSHOTS=8` + `DEFER=1` | Prevents empty-ring acceptance drops after prefix-cache hits |
| `INKLING_DFLASH_PCOPY=12` (`MIN_CTX=8192`) | Prompt-copy n-gram drafts for long-context quoting |
| `INKLING_PROMPT_TOUCH=1` | Fixes SGLang #53149 SWA prompt-checkpoint LRU eviction in multi-turn agent loops |
| `INKLING_RSFIX=1` | Fixes FP32 rounding edge cases in sampled block verification and selector walks |

---

## Repository Layout

- `scripts/download.sh` — Pinned, SHA-256-verified downloader for `Inkling-2-Mini` and `Inkling-2-Mini-DFlash2`
- `scripts/launch.sh` — Generalized Docker launcher for 1× RTX PRO 6000 Blackwell (`sm_120`)
- `overlay/` — Full `PYTHONPATH` runtime overlay ported to `sm_120` (no SGLang image rebuild required)
- `patches/sm120-adaptation.patch` — Exact unified diff of the 7 `sm_121` → `sm_120` edits against upstream `knapcio/Inkling-2-Mini-1x-DGX-Spark`
- `LICENSE` — MIT License preserving upstream copyright

## Credits

- Upstream DGX Spark recipe and runtime overlays: [knapcio/Inkling-2-Mini-1x-DGX-Spark](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark)
- Model weights: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- DFlash2 drafter: [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)
- `pico` BF16x weight-coding kernels (MIT): Andy Shu (vendored in `overlay/inkling_pico12/third_party/pico`)
