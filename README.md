# Inkling-2-Mini on 1x NVIDIA RTX PRO 6000 Blackwell (`sm_120`)

An SGLang serving recipe for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) adapted and kernel-tuned for a single **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 188 SMs, 128 MiB L2, 96 GiB GDDR7 ECC, x86_64) — combining the **DFlash2** block-diffusion drafter, **lossless 12-bit packed global KV** (`inkling_kv12s`), **188-SM wave-aligned prefill CUDA graphs**, and SM 120-native MXFP8/NVFP4 runtime overlays.

> **Upstream attribution:** Adapted from [`knapcio/Inkling-2-Mini-1x-DGX-Spark`](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark) (v2.9.8, commit `426bc928`, MIT License, Copyright (c) 2026 Zbigniew Majewski). Uses the [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) drafter (Apache-2.0) and `pico`'s BF16x weight coding (MIT, Andy Shu).

---

## Why This Adaptation Exists (RTX PRO 6000 `sm_120` vs DGX Spark GB10 `sm_121`)

The upstream recipe targets DGX Spark (GB10, `sm_121`, ARM64, 128 GiB unified LPDDR5X at ~273 GB/s). Moving and tuning it for **RTX PRO 6000 Blackwell** (`sm_120`, 188 SMs, 128 MiB L2, x86_64, 96 GiB discrete GDDR7 at ~1.8 TB/s) involves five targeted changes:

1. **Port hardcoded `sm_121a` / `(12, 1)` guards to `sm_120a` / `(12, 0)`**
   All upstream CUDA kernels use standard SM80/SM90/SM120 instructions (`mma.sync`, `cp.async`, PDL, FlashInfer CUTLASS SM120 NVFP4 grouped GEMM). Only nvcc's architecture-accelerated suffix (`sm_121a` vs `sm_120a`) and two runtime capability checks blocked `sm_120` (recorded in [`patches/sm120-adaptation.patch`](patches/sm120-adaptation.patch)).

2. **SM 120-native prefill kernels & CUTLASS fusions**
   - **`inkling_attn` (`sm_120a`)**: Scale-folded `log2e` softmax, warp-wide skip on `o *= alpha`, software-pipelined `ldsm_x4`, static `w8/w4` dispatch (`INKLING_ATTN_W8_FROM=1`), and native SM120 `mxf8f6f4` block-scaled PV (`INKLING_ATTN_MXFP8_PV=1`) while keeping `QK^T`, relative bias, and FP32 `lse`/sinks 100% exact BF16/FP32.
   - **`inkling_mx8dense` (`b12x`)**: Native SM120 MXFP8 block-scaled dense GEMMs for large-M `qkvr` and `o_proj` prefill projections, pre-packed at model load time before CUDA graph capture.
   - **`inkling_moefuse` (`sm_120`)**: SM120-tuned `fast_swiglu_quant_1152` (160 threads/CTA, vectorized `uint4` loads, reciprocal caps, ~1.36 TB/s GDDR7) plus a custom zero-SMEM CUTLASS 3.x SM120 epilogue (`FusedW2CombineEpilogue`) firing hardware `red.relaxed.gpu.global.add.noftz.bf16x2` directly into `[tokens, 2304]` BF16 for prefill (`T >= 1024`), eliminating the 292 MiB `down` buffer and `routed_partial` combine kernel.
   - **`inkling_moe2` + `inkling_scodes`**: SM120-swept NVFP4 MoE tile table paired with `INKLING_SCODES_MAX_TOKENS=768` so 5-bit scale decompression stays on bandwidth-bound decode without penalizing compute-bound prefill.

3. **188-SM wave-aligned prefill chunking & `pfuse`/`phoist` tuning**
   - `MAX_PREFILL_TOKENS=7936` (`62 × 128`) aligns global attention (1,488 CTAs = 7.91 waves), `pfuse loop_mix` (744 CTAs = 3.96 waves), QKVR, and MoE to RTX PRO 6000's 188 SMs instead of spilling a tiny straggler wave at `8192`.
   - `INKLING_PFUSE_MLP_BM1=16` aligns 1-control MLP mix to 188 SMs; `INKLING_PFUSE_STAGES1=2` stays within SM120's 101 KB shared-memory budget for 6-source hoisted layers.

4. **Disable GB10 bandwidth-wall verify capping and unified-memory workarounds**
   - `INKLING_VERIFY_CAP` / `DFCAP` is left off (its stopping price was fitted to GB10's ~240 GB/s floor).
   - `LOAD_NOMMAP=1` and `memguard.sh` are omitted on discrete VRAM.

5. **Opt-in multimodal on `kv12s` + right-sized SWA + prefill CUDA graphs ON**
   - `MM=0` (default) runs text-only; `MM=1` enables SGLang `--enable-multimodal --mm-io-worker-num 1` directly on top of `inkling_kv12s` (no BF16 gather) with `inkling_mm` per-request and in-flight vision-token bounds (`16384`).
   - `--swa-full-tokens-ratio 0.025` reclaims ~4 GiB of over-allocated SWA KV while keeping 26,112 SWA tokens.
   - Prefill CUDA graphs stay **ON** (57 wave-aligned buckets up to `7936`, 6.86 GiB).
   - `KV12S_SETTLE=shared` (v2.9.5) builds packed-KV verify settle page candidates once across all 8 global visits (77 fewer CUDA launches per decode step, bit-identical).

---

## Verified Matched A/B Results on RTX PRO 6000 Blackwell Max-Q (96 GiB, 280 W)

Tested live back-to-back on **NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition** (`sm_120`, **280 W** power cap, driver `620.73.04`, x86_64) using the identical prompt suite ([`bench/ab_compare.py`](bench/ab_compare.py)) and pinned SGLang image `lmsysorg/sglang@sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de`:
- **Original Baseline**: unmodified stock `lmsysorg/sglang:inkling-2-mini` with `--speculative-algorithm DSPARK`, BF16 KV (`524,288` tokens), **zero overlays and zero kernel modifications** (`OVERLAY_LOG_HITS=0`).
- **This Recipe**: DFlash2 + `inkling_kv12s` (`1,048,576` tokens, `KV12S_SETTLE=shared`) + SM 120 overlays (`inkling_attn` MXFP8-PV, `inkling_mx8dense`, `inkling_moefuse`, `inkling_moe2`, `inkling_scodes`, `inkling_pfuse`/`phoist`, `inkling_pico12`/`wide`/`cert`, `inkling_dfbytes`).

### Serving & Decode Benchmarks (Matched Prompts, 280 W)

| Metric | Original Baseline (Unmodified Stock DSpark, BF16 KV, 524K) | This Recipe (DFlash2 + `kv12s` + SM120 Overlays, 1M KV) | Delta |
|---|---:|---:|---:|
| **Lossless Global KV Capacity** | 524,288 tokens | **1,048,576 tokens** | **+100% (2.0×)** |
| **Target SWA KV** | 52,352 tok (8.00 GiB) | **26,112 tok (4.00 GiB)** | **-4.00 GiB** |
| **Draft KV Pool** | 2.40 GiB (scales w/ pool) | **0.22 GiB** (fixed ring) | **-2.18 GiB** |
| **Prefill CUDA Graphs** | ON (7.31 GiB @ 8K) | **ON (6.86 GiB @ 7936)** | **-0.45 GiB** |
| **Total Inkling VRAM** | 57,356 MiB | **66,896 MiB** (18.4 GiB GPU free) | +9.5 GiB for 2× KV |
| **c1 Code Decode (`T=0`, 256 tok)** | 236.9 tok/s med / 263.1 peak (TTFT 43 ms) | **365.5 tok/s** med / **381.3** peak (TTFT 44 ms) | **+54.3% (1.54×)** |
| **c1 Sampled Reasoning (`T=0.8`, 256 tok)** | 318.0 tok/s med / 324.0 peak (TTFT 52 ms) | **390.2 tok/s** med / **444.7** peak (TTFT 45 ms) | **+22.7% (+37.3% peak)** |
| **c1 ~10K Cold Prefill** | 14,111 tok/s (TTFT 0.718 s) | **21,605 tok/s** (TTFT **0.469 s**) | **+53.1% (1.53×)** |
| **c1 Decode After 10K Prefill (256 tok)** | 249.8 tok/s | **303.9 tok/s** | **+21.7%** |
| **c4 Concurrent (`T=0`, 256 tok × 4)** | 556.9 agg tok/s (1.839 s) | **739.7 agg tok/s** (**1.384 s**) | **+32.8% (1.33×)** |

### Long-Context Cold Prefill (Matched Unique-Prose Prompts, 280 W)

| Prompt Length | Original Baseline (Stock DSpark, BF16 KV) | This Recipe (v2.9.8 + SM120 Overlays) | Speedup |
|---:|---:|---:|---:|
| **14,660 tok** | 1.041 s (14,084 tok/s) | **0.677 s (21,669 tok/s)** | **+53.9% (1.54×)** |
| **29,259 tok** | 2.201 s (13,294 tok/s) | **1.392 s (21,026 tok/s)** | **+58.2% (1.58×)** |
| **58,459 tok** | 4.921 s (11,880 tok/s) | **3.132 s (18,667 tok/s)** | **+57.1% (1.57×)** |
| **116,859 tok** | 12.121 s (9,641 tok/s) | **7.773 s (15,034 tok/s)** | **+55.9% (1.56×, -4.35 s)** |
| **239,499 tok** | 35.985 s (6,656 tok/s) | **22.743 s (10,531 tok/s)** | **+58.2% (1.58×, -13.24 s)** |

- `inkling_kv12s` is **bit-identical** to BF16 (`24,864 B/token` across 8 global visits; post-benchmark watermarks: stage 4/18, overflow 0/2048, fallback 0/64).
- Needle-in-a-haystack retrieval verified PASS at 14.7K, 117K (10% & 50% depth), and 240K (50% depth).
- `inkling_phoist` passes its 144-call startup self-test; `inkling_scodes` runs with bitwise warm-up self-checks enabled.
- GPU returns cleanly to `P8` idle (~17–20 W, 172–180 MHz SM / 405 MHz mem) within ~25 s after load; sustained load stays within the 280 W Max-Q cap.
- **Note on baseline vs non-speculative decode:** The original baseline already runs SGLang's bundled `DSPARK` 8-token speculative drafter (vs ~85–100 tok/s raw autoregressive decode), so decode gains above reflect DFlash2 + SM120 overlays over stock DSpark.
- **Experimental opt-in (`INKLING_ATTN_MXFP8_QK=1`, off by default):** Enables SM120 MXFP8 for `QK^T` in addition to `PV`, reaching **22,500 tok/s** at 14.7K, **16,270 tok/s** at 117K, and **11,795 tok/s** (20.31 s TTFT, **1.77×** over stock baseline) at 240K on 280 W. Kept off by default because quantizing `QK^T` slightly perturbs `lse` (`cos ~0.989` on outlier-heavy tensors vs `cos 0.9996` / exact `lse` for the default `INKLING_ATTN_MXFP8_PV=1`).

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

First startup takes ~12–18 minutes while `inkling_attn`, `inkling_moefuse`, `inkling_scodes`, `inkling_pico12`, `inkling_wide`, `inkling_cert`, and `w8gemv` compile for `sm_120a`/`sm_120f` into `CACHE_DIR` (`~/.cache/inkling2-mini` by default). Every subsequent restart reuses the cached `.so` files in <1 s.

### 3. Common Tuning Knobs

| Env Var | Default | Notes |
|---|---:|---|
| `HOST` / `PORT` | `127.0.0.1` / `30000` | Bind address and port on the host |
| `MODEL_DIR` | `~/models/Inkling-2-Mini` | Target checkpoint path |
| `DFLASH2_DIR` | `~/models/Inkling-2-Mini-DFlash2` | DFlash2 drafter path |
| `CACHE_DIR` | `~/.cache/inkling2-mini` | Persistent JIT cache for compiled `sm_120` extensions |
| `MAX_RUNNING_REQUESTS` | `4` | Set to `8` for higher concurrency (`INKLING_VATTN=1` is already armed for `bs > 4`) |
| `MAX_TOTAL_TOKENS` | `1048576` | Sized for shared-GPU use (~67 GiB). On a dedicated 96 GiB card, unset (`""`) or raise to `1800000+` |
| `MEM_FRACTION` | `0.86` | Raise to `0.88` on a dedicated card |
| `CONTEXT_LENGTH` | `524288` | Max per-request context (`inkling_kv12s` prefill scratch scales with this: ~2.03 GiB at 512K, ~1.03 GiB at 256K) |
| `MAX_PREFILL_TOKENS` | `7936` | `62 × 128` wave-aligned to RTX PRO 6000's 188 SMs |
| `SWA_RATIO` | `0.025` | 26K SWA tokens at 1M global tokens; raise to `0.035–0.04` if running 8 concurrent requests |
| `INKLING_ATTN_MXFP8_PV` | `1` | Native SM120 MXFP8 `PV` on global prefill (`QK^T` and `lse`/sink remain exact BF16/FP32) |
| `INKLING_ATTN_MXFP8_QK` | `0` | Experimental opt-in: also quantize `QK^T` to SM120 MXFP8 (+6–10% extra long-context prefill) |
| `INKLING_MX8DENSE` | `all` | Native SM120 `b12x` MXFP8 for large-M `qkvr` and `o_proj` prefill projections |
| `INKLING_MOEFUSE` | `all` | SM120 fast `nvfp4_routed_swiglu_quantize` + CUTLASS fused `w2 + combine` (`T >= 1024`) |
| `KV12S_SETTLE` | `shared` | Packed-KV verify settle mode: `shared` (v2.9.5 default, exact), `1` (batched), or `0` |
| `DFLASH_CTX8` | `0` | Opt-in (v2.9.7): `1` runs drafter context projections on `b12x` MXFP8; `0` keeps BF16 |
| `MM` | `0` | Opt-in (v2.9.8): `1` enables multimodal image input on `kv12s` with `inkling_mm` bounds (`16384` tokens) |

---

## Enabled Overlays

| Switch | Role |
|---|---|
| `INKLING_KV12S=1` (`static`, `SETTLE=shared`, `SCRATCH_MIN_TOKENS=128`) | Lossless 12-bit packed global KV (+33% capacity, shared verify settle with 77 fewer launches/step) |
| `INKLING_ATTN=prefill_swa,prefill_global` + `GATE=all` + `W8_FROM=1` + `MXFP8_PV=1` | Scale-folded `log2e` pipelined relative-bias attention + gated epilogue + SM120 MXFP8 `PV` |
| `INKLING_MX8DENSE=all` | Pre-packed SM120 `b12x` MXFP8 dense GEMMs for large-M `qkvr` and `o_proj` prefill |
| `INKLING_MOEFUSE=all` | SM120 `fast_swiglu_quant_1152` + CUTLASS 3.x zero-SMEM fused `w2` + `red.bf16x2` combine (`T >= 1024`) |
| `INKLING_MOE2=tiles` | SM120-swept NVFP4 grouped GEMM tile table across prefill and verify shapes |
| `INKLING_SCODES=1` (`MAX_TOKENS=768`) | Lossless 5-bit NVFP4 expert scale codes for bandwidth-bound decode/small-M |
| `INKLING_PREFILL=qkvr_split,bias_layout,quant_once,partial_bf16` | Eliminates redundant QKVR rows, quantizes MoE activations once per token, writes BF16 directly |
| `INKLING_PFUSE=all`, `HOIST=1`, `STAGES1=2`, `MLP_BM1=16`, `PROLOGUE=1` | Fused prefill loop-message mixes, RMSNorm, and SWA short-conv prologues tuned for 188 SMs / 101 KB SMEM |
| `INKLING_PICO12=dense,lmhead,stack1` | Exact 12-bit weight coding for small-M BF16 GEMVs (`<= 16` rows, `sm_120a`) |
| `INKLING_WIDE=dense,lmhead` (`verify`) | Weight-streaming BF16 GEMM for `17..256` rows (`sm_120a`) |
| `INKLING_CERT_HEAD=1`, `INKLING_CERT_WIDE=1` | Certified 6-bit LM-head pre-screen for greedy verify steps (`sm_120a`) |
| `INKLING_VATTN=1` | Compact split-KV verify attention above 32 rows (ready if bumping to `MAX_RUNNING_REQUESTS=8`) |
| `INKLING_DFLASH_BYTES=mx8,mx8w,hot8` | MXFP8 drafter layers + 64K FP8 hot-vocab candidate head (`sm_120a`) |
| `INKLING_DFLASH_PREFIX_TAIL=2048` + `SNAPSHOTS=8` + `DEFER=1` | Prevents empty-ring acceptance drops after prefix-cache hits |
| `INKLING_DFLASH_PCOPY=12` (`MIN_CTX=8192`) | Prompt-copy n-gram drafts for long-context quoting |
| `INKLING_PROMPT_TOUCH=1` | Fixes SGLang #53149 SWA prompt-checkpoint LRU eviction in multi-turn agent loops |
| `INKLING_RSFIX=1` | Fixes FP32 rounding edge cases in sampled block verification and selector walks |
| `INKLING_MM_*` (`MM=1` opt-in) | Per-request and in-flight vision token caps (`16384`) for multimodal input on `kv12s` (v2.9.8) |

---

## Repository Layout

- `scripts/download.sh` — Pinned, SHA-256-verified downloader for `Inkling-2-Mini` and `Inkling-2-Mini-DFlash2`
- `scripts/launch.sh` — Generalized Docker launcher for 1× RTX PRO 6000 Blackwell (`sm_120`)
- `overlay/` — Full `PYTHONPATH` runtime overlay ported and tuned for `sm_120` (no SGLang image rebuild required), including standalone kernel microbenchmarks under `overlay/tools/`
- `patches/sm120-adaptation.patch` — Unified diff of the initial `sm_121` → `sm_120` port against upstream `knapcio/Inkling-2-Mini-1x-DGX-Spark`
- `LICENSE` — MIT License preserving upstream copyright

## Credits

- Upstream DGX Spark recipe and runtime overlays: [knapcio/Inkling-2-Mini-1x-DGX-Spark](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark)
- Model weights: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- DFlash2 drafter: [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)
- `pico` BF16x weight-coding kernels (MIT): Andy Shu (vendored in `overlay/inkling_pico12/third_party/pico`)
