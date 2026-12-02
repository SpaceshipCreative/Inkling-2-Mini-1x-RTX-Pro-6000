# Inkling-2-Mini on 1x NVIDIA RTX PRO 6000 Blackwell (`sm_120`)

An SGLang serving recipe for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) adapted and kernel-tuned for a single **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 188 SMs, 128 MiB L2, 96 GiB GDDR7 ECC, x86_64) — combining the **DFlash2** block-diffusion drafter, **lossless 12-bit packed global KV** (`inkling_kv12s`), **188-SM wave-aligned prefill CUDA graphs**, and SM 120-native MXFP8/NVFP4 runtime overlays.

> **Upstream attribution:** Adapted from [`knapcio/Inkling-2-Mini-1x-DGX-Spark`](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark) (v2.9.8, commit `426bc928`, MIT License, Copyright (c) 2026 Zbigniew Majewski). Uses the [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) drafter (Apache-2.0) and `pico`'s BF16x weight coding (MIT, Andy Shu).

---

## Why This Adaptation Exists (RTX PRO 6000 `sm_120` vs DGX Spark GB10 `sm_121`)

The upstream recipe targets DGX Spark (GB10, `sm_121`, ARM64, 128 GiB unified LPDDR5X at ~273 GB/s). Moving and tuning it for **RTX PRO 6000 Blackwell** (`sm_120`, 188 SMs, 128 MiB L2, x86_64, 96 GiB discrete GDDR7 at ~1.8 TB/s) involves five targeted changes:

1. **Port hardcoded `sm_121a` / `(12, 1)` guards to `sm_120a` / `(12, 0)`**
   All upstream CUDA kernels use standard SM80/SM90/SM120 instructions (`mma.sync`, `cp.async`, PDL, FlashInfer CUTLASS SM120 NVFP4 grouped GEMM). Only nvcc's architecture-accelerated suffix (`sm_121a` vs `sm_120a`) and two runtime capability checks blocked `sm_120` (recorded in [`patches/sm120-adaptation.patch`](patches/sm120-adaptation.patch)).

2. **SM 120-native prefill kernels, CUTLASS fusions & 188-SM calibration**
   - **`inkling_attn` (`sm_120a`)**: Scale-folded `log2e` softmax, warp-wide skip on `o *= alpha`, software-pipelined `ldsm_x4`/`ldsm_x4_t` across **all 48 visits** (40 SWA + 8 global), pre-packed `projp` caching (`INKLING_ATTN_CACHE_PROJP=1`), coalesced SMEM-staged MXFP8 `V` quantization, **batch-wide K-mean smoothed MXFP8 `QK^T` with exact `gate_sink` LSE add-back** (`INKLING_ATTN_MXFP8_QK=1`, `INKLING_ATTN_MXFP8_QK_SMOOTH=1`), and **fused direct `kv12s -> MXFP8` unpack** (`INKLING_ATTN_MXFP8_DIRECT_KV12S=1`, skipping BF16 `K`/`V` scratch round-trips).
   - **`inkling_mx8dense` (`b12x`)**: Native SM120 MXFP8 block-scaled dense GEMMs for large-M `qkvr` and `o_proj` prefill projections, pre-packed at model load time before CUDA graph capture.
   - **`inkling_moefuse` (`sm_120`)**: SM120-tuned `fast_swiglu_quant_1152` (160 threads/CTA, vectorized `uint4` loads, reciprocal caps, `min_rows=1024`) plus custom zero-SMEM CUTLASS 3.x SM120 `FusedW2CombineEpilogue` with `swap_ab=1` (`128×64` & `128×128` via `lane^4` warp butterfly firing hardware `red.relaxed.gpu.global.add.noftz.bf16x2` directly into `[tokens, 2304]` BF16, `INKLING_MOEFUSE_W2_MODE=auto`) and skipped `src2dst` allocation on large prefill.
   - **`inkling_kv12s` + `inkling_pico12` + `inkling_wide` + `inkling_moe2`**: SM120-calibrated `KV12S_BLOCK_N=64` (exact, `+9.7%` decode @ 239K), `KV12S_INKERNEL_BIAS=1` for `c5+` (`VATTN_BIAS_MIN_TOKENS=33`), `INKLING_PICO12_STACK1_KV_MT=2` (bit-exact), `INKLING_WIDE_SPLITK="qkvr=4,wo=8,head=1"` (`+6.0%` `c4` concurrent), and SM120-swept NVFP4 + MXFP8 (`12289-24576@2304x1152:tile_m=128,tile_n=128`) MoE tile tables paired with `INKLING_SCODES_MAX_TOKENS=768`.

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

## Verified Results on RTX PRO 6000 Blackwell Max-Q (96 GiB, 280 W)

Tested live on **NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition** (`sm_120`, **280 W** power cap, driver `620.73.04`, x86_64) against the original unmodified stock DSpark serving baseline (pinned image `lmsysorg/sglang@sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de`, zero overlays, zero kernel modifications):

### Serving & Decode Benchmarks vs Original Baseline

| Metric | Original Baseline (Stock DSpark, BF16 KV, 524K) | SM120 v2 Recipe (DFlash2 + `kv12s` + SM120 v2 Overlays, 1M KV) | Delta |
|---|---:|---:|---:|
| **Lossless Global KV Capacity** | 524,288 tokens | **1,048,576 tokens** | **+100% (2.0×)** |
| **Target SWA KV** | 52,352 tok (8.00 GiB) | **26,112 tok (4.00 GiB)** | **-4.00 GiB** |
| **Draft KV Pool** | 2.40 GiB (scales w/ pool) | **0.22 GiB** (fixed ring) | **-2.18 GiB** |
| **Prefill CUDA Graphs** | ON (7.58 GiB @ 16K) | **ON (6.86 GiB @ 7936)** | **-0.72 GiB** |
| **Total Inkling VRAM** | 57,488 MiB | **~66.4–68.5 GiB** (`KV12S_BF16_SCRATCH=auto` reclaims ~2.03 GiB) | +9–11 GiB for 2× KV |
| **c1 Code Decode (`T=0`, 256 tok)** | 203.5 tok/s (TTFT 49 ms) | **333.5–365.5 tok/s** med / **422.2** peak (TTFT 44–45 ms) | **+64–80% (up to 2.07× peak)** |
| **c1 Sampled Reasoning (`T=0.8`, 256 tok)** | 265.5 tok/s (TTFT 49 ms) | **480.9–484.1 tok/s** med / **544.8** peak (TTFT 45 ms) | **+81–82% (+105% peak)** |
| **c1 ~10K Cold Prefill** | 14,478 tok/s (TTFT 0.699 s) | **22,050 tok/s** (TTFT **0.460 s**) | **+52.3% (1.52×)** |
| **c1 Decode After 10K Prefill (256 tok)** | 309.9 tok/s | **329.7 tok/s** med (up to **352.9** med / **372.9** peak) | **+6–14%** |
| **c4 Concurrent (`T=0`, 256 tok × 4)** | 478.8 agg tok/s | **710.5–739.4 agg tok/s** (`WIDE_SPLITK="qkvr=4,wo=8,head=1"` +6.0% vs auto) | **+48–54% (1.48–1.54×)** |

### Long-Context Cold Prefill & Decode (Matched Unique-Prose Prompts, 280 W)

Measured back-to-back at 280 W using [`bench/ab_compare.py`](bench/ab_compare.py) against unmodified stock DSpark (`OVERLAY_LOG_HITS=0`):

| Prompt Length | Original Baseline Prefill (Stock DSpark, BF16 KV) | SM120 v2 Prefill (K-Mean Smoothed MXFP8 QK+PV + Direct `kv12s`) | Prefill Speedup | SM120 v2 Decode (`KV12S_BLOCK_N=64`) |
|---:|---:|---:|---:|---:|
| **14,660 tok** | 1.041 s (14,084 tok/s) | **0.661 s (22,191 tok/s)** | **+57.6% (1.58×)** | **387.1 tok/s** |
| **29,259 tok** | 2.201 s (13,294 tok/s) | **1.350 s (21,674 tok/s)** | **+63.0% (1.63×)** | **278.5–375.4 tok/s** |
| **58,459 tok** | 4.921 s (11,880 tok/s) | **2.985 s (19,581 tok/s)** | **+64.8% (1.65×)** | **325.0 tok/s** |
| **116,859 tok** | 12.121 s (9,641 tok/s) | **7.178 s (16,281 tok/s)** | **+68.9% (1.69×, -4.94 s)** | **250.3–251.6 tok/s** |
| **239,499 tok** | 35.985 s (6,656 tok/s) | **20.135 s (11,895 tok/s)** | **+78.7% (1.79×, -15.85 s)** | **194.4–208.8 tok/s** |

- `inkling_kv12s` is **bit-identical** to BF16 (`24,864 B/token` across 8 global visits; post-benchmark watermarks: stage 1–4/18, overflow 0/2048, fallback 0/64).
- Needle-in-a-haystack retrieval verified **verbatim PASS** with K-mean smoothed `INKLING_ATTN_MXFP8_QK=1` at 58.5K, 117K, and 238K (`ALPHA-9003-9472`, 20.08 s TTFT). Pass `INKLING_ATTN_MXFP8_QK=0` to revert to exact BF16 `QK^T` (`22.59 s` / `10,602 tok/s` at 239.5K).
- `inkling_phoist` passes its 144-call startup self-test; `inkling_scodes` runs with bitwise warm-up self-checks enabled.
- GPU returns cleanly to `P8` idle (~17–20 W, 172–180 MHz SM / 405 MHz mem) within ~25 s after load; sustained load stays within the 280 W Max-Q cap.
- **Note on baseline vs non-speculative decode:** The original baseline already runs SGLang's bundled `DSPARK` 8-token speculative drafter (vs ~85–100 tok/s raw autoregressive decode), so decode gains above reflect DFlash2 + SM120 overlays over stock DSpark.
- **Verification, calibration & profiling tools:** `overlay/tools/gpu_check_sm120_v2.py` (kernel accuracy, CUDA-graph, and microbenchmark suite), `overlay/tools/calibrate_sm120.py` (cold-L2 SM120 config calibration sweep for `wide`, `pico12`, `moe2`, `mx8dense`, `ctx8`, and `dfaccept`), and `scripts/profile_nsys.sh` + `bench/analyze_nsys.py` (Nsight Systems workload profiler).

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
| `CONTEXT_LENGTH` | `524288` | Max per-request context (`KV12S_BF16_SCRATCH=auto` elides the ~2.03 GiB BF16 prefix scratch when direct MXFP8 covers `>= 128` tok) |
| `MAX_PREFILL_TOKENS` | `7936` | `62 × 128` wave-aligned to RTX PRO 6000's 188 SMs |
| `SWA_RATIO` | `0.025` | 26K SWA tokens at 1M global tokens; raise to `0.035–0.04` if running 8 concurrent requests |
| `INKLING_ATTN_MXFP8_PV` | `1` | Native SM120 MXFP8 `PV` on global prefill (coalesced SMEM-staged V quant + direct `kv12s` unpack) |
| `INKLING_ATTN_MXFP8_QK` | `1` | K-mean smoothed SM120 MXFP8 `QK^T` + exact `gate_sink` LSE (+13% @ 240K, verbatim 238K needle PASS; `MIN_Q=128`; set `0` for exact BF16 `QK^T`) |
| `KV12S_BF16_SCRATCH` | `auto` | Elides BF16 prefix scratch (`none` with `MXFP8_QK=1` + `MIN_Q=128`, reclaiming ~2.03 GiB); override with `full`, `k_only`, or `none` |
| `INKLING_MX8DENSE` | `all` | Native SM120 `b12x` MXFP8 for large-M `qkvr` (unified weight dedup) and `o_proj` prefill projections |
| `INKLING_MOEFUSE` | `all` | SM120 `fast_swiglu_quant_1152` (`min_rows=1024`) + `swap_ab=1` CUTLASS fused `w2 + combine` (`auto`, `T >= 769`) |
| `KV12S_BLOCK_N` | `64` | Split-KV decode key tile width (`64` = exact SM120 win, `+9.7%` decode @ 239K) |
| `KV12S_INKERNEL_BIAS` | `1` | In-kernel `rel_bias` on global `kv12s` verify at `c5+` (`VATTN_BIAS_MIN_TOKENS=33`; zero cost at `c1..c4`) |
| `KV12S_SETTLE` | `shared` | Packed-KV verify settle mode: `shared` (default, exact), `1` (batched), or `0` |
| `INKLING_WIDE_SPLITK` | `qkvr=4,wo=8,head=1` | SM120-calibrated split-K (`+6.0%` `c4` concurrent; fixes 188-SM `wo_ud` `s11` oversplit) |
| `INKLING_MOE2_MXFP8` | `12289-24576@2304x1152:tile_m=128,tile_n=128` | SM120-swept bit-exact MXFP8 MoE rule for layers 20–23 (`+13.1%` `w2` @ `T~2048`) |
| `INKLING_PICO12_STACK1_KV_MT` | `2` | Bit-exact SM120 `stack1` K/V tile setting (`-2.0 us` @ `M=8`, `-4.1 us` @ `M=16`) |
| `DFLASH_CTX8` | `0` | Ruled out on SM120 (`b12x` MXFP8 is 2.5× slower than BF16 on 1.8 TB/s GDDR7); keep `0` |
| `MM` | `0` | Opt-in (v2.9.8): `1` enables multimodal image input on `kv12s` with `inkling_mm` bounds (`16384` tokens) |

---

## Enabled Overlays

| Switch | Role |
|---|---|
| `INKLING_KV12S=1` (`static`, `SETTLE=shared`, `BLOCK_N=64`, `BF16_SCRATCH=auto`) | Lossless 12-bit packed global KV (+33% capacity, shared verify settle, BF16 prefix scratch elision) |
| `INKLING_ATTN=prefill_swa,prefill_global` + `GATE=all` + `MXFP8_QK=1` (`MIN_Q=128`) | Pipelined scale-folded SWA + K-mean smoothed SM120 MXFP8 `QK+PV` + fused direct `kv12s` unpack + cached `projp` |
| `INKLING_MX8DENSE=all` | Pre-packed SM120 `b12x` MXFP8 dense GEMMs with unified `qkvr` weight deduplication |
| `INKLING_MOEFUSE=all` (`W2_MODE=auto`, `COMBINE_MIN_TOKENS=769`) | SM120 `fast_swiglu_quant_1152` + `swap_ab=1` CUTLASS 3.x zero-SMEM fused `w2` + `red.bf16x2` combine |
| `INKLING_MOE2=tiles` (NVFP4 + MXFP8) | SM120-swept NVFP4 and MXFP8 (`w2 @ T~2048`) grouped GEMM tile tables |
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
