# Inkling-2-Mini on 1x NVIDIA RTX PRO 6000 Blackwell (`sm_120`)

An SGLang serving recipe for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) adapted and kernel-tuned for a single **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 188 SMs, 128 MiB L2, 96 GiB GDDR7 ECC, x86_64) — combining the **DFlash2** block-diffusion drafter, **lossless 12-bit packed global KV** (`inkling_kv12s`), **188-SM wave-aligned prefill CUDA graphs**, and SM 120-native MXFP8/NVFP4 runtime overlays.

> **Upstream attribution:** Adapted from [`knapcio/Inkling-2-Mini-1x-DGX-Spark`](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark) (v2.9.8, commit `426bc928`, MIT License, Copyright (c) 2026 Zbigniew Majewski). Uses the [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) drafter (Apache-2.0) and `pico`'s BF16x weight coding (MIT, Andy Shu).

---

## Why This Adaptation Exists (RTX PRO 6000 `sm_120` vs DGX Spark GB10 `sm_121`)

The upstream recipe targets DGX Spark (GB10, `sm_121`, ARM64, 128 GiB unified LPDDR5X at ~273 GB/s). Moving and tuning it for **RTX PRO 6000 Blackwell** (`sm_120`, 188 SMs, 128 MiB L2, x86_64, 96 GiB discrete GDDR7 at ~1.8 TB/s) involves five targeted changes:

1. **Port hardcoded `sm_121a` / `(12, 1)` guards to `sm_120a` / `(12, 0)`**
   All upstream CUDA kernels use standard SM80/SM90/SM120 instructions (`mma.sync`, `cp.async`, PDL, FlashInfer CUTLASS SM120 NVFP4 grouped GEMM). Only nvcc's architecture-accelerated suffix (`sm_121a` vs `sm_120a`) and two runtime capability checks blocked `sm_120` (recorded in [`patches/sm120-adaptation.patch`](patches/sm120-adaptation.patch)).

2. **SM 120-native prefill kernels, CUTLASS fusions & 188-SM calibration**
   - **`inkling_attn` (`sm_120a`)**: Scale-folded `log2e` softmax, warp-wide skip on `o *= alpha`, software-pipelined `ldsm_x4`/`ldsm_x4_t` across **all 48 visits** (40 SWA + 8 global), pre-packed `projp` caching (`INKLING_ATTN_CACHE_PROJP=1`), coalesced SMEM-staged MXFP8 `V` quantization, **batch-wide K-mean smoothed MXFP8 `QK^T` with exact `gate_sink` LSE add-back** (`INKLING_ATTN_MXFP8_QK=1`, `INKLING_ATTN_MXFP8_QK_SMOOTH=1`), exact `ceil(T/128) + (n_req - 1)` CTA grids (`1,488` CTAs = `7.91` waves at `T=7936`, zero wave-9 dummy CTAs), and **fused direct `kv12s -> MXFP8` unpack** (`INKLING_ATTN_MXFP8_DIRECT_KV12S=1`, skipping BF16 `K`/`V` scratch round-trips).
   - **`inkling_mx8dense` (`b12x`)**: Native SM120 MXFP8 block-scaled dense GEMMs for large-M `qkvr` and `o_proj` prefill projections, pre-packed with unified weight deduplication at model load time and wired outermost (`mx8dense -> wide -> prefill -> stock`) via its dedicated `_hook.py` so all 28 3-source `qkvr` visits run on `b12x` MXFP8.
   - **`inkling_moefuse` (`sm_120`)**: SM120-tuned `fast_swiglu_quant_1152` (160 threads/CTA, vectorized `uint4` loads, reciprocal caps, `min_rows=1024`) plus custom zero-SMEM CUTLASS 3.x SM120 `FusedW2CombineEpilogue` with `swap_ab=1` (`128×64` & `128×128` via `lane^4` warp butterfly firing hardware `red.relaxed.gpu.global.add.noftz.bf16x2` directly into `[tokens, 2304]` BF16, `INKLING_MOEFUSE_W2_MODE=auto`) and skipped `src2dst` allocation on large prefill.
   - **`inkling_kv12s` + `inkling_pico12` + `inkling_wide` + `inkling_moe2`**: SM120-calibrated `KV12S_BLOCK_N=64` (exact, `+9.7%` decode @ 239K), `KV12S_INKERNEL_BIAS=1` for `c5+` (`VATTN_BIAS_MIN_TOKENS=33`), `INKLING_PICO12_STACK1_KV_MT=2` (bit-exact), `INKLING_WIDE_SPLITK="qkvr=4,wo=8,head=1"` (`+6.0%` `c4` concurrent), and SM120-swept NVFP4 (`scodes`) + MXFP8 (`12289-24576@2304x1152:tile_m=128,tile_n=128`) MoE tile tables paired with `INKLING_SCODES_MAX_TOKENS=768`.

3. **188-SM wave-aligned prefill chunking & `pfuse`/`phoist` tuning (bit-exact)**
   - `MAX_PREFILL_TOKENS=7936` (`62 × 128`) aligns global attention (1,488 CTAs = 7.91 waves), `pfuse loop_mix` (744 CTAs = 3.96 waves), QKVR, and MoE to RTX PRO 6000's 188 SMs instead of spilling a tiny straggler wave at `8192`.
   - **2-pass cached-row `_resnorm_2pass_q1_kernel` + `row_warps=8`**: caches the 9 combined chunks in registers for `NQ=1` (`~85%` of calls) to eliminate the 3rd full DRAM pass over 6 BF16 sources (**2.40× faster**: `464.0 → 193.5 µs` at `T=7936`, bit-exact).
   - **`_stats_dest_kernel` `num_warps=8` (`+18.8%`)**, **`_down_visit_kernel` MLP split-K at `T ≤ 8192` (`split=True, num_warps=8`, `+29.1%`)**, and **`_mix1_hoist_kernel` hoisted `SP/SI/BP/BI` loads + MLP `SPLIT_D=3`** (`744` CTAs = `1.98` waves, `+8.7–11.1%`, bit-exact), with `INKLING_PFUSE_STAGES1=2` (101 KB SMEM safe) and `INKLING_PFUSE_LOOP_NORM=fused` default (avoids 219 MB FP32 L2 eviction under the 280 W cap).

4. **Disable GB10 bandwidth-wall verify capping and unified-memory workarounds**
   - `INKLING_VERIFY_CAP` / `DFCAP` is left off (its stopping price was fitted to GB10's ~240 GB/s floor).
   - `LOAD_NOMMAP=1` and `memguard.sh` are omitted on discrete VRAM.

5. **Opt-in multimodal on `kv12s`, right-sized SWA, observability & prefill CUDA graphs ON**
   - `MM=0` (default) runs text-only; `MM=1` enables SGLang `--enable-multimodal --mm-io-worker-num 1` directly on top of `inkling_kv12s` (no BF16 gather) with `inkling_mm` per-request and in-flight vision-token bounds (`16384`).
   - `--swa-full-tokens-ratio 0.05` allocates `52,352` SWA tokens (~8.0 GiB) to avoid multi-session SWA eviction (set `SWA_RATIO=0.025` for `26,112` tokens / `-4.0 GiB` if VRAM-tight).
   - `--enable-metrics` and `--enable-cache-report` are enabled by default for Prometheus scraping (`/metrics`) and OpenAI `cached_tokens` reporting.
   - Prefill CUDA graphs stay **ON** (57 wave-aligned buckets up to `7936`, 7.64 GiB).
   - `KV12S_SETTLE=shared` (v2.9.5) builds packed-KV verify settle page candidates once across all 8 global visits (77 fewer CUDA launches per decode step, bit-identical).

---

## Verified Results on RTX PRO 6000 Blackwell Max-Q (96 GiB, 280 W)

Tested live on **NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition** (`sm_120`, **280 W** power cap, driver `620.73.04`, x86_64) against the original unmodified stock DSpark serving baseline (pinned image `lmsysorg/sglang@sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de`, zero overlays, zero kernel modifications):

### Serving & Decode Benchmarks vs Matched Stock Baseline

Measured on the identical [`bench/ab_compare.py`](bench/ab_compare.py) prompt suite (`1eb24da` unmodified stock DSpark baseline vs `17b5ad0` SM120 v2 recipe, all medians from `ab_compare.py` JSON):

| Metric | Stock Baseline (Matched DSpark) | SM120 v2 Recipe (`17b5ad0`) | Delta |
|---|---:|---:|---:|
| **Global KV Capacity** | 524,288 tok | **1,048,576 tok** (`24.28 GiB`) | **2.0×** |
| **Target SWA KV** | 52,352 tok (`8.00 GiB`) | **52,352 tok (`8.00 GiB`)** (`SWA_RATIO=0.05`) | 1.0× (`0.025` = `-4.0 GiB`) |
| **Draft KV Pool** | `2.40 GiB` | **`0.22 GiB`** (`11,648` tok ring) | **-2.18 GiB** |
| **Prefill CUDA Graphs** | ON (`7.31 GiB` @ 8K) | **ON (`7.64 GiB` @ 7936)** | 57 wave-aligned buckets |
| **Inkling VRAM** | `56.0 GiB` | **`67.3 GiB`** (`63.3` @ `SWA=0.025`) | +11.3 GiB (2× global KV) |
| **c1 Code (`T=0`, 256 tok)** | `236.9 tok/s` (`263.1` peak, 43 ms) | **`333.4 tok/s`** (`365.1` peak, 45 ms) | **+40.7% (1.41×)** |
| **c1 Reasoning (`T=0.8`, 256 tok)** | `318.0 tok/s` (`324.0` peak, 52 ms) | **`481.6 tok/s`** (`498.3` peak, 47 ms) | **+51.4% (1.51×)** |
| **c1 ~10K Cold Prefill** | `14,111 tok/s` (`0.718 s`) | **`23,417 tok/s`** (**`0.433 s`**, peak **`23,880` / `0.424 s`**) | **+65.9% (1.66×)** |
| **c1 Decode After 10K** | `249.8 tok/s` | **`316.1 tok/s`** (`344.1` peak) | **+26.5% (1.27×)** |
| **c4 Concurrent (`T=0`, 4×256)** | `556.9 agg tok/s` (`1.839 s`) | **`697.2 agg tok/s`** (**`1.469 s`**) | **+25.2% (1.25×)** |

### Long-Context Cold Prefill & Decode (Matched Prompts, 280 W)

Measured using [`bench/ab_compare.py`](bench/ab_compare.py) (`--needle-240k`, zero concurrent external requests) against unmodified stock DSpark (`OVERLAY_LOG_HITS=0`):

| Prompt | Stock Prefill | SM120 v2 Prefill (`17b5ad0`) | Speedup | SM120 v2 Decode |
|---:|---:|---:|---:|---:|
| **14.7K** | `1.041 s` (`14,084 tok/s`) | **`0.621 s` (`23,603 tok/s`)** | **1.68× (+67.6%)** | **`325 tok/s`** |
| **29.3K** | `2.201 s` (`13,294 tok/s`) | **`1.272 s` (`23,000 tok/s`)** | **1.73× (+73.0%)** | **`280 tok/s`** |
| **58.5K** | `4.921 s` (`11,880 tok/s`) | **`2.813 s` (`20,785 tok/s`)** | **1.75× (+75.0%)** | **`290 tok/s`** |
| **116.9K** | `12.121 s` (`9,641 tok/s`) | **`6.835 s` (`17,098 tok/s`)** | **1.77× (-5.29 s)** | **`241 tok/s`** |
| **239.5K** | `35.985 s` (`6,656 tok/s`) | **`19.367 s` (`12,367 tok/s`)** | **1.86× (-16.62 s)** | **`198 tok/s`** |
| **238K Needle** | — | **`19.380 s` (`12,283 tok/s`) — PASS** | `ALPHA-9003-9472` | **`206 tok/s`** |

- **Recent prefill gains (`d6349e5` → `17b5ad0`):** Fixing `inkling_mx8dense` hook ordering (`59a4f28`, unlocking 3-source MXFP8 `qkvr`) plus Sprint B's bit-exact `pfuse`/`phoist` & `inkling_attn` improvements (`17b5ad0`: 2-pass `resnorm_q1`, `row_warps=8`, MLP split-down, `SPLIT_D=3`, hoisted `SP/SI/BP/BI`, exact `n_req - 1` grid) cut cold prefill latency a further **-2.8% to -6.8%** across 10K–240K (`14.7K`: `0.66 → 0.621 s`; `58.5K`: `2.96 → 2.813 s`; `116.9K`: `7.10 → 6.835 s`; `239.5K`: `19.91 → 19.367 s`). In thermal-matched heat-soaked (`83–84°C`, 280 W) back-to-back A/B against `c09506a`, Sprint B alone delivered **+7.3%** at 19.9K, **+3.3%** at 79.5K, and **+1.4%** at 158.9K.
- **Decode step rate & speculative variance:** `c1` runs at a steady **~78 verify steps/s (`12.8 ms/step`)** on both short and 10K contexts (vs ~50 steps/s stock). Reported `tok/s = steps/s × accept_len` varies with DFlash2 acceptance (`~5.35` on code/reasoning → `333–498 tok/s`, vs `~2.9–4.3` on the 10K/long-context synthetic needle prompts where the mid-document passkey sits outside DFlash2's 2,048-token sliding draft window and `longctx` decodes only 64 tokens per sample).
- **Stock baseline:** Unmodified SGLang DSpark (BF16 KV, 524K capacity, 8-token full-context speculative drafter vs ~85–100 tok/s raw autoregressive decode).
- **SM120 v2 defaults:** DFlash2 + lossless `kv12s` (`24,864 B/tok`, `BLOCK_N=64`, `KV12S_BF16_SCRATCH=auto` eliding 2.03 GiB BF16 scratch) + `inkling_mx8dense` unified `qkvr` dedup (`-491 MB` bit-exact) + K-mean smoothed MXFP8 `QK+PV` (`MIN_Q=128`) + `INKLING_WIDE_SPLITK="qkvr=4,wo=8,head=1"` (`+6.0%` on `c4` vs auto split-K) + `SWA_RATIO=0.05` (`52,352` SWA tokens) + `--enable-metrics` / `--enable-cache-report`.
- **Accuracy:** `inkling_kv12s` is bit-identical to BF16 (46/46 unit tests PASS; watermarks: stage 1–4/18, overflow 0/2048, fallback 0/64). Needle-in-a-haystack verified **verbatim PASS** with smoothed `INKLING_ATTN_MXFP8_QK=1` at 920–1.56K, 58.5K, 117K, and 238K (`ALPHA-9003-9472`, `19.38 s` TTFT). Set `INKLING_ATTN_MXFP8_QK=0` for exact BF16 `QK^T` (`22.59 s` / `10,602 tok/s` at 239.5K).
- **Stability & power:** `inkling_phoist` passes its 144-call startup self-test; `inkling_scodes` runs bitwise warm-up checks; GPU stays within the 280 W Max-Q cap and returns to `P8` idle (~17–20 W) within ~25 s.
- **Verification, calibration & profiling tools:** `overlay/tools/gpu_check_sm120_v2.py` (kernel accuracy, CUDA-graph, and microbenchmark suite), `overlay/tools/calibrate_sm120.py` (cold-L2 SM120 sweep for `wide`, `pico12`, `moe2`, `mx8dense`, `ctx8`, and `dfaccept`), and `scripts/profile_nsys.sh` + `bench/analyze_nsys.py` (Nsight Systems profiler with CUTLASS CTA-tile Pareto rollup).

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
| `SWA_RATIO` | `0.05` | 52K SWA tokens at 1M global tokens (~8 GiB); avoids multi-session SWA eviction (set `0.025` if VRAM-tight) |
| `INKLING_PFUSE_LOOP_NORM` | `fused` | Keeps 2-pass fused RMSNorm in `_mix1_hoist_kernel` (avoids 219 MB FP32 L2 eviction under 280 W cap) |
| `INKLING_PFUSE_ROW_WARPS` | `8` | Warp count for `resnorm_q1` / `resnorm` / `_stats_dest_kernel` (`8` = bit-exact SM120 optimum) |
| `INKLING_ATTN_MXFP8_PV` | `1` | Native SM120 MXFP8 `PV` on global prefill (coalesced SMEM-staged V quant + direct `kv12s` unpack) |
| `INKLING_ATTN_MXFP8_QK` | `1` | K-mean smoothed SM120 MXFP8 `QK^T` + exact `gate_sink` LSE (+13% @ 240K, verbatim 238K needle PASS; `MIN_Q=128`; set `0` for exact BF16 `QK^T`) |
| `KV12S_BF16_SCRATCH` | `auto` | Elides BF16 prefix scratch (`none` with `MXFP8_QK=1` + `MIN_Q=128`, reclaiming ~2.03 GiB); override with `full`, `k_only`, or `none` |
| `INKLING_MX8DENSE` | `all` | Native SM120 `b12x` MXFP8 for large-M `qkvr` (unified weight dedup) and `o_proj` prefill projections |
| `INKLING_MOEFUSE` | `all` | SM120 `fast_swiglu_quant_1152` (`min_rows=1024`) + `swap_ab=1` CUTLASS fused `w2 + combine` (`auto`, `T >= 769`) |
| `KV12S_BLOCK_N` | `64` | Split-KV decode key tile width (`64` = exact SM120 win, `+9.7%` decode @ 239K) |
| `KV12S_INKERNEL_BIAS` | `1` | In-kernel `rel_bias` on global `kv12s` verify at `c5+` (`VATTN_BIAS_MIN_TOKENS=33`; zero cost at `c1..c4`) |
| `KV12S_SETTLE` | `shared` | Packed-KV verify settle mode: `shared` (default, exact), `1` (batched), or `0` |
| `INKLING_WIDE_SPLITK` | `qkvr=4,wo=8,head=1` | SM120-calibrated split-K (`+6.0%` `c4` concurrent; fixes 188-SM `wo_ud` `s11` oversplit) |
| `INKLING_MOE2_MXFP8` | `SM120 rule` | Default `12289-24576@2304x1152:tile_m=128,tile_n=128` (bit-exact `+13.1%` `w2` @ `T~2048`) |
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
| `INKLING_PFUSE=all`, `HOIST=1`, `LOOP_NORM=fused`, `STAGES1=2`, `PROLOGUE=1` | 2-pass `resnorm_q1` (`2.40×`), `row_warps=8`, MLP split-down + `SPLIT_D=3` + hoisted `SP/SI/BP/BI`, SWA short-conv prologues (all bit-exact for 188 SMs / 101 KB SMEM) |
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
