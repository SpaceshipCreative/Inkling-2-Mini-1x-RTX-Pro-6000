# Inkling-2-Mini on 1x NVIDIA RTX PRO 6000 Blackwell (`sm_120`)

An SGLang serving recipe for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) adapted and kernel-tuned for a single **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 188 SMs, 128 MiB L2, 96 GiB GDDR7 ECC, x86_64) — combining the **DFlash2** block-diffusion drafter, **lossless 12-bit packed global KV** (`inkling_kv12s`), **188-SM wave-aligned prefill CUDA graphs**, and SM 120-native MXFP8/NVFP4 runtime overlays.

> **Upstream attribution:** Adapted from [`knapcio/Inkling-2-Mini-1x-DGX-Spark`](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark) (v2.9.8, commit `426bc928`, MIT License, Copyright (c) 2026 Zbigniew Majewski). Uses the [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) drafter (Apache-2.0) and `pico`'s BF16x weight coding (MIT, Andy Shu).

---

## Why This Adaptation Exists (RTX PRO 6000 `sm_120` vs DGX Spark GB10 `sm_121`)

The upstream recipe targets DGX Spark (GB10, `sm_121`, ARM64, 128 GiB unified LPDDR5X at ~273 GB/s). Moving and tuning it for **RTX PRO 6000 Blackwell** (`sm_120`, 188 SMs, 128 MiB L2, x86_64, 96 GiB discrete GDDR7 at ~1.8 TB/s) involves five targeted changes:

1. **Port hardcoded `sm_121a` / `(12, 1)` guards to `sm_120a` / `(12, 0)`**
   All upstream CUDA kernels use standard SM80/SM90/SM120 instructions (`mma.sync`, `cp.async`, PDL, FlashInfer CUTLASS SM120 NVFP4 grouped GEMM). Only nvcc's architecture-accelerated suffix (`sm_121a` vs `sm_120a`) and two runtime capability checks blocked `sm_120` (recorded in [`patches/sm120-adaptation.patch`](patches/sm120-adaptation.patch)).

2. **SM 120-native prefill & decode kernels, CUTLASS fusions & 188-SM calibration (all bit-exact)**
   - **`inkling_attn` (`sm_120a`)**: Scale-folded `log2e` softmax, warp-wide skip on `o *= alpha`, software-pipelined `ldsm_x4`/`ldsm_x4_t` across **all 48 visits** (40 SWA + 8 global), pre-packed `projp` caching (`INKLING_ATTN_CACHE_PROJP=1`), coalesced SMEM-staged MXFP8 `V` quantization, **batch-wide K-mean smoothed MXFP8 `QK^T` with exact `gate_sink` LSE add-back** (`INKLING_ATTN_MXFP8_QK=1`, `INKLING_ATTN_MXFP8_QK_SMOOTH=1`), exact `ceil(T/128) + (n_req - 1)` CTA grids (`1,488` CTAs = `7.91` waves at `T=7936`, zero wave-9 dummy CTAs), and **fused direct `kv12s -> MXFP8` unpack** (`INKLING_ATTN_MXFP8_DIRECT_KV12S=1`, skipping BF16 `K`/`V` scratch round-trips).
   - **`inkling_mx8dense` (`b12x`)**: Native SM120 MXFP8 block-scaled dense GEMMs for large-M `qkvr` and `o_proj` prefill projections, pre-packed with unified weight deduplication at model load time and wired outermost (`mx8dense -> wide -> prefill -> stock`) via its dedicated `_hook.py` so all 28 3-source `qkvr` visits run on `b12x` MXFP8.
   - **`inkling_moefuse` (`sm_120`)**: SM120-tuned `fast_swiglu_quant_1152` (160 threads/CTA, vectorized `uint4` loads, reciprocal caps, `min_rows=1024`) plus custom zero-SMEM CUTLASS 3.x SM120 `FusedW2CombineEpilogue` with `swap_ab=1` (`128×64` & `128×128` via `lane^4` warp butterfly firing hardware `red.relaxed.gpu.global.add.noftz.bf16x2` directly into `[tokens, 2304]` BF16, `INKLING_MOEFUSE_W2_MODE=auto`) and skipped `src2dst` allocation on large prefill.
   - **SM120-native bit-exact decode kernels (PRs #1–#7)**:
     - **`inkling_wide` (PR #1)**: Narrow-`kBN` streaming `bf16x` kernels (`INKLING_WIDE_NARROW=1`, `INKLING_WIDE_MIN_M_KIND=qkvr=1`) + 2-kernel PDL L2 split-K reduce (`qkvr` M=8 `94.5%` GDDR7 peak, `wo_ud` M=32 `1.94×`, `0` bit diffs).
     - **`inkling_kv12s` (PR #2)**: Native SM120 CUDA split-KV decode/verify kernel (`KV12S_CUDA=1`, `KV12S_BLOCK_N=0`) with zero-redundancy `DW=2` split-QK, constant-ID 2-warp `bar.sync` (`occ=3`), peeled cross-page lookahead, `mma_bf16` in-kernel bias, and SM120 512-CTA wave splits (`sp=64/32/16/8` for `B=1/2/4/8` — **`2.07×` vs Triton** on 240K `qlen=8`, **`90.4%` GDDR7 peak**, `0/0/0` bit diffs).
     - **`inkling_scodes` (PR #3)**: Double-buffered `smem_SFA` (1 barrier/K-tile) + dead TMA elimination (`w13 c1/c4`: **`94.9% / 98.6%`**, `w2 c1/c4`: **`88.7% / 93.9%`**, `0` bit diffs).
     - **`inkling_cert` (PR #4)**: Parallel `SC/RT/NV` prefetch + `MR=2` double-buffered `certwide` (`screen M=8`: **`90.1%` / `1.24×`**, `M=16`: **`1.54×`**, `0` bit diffs).
     - **`inkling_vattn` (PR #5)**: Zero-barrier, zero-SMEM 128-thread CUDA `combine_gate_sink` (**`7.80×`** at `T=8 sp=71`, `1.46×` at `c4`, `0` bit diffs).
     - **`inkling_pfuse` (PR #6)**: Bit-exact SM120 CUDA decode fusion for all 94 non-layer-0 `resnorm` / `loop_mix` / `controller_down` calls (**`1.36×` at `T=8`**, **`1.56×` at `T=32`**, `-267` to `-446 µs/step`, `0 / 28M+` bit diffs).
     - **`inkling_draftbytes` / `inkling_dfbytes` (PR #7)**: Zero-shuffle 1-kernel in-CTA split-K (`w8gemv_narrow_sm120`) and 3-stage `cp.async` SMEM split-K (`w8gemv_smem_sm120`) for all 21 DFlash2 drafter linears (**`1.27–1.32×`** across all 21 GEMMs, `o_proj` `1.69×`, `down` `1.72×`, `hot8 65K` **`94.1%`** GDDR7 peak, native BF16 activations).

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

Measured on the identical [`bench/ab_compare.py`](bench/ab_compare.py) prompt suite (`1eb24da` unmodified stock DSpark baseline vs `42388a2` SM120 v3 recipe with PRs #1–#7 merged, all medians from `ab_compare.py` JSON):

| Metric | Stock Baseline (Matched DSpark) | SM120 v2 (`17b5ad0`) | SM120 v3 (`42388a2`, PRs #1–#7) | Delta vs Stock |
|---|---:|---:|---:|---:|
| **Global KV Capacity** | 524,288 tok | 1,048,576 tok (`24.28 GiB`) | **1,048,576 tok** (`24.28 GiB`) | **2.0×** |
| **Target SWA KV** | 52,352 tok (`8.00 GiB`) | 52,352 tok (`8.00 GiB`) | **52,352 tok (`8.00 GiB`)** (`SWA_RATIO=0.05`) | 1.0× (`0.025` = `-4.0 GiB`) |
| **Draft KV Pool** | `2.40 GiB` | `0.22 GiB` (`11,648` tok) | **`0.22 GiB`** (`11,648` tok ring) | **-2.18 GiB** |
| **Prefill CUDA Graphs** | ON (`7.31 GiB` @ 8K) | ON (`7.64 GiB` @ 7936) | **ON (`7.64 GiB` @ 7936)** | 57 wave-aligned buckets |
| **c1 Code (`T=0`, 256 tok)** | `236.9 tok/s` (`263.1` peak, 43 ms) | `333.4 tok/s` (`365.1` peak) | **`323.3 tok/s`** (**`377.3` peak**, 44 ms) | **+36.5% (1.36×; 1.43× peak)** |
| **c1 Reasoning (`T=0.8`, 256 tok)** | `318.0 tok/s` (`324.0` peak, 52 ms) | `481.6 tok/s` (`498.3` peak) | **`471.2 tok/s`** (**`556.7` peak**, 46 ms) | **+48.2% (1.48×; 1.72× peak)** |
| **c1 ~10K Cold Prefill** | `14,111 tok/s` (`0.718 s`) | `23,417 tok/s` (`0.433 s`) | **`22,764 tok/s`** (`0.445 s`; `23,417` cold) | **+61.3% (1.61×)** |
| **c1 Decode After 10K** | `249.8 tok/s` | `316.1 tok/s` (`344.1` peak) | **`330.3 tok/s`** (**`366.0` peak**) | **+32.2% (1.32×)** |
| **c4 Concurrent (`T=0`, 4×256)** | `556.9 agg tok/s` (`1.839 s`) | `697.2 agg tok/s` (`1.469 s`) | **`688.7 agg tok/s`** (`1.487 s`; **`1,029` batch peak**) | **+23.7% (1.24×)** |
| **Server-Side Decode Step (`c1 <=4K`)** | ~`20.0 ms/step` (~50 steps/s) | `10.82 ms/step` (med) | **`10.79 ms/step`** med (**`9.84 ms` min / 101.6 steps/s**) | **1.85×–2.03×** |
| **Server-Side Decode Step (`c4 <=16K`)** | — | `21.80 ms/step` (med) | **`19.62 ms/step`** med (**`16.87 ms` min**) | **-2.18 ms/step (1.11× vs v2)** |
| **Server-Side Decode Step (`c1 240K`)** | — | `18.76 ms/step` (med) | **`16.55 ms/step`** | **-2.21 ms/step (1.13× vs v2)** |

### Long-Context Cold Prefill & Decode (Matched Prompts, 280 W)

Measured using [`bench/ab_compare.py`](bench/ab_compare.py) (`--needle-240k`, zero concurrent external requests) against unmodified stock DSpark (`OVERLAY_LOG_HITS=0`) and prior SM120 v2 (`17b5ad0`):

| Prompt | Stock Prefill | SM120 v3 Prefill (`42388a2`) | Prefill Speedup | SM120 v2 Decode (`17b5ad0`) | SM120 v3 Decode (`42388a2`) | Decode Gain (v3 vs v2) |
|---:|---:|---:|---:|---:|---:|---:|
| **14.7K** | `1.041 s` (`14,084 tok/s`) | **`0.631 s` (`23,235 tok/s`)** | **1.65× (+65.0%)** | `325.0 tok/s` | **`374.6 tok/s`** | **+15.3%** |
| **29.3K** | `2.201 s` (`13,294 tok/s`) | **`1.292 s` (`22,650 tok/s`)** | **1.70× (+70.4%)** | `280.0 tok/s` | **`388.3 tok/s`** | **+38.7%** |
| **58.5K** | `4.921 s` (`11,880 tok/s`) | **`2.847 s` (`20,532 tok/s`)** | **1.73× (+72.8%)** | `290.0 tok/s` | **`343.2 tok/s`** | **+18.3%** |
| **116.9K** | `12.121 s` (`9,641 tok/s`) | **`7.098 s` (`16,464 tok/s`)** | **1.71× (-5.02 s)** | `241.0 tok/s` | **`313.7 tok/s`** | **+30.2%** |
| **239.5K** | `35.985 s` (`6,656 tok/s`) | **`20.003 s` (`11,973 tok/s`)** | **1.80× (-15.98 s)** | `198.0 tok/s` | **`228.9 tok/s`** | **+15.6%** |
| **238K Needle** | — | **`19.938 s` (`11,939 tok/s`) — PASS** | `ALPHA-9003-9472` | `206.0 tok/s` | **`213.3 tok/s`** | **+3.5% (PASS)** |

### Layer-by-Layer SM120 Decode Kernel Scorecard (PRs #1–#7, Cold-L2 CUDA-Graph)

Measured on RTX PRO 6000 Blackwell (`cuda:0`, sustained streaming GDDR7 ceiling `BW_peak = 1,631.8 GB/s`, `0% -> 0%` idle GPU):

| Model Layer / Op | PR | Cold-L2 Measured | Speedup vs Previous | % Hardware Ceiling | Bit-Exact / Parity |
|---|---|---:|---:|---:|---|
| Dense `qkvr` (`M=8..32`) | PR #1 | `2,003.5 GB/s` raw-equiv | `+9–28%` vs `pico12`/`wide128` | **`94.5%`** | `0` bit diffs |
| Dense `wo_ud` (`M=17..32`) | PR #1 | `1.94×` vs `wide128` | **`1.94×`** | **`≥90%`** | `0` bit diffs |
| SWA Local Attention | Stock | Saturated | — | **`92.3–99.5%`** | Native |
| Global `kv12s` Attn (`240K B=1 qlen=8`) | PR #2 | `499.8 µs` (`sp=64`) | **`2.07×`** vs Triton (`-4.26 ms/step`) | **`90.4%`** (`93.1%` @ `q=1 sp=94`) | `0/0/0` diffs (`o/m/l` + combine) |
| Global `kv12s` Attn (`120K×2 B=2 qlen=8`) | PR #2 | `502.9 µs` (`sp=32`) | **`2.10×`** vs Triton | **`89.8%`** (`91.5%` @ `sp=35`) | `0/0/0` diffs |
| Attention `combine_gate_sink` | PR #5 | `6.44 µs` (`T=8 sp=71`) | **`7.80×`** (`1.46×` @ `c4`) | Launch/L2 floor | `0` bit diffs |
| MoE NVFP4 `w13` / `w2` (`c1 / c4`) | PR #3 | Double-buffered `smem_SFA` | `1.025–1.034×` | **`94.9% / 98.6%`** (`w13`), **`88.7% / 93.9%`** (`w2`) | `0` bit diffs |
| Certified `lm_head` `screen` (`M=8 / 16`) | PR #4 | `158.7 / 170.1 µs` | **`1.24× / 1.54×`** | **`90.1%`** | `0` bit diffs |
| Decode `resnorm`/`loop_mix`/`ctrl` (94 calls) | PR #6 | `733 µs` (`T=8`), `801 µs` (`T=32`) | **`1.36× / 1.56×`** (`-267` to `-446 µs/step`) | Launch/L2 floor | `0 / 28M+` bit diffs |
| DFlash2 Drafter 21 GEMMs (`M=8 / 16 / 32`) | PR #7 | `301.5 / 296.4 / 335.9 µs` | **`1.27× / 1.32× / 1.18×`** (`-62` to `-95 µs/step`) | **`~91–93%`** ex-launch (`hot8 65K`: **`94.1%`**) | `cos=1.0000000` (BF16 acts), `0` drift |

- **SM120 v3 decode gains (`17b5ad0` → `42388a2`, PRs #1–#7):** Native SM120 decode kernels across every layer cut `c1 240K` step latency from `18.76 → 16.55 ms/step` (`-2.21 ms/step`, `1.13×`) and `c4 <=16K` step latency from `21.80 → 19.62 ms/step` (`-2.18 ms/step`, `1.11×`, with `16.87 ms` min and `1,029 tok/s` live batch peaks), driving **`+15.3%` to `+38.7%` faster long-context decode** across `14.7K–239.5K` (`239.5K`: `198 → 228.9 tok/s`; `116.9K`: `241 → 313.7 tok/s`; `29.3K`: `280 → 388.3 tok/s`) and **`330.3 tok/s`** (`366.0` peak) after 10K.
- **Decode step rate & speculative variance:** `c1` runs at **93–101 verify steps/s (`9.84–10.79 ms/step`)** on short contexts and **60.4 steps/s (`16.55 ms/step`)** at 240K (vs ~50 steps/s stock on short contexts). Reported `tok/s = steps/s × accept_len` varies with DFlash2 acceptance (`~5.3–7.2` on code/reasoning → `323–557 tok/s`, live batch peaks up to `635 tok/s` at `c1` and `1,029 tok/s` at `c4`). Note: `ab_compare.py` prefill throughput on `42388a2` was measured at `83–85°C` heat-soaked under the 280 W Max-Q cap (`22,764 tok/s` at 10K; cold `23,417 tok/s`).
- **Stock baseline:** Unmodified SGLang DSpark (BF16 KV, 524K capacity, 8-token full-context speculative drafter vs ~85–100 tok/s raw autoregressive decode).
- **SM120 v3 defaults:** DFlash2 (`w8gemv_sm120` zero-shuffle split-K MXFP8 + 64K FP8 `hot8`) + lossless `kv12s` (`24,864 B/tok`, `KV12S_CUDA=1`, `KV12S_BLOCK_N=0`, 512-CTA SM120 wave splits, `KV12S_BF16_SCRATCH=auto`) + `inkling_wide` narrow-`kBN` (`INKLING_WIDE_NARROW=1`, `MIN_M_KIND=qkvr=1`) + `inkling_pfuse` decode fusion (`decode=1`) + `inkling_vattn` CUDA `combine_gate_sink` + `inkling_scodes` double-buffered `smem_SFA` + `inkling_cert` prefetch/`MR=2` + `inkling_mx8dense` + K-mean smoothed MXFP8 `QK+PV` + `SWA_RATIO=0.05` + `--enable-metrics` / `--enable-cache-report`.
- **Accuracy:** `inkling_kv12s` is bit-identical to BF16 (`0/0/0` diffs on `o_partial`/`m_partial`/`l_partial` and `combine_gate_sink`; watermarks: stage 1–4/18, overflow 0/2048, fallback 0/64). Needle-in-a-haystack verified **verbatim PASS** with smoothed `INKLING_ATTN_MXFP8_QK=1` at 238K (`ALPHA-9003-9472`, `19.94 s` TTFT, `213.3 tok/s`). Set `INKLING_ATTN_MXFP8_QK=0` for exact BF16 `QK^T` (`22.59 s` / `10,602 tok/s` at 239.5K).
- **Stability & power:** `inkling_phoist` passes its 144-call startup self-test; `inkling_scodes` runs bitwise warm-up checks; all 7 SM120 decode extensions verified `0` bit drift across 50× CUDA-graph replays; GPU stays within the 280 W Max-Q cap and returns to `P8` idle (~17–20 W) within ~25 s.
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
| `KV12S_CUDA` / `KV12S_BLOCK_N` | `1` / `0` | Native SM120 CUDA split-KV decode kernel (`block_n=32`, 512-CTA wave splits, `2.07×` vs Triton); set `KV12S_CUDA=0 KV12S_BLOCK_N=64` for Triton fallback |
| `KV12S_INKERNEL_BIAS` | `1` | In-kernel `rel_bias` on global `kv12s` verify at `c5+` (`VATTN_BIAS_MIN_TOKENS=33`; zero cost at `c1..c4`) |
| `KV12S_SETTLE` | `shared` | Packed-KV verify settle mode: `shared` (default, exact), `1` (batched), or `0` |
| `INKLING_WIDE_NARROW` / `MIN_M_KIND` | `1` / `qkvr=1` | SM120 narrow-`kBN` streaming `bf16x` kernels + PDL L2 split-K reduce (`qkvr` M=1..32, `wo_ud` M=17..32; set `0` for stock `wide128`) |
| `INKLING_PFUSE_DECODE` | `1` | Bit-exact SM120 CUDA decode fusion for all 94 non-layer-0 `resnorm`/`loop_mix`/`controller_down` calls (set `0` to disable) |
| `INKLING_DRAFT_W8GEMV_SM120` | `1` | SM120 zero-shuffle in-CTA & `cp.async` SMEM split-K W8/MXFP8 GEMV for DFlash2 drafter (set `0` for `b12x`/Triton fallback) |
| `INKLING_MOE2_MXFP8` | `SM120 rule` | Default `12289-24576@2304x1152:tile_m=128,tile_n=128` (bit-exact `+13.1%` `w2` @ `T~2048`) |
| `INKLING_PICO12_STACK1_KV_MT` | `2` | Bit-exact SM120 `stack1` K/V tile setting (`-2.0 us` @ `M=8`, `-4.1 us` @ `M=16`) |
| `DFLASH_CTX8` | `0` | Ruled out on SM120 (`b12x` MXFP8 is 2.5× slower than BF16 on 1.8 TB/s GDDR7); keep `0` |
| `MM` | `0` | Opt-in (v2.9.8): `1` enables multimodal image input on `kv12s` with `inkling_mm` bounds (`16384` tokens) |

---

## Enabled Overlays

| Switch | Role |
|---|---|
| `INKLING_KV12S=1` (`static`, `CUDA=1`, `SETTLE=shared`, `BF16_SCRATCH=auto`) | Lossless 12-bit packed global KV + native SM120 zero-redundancy split-QK CUDA decode (`2.07×` vs Triton, 512-CTA wave splits) |
| `INKLING_ATTN=prefill_swa,prefill_global` + `GATE=all` + `MXFP8_QK=1` (`MIN_Q=128`) | Pipelined scale-folded SWA + K-mean smoothed SM120 MXFP8 `QK+PV` + fused direct `kv12s` unpack + cached `projp` |
| `INKLING_MX8DENSE=all` | Pre-packed SM120 `b12x` MXFP8 dense GEMMs with unified `qkvr` weight deduplication |
| `INKLING_MOEFUSE=all` (`W2_MODE=auto`, `COMBINE_MIN_TOKENS=769`) | SM120 `fast_swiglu_quant_1152` + `swap_ab=1` CUTLASS 3.x zero-SMEM fused `w2` + `red.bf16x2` combine |
| `INKLING_MOE2=tiles` (NVFP4 + MXFP8) | SM120-swept NVFP4 and MXFP8 (`w2 @ T~2048`) grouped GEMM tile tables |
| `INKLING_SCODES=1` (`MAX_TOKENS=768`) | Lossless 5-bit NVFP4 expert scale codes with double-buffered `smem_SFA` (`94.9–98.6%` GDDR7 peak) |
| `INKLING_PREFILL=qkvr_split,bias_layout,quant_once,partial_bf16` | Eliminates redundant QKVR rows, quantizes MoE activations once per token, writes BF16 directly |
| `INKLING_PFUSE=all` (`DECODE=1`, `HOIST=1`, `LOOP_NORM=fused`, `STAGES1=2`, `PROLOGUE=1`) | Prefill 2-pass `resnorm_q1` (`2.40×`) + hoisted `loop_mix` AND bit-exact SM120 CUDA decode fusion (`1.36–1.56×` across 94 calls/step) |
| `INKLING_PICO12=dense,lmhead,stack1` | Exact 12-bit weight coding for small-M BF16 GEMVs (`<= 16` rows, `sm_120a`) |
| `INKLING_WIDE=dense,lmhead` (`verify`, `NARROW=1`, `MIN_M_KIND=qkvr=1`) | SM120 narrow-`kBN` streaming `bf16x` GEMM + PDL L2 split-K reduce (`qkvr` `94.5%`, `wo_ud` `1.94×`) |
| `INKLING_CERT_HEAD=1`, `INKLING_CERT_WIDE=1` | Certified 6-bit LM-head pre-screen with parallel prefetch + `MR=2` (`1.24–1.54×`, `90.1%` GDDR7 peak) |
| `INKLING_VATTN=1` | Compact split-KV verify attention + zero-barrier SM120 CUDA `combine_gate_sink` (`1.46–7.80×`) |
| `INKLING_DFLASH_BYTES=mx8,mx8w,hot8` (`W8GEMV_SM120=1`) | SM120 zero-shuffle split-K MXFP8 drafter layers + 64K FP8 hot-vocab candidate head (`1.27–1.32×`, `hot8` `94.1%`) |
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
