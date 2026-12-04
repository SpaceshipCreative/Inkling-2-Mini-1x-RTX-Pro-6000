# Inkling-2-Mini on 1x NVIDIA RTX PRO 4500 Blackwell (`sm_120`, 32 GiB)

An SGLang serving recipe for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) adapted and kernel-tuned for a single **NVIDIA RTX PRO 4500 Blackwell** (`sm_120`, GB203, 82 SMs, 64 MiB L2, 32 GiB GDDR7 ECC, 896 GB/s Workstation @ 200 W / 800 GB/s Server @ 165 W, x86_64) — combining the **DFlash2** block-diffusion drafter, **MXFP8 global + SWA KV cache maximization** (`kv8m` + `SWA_KV_FP8=1` + bit-exact `DROP_DUP_WEIGHTS=1` reclaiming **`+3.29 GiB`** inside 32 GiB, with opt-in `HICACHE_SIZE` DDR5 offload and lossless `KV_CACHE_MODE=bf16` SM120 v4 option), **82-SM wave-aligned prefill (`5248`)**, **64 MiB L2-aware fusion**, and SM 120-native MXFP8/NVFP4 runtime overlays.

> **Verified live on RTX PRO 4500 Blackwell (`sm_120`, 82 SMs, 64 MiB L2, 32 GiB GDDR7, 200 W):** All 11 SM 120 CUDA extensions compiled and verified bit-exact, 82-SM calibration tables swept via `calibrate_sm120.py`, and **`KV_CACHE_MODE=mxfp8` (default)** verified live end-to-end inside 32 GiB with **`245,888` packed global KV tokens (`3.31×` vs v4 `balanced`)**, **`12,288` MXFP8 SWA tokens**, **`c4` concurrency (`422.5 tok/s`)**, **zero OOMs through `239.5K` cold prefill & `238K` needle**, and **`13/13` (100%) PASS on `kv_quality_bench.py`** (below).
>
> **Upstream attribution:** Adapted from [`knapcio/Inkling-2-Mini-1x-DGX-Spark`](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark) (v2.9.8, commit `426bc928`, MIT License, Copyright (c) 2026 Zbigniew Majewski). Uses the [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) drafter (Apache-2.0) and `pico`'s BF16x weight coding (MIT, Andy Shu).

---

## Verified Live Results on RTX PRO 4500 Blackwell (32 GiB, 200 W)

Tested live on **NVIDIA RTX PRO 4500 Blackwell Workstation Edition** (`sm_120`, 82 SMs, 64 MiB L2, `31.37 GiB` usable VRAM, 200 W power cap, driver `595.112.07`, x86_64) on the identical pinned SGLang image (`--cuda-graph-backend-prefill disabled`, `MAX_PREFILL_TOKENS=5248`):

> **VRAM stability note:** Unmodified Stock **OOMed during 10K prefill at `MEM_FRACTION=0.88`** inside `message_controllers` (`inkling2_loop.py`) and had to be lowered to `MEM_FRACTION=0.80` (`88,704` max KV tokens). On `KV_CACHE_MODE=mxfp8` (default, `MEM_FRACTION=0.87`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`), eliminating `>1 GiB` of PyTorch eager-prefill fragmentation + `DROP_DUP_WEIGHTS=1` (`+3.29 GiB`) lets a single 32 GiB RTX PRO 4500 run **full `239.5K` cold prefill, `238K` verbatim needle recall, and `c4` concurrency with ALL SM120 speed overlays ON and zero OOMs** (`29,790 MiB` ready / `32,030 MiB` peak).

### Serving & Decode Benchmarks vs Stock Baseline & SM120 v4 (200 W)

Measured on the identical [`bench/ab_compare.py`](bench/ab_compare.py) prompt suite (`KV_CACHE_MODE=mxfp8` default `MEM=0.87` `c4` vs `KV_CACHE_MODE=bf16` SM120 v4 `MEM=0.88` `c2` vs unmodified Stock `MEM=0.80` `c2`):

| Metric | Stock Baseline (`MEM=0.80`) | `KV_CACHE_MODE=bf16` (v4 `balanced`) | `KV_CACHE_MODE=mxfp8` *(Default, `balanced`)* | Delta vs Stock (`mxfp8`) |
|---|---:|---:|---:|---:|
| **VRAM Used (Ready / Peak)** | `27,810 MiB` (`4,318` free) | `30,364 MiB` (`1,764` free) | **`29,790 MiB`** (`2,338` free; `32,030` peak @ 240K) | Zero OOMs through **240K** |
| **Global KV Capacity** | `88,704 tok` (`4.04 GB`) | `74,240 tok` (`126,208` in `long_ctx`) | **`245,888 tok`** (`3.87 GB` `kv8m`) | **2.77×** (**3.31×** vs v4 `balanced`!) |
| **Target SWA KV** | `4,435 tok` | `3,712 tok` (`6,272` in `long_ctx`) | **`12,288 tok`** (`0.98 GiB` MXFP8) | **2.77×** (**3.31×** vs v4 `balanced`!) |
| **Draft KV Pool** | `1.70 GB` (`88,704` tok) | `0.14 GB` (`7,040` tok @ `c2`) | **`0.22 GB`** (`11,648` tok ring @ `c4`) | **-1.48 GB (-87.1%)** |
| **c1 Code (`T=0`, 256 tok)** | `186.7 tok/s` (`213.8` peak) | **`238.8 tok/s`** (`240.3` peak, `151.7 ms`) | **`226.2 tok/s`** (**`323.6` peak**, `149.8 ms`) | **+21.2% (+51.4% peak)** |
| **c1 Reasoning (`T=0.8`, 256 tok)** | `290.4 tok/s` (`314.2` peak) | `320.6 tok/s` (`335.0` peak, `157.7 ms`) | **`357.0 tok/s`** (**`363.7` peak**, `162.4 ms`) | **+22.9% (+11.4% vs v4!)** |
| **c1 ~10K Cold Prefill** | `8,831 tok/s` (`1.147 s`) | `13,054 tok/s` (`0.776 s`; `14,610` peak) | **`15,672 tok/s`** (**`0.643 s`**, `15,759` peak\*) | **+77.5% (1.77×; +20.1% vs v4!)** |
| **c1 Decode After 10K** | `199.8 tok/s` | `223.3 tok/s` (`260.2` peak) | **`234.5 tok/s`** (`237.8` peak) | **+17.4% (+5.0% vs v4!)** |
| **c4 Concurrent (`T=0`, 4×256)** | `230.4 agg tok/s` (`4.444 s`, `c2`) | `264.7 agg tok/s` (`3.868 s`, `c2`) | **`422.5 agg tok/s`** (**`2.423 s`**, true `c4`!) | **+83.4% (1.83×; +59.6% vs v4!)** |

*\*Warm runs #2/#3 after first-chunk Triton/CUTLASS JIT warmup.*

### Long-Context Cold Prefill & Decode vs Stock & SM120 v4 (200 W)

| Prompt | Stock (`MEM=0.80`) | `bf16` (v4 `balanced`) | `mxfp8` *(Default, `balanced`)* | `mxfp8` Speedup vs Stock |
|---:|---:|---:|---:|---:|
| **14.7K** | `1.697 s` (`8,640 tok/s`) | `1.035 s` (`14,167`) / `258.9` dec | **`0.940 s` (`15,598`) / `268.6` dec** | **1.81× (+80.5%, beats v4!)** |
| **29.3K** | `3.530 s` (`8,289 tok/s`) | `2.061 s` (`14,197`) / `197.7` dec | **`1.966 s` (`14,880`) / `231.3` dec** | **1.80× (+79.5%, beats v4!)** |
| **58.5K** | `7.917 s` (`7,384 tok/s`) | `4.431 s` (`13,192`) / `218.1` dec | **`4.447 s` (`13,147`) / `208.8` dec** | **1.78× (+78.0%)** |
| **116.9K** | *Cannot fit (`88.7K` max)* | `14.899 s` (`7,843`, `long_ctx`) / `192.5` dec | **`10.510 s` (`11,119`) / `163.6` dec** | **+41.8% vs v4 `long_ctx` (-4.39 s!)** |
| **239.5K** | *Cannot fit* | *Cannot fit in `balanced`/`long_ctx`* | **`29.541 s` (`8,107`) / `168.5` dec** | **Full 240K inside 32 GiB!** |
| **238K Needle** | *Cannot fit* | *Cannot fit* | **`29.260 s` (`8,135`) — PASS (`161.3` dec)** | **`ALPHA-9003-9472` PASS** |

### Live KV Cache Quality Benchmark on RTX PRO 4500 (`bench/kv_quality_bench.py`)

Measured live on the same 32 GiB RTX PRO 4500 (`KV_CACHE_MODE=mxfp8`, `MEM_FRACTION=0.87`, `INKLING_MOEFUSE=swiglu`) against the Pure BF16 Reference (`1.2195 / 1.3691 / 1.2986`):

- **Tail-Window Perplexity (512-tok tail):** `4K`: **`1.2179`** (`-0.13%` vs Pure BF16) | `16K`: **`1.3656`** (`-0.26%`) | `64K`: **`1.2909`** (`-0.59%`)
- **Multi-Depth & Multi-Needle NIAH (`16K`–`238K`):** **`8/8` (100%) PASS** — `16K` d10/d50/d90, `64K` d10/d50/d90 (`OMEGA-6490-6049`), **`128K` 3-needle**, and **`238K` d50** (`ALPHA-2380-9472`)
- **64K Multi-Fact Arithmetic & Code Symbol Retrieval:** **`2/2` (100%) PASS** (`64K_5fact_sum` + `64K_code_symbol`)
- **32K Multi-Turn Prefix-Cache Reuse:** **`3/3` (100%) PASS** (`cached_tokens = 31,488`, `0.58–0.63 s` TTFT)

*(Notably, our tuned 200 W / 82-SM RTX PRO 4500 with `KV_CACHE_MODE=mxfp8` beats the unmodified Stock RTX PRO 6000 Max-Q [188 SMs / 1.8 TB/s] on `c1 Reasoning` [`357.0` vs `318.0 tok/s`], `10K` prefill [`15,672` vs `14,111 tok/s`], `14.7K` [`0.940 s` vs `1.041 s`], `29.3K` [`1.966 s` vs `2.201 s`], `58.5K` [`4.447 s` vs `4.921 s`], `116.9K` [`10.510 s` vs `12.121 s`], AND `239.5K` [`29.541 s` vs `35.985 s`] — all inside 32 GiB VRAM!)*

---

## RTX PRO 4500 Blackwell Adaptation (82 SMs, 64 MiB L2, 32 GiB GDDR7 ECC)

Compared to the 96 GiB / 188-SM RTX PRO 6000 (`main`), running Inkling-2-Mini at full speed on a **32 GiB / 82-SM RTX PRO 4500** introduces two hardware-specific constraints — **32 GiB VRAM capacity** and **82-SM / 64 MiB L2 occupancy** — addressed by the following verified changes on this branch:

1. **32 GiB GDDR7 ECC VRAM Budgeting & MXFP8 KV Cache Maximization (`scripts/launch.sh`)**
   - **Prefill CUDA graphs OFF by default** (`PREFILL_CUDA_GRAPHS=0` -> `--cuda-graph-backend-prefill disabled`), reclaiming **`7.64 GiB`** while keeping **decode/verify CUDA graphs FULL ON** and **all SM120 prefill CUDA kernels active** eagerly.
   - **Default `KV_CACHE_MODE=mxfp8` (32 GiB KV-Max Stack)**:
     - **`DROP_DUP_WEIGHTS=1` (`+3.29 GiB` bit-exact)**: frees duplicate raw BF16 weights (`qkvr`, `wo_ud`, `lm_head`, `-2.13 GiB` net via `pico12`) and raw `scodes` expert scale tables (`-1.16 GiB` via compact escape tables). Keeping `pico12` + `scodes` ON now **both accelerates decode AND saves `3.29 GiB`** vs raw weights.
     - **`KV12S_FORMAT=kv8m` (`16,904 B/tok`) + `SWA_KV_FP8=1` (`84,480 B/tok`)**: per-32 UE8M0 MXFP8 global and page-major SWA KV (`1.47×` denser than `kv12s` / `1.94×` denser than BF16, zero overflow/fallback arenas), raising `balanced` GPU KV capacity from `74.2K` to **`~260K+` packed global tokens** (full 256K `CONTEXT_LENGTH=262144` with safe default `MAX_RUNNING_REQUESTS=2` inside 32 GiB and **all** speed overlays active).
     - **`INKLING_MOEFUSE=swiglu` default**: deterministic FP32 MoE combine (`max |dLP| = 0.000000`), eliminating BF16 `atomicAdd` run-to-run prefill variance and long-context `<think>` repetition loops.
     - **Opt-in `KV_CACHE_MODE=kv8k4v`** (`K=MXFP8`, `V=Asym-INT4`, `13,576 B/tok`): pushes GPU KV to **`~315K+` global tokens** with all speed overlays ON.
     - **Opt-in `HICACHE_SIZE=32` (GB, disabled by default `0`)**: pinned Host-DDR5 HiCache offload over async PCIe DMA (`--ulimit memlock=-1`) for **1M+ total KV tokens** on 32 GiB hosts with 64+ GB system RAM.
   - **Lossless `KV_CACHE_MODE=bf16` (`v4`) option**: preserves the exact live-verified SM120 v4 RTX PRO 4500 recipe (`kv12s` + BF16 SWA, `DROP_DUP_WEIGHTS=0`, `INKLING_MOEFUSE=all`, `OVERFLOW_HEADS=512`, `FALLBACK_PAGES=16`, `CONTEXT_LENGTH=131072`, `MAX_RUNNING_REQUESTS=2`).
   - **Auto-sized KV capacity (`MAX_TOTAL_TOKENS=""`, `MEM_FRACTION=0.88`)**: SGLang's `KVCacheConfigurator` allocates every safe KV page inside the exact usable VRAM budget (`31.37 GiB`), avoiding startup OOMs.
   - **Mode & `VRAM_MODE` Matrix (32 GiB RTX PRO 4500)**:

| `KV_CACHE_MODE` | `VRAM_MODE` | Active Weight Packs | Global KV Capacity | Best For |
|---|---|---|---:|---|
| **`mxfp8`** *(default)* | **`balanced`** *(verified live)* | **All ON** (`DROP_DUP_WEIGHTS=1`, `-3.29 GiB`) | **`245,888` tok** (`12,288` SWA, `c4`) | Peak speed + full 240K context inside 32 GiB |
| **`mxfp8`** | **`long_ctx`** | All except `mx8dense` (`-0.63 GiB`) | ~`275K+` tok | Multi-session 256K+ inside 32 GiB |
| **`kv8k4v`** *(opt-in)* | **`balanced`** | **All ON** (`DROP_DUP_WEIGHTS=1`) | ~`295K+` tok | Maximum single-GPU VRAM KV capacity |
| **`bf16` (`v4`)** | **`balanced`** *(verified live)* | All (`DROP_DUP_WEIGHTS=0`) | **`74,240` tok** (`3,712` SWA) | Lossless BF16-exact KV, max speed |
| **`bf16` (`v4`)** | **`long_ctx`** *(verified live)* | `pico12=lmhead`, `cert`, `scodes`, `draftbytes` | **`126,208` tok** (`6,272` SWA) | Lossless BF16-exact `117K` context |
| **`bf16` (`v4`)** | **`max_ctx`** | `kv12s`, `attn`, `moefuse`, `pfuse`, `prologue`, `vattn`, `draftbytes` | ~`190K–210K` tok *(est.)* | Lossless BF16-exact max context |

2. **82-SM Calibrated Kernel Adaptations (swept live via `calibrate_sm120.py`, all bit-exact)**
   - **`MAX_PREFILL_TOKENS=5248` (`41 × 128`)**: Exact wave multiple of 82 SMs (`41 × 2 = 82`) — `1,968` global `prefill_fwd_mx` CTAs = exact **`24.0` waves**, `984` SWA `w8` CTAs = exact **`12.0` waves**, `492` `pfuse` CTAs = exact **`6.0` waves**.
   - **`inkling_mx8dense` lowered cutoffs (`256/256/512/256`)**: On 896 GB/s GDDR7, `b12x` MXFP8 beats cuBLAS BF16 all the way down to `M=256` (**`+31–72%`** across `M=256..4096`).
   - **`inkling_moefuse` (`W2_MODE=noswap`)**: Swept live — `noswap128` beats `swap64`/`swap128` across every `T=1024..7936` (**`-21.5%` to `-29.6%`** vs stock).
   - **`inkling_pfuse` L2 + wave auto-sizing (`pfuse_prefill_sm120_ext.cu`, `prefill_ops.py`)**: Dynamically selects **`832` rows (`23.0 MiB` = 35.9% of 64 MiB L2, `78` CTAs = `0.95` waves)** on 82 SMs / 64 MiB L2, saving `32 MiB` VRAM and avoiding L2 thrashing.
   - **`inkling_kv12s` 82-SM CUDA split-KV (`attention.py`)**: Lowered wave-aligned CUDA dispatch threshold to `sms >= 64` with `target_ctas=256` -> exact power-of-2 splits (`sp=32, 16, 8, 4` for `B=1,2,4,8`).
   - **`inkling_wide` 82-SM narrow-`kBN` streaming (`ops.py`)**: Swept live — `M <= 16: S=1`; `M = 17..32: qkvr S=2` (`45.1 µs`, `+15–24%` vs cuBLAS), `wo_ud S=3` (`20.5 µs`, `+15.2%` vs cuBLAS), `head max_m=128`.
   - **`inkling_pico12` (`WK=16`, `WO_MT=2`, `STACK1_KV_MT=2`)** & **`inkling_moe2` (`MXFP8=none`)**: Swept live — `WK=16` (`3.555 ms` greedy / `4.467 ms` sampled) beats `WK=8`/`4`, and stock CUTLASS MXFP8 MoE tactics are optimal across `T=1..7936` on 82 SMs.
   - **`inkling_attn` SWA `w8` (`T > 2048`)** & **`inkling_draftbytes` (`sk <= 4`)**: Tuned for 82-SM wave occupancy.

---

## Quickstart (RTX PRO 4500 Blackwell)

### 1. Download Weights (Pinned Revisions + SHA-256 Verified)

```bash
./scripts/download.sh
```

### 2. Launch SGLang

```bash
chmod +x scripts/launch.sh

# Default: MXFP8 KV-max stack (kv8m + MXFP8 SWA + DROP_DUP_WEIGHTS=1, full 256K ctx, c4, all speed overlays ON)
./scripts/launch.sh

# Opt-in: enable pinned Host-DDR5 HiCache offload (+1M+ extra KV tokens over PCIe DMA on 64+ GB hosts)
HICACHE_SIZE=32 ./scripts/launch.sh

# Opt-in: ultra-capacity asymmetric K=MXFP8 / V=INT4 global KV (~315K+ GPU tokens inside 32 GiB)
KV_CACHE_MODE=kv8k4v ./scripts/launch.sh

# Classic SM120 v4 lossless BF16 KV cache option (exact live-verified 74K balanced / 126K long_ctx)
KV_CACHE_MODE=bf16 ./scripts/launch.sh
KV_CACHE_MODE=bf16 VRAM_MODE=long_ctx ./scripts/launch.sh
```

### 3. Hardware Calibration & Verification (Optional on Real RTX PRO 4500)

Once running on an RTX PRO 4500, you can verify bit-exactness, sweep exact 82-SM tile/split-K tables, and benchmark:

```bash
# 1. Verify all SM120 CUDA kernels bit-exact (run inside container with server stopped)
python3 /opt/inkling-overlay/tools/gpu_check_sm120_v2.py

# 2. Sweep 82-SM split-K / tile tables (wide, pico12, moe2, mx8dense)
python3 /opt/inkling-overlay/tools/calibrate_sm120.py

# 3. Run serving & long-context benchmarks against the live endpoint
python3 bench/ab_compare.py --url http://127.0.0.1:30000
```

---

## Reference: Baseline SM120 v4 Architecture & Tuning Knobs (from `main`)

The upstream recipe targets DGX Spark (GB10, `sm_121`, ARM64, 128 GiB unified LPDDR5X at ~273 GB/s). Moving and tuning it for **RTX PRO 6000 Blackwell** (`sm_120`, 188 SMs, 128 MiB L2, x86_64, 96 GiB discrete GDDR7 at ~1.8 TB/s) involves five targeted changes:

1. **Port hardcoded `sm_121a` / `(12, 1)` guards to `sm_120a` / `(12, 0)`**
   All upstream CUDA kernels use standard SM80/SM90/SM120 instructions (`mma.sync`, `cp.async`, PDL, FlashInfer CUTLASS SM120 NVFP4 grouped GEMM). Only nvcc's architecture-accelerated suffix (`sm_121a` vs `sm_120a`) and two runtime capability checks blocked `sm_120` (recorded in [`patches/sm120-adaptation.patch`](patches/sm120-adaptation.patch)).

2. **SM 120-native prefill & decode kernels, CUTLASS fusions & 188-SM calibration (all bit-exact)**
   - **`inkling_attn` (`sm_120a`, PRs #10, #17, #18)**: Scale-folded `log2e` softmax, warp-wide skip on `o *= alpha`, software-pipelined `ldsm_x4`/`ldsm_x4_t` across **all 48 visits** (40 SWA + 8 global), pre-packed `projp` caching (`INKLING_ATTN_CACHE_PROJP=1`), **4-warp/3-CTA `prefill_fwd_mx` with zero-SMEM warp-shuffle `rel_bias`, peeled hot loop, and 128-CTA split-K `compute_k_mean`** (PR #10), **bank-conflict-free 4-warp `unpack_kv12s_kv_mxk_mxv`** (`1,317 GB/s`, `1.27–1.50×`, PR #17), **SWA `prefill_fwd` compile-time `has_bias` dead-branch elimination + single-barrier double-buffered `sK[2]`/`sV[2]` zero-SMEM `w8`** (`154 TFLOPS`, PR #18), and **batch-wide K-mean smoothed MXFP8 `QK^T` with exact `gate_sink` LSE add-back** (`INKLING_ATTN_MXFP8_QK=1`, `INKLING_ATTN_MXFP8_QK_SMOOTH=1`, `INKLING_ATTN_MXFP8_DIRECT_KV12S=1`).
   - **`inkling_mx8dense` (`b12x`)**: Native SM120 MXFP8 block-scaled dense GEMMs for large-M `qkvr` and `o_proj` prefill projections, pre-packed with unified weight deduplication at model load time and wired outermost (`mx8dense -> wide -> prefill -> stock`) via its dedicated `_hook.py` so all 28 3-source `qkvr` visits run on `b12x` MXFP8.
   - **`inkling_moefuse` (`sm_120`, PRs #8, #17)**: SM120-tuned `fast_swiglu_quant_1152` (160 threads/CTA, vectorized `uint4` loads, 4-byte packed `uint32` `x_scales` stores at `1,358 GB/s`, reciprocal caps, `min_rows=1024`) plus custom zero-SMEM CUTLASS 3.x SM120 `FusedW2CombineEpilogue` with hoisted metadata, `>> 3` top-k div, and `noswap128` auto dispatch for `T > 1024` (`-17.6%` to `-19.3%`, PR #8).
   - **`inkling_prologue` (PR #19)** & **`inkling_dftail` (PR #12)**: Fused 5-warp SM120 CUDA `k_fused_qr_l2_clip_sm120` across all 48 layers (`1,410 GB/s` cold / `1.25–1.48×` L2-warm, `0` bit diffs, PR #19) and skipped overwritten intermediate DFlash2 draft-KV-ring prefill chunks (`-38` to `-48 ms` @ 117K / `-84` to `-106 ms` @ 240K, PR #12).
   - **SM120-native bit-exact decode & prefill kernels (PRs #1–#20)**:
     - **`inkling_wide` (PR #1)**: Narrow-`kBN` streaming `bf16x` kernels (`INKLING_WIDE_NARROW=1`, `INKLING_WIDE_MIN_M_KIND=qkvr=1`) + 2-kernel PDL L2 split-K reduce (`qkvr` M=8 `94.5%` GDDR7 peak, `wo_ud` M=32 `1.94×`, `0` bit diffs).
     - **`inkling_kv12s` (PRs #2, #11, #17)**: Native SM120 CUDA split-KV decode/verify kernel (`KV12S_CUDA=1`, `KV12S_BLOCK_N=0`, **`2.07×` vs Triton** on 240K `qlen=8`, **`90.4%` GDDR7 peak**), **tail-wave PDL + `KV12S_SETTLE=batch` (`LaneGroup`, `2.86×` / `-567 µs/step`)** (PR #11), and **128-bit vectorized CUDA `k_kv12s_pack_sm120`** (`4.65×` vs Triton, `0` bit diffs, PR #17).
     - **`inkling_scodes` (PRs #3, #15)**: Double-buffered `smem_SFA` (`w13 c1/c4`: **`94.9% / 98.6%`**, `w2 c1/c4`: **`88.7% / 93.9%`**) + **fused SM120 decode MoE glue** (Split-K=6 `m16n8k16` router + parallel `T`-CTA exact `_route_topk` + 1-CTA bitmask sort + precomputed dual `w13`/`w2` CUTLASS descriptors eliminating `88×/step` launches + bank-conflict-free scale decode: `-158` to `-213 µs/step`, PR #15).
     - **`inkling_cert` (PR #4)**: Parallel `SC/RT/NV` prefetch + `MR=2` double-buffered `certwide` (`screen M=8`: **`90.1%` / `1.24×`**, `M=16`: **`1.54×`**, `0` bit diffs).
     - **`inkling_vattn` (PRs #5, #16)**: Zero-barrier SM120 CUDA `combine_gate_sink` with **Warp-0 SMEM broadcast (`3.02–7.80×` vs Triton)** + **single-launch `m16n8k16` paired global `k_dynamic`/`v_dynamic` projection** (`2.56×` / `-51.2 µs/step` at `c4`, PR #16).
     - **`inkling_pfuse` / `inkling_phoist` (PRs #6, #13, #14)**: Bit-exact SM120 CUDA decode fusion across all 94 `resnorm`/`loop_mix`/`controller_down` + native `m16n8k16` `controller_mix` + 1-warp PDL `rms_norm` (PRs #6, #13), plus **L2-tiled `BM=64` prefill `k_mix3_bm64_chunk` + PDL `k_rms_norm_chunk3` + 1-pass `k_stats_dest_prefill` + single-read `resnorm`** (`~-228 ms` @ 117K / `~-471 ms` @ 240K, PR #14).
     - **`inkling_draftbytes` / `inkling_dfbytes` (PRs #7, #9, #20)**: Zero-shuffle SM120 `w8gemv` across **all 30/30 DFlash2 drafter linears** (`-125 µs/step`, `1.37×` @ `M=8`, `hot8 65K` **`94.1%`** GDDR7 peak, PRs #7 & #9) plus SM120 `w8gemv` in-place `out=` dispatch for opt-in `DFLASH_CTX8=1` (`1.51–1.78×` vs BF16, `5.24×` vs `b12x`, PR #20).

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
   - `KV12S_SETTLE=batch` (`LaneGroup`, PR #11) settles all 8 packed global visits in 3 batched launches instead of 24 per-visit launches (`2.86×` / `-567 µs/step`, bit-identical).

---

## Verified Results on RTX PRO 6000 Blackwell Max-Q (96 GiB, 280 W)

Tested live on **NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition** (`sm_120`, **280 W** power cap, driver `620.73.04`, x86_64) against the original unmodified stock DSpark serving baseline (pinned image `lmsysorg/sglang@sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de`, zero overlays, zero kernel modifications):

### Serving & Decode Benchmarks vs Original Stock Baseline

Measured on the identical [`bench/ab_compare.py`](bench/ab_compare.py) prompt suite (`1eb24da` unmodified stock DSpark baseline vs `5ee30bd` SM120 v4 recipe with PRs #1–#20 merged, all medians from `ab_compare.py` JSON):

| Metric | Stock Baseline (Original DSpark) | SM120 v4 (`5ee30bd`, PRs #1–#20) | Delta vs Stock |
|---|---:|---:|---:|
| **Global KV Capacity** | 524,288 tok | **1,048,576 tok** (`24.28 GiB`) | **2.0×** |
| **Target SWA KV** | 52,352 tok (`8.00 GiB`) | **52,352 tok (`8.00 GiB`)** (`SWA_RATIO=0.05`) | 1.0× (`0.025` = `-4.0 GiB`) |
| **Draft KV Pool** | `2.40 GiB` | **`0.40 GiB`** (`20,864` tok ring @ `c8`; `0.22 GiB` @ `c4`) | **-2.00 GiB** |
| **Prefill CUDA Graphs** | ON (`7.31 GiB` @ 8K) | **ON (`7.64 GiB` @ 7936)** | 57 wave-aligned buckets |
| **c1 Code (`T=0`, 256 tok)** | `236.9 tok/s` (`263.1` peak, 43 ms) | **`380.1 tok/s`** (**`427.7` peak**, 49 ms) | **+60.4% (1.60×; 1.63× peak)** |
| **c1 Reasoning (`T=0.8`, 256 tok)** | `318.0 tok/s` (`324.0` peak, 52 ms) | **`528.3 tok/s`** (**`563.2` peak**, 47 ms) | **+66.1% (1.66×; 1.74× peak)** |
| **c1 ~10K Cold Prefill** | `14,111 tok/s` (`0.718 s`) | **`23,365 tok/s`** (`0.434 s`; `24,246` peak) | **+65.6% (1.66×, -284 ms)** |
| **c1 Decode After 10K** | `249.8 tok/s` | **`329.3 tok/s`** (**`372.9` peak**) | **+31.8% (1.32×; 1.49× peak)** |
| **c4 Concurrent (`T=0`, 4×256)** | `556.9 agg tok/s` (`1.839 s`) | **`801.0 agg tok/s`** (**`1.278 s`**) | **+43.8% (1.44×, -561 ms)** |

### Long-Context Cold Prefill & Decode vs Original Stock Baseline (280 W)

Measured using [`bench/ab_compare.py`](bench/ab_compare.py) (`--needle-240k`, zero concurrent external requests) against the unmodified stock DSpark baseline (`1eb24da`):

| Prompt | Stock Prefill (`1eb24da`) | SM120 v4 Prefill (`5ee30bd`) | Prefill Speedup vs Stock | SM120 v4 Decode (`5ee30bd`) |
|---:|---:|---:|---:|---:|
| **14.7K** | `1.041 s` (`14,084 tok/s`) | **`0.587 s` (`24,980 tok/s`)** | **1.77× (+77.4%, -0.45 s)** | `351.0 tok/s` |
| **29.3K** | `2.201 s` (`13,294 tok/s`) | **`1.186 s` (`24,661 tok/s`)** | **1.86× (+85.5%, -1.02 s)** | `321.3 tok/s` |
| **58.5K** | `4.921 s` (`11,880 tok/s`) | **`2.614 s` (`22,363 tok/s`)** | **1.88× (+88.2%, -2.31 s)** | `316.4 tok/s` |
| **116.9K** | `12.121 s` (`9,641 tok/s`) | **`6.359 s` (`18,378 tok/s`)** | **1.91× (+90.6%, -5.76 s)** | `271.1 tok/s` |
| **239.5K** | `35.985 s` (`6,656 tok/s`) | **`18.406 s` (`13,012 tok/s`)** | **1.96× (+95.5%, -17.58 s)** | **`271.7 tok/s`** |
| **238K Needle** | — | **`18.702 s` (`12,728 tok/s`) — PASS** | `ALPHA-10003-9472` | **`248.0–265.6 tok/s`** |

### Layer-by-Layer SM120 Kernel Scorecard (PRs #1–#20, Cold-L2 / Cold-DRAM)

Measured on RTX PRO 6000 Blackwell (`cuda:0`, sustained streaming GDDR7 ceiling ~`1,550–1,632 GB/s`, 280 W Max-Q cap):

| Model Layer / Op | PRs | Cold-L2 / Cold-DRAM Measured | Speedup vs Previous | % Hardware Ceiling | Bit-Exact / Parity |
|---|---|---:|---:|---:|---|
| Dense `qkvr` (`M=8..32`) | PR #1 | `2,003.5 GB/s` raw-equiv | `+9–28%` vs `pico12`/`wide128` | **`94.5%`** | `0` bit diffs |
| Dense `wo_ud` (`M=17..32`) | PR #1 | `1.94×` vs `wide128` | **`1.94×`** | **`≥90%`** | `0` bit diffs |
| Paired Global `k_dynamic`/`v_dynamic` | PR #16 | `32.8 µs` (`T=32`, 8 launches) | **`2.56×`** (`-51.2 µs/step` @ `c4`) | Launch/L2 floor | `cos=1.0000000` |
| SWA Prefill Attn (`prefill_fwd`) | PR #18 | `690.2 µs` (`T=7936`), `154 TFLOPS` | **`1.03–1.125×`** (`~-28 ms` @ 117K) | **`86–90%` TC** | `0` bit diffs (24/24) |
| Global Prefill Attn (`prefill_fwd_mx` + `k_mean`) | PR #10 | 4w/3cta zero-SMEM bias + split-K `k_mean` | **`~-300 ms` @ 117K / `-1.0 s` @ 240K** | 280W TC roofline | `0` bit diffs |
| `kv12s` Pack & Unpack (`pack_cuda`, `unpack_mxk_mxv`) | PR #17 | `63.5 µs` pack, `1,317 GB/s` unpack | **`4.65×`** pack / **`1.27–1.50×`** unpack | **`85%` DRAM** | `0` bit diffs |
| Prefill `q/r` L2 Clip (48 layers) | PR #19 | `1,410 GB/s` cold / `4.5 TB/s` warm | **`1.25–1.48×`** warm (`-720` launches) | **`91%` DRAM** | `0` bit diffs (6/6) |
| Global `kv12s` Decode & Settle (`240K`) | PRs #2, #11 | `499.8 µs` (`sp=64`) + batched settle | **`2.07×`** decode + **`2.86×`** settle (`-567 µs`) | **`90.4%` DRAM** | `0/0/0` bit diffs |
| Attention `combine_gate_sink` | PRs #5, #16 | Warp-0 SMEM broadcast (`sp=64..128`) | **`3.02–7.80×`** vs Triton | Launch/L2 floor | `0` bit diffs |
| MoE NVFP4 `w13` / `w2` + Decode Glue | PRs #3, #15 | Double-buf `smem_SFA` + fused route/args | **`-158 to -213 µs/step`** (`-88` launches) | **`94.9–98.6%` (`w13`) / `88.7–93.9%` (`w2`)** | `0` bit diffs (`ScodesGroupGemm`) |
| Prefill NVFP4 `FusedW2Combine` & SwiGLU Quant | PRs #8, #17 | Hoisted `noswap128` + 4B packed `x_scales` | **`-17.6% to -19.3%`** W2 (`~-80 ms` @ 117K) | **`88%` DRAM** (`1,358 GB/s` SwiGLU) | `0` bit diffs / `cos=1.0000000` |
| Certified `lm_head` `screen` (`M=8 / 16`) | PR #4 | `158.7 / 170.1 µs` | **`1.24× / 1.54×`** | **`90.1%` DRAM** | `0` bit diffs |
| Decode & Prefill `pfuse` / `phoist` | PRs #6, #13, #14 | Native `m16n8k16` decode + L2-tiled `BM=64` prefill | **`1.36–1.56×`** decode / **`~-228 ms` @ 117K** | **`90%+` DRAM** | `0` bit diffs / `cos=1.0000000` |
| DFlash2 Drafter (30/30 linears + ring + `ctx8`) | PRs #7, #9, #12, #20 | All 30 linears SM120 + skip overwritten ring | **`1.37×`** (`-125 µs`), **`-48 ms`** @ 117K, **`1.78×`** `ctx8` | **`91–94%` DRAM** (`hot8`: `94.1%`) | `cos=1.0000000` (BF16 acts) |

- **SM120 v4 cumulative gains vs original stock baseline (`1eb24da` → `5ee30bd`, PRs #1–#20):**
  - **Prefill**: **`1.77×` to `1.96×` faster** across `14.7K–239.5K` (`116.9K`: `12.121 s → 6.359 s`, **`-5.76 s` / `+90.6%`**; `239.5K`: `35.985 s → 18.406 s`, **`-17.58 s` / `+95.5%`**), hitting **`24,980 tok/s`** at `14.7K` and **`18,378 tok/s`** at `116.9K` under the 280 W Max-Q cap.
  - **Decode**: **`+60.4%`** on `c1` code (`236.9 → 380.1 tok/s`), **`+66.1%`** on `c1` reasoning (`318.0 → 528.3 tok/s`, `563.2` peak), **`+43.8%`** on `c4` concurrent (`556.9 → 801.0 tok/s`), and **`248.0–271.7 tok/s`** at `238K–239.5K` context with **2.0×** global KV capacity (`1,048,576` tokens).
  - **Bit-exactness & stability**: All 20 PRs preserve native target weights, pass 50× CUDA-graph replay bit-exactness, and pass verbatim 238K needle-in-a-haystack retrieval (`ALPHA-10003-9472` PASS across repeated runs with 0 `kv12s` overflows and 0 fallbacks).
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

### 2. Launch SGLang (RTX PRO 4500 Defaults)

See the [Quickstart (RTX PRO 4500 Blackwell)](#quickstart-rtx-pro-4500-blackwell) section above. First startup takes ~12–18 minutes while `inkling_attn`, `inkling_moefuse`, `inkling_scodes`, `inkling_pico12`, `inkling_wide`, `inkling_cert`, and `w8gemv` compile for `sm_120a`/`sm_120f` into `CACHE_DIR` (`~/.cache/inkling2-mini` by default). Every subsequent restart reuses the cached `.so` files in <1 s.

### 3. Common Tuning Knobs (RTX PRO 4500 Defaults)

| Env Var | Default | Notes |
|---|---:|---|
| `KV_CACHE_MODE` | `mxfp8` | KV preset: `mxfp8` (`kv8m` + `SWA_KV_FP8=1` + `DROP_DUP_WEIGHTS=1`, full 256K ctx + `c2` default), `bf16` (exact verified **SM120 v4** lossless `kv12s` + BF16 SWA), or `kv8k4v` (opt-in K=MXFP8 / V=INT4 max capacity) |
| `VRAM_MODE` | `balanced` | `balanced` (all speed overlays ON), `long_ctx` (drops `mx8dense` in `mxfp8`; drops dense `pico12` + `mx8dense` in `bf16`), or `max_ctx` |
| `DROP_DUP_WEIGHTS` | `1` (`mxfp8`) / `0` (`bf16`) | Bit-exact removal of duplicate raw BF16 (`qkvr`/`wo_ud`/`lm_head`) & raw `scodes` scales (**+3.29 GiB** VRAM reclaimed) |
| `SWA_KV_FP8` | `1` (`mxfp8`) / `0` (`bf16`) | Page-major per-32 UE8M0 MXFP8 target SWA KV (`84,480 B/tok` vs `163,840 B/tok` BF16 = **1.94×** smaller) |
| `HICACHE_SIZE` | `0` (disabled) | Opt-in pinned Host-DDR5 HiCache size in GB (e.g. `32` adds **1M+** tokens over async PCIe DMA on `mxfp8`/`kv8k4v`, sets `--ulimit memlock=-1`) |
| `HOST` / `PORT` | `127.0.0.1` / `30000` | Bind address and port on the host |
| `MODEL_DIR` | `~/models/Inkling-2-Mini` | Target checkpoint path |
| `DFLASH2_DIR` | `~/models/Inkling-2-Mini-DFlash2` | DFlash2 drafter path |
| `CACHE_DIR` | `~/.cache/inkling2-mini` | Persistent JIT cache for compiled `sm_120` extensions |
| `MAX_RUNNING_REQUESTS` | `2` | `2` concurrent requests (~0.14 GiB draft KV ring + `4` tail snapshots) across all modes for safe 32 GiB VRAM headroom (override e.g. `4` if VRAM permits) |
| `MAX_TOTAL_TOKENS` | `""` | Empty auto-fills from `MEM_FRACTION` to prevent 32 GiB startup OOM |
| `MEM_FRACTION` | `0.87` (`mxfp8`) / `0.88` (`bf16`) | Verified live on `31.37 GiB` usable ECC VRAM with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (`245,888` global KV, `2,338 MiB` free @ ready, zero OOMs through `239.5K`) |
| `CONTEXT_LENGTH` | `262144` (`mxfp8`) / `131072` (`bf16`) | Full 256K native context in `mxfp8`/`kv8k4v` (zero extra `PrefixScratch` VRAM vs 131K) |
| `MAX_PREFILL_TOKENS` | `5248` | `41 × 128` exact wave multiple of RTX PRO 4500's 82 SMs |
| `PREFILL_CUDA_GRAPHS` | `0` | Disabled on 32 GiB (reclaims `7.64 GiB`; decode/verify graphs remain FULL ON) |
| `SWA_RATIO` | `0.05` | Proportional SWA pool (`~13K+` MXFP8 SWA in `mxfp8`; `3.7K–6.3K` BF16 SWA in `bf16`) |
| `INKLING_PFUSE_LOOP_NORM` | `fused` | Keeps 2-pass fused RMSNorm in `_mix1_hoist_kernel` (832-row L2-tiled chunks for 64 MiB L2) |
| `INKLING_PFUSE_ROW_WARPS` | `8` | Warp count for `resnorm_q1` / `resnorm` / `_stats_dest_kernel` (`8` = bit-exact SM120 optimum) |
| `INKLING_ATTN_MXFP8_PV` | `1` | Native SM120 MXFP8 `PV` on global prefill (coalesced SMEM-staged V quant + direct `kv12s` unpack) |
| `INKLING_ATTN_MXFP8_QK` | `1` | K-mean smoothed SM120 MXFP8 `QK^T` + exact `gate_sink` LSE (`MIN_Q=128`; set `0` for exact BF16 `QK^T`) |
| `KV12S_BF16_SCRATCH` | `auto` | Elides BF16 prefix scratch (`none` with `MXFP8_QK=1` + `MIN_Q=128`, reclaiming ~2.03 GiB); override with `full`, `k_only`, or `none` |
| `INKLING_MX8DENSE` | `all` | Native SM120 `b12x` MXFP8 for large-M `qkvr` and `o_proj` (82-SM swept cutoffs `256/256/512/256`) |
| `INKLING_MOEFUSE` | `swiglu` (`mxfp8`/`kv8k4v`) / `all` (`bf16`) | `swiglu` uses deterministic FP32 MoE combine (eliminates BF16 `atomicAdd` logprob variance & long-context `<think>` loops); `all` adds fused `noswap128` `red.bf16x2` combine for exact SM120 v4 |
| `KV12S_CUDA` / `KV12S_BLOCK_N` | `1` / `0` | Native SM120 CUDA split-KV decode kernel (`block_n=32`, 256-CTA 82-SM wave splits); set `KV12S_CUDA=0 KV12S_BLOCK_N=64` for Triton fallback |
| `KV12S_INKERNEL_BIAS` | `1` | In-kernel `rel_bias` on global `kv12s` verify at `c5+` (`VATTN_BIAS_MIN_TOKENS=33`; zero cost at `c1..c4`) |
| `KV12S_SETTLE` | `batch` | Packed-KV verify settle mode: `batch` (`LaneGroup`, default, 3 launches/step), `shared`, or `0` |
| `INKLING_WIDE_NARROW` / `MIN_M_KIND` | `1` / `qkvr=1` | 82-SM swept narrow-`kBN` streaming `bf16x` kernels (`M<=16: S=1`, `M=17..32: qkvr S=2, wo S=3`, `head max_m=128`) |
| `INKLING_PFUSE_DECODE` | `1` | Bit-exact SM120 CUDA decode fusion for all 94 non-layer-0 `resnorm`/`loop_mix`/`controller_down`/`controller_mix`/`rms_norm` calls |
| `INKLING_DRAFT_W8GEMV_SM120` | `1` | SM120 zero-shuffle in-CTA & `cp.async` SMEM split-K W8/MXFP8 GEMV (`sk<=4` for 82 SMs) |
| `INKLING_MOE2_MXFP8` | `none` | 82-SM swept: stock CUTLASS MXFP8 MoE tactics optimal across `T=1..7936` |
| `INKLING_PICO12_WK` / `STACK1_KV_MT` | `16` / `2` | 82-SM swept `pico12` settings (`WK=16`, `WO_MT=2`, `STACK1_KV_MT=2`) |
| `DFLASH_CTX8` | `0` | Opt-in draft-only MXFP8 `fc`+`kv_proj` via SM120 `w8gemv` (`1.5–1.8×` on 896 GB/s, `+42 MB`; default `0` keeps BF16) |
| `MM` | `0` | Opt-in (v2.9.8): `1` enables multimodal image input on `kv12s` with `inkling_mm` bounds (`16384` tokens) |

---

## Enabled Overlays

| Switch | Role |
|---|---|
| `INKLING_KV12S=1` (`static`, `FORMAT=kv8m|kv12s|kv8k4v`, `SWA_KV_FP8=1`, `CUDA=1`, `SETTLE=batch`, `BF16_SCRATCH=auto`) | Per-32 UE8M0 MXFP8 global & SWA KV (default) or lossless 12-bit `kv12s` (`bf16`/`v4`), CUDA `pack_cuda`, SM120 split-QK CUDA decode (256-CTA 82-SM waves), batched `LaneGroup` settle, and opt-in `HICACHE_SIZE` DDR5 offload |
| `INKLING_ATTN=prefill_swa,prefill_global` + `GATE=all` + `MXFP8_QK=1` (`MIN_Q=128`) | Single-barrier dblbuf SWA `w8` (`T > 2048` on 82 SMs, BF16 & MXFP8) + 4w/3cta zero-SMEM `prefill_fwd_mx` + split-K `k_mean` + bank-free direct packed unpack |
| `INKLING_MX8DENSE=all` (`256/256/512/256`) | Pre-packed SM120 `b12x` MXFP8 dense GEMMs with unified `qkvr` weight deduplication (82-SM swept cutoffs) |
| `INKLING_MOEFUSE=swiglu` (`mxfp8`) / `all` (`bf16`, `W2_MODE=noswap`) | SM120 `fast_swiglu_quant_1152` + deterministic FP32 MoE combine (`swiglu` default on `mxfp8`/`kv8k4v`, `max \|dLP\|=0`); `all` adds hoisted `noswap128` fused `w2` + `red.bf16x2` combine (`bf16`/`v4`) |
| `INKLING_MOE2=tiles` (NVFP4; `MXFP8=none`) | SM120-swept NVFP4 grouped GEMM tile tables (stock CUTLASS MXFP8 optimal on 82 SMs) |
| `INKLING_SCODES=1` (`MAX_TOKENS=768`, `DROP_DUP_WEIGHTS=1`) | Lossless 5-bit NVFP4 expert scale codes + compact escape tables (`-1.16 GiB` raw scale drop) + fused MMA router, parallel top-8, bitmask sort & precomputed dual `w13`/`w2` descriptors |
| `INKLING_PREFILL=qkvr_split,bias_layout,quant_once,partial_bf16` | Eliminates redundant QKVR rows, quantizes MoE activations once per token, writes BF16 directly |
| `INKLING_PFUSE=all` (`DECODE=1`, `HOIST=1`, `LOOP_NORM=fused`, `STAGES1=2`, `PROLOGUE=1`) | 832-row L2-tiled `BM=64` prefill `mix3_norm` (64 MiB L2 aware) + 1-pass `resnorm` + fused 5-warp `q/r` L2 clip AND SM120 CUDA decode controller/RMSNorm fusion |
| `INKLING_PICO12=dense,lmhead,stack1` (`DROP_DUP_WEIGHTS=1`) | Exact 12-bit weight coding (`WK=16`, `WO_MT=2`, `STACK1_KV_MT=2`) + bit-exact raw BF16 drop (`-2.13 GiB` net) |
| `INKLING_WIDE=dense,lmhead` (`verify`, `NARROW=1`, `MIN_M_KIND=qkvr=1`) | 82-SM swept narrow-`kBN` streaming `bf16x` GEMM + PDL L2 split-K reduce (`qkvr` S=2, `wo_ud` S=3, `head` max_m=128) |
| `INKLING_CERT_HEAD=1`, `INKLING_CERT_WIDE=1` | Certified 6-bit LM-head pre-screen with parallel prefetch + `MR=2` |
| `INKLING_VATTN=1` | Compact split-KV verify attention + Warp-0 SMEM `combine_gate_sink` + single-launch paired global `k_dynamic`/`v_dynamic` proj |
| `INKLING_DFLASH_BYTES=mx8,mx8w,hot8` (`W8GEMV_SM120=1`) | SM120 zero-shuffle split-K MXFP8 (`sk<=4` on 82 SMs) across all 30/30 drafter linears + 64K FP8 hot-vocab head |
| `INKLING_DFLASH_PREFIX_TAIL=2048` + `SNAPSHOTS=4` + `DEFER=1` | Prevents empty-ring acceptance drops after prefix-cache hits across 2 concurrent requests + skips overwritten intermediate draft-KV-ring prefill chunks |
| `INKLING_DFLASH_PCOPY=12` (`MIN_CTX=8192`) | Prompt-copy n-gram drafts for long-context quoting |
| `INKLING_PROMPT_TOUCH=1` | Fixes SGLang #53149 SWA prompt-checkpoint LRU eviction in multi-turn agent loops |
| `INKLING_RSFIX=1` | Fixes FP32 rounding edge cases in sampled block verification and selector walks |
| `INKLING_MM_*` (`MM=1` opt-in) | Per-request and in-flight vision token caps (`16384`) for multimodal input on `kv12s` (v2.9.8) |

---

## Repository Layout

- `scripts/download.sh` — Pinned, SHA-256-verified downloader for `Inkling-2-Mini` and `Inkling-2-Mini-DFlash2`
- `scripts/launch.sh` — Generalized Docker launcher for 1× RTX PRO 4500 Blackwell (`sm_120`, 82 SMs, 32 GiB)
- `overlay/` — Full `PYTHONPATH` runtime overlay ported and tuned for `sm_120` (no SGLang image rebuild required), including standalone kernel microbenchmarks under `overlay/tools/`
- `patches/sm120-adaptation.patch` — Unified diff of the initial `sm_121` → `sm_120` port against upstream `knapcio/Inkling-2-Mini-1x-DGX-Spark`
- `LICENSE` — MIT License preserving upstream copyright

## Credits

- Upstream DGX Spark recipe and runtime overlays: [knapcio/Inkling-2-Mini-1x-DGX-Spark](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark)
- Model weights: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- DFlash2 drafter: [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)
- `pico` BF16x weight-coding kernels (MIT): Andy Shu (vendored in `overlay/inkling_pico12/third_party/pico`)
