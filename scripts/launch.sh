#!/usr/bin/env bash
# Inkling-2-Mini on SGLang — adapted for 1x NVIDIA RTX PRO 4500 Blackwell (sm_120, 82 SMs, 64 MiB L2, 32 GiB GDDR7 ECC).
# Adapted from RTX PRO 6000 (sm_120 v4 + MXFP8 KV maximization) and upstream knapcio/Inkling-2-Mini-1x-DGX-Spark (v2.9.8):
#   - DFlash2 block-diffusion drafter (incoai/Inkling-2-Mini-DFlash2, sha256-verified on start)
#   - MXFP8 KV cache stack (default): kv8m global (16,904 B/tok) + MXFP8 SWA (84,480 B/tok) + bit-exact
#     DROP_DUP_WEIGHTS=1 (+3.29 GiB reclaimed) + deterministic INKLING_MOEFUSE=swiglu + opt-in DDR5 HiCache
#   - Lossless BF16/v4 option (KV_CACHE_MODE=bf16): exact verified SM120 v4 kv12s + BF16 SWA recipe
#   - 32 GiB GDDR7 ECC VRAM budget: prefill CUDA graphs OFF by default (-7.64 GiB) with decode/verify graphs FULL ON,
#     auto-sized KV pools via MEM_FRACTION, and 82-SM wave-aligned prefill (5248) & 64 MiB L2 tiling
#   - Opt-in multimodal image input (MM=1) supported on inkling_kv12s with inkling_mm bounds (default MM=0 text-only)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

NAME="${NAME:-inkling2-mini-sglang}"
IMAGE="${IMAGE:-lmsysorg/sglang@sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-thinkingmachines/Inkling-2-Mini}"

MODEL_DIR="${MODEL_DIR:-$HOME/models/Inkling-2-Mini}"
DFLASH2_DIR="${DFLASH2_DIR:-$HOME/models/Inkling-2-Mini-DFlash2}"
OVERLAY_DIR="${OVERLAY_DIR:-$REPO_DIR/overlay}"
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/inkling2-mini}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"
RESTART_POLICY="${RESTART_POLICY:-unless-stopped}"
GPU_DEVICE="${GPU_DEVICE:-all}"

# KV cache mode preset (individual env vars below still override any preset field):
#   mxfp8  (default)  — MXFP8 KV stack: kv8m global (16,904 B/tok) + MXFP8 SWA (84,480 B/tok) +
#                       DROP_DUP_WEIGHTS=1 (+3.29 GiB bit-exact) + INKLING_MOEFUSE=swiglu (deterministic FP32 combine) +
#                       full 256K context & 4 concurrent requests inside 32 GiB with ALL SM120 speed overlays ON
#   bf16   (SM120 v4) — lossless BF16-exact KV stack: kv12s global (24,864 B/tok) + BF16 SWA (163,840 B/tok) +
#                       DROP_DUP_WEIGHTS=0 + INKLING_MOEFUSE=all (exact verified RTX PRO 4500 SM120 v4 recipe)
#   kv8k4v (opt-in)   — ultra-capacity asymmetric K=MXFP8 / V=INT4 global (13,576 B/tok) + MXFP8 SWA + DROP_DUP_WEIGHTS=1
# Optional Host DDR5 offload (works with mxfp8 and kv8k4v): set HICACHE_SIZE=32 (GB) for async PCIe DMA offload.
KV_CACHE_MODE="${KV_CACHE_MODE:-mxfp8}"
case "$KV_CACHE_MODE" in
  mxfp8)
    _DEF_KV_FMT="kv8m"; _DEF_SWA_FP8="1"; _DEF_DROP_DUP="1"; _DEF_MOEFUSE="swiglu"
    _DEF_OVERFLOW=""; _DEF_FALLBACK=""; _DEF_CONTEXT_LEN="262144"; _DEF_MAX_REQS="4"; _DEF_MEM_FRAC="0.87"
    ;;
  bf16|v4)
    _DEF_KV_FMT="kv12s"; _DEF_SWA_FP8="0"; _DEF_DROP_DUP="0"; _DEF_MOEFUSE="all"
    _DEF_OVERFLOW="512"; _DEF_FALLBACK="16"; _DEF_CONTEXT_LEN="131072"; _DEF_MAX_REQS="2"; _DEF_MEM_FRAC="0.88"
    ;;
  kv8k4v)
    _DEF_KV_FMT="kv8k4v"; _DEF_SWA_FP8="1"; _DEF_DROP_DUP="1"; _DEF_MOEFUSE="swiglu"
    _DEF_OVERFLOW=""; _DEF_FALLBACK=""; _DEF_CONTEXT_LEN="262144"; _DEF_MAX_REQS="4"; _DEF_MEM_FRAC="0.87"
    ;;
  *)
    echo "Unknown KV_CACHE_MODE: $KV_CACHE_MODE (expected: mxfp8, bf16, or kv8k4v)" >&2; exit 1
    ;;
esac

# 32 GiB GDDR7 ECC VRAM profile (RTX PRO 4500 Workstation 200 W / Server 165 W):
#   - With KV_CACHE_MODE=mxfp8|kv8k4v (DROP_DUP_WEIGHTS=1, MEM_FRACTION=0.87, expandable_segments:True):
#       * VRAM_MODE=balanced (default): ALL SM120 speed overlays ON (pico12 + scodes actually SAVE 3.29 GiB
#         net vs raw weights when DROP_DUP_WEIGHTS=1!), verified live at 245,888 global + 12,288 SWA + 11,648 draft
#         tokens with ZERO OOMs through 239.5K cold prefill & 238K needle inside 32 GiB.
#       * VRAM_MODE=long_ctx: keeps pico12 + scodes ON (-3.29 GiB) and drops only mx8dense (-0.63 GiB) for ~+30K KV.
#       * VRAM_MODE=max_ctx: drops mx8dense (-0.63 GiB) and defaults MAX_RUNNING_REQUESTS=2 for peak single-req KV.
#   - With KV_CACHE_MODE=bf16 (SM120 v4, DROP_DUP_WEIGHTS=0, MEM_FRACTION=0.88):
#       * VRAM_MODE=balanced: all overlays ON (74,240 packed global KV, verified live).
#       * VRAM_MODE=long_ctx: drops dense pico12 & mx8dense (126,208 packed global KV, verified live).
#       * VRAM_MODE=max_ctx: disables pico12/cert/scodes/mx8dense (~190K+ packed global KV).
VRAM_MODE="${VRAM_MODE:-balanced}"
MEM_FRACTION="${MEM_FRACTION:-$_DEF_MEM_FRAC}"  # 0.87 in mxfp8/kv8k4v (245,888 global KV, 2.34 GiB free @ ready, zero OOMs @ 239.5K); 0.88 in bf16/v4
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"  # eliminates >1 GiB eager prefill fragmentation on 32 GiB
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-}"  # empty = auto-sized by SGLang to exact MEM_FRACTION budget (avoids 32 GiB startup OOM)
CONTEXT_LENGTH="${CONTEXT_LENGTH:-$_DEF_CONTEXT_LEN}"  # 262144 in mxfp8/kv8k4v (0 extra scratch VRAM vs 131072); 131072 in bf16/v4
SWA_RATIO="${SWA_RATIO:-0.05}"            # proportional SWA pool (~13K+ MXFP8 SWA in mxfp8; ~4K-6K BF16 SWA in bf16)
if [[ "$VRAM_MODE" == "max_ctx" && -z "${MAX_RUNNING_REQUESTS:-}" ]]; then
  _DEF_MAX_REQS="2"
fi
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-$_DEF_MAX_REQS}"  # 4 in mxfp8/kv8k4v (~0.22 GiB draft ring); 2 in bf16/v4 (~0.14 GiB)
MAX_MAMBA_CACHE_SIZE="${MAX_MAMBA_CACHE_SIZE:-128}"
# 5248 = 41 * 128 is the exact 82-SM wave multiple (41 * 2 = 82):
#   - global prefill_fwd_mx (BM=64): 1,968 CTAs = exact 24.0 waves
#   - SWA prefill_fwd w8 (BM=128):     984 CTAs = exact 12.0 waves
#   - pfuse mix3 (kMaxChunk=832):       78 CTAs = 0.95 waves (23.0 MiB FP32 scratch inside 64 MiB L2)
# Lower to 4096 if running with higher MEM_FRACTION (0.90) or tighter dynamic VRAM headroom.
MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-5248}"
# Prefill CUDA graphs cost ~7.64-8.28 GiB on 96 GiB cards and are disabled by default on 32 GiB (all SM120 prefill
# kernels still run at full speed eagerly; decode/verify CUDA graphs remain FULL ON). Set PREFILL_CUDA_GRAPHS=1
# only if you want small-bucket prefill graphs at the expense of KV capacity.
PREFILL_CUDA_GRAPHS="${PREFILL_CUDA_GRAPHS:-0}"
PREFILL_GRAPH_BS="${PREFILL_GRAPH_BS:-4 8 16 32 64 128 256 512 1024}"
MAX_JOBS="${MAX_JOBS:-8}"
# SM120 v4 + KV-max + 82-SM calibration knobs (override any env var to A/B test):
KV12S_FORMAT="${KV12S_FORMAT:-$_DEF_KV_FMT}"            # kv8m (mxfp8 default), kv12s (bf16/v4 lossless), kv8k4v (K=MXFP8 V=asym-u4)
KV12S_OVERFLOW_HEADS="${KV12S_OVERFLOW_HEADS-$_DEF_OVERFLOW}"  # empty = auto (1 for kv8m/kv8k4v; 512 in bf16/v4)
KV12S_FALLBACK_PAGES="${KV12S_FALLBACK_PAGES-$_DEF_FALLBACK}"  # empty = auto (0 for kv8m/kv8k4v; 16 in bf16/v4)
DROP_DUP_WEIGHTS="${DROP_DUP_WEIGHTS:-$_DEF_DROP_DUP}"  # 1 = free duplicate raw BF16 (qkvr/wo_ud/lm_head) & raw scodes scales (+3.29 GiB bit-exact)
SWA_KV_FP8="${SWA_KV_FP8:-$_DEF_SWA_FP8}"               # 1 = page-major per-32 UE8M0 MXFP8 target SWA KV pool (84,480 B/tok vs 163,840 B BF16)
HICACHE_SIZE="${HICACHE_SIZE:-0}"                       # >0 (GB, e.g. 32) = opt-in SGLang HiCache pinned DDR5 offload (mxfp8/kv8k4v only; disabled by default)
HICACHE_WRITE_POLICY="${HICACHE_WRITE_POLICY:-write_through}"  # write_through | write_through_selective | write_back
KV12S_SETTLE="${KV12S_SETTLE:-batch}"                   # batch (LaneGroup: 3 launches vs 24, bit-exact), shared, or 0
KV12S_INKERNEL_BIAS="${KV12S_INKERNEL_BIAS:-1}"         # 1 = in-kernel rel_bias in global kv12s verify at c5+ (zero cost at c1-c4)
VATTN_BIAS_MIN_TOKENS="${VATTN_BIAS_MIN_TOKENS:-33}"    # keep >=33: c1-c4 stay on fast fused attention_prologue
KV12S_CUDA="${KV12S_CUDA:-1}"                           # 1 = native SM120 CUDA bit-exact split-KV decode kernel (256-CTA 82-SM waves)
KV12S_SPLIT_MULT="${KV12S_SPLIT_MULT:-2}"               # fallback split-KV SM multiplier when KV12S_CUDA=0
KV12S_BLOCK_N="${KV12S_BLOCK_N:-0}"                     # 0=stock(32, required for SM120 CUDA kernel)
KV12S_BF16_SCRATCH="${KV12S_BF16_SCRATCH:-auto}"        # auto ('none' when MXFP8_QK+DIRECT covers >=128 tok, reclaiming ~2.03 GiB)
INKLING_ATTN_MXFP8_MIN_Q="${INKLING_ATTN_MXFP8_MIN_Q:-128}"  # aligns with PREFILL_SCRATCH_MIN_TOKENS=128
INKLING_MOEFUSE="${INKLING_MOEFUSE:-$_DEF_MOEFUSE}"     # swiglu (deterministic FP32 MoE combine, default for mxfp8/kv8k4v) | all (bf16/v4 default)
INKLING_MOEFUSE_COMBINE_MIN_TOKENS="${INKLING_MOEFUSE_COMBINE_MIN_TOKENS:-769}"  # closes 769..1023 dead zone above SCODES_MAX_TOKENS=768
INKLING_MX8DENSE_MIN_SINGLE="${INKLING_MX8DENSE_MIN_SINGLE:-256}"      # 82-SM swept: MXFP8 beats BF16 cuBLAS from M=256 (+52-72%)
INKLING_MX8DENSE_MIN_SPLIT_QR="${INKLING_MX8DENSE_MIN_SPLIT_QR:-256}"  # 82-SM swept: hybrid 3-source beats BF16 from M=256 (+46%)
INKLING_MX8DENSE_MIN_SPLIT="${INKLING_MX8DENSE_MIN_SPLIT:-512}"        # 82-SM swept: full 3-source MXFP8 beats hybrid from M=512 (+31-56%)
INKLING_MX8DENSE_MIN_OPROJ="${INKLING_MX8DENSE_MIN_OPROJ:-256}"        # 82-SM swept: MXFP8 o_proj beats BF16 from M=256 (+52-60%)
DFLASH_CTX8="${DFLASH_CTX8:-0}"                         # opt-in draft MXFP8 fc+kv_proj via SM120 w8gemv (PR #20, +42 MB, 1.5-1.8x faster on 896 GB/s; default 0 keeps BF16)
DFLASH_AUX_GRAPH="${DFLASH_AUX_GRAPH:-0}"               # ruled out on SM120; keep 0
DFLASH_FUSED_ACCEPT="${DFLASH_FUSED_ACCEPT:-0}"         # ruled out on SM120 for bs<=16; keep 0
DFLASH_FUSED_MIN_BS="${DFLASH_FUSED_MIN_BS:-16}"
INKLING_PADX="${INKLING_PADX:-0}"                       # opt-in ONLY for c9+ padded graphs
INKLING_MOE2_MXFP8="${INKLING_MOE2_MXFP8:-none}"        # 82-SM swept: stock CUTLASS tactics optimal across all T=1..7936
INKLING_MOEFUSE_W2_MODE="${INKLING_MOEFUSE_W2_MODE:-noswap}"  # 82-SM swept: noswap128 beats swap64/swap128 at all T=1024..7936 (-21.5%..-29.6% vs stock)
INKLING_MOEFUSE_W13="${INKLING_MOEFUSE_W13:-0}"
INKLING_PICO12_WK="${INKLING_PICO12_WK:-16}"            # 82-SM swept: wk=16 fastest (3.555ms greedy / 4.467ms sampled vs wk8 3.654ms)
INKLING_PICO12_WO_MT="${INKLING_PICO12_WO_MT:-2}"       # 82-SM swept: mt=2 wins/ties mt=1 across M=1..16 (144 CTAs = 0.88 resident waves)
INKLING_PICO12_STACK1_KV_MT="${INKLING_PICO12_STACK1_KV_MT:-2}"  # 82-SM swept: kv_mt=2 beats kv_mt=1 (-4.1us @ M=8, -6.5us @ M=16)
INKLING_PICO12_STACK1_FUSE="${INKLING_PICO12_STACK1_FUSE:-0}"
INKLING_WIDE_SPLITK="${INKLING_WIDE_SPLITK:-}"                       # empty = 82-SM swept narrow auto (M<=16: S=1; M=17..32: qkvr S=2, wo S=3; head S=1)
INKLING_WIDE_MIN_M_KIND="${INKLING_WIDE_MIN_M_KIND:-qkvr=1}"
INKLING_WIDE_MAX_M_KIND="${INKLING_WIDE_MAX_M_KIND:-qkvr=96,wo=32,head=128}"  # 82-SM swept: cuBLAS beats full wide head above M=64 (clamped 128 for CERT_WIDE)
INKLING_WIDE_NARROW="${INKLING_WIDE_NARROW:-1}"
INKLING_DFLASH_PCOPY_MIN_CTX="${INKLING_DFLASH_PCOPY_MIN_CTX:-8192}"
INKLING_DFLASH_TAIL_SNAPSHOTS="${INKLING_DFLASH_TAIL_SNAPSHOTS:-8}"  # 2x prefix-tail snapshots for 4 concurrent requests
INKLING_DFLASH_HOT_N="${INKLING_DFLASH_HOT_N:-65536}"
DFCAP="${DFCAP:-}"
INKLING_NOEXP="${INKLING_NOEXP:-0}"
MM="${MM:-0}"
MM_MAX_IMAGE_TOKENS="${MM_MAX_IMAGE_TOKENS:-16384}"
MM_INFLIGHT_TOKENS="${MM_INFLIGHT_TOKENS:-16384}"
# Optional profiling hooks (used by scripts/profile_nsys.sh; inert by default):
PROFILE_DIR="${PROFILE_DIR:-}"
NSYS_CMD="${NSYS_CMD:-}"
NSYS_HOST_DIR="${NSYS_HOST_DIR:-}"
DOCKER_PRIVILEGED="${DOCKER_PRIVILEGED:-0}"

# Resolve VRAM_MODE defaults (explicit user env vars always win).
# When DROP_DUP_WEIGHTS=1, keeping pico12 + scodes ON saves 3.29 GiB net vs raw BF16/scales, so long_ctx/max_ctx
# keep them enabled and only drop mx8dense (-0.63 GiB). When DROP_DUP_WEIGHTS=0 (bf16/v4), preserve exact v4 tiers.
if [[ "$DROP_DUP_WEIGHTS" == "1" ]]; then
  case "$VRAM_MODE" in
    balanced)
      : "${INKLING_PICO12:=dense,lmhead,stack1}"
      : "${INKLING_CERT_HEAD:=1}"
      : "${INKLING_CERT_WIDE:=1}"
      : "${INKLING_SCODES:=1}"
      : "${INKLING_MX8DENSE:=all}"
      ;;
    long_ctx|max_ctx)
      : "${INKLING_PICO12:=dense,lmhead,stack1}"
      : "${INKLING_CERT_HEAD:=1}"
      : "${INKLING_CERT_WIDE:=1}"
      : "${INKLING_SCODES:=1}"
      : "${INKLING_MX8DENSE:=0}"
      ;;
    *)
      echo "Unknown VRAM_MODE='$VRAM_MODE' (expected: balanced | long_ctx | max_ctx)" >&2
      exit 1
      ;;
  esac
else
  case "$VRAM_MODE" in
    balanced)
      : "${INKLING_PICO12:=dense,lmhead,stack1}"
      : "${INKLING_CERT_HEAD:=1}"
      : "${INKLING_CERT_WIDE:=1}"
      : "${INKLING_SCODES:=1}"
      : "${INKLING_MX8DENSE:=all}"
      ;;
    long_ctx)
      : "${INKLING_PICO12:=lmhead}"
      : "${INKLING_CERT_HEAD:=1}"
      : "${INKLING_CERT_WIDE:=1}"
      : "${INKLING_SCODES:=1}"
      : "${INKLING_MX8DENSE:=0}"
      ;;
    max_ctx)
      : "${INKLING_PICO12:=0}"
      : "${INKLING_CERT_HEAD:=0}"
      : "${INKLING_CERT_WIDE:=0}"
      : "${INKLING_SCODES:=0}"
      : "${INKLING_MX8DENSE:=0}"
      ;;
    *)
      echo "Unknown VRAM_MODE='$VRAM_MODE' (expected: balanced | long_ctx | max_ctx)" >&2
      exit 1
      ;;
  esac
fi

DFLASH2_SHA256="14223ae2f3aa1d661da67cf0143ec33070d952a6e28a119e6cec64fcc0bebe50 sglang_inkling_dflash2.py
d094e435eb939e01fca6297f637c5af35e3da4b552f8e1ab0a181cd278a1cefa config.json
217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee model.safetensors"

[[ -d "$MODEL_DIR" ]] || { echo "MODEL_DIR not found: $MODEL_DIR (run scripts/download.sh first)" >&2; exit 1; }
[[ -d "$DFLASH2_DIR" ]] || { echo "DFLASH2_DIR not found: $DFLASH2_DIR (run scripts/download.sh --dflash2 first)" >&2; exit 1; }
[[ -f "$OVERLAY_DIR/sitecustomize.py" ]] || { echo "OVERLAY_DIR invalid: $OVERLAY_DIR" >&2; exit 1; }
mkdir -p "$CACHE_DIR"

EXTRA=()
[[ -n "$MAX_TOTAL_TOKENS" ]] && EXTRA+=(--max-total-tokens "$MAX_TOTAL_TOKENS")
[[ -n "$CONTEXT_LENGTH" ]] && EXTRA+=(--context-length "$CONTEXT_LENGTH")
if [[ "$PREFILL_CUDA_GRAPHS" == "1" ]]; then
  # shellcheck disable=SC2206
  EXTRA+=(--cuda-graph-bs-prefill $PREFILL_GRAPH_BS)
else
  EXTRA+=(--cuda-graph-backend-prefill disabled)
fi
MM_ENV=()
if [[ "$MM" == "1" ]]; then
  MM_ENV=(-e INKLING_MM_MAX_IMAGE_TOKENS="$MM_MAX_IMAGE_TOKENS" -e INKLING_MM_INFLIGHT_TOKENS="$MM_INFLIGHT_TOKENS")
  EXTRA+=(--enable-multimodal --mm-io-worker-num 1)
fi
OPT_ENV=()
[[ -n "$INKLING_WIDE_SPLITK" ]] && OPT_ENV+=(-e INKLING_WIDE_SPLITK="$INKLING_WIDE_SPLITK")
[[ -n "$INKLING_WIDE_MIN_M_KIND" ]] && OPT_ENV+=(-e INKLING_WIDE_MIN_M_KIND="$INKLING_WIDE_MIN_M_KIND")
[[ -n "$INKLING_WIDE_MAX_M_KIND" ]] && OPT_ENV+=(-e INKLING_WIDE_MAX_M_KIND="$INKLING_WIDE_MAX_M_KIND")
OPT_ENV+=(-e INKLING_WIDE_NARROW="$INKLING_WIDE_NARROW")
[[ -n "$INKLING_MX8DENSE_MIN_SINGLE" ]] && OPT_ENV+=(-e INKLING_MX8DENSE_MIN_SINGLE="$INKLING_MX8DENSE_MIN_SINGLE")
[[ -n "$INKLING_MX8DENSE_MIN_SPLIT_QR" ]] && OPT_ENV+=(-e INKLING_MX8DENSE_MIN_SPLIT_QR="$INKLING_MX8DENSE_MIN_SPLIT_QR")
[[ -n "$INKLING_MX8DENSE_MIN_SPLIT" ]] && OPT_ENV+=(-e INKLING_MX8DENSE_MIN_SPLIT="$INKLING_MX8DENSE_MIN_SPLIT")
[[ -n "$INKLING_MX8DENSE_MIN_OPROJ" ]] && OPT_ENV+=(-e INKLING_MX8DENSE_MIN_OPROJ="$INKLING_MX8DENSE_MIN_OPROJ")
if [[ "$DFLASH_AUX_GRAPH" == "1" ]]; then
  OPT_ENV+=(-e SGLANG_OPT_DFLASH_AUX_GRAPH=1)
fi
if [[ "$DFLASH_FUSED_ACCEPT" == "1" ]]; then
  OPT_ENV+=(-e INKLING_DFLASH_FUSED_ACCEPT=1 -e INKLING_DFLASH_FUSED_MIN_BS="$DFLASH_FUSED_MIN_BS")
fi
if [[ "$INKLING_PADX" == "1" ]]; then
  OPT_ENV+=(-e INKLING_PADX=1)
fi
if [[ "$DROP_DUP_WEIGHTS" == "1" ]]; then
  OPT_ENV+=(-e INKLING_DROP_DUP_WEIGHTS=1)
fi
if [[ "$SWA_KV_FP8" == "1" ]]; then
  OPT_ENV+=(-e INKLING_SWA_KV_FP8=1)
fi
HICACHE_ARGS=()
if [[ "$HICACHE_SIZE" != "0" && -n "$HICACHE_SIZE" ]]; then
  HICACHE_ARGS+=(--ulimit memlock=-1)
  EXTRA+=(--enable-hierarchical-cache --hicache-size "$HICACHE_SIZE" --hicache-mem-layout page_first --hicache-write-policy "$HICACHE_WRITE_POLICY")
fi
if [[ -n "$DFCAP" ]]; then
  OPT_ENV+=(-e INKLING_VERIFY_CAP="$DFCAP")
  if [[ "$INKLING_NOEXP" == "1" ]]; then
    OPT_ENV+=(-e INKLING_NOEXP=1)
  fi
fi
PROF_ARGS=()
if [[ -n "$PROFILE_DIR" ]]; then
  mkdir -p "$PROFILE_DIR"
  PROF_ARGS+=(-v "${PROFILE_DIR}:/profiles" -e SGLANG_TORCH_PROFILER_DIR=/profiles/torch)
fi
if [[ -n "$NSYS_HOST_DIR" ]]; then
  PROF_ARGS+=(-v "${NSYS_HOST_DIR}:${NSYS_HOST_DIR}:ro")
fi
if [[ -n "$NSYS_CMD" ]]; then
  PROF_ARGS+=(-e NSYS_CMD="$NSYS_CMD")
fi
if [[ "$DOCKER_PRIVILEGED" == "1" ]]; then
  PROF_ARGS+=(--privileged)
fi

docker run -d --name "$NAME" --restart "$RESTART_POLICY" \
  --gpus "$GPU_DEVICE" \
  --ipc=host \
  --shm-size 16g \
  ${HICACHE_ARGS[@]+"${HICACHE_ARGS[@]}"} \
  -p "${HOST}:${PORT}:30000" \
  -v "${MODEL_DIR}:/model:ro" \
  -v "${DFLASH2_DIR}:/draft:ro" \
  -v "${OVERLAY_DIR}:/opt/inkling-overlay:ro" \
  -v "${CACHE_DIR}:/root/.cache" \
  -e PYTHONPATH=/opt/inkling-overlay \
  -e PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_CUDA_ALLOC_CONF" \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  -e MAX_JOBS="$MAX_JOBS" \
  -e DFLASH2_SHA256="$DFLASH2_SHA256" \
  -e SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1 \
  -e SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1 \
  -e SGLANG_RAGGED_VERIFY_MODE=static \
  -e INKLING_KV12S=1 \
  -e INKLING_KV12S_POOL=static \
  -e INKLING_KV12S_FORMAT="$KV12S_FORMAT" \
  -e INKLING_KV12S_DFLASH_SETTLE="$KV12S_SETTLE" \
  -e INKLING_KV12S_INKERNEL_BIAS="$KV12S_INKERNEL_BIAS" \
  -e INKLING_KV12S_CUDA="$KV12S_CUDA" \
  -e INKLING_KV12S_SPLIT_MULT="$KV12S_SPLIT_MULT" \
  -e INKLING_KV12S_BLOCK_N="$KV12S_BLOCK_N" \
  ${KV12S_OVERFLOW_HEADS:+-e INKLING_KV12S_OVERFLOW_HEADS="$KV12S_OVERFLOW_HEADS"} \
  ${KV12S_FALLBACK_PAGES:+-e INKLING_KV12S_FALLBACK_PAGES="$KV12S_FALLBACK_PAGES"} \
  -e INKLING_KV12S_PREFILL_SCRATCH_MIN_TOKENS=128 \
  -e INKLING_KV12S_BF16_SCRATCH="$KV12S_BF16_SCRATCH" \
  -e INKLING_VATTN=1 \
  -e INKLING_VATTN_BIAS_MIN_TOKENS="$VATTN_BIAS_MIN_TOKENS" \
  -e INKLING_ATTN=prefill_swa,prefill_global \
  -e INKLING_ATTN_GATE=all \
  -e INKLING_ATTN_W8_FROM=1 \
  -e INKLING_ATTN_CACHE_PROJP="${INKLING_ATTN_CACHE_PROJP:-1}" \
  -e INKLING_ATTN_MXFP8_PV="${INKLING_ATTN_MXFP8_PV:-1}" \
  -e INKLING_ATTN_MXFP8_QK="${INKLING_ATTN_MXFP8_QK:-1}" \
  -e INKLING_ATTN_MXFP8_QK_SMOOTH="${INKLING_ATTN_MXFP8_QK_SMOOTH:-1}" \
  -e INKLING_ATTN_MXFP8_DIRECT_KV12S="${INKLING_ATTN_MXFP8_DIRECT_KV12S:-1}" \
  -e INKLING_ATTN_MXFP8_MIN_Q="$INKLING_ATTN_MXFP8_MIN_Q" \
  -e INKLING_PREFILL=qkvr_split,bias_layout,quant_once,partial_bf16 \
  -e INKLING_PREFILL_QKVR_OUT=strided \
  -e INKLING_MX8DENSE="$INKLING_MX8DENSE" \
  -e INKLING_MOEFUSE="$INKLING_MOEFUSE" \
  -e INKLING_MOEFUSE_COMBINE_MIN_TOKENS="$INKLING_MOEFUSE_COMBINE_MIN_TOKENS" \
  -e INKLING_MOEFUSE_W2_MODE="$INKLING_MOEFUSE_W2_MODE" \
  -e INKLING_MOEFUSE_W13="$INKLING_MOEFUSE_W13" \
  -e INKLING_PFUSE=all \
  -e INKLING_PFUSE_HOIST=1 \
  -e INKLING_PFUSE_LOOP_NORM="${INKLING_PFUSE_LOOP_NORM:-fused}" \
  -e INKLING_PFUSE_STAGES1=2 \
  -e INKLING_PROLOGUE=1 \
  -e INKLING_PICO12="$INKLING_PICO12" \
  -e INKLING_PICO12_WK="$INKLING_PICO12_WK" \
  -e INKLING_PICO12_WO_MT="$INKLING_PICO12_WO_MT" \
  -e INKLING_PICO12_STACK1_KV_MT="$INKLING_PICO12_STACK1_KV_MT" \
  -e INKLING_PICO12_STACK1_FUSE="$INKLING_PICO12_STACK1_FUSE" \
  -e INKLING_WIDE=dense,lmhead \
  -e INKLING_WIDE_SCOPE=verify \
  -e INKLING_CERT_HEAD="$INKLING_CERT_HEAD" \
  -e INKLING_CERT_WIDE="$INKLING_CERT_WIDE" \
  -e INKLING_MOE2=tiles \
  -e INKLING_MOE2_NVFP4="16-128@2304:swap_ab=1,tile_n=32,tile_k=256;769-1280@2304:swap_ab=1,tile_n=64,tile_k=256;1281-3072@2304:swap_ab=0,tile_n=128,tile_k=256;769-1792@1152:swap_ab=1,tile_n=64,tile_k=128;1793-3072@1152:swap_ab=1,tile_n=128,tile_k=128" \
  -e INKLING_MOE2_MXFP8="$INKLING_MOE2_MXFP8" \
  -e INKLING_SCODES="$INKLING_SCODES" \
  -e INKLING_SCODES_MAX_TOKENS=768 \
  -e INKLING_DFLASH_BYTES=mx8,mx8w,hot8 \
  -e INKLING_DFLASH_HOT_N="$INKLING_DFLASH_HOT_N" \
  -e INKLING_DFLASH_CTX8="$DFLASH_CTX8" \
  -e INKLING_DRAFT_HOTVOCAB_FILE=/opt/inkling-overlay/inkling_draftbytes/hotvocab/inkling2-mini-hot-r2.json \
  -e INKLING_DFLASH_PREFIX_TAIL=2048 \
  -e INKLING_DFLASH_PREFIX_TAIL_MAX_INPUT=4096 \
  -e INKLING_DFLASH_TAIL_SNAPSHOTS="$INKLING_DFLASH_TAIL_SNAPSHOTS" \
  -e INKLING_DFLASH_TAIL_DEFER=1 \
  -e INKLING_DFLASH_PCOPY=12 \
  -e INKLING_DFLASH_PCOPY_MIN_CTX="$INKLING_DFLASH_PCOPY_MIN_CTX" \
  -e INKLING_PROMPT_TOUCH=1 \
  -e INKLING_RSFIX=1 \
  ${OPT_ENV[@]+"${OPT_ENV[@]}"} \
  ${MM_ENV[@]+"${MM_ENV[@]}"} \
  ${PROF_ARGS[@]+"${PROF_ARGS[@]}"} \
  --entrypoint bash \
  "$IMAGE" \
  -c '(cd /draft && printf "%s\n" "$DFLASH2_SHA256" | sed "s/ /  /" | sha256sum -c --quiet -) || { echo "DFlash2 drafter sha256 mismatch" >&2; exit 1; }
      python3 -I /draft/sglang_inkling_dflash2.py || exit 1
      if [[ -n "${NSYS_CMD:-}" ]]; then exec ${NSYS_CMD} python3 "$@"; else exec python3 "$@"; fi' dflash2 \
  -m sglang.launch_server \
    --model-path /model \
    --served-model-name "$SERVED_MODEL_NAME" \
    --tp 1 \
    --ep 1 \
    --attention-backend fa4 \
    --dtype bfloat16 \
    --page-size 128 \
    --speculative-algorithm DFLASH \
    --speculative-draft-model-path /draft \
    --speculative-num-draft-tokens 8 \
    --speculative-draft-attention-backend fa4 \
    --speculative-use-block-verification \
    --max-running-requests "$MAX_RUNNING_REQUESTS" \
    --cuda-graph-max-bs-decode "$MAX_RUNNING_REQUESTS" \
    --grammar-backend xgrammar \
    --reasoning-parser inkling \
    --tool-call-parser inkling2 \
    --mem-fraction-static "$MEM_FRACTION" \
    --swa-full-tokens-ratio "$SWA_RATIO" \
    --max-mamba-cache-size "$MAX_MAMBA_CACHE_SIZE" \
    --chunked-prefill-size "$MAX_PREFILL_TOKENS" \
    --max-prefill-tokens "$MAX_PREFILL_TOKENS" \
    --enable-metrics \
    --enable-cache-report \
    ${EXTRA[@]+"${EXTRA[@]}"} \
    --host 0.0.0.0 \
    --port 30000 \
    "$@"

echo "Started $NAME on http://${HOST}:${PORT} (KV_CACHE_MODE=${KV_CACHE_MODE}, VRAM_MODE=${VRAM_MODE}; first boot builds SM 120 CUDA extensions into ${CACHE_DIR}; subsequent boots reuse cache)."
