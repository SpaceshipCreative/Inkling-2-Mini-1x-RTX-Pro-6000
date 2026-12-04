#!/usr/bin/env bash
# Inkling-2-Mini on SGLang — adapted for 1x NVIDIA RTX PRO 6000 Blackwell (sm_120, 96 GiB GDDR7).
# Adapted from knapcio/Inkling-2-Mini-1x-DGX-Spark (v2.9.8, commit 426bc92):
#   - DFlash2 block-diffusion drafter (incoai/Inkling-2-Mini-DFlash2, sha256-verified on start)
#   - Lossless 12-bit packed global KV store (inkling_kv12s, static pools, shared verify settle, prefill CUDA graphs ON)
#   - SM 120-ported + SM 120-tuned speed overlays (prefill, pfuse/hoist, prologue, attn+gate+MXFP8-PV,
#     mx8dense, moefuse, moe2, pico12, wide, cert, scodes, vattn, dfbytes, dftail, pcopy, ptouch, rsfix, mm)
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
#   bf16   (default)  — lossless BF16-exact KV stack: kv12s global (24,864 B/tok) + BF16 SWA (163,840 B/tok) +
#                       DROP_DUP_WEIGHTS=0 + MAX_TOTAL_TOKENS=1048576 + deterministic INKLING_MOEFUSE=swiglu
#   v4                — classic SM120 v4 preset: lossless kv12s global + BF16 SWA + DROP_DUP_WEIGHTS=0 + INKLING_MOEFUSE=all
#   mxfp8  (opt-in)   — MXFP8 KV stack (default on rtx-pro-4500 32 GiB): kv8m global (16,904 B/tok) + MXFP8 SWA (84,480 B/tok) +
#                       DROP_DUP_WEIGHTS=1 (+3.29 GiB bit-exact) + uncapped MAX_TOTAL_TOKENS="" + INKLING_MOEFUSE=swiglu
#                       (~1.93M global + 96.5K SWA @ MEM_FRACTION=0.76 shared; ~2.5M+ @ 0.86 dedicated)
#   kv8k4v (opt-in)   — ultra-capacity asymmetric K=MXFP8 / V=INT4 global (13,576 B/tok) + MXFP8 SWA + DROP_DUP_WEIGHTS=1
# Optional Host DDR5 offload (works with mxfp8 and kv8k4v): set HICACHE_SIZE=24 (GB) for async PCIe DMA offload.
KV_CACHE_MODE="${KV_CACHE_MODE:-bf16}"
case "$KV_CACHE_MODE" in
  bf16)
    _DEF_KV_FMT="kv12s"; _DEF_SWA_FP8="0"; _DEF_DROP_DUP="0"; _DEF_MAX_TOK="1048576"; _DEF_MOEFUSE="swiglu"
    ;;
  v4)
    _DEF_KV_FMT="kv12s"; _DEF_SWA_FP8="0"; _DEF_DROP_DUP="0"; _DEF_MAX_TOK="1048576"; _DEF_MOEFUSE="all"
    ;;
  mxfp8)
    _DEF_KV_FMT="kv8m"; _DEF_SWA_FP8="1"; _DEF_DROP_DUP="1"; _DEF_MAX_TOK=""; _DEF_MOEFUSE="swiglu"
    ;;
  kv8k4v)
    _DEF_KV_FMT="kv8k4v"; _DEF_SWA_FP8="1"; _DEF_DROP_DUP="1"; _DEF_MAX_TOK=""; _DEF_MOEFUSE="swiglu"
    ;;
  *)
    echo "Unknown KV_CACHE_MODE: $KV_CACHE_MODE (expected: bf16, v4, mxfp8, or kv8k4v)" >&2; exit 1
    ;;
esac

MEM_FRACTION="${MEM_FRACTION:-0.86}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS-$_DEF_MAX_TOK}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-524288}"
SWA_RATIO="${SWA_RATIO:-0.05}"  # ~96K SWA tokens at 1.93M global (~7.6 GiB MXFP8) or 52K at 1M (~8.0 GiB BF16)
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-8}"  # 8 concurrent agents (~0.40 GiB / 20,864 tok DFlash2 draft KV ring vs 0.22 GiB @ 4; VATTN + inkernel bias armed for c5-c8)
MAX_MAMBA_CACHE_SIZE="${MAX_MAMBA_CACHE_SIZE:-512}"
# 7936 = 62 * 128 aligns all four major prefill subsystems (global attention 1488 CTAs = 7.91 waves,
# pfuse loop_mix 744 CTAs = 3.96 waves, QKVR, and NVFP4 MoE) to RTX PRO 6000's 188 SMs instead of
# spilling into a tiny 9th/5th straggler wave at 8192.
MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-7936}"
PREFILL_GRAPH_BS="${PREFILL_GRAPH_BS:-4 8 12 16 20 24 28 32 48 64 80 96 112 128 144 160 176 192 208 224 240 256 288 320 352 384 416 448 480 512 576 640 704 768 832 896 960 1024 1280 1536 1792 2048 2304 2560 2816 3072 3328 3584 3968 4608 5120 5632 6144 6656 7168 7680 7936}"
MAX_JOBS="${MAX_JOBS:-8}"
# Upstream v2.9.5-v2.9.8 + SM120 v2 kernel & calibration knobs (override any env var to A/B test):
KV12S_FORMAT="${KV12S_FORMAT:-$_DEF_KV_FMT}"        # kv12s (bf16/v4 lossless default), kv8m (mxfp8), kv8k4v (K=MXFP8 V=asym-u4)
KV12S_OVERFLOW_HEADS="${KV12S_OVERFLOW_HEADS:-}"    # empty = auto (2048 for kv12s, 1 for kv8m/kv8k4v)
KV12S_FALLBACK_PAGES="${KV12S_FALLBACK_PAGES:-}"    # empty = auto (64 for kv12s, 0 for kv8m/kv8k4v)
DROP_DUP_WEIGHTS="${DROP_DUP_WEIGHTS:-$_DEF_DROP_DUP}"  # 1 = free duplicate raw BF16 (qkvr/wo_ud/lm_head) & raw scodes scales (+3.29 GiB bit-exact)
SWA_KV_FP8="${SWA_KV_FP8:-$_DEF_SWA_FP8}"           # 1 = page-major per-32 UE8M0 MXFP8 target SWA KV pool (84,480 B/tok vs 163,840 B BF16)
HICACHE_SIZE="${HICACHE_SIZE:-0}"                   # >0 (GB, e.g. 24) = opt-in SGLang HiCache pinned DDR5 offload (mxfp8/kv8k4v only; disabled by default)
HICACHE_WRITE_POLICY="${HICACHE_WRITE_POLICY:-write_through}"  # write_through | write_through_selective | write_back
KV12S_SETTLE="${KV12S_SETTLE:-batch}"              # batch (LaneGroup: 3 launches vs 24, -567us/step, bit-exact), shared, or 0
KV12S_INKERNEL_BIAS="${KV12S_INKERNEL_BIAS:-1}"    # 1 = in-kernel rel_bias in global kv12s verify at c5+ (zero cost at c1-c4 when VATTN_BIAS_MIN_TOKENS=33)
VATTN_BIAS_MIN_TOKENS="${VATTN_BIAS_MIN_TOKENS:-33}"  # keep >=33: c1-c4 (<=32 tok) stay on fast fused attention_prologue; c5+ use in-kernel bias
KV12S_CUDA="${KV12S_CUDA:-1}"                      # 1 = native SM120 CUDA bit-exact split-KV decode kernel (0 = Triton fallback)
KV12S_SPLIT_MULT="${KV12S_SPLIT_MULT:-2}"          # split-KV SM multiplier (2=measured optimal on 188 SMs)
KV12S_BLOCK_N="${KV12S_BLOCK_N:-0}"                # 0=stock(32, required for SM120 CUDA kernel); set 64 with KV12S_CUDA=0 for Triton BN=64
KV12S_BF16_SCRATCH="${KV12S_BF16_SCRATCH:-auto}"   # auto ('none' when MXFP8_QK+DIRECT covers >=128 tok, reclaiming 2.03 GiB), full, k_only, or none
INKLING_ATTN_MXFP8_MIN_Q="${INKLING_ATTN_MXFP8_MIN_Q:-128}"  # aligns with PREFILL_SCRATCH_MIN_TOKENS=128 so all scratch buckets use direct MXFP8
INKLING_MOEFUSE="${INKLING_MOEFUSE:-$_DEF_MOEFUSE}"  # swiglu (deterministic FP32 MoE combine, default for bf16/mxfp8/kv8k4v) | all (v4 legacy)
INKLING_MOEFUSE_COMBINE_MIN_TOKENS="${INKLING_MOEFUSE_COMBINE_MIN_TOKENS:-769}"  # closes 769..1023 dead zone above INKLING_SCODES_MAX_TOKENS=768
INKLING_MX8DENSE_MIN_SINGLE="${INKLING_MX8DENSE_MIN_SINGLE:-}"      # optional SM120 override from calibrate_sm120.py --only mx8dense
INKLING_MX8DENSE_MIN_SPLIT_QR="${INKLING_MX8DENSE_MIN_SPLIT_QR:-}"  # optional hybrid 3-source ([q|rest] MXFP8 + k/v BF16 cuBLAS) cutoff
INKLING_MX8DENSE_MIN_SPLIT="${INKLING_MX8DENSE_MIN_SPLIT:-}"        # optional full 3-source MXFP8 cutoff
INKLING_MX8DENSE_MIN_OPROJ="${INKLING_MX8DENSE_MIN_OPROJ:-}"        # optional wo_ud MXFP8 cutoff
DFLASH_CTX8="${DFLASH_CTX8:-0}"                    # ruled out on SM120 (b12x MXFP8 2.5x slower than BF16 on 1.8 TB/s GDDR7); keep 0
DFLASH_AUX_GRAPH="${DFLASH_AUX_GRAPH:-0}"          # ruled out on SM120 (-8% c1 code, -16% c1 reasoning); keep 0
DFLASH_FUSED_ACCEPT="${DFLASH_FUSED_ACCEPT:-0}"    # ruled out on SM120 for bs<=16 (Triton sparse-q 4.6-21x slower than dense); keep 0
DFLASH_FUSED_MIN_BS="${DFLASH_FUSED_MIN_BS:-16}"   # smallest batch served if DFLASH_FUSED_ACCEPT=1
INKLING_PADX="${INKLING_PADX:-0}"                  # opt-in ONLY for c9+ padded graphs (adds 192 MoE mask kernels/step at MAX_RUNNING_REQUESTS=4)
INKLING_MOE2_MXFP8="${INKLING_MOE2_MXFP8:-12289-24576@2304x1152:tile_m=128,tile_n=128}"  # SM120-swept bit-exact +13.1% w2 @ T~2048; stock optimal elsewhere
INKLING_MOEFUSE_W2_MODE="${INKLING_MOEFUSE_W2_MODE:-auto}"  # auto (swap64<=2048, noswap<=5120, swap128>5120) | noswap | swap64 | swap128
INKLING_MOEFUSE_W13="${INKLING_MOEFUSE_W13:-0}"    # ruled out on SM120 (-10..-35% vs TMA w13 + fast_swiglu_quant_1152); keep 0
INKLING_PICO12_WK="${INKLING_PICO12_WK:-16}"       # 16=verified fastest on 188 SMs (2.55ms vs wk8 2.75ms vs wk4 3.10ms)
INKLING_PICO12_WO_MT="${INKLING_PICO12_WO_MT:-2}"  # 2=default (1 wave of 144 CTAs beats mt=1 at M=16 on 188 SMs), 1=force mt=1
INKLING_PICO12_STACK1_KV_MT="${INKLING_PICO12_STACK1_KV_MT:-2}"  # 2=verified bit-identical win on SM120 (-2.0us @ M=8, -4.1us @ M=16)
INKLING_PICO12_STACK1_FUSE="${INKLING_PICO12_STACK1_FUSE:-0}"    # ruled out on SM120 (35.4us vs 32.8us unfused kv_mt=2 at M=8); keep 0
INKLING_WIDE_SPLITK="${INKLING_WIDE_SPLITK:-}"                       # empty = SM120 narrow auto (qkvr M<=16: S=1, M=17..32: S=2; wo M=17..32: S=6; head: S=1)
INKLING_WIDE_MIN_M_KIND="${INKLING_WIDE_MIN_M_KIND:-qkvr=1}"         # qkvr=1 routes M=1..32 qkvr through SM120 narrow-kBN kernel (wo_ud M<=16 stays on pico12)
INKLING_WIDE_MAX_M_KIND="${INKLING_WIDE_MAX_M_KIND:-}"               # default qkvr=96,wo=32,head=256 (keeping wo=32 beats fallback at c4)
INKLING_WIDE_NARROW="${INKLING_WIDE_NARROW:-1}"                      # 1 = SM120 narrow-kBN + 2-kernel L2 split-K reduce (0 = stock wide128)
INKLING_DFLASH_PCOPY_MIN_CTX="${INKLING_DFLASH_PCOPY_MIN_CTX:-8192}"  # minimum prompt tokens before prompt-copy drafts activate
INKLING_DFLASH_TAIL_SNAPSHOTS="${INKLING_DFLASH_TAIL_SNAPSHOTS:-16}"    # 2x prefix-tail snapshots for 8 concurrent agents
DFCAP="${DFCAP:-}"                                 # opt-in verify cap policy (e.g. dfpolicy:/path/to/sm120.json or fixed:K)
INKLING_NOEXP="${INKLING_NOEXP:-0}"                # opt-in (requires DFCAP): 1 = skip MoE expert reads on capped dead verify rows
MM="${MM:-0}"                                      # opt-in (v2.9.8): 1 = multimodal image input on kv12s, 0 = text-only
MM_MAX_IMAGE_TOKENS="${MM_MAX_IMAGE_TOKENS:-16384}"
MM_INFLIGHT_TOKENS="${MM_INFLIGHT_TOKENS:-16384}"
# Optional profiling hooks (used by scripts/profile_nsys.sh; inert by default):
PROFILE_DIR="${PROFILE_DIR:-}"                     # host directory bind-mounted to /profiles
NSYS_CMD="${NSYS_CMD:-}"                           # e.g. "nsys profile ..." prepended to python3 -m sglang.launch_server
NSYS_HOST_DIR="${NSYS_HOST_DIR:-}"                 # optional host Nsight Systems root bind-mounted read-only at same path
DOCKER_PRIVILEGED="${DOCKER_PRIVILEGED:-0}"        # 1 = pass --privileged (needed only for hardware counters when RmProfilingAdminOnly=1)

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
# HOST is a comma-separated list of bind addresses and/or keywords, resolved on this machine at launch:
#   localhost -> 127.0.0.1
#   tailscale -> this node's Tailscale IPv4 (`tailscale ip -4`)
#   lan       -> IPv4 of the interface carrying the main-table default route
#   <IP>      -> used as-is
# e.g. HOST=tailscale,lan,localhost. Each address gets its own -p publish (avoid 0.0.0.0).
_resolve_bind_host() {
  local dev
  case "$1" in
    localhost|loopback) echo "127.0.0.1" ;;
    tailscale|ts)
      command -v tailscale >/dev/null 2>&1 && tailscale ip -4 2>/dev/null | head -n1 ;;
    lan)
      dev="$(ip -4 route show default 2>/dev/null | awk '{for (i = 1; i < NF; i++) if ($i == "dev") { print $(i + 1); exit }}')"
      [[ -n "$dev" ]] && ip -4 -o addr show dev "$dev" scope global 2>/dev/null | awk '{split($4, a, "/"); print a[1]; exit}' ;;
    *) echo "$1" ;;
  esac
}
PORT_ARGS=()
BIND_ADDRS=()
IFS=',' read -r -a _BIND_HOSTS <<< "$HOST"
for _h in "${_BIND_HOSTS[@]}"; do
  _h="${_h//[[:space:]]/}"
  [[ -n "$_h" ]] || continue
  _addr="$(_resolve_bind_host "$_h")"
  [[ -n "$_addr" ]] || { echo "Could not resolve HOST entry '$_h' to an IPv4 address" >&2; exit 1; }
  BIND_ADDRS+=("$_addr")
  PORT_ARGS+=(-p "${_addr}:${PORT}:30000")
done
[[ ${#PORT_ARGS[@]} -gt 0 ]] || { echo "HOST must contain at least one bind address" >&2; exit 1; }

docker run -d --name "$NAME" --restart "$RESTART_POLICY" \
  --gpus "$GPU_DEVICE" \
  --ipc=host \
  --shm-size 32g \
  "${HICACHE_ARGS[@]}" \
  "${PORT_ARGS[@]}" \
  -v "${MODEL_DIR}:/model:ro" \
  -v "${DFLASH2_DIR}:/draft:ro" \
  -v "${OVERLAY_DIR}:/opt/inkling-overlay:ro" \
  -v "${CACHE_DIR}:/root/.cache" \
  -e PYTHONPATH=/opt/inkling-overlay \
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
  -e INKLING_MX8DENSE="${INKLING_MX8DENSE:-all}" \
  -e INKLING_MOEFUSE="$INKLING_MOEFUSE" \
  -e INKLING_MOEFUSE_COMBINE_MIN_TOKENS="$INKLING_MOEFUSE_COMBINE_MIN_TOKENS" \
  -e INKLING_MOEFUSE_W2_MODE="$INKLING_MOEFUSE_W2_MODE" \
  -e INKLING_MOEFUSE_W13="$INKLING_MOEFUSE_W13" \
  -e INKLING_PFUSE=all \
  -e INKLING_PFUSE_HOIST=1 \
  -e INKLING_PFUSE_LOOP_NORM="${INKLING_PFUSE_LOOP_NORM:-fused}" \
  -e INKLING_PFUSE_STAGES1=2 \
  -e INKLING_PROLOGUE=1 \
  -e INKLING_PICO12=dense,lmhead,stack1 \
  -e INKLING_PICO12_WK="$INKLING_PICO12_WK" \
  -e INKLING_PICO12_WO_MT="$INKLING_PICO12_WO_MT" \
  -e INKLING_PICO12_STACK1_KV_MT="$INKLING_PICO12_STACK1_KV_MT" \
  -e INKLING_PICO12_STACK1_FUSE="$INKLING_PICO12_STACK1_FUSE" \
  -e INKLING_WIDE=dense,lmhead \
  -e INKLING_WIDE_SCOPE=verify \
  -e INKLING_CERT_HEAD=1 \
  -e INKLING_CERT_WIDE=1 \
  -e INKLING_MOE2=tiles \
  -e INKLING_MOE2_NVFP4="16-128@2304:swap_ab=1,tile_n=32,tile_k=256;769-1280@2304:swap_ab=1,tile_n=64,tile_k=256;1281-3072@2304:swap_ab=0,tile_n=128,tile_k=256;769-1792@1152:swap_ab=1,tile_n=64,tile_k=128;1793-3072@1152:swap_ab=1,tile_n=128,tile_k=128" \
  -e INKLING_MOE2_MXFP8="$INKLING_MOE2_MXFP8" \
  -e INKLING_SCODES=1 \
  -e INKLING_SCODES_MAX_TOKENS=768 \
  -e INKLING_DFLASH_BYTES=mx8,mx8w,hot8 \
  -e INKLING_DFLASH_HOT_N="${INKLING_DFLASH_HOT_N:-65536}" \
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
  "${OPT_ENV[@]}" \
  "${MM_ENV[@]}" \
  "${PROF_ARGS[@]}" \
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
    --cuda-graph-bs-prefill $PREFILL_GRAPH_BS \
    --enable-metrics \
    --enable-cache-report \
    "${EXTRA[@]}" \
    --host 0.0.0.0 \
    --port 30000 \
    "$@"

echo "Started $NAME on port ${PORT} bound to: ${BIND_ADDRS[*]} (first boot builds SM 120 CUDA extensions into ${CACHE_DIR}; subsequent boots reuse cache)."
