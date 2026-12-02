#!/usr/bin/env bash
# Automated Nsight Systems (nsys) + PyTorch eager-kernel profiling pass for Inkling-2-Mini (sm_120).
#
# Reuses scripts/launch.sh so every SM120 v2 kernel/overlay knob stays 100% in sync with production.
# Captures steady-state CUDA-graph-node traces for decode and cold prefill, correlates 250 ms
# nvidia-smi power/clock/throttle telemetry, exports .nsys-rep -> .sqlite, and prints a concise
# Markdown Pareto report via bench/analyze_nsys.py.
#
# Usage:
#   ./scripts/profile_nsys.sh
#   SCENARIOS="c1_decode,prefill_117k" ./scripts/profile_nsys.sh
#   RESTART_PROD=0 PROFILE_OUT_DIR=/tmp/nsys-run ./scripts/profile_nsys.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

IMAGE="${IMAGE:-lmsysorg/sglang@sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de}"
PROD_NAME="${PROD_NAME:-inkling2-mini-sglang}"
PROF_NAME="${PROF_NAME:-inkling2-mini-nsys}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-thinkingmachines/Inkling-2-Mini}"

SCENARIOS="${SCENARIOS:-c1_decode,c4_decode,prefill_15k,prefill_117k}"
DECODE_STEPS="${DECODE_STEPS:-20}"
DECODE_START_STEP="${DECODE_START_STEP:-3}"
RUN_TORCH_EAGER="${RUN_TORCH_EAGER:-1}"
STOP_EXISTING="${STOP_EXISTING:-1}"
RESTART_PROD="${RESTART_PROD:-1}"
NSYS_GPU_METRICS="${NSYS_GPU_METRICS:-0}"   # 0 (default, uses 250ms nvidia-smi), 1 (enable --gpu-metrics-devices=all)
GPU_INDEX="${GPU_INDEX:-0}"
READY_TIMEOUT="${READY_TIMEOUT:-1200}"

STAMP="$(date +%Y%m%d-%H%M%S)"
PROFILE_OUT_DIR="${PROFILE_OUT_DIR:-$REPO_DIR/profiles/nsys-${STAMP}}"
mkdir -p "$PROFILE_OUT_DIR"
PROFILE_OUT_DIR="$(cd "$PROFILE_OUT_DIR" && pwd)"

echo "=== Inkling-2-Mini SM120 Nsight Systems Profiling Pass ==="
echo "Output dir : $PROFILE_OUT_DIR"
echo "Scenarios  : $SCENARIOS (torch_eager=$RUN_TORCH_EAGER)"

# 1. Environment & tool discovery (nsys / ncu / GPU counter permissions)
NSYS_MODE=""
NSYS_BIN=""
NSYS_HOST_DIR=""

NSYS_IN_IMG="$(docker run --rm --entrypoint bash "$IMAGE" -c \
  'command -v nsys || find /opt/nvidia /usr/local -maxdepth 5 -name nsys -type f 2>/dev/null | head -n 1' 2>/dev/null || true)"

if [[ -n "$NSYS_IN_IMG" ]]; then
  NSYS_MODE="image"
  NSYS_BIN="$NSYS_IN_IMG"
  echo "nsys found : inside container image ($NSYS_BIN)"
else
  HOST_NSYS="$(command -v nsys || find /opt/nvidia /usr/local -maxdepth 5 -name nsys -type f 2>/dev/null | head -n 1 || true)"
  if [[ -n "$HOST_NSYS" ]]; then
    NSYS_REAL="$(readlink -f "$HOST_NSYS")"
    NSYS_MODE="host"
    NSYS_BIN="$NSYS_REAL"
    # Mount the Nsight Systems root directory (parent of bin/) read-only at the same path
    NSYS_HOST_DIR="$(cd "$(dirname "$NSYS_REAL")/.." && pwd)"
    echo "nsys found : host ($NSYS_BIN), mounting $NSYS_HOST_DIR read-only"
  else
    echo "ERROR: nsys not found inside container image or on host." >&2
    echo "Install Nsight Systems CLI on Ubuntu/Debian x86_64 with:" >&2
    echo "  sudo apt-get update && sudo apt-get install -y nsight-systems-cli" >&2
    exit 1
  fi
fi

NCU_HOST="$(command -v ncu || find /opt/nvidia /usr/local -maxdepth 5 -name ncu -type f 2>/dev/null | head -n 1 || true)"
RM_ADMIN="$(grep -o 'RmProfilingAdminOnly: [01]' /proc/driver/nvidia/params 2>/dev/null || echo 'unknown')"
echo "ncu (host) : ${NCU_HOST:-not found on host} | driver counters: $RM_ADMIN"

# 2. Pause production container if running (a 96 GiB card cannot hold two 67 GiB instances)
PROD_WAS_RUNNING=0
if docker ps -q -f "name=^/${PROD_NAME}$" | grep -q .; then
  if [[ "$STOP_EXISTING" == "1" ]]; then
    echo "Pausing running production container '$PROD_NAME'..."
    docker stop -t 30 "$PROD_NAME" >/dev/null
    PROD_WAS_RUNNING=1
  else
    echo "WARNING: '$PROD_NAME' is running and STOP_EXISTING=0; ensure sufficient free VRAM." >&2
  fi
fi

# Remove stale temp profiling container if left behind from an interrupted run
docker rm -f "$PROF_NAME" >/dev/null 2>&1 || true

cleanup() {
  local rc=$?
  if docker ps -a -q -f "name=^/${PROF_NAME}$" | grep -q .; then
    docker rm -f "$PROF_NAME" >/dev/null 2>&1 || true
  fi
  if [[ "$PROD_WAS_RUNNING" == "1" && "$RESTART_PROD" == "1" ]]; then
    echo ""
    echo "Restoring production container '$PROD_NAME'..."
    docker start "$PROD_NAME" >/dev/null || echo "WARNING: failed to restart $PROD_NAME" >&2
  fi
  exit "$rc"
}
trap cleanup EXIT

# 3. Launch profiling container via scripts/launch.sh (100% config parity)
NSYS_FLAGS=(
  "$NSYS_BIN" profile
  --trace=cuda,nvtx,osrt
  --trace-fork-before-exec=true
  --cuda-graph-trace=node
  --capture-range=cudaProfilerApi
  --capture-range-end=repeat
  --force-overwrite=true
  -o /profiles/cap
)
if [[ "$NSYS_GPU_METRICS" == "1" ]]; then
  NSYS_FLAGS+=(--gpu-metrics-devices=all)
fi
NSYS_CMD_STR="${NSYS_FLAGS[*]}"

echo "Launching temporary profiling container '$PROF_NAME'..."
ADMIN_API_KEY="${ADMIN_API_KEY:-nsys-prof-$(date +%s)-$$}"
NAME="$PROF_NAME" \
RESTART_POLICY="no" \
HOST="$HOST" \
PORT="$PORT" \
PROFILE_DIR="$PROFILE_OUT_DIR" \
NSYS_HOST_DIR="$NSYS_HOST_DIR" \
NSYS_CMD="$NSYS_CMD_STR" \
  "$SCRIPT_DIR/launch.sh" --admin-api-key "$ADMIN_API_KEY"

# 4. Run workload scenarios (in a background-checked loop so container crashes surface fast)
WORKLOAD_ARGS=(
  --base-url "http://${HOST}:${PORT}"
  --model "$SERVED_MODEL_NAME"
  --admin-api-key "$ADMIN_API_KEY"
  --out-dir "$PROFILE_OUT_DIR"
  --scenarios "$SCENARIOS"
  --decode-steps "$DECODE_STEPS"
  --decode-start-step "$DECODE_START_STEP"
  --gpu-index "$GPU_INDEX"
  --ready-timeout "$READY_TIMEOUT"
)
if [[ "$RUN_TORCH_EAGER" == "1" ]]; then
  WORKLOAD_ARGS+=(--run-torch-eager)
fi

if ! python3 "$REPO_DIR/bench/profile_workload.py" "${WORKLOAD_ARGS[@]}"; then
  echo "" >&2
  echo "=== Profiling workload failed; tail of $PROF_NAME logs ===" >&2
  docker logs --tail 80 "$PROF_NAME" >&2 || true
  exit 1
fi

# 5. Cleanly stop profiling container so nsys flushes all deferred .nsys-rep captures
echo ""
echo "Stopping '$PROF_NAME' cleanly so nsys flushes .nsys-rep files (up to 120s)..."
docker logs --tail 25 "$PROF_NAME" > "$PROFILE_OUT_DIR/server_tail.log" 2>&1 || true
docker stop -t 120 "$PROF_NAME" >/dev/null
docker rm -f "$PROF_NAME" >/dev/null 2>&1 || true

# 6. Map cap*.nsys-rep -> <scenario>.nsys-rep in chronological capture order
python3 - "$PROFILE_OUT_DIR" "$SCENARIOS" <<'PY'
import re, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
scenarios = [s.strip() for s in sys.argv[2].split(",") if s.strip()]
caps = list(out_dir.glob("cap*.nsys-rep"))

def cap_key(p: Path):
    m = re.match(r"^cap(?:_(\d+))?\.nsys-rep$", p.name)
    idx = int(m.group(1)) if (m and m.group(1) is not None) else 0
    return (idx, p.stat().st_mtime)

caps.sort(key=cap_key)
print(f"Found {len(caps)} nsys capture(s): {[c.name for c in caps]}")
if not caps:
    sys.exit("ERROR: No cap*.nsys-rep files were flushed! Check server_tail.log.")
if len(caps) != len(scenarios):
    print(f"WARNING: expected {len(scenarios)} captures for {scenarios}, got {len(caps)}", file=sys.stderr)

for sc, cap in zip(scenarios, caps):
    dst = out_dir / f"{sc}.nsys-rep"
    cap.rename(dst)
    print(f"  {cap.name} -> {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)")
PY

# 7. Export each .nsys-rep -> .sqlite
echo ""
echo "Exporting .nsys-rep -> .sqlite..."
IFS=',' read -r -a SC_ARR <<< "$SCENARIOS"
for sc in "${SC_ARR[@]}"; do
  sc="$(echo "$sc" | xargs)"
  rep="$PROFILE_OUT_DIR/${sc}.nsys-rep"
  sq="$PROFILE_OUT_DIR/${sc}.sqlite"
  [[ -f "$rep" ]] || continue
  echo "  exporting ${sc}.nsys-rep..."
  if [[ "$NSYS_MODE" == "host" ]]; then
    "$NSYS_BIN" export --type=sqlite --force-overwrite=true -o "$sq" "$rep" >/dev/null
  else
    docker run --rm --entrypoint bash -v "${PROFILE_OUT_DIR}:/profiles" "$IMAGE" -c \
      "\"$NSYS_BIN\" export --type=sqlite --force-overwrite=true -o \"/profiles/${sc}.sqlite\" \"/profiles/${sc}.nsys-rep\"" >/dev/null
  fi
done

# 8. Analyze SQLite traces + GPU telemetry -> report.md & summary.json
echo ""
python3 "$REPO_DIR/bench/analyze_nsys.py" "$PROFILE_OUT_DIR"

# 9. Run overlay/tools/profile_eager.py on PyTorch trace if present
if [[ "$RUN_TORCH_EAGER" == "1" ]] && ls "$PROFILE_OUT_DIR"/torch/*.trace.json* >/dev/null 2>&1; then
  echo ""
  echo "=== Eager (Non-Graph) Kernel Attribution (overlay/tools/profile_eager.py) ==="
  python3 "$REPO_DIR/overlay/tools/profile_eager.py" "$PROFILE_OUT_DIR/torch" | tee "$PROFILE_OUT_DIR/eager_report.txt"
fi

echo ""
echo "=== Profiling Complete ==="
echo "Report : $PROFILE_OUT_DIR/report.md"
echo "JSON   : $PROFILE_OUT_DIR/summary.json"
echo "Traces : $PROFILE_OUT_DIR/*.nsys-rep"
