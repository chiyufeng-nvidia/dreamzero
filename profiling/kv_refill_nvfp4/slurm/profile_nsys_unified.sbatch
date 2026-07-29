#!/bin/bash
# Site policy (account, partition, QOS, and log destination) is supplied by the
# executor, not embedded in this portable job.
#SBATCH -t 03:00:00
#SBATCH --nodes=1
# The allocation requests four GPUs and exclusive access remains a site-level
# submission choice. Execution pins the two CFG ranks.
#SBATCH --gpus-per-node=4
#SBATCH --job-name=dz-prof-nsys-uni
#
# Nsight Systems profile of the current unified NVFP4 serve.  Warm-up and
# capture lengths below are ACTION chunks; test_client_AR.py sends one separate
# one-frame initialization inference before those chunks.
#
# Pinned-input release protocol:
#   * 8 warm-up action chunks = two complete 4-chunk cache/reset cycles.
#   * 12 captured action chunks = three complete cycles, beginning immediately
#     after a reset boundary.
# The content-addressed 552-frame input bundle is verified before launch and
# provides enough distinct frames for the full 8+12 protocol.
#
# _DZProfiler counts every inference, including the initialization request, so
# PROFILE_WARMUP is derived as 1 + WARMUP_ACTION_CHUNKS.  Capturing 12 chunks
# does not require warming up 12 chunks; the warm-up requirement is determined
# by graph/tactic initialization and coverage of the four-chunk state cycle.
# Set GPU_METRICS_DEVICES=cuda-visible when the cluster grants performance-
# counter permission; leave it at the default 'none' for the lowest-overhead
# timeline run.  Hardware metrics and timeline-derived active time are reported
# separately.
# Env block mirrors slurm/serve_unified.sbatch plus profiling annotations.
set -o pipefail

fatal() {
  echo "FATAL: $*" >&2
  exit 2
}

STUDY="${WAM_STUDY_ROOT:-}"
ARTIFACT_ROOT="${WAM_ARTIFACT_ROOT:-}"
REPO="${DREAMZERO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
CKPT="${DREAMZERO_CHECKPOINT:-}"
WAN_SNAPSHOT="${DREAMZERO_WAN_SNAPSHOT:-}"
TOKENIZER_SNAPSHOT="${DREAMZERO_TOKENIZER_SNAPSHOT:-}"
WAN_SNAPSHOT_EXPECTED_SHA256="${WAM_DREAMZERO_WAN_SNAPSHOT_SHA256:-}"
TOKENIZER_SNAPSHOT_EXPECTED_SHA256="${WAM_DREAMZERO_UMT5_TOKENIZER_SHA256:-}"
[[ -n "$STUDY" ]] || fatal "DreamZero profiling directory is missing under DREAMZERO_ROOT"
[[ -n "$ARTIFACT_ROOT" ]] || fatal "set WAM_ARTIFACT_ROOT for generated artifacts"
[[ -n "$REPO" ]] || fatal "set DREAMZERO_ROOT to the DreamZero source checkout"
[[ -n "$CKPT" ]] || fatal "set DREAMZERO_CHECKPOINT to the model checkpoint"
[[ -n "$WAN_SNAPSHOT" ]] || fatal "set DREAMZERO_WAN_SNAPSHOT to the bound Wan snapshot"
[[ -n "$TOKENIZER_SNAPSHOT" ]] || fatal "set DREAMZERO_TOKENIZER_SNAPSHOT to the bound UMT5 tokenizer snapshot"
[[ -d "$REPO/profiling/kv_refill_nvfp4" ]] || fatal "invalid DreamZero profiling checkout: $REPO"
[[ -d "$REPO/groot" ]] || fatal "invalid DREAMZERO_ROOT: $REPO"
[[ -d "$CKPT" ]] || fatal "invalid DREAMZERO_CHECKPOINT: $CKPT"
[[ -d "$WAN_SNAPSHOT" && ! -L "$WAN_SNAPSHOT" ]] || fatal "DREAMZERO_WAN_SNAPSHOT must be a materialized directory"
[[ -d "$TOKENIZER_SNAPSHOT" && ! -L "$TOKENIZER_SNAPSHOT" ]] || fatal "DREAMZERO_TOKENIZER_SNAPSHOT must be a materialized directory"
[[ "${HF_HUB_OFFLINE:-}" == "1" ]] || fatal "bound model inputs require HF_HUB_OFFLINE=1"
[[ "${TRANSFORMERS_OFFLINE:-}" == "1" ]] || fatal "bound model inputs require TRANSFORMERS_OFFLINE=1"
[[ "$WAN_SNAPSHOT_EXPECTED_SHA256" =~ ^[0-9a-f]{64}$ ]] || fatal "set WAM_DREAMZERO_WAN_SNAPSHOT_SHA256 to the reviewed tree digest"
[[ "$TOKENIZER_SNAPSHOT_EXPECTED_SHA256" =~ ^[0-9a-f]{64}$ ]] || fatal "set WAM_DREAMZERO_UMT5_TOKENIZER_SHA256 to the reviewed tree digest"
KV_DIR="$REPO/profiling/kv_refill_nvfp4"
ENGINE_MODE="${ENGINE_MODE:-v6}"
if [[ "$ENGINE_MODE" != "v6" ]]; then
  echo "FATAL: deployment golden requires ENGINE_MODE=v6 (got '$ENGINE_MODE')"
  exit 2
fi
ENGINE="${ENGINE:-}"
[[ -n "$ENGINE" ]] || fatal "set ENGINE to the v6 TensorRT engine to profile"
JOBID="${SLURM_JOB_ID:-manual_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
RUN_DIR="${RUN_DIR:-$ARTIFACT_ROOT/results/profile_nsys_unified_job${JOBID}}"
CACHE_ROOT="${WAM_CACHE_DIR:-$ARTIFACT_ROOT/cache/profile_nsys_unified_${JOBID}}"
mkdir -p "$RUN_DIR"
PORT=""
SERVER_PID=""
TARGET_PROCESSES_IDENTITY="$RUN_DIR/nsys_target_processes.json"
TARGET_PROCESSES_INTENT="$RUN_DIR/nsys_graceful_shutdown_intent.json"
TARGET_PROCESSES_SHUTDOWN="$RUN_DIR/nsys_target_shutdown.json"
TARGET_PROCESSES_CLEANUP="$RUN_DIR/nsys_target_cleanup.json"
EXIT_TARGET_GRACE_SECONDS=15
EXIT_WRAPPER_GRACE_SECONDS=15
source "$KV_DIR/profiling/bounded_process_shutdown.sh" || \
  fatal "failed to load bounded profiler-process shutdown helpers"

signal_exact_profile_targets() {
  local signal_name="$1"
  local output_path="$2"
  local signal_args=(
    --identity "$TARGET_PROCESSES_IDENTITY"
    --wrapper-pid "$SERVER_PID"
    --launcher-path "$KV_DIR/profiling/profile_launcher_unified.py"
    --port "$PORT"
    --rank-device "$RUN_DIR/rank_device_0.json"
    --rank-device "$RUN_DIR/rank_device_1.json"
    --expected-world-size 2
    --signal "$signal_name"
    --output "$output_path"
  )
  if [[ "$signal_name" == "USR1" ]]; then
    signal_args+=(--intent-output "$TARGET_PROCESSES_INTENT")
  fi
  python "$KV_DIR/profiling/profiler_target_processes.py" signal \
    "${signal_args[@]}"
}

cleanup() {
  local original_rc="$?" pid shutdown_rc target_signal_rc
  trap - EXIT
  if [[ -n "$SERVER_PID" ]]; then
    pid="$SERVER_PID"
    if [[ -n "$PORT" && -s "$TARGET_PROCESSES_IDENTITY" ]]; then
      signal_exact_profile_targets TERM "$TARGET_PROCESSES_CLEANUP"
      target_signal_rc=$?
      if (( target_signal_rc != 0 )); then
        echo "FATAL: EXIT cleanup refused to signal an unverified NSys target set" >&2
        if (( original_rc == 0 )); then
          original_rc=$target_signal_rc
        fi
      fi
    fi
    if wam_wait_and_reap_child_bounded "$pid" "$EXIT_TARGET_GRACE_SECONDS"; then
      SERVER_PID=""
    else
      wam_terminate_and_reap_child_bounded \
        "$pid" "$EXIT_WRAPPER_GRACE_SECONDS" "$EXIT_WRAPPER_GRACE_SECONDS"
      shutdown_rc=$?
      if (( shutdown_rc != 0 )); then
        echo "FATAL: NSys wrapper pid=$pid survived bounded EXIT cleanup " \
             "phase=$WAM_PROCESS_PHASE" >&2
        if (( original_rc == 0 )); then
          original_rc=$shutdown_rc
        fi
      fi
      SERVER_PID=""
    fi
  fi
  exit "$original_rc"
}
trap cleanup EXIT

CYCLE_ACTION_CHUNKS=4
INITIAL_INFERENCES=1
WARMUP_ACTION_CHUNKS="${WARMUP_ACTION_CHUNKS:-8}"
PROFILE_ACTION_CHUNKS="${PROFILE_ACTION_CHUNKS:-12}"
PROFILE_VIDEO_DIR="${PROFILE_VIDEO_DIR:-}"
[[ -n "$PROFILE_VIDEO_DIR" ]] || fatal "set PROFILE_VIDEO_DIR to the profiling input clip"
NSYS_CAPTURE_MODE="${NSYS_CAPTURE_MODE:-timing}"
for value_name in WARMUP_ACTION_CHUNKS PROFILE_ACTION_CHUNKS; do
  value="${!value_name}"
  if [[ ! "$value" =~ ^[0-9]+$ ]]; then
    echo "FATAL: $value_name must be a non-negative integer (got '$value')"
    exit 2
  fi
done
if (( WARMUP_ACTION_CHUNKS < CYCLE_ACTION_CHUNKS ||
      WARMUP_ACTION_CHUNKS % CYCLE_ACTION_CHUNKS != 0 )); then
  echo "FATAL: WARMUP_ACTION_CHUNKS must be a positive multiple of $CYCLE_ACTION_CHUNKS"
  exit 2
fi
if (( PROFILE_ACTION_CHUNKS < CYCLE_ACTION_CHUNKS ||
      PROFILE_ACTION_CHUNKS % CYCLE_ACTION_CHUNKS != 0 )); then
  echo "FATAL: PROFILE_ACTION_CHUNKS must be a positive multiple of $CYCLE_ACTION_CHUNKS"
  exit 2
fi
PROFILE_WARMUP_INFERENCES=$((INITIAL_INFERENCES + WARMUP_ACTION_CHUNKS))
PROFILE_ACTIVE_INFERENCES=$PROFILE_ACTION_CHUNKS
NUM_CLIENT_ACTION_CHUNKS=$((WARMUP_ACTION_CHUNKS + PROFILE_ACTION_CHUNKS))
CAPTURE_FIRST_ACTION_CHUNK=$WARMUP_ACTION_CHUNKS
CAPTURE_LAST_ACTION_CHUNK=$((WARMUP_ACTION_CHUNKS + PROFILE_ACTION_CHUNKS - 1))
REP_STEM="nsys_unified_${ENGINE_MODE}_w${WARMUP_ACTION_CHUNKS}a${PROFILE_ACTION_CHUNKS}"
PROFILE_GPU_DEVICES="${PROFILE_GPU_DEVICES:-0,1}"
if [[ ! "$PROFILE_GPU_DEVICES" =~ ^([^,[:space:]]+),([^,[:space:]]+)$ ||
      "${BASH_REMATCH[1]}" == "${BASH_REMATCH[2]}" ]]; then
  fatal "PROFILE_GPU_DEVICES must identify two distinct nvidia-smi selectors"
fi
GPU_METRICS_DEVICES="${GPU_METRICS_DEVICES:-none}"
GPU_METRICS_REQUESTED_DEVICES="$GPU_METRICS_DEVICES"
GPU_METRICS_FREQUENCY="${GPU_METRICS_FREQUENCY:-10000}"
[[ "$GPU_METRICS_FREQUENCY" =~ ^[1-9][0-9]*$ ]] || \
  fatal "GPU_METRICS_FREQUENCY must be a positive integer in Hz"
GPU_METRICS_REQUIRED="${GPU_METRICS_REQUIRED:-false}"
case "$GPU_METRICS_REQUIRED" in
  true|false) ;;
  *) fatal "GPU_METRICS_REQUIRED must be true or false" ;;
esac
GPU_METRICS_PROBE_STATUS="not-requested"
GPU_METRICS_REASON_CODE="gpu-metrics-devices-none"
GPU_METRICS_PROBE_NATIVE_RC="not-run"
GPU_METRICS_PROBE_REPORT_STATUS="not-requested"
GPU_METRICS_PROBE_VELOQ_RC="not-run"
GPU_METRICS_PROBE_CAPABILITY_STATUS="not-checked"
NSYS_DIAGNOSTIC_ROW_LIMIT=1000000
NSYS_DIAGNOSTIC_TOP_NODES=100
NSYS_METRIC_ARGS=()
case "$NSYS_CAPTURE_MODE" in
  timing)
    NSYS_TRACE_ARGS=(-t cuda,nvtx --sample=none --cpuctxsw=none)
    NSYS_CUDA_GRAPH_TRACE=graph
    ;;
  diagnostic)
    NSYS_TRACE_ARGS=(-t cuda,nvtx,cublas,osrt)
    NSYS_CUDA_GRAPH_TRACE=node
    ;;
  *) echo "FATAL: NSYS_CAPTURE_MODE=timing|diagnostic (got '$NSYS_CAPTURE_MODE')"; exit 2 ;;
esac

ulimit -s 8192
[[ -z "${WAM_UCX_NET_DEVICES:-}" ]] || export UCX_NET_DEVICES="$WAM_UCX_NET_DEVICES"
export HF_HOME="${HF_HOME:-$ARTIFACT_ROOT/cache/huggingface}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton" TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

# --- canonical deployment golden (also sourced by serve_unified.sbatch) ---
source "$KV_DIR/golden_deployment_env.sh" || exit $?
dreamzero_assert_golden_env || exit $?

# --- profiling knobs ---
export DZ_ANNOTATE=1 NVTX_STAGES=true
export PROFILE=nsys
export PROFILE_WARMUP=$PROFILE_WARMUP_INFERENCES
export PROFILE_ACTIVE=$PROFILE_ACTIVE_INFERENCES
export PROFILE_DIR="$RUN_DIR"
export PROFILE_RANGE_PREFIX=action_chunk
export PROFILE_INDEX_OFFSET=$INITIAL_INFERENCES
export PROFILE_GRACEFUL_SHUTDOWN_INTENT="$TARGET_PROCESSES_INTENT"
# The release/diagnostic NSys harness is deployment-faithful and must never
# inherit the single-rank NCU exception.
export PROFILE_EXPECTED_WORLD_SIZE=2

if [[ -n "${WAM_ENV_ACTIVATE:-}" ]]; then
  [[ -r "$WAM_ENV_ACTIVATE" ]] || fatal "WAM_ENV_ACTIVATE is not readable: $WAM_ENV_ACTIVATE"
  source "$WAM_ENV_ACTIVATE" || fatal "environment activation failed: $WAM_ENV_ACTIVATE"
fi
# Activation hooks may enable errexit or install an ERR trap.  This harness
# performs explicit native-return-code checks and owns its EXIT cleanup.
set +e
set -o pipefail
trap - ERR
trap cleanup EXIT
[[ "${DREAMZERO_WAN_SNAPSHOT:-}" == "$WAN_SNAPSHOT" ]] || fatal "environment activation changed DREAMZERO_WAN_SNAPSHOT"
[[ "${DREAMZERO_TOKENIZER_SNAPSHOT:-}" == "$TOKENIZER_SNAPSHOT" ]] || fatal "environment activation changed DREAMZERO_TOKENIZER_SNAPSHOT"
[[ "${WAM_DREAMZERO_WAN_SNAPSHOT_SHA256:-}" == "$WAN_SNAPSHOT_EXPECTED_SHA256" ]] || fatal "environment activation changed the Wan snapshot digest binding"
[[ "${WAM_DREAMZERO_UMT5_TOKENIZER_SHA256:-}" == "$TOKENIZER_SNAPSHOT_EXPECTED_SHA256" ]] || fatal "environment activation changed the tokenizer snapshot digest binding"
[[ "${HF_HUB_OFFLINE:-}" == "1" && "${TRANSFORMERS_OFFLINE:-}" == "1" ]] || fatal "environment activation disabled model-input offline mode"
command -v python >/dev/null 2>&1 || fatal "python is unavailable after environment activation"
NSYS="${WAM_NSYS_BIN:-}"
if [[ -z "$NSYS" ]]; then
  NSYS="$(command -v nsys || true)"
fi
[[ -n "$NSYS" && -x "$NSYS" ]] || fatal "set WAM_NSYS_BIN or put nsys on PATH"

# VeloQ opens .nsys-rep inputs by spawning `nsys export` itself.  Supplying an
# absolute executable to this capture script is therefore insufficient unless
# the same binary is also discoverable by that bare command name.  Prepend only
# the configured tool directory, verify the binding, and probe the exact export
# interface before paying the cost of model startup and capture.
NSYS_BIN_DIR="$(CDPATH= cd "$(dirname "$NSYS")" && pwd -P)" || \
  fatal "cannot resolve the configured NSys directory: $NSYS"
NSYS="$NSYS_BIN_DIR/$(basename "$NSYS")"
NSYS_REALPATH="$(realpath "$NSYS")" || \
  fatal "cannot resolve the configured NSys executable: $NSYS"
export PATH="$NSYS_BIN_DIR${PATH:+:$PATH}"
hash -r
VELOQ_NSYS="$(type -P nsys || true)"
[[ -n "$VELOQ_NSYS" && -x "$VELOQ_NSYS" ]] || \
  fatal "configured NSys executable is not discoverable as nsys for VeloQ"
[[ "$VELOQ_NSYS" -ef "$NSYS" ]] || \
  fatal "VeloQ would use a different nsys executable: configured=$NSYS visible=$VELOQ_NSYS"
VELOQ_NSYS="$(realpath "$VELOQ_NSYS")" || \
  fatal "cannot resolve the NSys executable visible to VeloQ"
if ! nsys export --help type >/dev/null 2>&1; then
  fatal "configured nsys does not provide the export interface required by VeloQ"
fi
NSYS="$NSYS_REALPATH"
VELOQ="${WAM_VELOQ:-}"
[[ -n "$VELOQ" && -x "$VELOQ" ]] || fatal "set WAM_VELOQ to the VeloQ executable"
cd "$REPO"
section() { printf '\n==== %s — %s ====\n' "$(date +%H:%M:%S)" "$1"; }

section "host/gpu/config"
hostname; nvidia-smi --query-gpu=index,name,memory.total --format=csv
echo "ENGINE_MODE=$ENGINE_MODE ENGINE=$ENGINE port=$PORT"
echo "golden_config=$DREAMZERO_GOLDEN_CONFIG_ID prompt_cache=$DZ_CACHE_PROMPT_EMBEDDINGS vae_compile=$DZ_COMPILE_VAE "\
"vae_warm=$DZ_WARM_VAE_COMPILE vae_trt=false seed_cudagraph=$DZ_SEED_CUDA_GRAPH"
echo "warmup_action_chunks=$WARMUP_ACTION_CHUNKS capture_action_chunks=$PROFILE_ACTION_CHUNKS"
echo "capture_client_chunks=${CAPTURE_FIRST_ACTION_CHUNK}..${CAPTURE_LAST_ACTION_CHUNK} profiler_indices=${PROFILE_WARMUP_INFERENCES}..$((PROFILE_WARMUP_INFERENCES + PROFILE_ACTIVE_INFERENCES - 1))"
echo "profile_gpu_devices=$PROFILE_GPU_DEVICES"
echo "gpu_metrics_requested_devices=$GPU_METRICS_REQUESTED_DEVICES gpu_metrics_frequency=$GPU_METRICS_FREQUENCY required=$GPU_METRICS_REQUIRED"
echo "capture_mode=$NSYS_CAPTURE_MODE cuda_graph_trace=$NSYS_CUDA_GRAPH_TRACE profile_video_dir=$PROFILE_VIDEO_DIR"
if [[ ! -f "$ENGINE" ]]; then
  echo "FATAL: engine not found: $ENGINE"
  exit 3
fi
ENGINE_SHA256="$(sha256sum "$ENGINE" | tee "$RUN_DIR/engine_sha256.txt" | awk '{print $1}')"
if [[ -n "${EXPECTED_ENGINE_SHA256:-}" ]]; then
  [[ "$EXPECTED_ENGINE_SHA256" =~ ^[0-9a-f]{64}$ ]] || \
    fatal "EXPECTED_ENGINE_SHA256 must be a lowercase SHA-256"
  [[ "$ENGINE_SHA256" == "$EXPECTED_ENGINE_SHA256" ]] || \
    fatal "engine sha256 mismatch: expected=$EXPECTED_ENGINE_SHA256 actual=$ENGINE_SHA256"
fi
: > "$RUN_DIR/source_sha256.txt"
while IFS= read -r -d '' source_file; do
  source_label="study:${source_file#"$STUDY/"}"
  source_sha="$(sha256sum "$source_file" | awk '{print $1}')" || exit 3
  printf '%s  %s\n' "$source_sha" "$source_label" >> "$RUN_DIR/source_sha256.txt"
done < <(
  find "$KV_DIR" -type f \( -name '*.py' -o -name '*.sh' -o -name '*.sbatch' \) -print0 | LC_ALL=C sort -z
)
for source_file in \
  "$STUDY/pyproject.toml" \
  "$STUDY/uv.lock" \
  "$STUDY/studies/dreamzero/study.toml"; do
  [[ -f "$source_file" ]] || continue
  source_sha="$(sha256sum "$source_file" | awk '{print $1}')" || exit 3
  printf '%s  study:%s\n' "$source_sha" "${source_file#"$STUDY/"}" >> "$RUN_DIR/source_sha256.txt"
done
while IFS= read -r -d '' source_file; do
  source_label="dreamzero:${source_file#"$REPO/"}"
  source_sha="$(sha256sum "$source_file" | awk '{print $1}')" || exit 3
  printf '%s  %s\n' "$source_sha" "$source_label" >> "$RUN_DIR/source_sha256.txt"
done < <(
  find "$REPO" \
    \( -type d \( -name .git -o -name .venv -o -name __pycache__ -o -name build -o -name dist \) -prune \) -o \
    \( -type f \( -name '*.py' -o -name '*.sh' -o -name '*.toml' -o -name '*.lock' \
       -o -name '*.cu' -o -name '*.cuh' -o -name '*.cc' -o -name '*.cpp' \
       -o -name '*.c' -o -name '*.h' -o -name '*.hpp' \) -print0 \) \
    | LC_ALL=C sort -z
)
SOURCE_BUNDLE_SHA256="$(sha256sum "$RUN_DIR/source_sha256.txt" | awk '{print $1}')"
if [[ ! -d "$PROFILE_VIDEO_DIR" ]]; then
  echo "FATAL: PROFILE_VIDEO_DIR not found: $PROFILE_VIDEO_DIR"
  exit 3
fi
PROFILE_INPUT_FILES=(
  "$PROFILE_VIDEO_DIR/exterior_image_1_left.mp4"
  "$PROFILE_VIDEO_DIR/exterior_image_2_left.mp4"
  "$PROFILE_VIDEO_DIR/wrist_image_left.mp4"
)
for input_file in "${PROFILE_INPUT_FILES[@]}"; do
  [[ -f "$input_file" ]] || { echo "FATAL: missing profiling input: $input_file" >&2; exit 3; }
done
PROFILE_INPUT_BUNDLE_SHA256="$(
  PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" python -m groot.vla.profiling.cli \
    artifact-digest --workspace "$STUDY" --artifact-id profile_clip \
    --path "$PROFILE_VIDEO_DIR" --output "$RUN_DIR/profile_input_digest.json"
)" || fatal "failed to compute the profile_clip digest"
CHECKPOINT_BUNDLE_SHA256="$(
  PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" python -m groot.vla.profiling.cli \
    artifact-digest --workspace "$STUDY" --artifact-id checkpoint --path "$CKPT" \
    --exclude 'tensorrt/**' --exclude '.cache/**' --exclude '.git/**' \
    --output "$RUN_DIR/checkpoint_digest.json"
)" || fatal "failed to compute the checkpoint digest"
WAN_SNAPSHOT_BUNDLE_SHA256="$(
  PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" python -m groot.vla.profiling.cli \
    artifact-digest --workspace "$STUDY" --artifact-id wan_base_snapshot \
    --path "$WAN_SNAPSHOT" --exclude '.cache/**' \
    --output "$RUN_DIR/wan_snapshot_digest.json"
)" || fatal "failed to compute the Wan snapshot digest"
TOKENIZER_SNAPSHOT_BUNDLE_SHA256="$(
  PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" python -m groot.vla.profiling.cli \
    artifact-digest --workspace "$STUDY" --artifact-id umt5_tokenizer_snapshot \
    --path "$TOKENIZER_SNAPSHOT" --exclude '.cache/**' \
    --output "$RUN_DIR/tokenizer_snapshot_digest.json"
)" || fatal "failed to compute the tokenizer snapshot digest"
[[ "$PROFILE_INPUT_BUNDLE_SHA256" =~ ^[0-9a-f]{64}$ ]] || \
  fatal "artifact-digest returned a malformed profile_clip SHA-256"
[[ "$CHECKPOINT_BUNDLE_SHA256" =~ ^[0-9a-f]{64}$ ]] || \
  fatal "artifact-digest returned a malformed checkpoint SHA-256"
[[ "$WAN_SNAPSHOT_BUNDLE_SHA256" =~ ^[0-9a-f]{64}$ ]] || \
  fatal "artifact-digest returned a malformed Wan snapshot SHA-256"
[[ "$TOKENIZER_SNAPSHOT_BUNDLE_SHA256" =~ ^[0-9a-f]{64}$ ]] || \
  fatal "artifact-digest returned a malformed tokenizer snapshot SHA-256"
PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" python - \
  "$STUDY" "$PROFILE_VIDEO_DIR" "$CKPT" "$WAN_SNAPSHOT" "$TOKENIZER_SNAPSHOT" \
  "$RUN_DIR/profile_input_digest.json" "$PROFILE_INPUT_BUNDLE_SHA256" \
  "$RUN_DIR/checkpoint_digest.json" "$CHECKPOINT_BUNDLE_SHA256" \
  "$RUN_DIR/wan_snapshot_digest.json" "$WAN_SNAPSHOT_BUNDLE_SHA256" \
  "$RUN_DIR/tokenizer_snapshot_digest.json" "$TOKENIZER_SNAPSHOT_BUNDLE_SHA256" <<'PY' || \
  fatal "controller artifact digest validation failed"
import json
import pathlib
import re
import sys

study, profile_path, checkpoint_path, wan_path, tokenizer_path = map(
    pathlib.Path, sys.argv[1:6]
)
from groot.vla.profiling.artifact_digest import validate_digest_document


def validate(path_arg, expected_id, expected_path, expected_sha):
    path = pathlib.Path(path_arg)
    payload = json.loads(path.read_text())
    document = validate_digest_document(payload, artifact_id=expected_id)
    if document.result.algorithm != "wam-tree-sha256-v1":
        raise SystemExit(f"{path}: unexpected digest algorithm")
    if document.result.sha256 != expected_sha or not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
        raise SystemExit(f"{path}: digest/stdout mismatch")
    portable_path = pathlib.PurePosixPath(document.path)
    if (study / portable_path).resolve(strict=True) != expected_path.resolve(strict=True):
        raise SystemExit(f"{path}: configured artifact does not match the job input")
    return document


profile = validate(
    sys.argv[6], "profile_clip", profile_path, sys.argv[7]
)
checkpoint = validate(
    sys.argv[8],
    "checkpoint",
    checkpoint_path,
    sys.argv[9],
)
wan = validate(sys.argv[10], "wan_base_snapshot", wan_path, sys.argv[11])
tokenizer = validate(
    sys.argv[12], "umt5_tokenizer_snapshot", tokenizer_path, sys.argv[13]
)
profile_files = {
    entry.path
    for entry in profile.result.entries
    if entry.type == "file"
}
required = {
    "exterior_image_1_left.mp4",
    "exterior_image_2_left.mp4",
    "wrist_image_left.mp4",
}
if not required.issubset(profile_files):
    raise SystemExit("profile_clip digest lacks the three required camera streams")
if not any(entry.type == "file" for entry in checkpoint.result.entries):
    raise SystemExit("checkpoint digest contains no files")
if not any(entry.type == "file" for entry in wan.result.entries):
    raise SystemExit("Wan snapshot digest contains no files")
if not any(entry.type == "file" for entry in tokenizer.result.entries):
    raise SystemExit("tokenizer snapshot digest contains no files")
PY

nvidia-smi -i "$PROFILE_GPU_DEVICES" \
  --query-gpu=name,memory.total,compute_cap,driver_version \
  --format=csv,noheader,nounits | LC_ALL=C sort > "$RUN_DIR/hardware_identity.txt" || \
  fatal "failed to capture comparable GPU identity"
[[ -s "$RUN_DIR/hardware_identity.txt" ]] || fatal "GPU identity is empty"
HARDWARE_BUNDLE_SHA256="$(sha256sum "$RUN_DIR/hardware_identity.txt" | awk '{print $1}')"
nvidia-smi -i "$PROFILE_GPU_DEVICES" \
  --query-gpu=index,name,uuid,driver_version --format=csv,noheader,nounits \
  > "$RUN_DIR/gpu_inventory.csv" || fatal "failed to capture GPU inventory"
python - "$RUN_DIR/gpu_inventory.csv" <<'PY' || \
  fatal "the two selected profiling devices are not distinct NVIDIA GB200 GPUs"
import csv
import pathlib
import sys

rows = [
    [cell.strip() for cell in row]
    for row in csv.reader(pathlib.Path(sys.argv[1]).read_text().splitlines())
    if row
]
if len(rows) != 2 or any(len(row) != 4 for row in rows):
    raise SystemExit(f"expected two four-column GPU inventory rows, got {rows!r}")
names = [row[1] for row in rows]
uuids = [row[2] for row in rows]
if any(not name.startswith("NVIDIA GB200") for name in names):
    raise SystemExit(f"expected NVIDIA GB200 devices, got {names!r}")
if len(set(uuids)) != 2 or any(not value.startswith("GPU-") for value in uuids):
    raise SystemExit(f"expected two distinct physical GPU UUIDs, got {uuids!r}")
PY

# GPU PM sampling is optional diagnostic evidence.  Probe the exact requested
# NSys metric settings before model startup.  If the site denies counters, an
# optional request is explicitly downgraded to not-captured; a required request
# fails closed.  A full capture that later fails still fails the job.
if [[ "$GPU_METRICS_REQUESTED_DEVICES" != "none" ]]; then
  GPU_METRICS_PROBE_DIR="$RUN_DIR/gpu_metrics_probe"
  mkdir -p "$GPU_METRICS_PROBE_DIR"
  GPU_METRICS_PROBE_REP="$GPU_METRICS_PROBE_DIR/probe.nsys-rep"
  GPU_METRICS_PROBE_SUMMARY="$GPU_METRICS_PROBE_DIR/veloq_summary.json"
  GPU_METRICS_PROBE_RESULT="$GPU_METRICS_PROBE_DIR/probe_result.env"
  GPU_METRICS_PROBE_STATUS="failed"
  GPU_METRICS_REASON_CODE="gpu-metrics-probe-failed"
  GPU_METRICS_PROBE_REPORT_STATUS="missing"

  # Let the child exit normally before the profiler duration limit.  A target
  # killed by --duration can still leave a valid-looking report while making
  # the native command nonzero, so preserve that return code independently.
  if CUDA_VISIBLE_DEVICES="$PROFILE_GPU_DEVICES" "$NSYS" profile \
      --duration=3 --sample=none --cpuctxsw=none -t cuda \
      --gpu-metrics-devices="$GPU_METRICS_REQUESTED_DEVICES" \
      --gpu-metrics-frequency="$GPU_METRICS_FREQUENCY" \
      --force-overwrite=true -o "$GPU_METRICS_PROBE_DIR/probe" \
      /bin/sleep 1 > "$GPU_METRICS_PROBE_DIR/probe.log" 2>&1; then
    GPU_METRICS_PROBE_NATIVE_RC=0
  else
    GPU_METRICS_PROBE_NATIVE_RC=$?
  fi
  printf '%s\n' "$GPU_METRICS_PROBE_NATIVE_RC" \
    > "$GPU_METRICS_PROBE_DIR/native_exit_code.txt"

  # A nonempty report is independently useful for capability diagnosis.  Run
  # VeloQ whenever the report exists, even when the native command was nonzero,
  # so optional PM failures retain evidence instead of short-circuiting here.
  if [[ -s "$GPU_METRICS_PROBE_REP" ]]; then
    GPU_METRICS_PROBE_REPORT_STATUS="nonempty"
    if "$VELOQ" nsys summary "$GPU_METRICS_PROBE_REP" \
        > "$GPU_METRICS_PROBE_SUMMARY"; then
      GPU_METRICS_PROBE_VELOQ_RC=0
    else
      GPU_METRICS_PROBE_VELOQ_RC=$?
    fi
    if [[ "$GPU_METRICS_PROBE_VELOQ_RC" == "0" &&
          -s "$GPU_METRICS_PROBE_SUMMARY" ]]; then
      if python - "$GPU_METRICS_PROBE_SUMMARY" <<'PY'
import json
import pathlib
import sys

payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
if "error" in payload:
    raise SystemExit(1)
capabilities = (
    payload.get("data", {})
    .get("auxiliary", {})
    .get("capabilities", {})
)
if capabilities.get("has_gpu_metrics") is not True:
    raise SystemExit(1)
PY
      then
        GPU_METRICS_PROBE_CAPABILITY_STATUS="available"
      else
        GPU_METRICS_PROBE_CAPABILITY_STATUS="unavailable"
      fi
    elif [[ "$GPU_METRICS_PROBE_VELOQ_RC" == "0" ]]; then
      GPU_METRICS_PROBE_CAPABILITY_STATUS="summary-empty"
    fi
  fi

  if [[ "$GPU_METRICS_PROBE_NATIVE_RC" == "0" &&
        "$GPU_METRICS_PROBE_REPORT_STATUS" == "nonempty" &&
        "$GPU_METRICS_PROBE_VELOQ_RC" == "0" &&
        "$GPU_METRICS_PROBE_CAPABILITY_STATUS" == "available" ]]; then
    GPU_METRICS_PROBE_STATUS="available"
    GPU_METRICS_REASON_CODE=""
  elif [[ "$GPU_METRICS_REQUIRED" == "true" ]]; then
    {
      echo "native_rc=$GPU_METRICS_PROBE_NATIVE_RC"
      echo "report_status=$GPU_METRICS_PROBE_REPORT_STATUS"
      echo "veloq_rc=$GPU_METRICS_PROBE_VELOQ_RC"
      echo "capability_status=$GPU_METRICS_PROBE_CAPABILITY_STATUS"
      echo "probe_status=$GPU_METRICS_PROBE_STATUS"
      echo "reason_code=$GPU_METRICS_REASON_CODE"
    } > "$GPU_METRICS_PROBE_RESULT"
    fatal "GPU metrics were required but the NSys permission/capability probe failed (see $GPU_METRICS_PROBE_DIR)"
  else
    GPU_METRICS_DEVICES="none"
    GPU_METRICS_PROBE_STATUS="not-captured"
    GPU_METRICS_REASON_CODE="gpu-metrics-probe-failed"
  fi
  {
    echo "native_rc=$GPU_METRICS_PROBE_NATIVE_RC"
    echo "report_status=$GPU_METRICS_PROBE_REPORT_STATUS"
    echo "veloq_rc=$GPU_METRICS_PROBE_VELOQ_RC"
    echo "capability_status=$GPU_METRICS_PROBE_CAPABILITY_STATUS"
    echo "probe_status=$GPU_METRICS_PROBE_STATUS"
    echo "reason_code=$GPU_METRICS_REASON_CODE"
  } > "$GPU_METRICS_PROBE_RESULT"
fi
if [[ "$GPU_METRICS_DEVICES" != "none" ]]; then
  NSYS_METRIC_ARGS+=("--gpu-metrics-devices=$GPU_METRICS_DEVICES")
  NSYS_METRIC_ARGS+=("--gpu-metrics-frequency=$GPU_METRICS_FREQUENCY")
fi
echo "gpu_metrics_actual_devices=$GPU_METRICS_DEVICES probe_status=$GPU_METRICS_PROBE_STATUS reason=${GPU_METRICS_REASON_CODE:-none}"

python "$KV_DIR/profiling/runtime_stack_identity.py" \
  > "$RUN_DIR/runtime_stack_identity.txt" || \
  fatal "failed to capture common runtime-stack identity"
[[ -s "$RUN_DIR/runtime_stack_identity.txt" ]] || \
  fatal "common runtime-stack identity is empty"
RUNTIME_STACK_SHA256="$(sha256sum "$RUN_DIR/runtime_stack_identity.txt" | awk '{print $1}')"

# Profiler and adapter identity is intentionally separate from the common
# runtime stack.  NSys and NCU versions must not make otherwise identical
# deployment runtimes look different to cross-profiler validation.
{
  printf 'profiler=nsys\n'
  "$NSYS" --version
  printf 'veloq_sha256=%s\n' "$(sha256sum "$VELOQ" | awk '{print $1}')"
  printf 'veloq_version=%s\n' "$("$VELOQ" --version 2>&1 | head -1)"
} | LC_ALL=C sort > "$RUN_DIR/software_identity.txt" || \
  fatal "failed to capture NSys/VeloQ profiler identity"
SOFTWARE_BUNDLE_SHA256="$(sha256sum "$RUN_DIR/software_identity.txt" | awk '{print $1}')"
AVAILABLE_ACTION_CHUNKS=$(python - "$PROFILE_VIDEO_DIR" <<'PY'
import cv2
import os
import sys

files = ("exterior_image_1_left.mp4", "exterior_image_2_left.mp4", "wrist_image_left.mp4")
counts = []
for name in files:
    path = os.path.join(sys.argv[1], name)
    cap = cv2.VideoCapture(path)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
    cap.release()
    if count <= 0:
        raise SystemExit(f"cannot read profiling video: {path}")
    counts.append(count)
total = min(counts)
print(max(0, (total - 24) // 24 + 1))
PY
) || exit 3
if (( AVAILABLE_ACTION_CHUNKS < NUM_CLIENT_ACTION_CHUNKS )); then
  echo "FATAL: videos provide $AVAILABLE_ACTION_CHUNKS distinct action chunks, but this run needs $NUM_CLIENT_ACTION_CHUNKS."
  echo "The pinned profile input bundle must provide enough distinct frames for the configured protocol; repair or replace the bound artifact."
  exit 3
fi
dreamzero_write_golden_manifest "$RUN_DIR/capture_manifest.txt"
{
  echo "provenance_schema=dreamzero.profile-comparability.v2"
  echo "run_id=$JOBID"
  echo "engine_sha256=$ENGINE_SHA256"
  echo "initial_inferences=$INITIAL_INFERENCES"
  echo "warmup_action_chunks=$WARMUP_ACTION_CHUNKS"
  echo "profile_action_chunks=$PROFILE_ACTION_CHUNKS"
  echo "profile_warmup_inferences=$PROFILE_WARMUP_INFERENCES"
  echo "profile_active_inferences=$PROFILE_ACTIVE_INFERENCES"
  echo "capture_client_action_chunks=${CAPTURE_FIRST_ACTION_CHUNK}..${CAPTURE_LAST_ACTION_CHUNK}"
  echo "outer_nvtx_ranges=action_chunk${CAPTURE_FIRST_ACTION_CHUNK}..action_chunk${CAPTURE_LAST_ACTION_CHUNK}"
  echo "gpu_hardware_class=NVIDIA GB200"
  echo "profile_gpu_devices=$PROFILE_GPU_DEVICES"
  echo "gpu_metrics_requested_devices=$GPU_METRICS_REQUESTED_DEVICES"
  echo "gpu_metrics_devices=$GPU_METRICS_DEVICES"
  echo "gpu_metrics_frequency=$GPU_METRICS_FREQUENCY"
  echo "gpu_metrics_required=$GPU_METRICS_REQUIRED"
  echo "gpu_metrics_probe_status=$GPU_METRICS_PROBE_STATUS"
  echo "gpu_metrics_reason_code=$GPU_METRICS_REASON_CODE"
  echo "gpu_metrics_probe_native_rc=$GPU_METRICS_PROBE_NATIVE_RC"
  echo "gpu_metrics_probe_report_status=$GPU_METRICS_PROBE_REPORT_STATUS"
  echo "gpu_metrics_probe_veloq_rc=$GPU_METRICS_PROBE_VELOQ_RC"
  echo "gpu_metrics_probe_capability_status=$GPU_METRICS_PROBE_CAPABILITY_STATUS"
  echo "nsys_capture_mode=$NSYS_CAPTURE_MODE"
  echo "cuda_graph_trace=$NSYS_CUDA_GRAPH_TRACE"
  echo "profile_video_dir=$PROFILE_VIDEO_DIR"
  echo "profile_input_bundle_sha256=$PROFILE_INPUT_BUNDLE_SHA256"
  echo "checkpoint_bundle_sha256=$CHECKPOINT_BUNDLE_SHA256"
  echo "wan_snapshot_bundle_sha256=$WAN_SNAPSHOT_BUNDLE_SHA256"
  echo "tokenizer_snapshot_bundle_sha256=$TOKENIZER_SNAPSHOT_BUNDLE_SHA256"
  echo "hardware_bundle_sha256=$HARDWARE_BUNDLE_SHA256"
  echo "runtime_stack_sha256=$RUNTIME_STACK_SHA256"
  echo "software_bundle_sha256=$SOFTWARE_BUNDLE_SHA256"
  echo "available_action_chunks=$AVAILABLE_ACTION_CHUNKS"
  echo "world_size=2"
  echo "launcher_expected_world_size=$PROFILE_EXPECTED_WORLD_SIZE"
  echo "source_bundle_sha256=$SOURCE_BUNDLE_SHA256"
  echo "dreamzero_git_commit=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || printf unavailable)"
} >> "$RUN_DIR/capture_manifest.txt"
echo "using $($NSYS --version | head -1)"

section "select free policy-server port"
PORT_SELECTION_ARGS=()
if [[ -n "${WAM_PROFILE_SERVER_PORT:-}" ]]; then
  PORT_SELECTION_ARGS+=(--requested-port "$WAM_PROFILE_SERVER_PORT")
fi
PORT="$(python "$KV_DIR/profiling/profile_server_readiness.py" \
  select-port "${PORT_SELECTION_ARGS[@]}")" || \
  fatal "cannot select a free policy-server port"
[[ "$PORT" =~ ^[0-9]+$ ]] || \
  fatal "port selector returned an invalid port: $PORT"
printf '%s\n' \
  "profile_server_port=$PORT" \
  "profile_server_health_path=/healthz" \
  >> "$RUN_DIR/capture_manifest.txt"
echo "selected policy-server port $PORT"

section "start 2-rank serve under nsys (capture-range=cudaProfilerApi)"
SERVER_LOG="$RUN_DIR/server.log"; : > "$SERVER_LOG"
LAUNCH=(python -m torch.distributed.run --standalone --nproc_per_node=2
  "$KV_DIR/profiling/profile_launcher_unified.py"
  --port "$PORT" --enable-dit-cache --model-path "$CKPT")
# nsys 2025.4.1 has no 'nccl' trace value; NCCL P2P arrives via NVTX plus
# ncclDevKernel_* kernels.  OS runtime tracing is reserved for diagnostic mode;
# timing mode disables CPU sampling/context-switch collection to reduce overhead.
CUDA_VISIBLE_DEVICES="$PROFILE_GPU_DEVICES" "$NSYS" profile \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  "${NSYS_TRACE_ARGS[@]}" --cuda-graph-trace="$NSYS_CUDA_GRAPH_TRACE" --force-overwrite true \
  "${NSYS_METRIC_ARGS[@]}" \
  -o "$RUN_DIR/$REP_STEM" \
  "${LAUNCH[@]}" >> "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
echo "server PID=$SERVER_PID log=$SERVER_LOG"

section "wait for policy health on port $PORT (<=1800s)"
TIMEOUT=1800; elapsed=0
while ! python "$KV_DIR/profiling/profile_server_readiness.py" probe \
    --port "$PORT" --timeout-seconds 2; do
  kill -0 "$SERVER_PID" 2>/dev/null || {
    echo "FATAL: server died"
    tail -150 "$SERVER_LOG"
    exit 1
  }
  (( elapsed >= TIMEOUT )) && {
    echo "FATAL: policy server health endpoint did not become ready"
    tail -150 "$SERVER_LOG"
    exit 1
  }
  sleep 5; elapsed=$((elapsed+5)); (( elapsed % 60 == 0 )) && echo "  [${elapsed}s] warming up..."
done
kill -0 "$SERVER_PID" 2>/dev/null || \
  fatal "profiler exited immediately after policy health became ready"
echo "policy server healthy after ${elapsed}s"
grep -m6 "\[unified\]\|\[mask-confirm\]\|dz_profile_unified" "$SERVER_LOG" || true

section "validate rank-to-device identity"
RANK_DEVICE_TIMEOUT=60
rank_device_waited=0
while [[ ! -s "$RUN_DIR/rank_device_0.json" ||
         ! -s "$RUN_DIR/rank_device_1.json" ]]; do
  kill -0 "$SERVER_PID" 2>/dev/null || {
    echo "FATAL: server died before rank/device identity was recorded"
    tail -150 "$SERVER_LOG"
    exit 1
  }
  (( rank_device_waited >= RANK_DEVICE_TIMEOUT )) && \
    fatal "rank/device identity was not recorded within ${RANK_DEVICE_TIMEOUT}s"
  sleep 2
  rank_device_waited=$((rank_device_waited + 2))
done
python - \
  "$RUN_DIR/rank_device_0.json" "$RUN_DIR/rank_device_1.json" \
  "$RUN_DIR/gpu_inventory.csv" "$RUN_DIR/rank_device_identity.json" <<'PY' || \
  fatal "rank/device identity validation failed"
import csv
import json
import pathlib
import sys

records = [json.loads(pathlib.Path(path).read_text()) for path in sys.argv[1:3]]
inventory_rows = [
    [cell.strip() for cell in row]
    for row in csv.reader(pathlib.Path(sys.argv[3]).read_text().splitlines())
    if row
]
inventory = {row[2]: row[1] for row in inventory_rows if len(row) == 4}
if sorted(record.get("rank") for record in records) != [0, 1]:
    raise SystemExit("rank records must identify ranks 0 and 1 exactly once")
for record in records:
    rank = record["rank"]
    if (
        record.get("schema_version") != 1
        or record.get("world_size") != 2
        or record.get("expected_world_size") != 2
        or record.get("local_rank") != rank
        or record.get("logical_cuda_device") != rank
        or not isinstance(record.get("pid"), int)
        or record["pid"] <= 0
    ):
        raise SystemExit(f"rank {rank} has invalid launch/device fields")
    name = record.get("device_name")
    uuid = record.get("gpu_uuid")
    if not isinstance(name, str) or not name.startswith("NVIDIA GB200"):
        raise SystemExit(f"rank {rank} is not running on NVIDIA GB200: {name!r}")
    if inventory.get(uuid) != name:
        raise SystemExit(
            f"rank {rank} device {uuid!r}/{name!r} is not in the selected inventory"
        )
if len({record["gpu_uuid"] for record in records}) != 2:
    raise SystemExit("the two CFG ranks selected the same physical GPU")
output = {
    "schema_version": 1,
    "hardware_class": "NVIDIA GB200",
    "world_size": 2,
    "ranks": sorted(records, key=lambda record: record["rank"]),
}
pathlib.Path(sys.argv[4]).write_text(
    json.dumps(output, indent=2, sort_keys=True) + "\n"
)
PY
RANK_DEVICE_IDENTITY_SHA256="$(
  sha256sum "$RUN_DIR/rank_device_identity.json" | awk '{print $1}'
)"
printf 'rank_device_identity_sha256=%s\n' "$RANK_DEVICE_IDENTITY_SHA256" \
  >> "$RUN_DIR/capture_manifest.txt"

section "bind exact NSys target process set to rank/device identity"
python "$KV_DIR/profiling/profiler_target_processes.py" capture \
  --wrapper-pid "$SERVER_PID" \
  --launcher-path "$KV_DIR/profiling/profile_launcher_unified.py" \
  --port "$PORT" \
  --rank-device "$RUN_DIR/rank_device_0.json" \
  --rank-device "$RUN_DIR/rank_device_1.json" \
  --expected-world-size 2 \
  --output "$TARGET_PROCESSES_IDENTITY" || \
  fatal "could not bind the exact two-rank target set below the NSys wrapper"
TARGET_PROCESSES_IDENTITY_SHA256="$(
  sha256sum "$TARGET_PROCESSES_IDENTITY" | awk '{print $1}'
)" || fatal "failed to hash the exact NSys target-process identity"
[[ "$TARGET_PROCESSES_IDENTITY_SHA256" =~ ^[0-9a-f]{64}$ ]] || \
  fatal "exact NSys target-process identity hash is invalid"
printf '%s\n' \
  "nsys_target_processes_sha256=$TARGET_PROCESSES_IDENTITY_SHA256" \
  "target_shutdown_policy=exact-pidfd-set-SIGUSR1-authorized-exit0" \
  >> "$RUN_DIR/capture_manifest.txt"

section "client --num-chunks $NUM_CLIENT_ACTION_CHUNKS (capture action chunks ${CAPTURE_FIRST_ACTION_CHUNK}..${CAPTURE_LAST_ACTION_CHUNK})"
python test_client_AR.py --port "$PORT" --num-chunks "$NUM_CLIENT_ACTION_CHUNKS" \
  --video-dir "$PROFILE_VIDEO_DIR" 2>&1 | tee "$RUN_DIR/client.log"
CLIENT_RC=${PIPESTATUS[0]}
if (( CLIENT_RC != 0 )); then
  echo "FATAL: profiling client failed with exit code $CLIENT_RC"
  exit 4
fi
CLIENT_ACTION_CHUNKS=$(grep -c "=== Chunk [0-9].*: frames" "$RUN_DIR/client.log" || true)
if (( CLIENT_ACTION_CHUNKS != NUM_CLIENT_ACTION_CHUNKS )); then
  echo "FATAL: client sent $CLIENT_ACTION_CHUNKS/$NUM_CLIENT_ACTION_CHUNKS requested action chunks"
  exit 4
fi
count_fixed_marker() {
  # Distributed ranks can append to the same log concurrently, placing two
  # complete markers on one physical line. Count occurrences, not lines.
  { grep -oF "$1" "$2" 2>/dev/null || true; } | wc -l | tr -d '[:space:]'
}
for rank in 0 1; do
  PROFILE_STOP_COUNT="$(
    count_fixed_marker "[profile] rank${rank} STOP " "$SERVER_LOG"
  )"
  if (( PROFILE_STOP_COUNT != 1 )); then
    echo "FATAL: profiler rank $rank emitted $PROFILE_STOP_COUNT/1 STOP markers"
    exit 5
  fi
done
PROMPT_CACHE_ENABLED_COUNT="$(count_fixed_marker '[prompt-cache] enabled' "$SERVER_LOG")"
PROMPT_CACHE_MISS_COUNT="$(count_fixed_marker '[prompt-cache] miss encoded' "$SERVER_LOG")"
PROMPT_CACHE_DISABLED_COUNT="$(count_fixed_marker '[prompt-cache] disabled' "$SERVER_LOG")"
if (( PROMPT_CACHE_ENABLED_COUNT != 2 || PROMPT_CACHE_MISS_COUNT != 2 ||
      PROMPT_CACHE_DISABLED_COUNT != 0 )); then
  echo "FATAL: prompt-cache runtime contract failed: enabled=$PROMPT_CACHE_ENABLED_COUNT misses=$PROMPT_CACHE_MISS_COUNT disabled=$PROMPT_CACHE_DISABLED_COUNT"
  exit 5
fi
if grep -qE '\[vae-compile\]|\[vae-trt\]|\[seed-cudagraph\]' "$SERVER_LOG"; then
  echo "FATAL: a non-golden VAE/seed backend initialized"
  exit 5
fi

section "graceful shutdown: authorize exact rank-bound SIGUSR1 exits, let nsys finalize"
signal_exact_profile_targets USR1 "$TARGET_PROCESSES_SHUTDOWN" || \
  fatal "exact NSys target-set validation/signaling failed; refusing pattern-based shutdown"
TARGET_PROCESSES_INTENT_SHA256="$(
  sha256sum "$TARGET_PROCESSES_INTENT" | awk '{print $1}'
)" || fatal "failed to hash the NSys graceful-shutdown intent"
[[ "$TARGET_PROCESSES_INTENT_SHA256" =~ ^[0-9a-f]{64}$ ]] || \
  fatal "NSys graceful-shutdown intent hash is invalid"
TARGET_PROCESSES_SHUTDOWN_SHA256="$(
  sha256sum "$TARGET_PROCESSES_SHUTDOWN" | awk '{print $1}'
)" || fatal "failed to hash the exact NSys target shutdown receipt"
[[ "$TARGET_PROCESSES_SHUTDOWN_SHA256" =~ ^[0-9a-f]{64}$ ]] || \
  fatal "exact NSys target shutdown receipt hash is invalid"
printf '%s\n' \
  "nsys_graceful_shutdown_intent_sha256=$TARGET_PROCESSES_INTENT_SHA256" \
  "nsys_target_shutdown_sha256=$TARGET_PROCESSES_SHUTDOWN_SHA256" \
  >> "$RUN_DIR/capture_manifest.txt"
NSYS_FINALIZE_TIMEOUT=600
NSYS_FINALIZE_TERM_GRACE_SECONDS=60
NSYS_FINALIZE_KILL_GRACE_SECONDS=30
finalize_waited=0
while wam_process_active "$SERVER_PID" && (( finalize_waited < NSYS_FINALIZE_TIMEOUT )); do
  sleep 5
  finalize_waited=$((finalize_waited + 5))
  (( finalize_waited % 60 == 0 )) && echo "  [${finalize_waited}s] waiting for nsys report finalization..."
done
if wam_process_active "$SERVER_PID"; then
  echo "FATAL: nsys did not finalize within ${NSYS_FINALIZE_TIMEOUT}s"
  if ! wam_terminate_and_reap_child_bounded \
      "$SERVER_PID" \
      "$NSYS_FINALIZE_TERM_GRACE_SECONDS" \
      "$NSYS_FINALIZE_KILL_GRACE_SECONDS"; then
    echo "FATAL: nsys wrapper survived bounded TERM/KILL finalization " \
         "phase=$WAM_PROCESS_PHASE" >&2
  fi
  SERVER_PID=""
  exit 10
fi
if ! wam_wait_and_reap_child_bounded "$SERVER_PID" 0; then
  fatal "nsys wrapper became active again before its guarded reap"
fi
NSYS_RC="$WAM_PROCESS_CHILD_RC"
SERVER_PID=""
if (( NSYS_RC != 0 )); then
  echo "FATAL: nsys wrapper exited with status $NSYS_RC"
  exit 10
fi
for rank in 0 1; do
  AUTHORIZED_EXIT_COUNT="$(
    count_fixed_marker \
      "[profile-process] rank=${rank} authorized graceful SIGUSR1 exit0" \
      "$SERVER_LOG"
  )"
  if (( AUTHORIZED_EXIT_COUNT != 1 )); then
    fatal "profiler rank $rank emitted $AUTHORIZED_EXIT_COUNT/1 authorized SIGUSR1 exit markers"
  fi
done
printf '%s\n' \
  "nsys_wrapper_native_rc=$NSYS_RC" \
  "authorized_sigusr1_exit_markers=2" \
  >> "$RUN_DIR/capture_manifest.txt"

REP="$RUN_DIR/$REP_STEM.nsys-rep"
section "in-job harvest: nsys stats"
if [[ -f "$REP" ]]; then
  if ! "$VELOQ" nsys summary "$REP" > "$RUN_DIR/veloq_summary.json"; then
    echo "FATAL: VeloQ NSys summary failed" >&2
    exit 6
  fi
  [[ -s "$RUN_DIR/veloq_summary.json" ]] || \
    fatal "VeloQ NSys summary is empty"
  if ! "$VELOQ" nsys slices "$REP" \
      --name-regex '^action_chunk[0-9]+$' --all-devices \
      --sort start:asc --limit "$NSYS_DIAGNOSTIC_ROW_LIMIT" --format json \
      > "$RUN_DIR/veloq_action_slices.json"; then
    fatal "VeloQ action-slice export failed"
  fi
  [[ -s "$RUN_DIR/veloq_action_slices.json" ]] || \
    fatal "VeloQ action-slice export is empty"
  ACTION_SLICES_SHA256="$(
    sha256sum "$RUN_DIR/veloq_action_slices.json" | awk '{print $1}'
  )"
  printf 'action_slices_sha256=%s\n' "$ACTION_SLICES_SHA256" \
    >> "$RUN_DIR/capture_manifest.txt"
  if [[ "$NSYS_CAPTURE_MODE" == "diagnostic" ]]; then
    section "diagnostic VeloQ evidence (row-complete, all-device)"
    python - \
      "$RUN_DIR/nsys_diagnostic_query_contract.json" \
      "$NSYS_DIAGNOSTIC_ROW_LIMIT" "$NSYS_DIAGNOSTIC_TOP_NODES" \
      "$GPU_METRICS_DEVICES" "$RUN_DIR/veloq_summary.json" <<'PY' || \
      fatal "failed to write the diagnostic query contract"
import json
import pathlib
import sys

output = pathlib.Path(sys.argv[1])
row_limit = int(sys.argv[2])
top_nodes = int(sys.argv[3])
gpu_enabled = sys.argv[4] != "none"
summary = json.loads(pathlib.Path(sys.argv[5]).read_text())
if "error" in summary:
    raise SystemExit("VeloQ summary contains an error envelope")
capabilities = (
    summary.get("data", {})
    .get("auxiliary", {})
    .get("capabilities", {})
)
if (
    capabilities.get("has_graph_nodes") is not True
    or capabilities.get("has_graph_trace") is not False
):
    raise SystemExit(
        "diagnostic graph-node fallback requires "
        "has_graph_nodes=true and has_graph_trace=false"
    )
queries = {
    "action_windows": [
        "nsys", "slices", "TRACE",
        "--name-regex", "^action_chunk[0-9]+$", "--all-devices",
        "--sort", "start:asc", "--limit", str(row_limit), "--format", "json",
    ],
    "concurrency": [
        "nsys", "concurrency", "TRACE", "--all-devices",
        "--limit", str(row_limit), "--format", "json",
    ],
    "gaps": [
        "nsys", "gaps", "TRACE", "--scope", "device", "--all-devices",
        "--min-duration", "1ns", "--sort", "start:asc",
        "--limit", str(row_limit), "--format", "json",
    ],
    "memcpy": [
        "nsys", "search", "TRACE", "--type", "memcpy", "--all-devices",
        "--with-nvtx", "--sort", "start:asc", "--limit", str(row_limit),
        "--format", "json",
    ],
    "memset": [
        "nsys", "search", "TRACE", "--type", "memset", "--all-devices",
        "--with-nvtx", "--sort", "start:asc", "--limit", str(row_limit),
        "--format", "json",
    ],
    "graph_nodes": [
        "nsys", "search", "TRACE", "--type", "graph_node", "--all-devices",
        "--sort", "start:asc", "--limit", str(row_limit), "--format", "json",
    ],
    "gpu_metrics": [
        "nsys", "metrics", "TRACE", "--type", "gpu",
        "--sort", "name:asc", "--limit", str(row_limit), "--format", "json",
    ],
}
payload = {
    "schema_version": 2,
    "row_limit": row_limit,
    "graph_top_nodes_limit": top_nodes,
    "gpu_metrics_enabled": gpu_enabled,
    "graph_replay_policy": "node-search-fallback",
    "queries": queries,
}
output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY
    run_diagnostic_query() {
      local output="$1"
      shift
      if ! "$VELOQ" "$@" > "$RUN_DIR/$output"; then
        fatal "VeloQ diagnostic query failed: $*"
      fi
      [[ -s "$RUN_DIR/$output" ]] || \
        fatal "VeloQ diagnostic query produced empty output: $output"
    }
    run_diagnostic_query veloq_diagnostic_concurrency.json \
      nsys concurrency "$REP" --all-devices \
      --limit "$NSYS_DIAGNOSTIC_ROW_LIMIT" --format json
    run_diagnostic_query veloq_diagnostic_gaps.json \
      nsys gaps "$REP" --scope device --all-devices --min-duration 1ns \
      --sort start:asc --limit "$NSYS_DIAGNOSTIC_ROW_LIMIT" --format json
    run_diagnostic_query veloq_diagnostic_memcpy.json \
      nsys search "$REP" --type memcpy --all-devices --with-nvtx \
      --sort start:asc --limit "$NSYS_DIAGNOSTIC_ROW_LIMIT" --format json
    run_diagnostic_query veloq_diagnostic_memset.json \
      nsys search "$REP" --type memset --all-devices --with-nvtx \
      --sort start:asc --limit "$NSYS_DIAGNOSTIC_ROW_LIMIT" --format json
    # VeloQ 0.4.1 graph-replays requires graph-trace columns that are absent
    # from node-mode traces. Retain complete node rows and qualify replay
    # grouping as unavailable in the normalized diagnostic record.
    run_diagnostic_query veloq_diagnostic_graph_nodes.json \
      nsys search "$REP" --type graph_node --all-devices --sort start:asc \
      --limit "$NSYS_DIAGNOSTIC_ROW_LIMIT" --format json
    if [[ "$GPU_METRICS_DEVICES" != "none" ]]; then
      # VeloQ 0.4.1 metrics is trace-wide and does not accept --all-devices.
      run_diagnostic_query veloq_diagnostic_gpu_metrics.json \
        nsys metrics "$REP" --type gpu --sort name:asc \
        --limit "$NSYS_DIAGNOSTIC_ROW_LIMIT" --format json
    fi
    if ! (
      cd "$STUDY"
      PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" \
      python -m groot.vla.profiling.nsys_diagnostics \
        --diagnostic-dir "$RUN_DIR" \
        --output "$RUN_DIR/nsys_diagnostics.json"
    ); then
      fatal "diagnostic NSys evidence normalization failed"
    fi
    [[ -s "$RUN_DIR/nsys_diagnostics.json" ]] || \
      fatal "normalized diagnostic NSys evidence is empty"
  fi
  for R in nvtx_kern_sum nvtx_sum cuda_gpu_kern_sum cuda_gpu_sum; do
    "$NSYS" stats --report "$R" --format csv --force-export=true "$REP" \
      > "$RUN_DIR/${R}.csv" 2>> "$RUN_DIR/harvest.err" \
      && echo "  $R.csv: $(wc -l < "$RUN_DIR/${R}.csv") lines" \
      || echo "  $R FAILED (see harvest.err)"
  done
  if [[ -s "$RUN_DIR/nvtx_kern_sum.csv" && -s "$RUN_DIR/nvtx_sum.csv" &&
        -s "$RUN_DIR/cuda_gpu_kern_sum.csv" ]]; then
    RANK0_PID=$(sed -nE 's/.*\[profile-process\] rank=0 pid=([0-9]+).*/\1/p' "$SERVER_LOG" | head -1)
    if [[ -z "$RANK0_PID" ]]; then
      echo "FATAL: could not recover rank-0 PID from profile launcher log"
      exit 7
    fi
    if ! (
      cd "$RUN_DIR"
      NSYS_CAPTURE_MODE="$NSYS_CAPTURE_MODE" RANK0_PID="$RANK0_PID" \
        EXPECTED_PROFILE_CHUNKS="$PROFILE_ACTION_CHUNKS" \
        EXPECTED_FIRST_ACTION_CHUNK="$CAPTURE_FIRST_ACTION_CHUNK" \
        EXPECTED_PROFILE_PIDS=2 \
        EXPECTED_PROMPT_CACHE_HITS_ONLY=1 \
        python "$KV_DIR/profiling/analyze_nsys_unified.py"
    ) > "$RUN_DIR/analysis.md"; then
      echo "FATAL: NSys analysis/outer-range validation failed"
      exit 8
    fi
    echo "analysis.md: $(wc -l < "$RUN_DIR/analysis.md") lines"
  else
    echo "FATAL: required NSys CSV exports are missing"
    exit 6
  fi
else
  echo "NO .nsys-rep produced; server log tail:"; tail -100 "$SERVER_LOG"
  exit 9
fi

section "engine layer-info dump (shape contract)"
CUDA_VISIBLE_DEVICES=0 python "$KV_DIR/profiling/dump_engine_layerinfo.py" \
  "$ENGINE" > "$RUN_DIR/engine_layerinfo.json" 2> "$RUN_DIR/engine_layerinfo.err" \
  && echo "engine_layerinfo.json: $(wc -c < "$RUN_DIR/engine_layerinfo.json") bytes" \
  || { echo "FATAL: layer-info dump failed:"; tail -5 "$RUN_DIR/engine_layerinfo.err"; exit 10; }

section "artifacts"
ls -lh "$RUN_DIR" | grep -vE "triton_cache|inductor_cache" || true
echo "Client request timings are retained in client.log for transport diagnostics only;"
echo "the final request includes cudaProfilerStop/report-flush overhead and is not inference latency."
echo "DONE_NSYS_UNIFIED -> $RUN_DIR"
