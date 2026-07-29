#!/bin/bash
# Site policy (account, partition, QOS, and log destination) is supplied by the
# executor, not embedded in this portable job.
#SBATCH -t 04:00:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --job-name=dz-uni-build
# Unified NVFP4 engine: quantize+export ONNX (with liveness audit), then TRT build.
#   Step 1 (~30 min): ModelOpt NVFP4 quantize (lnfix deny-list) + unified ONNX export
#   Step 2 (~20-60 min): TRT 10.13 build, weakly-typed + FP16/BF16/FP8 flags
# Env knobs:
#   CALIBRATION_DATASET=/path/to/droid_lerobot   real-data calibration (required for v6)
#   KV_MIN=880|0   engine profile floor (880 = production default; 0 = legacy
#                  profile experiment, not a current-wrapper seed path)
#   VARIANT=a0     tag appended to the engine filename
#   EXPORT_MODE=unified|refill_v5|v6   graph to export (v6 = dynamic-register,
#                                      exact semantics both phases)
#   REUSE_ONNX=true + ONNX_BUNDLE_SHA256=<sha256>  add an expected-digest check
#                                      to an already inventoried run-local bundle
set -o pipefail

fatal() { echo "FATAL: $*" >&2; exit 2; }
STUDY="${WAM_STUDY_ROOT:-}"
ARTIFACT_ROOT="${WAM_ARTIFACT_ROOT:-}"
REPO="${DREAMZERO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
CKPT="${DREAMZERO_CHECKPOINT:-}"
[[ -d "$REPO/profiling/kv_refill_nvfp4" ]] || fatal "DreamZero profiling directory is missing under DREAMZERO_ROOT"
[[ -n "$ARTIFACT_ROOT" ]] || fatal "set WAM_ARTIFACT_ROOT for generated artifacts"
[[ -d "$REPO/groot" ]] || fatal "set DREAMZERO_ROOT to the DreamZero source checkout"
[[ -d "$CKPT" ]] || fatal "set DREAMZERO_CHECKPOINT to the model checkpoint"
KV_DIR="$REPO/profiling/kv_refill_nvfp4"
JOB_KEY="${SLURM_JOB_ID:-manual_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
[[ "$JOB_KEY" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || \
    fatal "unsafe build job identity: $JOB_KEY"
REQUESTED_ONNX="${ONNX:-}"
REQUESTED_ENGINE="${ENGINE:-}"
UNIDIR="${UNIFIED_ARTIFACT_DIR:-$ARTIFACT_ROOT/engines/unified}"
KV_MIN="${KV_MIN:-880}"
VARIANT="${VARIANT:-v6calib}"
EXPORT_MODE="${EXPORT_MODE:-v6}"
CALIB_TRAJS="${CALIB_TRAJS:-2}"
[[ "$CALIB_TRAJS" =~ ^[1-9][0-9]*$ ]] || \
    fatal "CALIB_TRAJS must be a positive integer (got '$CALIB_TRAJS')"
# Each export gets its OWN subdirectory: the >2GB fp4 weights live in a
# class-named external-data file (CausalWanModel.onnx_data) that every proto in
# a directory shares — a second export into the same dir silently clobbers the
# weights out from under earlier protos (adversarial review 2026-07-13).
case "$EXPORT_MODE" in
  unified)   MODE_FLAG="";             ONNX="$UNIDIR/exp_${VARIANT}/WanModel_unified_nvfp4.onnx"
             ENGINE="$UNIDIR/WanModel_unified_nvfp4_${VARIANT}.trt" ;;
  refill_v5) MODE_FLAG="--refill-only"; ONNX="$UNIDIR/exp_${VARIANT}/WanModel_refill_${VARIANT}.onnx"
             ENGINE="$UNIDIR/WanModel_refill_${VARIANT}.trt" ;;
  v6)        MODE_FLAG="--unified-v6";  ONNX="$UNIDIR/exp_${VARIANT}/WanModel_unified_${VARIANT}.onnx"
             ENGINE="$UNIDIR/WanModel_unified_${VARIANT}.trt" ;;
  *) echo "bad EXPORT_MODE=$EXPORT_MODE"; exit 2 ;;
esac
[[ -z "$REQUESTED_ONNX" ]] || ONNX="$REQUESTED_ONNX"
[[ -z "$REQUESTED_ENGINE" ]] || ENGINE="$REQUESTED_ENGINE"
RUN_DIR="${RUN_DIR:-${OUT:-$(dirname "$ENGINE")}}"
MANUAL_RUN_DIR="$UNIDIR"
CACHE_ROOT="${WAM_CACHE_DIR:-$ARTIFACT_ROOT/cache/export_build_unified_${JOB_KEY}}"
if [[ "$EXPORT_MODE" == "v6" && -z "${CALIBRATION_DATASET:-}" ]]; then
    echo "FATAL: current-golden v6 export requires CALIBRATION_DATASET" >&2
    exit 2
fi
if [[ -n "${CALIBRATION_DATASET:-}" && ! -d "$CALIBRATION_DATASET" ]]; then
    fatal "CALIBRATION_DATASET is not a directory: $CALIBRATION_DATASET"
fi

ulimit -s 8192
[[ -z "${WAM_UCX_NET_DEVICES:-}" ]] || export UCX_NET_DEVICES="$WAM_UCX_NET_DEVICES"
export HF_HOME="${HF_HOME:-$ARTIFACT_ROOT/cache/huggingface}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}" NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

export ENABLE_TENSORRT=true
export DREAMZERO_ROOT="$REPO"
export DREAMZERO_CHECKPOINT="$CKPT"
unset LOAD_TRT_ENGINE LOAD_REFILL_TRT_ENGINE LOAD_REFILL_NVFP4_ENGINE \
      DZ_UNIFIED_ENGINE DZ_DUAL_REFILL_ENGINE DZ_UNIFIED_V6_ENGINE

if [[ -n "${WAM_ENV_ACTIVATE:-}" ]]; then
  [[ -r "$WAM_ENV_ACTIVATE" ]] || fatal "WAM_ENV_ACTIVATE is not readable: $WAM_ENV_ACTIVATE"
  source "$WAM_ENV_ACTIVATE" || fatal "environment activation failed: $WAM_ENV_ACTIVATE"
fi
command -v python >/dev/null 2>&1 || fatal "python is unavailable after environment activation"
cd "$KV_DIR"
python -m py_compile profiling/build_attempt_lifecycle.py || \
    fatal "build retry lifecycle helper does not compile"
python profiling/build_attempt_lifecycle.py prepare-build-outputs \
    --artifact-root "$ARTIFACT_ROOT" \
    --run-dir "$RUN_DIR" \
    --onnx-path "$ONNX" \
    --engine-path "$ENGINE" \
    --export-mode "$EXPORT_MODE" \
    --variant "$VARIANT" \
    --kv-min "$KV_MIN" \
    --manual-run-dir "$MANUAL_RUN_DIR" || \
    fatal "build outputs cannot be prepared safely"
ARTIFACT_ROOT="$(realpath -e -- "$ARTIFACT_ROOT")" || \
    fatal "cannot resolve prepared artifact root: $ARTIFACT_ROOT"
MANUAL_RUN_DIR="$(realpath -m -- "$MANUAL_RUN_DIR")" || \
    fatal "cannot resolve declared manual build directory: $MANUAL_RUN_DIR"
RUN_DIR="$(realpath -e -- "$RUN_DIR")" || \
    fatal "cannot resolve prepared build RUN_DIR: $RUN_DIR"
ONNX="$(realpath -m -- "$ONNX")" || \
    fatal "cannot resolve prepared ONNX path: $ONNX"
ENGINE="$(realpath -m -- "$ENGINE")" || \
    fatal "cannot resolve prepared engine path: $ENGINE"

section() { printf '\n==== %s — %s ====\n' "$(date +%H:%M:%S)" "$1"; }
section "host / versions"
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
python -c "import tensorrt as trt; print('TRT', trt.__version__)"
python -c "import modelopt; print('ModelOpt', modelopt.__version__)"

# ── Step 1: quantize + export ───────────────────────────────────────────────────
section "Step 1: NVFP4 quantize + unified ONNX export"
ONNX_INVENTORY="$RUN_DIR/onnx_sha256.txt"
FRESH_ONNX_INVENTORY="$RUN_DIR/.onnx_inventory.current.${JOB_KEY}"
[[ ! -e "$FRESH_ONNX_INVENTORY" && ! -L "$FRESH_ONNX_INVENTORY" ]] || \
    fatal "fresh ONNX inventory path already exists: $FRESH_ONNX_INVENTORY"
write_onnx_inventory() {
    local output="$1"
    (set -o noclobber; : > "$output") || return 3
    while IFS= read -r -d '' onnx_file; do
        onnx_file_sha="$(sha256sum "$onnx_file" | awk '{print $1}')" || return 3
        printf '%s  %s\n' "$onnx_file_sha" "$(basename "$onnx_file")" \
            >> "$output"
    done < <(
        find "$(dirname "$ONNX")" -maxdepth 1 -type f \
            ! -name 'onnx_sha256*' ! -name '.onnx_inventory*' \
            ! -name build_manifest.env \
            ! -name '*.trt' ! -name '*.trt.*' ! -name '*.sha256' -print0 \
            | LC_ALL=C sort -z
    )
    [[ -s "$output" ]] || return 3
}

if [[ -f "$ONNX" ]]; then
    write_onnx_inventory "$FRESH_ONNX_INVENTORY" || \
        fatal "failed to inventory the existing ONNX bundle"
    actual_onnx_bundle_sha="$(sha256sum "$FRESH_ONNX_INVENTORY" | awk '{print $1}')"
    if [[ -e "$ONNX_INVENTORY" || -L "$ONNX_INVENTORY" ]]; then
        [[ -f "$ONNX_INVENTORY" && ! -L "$ONNX_INVENTORY" ]] || \
            fatal "run-local ONNX inventory is not a regular file"
        cmp -s "$ONNX_INVENTORY" "$FRESH_ONNX_INVENTORY" || \
            fatal "existing ONNX bundle does not match the immutable run-local inventory"
        if [[ "${REUSE_ONNX:-false}" == "true" ]]; then
            [[ "${ONNX_BUNDLE_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] || \
                fatal "ONNX_BUNDLE_SHA256 must be a lowercase SHA-256 for explicit reuse"
            [[ "$actual_onnx_bundle_sha" == "$ONNX_BUNDLE_SHA256" ]] || \
                fatal "existing ONNX bundle digest does not match ONNX_BUNDLE_SHA256"
        fi
        rm -f -- "$FRESH_ONNX_INVENTORY" || \
            fatal "failed to remove fresh ONNX verification inventory"
        echo "Automatically resuming content-verified run-local ONNX bundle $ONNX ($actual_onnx_bundle_sha)"
    else
        fatal "retry lifecycle admitted an ONNX bundle without its immutable run-local inventory"
    fi
else
    [[ ! -e "$ONNX_INVENTORY" && ! -L "$ONNX_INVENTORY" ]] || \
        fatal "refusing to overwrite stale ONNX inventory without an ONNX bundle"
    DATASET_ARGS=()
    if [[ -n "${CALIBRATION_DATASET:-}" ]]; then
        DATASET_ARGS=(
            --dataset-path "$CALIBRATION_DATASET"
            --num-calibration-trajs "$CALIB_TRAJS"
        )
        echo "Calibration: real DROID data from $CALIBRATION_DATASET"
    else
        echo "Calibration: dummy inputs (legacy non-v6 experiment only)."
    fi
    CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run --standalone --nproc_per_node=1 \
        quantize_export_unified.py $MODE_FLAG \
        --model-path "$CKPT" \
        --onnx-path "$ONNX" \
        "${DATASET_ARGS[@]}"
    RC=$?
    if [[ $RC -ne 0 ]]; then echo "FATAL: export failed (rc=$RC)"; exit $RC; fi
    write_onnx_inventory "$FRESH_ONNX_INVENTORY" || \
        fatal "failed to inventory the newly exported ONNX bundle"
    ln -- "$FRESH_ONNX_INVENTORY" "$ONNX_INVENTORY" || \
        fatal "refusing to replace an ONNX inventory published concurrently"
    rm -f -- "$FRESH_ONNX_INVENTORY" || \
        fatal "failed to remove fresh ONNX inventory after publication"
fi
ONNX_BUNDLE_ACTUAL_SHA256="$(sha256sum "$ONNX_INVENTORY" | awk '{print $1}')"
ls -lh "$(dirname "$ONNX")" "$(dirname "$ENGINE")"

# ── Step 2: TRT build (root-cause recipe: weak typing + precision flags) ────────
section "Step 2: build unified TRT engine (KV_MIN=$KV_MIN)"
if [[ -f "$ENGINE" ]]; then
    echo "Engine already exists at $ENGINE — refusing to overwrite."; exit 3
fi
ENGINE_TMP="${ENGINE}.partial.${JOB_KEY}"
if [[ -e "$ENGINE_TMP" || -L "$ENGINE_TMP" ]]; then
    echo "FATAL: temporary engine path already exists: $ENGINE_TMP" >&2
    exit 3
fi
CUDA_VISIBLE_DEVICES=0 python build_engine_unified.py \
    --onnx-path "$ONNX" \
    --engine-path "$ENGINE_TMP" \
    --workspace-gib 64 \
    --kv-min "$KV_MIN"
RC=$?
if [[ $RC -ne 0 ]]; then echo "FATAL: build failed (rc=$RC)"; exit $RC; fi
if [[ ! -f "$ENGINE_TMP" || -L "$ENGINE_TMP" || ! -s "$ENGINE_TMP" ]]; then
    echo "FATAL: builder produced no nonempty regular engine at $ENGINE_TMP" >&2
    exit 3
fi
ENGINE_SHA256="$(sha256sum "$ENGINE_TMP" | awk '{print $1}')" || \
    fatal "failed to hash temporary engine"
if [[ -n "${EXPECTED_ENGINE_SHA256:-}" ]]; then
    [[ "$EXPECTED_ENGINE_SHA256" =~ ^[0-9a-f]{64}$ ]] || \
        fatal "EXPECTED_ENGINE_SHA256 must be a lowercase SHA-256"
    [[ "$ENGINE_SHA256" == "$EXPECTED_ENGINE_SHA256" ]] || \
        fatal "built engine digest mismatch: expected=$EXPECTED_ENGINE_SHA256 actual=$ENGINE_SHA256"
fi
ln -- "$ENGINE_TMP" "$ENGINE" || \
    fatal "refusing to replace an engine published concurrently"
rm -f -- "$ENGINE_TMP" || \
    fatal "failed to remove temporary engine after publication"

ENGINE_SIDECAR="$ENGINE.sha256"
ENGINE_SIDECAR_TMP="${ENGINE_SIDECAR}.partial.${JOB_KEY}"
[[ ! -e "$ENGINE_SIDECAR_TMP" && ! -L "$ENGINE_SIDECAR_TMP" ]] || \
    fatal "temporary engine sidecar already exists: $ENGINE_SIDECAR_TMP"
(set -o noclobber; printf '%s  %s\n' "$ENGINE_SHA256" "$ENGINE" > "$ENGINE_SIDECAR_TMP") || \
    fatal "failed to write temporary engine sidecar"
ln -- "$ENGINE_SIDECAR_TMP" "$ENGINE_SIDECAR" || \
    fatal "refusing to replace an engine sidecar published concurrently"
rm -f -- "$ENGINE_SIDECAR_TMP" || \
    fatal "failed to remove temporary engine sidecar after publication"

BUILD_MANIFEST="$RUN_DIR/build_manifest.env"
BUILD_MANIFEST_TMP="${BUILD_MANIFEST}.partial.${JOB_KEY}"
[[ ! -e "$BUILD_MANIFEST_TMP" && ! -L "$BUILD_MANIFEST_TMP" ]] || \
    fatal "temporary build manifest already exists: $BUILD_MANIFEST_TMP"
{
    printf 'run_id=%s\n' "$JOB_KEY"
    printf 'export_mode=%s\n' "$EXPORT_MODE"
    printf 'variant=%s\n' "$VARIANT"
    printf 'kv_min=%s\n' "$KV_MIN"
    printf 'onnx_sha256=%s\n' "$(sha256sum "$ONNX" | awk '{print $1}')"
    printf 'onnx_bundle_sha256=%s\n' "$ONNX_BUNDLE_ACTUAL_SHA256"
    printf 'engine_sha256=%s\n' "$ENGINE_SHA256"
} > "$BUILD_MANIFEST_TMP" || fatal "failed to write temporary build manifest"
ln -- "$BUILD_MANIFEST_TMP" "$BUILD_MANIFEST" || \
    fatal "refusing to replace a build manifest published concurrently"
rm -f -- "$BUILD_MANIFEST_TMP" || \
    fatal "failed to remove temporary build manifest after publication"
python profiling/build_attempt_lifecycle.py validate-complete-build \
    --artifact-root "$ARTIFACT_ROOT" \
    --run-dir "$RUN_DIR" \
    --onnx-path "$ONNX" \
    --engine-path "$ENGINE" \
    --export-mode "$EXPORT_MODE" \
    --variant "$VARIANT" \
    --kv-min "$KV_MIN" \
    --manual-run-dir "$MANUAL_RUN_DIR" || \
    fatal "published build outputs failed final content validation"
ls -lh "$(dirname "$ONNX")" "$(dirname "$ENGINE")"
echo "ALL_STEPS_DONE"
