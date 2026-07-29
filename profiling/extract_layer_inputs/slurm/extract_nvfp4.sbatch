#!/bin/bash
# Site policy (account, partition, QOS, and log destination) is supplied by the
# executor, not embedded in this portable job.
#SBATCH -t 03:00:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --job-name=dz-nvfp4-rec
# NVFP4 per-layer operand record (10 real-data samples) for RTL energy modeling.
set -o pipefail

fatal() { echo "FATAL: $*" >&2; exit 2; }
STUDY="${WAM_STUDY_ROOT:-}"
ARTIFACT_ROOT="${WAM_ARTIFACT_ROOT:-}"
REPO="${DREAMZERO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
CKPT="${DREAMZERO_CHECKPOINT:-}"
DATASET_PATH="${DATASET_PATH:-}"
[[ -d "$REPO/profiling/extract_layer_inputs" ]] || fatal "DreamZero profiling directory is missing under DREAMZERO_ROOT"
[[ -n "$ARTIFACT_ROOT" ]] || fatal "set WAM_ARTIFACT_ROOT for generated artifacts"
[[ -d "$REPO/groot" ]] || fatal "set DREAMZERO_ROOT to the DreamZero source checkout"
[[ -d "$CKPT" ]] || fatal "set DREAMZERO_CHECKPOINT to the model checkpoint"
[[ -d "$DATASET_PATH" ]] || fatal "set DATASET_PATH to the calibration dataset"
EXTRACT_DIR="$REPO/profiling/extract_layer_inputs"
JOB_KEY="${SLURM_JOB_ID:-manual_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
OUT="${OUT:-$ARTIFACT_ROOT/traces/nvfp4_samples_${JOB_KEY}}"
mkdir -p "$OUT"

ulimit -s 8192
[[ -z "${WAM_UCX_NET_DEVICES:-}" ]] || export UCX_NET_DEVICES="$WAM_UCX_NET_DEVICES"
export HF_HOME="${HF_HOME:-$ARTIFACT_ROOT/cache/huggingface}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}" NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export ENABLE_TENSORRT=true
export DREAMZERO_ROOT="$REPO"
export DREAMZERO_CHECKPOINT="$CKPT"
export NUM_DIT_STEPS=4
export PYTHONHASHSEED="${SEED:-0}"
unset LOAD_TRT_ENGINE LOAD_REFILL_TRT_ENGINE LOAD_REFILL_NVFP4_ENGINE DZ_UNIFIED_ENGINE DZ_DUAL_REFILL_ENGINE

if [[ -n "${WAM_ENV_ACTIVATE:-}" ]]; then
  [[ -r "$WAM_ENV_ACTIVATE" ]] || fatal "WAM_ENV_ACTIVATE is not readable: $WAM_ENV_ACTIVATE"
  source "$WAM_ENV_ACTIVATE" || fatal "environment activation failed: $WAM_ENV_ACTIVATE"
fi
# Activation scripts may enable errexit and install an ERR trap in the caller.
# This job captures the authoritative recorder status explicitly.
set +e
set -o pipefail
trap - ERR
command -v python >/dev/null 2>&1 || fatal "python is unavailable after environment activation"
cd "$EXTRACT_DIR"

echo "==== $(date) host=$(hostname) OUT=$OUT"
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run --standalone --nproc_per_node=1 \
    extract_nvfp4_samples.py \
    --model-path "$CKPT" \
    --dataset-path "$DATASET_PATH" \
    --out-dir "$OUT" \
    --seed "${SEED:-0}" \
    --record-chunks ${RECORD_CHUNKS:-1 2} \
    --out-blocks ${OUT_BLOCKS:-0 20 39} \
    --calib-trajs "${CALIB_TRAJS:-1}"
RC=$?
# Diagnostics are informational and must not replace the saved recorder status.
du -sh "$OUT" "$OUT/weights" "$OUT/samples" 2>/dev/null || true
ls "$OUT/samples" 2>/dev/null || true
echo "ALL_STEPS_DONE rc=$RC"
exit $RC
