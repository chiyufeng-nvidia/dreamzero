#!/bin/bash
# Site policy (account, partition, QOS, and log destination) is supplied by the
# executor, not embedded in this portable job.
#SBATCH -t 01:30:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --job-name=dz-trace
# DiT layer-trace extraction (weights + activations + outputs, refill & denoise)
# followed by distribution analysis figures.
# Env knobs: MODE=direct|dataset, DATASET_PATH, CHUNKS, KV_LEN, RAW_BLOCKS ("0 1 20 39")
set -o pipefail

fatal() { echo "FATAL: $*" >&2; exit 2; }
STUDY="${WAM_STUDY_ROOT:-}"
ARTIFACT_ROOT="${WAM_ARTIFACT_ROOT:-}"
REPO="${DREAMZERO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
CKPT="${DREAMZERO_CHECKPOINT:-}"
[[ -d "$REPO/profiling/extract_layer_inputs" ]] || fatal "DreamZero profiling directory is missing under DREAMZERO_ROOT"
[[ -n "$ARTIFACT_ROOT" ]] || fatal "set WAM_ARTIFACT_ROOT for generated artifacts"
[[ -d "$REPO/groot" ]] || fatal "set DREAMZERO_ROOT to the DreamZero source checkout"
[[ -d "$CKPT" ]] || fatal "set DREAMZERO_CHECKPOINT to the model checkpoint"
EXTRACT_DIR="$REPO/profiling/extract_layer_inputs"
MODE="${MODE:-direct}"
[[ "$MODE" == direct || "$MODE" == dataset ]] || fatal "MODE must be direct or dataset"
JOB_KEY="${SLURM_JOB_ID:-manual_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
OUT="${OUT:-$ARTIFACT_ROOT/traces/${MODE}_${JOB_KEY}}"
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
unset LOAD_TRT_ENGINE LOAD_REFILL_TRT_ENGINE LOAD_REFILL_NVFP4_ENGINE DZ_UNIFIED_ENGINE

if [[ -n "${WAM_ENV_ACTIVATE:-}" ]]; then
  [[ -r "$WAM_ENV_ACTIVATE" ]] || fatal "WAM_ENV_ACTIVATE is not readable: $WAM_ENV_ACTIVATE"
  source "$WAM_ENV_ACTIVATE" || fatal "environment activation failed: $WAM_ENV_ACTIVATE"
fi
# Activation scripts may enable errexit and install an ERR trap in the caller.
# This job captures the two authoritative Python statuses explicitly.
set +e
set -o pipefail
trap - ERR
command -v python >/dev/null 2>&1 || fatal "python is unavailable after environment activation"
cd "$EXTRACT_DIR"

EXTRA=()
if [[ "$MODE" == "dataset" ]]; then
    [[ -d "${DATASET_PATH:-}" ]] || fatal "dataset mode requires DATASET_PATH"
    EXTRA=(--dataset-path "$DATASET_PATH" --chunks "${CHUNKS:-5}")
fi

echo "==== $(date) host=$(hostname) MODE=$MODE OUT=$OUT"
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run --standalone --nproc_per_node=1 \
    extract_dit_traces.py \
    --model-path "$CKPT" \
    --out-dir "$OUT" \
    --mode "$MODE" \
    --seed "${SEED:-0}" \
    --kv-len "${KV_LEN:-2640}" \
    --raw-blocks ${RAW_BLOCKS:-0 1 20 39} \
    "${EXTRA[@]}"
RC=$?
if [[ $RC -ne 0 ]]; then echo "FATAL: extraction failed rc=$RC"; exit $RC; fi

echo "==== analysis"
python analyze_traces.py --trace-dir "$OUT" --fig-dir "$OUT/figures"
RC=$?
# Diagnostics are informational and must not replace the saved analysis status.
ls -la "$OUT" "$OUT/figures" 2>/dev/null | head -40 || true
du -sh "$OUT/raw" "$OUT/weights" 2>/dev/null || true
echo "ALL_STEPS_DONE rc=$RC"
exit $RC
