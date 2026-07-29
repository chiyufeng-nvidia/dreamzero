#!/bin/bash
# Site policy (account, partition, QOS, and log destination) is supplied by the
# executor, not embedded in this portable job.
#SBATCH -t 01:30:00
#SBATCH --nodes=1
# The allocation requests four GPUs; execution pins the single validation rank.
#SBATCH --gpus-per-node=4
#SBATCH --job-name=dz-uni-golden
# Golden acceptance test for a unified engine build.
# This direct wrapper/component gate intentionally uses one rank; the mandatory
# serving_sim.sbatch gate separately exercises deployed two-rank CFG behavior.
# Env: ENGINE=<path to .trt> (required), GOLDEN_MODE=v6 (default)|unified|refill_v5.
# Optional threshold overrides: MAX_REFILL_KV_RELRMSE (default .16),
# MAX_REFILL_LAYER_KV_RELRMSE (default .75),
# MAX_DENOISE_PRODUCTION_RELRMSE (default .10), MAX_DENOISE_EAGER_RELRMSE
# (default .75), MAX_VIDEO_EXCESS_VS_PRODUCTION (default .02). Acceptance
# always covers all runtime KV prefixes and 3 seeds.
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
ENGINE="${ENGINE:?set ENGINE=<path to unified .trt>}"
[[ -s "$ENGINE" ]] || fatal "engine missing or empty: $ENGINE"
JOB_KEY="${SLURM_JOB_ID:-manual_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
OUT="${OUT:-$ARTIFACT_ROOT/results/golden_${JOB_KEY}}"
mkdir -p "$OUT"

ulimit -s 8192
[[ -z "${WAM_UCX_NET_DEVICES:-}" ]] || export UCX_NET_DEVICES="$WAM_UCX_NET_DEVICES"
export HF_HOME="${HF_HOME:-$ARTIFACT_ROOT/cache/huggingface}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}" NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export ENABLE_TENSORRT=true
export DREAMZERO_ROOT="$REPO"
export DREAMZERO_CHECKPOINT="$CKPT"
export NUM_DIT_STEPS=4 DYNAMIC_CACHE_SCHEDULE=false
unset LOAD_TRT_ENGINE LOAD_REFILL_TRT_ENGINE LOAD_REFILL_NVFP4_ENGINE \
      DZ_UNIFIED_ENGINE DZ_DUAL_REFILL_ENGINE DZ_UNIFIED_V6_ENGINE

if [[ -n "${WAM_ENV_ACTIVATE:-}" ]]; then
  [[ -r "$WAM_ENV_ACTIVATE" ]] || fatal "WAM_ENV_ACTIVATE is not readable: $WAM_ENV_ACTIVATE"
  source "$WAM_ENV_ACTIVATE" || fatal "environment activation failed: $WAM_ENV_ACTIVATE"
fi
command -v python >/dev/null 2>&1 || fatal "python is unavailable after environment activation"
cd "$KV_DIR"

MODE_ARG=""
PRODUCTION_ARGS=()
MAX_VIDEO_EXCESS_VS_PRODUCTION="${MAX_VIDEO_EXCESS_VS_PRODUCTION:-0.02}"
case "${GOLDEN_MODE:-v6}" in
  unified)   MODE_ARG="" ;;
  refill_v5) MODE_ARG="--refill-v5" ;;
  v6)        MODE_ARG="--unified-v6" ;;
  *) echo "bad GOLDEN_MODE=${GOLDEN_MODE}"; exit 2 ;;
esac
if [[ "${GOLDEN_MODE:-v6}" != "refill_v5" ]]; then
  [[ -s "${PRODUCTION_ENGINE:-}" ]] || fatal "set PRODUCTION_ENGINE for the production-reference gate"
  PRODUCTION_ARGS=(
    --production-engine "$PRODUCTION_ENGINE"
    --require-production-reference
  )
fi

echo "==== $(date) host=$(hostname) engine=$ENGINE mode=${GOLDEN_MODE:-v6}"
sha256sum "$ENGINE"
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run --standalone --nproc_per_node=1 \
    golden_unified.py $MODE_ARG \
    --model-path "$CKPT" \
    --engine-path "$ENGINE" \
    "${PRODUCTION_ARGS[@]}" \
    --refill-kv-lens 880 2640 4400 \
    --denoise-kv-lens 880 2640 4400 6160 \
    --seeds 0 1 2 \
    --max-refill-kv-relrmse "${MAX_REFILL_KV_RELRMSE:-0.60}" \
    --max-refill-layer-kv-relrmse "${MAX_REFILL_LAYER_KV_RELRMSE:-0.75}" \
    --max-denoise-production-relrmse "${MAX_DENOISE_PRODUCTION_RELRMSE:-0.10}" \
    --max-denoise-eager-relrmse "${MAX_DENOISE_EAGER_RELRMSE:-0.75}" \
    --max-video-excess-vs-production "$MAX_VIDEO_EXCESS_VS_PRODUCTION" \
    --out-json "$OUT/golden_unified.json"
RC=$?
echo "golden exit code: $RC"
echo "ALL_STEPS_DONE rc=$RC"
exit $RC
