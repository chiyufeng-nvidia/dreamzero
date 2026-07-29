#!/bin/bash
# Site policy (account, partition, QOS, and log destination) is supplied by the
# executor, not embedded in this portable job.
#SBATCH -t 01:00:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --job-name=dz-uni-probe
# Semantic probe: bf16 eager, zeroed-register refill vs action=None reference.
# Gate for the whole unified effort; the DAG runs it first. See
# docs/methodology/golden-configuration.md and docs/methodology/kv-refill.md.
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
OUT="${OUT:-$ARTIFACT_ROOT/results/probe_${JOB_KEY}}"
CACHE_ROOT="${WAM_CACHE_DIR:-$ARTIFACT_ROOT/cache/probe_semantic_${JOB_KEY}}"
mkdir -p "$OUT"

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

# PROBE_V6=1 -> v6 exactness gate (dynamic-register torch forward vs both eager
# phases) instead of the zeroed-register soundness probe.
V6_FLAG=""
if [[ "${PROBE_V6:-0}" == "1" ]]; then V6_FLAG="--v6"; fi

echo "==== $(date) host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run --standalone --nproc_per_node=1 \
    semantic_probe.py $V6_FLAG \
    --model-path "$CKPT" \
    --kv-lens 880 2640 4400 \
    --seeds 0 1 \
    --out-json "$OUT/semantic_probe.json"
RC=$?
echo "probe exit code: $RC"
cat "$OUT/semantic_probe.json" 2>/dev/null | head -5
echo "ALL_STEPS_DONE rc=$RC"
exit $RC
