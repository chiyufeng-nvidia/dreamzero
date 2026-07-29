#!/bin/bash
# Site policy (account, partition, QOS, and log destination) is supplied by the
# executor, not embedded in this portable job.
#SBATCH -t 02:30:00
#SBATCH --nodes=1
# The allocation requests four GPUs; execution pins the two CFG ranks.
#SBATCH --gpus-per-node=4
#SBATCH --job-name=dz-servingsim
# Serving-sim integration gate: eager reference pass, then engine pass, then compare.
# Env: ENGINE=<path to .trt> (required), ENGINE_MODE=unified|v6|dual_refill.
# Optional: SERVING_SIM_CHUNKS (default 12), MAX_ACTION_RELRMSE (default .10),
# MAX_VIDEO_RELRMSE (default .75 — video is a cross-pass trajectory-divergence
# canary, not per-forward parity; see serving_sim.py).  Both passes use the
# deployed two-rank CFG topology and produce one release-gate record per rank.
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
ENGINE="${ENGINE:?set ENGINE=<path to .trt>}"
if [[ ! -s "$ENGINE" ]]; then
  echo "FATAL: engine missing or empty: $ENGINE"
  exit 2
fi
ENGINE_MODE="${ENGINE_MODE:-v6}"
SERVING_SIM_CHUNKS="${SERVING_SIM_CHUNKS:-12}"
SERVING_SIM_TORCH_SEED="${SERVING_SIM_TORCH_SEED:-123}"
if [[ ! "$SERVING_SIM_CHUNKS" =~ ^[0-9]+$ ]] || \
   (( SERVING_SIM_CHUNKS < 12 || SERVING_SIM_CHUNKS % 4 != 0 )); then
  echo "FATAL: SERVING_SIM_CHUNKS must be at least 12 and a multiple of 4"
  exit 2
fi
JOB_KEY="${SLURM_JOB_ID:-manual_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
OUT="${OUT:-$ARTIFACT_ROOT/results/servingsim_${JOB_KEY}}"
CACHE_ROOT="${WAM_CACHE_DIR:-$ARTIFACT_ROOT/cache/serving_sim_${JOB_KEY}}"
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
export NUM_DIT_STEPS=4
export DYNAMIC_CACHE_SCHEDULE=false
export DISABLE_TORCH_COMPILE=false
export DZ_CACHE_PROMPT_EMBEDDINGS=true
export DZ_PROMPT_CACHE_MAX_ENTRIES=8
export DZ_COMPILE_VAE=false
export DZ_WARM_VAE_COMPILE=false
export DZ_SEED_CUDA_GRAPH=false
unset LOAD_TRT_ENGINE LOAD_REFILL_TRT_ENGINE LOAD_REFILL_NVFP4_ENGINE \
      DZ_UNIFIED_ENGINE DZ_DUAL_REFILL_ENGINE DZ_UNIFIED_V6_ENGINE \
      DZ_VAE_T9_ENGINE DZ_VAE_T33_ENGINE

if [[ -n "${WAM_ENV_ACTIVATE:-}" ]]; then
  [[ -r "$WAM_ENV_ACTIVATE" ]] || fatal "WAM_ENV_ACTIVATE is not readable: $WAM_ENV_ACTIVATE"
  source "$WAM_ENV_ACTIVATE" || fatal "environment activation failed: $WAM_ENV_ACTIVATE"
fi
command -v python >/dev/null 2>&1 || fatal "python is unavailable after environment activation"
cd "$KV_DIR"

echo "==== $(date) host=$(hostname) engine=$ENGINE mode=$ENGINE_MODE"

echo "==== pass 1: eager reference ===="
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=2 \
    serving_sim.py --tag eager --out-dir "$OUT" --model-path "$CKPT" \
    --chunks "$SERVING_SIM_CHUNKS" --torch-seed "$SERVING_SIM_TORCH_SEED"
RC=$?
if [[ $RC -ne 0 ]]; then echo "FATAL: eager pass failed (rc=$RC)"; exit $RC; fi

echo "==== pass 2: engine ($ENGINE_MODE) ===="
case "$ENGINE_MODE" in
  v6)          export DZ_UNIFIED_V6_ENGINE="$ENGINE" ;;
  unified)     export DZ_UNIFIED_ENGINE="$ENGINE" ;;
  dual_refill)
    [[ -s "${PRODUCTION_ENGINE:-}" ]] || fatal "dual_refill mode requires PRODUCTION_ENGINE"
    export DZ_DUAL_REFILL_ENGINE="$ENGINE"
    export LOAD_TRT_ENGINE="$PRODUCTION_ENGINE"
    ;;
  *) echo "bad ENGINE_MODE=$ENGINE_MODE"; exit 2 ;;
esac
export DZ_UNIFIED_SEED_MODE=eager-resident
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=2 \
    serving_sim.py --tag engine --out-dir "$OUT" --model-path "$CKPT" \
    --chunks "$SERVING_SIM_CHUNKS" --torch-seed "$SERVING_SIM_TORCH_SEED"
RC=$?
if [[ $RC -ne 0 ]]; then echo "FATAL: engine pass failed (rc=$RC)"; exit $RC; fi

echo "==== compare rank 0 (conditional / kv_cache1) ===="
python serving_sim.py \
    --compare "$OUT/servingsim_eager.npz" "$OUT/servingsim_engine.npz" \
    --max-action-relrmse "${MAX_ACTION_RELRMSE:-0.10}" \
    --max-video-relrmse "${MAX_VIDEO_RELRMSE:-0.75}"
RC=$?
if [[ $RC -ne 0 ]]; then echo "FATAL: rank 0 compare failed (rc=$RC)"; exit $RC; fi

echo "==== compare rank 1 (unconditional / kv_cache_neg) ===="
python serving_sim.py \
    --compare "$OUT/servingsim_eager_rank1.npz" "$OUT/servingsim_engine_rank1.npz" \
    --max-action-relrmse "${MAX_ACTION_RELRMSE:-0.10}" \
    --max-video-relrmse "${MAX_VIDEO_RELRMSE:-0.75}"
RC=$?
if [[ $RC -ne 0 ]]; then echo "FATAL: rank 1 compare failed (rc=$RC)"; exit $RC; fi

echo "==== consolidated two-rank CFG release record ===="
python serving_sim.py \
    --compare-cfg \
    "$OUT/servingsim_eager.npz" "$OUT/servingsim_engine.npz" \
    "$OUT/servingsim_eager_rank1.npz" "$OUT/servingsim_engine_rank1.npz" \
    --max-action-relrmse "${MAX_ACTION_RELRMSE:-0.10}" \
    --max-video-relrmse "${MAX_VIDEO_RELRMSE:-0.75}" \
    --out-json "$OUT/serving_sim_summary.json"
RC=$?
if [[ $RC -ne 0 ]]; then echo "FATAL: consolidated CFG compare failed (rc=$RC)"; exit $RC; fi
echo "ALL_STEPS_DONE rc=0"
