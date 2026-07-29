#!/bin/bash
# Site policy (account, partition, QOS, and log destination) is supplied by the
# executor, not embedded in this portable job.
#SBATCH -t 03:00:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --job-name=dz-uni-servebase
# BASELINE policy serve: 'paper' config = production NVFP4 TRT denoise + eager bf16
# refill, 4-step ladder, nproc=2 CFG-parallel. This is the 21/30 reference arm.
# Env block verbatim from the proven dz_e2e_matrix run_paper / pair1013 jobs.
set -o pipefail

fatal() { echo "FATAL: $*" >&2; exit 2; }
PORT="${PORT:-5062}"
NPROC=2
STUDY="${WAM_STUDY_ROOT:-}"
ARTIFACT_ROOT="${WAM_ARTIFACT_ROOT:-}"
REPO="${DREAMZERO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
CKPT="${DREAMZERO_CHECKPOINT:-}"
[[ -d "$REPO/profiling/kv_refill_nvfp4" ]] || fatal "DreamZero profiling directory is missing under DREAMZERO_ROOT"
[[ -n "$ARTIFACT_ROOT" ]] || fatal "set WAM_ARTIFACT_ROOT for generated artifacts"
[[ -d "$REPO/groot" ]] || fatal "set DREAMZERO_ROOT to the DreamZero source checkout"
[[ -d "$CKPT" ]] || fatal "set DREAMZERO_CHECKPOINT to the model checkpoint"
BASELINE_ENGINE="${BASELINE_ENGINE:-${ENGINE:-}}"
[[ -s "$BASELINE_ENGINE" ]] || fatal "set BASELINE_ENGINE to the production NVFP4 engine"
JOB_KEY="${SLURM_JOB_ID:-manual_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
RUN_DIR="${RUN_DIR:-$ARTIFACT_ROOT/results/serve_baseline_job${JOB_KEY}}"
CACHE_ROOT="${WAM_CACHE_DIR:-$ARTIFACT_ROOT/cache/serve_baseline_${JOB_KEY}}"
mkdir -p "$RUN_DIR"

ulimit -s 8192
[[ -z "${WAM_UCX_NET_DEVICES:-}" ]] || export UCX_NET_DEVICES="$WAM_UCX_NET_DEVICES"
export HF_HOME="${HF_HOME:-$ARTIFACT_ROOT/cache/huggingface}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}" NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

export NUM_DIT_STEPS=4
export DYNAMIC_CACHE_SCHEDULE=false
export DISABLE_TORCH_COMPILE=false
export ENABLE_TENSORRT=true
export DREAMZERO_ROOT="$REPO"
export LOAD_TRT_ENGINE="$BASELINE_ENGINE"
unset LOAD_REFILL_TRT_ENGINE LOAD_REFILL_NVFP4_ENGINE DZ_UNIFIED_ENGINE

if [[ -n "${WAM_ENV_ACTIVATE:-}" ]]; then
  [[ -r "$WAM_ENV_ACTIVATE" ]] || fatal "WAM_ENV_ACTIVATE is not readable: $WAM_ENV_ACTIVATE"
  source "$WAM_ENV_ACTIVATE" || fatal "environment activation failed: $WAM_ENV_ACTIVATE"
fi
command -v python >/dev/null 2>&1 || fatal "python is unavailable after environment activation"
cd "$REPO"

echo "NODE=$(hostname) PORT=$PORT (baseline: NVFP4 denoise + eager bf16 refill)" | tee "$RUN_DIR/node.txt"
sha256sum "$LOAD_TRT_ENGINE" | tee "$RUN_DIR/engines_sha256.txt"

( while true; do
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader >> "$RUN_DIR/vram.log"
    sleep 60
  done ) &
VRAM_PID=$!

CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=$NPROC \
    socket_test_optimized_AR.py --port $PORT --enable-dit-cache --model-path "$CKPT" \
    >> "$RUN_DIR/server.log" 2>&1 &
SERVER_PID=$!

TIMEOUT=1800; elapsed=0
while ! (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null; do
  kill -0 $SERVER_PID 2>/dev/null || { echo "FATAL: server died"; tail -80 "$RUN_DIR/server.log"; kill $VRAM_PID; exit 1; }
  (( elapsed >= TIMEOUT )) && { echo "FATAL: server start timeout"; tail -80 "$RUN_DIR/server.log"; kill $VRAM_PID; exit 1; }
  sleep 5; elapsed=$((elapsed+5))
done
echo "SERVER_READY node=$(hostname) port=$PORT after=${elapsed}s"
wait $SERVER_PID
kill $VRAM_PID 2>/dev/null
