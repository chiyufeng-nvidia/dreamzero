#!/bin/bash
# Site policy (account, partition, QOS, and log destination) is supplied by the
# executor, not embedded in this portable job.
#SBATCH -t 04:00:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --job-name=dz-uni-serve
# Policy serve: UNIFIED NVFP4 engine (denoise + KV refill, one weight set), held
# alive for the gym closed-loop eval window. Env block mirrors the proven
# dz_simeval pair1013 job.
# Env knobs: PORT. The deployment golden fixes the v6 engine and eager-resident
# seed mode; explicit ENGINE/ENGINE_MODE values are accepted only when they
# identify that same validated artifact/configuration.
set -o pipefail

fatal() { echo "FATAL: $*" >&2; exit 2; }
PORT="${PORT:-5061}"
NPROC=2
STUDY="${WAM_STUDY_ROOT:-}"
ARTIFACT_ROOT="${WAM_ARTIFACT_ROOT:-}"
REPO="${DREAMZERO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
CKPT="${DREAMZERO_CHECKPOINT:-}"
[[ -d "$REPO/profiling/kv_refill_nvfp4" ]] || fatal "DreamZero profiling directory is missing under DREAMZERO_ROOT"
[[ -n "$ARTIFACT_ROOT" ]] || fatal "set WAM_ARTIFACT_ROOT for generated artifacts"
[[ -d "$REPO/groot" ]] || fatal "set DREAMZERO_ROOT to the DreamZero source checkout"
[[ -d "$CKPT" ]] || fatal "set DREAMZERO_CHECKPOINT to the model checkpoint"
KV_DIR="$REPO/profiling/kv_refill_nvfp4"
ENGINE_MODE="${ENGINE_MODE:-v6}"
if [[ "$ENGINE_MODE" != "v6" ]]; then
  echo "FATAL: deployment golden requires ENGINE_MODE=v6 (got '$ENGINE_MODE')" >&2
  exit 2
fi
ENGINE="${ENGINE:-}"
[[ -s "$ENGINE" ]] || fatal "set ENGINE to the v6 TensorRT engine"
SEED_MODE="${SEED_MODE:-eager-resident}"
JOB_KEY="${SLURM_JOB_ID:-manual_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
RUN_DIR="${RUN_DIR:-$ARTIFACT_ROOT/results/serve_unified_job${JOB_KEY}}"
CACHE_ROOT="${WAM_CACHE_DIR:-$ARTIFACT_ROOT/cache/serve_unified_${JOB_KEY}}"
mkdir -p "$RUN_DIR"

if [[ "$SEED_MODE" != "eager-resident" ]]; then
  echo "FATAL: deployment golden requires SEED_MODE=eager-resident" >&2
  exit 2
fi
source "$KV_DIR/golden_deployment_env.sh" || exit $?
dreamzero_assert_golden_env || exit $?
# A deployment launch must not accidentally inherit capture instrumentation.
unset PROFILE PROFILE_WARMUP PROFILE_ACTIVE PROFILE_DIR PROFILE_RANGE_PREFIX
unset PROFILE_INDEX_OFFSET DZ_ANNOTATE NVTX_STAGES

ulimit -s 8192
[[ -z "${WAM_UCX_NET_DEVICES:-}" ]] || export UCX_NET_DEVICES="$WAM_UCX_NET_DEVICES"
export HF_HOME="${HF_HOME:-$ARTIFACT_ROOT/cache/huggingface}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}" NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

if [[ -n "${WAM_ENV_ACTIVATE:-}" ]]; then
  [[ -r "$WAM_ENV_ACTIVATE" ]] || fatal "WAM_ENV_ACTIVATE is not readable: $WAM_ENV_ACTIVATE"
  source "$WAM_ENV_ACTIVATE" || fatal "environment activation failed: $WAM_ENV_ACTIVATE"
fi
command -v python >/dev/null 2>&1 || fatal "python is unavailable after environment activation"
cd "$KV_DIR"

dreamzero_write_golden_manifest "$RUN_DIR/golden_config.env"
sha256sum golden_deployment_env.sh serve_launcher_unified.py \
  prompt_result_cache.py > "$RUN_DIR/source_sha256.txt"

echo "GOLDEN_CONFIG=$DREAMZERO_GOLDEN_CONFIG_ID NODE=$(hostname) PORT=$PORT ENGINE=$ENGINE SEED_MODE=$SEED_MODE "\
"PROMPT_CACHE=$DZ_CACHE_PROMPT_EMBEDDINGS VAE_COMPILE=$DZ_COMPILE_VAE "\
"VAE_WARM=$DZ_WARM_VAE_COMPILE VAE_TRT_T9=${DZ_VAE_T9_ENGINE:-none} "\
"VAE_TRT_T33=${DZ_VAE_T33_ENGINE:-none} SEED_GRAPH=$DZ_SEED_CUDA_GRAPH" \
  | tee "$RUN_DIR/node.txt"
ENGINE_SHA256="$(sha256sum "$ENGINE" | tee "$RUN_DIR/engines_sha256.txt" | awk '{print $1}')"
printf 'engine_sha256=%s\nrun_id=%s\n' "$ENGINE_SHA256" "$JOB_KEY" \
  >> "$RUN_DIR/golden_config.env"
if [[ -n "${EXPECTED_ENGINE_SHA256:-}" ]]; then
  [[ "$EXPECTED_ENGINE_SHA256" =~ ^[0-9a-f]{64}$ ]] || \
    fatal "EXPECTED_ENGINE_SHA256 must be a lowercase SHA-256"
  [[ "$ENGINE_SHA256" == "$EXPECTED_ENGINE_SHA256" ]] || \
    fatal "engine sha256 mismatch: expected=$EXPECTED_ENGINE_SHA256 actual=$ENGINE_SHA256"
fi
if [[ -n "${DZ_VAE_T9_ENGINE:-}" && -n "${DZ_VAE_T33_ENGINE:-}" ]]; then
  sha256sum "$DZ_VAE_T9_ENGINE" "$DZ_VAE_T33_ENGINE" \
    | tee -a "$RUN_DIR/engines_sha256.txt"
fi

# VRAM snapshot loop (the memory claim needs numbers): once a minute.
( while true; do
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader >> "$RUN_DIR/vram.log"
    sleep 60
  done ) &
VRAM_PID=$!

CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=$NPROC \
    serve_launcher_unified.py --port $PORT --enable-dit-cache --model-path "$CKPT" \
    >> "$RUN_DIR/server.log" 2>&1 &
SERVER_PID=$!

TIMEOUT=1800; elapsed=0
while ! (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null; do
  kill -0 $SERVER_PID 2>/dev/null || { echo "FATAL: server died"; tail -80 "$RUN_DIR/server.log"; kill $VRAM_PID; exit 1; }
  (( elapsed >= TIMEOUT )) && { echo "FATAL: server start timeout"; tail -80 "$RUN_DIR/server.log"; kill $VRAM_PID; exit 1; }
  sleep 5; elapsed=$((elapsed+5))
done
echo "SERVER_READY node=$(hostname) port=$PORT after=${elapsed}s"
count_fixed_marker() {
  # Distributed ranks can append to the same log concurrently, placing two
  # complete markers on one physical line. Count occurrences, not lines.
  { grep -oF "$1" "$2" 2>/dev/null || true; } | wc -l | tr -d '[:space:]'
}
PROMPT_CACHE_ENABLED_COUNT="$(count_fixed_marker '[prompt-cache] enabled' "$RUN_DIR/server.log")"
if [[ "$PROMPT_CACHE_ENABLED_COUNT" -ne 2 ]]; then
  echo "FATAL: expected prompt cache initialization on both ranks; found $PROMPT_CACHE_ENABLED_COUNT" >&2
  kill "$SERVER_PID" "$VRAM_PID" 2>/dev/null || true
  exit 3
fi
if grep -qE '\[vae-compile\]|\[vae-trt\]|\[seed-cudagraph\]' "$RUN_DIR/server.log"; then
  echo "FATAL: a non-golden VAE/seed backend initialized" >&2
  kill "$SERVER_PID" "$VRAM_PID" 2>/dev/null || true
  exit 3
fi
grep -m4 "\[unified\]\|\[mask-confirm\]" "$RUN_DIR/server.log" || true
wait $SERVER_PID
kill $VRAM_PID 2>/dev/null
