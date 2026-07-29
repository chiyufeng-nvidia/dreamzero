#!/bin/bash
# Site policy (account, partition, QOS, and log destination) is supplied by the
# executor, not embedded in this portable job.
#SBATCH -t 03:30:00
#SBATCH --nodes=1
# The allocation requests four GPUs; each leg uses GPUs 0 and 1 for the
# deployed two-rank CFG topology.
#SBATCH --gpus-per-node=4
#SBATCH --job-name=dz-encoder-ab

# Same-engine encoder A/B gate:
#   A: prompt-result cache + eager BF16 VAE encode
#   B: prompt-result cache + isolated torch.compile VAE encode, with T=9/T=33
#      specializations materialized before the measured serving-sim requests
#
# Required:
#   ENGINE=/absolute/path/to/the/v6.trt
# Optional:
#   ENCODER_AB_CHUNKS=12          (>=12 and a multiple of four)
#   MAX_ACTION_RELRMSE=1e-3      (strict same-job, per-output gate)
#   MAX_VIDEO_RELRMSE=1e-3
#   DZ_VAE_WARMUP_ITERS=3
#   OUT=/absolute/result/directory

set -Ee -o pipefail

fatal() {
  echo "FATAL: $*" >&2
  exit 2
}

STUDY="${WAM_STUDY_ROOT:-}"
ARTIFACT_ROOT="${WAM_ARTIFACT_ROOT:-}"
REPO="${DREAMZERO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
CKPT="${DREAMZERO_CHECKPOINT:-}"
[[ -d "$REPO/profiling/kv_refill_nvfp4" ]] || fatal "DreamZero profiling directory is missing under DREAMZERO_ROOT"
[[ -n "$ARTIFACT_ROOT" ]] || fatal "set WAM_ARTIFACT_ROOT for generated artifacts"
[[ -d "$REPO/groot" ]] || fatal "set DREAMZERO_ROOT to the DreamZero source checkout"
[[ -d "$CKPT" ]] || fatal "set DREAMZERO_CHECKPOINT to the model checkpoint"
KV_DIR="$REPO/profiling/kv_refill_nvfp4"
ENGINE="${ENGINE:?set ENGINE=/absolute/path/to/the/v6.trt}"
ENCODER_AB_CHUNKS="${ENCODER_AB_CHUNKS:-12}"
MAX_ACTION_RELRMSE="${MAX_ACTION_RELRMSE:-1e-3}"
MAX_VIDEO_RELRMSE="${MAX_VIDEO_RELRMSE:-1e-3}"
DZ_VAE_WARMUP_ITERS="${DZ_VAE_WARMUP_ITERS:-3}"
JOB_KEY="${SLURM_JOB_ID:-manual_$(date -u +%Y%m%dT%H%M%SZ)}"
OUT="${OUT:-$ARTIFACT_ROOT/results/encoder_ab_${JOB_KEY}}"
CACHE_ROOT="${WAM_CACHE_DIR:-$ARTIFACT_ROOT/cache/encoder_ab_${JOB_KEY}}"

[[ -s "$ENGINE" ]] || fatal "v6 engine missing or empty: $ENGINE"
[[ "$ENGINE" = /* ]] || fatal "ENGINE must be an absolute path"
if [[ ! "$ENCODER_AB_CHUNKS" =~ ^[0-9]+$ ]] || \
   (( ENCODER_AB_CHUNKS < 12 || ENCODER_AB_CHUNKS % 4 != 0 )); then
  fatal "ENCODER_AB_CHUNKS must be at least 12 and a multiple of four"
fi
if [[ ! "$DZ_VAE_WARMUP_ITERS" =~ ^[0-9]+$ ]] || (( DZ_VAE_WARMUP_ITERS < 1 )); then
  fatal "DZ_VAE_WARMUP_ITERS must be a positive integer"
fi

mkdir -p "$OUT"
ulimit -s 8192
[[ -z "${WAM_UCX_NET_DEVICES:-}" ]] || export UCX_NET_DEVICES="$WAM_UCX_NET_DEVICES"
export HF_HOME="${HF_HOME:-$ARTIFACT_ROOT/cache/huggingface}"
export NCCL_P2P_LEVEL=NVL
export NCCL_DEBUG=WARN
export ENABLE_TENSORRT=true
export DREAMZERO_ROOT="$REPO"
export DREAMZERO_CHECKPOINT="$CKPT"
export NUM_DIT_STEPS=4
export DYNAMIC_CACHE_SCHEDULE=false
export DISABLE_TORCH_COMPILE=false
export DZ_UNIFIED_V6_ENGINE="$ENGINE"
export DZ_UNIFIED_SEED_MODE=eager-resident
export DZ_CACHE_PROMPT_EMBEDDINGS=true
export DZ_PROMPT_CACHE_MAX_ENTRIES=8
export DZ_PROMPT_CACHE_VERBOSE=false
export DZ_OFFLOAD_ENCODERS=false
export DZ_VAE_WARMUP_ITERS
export DZ_SEED_CUDA_GRAPH=false
unset LOAD_TRT_ENGINE LOAD_REFILL_TRT_ENGINE LOAD_REFILL_NVFP4_ENGINE \
      DZ_UNIFIED_ENGINE DZ_DUAL_REFILL_ENGINE \
      DZ_VAE_T9_ENGINE DZ_VAE_T33_ENGINE

if [[ -n "${WAM_ENV_ACTIVATE:-}" ]]; then
  [[ -r "$WAM_ENV_ACTIVATE" ]] || fatal "WAM_ENV_ACTIVATE is not readable: $WAM_ENV_ACTIVATE"
  source "$WAM_ENV_ACTIVATE" || fatal "environment activation failed: $WAM_ENV_ACTIVATE"
fi
command -v python >/dev/null 2>&1 || fatal "python is unavailable after environment activation"
cd "$KV_DIR"

# Validate numeric thresholds before spending GPU time. The serving-sim compare
# command validates them again, but this produces an immediate configuration error.
python - "$MAX_ACTION_RELRMSE" "$MAX_VIDEO_RELRMSE" <<'PY'
import math
import sys

for name, raw in zip(("MAX_ACTION_RELRMSE", "MAX_VIDEO_RELRMSE"), sys.argv[1:]):
    try:
        value = float(raw)
    except ValueError as exc:
        raise SystemExit(f"FATAL: {name} must be numeric, got {raw!r}") from exc
    if not math.isfinite(value) or value < 0:
        raise SystemExit(f"FATAL: {name} must be finite and non-negative, got {raw!r}")
PY

ENGINE_REALPATH="$(realpath "$ENGINE")"
ENGINE_SHA256="$(sha256sum "$ENGINE" | awk '{print $1}')"
if GIT_COMMIT="$(git -C "$STUDY" rev-parse HEAD 2>/dev/null)"; then
  GIT_DIRTY="$(git -C "$STUDY" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
else
  # The cluster deployment is commonly an rsync target rather than a Git
  # checkout.  Keep provenance explicit without letting that expected layout
  # abort the GPU experiment under `set -e -o pipefail`.
  GIT_COMMIT=unavailable_rsync_deployment
  GIT_DIRTY=unavailable
fi

{
  printf 'job_id=%s\n' "$JOB_KEY"
  printf 'host=%s\n' "$(hostname)"
  printf 'utc_start=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'study=%s\n' "$STUDY"
  printf 'git_commit=%s\n' "$GIT_COMMIT"
  printf 'git_dirty_entries=%s\n' "$GIT_DIRTY"
  printf 'checkpoint=%s\n' "$CKPT"
  printf 'engine_path=%s\n' "$ENGINE_REALPATH"
  printf 'engine_sha256=%s\n' "$ENGINE_SHA256"
  printf 'engine_mode=v6\n'
  printf 'chunks=%s\n' "$ENCODER_AB_CHUNKS"
  printf 'obs_seed=123\n'
  printf 'torch_seed=123\n'
  printf 'world_size=2\n'
  printf 'cuda_visible_devices=0,1\n'
  printf 'num_dit_steps=4\n'
  printf 'dynamic_cache_schedule=false\n'
  printf 'seed_mode=eager-resident\n'
  printf 'seed_cuda_graph=false\n'
  printf 'prompt_cache=true\n'
  printf 'prompt_cache_max_entries=8\n'
  printf 'offload_encoders=false\n'
  printf 'baseline_vae_compile=false\n'
  printf 'candidate_vae_compile=true\n'
  printf 'candidate_vae_prewarm=true\n'
  printf 'vae_trt=false\n'
  printf 'vae_warmup_iters=%s\n' "$DZ_VAE_WARMUP_ITERS"
  printf 'max_action_relrmse=%s\n' "$MAX_ACTION_RELRMSE"
  printf 'max_video_relrmse=%s\n' "$MAX_VIDEO_RELRMSE"
} > "$OUT/config.env"
printf '%s  %s\n' "$ENGINE_SHA256" "$ENGINE_REALPATH" > "$OUT/engine_sha256.txt"
nvidia-smi --query-gpu=index,name,uuid,driver_version --format=csv,noheader \
  > "$OUT/gpus.csv" 2> "$OUT/gpus.err" || true

echo "encoder A/B start: $(date)"
echo "host=$(hostname) out=$OUT"
echo "engine=$ENGINE_REALPATH sha256=$ENGINE_SHA256"
echo "chunks=$ENCODER_AB_CHUNKS action_limit=$MAX_ACTION_RELRMSE video_limit=$MAX_VIDEO_RELRMSE"

run_leg() {
  local tag="$1"
  local compile="$2"
  local prewarm="$3"
  local log="$OUT/${tag}.log"
  local cache_root="$CACHE_ROOT/$tag"

  mkdir -p "$cache_root/triton" "$cache_root/inductor"
  echo "==== leg=$tag DZ_COMPILE_VAE=$compile DZ_WARM_VAE_COMPILE=$prewarm ===="
  DZ_COMPILE_VAE="$compile" \
  DZ_WARM_VAE_COMPILE="$prewarm" \
  TRITON_CACHE_DIR="$cache_root/triton" \
  TORCHINDUCTOR_CACHE_DIR="$cache_root/inductor" \
  CUDA_VISIBLE_DEVICES=0,1 \
    python -m torch.distributed.run --standalone --nproc_per_node=2 \
      serving_sim.py --tag "$tag" --out-dir "$OUT" --model-path "$CKPT" \
      --chunks "$ENCODER_AB_CHUNKS" --obs-seed 123 --torch-seed 123 \
      2>&1 | tee "$log"

  local enabled_count miss_count
  enabled_count="$(grep -cF '[prompt-cache] enabled' "$log" || true)"
  miss_count="$(grep -cF '[prompt-cache] miss encoded' "$log" || true)"
  [[ "$enabled_count" -eq 2 ]] || \
    fatal "$tag: expected prompt cache enabled on two ranks, found $enabled_count"
  [[ "$miss_count" -eq 2 ]] || \
    fatal "$tag: expected one prompt-cache miss per rank, found $miss_count"

  if [[ "$compile" == true ]]; then
    local compile_count warm_count
    compile_count="$(grep -cF '[vae-compile] isolated VAE encode compile enabled' "$log" || true)"
    warm_count="$(grep -cF '[vae-compile] static T=9,T=33 warmup complete' "$log" || true)"
    [[ "$compile_count" -eq 2 ]] || \
      fatal "$tag: expected isolated VAE compile on two ranks, found $compile_count"
    [[ "$warm_count" -eq 2 ]] || \
      fatal "$tag: expected VAE prewarm completion on two ranks, found $warm_count"
  fi
}

run_leg vae_eager false false
run_leg vae_compiled true true

echo "==== strict parity: rank 0 (conditional / kv_cache1) ===="
set +e
python serving_sim.py \
  --compare "$OUT/servingsim_vae_eager.npz" \
            "$OUT/servingsim_vae_compiled.npz" \
  --max-action-relrmse "$MAX_ACTION_RELRMSE" \
  --max-video-relrmse "$MAX_VIDEO_RELRMSE" \
  2>&1 | tee "$OUT/compare_rank0.log"
RANK0_COMPARE_RC="${PIPESTATUS[0]}"

echo "==== strict parity: rank 1 (unconditional / kv_cache_neg) ===="
python serving_sim.py \
  --compare "$OUT/servingsim_vae_eager_rank1.npz" \
            "$OUT/servingsim_vae_compiled_rank1.npz" \
  --max-action-relrmse "$MAX_ACTION_RELRMSE" \
  --max-video-relrmse "$MAX_VIDEO_RELRMSE" \
  2>&1 | tee "$OUT/compare_rank1.log"
RANK1_COMPARE_RC="${PIPESTATUS[0]}"
set -e

echo "==== timing summary ===="
python profiling/summarize_encoder_ab.py \
  "$OUT/vae_eager.log" "$OUT/vae_compiled.log" \
  --chunks "$ENCODER_AB_CHUNKS" \
  --baseline-label vae_eager --candidate-label vae_compiled \
  --config "$OUT/config.env" \
  --out-json "$OUT/timing_summary.json" \
  --out-markdown "$OUT/timing_summary.md" \
  2>&1 | tee "$OUT/timing_summary.log"

# Detect replacement or mutation of the engine during the experiment.
ENGINE_SHA256_AFTER="$(sha256sum "$ENGINE" | awk '{print $1}')"
[[ "$ENGINE_SHA256_AFTER" == "$ENGINE_SHA256" ]] || \
  fatal "engine changed during A/B: before=$ENGINE_SHA256 after=$ENGINE_SHA256_AFTER"

printf 'utc_finish=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/config.env"
if (( RANK0_COMPARE_RC != 0 || RANK1_COMPARE_RC != 0 )); then
  echo "ENCODER_AB_FAIL parity rank0_rc=$RANK0_COMPARE_RC rank1_rc=$RANK1_COMPARE_RC " \
       "out=$OUT engine_sha256=$ENGINE_SHA256" >&2
  exit 1
fi
echo "ENCODER_AB_PASS out=$OUT engine_sha256=$ENGINE_SHA256"
