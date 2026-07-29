#!/bin/bash
# Site policy (account, partition, QOS, and log destination) is supplied by the
# executor, not embedded in this portable job.
#SBATCH -t 04:00:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --job-name=dz-vae-trt

# Fail-closed GB200 pipeline for the two fixed native-BF16 VAE encoders:
# export -> strongly typed TRT build -> module parity/latency -> two-rank serving A/B.
# Required: ENGINE=<absolute v6 DiT engine>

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
CHUNKS="${VAE_TRT_CHUNKS:-12}"
MAX_VAE_RELRMSE="${MAX_VAE_RELRMSE:-1e-3}"
MIN_VAE_SPEEDUP="${MIN_VAE_SPEEDUP:-1.0}"
MAX_ACTION_RELRMSE="${MAX_ACTION_RELRMSE:-1e-3}"
MAX_VIDEO_RELRMSE="${MAX_VIDEO_RELRMSE:-1e-3}"
WARMUP="${VAE_PROBE_WARMUP:-8}"
ITERATIONS="${VAE_PROBE_ITERATIONS:-30}"
PARITY_INPUTS="${VAE_PARITY_INPUTS:-3}"
JOB_KEY="${SLURM_JOB_ID:-manual_$(date -u +%Y%m%dT%H%M%SZ)}"
OUT="${OUT:-$ARTIFACT_ROOT/results/vae_trt_${JOB_KEY}}"
ARTIFACTS="${VAE_ARTIFACT_DIR:-$OUT/artifacts}"
CACHE_ROOT="${WAM_CACHE_DIR:-$ARTIFACT_ROOT/cache/vae_trt_${JOB_KEY}}"

[[ "$ENGINE" = /* && -s "$ENGINE" ]] || fatal "missing absolute v6 engine: $ENGINE"
if [[ ! "$CHUNKS" =~ ^[0-9]+$ ]] || (( CHUNKS < 12 || CHUNKS % 4 != 0 )); then
  fatal "VAE_TRT_CHUNKS must be at least 12 and a multiple of four"
fi
for pair in \
  "VAE_PROBE_WARMUP:$WARMUP" \
  "VAE_PROBE_ITERATIONS:$ITERATIONS" \
  "VAE_PARITY_INPUTS:$PARITY_INPUTS"; do
  name="${pair%%:*}"
  value="${pair#*:}"
  [[ "$value" =~ ^[0-9]+$ ]] && (( value >= 1 )) || \
    fatal "$name must be a positive integer"
done

mkdir -p "$OUT" "$ARTIFACTS" \
         "$CACHE_ROOT/probe/triton" "$CACHE_ROOT/probe/inductor"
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
export DZ_COMPILE_VAE=false
export DZ_WARM_VAE_COMPILE=false
export DZ_SEED_CUDA_GRAPH=false
unset LOAD_TRT_ENGINE LOAD_REFILL_TRT_ENGINE LOAD_REFILL_NVFP4_ENGINE \
      DZ_UNIFIED_ENGINE DZ_DUAL_REFILL_ENGINE

if [[ -n "${WAM_ENV_ACTIVATE:-}" ]]; then
  [[ -r "$WAM_ENV_ACTIVATE" ]] || fatal "WAM_ENV_ACTIVATE is not readable: $WAM_ENV_ACTIVATE"
  source "$WAM_ENV_ACTIVATE" || fatal "environment activation failed: $WAM_ENV_ACTIVATE"
fi
command -v python >/dev/null 2>&1 || fatal "python is unavailable after environment activation"
cd "$KV_DIR"

python - "$MAX_VAE_RELRMSE" "$MIN_VAE_SPEEDUP" \
         "$MAX_ACTION_RELRMSE" "$MAX_VIDEO_RELRMSE" <<'PY'
import math
import sys

for name, raw in zip(
    ("MAX_VAE_RELRMSE", "MIN_VAE_SPEEDUP", "MAX_ACTION_RELRMSE", "MAX_VIDEO_RELRMSE"),
    sys.argv[1:],
):
    try:
        value = float(raw)
    except ValueError as exc:
        raise SystemExit(f"FATAL: {name} must be numeric, got {raw!r}") from exc
    if not math.isfinite(value) or value < 0:
        raise SystemExit(f"FATAL: {name} must be finite and non-negative, got {raw!r}")
PY

ENGINE_REALPATH="$(realpath "$ENGINE")"
ENGINE_SHA256="$(sha256sum "$ENGINE" | awk '{print $1}')"
DROID_INDEX="$CKPT/model.safetensors.index.json"
[[ -s "$DROID_INDEX" ]] || fatal "DreamZero-DROID index missing: $DROID_INDEX"
DROID_INDEX_SHA256="$(sha256sum "$DROID_INDEX" | awk '{print $1}')"
T9_ONNX="$ARTIFACTS/WanVAE_encode_t9_bf16.onnx"
T33_ONNX="$ARTIFACTS/WanVAE_encode_t33_bf16.onnx"
T9_ENGINE="$ARTIFACTS/WanVAE_encode_t9_bf16.trt"
T33_ENGINE="$ARTIFACTS/WanVAE_encode_t33_bf16.trt"

{
  printf 'job_id=%s\n' "$JOB_KEY"
  printf 'host=%s\n' "$(hostname)"
  printf 'utc_start=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'engine_path=%s\n' "$ENGINE_REALPATH"
  printf 'engine_sha256=%s\n' "$ENGINE_SHA256"
  printf 'vae_source=%s\n' "$DROID_INDEX"
  printf 'vae_source_index_sha256=%s\n' "$DROID_INDEX_SHA256"
  printf 'chunks=%s\n' "$CHUNKS"
  printf 'obs_seed=123\ntorch_seed=123\n'
  printf 'max_vae_relrmse=%s\n' "$MAX_VAE_RELRMSE"
  printf 'min_vae_speedup=%s\n' "$MIN_VAE_SPEEDUP"
  printf 'max_action_relrmse=%s\n' "$MAX_ACTION_RELRMSE"
  printf 'max_video_relrmse=%s\n' "$MAX_VIDEO_RELRMSE"
} > "$OUT/config.env"
nvidia-smi --query-gpu=index,name,uuid,driver_version --format=csv,noheader \
  > "$OUT/gpus.csv"
python - <<'PY' > "$OUT/software.txt"
import onnx
import tensorrt
import torch
print(f"torch={torch.__version__}")
print(f"cuda={torch.version.cuda}")
print(f"onnx={onnx.__version__}")
print(f"tensorrt={tensorrt.__version__}")
PY

echo "VAE_TRT_PIPELINE_START job=$JOB_KEY host=$(hostname) out=$OUT"
echo "DiT engine=$ENGINE_REALPATH sha256=$ENGINE_SHA256"
echo "VAE source=$DROID_INDEX sha256=$DROID_INDEX_SHA256"

for frames in 9 33; do
  onnx="$ARTIFACTS/WanVAE_encode_t${frames}_bf16.onnx"
  trt="$ARTIFACTS/WanVAE_encode_t${frames}_bf16.trt"
  echo "==== export T=$frames ===="
  CUDA_VISIBLE_DEVICES=0 python export_vae_onnx.py \
    --frames "$frames" --checkpoint-dir "$CKPT" \
    --output "$onnx" 2>&1 | tee "$OUT/export_t${frames}.log"
  echo "==== strongly typed BF16 build T=$frames ===="
  CUDA_VISIBLE_DEVICES=0 python build_engine_vae.py \
    --onnx-path "$onnx" --engine-path "$trt" \
    --workspace-gib 64 --optimization-level 5 \
    2>&1 | tee "$OUT/build_t${frames}.log"
done

for path in "$T9_ONNX" "$T33_ONNX" "$T9_ENGINE" "$T33_ENGINE"; do
  [[ -s "$path" ]] || fatal "expected artifact missing: $path"
done
sha256sum "$T9_ONNX" "$T33_ONNX" "$T9_ENGINE" "$T33_ENGINE" \
  > "$OUT/vae_artifacts_sha256.txt"

export TRITON_CACHE_DIR="$CACHE_ROOT/probe/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/probe/inductor"
for frames in 9 33; do
  trt="$ARTIFACTS/WanVAE_encode_t${frames}_bf16.trt"
  echo "==== diagnostic module probe T=$frames ===="
  CUDA_VISIBLE_DEVICES=0 python probe_vae_backends.py \
    --frames "$frames" --engine "$trt" \
    --backends eager,compile,trt,trt-graph \
    --warmup "$WARMUP" --iterations "$ITERATIONS" \
    --parity-inputs "$PARITY_INPUTS" \
    --json-output "$OUT/probe_all_t${frames}.json" \
    2>&1 | tee "$OUT/probe_all_t${frames}.log"
  echo "==== hard module gate T=$frames ===="
  CUDA_VISIBLE_DEVICES=0 python probe_vae_backends.py \
    --frames "$frames" --engine "$trt" --backends eager,trt \
    --warmup "$WARMUP" --iterations "$ITERATIONS" \
    --parity-inputs "$PARITY_INPUTS" \
    --max-rel-rmse "$MAX_VAE_RELRMSE" --min-speedup "$MIN_VAE_SPEEDUP" \
    --json-output "$OUT/probe_gate_t${frames}.json" \
    2>&1 | tee "$OUT/probe_gate_t${frames}.log"
done

run_leg() {
  local tag="$1"
  local t9="${2:-}"
  local t33="${3:-}"
  local log="$OUT/${tag}.log"
  local cache="$CACHE_ROOT/$tag"
  mkdir -p "$cache/triton" "$cache/inductor"
  if [[ -n "$t9" ]]; then
    export DZ_VAE_T9_ENGINE="$t9"
    export DZ_VAE_T33_ENGINE="$t33"
  else
    unset DZ_VAE_T9_ENGINE DZ_VAE_T33_ENGINE
  fi
  TRITON_CACHE_DIR="$cache/triton" \
  TORCHINDUCTOR_CACHE_DIR="$cache/inductor" \
  CUDA_VISIBLE_DEVICES=0,1 \
    python -m torch.distributed.run --standalone --nproc_per_node=2 \
      serving_sim.py --tag "$tag" --out-dir "$OUT" --model-path "$CKPT" \
      --chunks "$CHUNKS" --obs-seed 123 --torch-seed 123 \
      2>&1 | tee "$log"
  [[ "$(grep -cF '[prompt-cache] enabled' "$log" || true)" -eq 2 ]] || \
    fatal "$tag: prompt cache did not initialize on both ranks"
  [[ "$(grep -cF '[prompt-cache] miss encoded' "$log" || true)" -eq 2 ]] || \
    fatal "$tag: expected exactly one prompt miss on each rank"
  if [[ -n "$t9" ]]; then
    [[ "$(grep -cF '[vae-trt] static native-BF16 T=9/T=33 engines installed and preflighted' "$log" || true)" -eq 2 ]] || \
      fatal "$tag: TRT engines were not preflighted on both ranks"
  fi
}

echo "==== two-rank serving baseline ===="
run_leg vae_eager
echo "==== two-rank serving TRT candidate ===="
run_leg vae_trt "$T9_ENGINE" "$T33_ENGINE"

set +e
python serving_sim.py \
  --compare "$OUT/servingsim_vae_eager.npz" "$OUT/servingsim_vae_trt.npz" \
  --max-action-relrmse "$MAX_ACTION_RELRMSE" \
  --max-video-relrmse "$MAX_VIDEO_RELRMSE" \
  2>&1 | tee "$OUT/compare_rank0.log"
RANK0_RC="${PIPESTATUS[0]}"
python serving_sim.py \
  --compare "$OUT/servingsim_vae_eager_rank1.npz" "$OUT/servingsim_vae_trt_rank1.npz" \
  --max-action-relrmse "$MAX_ACTION_RELRMSE" \
  --max-video-relrmse "$MAX_VIDEO_RELRMSE" \
  2>&1 | tee "$OUT/compare_rank1.log"
RANK1_RC="${PIPESTATUS[0]}"
set -e

python profiling/summarize_encoder_ab.py \
  "$OUT/vae_eager.log" "$OUT/vae_trt.log" --chunks "$CHUNKS" \
  --baseline-label vae_eager --candidate-label vae_trt \
  --config "$OUT/config.env" --out-json "$OUT/timing_summary.json" \
  --out-markdown "$OUT/timing_summary.md" \
  2>&1 | tee "$OUT/timing_summary.log"

[[ "$(sha256sum "$ENGINE" | awk '{print $1}')" == "$ENGINE_SHA256" ]] || \
  fatal "DiT engine changed during the pipeline"
printf 'utc_finish=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/config.env"
if (( RANK0_RC != 0 || RANK1_RC != 0 )); then
  echo "VAE_TRT_PIPELINE_FAIL rank0_rc=$RANK0_RC rank1_rc=$RANK1_RC out=$OUT" >&2
  exit 1
fi
echo "VAE_TRT_PIPELINE_PASS out=$OUT t9=$T9_ENGINE t33=$T33_ENGINE"
