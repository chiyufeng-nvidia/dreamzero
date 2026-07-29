#!/bin/bash
# Site policy (account, partition, QOS, and log destination) is supplied by the
# executor, not embedded in this portable job.
#SBATCH -t 02:00:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --job-name=dz-vae-fp32norm-diag

# DIAGNOSTIC ONLY — DO NOT DEPLOY.
# Export one T=9 BF16-I/O graph with reversible FP32 RMS_norm internals, build a
# strongly typed TensorRT O3 engine, and run the fail-closed numerical/latency
# probe.  This job never installs the engine into serving and never submits
# another job.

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
JOB_KEY="${SLURM_JOB_ID:-manual_$(date -u +%Y%m%dT%H%M%SZ)}"
OUT="${OUT:-$ARTIFACT_ROOT/results/vae_fp32_rmsnorm_DIAGNOSTIC_ONLY_${JOB_KEY}}"
ARTIFACTS="$OUT/artifacts_DIAGNOSTIC_ONLY"
WARMUP="${VAE_DIAG_WARMUP:-8}"
ITERATIONS="${VAE_DIAG_ITERATIONS:-30}"
PARITY_INPUTS="${VAE_DIAG_PARITY_INPUTS:-3}"
MAX_PATCHED_ORIGINAL="${MAX_PATCHED_VS_ORIGINAL_RELRMSE:-1e-3}"
MAX_TRT_PATCHED="${MAX_TRT_VS_PATCHED_RELRMSE:-1e-3}"
MAX_TRT_ORIGINAL="${MAX_TRT_VS_ORIGINAL_RELRMSE:-1e-3}"
MIN_TRT_SPEEDUP="${MIN_TRT_VS_ORIGINAL_SPEEDUP:-1.0}"

finish() {
  local rc=$?
  local finish_time
  trap - EXIT
  set +e
  finish_time="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  if [[ -d "$OUT" ]]; then
    if [[ -f "$OUT/config.env" ]]; then
      printf 'utc_finish=%s\nexit_code=%s\n' "$finish_time" "$rc" \
        >> "$OUT/config.env"
    fi
    if [[ -d "$ARTIFACTS" ]]; then
      find "$ARTIFACTS" -maxdepth 1 -type f -print0 \
        | sort -z | xargs -0 -r sha256sum > "$OUT/artifact_sha256.txt"
    fi
    for source in \
      export_vae_onnx.py \
      build_engine_vae.py \
      probe_vae_fp32_norm_diagnostic.py \
      vae_fp32_norm_diagnostic.py \
      vae_trt.py; do
      [[ -f "$KV_DIR/$source" ]] && sha256sum "$KV_DIR/$source"
    done > "$OUT/source_sha256.txt"
  fi
  if (( rc == 0 )); then
    echo "VAE_FP32_RMSNORM_DIAGNOSTIC_PASS out=$OUT"
  else
    echo "VAE_FP32_RMSNORM_DIAGNOSTIC_FAIL rc=$rc out=$OUT" >&2
  fi
  exit "$rc"
}
trap finish EXIT

[[ -s "$CKPT/model.safetensors.index.json" ]] || \
  fatal "DreamZero-DROID safetensors index missing"
if [[ -d "$OUT" && -n "$(ls -A "$OUT")" ]]; then
  fatal "OUT already exists and is non-empty: $OUT"
fi
for pair in \
  "VAE_DIAG_WARMUP:$WARMUP" \
  "VAE_DIAG_ITERATIONS:$ITERATIONS" \
  "VAE_DIAG_PARITY_INPUTS:$PARITY_INPUTS"; do
  name="${pair%%:*}"
  value="${pair#*:}"
  [[ "$value" =~ ^[0-9]+$ ]] || fatal "$name must be an integer"
  (( value >= 1 )) || fatal "$name must be positive"
done
(( PARITY_INPUTS >= 3 )) || fatal "VAE_DIAG_PARITY_INPUTS must be at least 3"

mkdir -p "$ARTIFACTS"
export DREAMZERO_ROOT="$REPO"
export DREAMZERO_CHECKPOINT="$CKPT"
export HF_HOME="${HF_HOME:-$ARTIFACT_ROOT/cache/huggingface}"
unset DZ_VAE_T9_ENGINE DZ_VAE_T33_ENGINE DZ_COMPILE_VAE DZ_WARM_VAE_COMPILE

if [[ -n "${WAM_ENV_ACTIVATE:-}" ]]; then
  [[ -r "$WAM_ENV_ACTIVATE" ]] || fatal "WAM_ENV_ACTIVATE is not readable: $WAM_ENV_ACTIVATE"
  source "$WAM_ENV_ACTIVATE" || fatal "environment activation failed: $WAM_ENV_ACTIVATE"
fi
command -v python >/dev/null 2>&1 || fatal "python is unavailable after environment activation"
cd "$KV_DIR"

python - "$MAX_PATCHED_ORIGINAL" "$MAX_TRT_PATCHED" \
         "$MAX_TRT_ORIGINAL" "$MIN_TRT_SPEEDUP" <<'PY'
import math
import sys

names = (
    "MAX_PATCHED_VS_ORIGINAL_RELRMSE",
    "MAX_TRT_VS_PATCHED_RELRMSE",
    "MAX_TRT_VS_ORIGINAL_RELRMSE",
    "MIN_TRT_VS_ORIGINAL_SPEEDUP",
)
for name, raw in zip(names, sys.argv[1:]):
    try:
        value = float(raw)
    except ValueError as error:
        raise SystemExit(f"FATAL: {name} must be numeric: {raw!r}") from error
    if not math.isfinite(value) or value < 0:
        raise SystemExit(f"FATAL: {name} must be finite and nonnegative")
PY

ONNX="$ARTIFACTS/WanVAE_encode_t9_bf16_io_fp32_rmsnorm_DIAGNOSTIC_ONLY.onnx"
ENGINE="$ARTIFACTS/WanVAE_encode_t9_bf16_io_fp32_rmsnorm_strong_o3_DIAGNOSTIC_ONLY.trt"
PROBE_JSON="$OUT/probe_fp32_rmsnorm_DIAGNOSTIC_ONLY.json"
INDEX_SHA256="$(sha256sum "$CKPT/model.safetensors.index.json" | awk '{print $1}')"
DREAMZERO_GIT_COMMIT="$(git -C "$REPO" rev-parse HEAD 2>/dev/null || printf 'unavailable')"
DREAMZERO_VAE_SOURCE="$REPO/groot/vla/model/dreamzero/modules/wan_video_vae.py"
[[ -s "$DREAMZERO_VAE_SOURCE" ]] || fatal "Wan VAE source missing"
DREAMZERO_VAE_SOURCE_SHA256="$(sha256sum "$DREAMZERO_VAE_SOURCE" | awk '{print $1}')"

nvidia-smi --query-gpu=index,name,uuid,driver_version --format=csv,noheader \
  > "$OUT/gpus.csv"
grep -qi 'GB200' "$OUT/gpus.csv" || fatal "this diagnostic must run on GB200"
python - <<'PY' > "$OUT/software.txt"
import onnx
import safetensors
import tensorrt
import torch
print(f"torch={torch.__version__}")
print(f"cuda={torch.version.cuda}")
print(f"onnx={onnx.__version__}")
print(f"safetensors={safetensors.__version__}")
print(f"tensorrt={tensorrt.__version__}")
PY

{
  printf 'diagnostic_only=true\n'
  printf 'deployable=false\n'
  printf 'job_id=%s\n' "$JOB_KEY"
  printf 'host=%s\n' "$(hostname)"
  printf 'utc_start=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'study_source_kind=unversioned_scoped_snapshot\n'
  printf 'dreamzero_git_commit=%s\n' "$DREAMZERO_GIT_COMMIT"
  printf 'dreamzero_vae_source_sha256=%s\n' "$DREAMZERO_VAE_SOURCE_SHA256"
  printf 'checkpoint_dir=%s\n' "$CKPT"
  printf 'checkpoint_index_sha256=%s\n' "$INDEX_SHA256"
  printf 'frames=9\n'
  printf 'builder=strongly_typed\noptimization_level=3\n'
  printf 'warmup=%s\niterations=%s\nparity_inputs=%s\n' \
    "$WARMUP" "$ITERATIONS" "$PARITY_INPUTS"
  printf 'max_patched_vs_original_relrmse=%s\n' "$MAX_PATCHED_ORIGINAL"
  printf 'max_trt_vs_patched_relrmse=%s\n' "$MAX_TRT_PATCHED"
  printf 'max_trt_vs_original_relrmse=%s\n' "$MAX_TRT_ORIGINAL"
  printf 'min_trt_vs_original_speedup=%s\n' "$MIN_TRT_SPEEDUP"
} > "$OUT/config.env"

echo "==== DIAGNOSTIC ONLY: export deployed-weight T=9 FP32 RMS_norm ONNX ===="
CUDA_VISIBLE_DEVICES=0 python export_vae_onnx.py \
  --frames 9 \
  --checkpoint-dir "$CKPT" \
  --diagnostic-fp32-rmsnorm \
  --output "$ONNX" \
  2>&1 | tee "$OUT/export_DIAGNOSTIC_ONLY.log"

python - "$ONNX" "$INDEX_SHA256" <<'PY'
import json
import pathlib
import sys
import onnx

path = pathlib.Path(sys.argv[1])
expected_index_sha = sys.argv[2]
metadata = json.loads(path.with_suffix(path.suffix + ".json").read_text())
assert metadata["kind"] == "dreamzero_wan21_vae_t9_fp32_rmsnorm_diagnostic"
assert metadata["diagnostic_only"] is True
assert metadata["deployable"] is False
assert metadata["frames"] == 9
assert metadata["weights"]["source_kind"] == "dreamzero_droid_sharded_safetensors"
assert metadata["weights"]["vae_tensor_count"] == 194
assert metadata["weights"]["index_sha256"] == expected_index_sha
assert metadata["onnx"]["fp32_rms_norm"]["all_reduce_l2_inputs_fp32"] is True
model = onnx.load(path, load_external_data=False)
labels = {item.key: item.value for item in model.metadata_props}
assert labels["dreamzero.diagnostic_only"] == "true"
assert labels["dreamzero.deployable"] == "false"
assert labels["dreamzero.vae_tensor_sha256"] == metadata["weights"]["vae_tensor_sha256"]
assert labels["dreamzero.post_bfloat16_vae_tensor_sha256"] == metadata["weights"]["post_bfloat16_vae_tensor_sha256"]
assert labels["dreamzero.checkpoint_index_sha256"] == expected_index_sha
print(json.dumps({"weights": metadata["weights"], "embedded_labels": labels}, indent=2))
PY

echo "==== DIAGNOSTIC ONLY: strongly typed TensorRT O3 build ===="
CUDA_VISIBLE_DEVICES=0 python build_engine_vae.py \
  --onnx-path "$ONNX" \
  --engine-path "$ENGINE" \
  --workspace-gib 64 \
  --optimization-level 3 \
  --diagnostic-only \
  2>&1 | tee "$OUT/build_strong_o3_DIAGNOSTIC_ONLY.log"

python - "$ONNX" "$ENGINE" <<'PY'
import hashlib
import json
import pathlib
import sys

onnx_path, engine_path = map(pathlib.Path, sys.argv[1:])
onnx_meta = json.loads(onnx_path.with_suffix(onnx_path.suffix + ".json").read_text())
engine_meta = json.loads(engine_path.with_suffix(engine_path.suffix + ".json").read_text())
assert engine_meta["kind"] == "dreamzero_wan21_vae_t9_fp32_rmsnorm_diagnostic"
assert engine_meta["diagnostic_only"] is True
assert engine_meta["deployable"] is False
assert engine_meta["precision"] == "strongly_typed_onnx_bf16"
assert engine_meta["builder_optimization_level"] == 3
assert engine_meta["weights"]["vae_tensor_sha256"] == onnx_meta["weights"]["vae_tensor_sha256"]
assert engine_meta["weights"]["post_bfloat16_vae_tensor_sha256"] == onnx_meta["weights"]["post_bfloat16_vae_tensor_sha256"]
assert engine_meta["weights"]["index_sha256"] == onnx_meta["weights"]["index_sha256"]
assert engine_meta["source_onnx_sha256"] == hashlib.sha256(onnx_path.read_bytes()).hexdigest()
assert hashlib.sha256(engine_path.read_bytes()).hexdigest() == engine_meta["engine_sha256"]
PY

echo "==== DIAGNOSTIC ONLY: original eager vs patched eager vs TensorRT ===="
CUDA_VISIBLE_DEVICES=0 python probe_vae_fp32_norm_diagnostic.py \
  --engine "$ENGINE" \
  --checkpoint-dir "$CKPT" \
  --warmup "$WARMUP" \
  --iterations "$ITERATIONS" \
  --parity-inputs "$PARITY_INPUTS" \
  --max-patched-vs-original-rel-rmse "$MAX_PATCHED_ORIGINAL" \
  --max-trt-vs-patched-rel-rmse "$MAX_TRT_PATCHED" \
  --max-trt-vs-original-rel-rmse "$MAX_TRT_ORIGINAL" \
  --min-trt-speedup-vs-original "$MIN_TRT_SPEEDUP" \
  --json-output "$PROBE_JSON" \
  2>&1 | tee "$OUT/probe_DIAGNOSTIC_ONLY.log"

[[ -s "$PROBE_JSON" ]] || fatal "diagnostic probe JSON missing"
python - "$PROBE_JSON" <<'PY'
import json
import pathlib
import sys

payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
assert payload["diagnostic_only"] is True
assert payload["deployable"] is False
assert payload["checkpoint_identity"]["matches"] is True
assert payload["parity_inputs"] >= 3
assert all(payload["all_finite"].values())
assert payload["verdict"] == "PASS"
PY
