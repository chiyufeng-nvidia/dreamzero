#!/bin/bash
# Site policy (account, partition, QOS, and log destination) is supplied by the
# executor, not embedded in this portable job.
#SBATCH -t 02:00:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --job-name=dz-vae-matrix

# Diagnose non-finite strongly typed level-5 VAE engines without weakening the
# production gate.  Rebuild both static shapes as (a) strongly typed level 3 and
# (b) weakly typed with BF16 as the only precision flag at level 3, then probe
# finite output, relRMSE, and speedup.  No serving backend is installed here.
# Required: ONNX_DIR=<directory containing audited t9/t33 BF16 ONNX files>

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
ONNX_DIR="${ONNX_DIR:?set ONNX_DIR=<audited VAE ONNX directory>}"
JOB_KEY="${SLURM_JOB_ID:-manual_$(date -u +%Y%m%dT%H%M%SZ)}"
OUT="${OUT:-$ARTIFACT_ROOT/results/vae_precision_matrix_${JOB_KEY}}"
MAX_RELRMSE="${MAX_VAE_RELRMSE:-1e-3}"
MIN_SPEEDUP="${MIN_VAE_SPEEDUP:-1.0}"

[[ "$ONNX_DIR" = /* && -d "$ONNX_DIR" ]] || fatal "ONNX_DIR must be absolute"
if [[ -d "$OUT" && -n "$(ls -A "$OUT")" ]]; then
  fatal "OUT already exists and is non-empty: $OUT"
fi
for frames in 9 33; do
  [[ -s "$ONNX_DIR/WanVAE_encode_t${frames}_bf16.onnx" ]] || \
    fatal "missing audited T=$frames ONNX in $ONNX_DIR"
done

mkdir -p "$OUT/engines"
export DREAMZERO_ROOT="$REPO"
export DREAMZERO_CHECKPOINT="$CKPT"
export HF_HOME="${HF_HOME:-$ARTIFACT_ROOT/cache/huggingface}"
if [[ -n "${WAM_ENV_ACTIVATE:-}" ]]; then
  [[ -r "$WAM_ENV_ACTIVATE" ]] || fatal "WAM_ENV_ACTIVATE is not readable: $WAM_ENV_ACTIVATE"
  source "$WAM_ENV_ACTIVATE" || fatal "environment activation failed: $WAM_ENV_ACTIVATE"
fi
command -v python >/dev/null 2>&1 || fatal "python is unavailable after environment activation"
cd "$KV_DIR"

python - "$MAX_RELRMSE" "$MIN_SPEEDUP" <<'PY'
import math, sys
for name, raw in zip(("MAX_VAE_RELRMSE", "MIN_VAE_SPEEDUP"), sys.argv[1:]):
    value = float(raw)
    if not math.isfinite(value) or value < 0:
        raise SystemExit(f"FATAL: {name} must be finite and non-negative")
PY

{
  printf 'job_id=%s\n' "$JOB_KEY"
  printf 'host=%s\n' "$(hostname)"
  printf 'utc_start=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'onnx_dir=%s\n' "$(realpath "$ONNX_DIR")"
  printf 'optimization_level=3\n'
  printf 'variants=strong_o3,weak_bf16_o3\n'
  printf 'max_vae_relrmse=%s\n' "$MAX_RELRMSE"
  printf 'min_vae_speedup=%s\n' "$MIN_SPEEDUP"
} > "$OUT/config.env"
sha256sum "$ONNX_DIR/WanVAE_encode_t9_bf16.onnx" \
          "$ONNX_DIR/WanVAE_encode_t33_bf16.onnx" > "$OUT/onnx_sha256.txt"
nvidia-smi --query-gpu=index,name,uuid,driver_version --format=csv,noheader \
  > "$OUT/gpus.csv"

echo "VAE_PRECISION_MATRIX_START job=$JOB_KEY host=$(hostname) out=$OUT"

for variant in strong_o3 weak_bf16_o3; do
  for frames in 9 33; do
    onnx="$ONNX_DIR/WanVAE_encode_t${frames}_bf16.onnx"
    engine="$OUT/engines/WanVAE_encode_t${frames}_${variant}.trt"
    args=(
      --onnx-path "$onnx"
      --engine-path "$engine"
      --workspace-gib 64
      --optimization-level 3
    )
    if [[ "$variant" == weak_bf16_o3 ]]; then
      args+=(--weakly-typed-bf16)
    fi

    echo "==== build variant=$variant T=$frames ===="
    set +e
    CUDA_VISIBLE_DEVICES=0 python build_engine_vae.py "${args[@]}" \
      2>&1 | tee "$OUT/build_${variant}_t${frames}.log"
    build_rcs=("${PIPESTATUS[@]}")
    set -e
    printf 'builder_rc=%s\ntee_rc=%s\n' "${build_rcs[0]}" "${build_rcs[1]}" \
      > "$OUT/build_${variant}_t${frames}.rc"
    if (( build_rcs[0] != 0 || build_rcs[1] != 0 )); then
      echo "MATRIX_BUILD_FAIL variant=$variant T=$frames rc=${build_rcs[*]}"
      continue
    fi

    echo "==== probe variant=$variant T=$frames ===="
    set +e
    CUDA_VISIBLE_DEVICES=0 python probe_vae_backends.py \
      --frames "$frames" --engine "$engine" --backends eager,trt \
      --warmup 4 --iterations 15 --parity-inputs 3 \
      --json-output "$OUT/probe_${variant}_t${frames}.json" \
      2>&1 | tee "$OUT/probe_${variant}_t${frames}.log"
    probe_rcs=("${PIPESTATUS[@]}")
    set -e
    printf 'probe_rc=%s\ntee_rc=%s\n' "${probe_rcs[0]}" "${probe_rcs[1]}" \
      > "$OUT/probe_${variant}_t${frames}.rc"
    echo "MATRIX_PROBE_DONE variant=$variant T=$frames rc=${probe_rcs[*]}"
  done
done

sha256sum "$OUT"/engines/*.trt > "$OUT/engines_sha256.txt" 2>/dev/null || true
set +e
python - "$OUT" "$MAX_RELRMSE" "$MIN_SPEEDUP" <<'PY' | tee "$OUT/summary.json"
import json
import math
import pathlib
import sys

out = pathlib.Path(sys.argv[1])
max_relrmse = float(sys.argv[2])
min_speedup = float(sys.argv[3])
variants = ("strong_o3", "weak_bf16_o3")
rows = []
passing = []


def read_rc(path):
    if not path.is_file():
        return None
    values = {}
    for line in path.read_text().splitlines():
        key, raw = line.split("=", 1)
        values[key] = int(raw)
    return values


for variant in variants:
    variant_ok = True
    for frames in (9, 33):
        path = out / f"probe_{variant}_t{frames}.json"
        build_rc = read_rc(out / f"build_{variant}_t{frames}.rc")
        probe_rc = read_rc(out / f"probe_{variant}_t{frames}.rc")
        if not path.is_file():
            rows.append({
                "variant": variant,
                "frames": frames,
                "missing": True,
                "build_rc": build_rc,
                "probe_rc": probe_rc,
            })
            variant_ok = False
            continue
        payload = json.loads(path.read_text())
        trt = payload["results"]["trt"]
        parity = trt["parity"]
        observed_relrmse = float(parity["max_relative_rmse"])
        row = {
            "variant": variant,
            "frames": frames,
            "all_finite": parity["all_finite"],
            "max_relative_rmse": (
                observed_relrmse if math.isfinite(observed_relrmse) else None
            ),
            "speedup_vs_eager": trt["speedup_vs_eager"],
            "median_ms": trt["timing"]["median_ms"],
            "build_rc": build_rc,
            "probe_rc": probe_rc,
        }
        row["passes"] = bool(
            build_rc == {"builder_rc": 0, "tee_rc": 0}
            and probe_rc == {"probe_rc": 0, "tee_rc": 0}
            and row["all_finite"]
            and row["max_relative_rmse"] is not None
            and row["max_relative_rmse"] <= max_relrmse
            and row["speedup_vs_eager"] >= min_speedup
        )
        variant_ok &= row["passes"]
        rows.append(row)
    if variant_ok:
        passing.append(variant)
result = {
    "kind": "dreamzero_vae_trt_precision_matrix",
    "max_relative_rmse": max_relrmse,
    "min_speedup": min_speedup,
    "rows": rows,
    "passing_variants": passing,
    "verdict": "PASS" if passing else "FAIL",
}
print(json.dumps(result, indent=2, allow_nan=False))
raise SystemExit(0 if passing else 1)
PY
summary_rcs=("${PIPESTATUS[@]}")
set -e
printf 'utc_finish=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/config.env"
if (( summary_rcs[0] != 0 || summary_rcs[1] != 0 )); then
  echo "VAE_PRECISION_MATRIX_FAIL out=$OUT rc=${summary_rcs[*]}" >&2
  exit 1
fi
echo "VAE_PRECISION_MATRIX_PASS out=$OUT"
