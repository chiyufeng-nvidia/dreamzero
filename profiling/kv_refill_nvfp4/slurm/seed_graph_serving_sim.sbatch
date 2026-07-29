#!/bin/bash
# Site policy (account, partition, QOS, and log destination) is supplied by the
# executor, not embedded in this portable job.
#SBATCH -t 03:30:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --job-name=dz-seed-graph

# Same-engine two-rank parity gate for the eager one-frame seed CUDA Graph.
# Model, engine, observations, and all non-seed backends are identical.  The
# candidate additionally enables capture/replay plus its correctness guards:
# first-replay bit identity and full model-state auditing.  The audit makes the
# timing summary conservative; it is not the final performance measurement.
# The job gates complete serving records and persisted KV evidence exactly.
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
CHUNKS="${SEED_GRAPH_CHUNKS:-12}"
WARMUP_ITERS="${DZ_SEED_CUDA_GRAPH_WARMUP_ITERS:-3}"
JOB_KEY="${SLURM_JOB_ID:-manual_$(date -u +%Y%m%dT%H%M%SZ)}"
OUT="${OUT:-$ARTIFACT_ROOT/results/seed_graph_ab_${JOB_KEY}}"
CACHE_ROOT="${WAM_CACHE_DIR:-$ARTIFACT_ROOT/cache/seed_graph_ab_${JOB_KEY}}"

[[ "$ENGINE" = /* && -s "$ENGINE" ]] || fatal "missing absolute v6 engine: $ENGINE"
if [[ ! "$CHUNKS" =~ ^[0-9]+$ ]] || (( CHUNKS < 12 || CHUNKS % 4 != 0 )); then
  fatal "SEED_GRAPH_CHUNKS must be at least 12 and a multiple of four"
fi
[[ "$WARMUP_ITERS" =~ ^[0-9]+$ ]] && (( WARMUP_ITERS >= 1 )) || \
  fatal "DZ_SEED_CUDA_GRAPH_WARMUP_ITERS must be a positive integer"
if [[ -d "$OUT" && -n "$(ls -A "$OUT")" ]]; then
  fatal "OUT already exists and is non-empty: $OUT"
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
export COMPILE_DIT_BLOCKS=false
export DZ_UNIFIED_V6_ENGINE="$ENGINE"
export DZ_UNIFIED_SEED_MODE=eager-resident
export DZ_CACHE_PROMPT_EMBEDDINGS=true
export DZ_PROMPT_CACHE_MAX_ENTRIES=8
export DZ_PROMPT_CACHE_VERBOSE=false
export DZ_OFFLOAD_ENCODERS=false
export DZ_COMPILE_VAE=false
export DZ_WARM_VAE_COMPILE=false
unset LOAD_TRT_ENGINE LOAD_REFILL_TRT_ENGINE LOAD_REFILL_NVFP4_ENGINE \
      DZ_UNIFIED_ENGINE DZ_DUAL_REFILL_ENGINE \
      DZ_VAE_T9_ENGINE DZ_VAE_T33_ENGINE

if [[ -n "${WAM_ENV_ACTIVATE:-}" ]]; then
  [[ -r "$WAM_ENV_ACTIVATE" ]] || fatal "WAM_ENV_ACTIVATE is not readable: $WAM_ENV_ACTIVATE"
  source "$WAM_ENV_ACTIVATE" || fatal "environment activation failed: $WAM_ENV_ACTIVATE"
fi
command -v python >/dev/null 2>&1 || fatal "python is unavailable after environment activation"
cd "$KV_DIR"
python -m py_compile seed_cuda_graph.py serve_launcher_unified.py

ENGINE_REALPATH="$(realpath "$ENGINE")"
ENGINE_SHA256="$(sha256sum "$ENGINE" | awk '{print $1}')"
SOURCE_SHA256="$(sha256sum seed_cuda_graph.py serve_launcher_unified.py)"
{
  printf 'job_id=%s\n' "$JOB_KEY"
  printf 'host=%s\n' "$(hostname)"
  printf 'utc_start=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'engine_path=%s\n' "$ENGINE_REALPATH"
  printf 'engine_sha256=%s\n' "$ENGINE_SHA256"
  printf 'chunks=%s\n' "$CHUNKS"
  printf 'obs_seed=123\ntorch_seed=123\nworld_size=2\n'
  printf 'prompt_cache=true\nvae_compile=false\nvae_trt=false\n'
  printf 'seed_mode=eager-resident\n'
  printf 'baseline_seed_graph=false\n'
  printf 'candidate_seed_graph=true\n'
  printf 'candidate_verify_first=true\n'
  printf 'candidate_verify_state=true\n'
  printf 'seed_graph_warmup_iters=%s\n' "$WARMUP_ITERS"
  printf 'timing_is_conservative=true\n'
} > "$OUT/config.env"
printf '%s  %s\n' "$ENGINE_SHA256" "$ENGINE_REALPATH" > "$OUT/engine_sha256.txt"
printf '%s\n' "$SOURCE_SHA256" > "$OUT/source_sha256.txt"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total \
  --format=csv,noheader > "$OUT/gpus.csv"

echo "SEED_GRAPH_AB_START job=$JOB_KEY host=$(hostname) out=$OUT"
echo "engine=$ENGINE_REALPATH sha256=$ENGINE_SHA256"

run_leg() {
  local tag="$1"
  local graph="$2"
  local verify="$3"
  local verify_state="$4"
  local cache="$CACHE_ROOT/$tag"
  local log="$OUT/${tag}.log"
  local monitor rc tee_rc launcher_count
  local -a pipeline_rc
  mkdir -p "$cache/triton" "$cache/inductor"

  nvidia-smi --query-gpu=timestamp,index,memory.used \
    --format=csv,noheader,nounits -l 1 > "$OUT/${tag}_vram.csv" 2>&1 &
  monitor=$!
  set +e
  DZ_SEED_CUDA_GRAPH="$graph" \
  DZ_SEED_CUDA_GRAPH_VERIFY="$verify" \
  DZ_SEED_CUDA_GRAPH_VERIFY_STATE="$verify_state" \
  DZ_SEED_CUDA_GRAPH_WARMUP_ITERS="$WARMUP_ITERS" \
  TRITON_CACHE_DIR="$cache/triton" \
  TORCHINDUCTOR_CACHE_DIR="$cache/inductor" \
  CUDA_VISIBLE_DEVICES=0,1 \
    python -m torch.distributed.run --standalone --nproc_per_node=2 \
      serving_sim.py --tag "$tag" --out-dir "$OUT" --model-path "$CKPT" \
      --chunks "$CHUNKS" --obs-seed 123 --torch-seed 123 \
      2>&1 | tee "$log"
  pipeline_rc=("${PIPESTATUS[@]}")
  rc="${pipeline_rc[0]}"
  tee_rc="${pipeline_rc[1]}"
  set -e
  kill "$monitor" 2>/dev/null || true
  wait "$monitor" 2>/dev/null || true
  (( rc == 0 )) || fatal "$tag serving leg failed with rc=$rc"
  (( tee_rc == 0 )) || fatal "$tag log tee failed with rc=$tee_rc"
  [[ "$(grep -cF '[prompt-cache] enabled' "$log" || true)" -eq 2 ]] || \
    fatal "$tag: prompt cache did not initialize on both ranks"
  [[ "$(grep -cF '[prompt-cache] miss encoded' "$log" || true)" -eq 2 ]] || \
    fatal "$tag: expected exactly one prompt miss on each rank"
  launcher_count="$(grep -cF 'vae_compile=False, vae_warmup=False, vae_trt=False' \
    "$log" || true)"
  [[ "$launcher_count" -eq 2 ]] || \
    fatal "$tag: non-seed encoder backend contract was not identical on both ranks"
  if [[ "$graph" == true ]]; then
    [[ "$(grep -cF 'seed_cudagraph=True' "$log" || true)" -eq 2 ]] || \
      fatal "$tag: launcher did not enable the graph on both ranks"
    [[ "$(grep -cF 'verify_first=True, verify_state=True' "$log" || true)" -eq 2 ]] || \
      fatal "$tag: graph verification guards were not armed on both ranks"
    [[ "$(grep -cF '[seed-cudagraph] capture complete:' "$log" || true)" -eq 2 ]] || \
      fatal "$tag: graph did not capture on both ranks"
    [[ "$(grep -cF '[seed-cudagraph] first replay is bit-exact vs eager' "$log" || true)" -eq 2 ]] || \
      fatal "$tag: first replay did not verify bit-exact on both ranks"
  else
    [[ "$(grep -cF 'seed_cudagraph=False' "$log" || true)" -eq 2 ]] || \
      fatal "$tag: launcher did not disable the graph on both ranks"
    [[ "$(grep -cF '[seed-cudagraph]' "$log" || true)" -eq 0 ]] || \
      fatal "$tag: baseline unexpectedly executed the seed graph path"
  fi
}

run_leg seed_eager false false false
run_leg seed_graph true true true

set +e
RANK0_TEE_RC=0
RANK1_TEE_RC=0
KV_TEE_RC=0
python serving_sim.py \
  --compare "$OUT/servingsim_seed_eager.npz" "$OUT/servingsim_seed_graph.npz" \
  --max-action-relrmse 0 --max-video-relrmse 0 \
  2>&1 | tee "$OUT/compare_rank0.log"
RANK0_PIPE_RC=("${PIPESTATUS[@]}")
RANK0_RC="${RANK0_PIPE_RC[0]}"
RANK0_TEE_RC="${RANK0_PIPE_RC[1]}"
python serving_sim.py \
  --compare "$OUT/servingsim_seed_eager_rank1.npz" "$OUT/servingsim_seed_graph_rank1.npz" \
  --max-action-relrmse 0 --max-video-relrmse 0 \
  2>&1 | tee "$OUT/compare_rank1.log"
RANK1_PIPE_RC=("${PIPESTATUS[@]}")
RANK1_RC="${RANK1_PIPE_RC[0]}"
RANK1_TEE_RC="${RANK1_PIPE_RC[1]}"
python - "$OUT" <<'PY' | tee "$OUT/kv_exact.json"
import json
import sys
import numpy as np

out = sys.argv[1]
fields = (
    "initial_kv_len", "initial_kv_norm", "initial_kv_hash",
    "initial_kv_layer_lens", "initial_kv_layer_shapes",
    "initial_kv_layer_dtypes", "initial_kv_layer_finite",
    "kv_lens", "kv_norms", "kv_hashes", "kv_layer_lens",
    "kv_layer_shapes", "kv_layer_dtypes", "kv_layer_finite",
)
failures = []
for rank, suffix in ((0, ""), (1, "_rank1")):
    with np.load(f"{out}/servingsim_seed_eager{suffix}.npz", allow_pickle=False) as a, \
         np.load(f"{out}/servingsim_seed_graph{suffix}.npz", allow_pickle=False) as b:
        for field in fields:
            if not np.array_equal(a[field], b[field]):
                failures.append({"rank": rank, "field": field})
result = {"verdict": "PASS" if not failures else "FAIL", "failures": failures}
print(json.dumps(result, indent=2))
if failures:
    raise SystemExit(1)
PY
KV_PIPE_RC=("${PIPESTATUS[@]}")
KV_RC="${KV_PIPE_RC[0]}"
KV_TEE_RC="${KV_PIPE_RC[1]}"
set -e

python profiling/summarize_encoder_ab.py \
  "$OUT/seed_eager.log" "$OUT/seed_graph.log" --chunks "$CHUNKS" \
  --baseline-label seed_eager --candidate-label seed_graph \
  --config "$OUT/config.env" --out-json "$OUT/timing_summary.json" \
  --out-markdown "$OUT/timing_summary.md" \
  2>&1 | tee "$OUT/timing_summary.log"

[[ "$(sha256sum "$ENGINE" | awk '{print $1}')" == "$ENGINE_SHA256" ]] || \
  fatal "engine changed during the A/B"
[[ "$(sha256sum seed_cuda_graph.py serve_launcher_unified.py)" == "$SOURCE_SHA256" ]] || \
  fatal "seed graph source changed during the A/B"
printf 'utc_finish=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/config.env"
if (( RANK0_RC != 0 || RANK0_TEE_RC != 0 ||
      RANK1_RC != 0 || RANK1_TEE_RC != 0 ||
      KV_RC != 0 || KV_TEE_RC != 0 )); then
  echo "SEED_GRAPH_AB_FAIL rank0_rc=$RANK0_RC rank0_tee_rc=$RANK0_TEE_RC " \
       "rank1_rc=$RANK1_RC rank1_tee_rc=$RANK1_TEE_RC " \
       "kv_rc=$KV_RC kv_tee_rc=$KV_TEE_RC out=$OUT" >&2
  exit 1
fi
echo "SEED_GRAPH_AB_PASS out=$OUT (timing includes full model-state audit)"
