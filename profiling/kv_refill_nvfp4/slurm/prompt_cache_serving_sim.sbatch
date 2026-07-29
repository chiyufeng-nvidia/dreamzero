#!/bin/bash
# Site policy (account, partition, QOS, and log destination) is supplied by the
# executor, not embedded in this portable job.
#SBATCH -t 03:30:00
#SBATCH --nodes=1
# The allocation requests four GPUs; each leg uses GPUs 0 and 1 for the
# deployed two-rank CFG topology.
#SBATCH --gpus-per-node=4
#SBATCH --job-name=dz-prompt-cache-ab

# Deterministic prompt-result-cache A/B gate on the same v6 engine:
#   A: cache disabled; the text encoder executes for every request
#   B: cache enabled; one miss per rank, then one hit per action request
#
# VAE compile/TRT and seed CUDA graphs are disabled in both arms. The gate
# requires exact equality of both ranks' complete serving-sim archives, not a
# relaxed trajectory tolerance.
#
# Required:
#   ENGINE=/absolute/path/to/the/v6.trt
# Optional:
#   PROMPT_CACHE_AB_CHUNKS=12       (measured chunks; >=12, multiple of four)
#   PROMPT_CACHE_AB_WARMUP_CHUNKS=4 (unmeasured; >=4, multiple of four)
#   SERVING_SIM_TORCH_SEED=123      (shared observation and torch RNG seed)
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
PROMPT_CACHE_AB_CHUNKS="${PROMPT_CACHE_AB_CHUNKS:-12}"
PROMPT_CACHE_AB_WARMUP_CHUNKS="${PROMPT_CACHE_AB_WARMUP_CHUNKS:-4}"
SERVING_SIM_TORCH_SEED="${SERVING_SIM_TORCH_SEED:-123}"
JOB_KEY="${SLURM_JOB_ID:-manual_$(date -u +%Y%m%dT%H%M%SZ)}"
MANUAL_OUT="$ARTIFACT_ROOT/results/prompt_cache_ab_${JOB_KEY}"
OUT="${OUT:-$MANUAL_OUT}"
CACHE_ROOT="${WAM_CACHE_DIR:-$ARTIFACT_ROOT/cache/prompt_cache_ab_${JOB_KEY}}"

[[ -s "$ENGINE" ]] || fatal "v6 engine missing or empty: $ENGINE"
[[ "$ENGINE" = /* ]] || fatal "ENGINE must be an absolute path"
[[ "$OUT" = /* ]] || fatal "OUT must be an absolute path"
if [[ ! "$PROMPT_CACHE_AB_CHUNKS" =~ ^[0-9]+$ ]] || \
   (( PROMPT_CACHE_AB_CHUNKS < 12 || PROMPT_CACHE_AB_CHUNKS % 4 != 0 )); then
  fatal "PROMPT_CACHE_AB_CHUNKS must be at least 12 and a multiple of four"
fi
if [[ ! "$PROMPT_CACHE_AB_WARMUP_CHUNKS" =~ ^[0-9]+$ ]] || \
   (( PROMPT_CACHE_AB_WARMUP_CHUNKS < 4 || PROMPT_CACHE_AB_WARMUP_CHUNKS % 4 != 0 )); then
  fatal "PROMPT_CACHE_AB_WARMUP_CHUNKS must be at least 4 and a multiple of four"
fi
if [[ ! "$SERVING_SIM_TORCH_SEED" =~ ^(0|[1-9][0-9]*)$ ]]; then
  fatal "SERVING_SIM_TORCH_SEED must be a canonical non-negative integer"
fi
PROMPT_CACHE_AB_TOTAL_CHUNKS=$((
  PROMPT_CACHE_AB_WARMUP_CHUNKS + PROMPT_CACHE_AB_CHUNKS
))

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
export DZ_PROMPT_CACHE_MAX_ENTRIES=8
export DZ_OFFLOAD_ENCODERS=false
export DZ_COMPILE_VAE=false
export DZ_WARM_VAE_COMPILE=false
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
python -m py_compile prompt_result_cache.py serve_launcher_unified.py serving_sim.py \
  profiling/prompt_cache_attempt_lifecycle.py \
  "$REPO/groot/vla/profiling/prompt_cache_ab.py" || \
  fatal "prompt-cache stage sources do not compile"
python profiling/prompt_cache_attempt_lifecycle.py prepare-output-dir \
  --artifact-root "$ARTIFACT_ROOT" \
  --output-dir "$OUT" \
  --manual-output "$MANUAL_OUT" || \
  fatal "prompt-cache output cannot be prepared safely"
OUT="$(realpath -e -- "$OUT")" || \
  fatal "cannot resolve prepared prompt-cache output: $OUT"

ENGINE_REALPATH="$(realpath "$ENGINE")"
ENGINE_SHA256="$(sha256sum "$ENGINE" | awk '{print $1}')"
SOURCE_SHA256="$(
  sha256sum prompt_result_cache.py serve_launcher_unified.py serving_sim.py \
    profiling/prompt_cache_attempt_lifecycle.py \
    "$REPO/groot/vla/profiling/prompt_cache_ab.py"
)"
if GIT_COMMIT="$(git -C "$STUDY" rev-parse HEAD 2>/dev/null)"; then
  GIT_DIRTY="$(git -C "$STUDY" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
else
  GIT_COMMIT=unavailable_rsync_deployment
  GIT_DIRTY=unavailable
fi

{
  printf 'stage_id=prompt-cache-ab\n'
  printf 'output_dir=%s\n' "$OUT"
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
  printf 'chunks=%s\n' "$PROMPT_CACHE_AB_CHUNKS"
  printf 'warmup_chunks=%s\n' "$PROMPT_CACHE_AB_WARMUP_CHUNKS"
  printf 'total_chunks=%s\n' "$PROMPT_CACHE_AB_TOTAL_CHUNKS"
  printf 'timing_resolution_s=0.01\n'
  printf 'obs_seed=%s\n' "$SERVING_SIM_TORCH_SEED"
  printf 'torch_seed=%s\n' "$SERVING_SIM_TORCH_SEED"
  printf 'world_size=2\n'
  printf 'cuda_visible_devices=0,1\n'
  printf 'num_dit_steps=4\n'
  printf 'dynamic_cache_schedule=false\n'
  printf 'seed_mode=eager-resident\n'
  printf 'seed_cuda_graph=false\n'
  printf 'prompt_cache_baseline=false\n'
  printf 'prompt_cache_candidate=true\n'
  printf 'prompt_cache_max_entries=8\n'
  printf 'offload_encoders=false\n'
  printf 'vae_compile=false\n'
  printf 'vae_trt=false\n'
  printf 'max_action_relrmse=0\n'
  printf 'max_video_relrmse=0\n'
} > "$OUT/config.env"
printf '%s  %s\n' "$ENGINE_SHA256" "$ENGINE_REALPATH" > "$OUT/engine_sha256.txt"
printf '%s\n' "$SOURCE_SHA256" > "$OUT/source_sha256.txt"
nvidia-smi --query-gpu=index,name,uuid,driver_version --format=csv,noheader \
  > "$OUT/gpus.csv" 2> "$OUT/gpus.err" || true

echo "prompt-cache A/B start: $(date)"
echo "host=$(hostname) out=$OUT"
echo "engine=$ENGINE_REALPATH sha256=$ENGINE_SHA256"
echo "warmup_chunks=$PROMPT_CACHE_AB_WARMUP_CHUNKS " \
     "measured_chunks=$PROMPT_CACHE_AB_CHUNKS " \
     "total_chunks=$PROMPT_CACHE_AB_TOTAL_CHUNKS " \
     "seed=$SERVING_SIM_TORCH_SEED " \
     "exact_action_limit=0 exact_video_limit=0"

count_fixed_marker() {
  # Distributed ranks can append to the same log concurrently, placing two
  # complete markers on one physical line. Count occurrences, not lines.
  { grep -oF "$1" "$2" 2>/dev/null || true; } | wc -l | tr -d '[:space:]'
}

run_leg() {
  local tag="$1"
  local cache_enabled="$2"
  local cache_verbose=false
  local log="$OUT/${tag}.log"
  local cache_root="$CACHE_ROOT/$tag"

  if [[ "$cache_enabled" == true ]]; then
    cache_verbose=true
  fi
  mkdir -p "$cache_root/triton" "$cache_root/inductor"
  echo "==== leg=$tag DZ_CACHE_PROMPT_EMBEDDINGS=$cache_enabled ===="
  DZ_CACHE_PROMPT_EMBEDDINGS="$cache_enabled" \
  DZ_PROMPT_CACHE_VERBOSE="$cache_verbose" \
  TRITON_CACHE_DIR="$cache_root/triton" \
  TORCHINDUCTOR_CACHE_DIR="$cache_root/inductor" \
  CUDA_VISIBLE_DEVICES=0,1 \
    python -m torch.distributed.run --standalone --nproc_per_node=2 \
      serving_sim.py --tag "$tag" --out-dir "$OUT" --model-path "$CKPT" \
      --chunks "$PROMPT_CACHE_AB_TOTAL_CHUNKS" \
      --obs-seed "$SERVING_SIM_TORCH_SEED" \
      --torch-seed "$SERVING_SIM_TORCH_SEED" \
      2>&1 | tee "$log"

  local seed_count enabled_count disabled_count miss_count hit_count
  local compile_count warm_count expected_hits
  seed_count="$(
    count_fixed_marker \
      "[serving-sim] deterministic torch seed=$SERVING_SIM_TORCH_SEED" "$log"
  )"
  enabled_count="$(count_fixed_marker '[prompt-cache] enabled' "$log")"
  disabled_count="$(count_fixed_marker '[prompt-cache] disabled' "$log")"
  miss_count="$(count_fixed_marker '[prompt-cache] miss encoded' "$log")"
  hit_count="$(count_fixed_marker '[prompt-cache] hit' "$log")"
  compile_count="$(count_fixed_marker '[vae-compile] isolated VAE encode compile enabled' "$log")"
  warm_count="$(count_fixed_marker '[vae-compile] static T=9,T=33 warmup complete' "$log")"

  [[ "$seed_count" -eq 2 ]] || \
    fatal "$tag: expected deterministic seed banner on two ranks, found $seed_count"
  [[ "$compile_count" -eq 0 && "$warm_count" -eq 0 ]] || \
    fatal "$tag: VAE compile unexpectedly active (compile=$compile_count warm=$warm_count)"

  if [[ "$cache_enabled" == true ]]; then
    expected_hits=$((2 * PROMPT_CACHE_AB_TOTAL_CHUNKS))
    [[ "$enabled_count" -eq 2 && "$disabled_count" -eq 0 ]] || \
      fatal "$tag: expected cache enabled on two ranks (enabled=$enabled_count disabled=$disabled_count)"
    [[ "$miss_count" -eq 2 ]] || \
      fatal "$tag: expected one initial cache miss per rank, found $miss_count"
    [[ "$hit_count" -eq "$expected_hits" ]] || \
      fatal "$tag: expected $expected_hits cache hits, found $hit_count"
  else
    [[ "$disabled_count" -eq 2 && "$enabled_count" -eq 0 ]] || \
      fatal "$tag: expected cache disabled on two ranks (disabled=$disabled_count enabled=$enabled_count)"
    [[ "$miss_count" -eq 0 && "$hit_count" -eq 0 ]] || \
      fatal "$tag: disabled cache emitted miss/hit markers (miss=$miss_count hit=$hit_count)"
  fi
}

run_leg prompt_cache_off false
run_leg prompt_cache_on true

echo "==== exact parity: rank 0 (conditional / kv_cache1) ===="
set +e
python serving_sim.py \
  --compare "$OUT/servingsim_prompt_cache_off.npz" \
            "$OUT/servingsim_prompt_cache_on.npz" \
  --max-action-relrmse 0 --max-video-relrmse 0 \
  2>&1 | tee "$OUT/compare_rank0.log"
RANK0_COMPARE_RC="${PIPESTATUS[0]}"

echo "==== exact parity: rank 1 (unconditional / kv_cache_neg) ===="
python serving_sim.py \
  --compare "$OUT/servingsim_prompt_cache_off_rank1.npz" \
            "$OUT/servingsim_prompt_cache_on_rank1.npz" \
  --max-action-relrmse 0 --max-video-relrmse 0 \
  2>&1 | tee "$OUT/compare_rank1.log"
RANK1_COMPARE_RC="${PIPESTATUS[0]}"

# serving_sim.py gates exact actions/videos and each arm's state integrity. For
# a pure result cache, every saved state fingerprint and piece of evidence must
# also be identical, so compare the complete rank archives field by field.
python - \
  "$OUT/servingsim_prompt_cache_off.npz" \
  "$OUT/servingsim_prompt_cache_on.npz" \
  "$OUT/servingsim_prompt_cache_off_rank1.npz" \
  "$OUT/servingsim_prompt_cache_on_rank1.npz" <<'PY'
import sys

import numpy as np


def check_exact(baseline_path, candidate_path):
    failures = []
    with np.load(baseline_path, allow_pickle=False) as baseline, \
         np.load(candidate_path, allow_pickle=False) as candidate:
        baseline_fields = set(baseline.files)
        candidate_fields = set(candidate.files)
        if baseline_fields != candidate_fields:
            failures.append(
                f"field mismatch baseline_only={sorted(baseline_fields - candidate_fields)} "
                f"candidate_only={sorted(candidate_fields - baseline_fields)}"
            )
        for field in sorted(baseline_fields & candidate_fields):
            if not np.array_equal(baseline[field], candidate[field]):
                failures.append(field)
    if failures:
        print(
            f"[prompt-cache] exact archive FAIL: {baseline_path} vs "
            f"{candidate_path}: {', '.join(failures)}",
            file=sys.stderr,
        )
        return False
    print(f"[prompt-cache] exact archive PASS: {baseline_path} vs {candidate_path}")
    return True


results = [
    check_exact(baseline_path, candidate_path)
    for baseline_path, candidate_path in zip(sys.argv[1::2], sys.argv[2::2])
]
raise SystemExit(0 if all(results) else 1)
PY
ARCHIVE_COMPARE_RC="$?"
set -e

echo "==== prompt-cache timing summary ===="
python profiling/summarize_encoder_ab.py \
  "$OUT/prompt_cache_off.log" "$OUT/prompt_cache_on.log" \
  --chunks "$PROMPT_CACHE_AB_TOTAL_CHUNKS" \
  --baseline-label prompt_cache_off --candidate-label prompt_cache_on \
  --config "$OUT/config.env" \
  --out-json "$OUT/timing_summary.json" \
  --out-markdown "$OUT/timing_summary_generic.md" \
  > "$OUT/timing_parser.log"

# The producer and release consumer share this exact warmed, paired validator.
PYTHONPATH="$STUDY${PYTHONPATH:+:$PYTHONPATH}" \
  PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" \
  python -m groot.vla.profiling.prompt_cache_ab \
  --timing-summary "$OUT/timing_summary.json" \
  --config "$OUT/config.env" \
  --out-json "$OUT/prompt_cache_timing.json" \
  --out-markdown "$OUT/prompt_cache_timing.md" \
  --expected-measured-chunks "$PROMPT_CACHE_AB_CHUNKS" \
  --expected-warmup-chunks "$PROMPT_CACHE_AB_WARMUP_CHUNKS" \
  --expected-world-size 2 \
  --expected-cache-entries 8

# Detect replacement or mutation of the engine during the experiment.
ENGINE_SHA256_AFTER="$(sha256sum "$ENGINE" | awk '{print $1}')"
[[ "$ENGINE_SHA256_AFTER" == "$ENGINE_SHA256" ]] || \
  fatal "engine changed during A/B: before=$ENGINE_SHA256 after=$ENGINE_SHA256_AFTER"
[[ "$(sha256sum prompt_result_cache.py serve_launcher_unified.py serving_sim.py \
              profiling/prompt_cache_attempt_lifecycle.py \
              "$REPO/groot/vla/profiling/prompt_cache_ab.py")" == \
   "$SOURCE_SHA256" ]] || fatal "serving/cache source changed during A/B"

if (( RANK0_COMPARE_RC != 0 || RANK1_COMPARE_RC != 0 || ARCHIVE_COMPARE_RC != 0 )); then
  echo "PROMPT_CACHE_AB_FAIL parity rank0_rc=$RANK0_COMPARE_RC " \
       "rank1_rc=$RANK1_COMPARE_RC archive_rc=$ARCHIVE_COMPARE_RC " \
       "out=$OUT engine_sha256=$ENGINE_SHA256" >&2
  exit 1
fi
printf 'utc_finish=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/config.env"
python profiling/prompt_cache_attempt_lifecycle.py mark-complete \
  --artifact-root "$ARTIFACT_ROOT" \
  --output-dir "$OUT" \
  --manual-output "$MANUAL_OUT" || \
  fatal "prompt-cache output could not be committed"
echo "PROMPT_CACHE_AB_PASS out=$OUT engine_sha256=$ENGINE_SHA256"
