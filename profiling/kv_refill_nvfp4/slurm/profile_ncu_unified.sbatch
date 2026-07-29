#!/bin/bash
# Site policy (account, partition, QOS, and log destination) is supplied by the
# executor, not embedded in this portable job.
#SBATCH -t 06:00:00
#SBATCH --nodes=1
# The allocation requests four GPUs; execution pins the single profiling rank.
#SBATCH --gpus-per-node=4
#SBATCH --job-name=dz-prof-ncu-uni
#
# Nsight Compute INTRA-KERNEL profile of the UNIFIED NVFP4 engine serve, one
# phase per job: NCU_MODULE=denoise (blk.dit_denoise), refill
# (blk.dit_kv_refill), or seed (eager blk.dit_kv_refill_seed).
#
# NCU is deliberately NOT used to capture a full inference or infer a phase-wide
# kernel mix: multi-pass replay perturbs timing and a launch-count prefix is not
# a representative sample.  First use NSys to identify an important kernel or
# chunk/shape, then choose one of:
#
#   NCU_CAPTURE_MODE=kernel (default)
#     NCU_KERNEL_FILTER='regex:^exact-or-anchored-demangled-name$'
#     LAUNCH_COUNT=1                 # one/few repeat instances of that kernel
#     NOTE: the details page strips namespaces from demangled names
#     (lambda(Half), not lambda(c10::Half)); the post-hoc analyzer validates
#     against that stripped form, so keep patterns namespace-free.
#
#   NCU_CAPTURE_MODE=stratum
#     NCU_CAPTURE_ACTION_CHUNK=8     # one action-chunk/KV-shape stratum
#     NCU_KERNEL_FILTER='regex:^...$' # optional: exact kernel in that stratum
#     LAUNCH_SKIP=0 LAUNCH_COUNT=64  # explicit slice; repeat jobs at other skips
#
# NCU_DETAIL_LEVEL is orthogonal to target selection:
#   summary  installed-metric-validated compact counter set
#   full     installed-set-validated full sections for one/few filtered launches
#   source   full plus supported source/SASS import and SourceCounters evidence
# Full/source captures require an anchored kernel filter and never profile an
# unbounded inference.  Native numeric exports are authoritative; NCU replay
# duration is diagnostic weighting only and never serving latency.
# The serve's cudaProfilerStart after WARMUP_ACTION_CHUNKS is honored by
# --profile-from-start off.  Warm-up chunks are earlier chunks in the SAME
# causal trajectory; this job does not imply a fresh episode reset after warmup.
# The reviewed, content-pinned 552-frame clip supports the 8+12 protocol.
# The controller's profile-clip verifier rejects fewer than 480 frames.
# In every cycle, positions 0/1/2 have regular TRT refill and position 3 has
# eager seed refill only; the stratum validator rejects impossible pairings.
# Known profiler constraints: NPROC=1 (ncu deadlocks
# 2-rank NCCL), --graph-profiling node, --clock-control base (durations inflate
# 1.5-2x — use nsys for time), keepalive-free client, never kill ncu while
# finalizing, all exports in-job.
set -o pipefail

fatal() {
  echo "FATAL: $*" >&2
  exit 2
}

ALLOCATION_BUDGET_SECONDS=21600
STARTUP_TIMEOUT_SECONDS=3000
CLIENT_TIMEOUT_SECONDS=4800
CAPTURE_WAIT_TIMEOUT_SECONDS=10200
FINALIZATION_TIMEOUT_SECONDS=1500
FINALIZATION_TERM_GRACE_SECONDS=30
FINALIZATION_KILL_GRACE_SECONDS=30
EXIT_TERM_GRACE_SECONDS=15
EXIT_KILL_GRACE_SECONDS=15
SAFETY_MARGIN_SECONDS=1800
STATIC_TIMEOUT_BUDGET_SECONDS=$((
  STARTUP_TIMEOUT_SECONDS + CLIENT_TIMEOUT_SECONDS +
  CAPTURE_WAIT_TIMEOUT_SECONDS + FINALIZATION_TIMEOUT_SECONDS +
  FINALIZATION_TERM_GRACE_SECONDS + FINALIZATION_KILL_GRACE_SECONDS +
  EXIT_TERM_GRACE_SECONDS + EXIT_KILL_GRACE_SECONDS +
  SAFETY_MARGIN_SECONDS
))
(( STATIC_TIMEOUT_BUDGET_SECONDS <= ALLOCATION_BUDGET_SECONDS )) || \
  fatal "NCU phase timeout budget exceeds the six-hour allocation"

STUDY="${WAM_STUDY_ROOT:-}"
ARTIFACT_ROOT="${WAM_ARTIFACT_ROOT:-}"
REPO="${DREAMZERO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
CKPT="${DREAMZERO_CHECKPOINT:-}"
WAN_SNAPSHOT="${DREAMZERO_WAN_SNAPSHOT:-}"
TOKENIZER_SNAPSHOT="${DREAMZERO_TOKENIZER_SNAPSHOT:-}"
STUDY_CONFIG_REQUESTED="${WAM_STUDY_CONFIG:-}"
STUDY_CONFIG_EXPECTED_SHA256="${WAM_STUDY_CONFIG_SHA256:-}"
WAN_SNAPSHOT_EXPECTED_SHA256="${WAM_DREAMZERO_WAN_SNAPSHOT_SHA256:-}"
TOKENIZER_SNAPSHOT_EXPECTED_SHA256="${WAM_DREAMZERO_UMT5_TOKENIZER_SHA256:-}"
[[ -n "$STUDY" ]] || fatal "DreamZero profiling directory is missing under DREAMZERO_ROOT"
[[ -n "$ARTIFACT_ROOT" ]] || fatal "set WAM_ARTIFACT_ROOT for generated artifacts"
[[ -n "$REPO" ]] || fatal "set DREAMZERO_ROOT to the DreamZero source checkout"
[[ -n "$CKPT" ]] || fatal "set DREAMZERO_CHECKPOINT to the model checkpoint"
[[ -n "$WAN_SNAPSHOT" ]] || fatal "set DREAMZERO_WAN_SNAPSHOT to the bound Wan snapshot"
[[ -n "$TOKENIZER_SNAPSHOT" ]] || fatal "set DREAMZERO_TOKENIZER_SNAPSHOT to the bound UMT5 tokenizer snapshot"
[[ -d "$REPO/profiling/kv_refill_nvfp4" ]] || fatal "invalid DreamZero profiling checkout: $REPO"
[[ -d "$REPO/groot" ]] || fatal "invalid DREAMZERO_ROOT: $REPO"
[[ -d "$CKPT" ]] || fatal "invalid DREAMZERO_CHECKPOINT: $CKPT"
[[ -d "$WAN_SNAPSHOT" && ! -L "$WAN_SNAPSHOT" ]] || fatal "DREAMZERO_WAN_SNAPSHOT must be a materialized directory"
[[ -d "$TOKENIZER_SNAPSHOT" && ! -L "$TOKENIZER_SNAPSHOT" ]] || fatal "DREAMZERO_TOKENIZER_SNAPSHOT must be a materialized directory"
[[ "${HF_HUB_OFFLINE:-}" == "1" ]] || fatal "bound model inputs require HF_HUB_OFFLINE=1"
[[ "${TRANSFORMERS_OFFLINE:-}" == "1" ]] || fatal "bound model inputs require TRANSFORMERS_OFFLINE=1"
[[ "$WAN_SNAPSHOT_EXPECTED_SHA256" =~ ^[0-9a-f]{64}$ ]] || fatal "set WAM_DREAMZERO_WAN_SNAPSHOT_SHA256 to the reviewed tree digest"
[[ "$TOKENIZER_SNAPSHOT_EXPECTED_SHA256" =~ ^[0-9a-f]{64}$ ]] || fatal "set WAM_DREAMZERO_UMT5_TOKENIZER_SHA256 to the reviewed tree digest"
KV_DIR="$REPO/profiling/kv_refill_nvfp4"
source "$KV_DIR/profiling/bounded_process_shutdown.sh" || \
  fatal "cannot load bounded profiler shutdown helpers"
ENGINE_MODE="${ENGINE_MODE:-v6}"
if [[ "$ENGINE_MODE" != "v6" ]]; then
  echo "FATAL: deployment golden requires ENGINE_MODE=v6 (got '$ENGINE_MODE')"
  exit 2
fi
ENGINE="${ENGINE:-}"
[[ -n "$ENGINE" ]] || fatal "set ENGINE to the v6 TensorRT engine to profile"
if [[ -n "${WAM_ENV_ACTIVATE:-}" ]]; then
  [[ -r "$WAM_ENV_ACTIVATE" ]] || fatal "WAM_ENV_ACTIVATE is not readable: $WAM_ENV_ACTIVATE"
  source "$WAM_ENV_ACTIVATE" || fatal "environment activation failed: $WAM_ENV_ACTIVATE"
fi
# Activation scripts may enable errexit in the caller. This job captures every
# native profiler/client status explicitly, so restore its intended shell mode.
set +e
set -o pipefail
trap - ERR
[[ "${DREAMZERO_WAN_SNAPSHOT:-}" == "$WAN_SNAPSHOT" ]] || fatal "environment activation changed DREAMZERO_WAN_SNAPSHOT"
[[ "${DREAMZERO_TOKENIZER_SNAPSHOT:-}" == "$TOKENIZER_SNAPSHOT" ]] || fatal "environment activation changed DREAMZERO_TOKENIZER_SNAPSHOT"
[[ "${WAM_DREAMZERO_WAN_SNAPSHOT_SHA256:-}" == "$WAN_SNAPSHOT_EXPECTED_SHA256" ]] || fatal "environment activation changed the Wan snapshot digest binding"
[[ "${WAM_DREAMZERO_UMT5_TOKENIZER_SHA256:-}" == "$TOKENIZER_SNAPSHOT_EXPECTED_SHA256" ]] || fatal "environment activation changed the tokenizer snapshot digest binding"
[[ "${HF_HUB_OFFLINE:-}" == "1" && "${TRANSFORMERS_OFFLINE:-}" == "1" ]] || fatal "environment activation disabled model-input offline mode"
command -v python >/dev/null 2>&1 || fatal "python is unavailable after environment activation"
if [[ -z "$STUDY_CONFIG_REQUESTED" ]]; then
  STUDY_CONFIG_REQUESTED="$STUDY/studies/dreamzero/study.toml"
fi
if [[ -n "${WAM_STUDY_CONFIG:-}" && "$WAM_STUDY_CONFIG" != "$STUDY_CONFIG_REQUESTED" ]]; then
  fatal "environment activation changed WAM_STUDY_CONFIG"
fi
STUDY_CONFIG="$(
  python - "$STUDY" "$STUDY_CONFIG_REQUESTED" <<'PY'
import pathlib
import sys

root = pathlib.Path(sys.argv[1]).resolve(strict=True)
requested = pathlib.Path(sys.argv[2])
if not requested.is_absolute():
    requested = root / requested
if requested.is_symlink() or not requested.is_file():
    raise SystemExit(f"study config must be a regular non-symlink file: {requested}")
resolved = requested.resolve(strict=True)
try:
    resolved.relative_to(root)
except ValueError:
    raise SystemExit(f"study config escapes WAM_STUDY_ROOT: {resolved}")
print(resolved)
PY
)" || fatal "invalid WAM_STUDY_CONFIG=$STUDY_CONFIG_REQUESTED"
STUDY_CONFIG_RELATIVE="${STUDY_CONFIG#"$STUDY"/}"
[[ "$STUDY_CONFIG_RELATIVE" != "$STUDY_CONFIG" ]] || \
  fatal "resolved study config is not within WAM_STUDY_ROOT"
export WAM_STUDY_CONFIG="$STUDY_CONFIG"
NCU="${WAM_NCU_BIN:-}"
if [[ -z "$NCU" ]]; then
  NCU="$(command -v ncu || true)"
fi
[[ -n "$NCU" && -x "$NCU" ]] || fatal "set WAM_NCU_BIN or put ncu on PATH"
VELOQ="${WAM_VELOQ:-}"
TORCH_LIB="$(python -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')"
export LD_LIBRARY_PATH="$TORCH_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# A declared campaign target is the selection source of truth for DAG runs.
# Manual exploratory jobs may omit NCU_TARGET_ID and supply the knobs below
# directly. Contract values never silently override conflicting environment.
NCU_TARGETS_FILE="${NCU_TARGETS_FILE:-$REPO/profiling/contracts/ncu-targets.json}"
NCU_CONTRACT_SHA256=""
if [[ -n "${NCU_TARGET_ID:-}" ]]; then
  [[ -f "$NCU_TARGETS_FILE" ]] || fatal "NCU target contract is missing: $NCU_TARGETS_FILE"
  TARGET_VALUES=()
  while IFS= read -r -d '' value; do
    TARGET_VALUES+=("$value")
  done < <(python - "$NCU_TARGETS_FILE" "$NCU_TARGET_ID" <<'PY'
import hashlib
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
payload = json.loads(path.read_text())
matches = [target for target in payload.get("targets", []) if target.get("id") == sys.argv[2]]
if len(matches) != 1:
    raise SystemExit(f"target {sys.argv[2]!r} is missing or duplicated in {path}")
target = matches[0]
capture = payload.get("capture_policy", {})
values = (
    target["module"],
    str(target["action_chunk"]),
    target["kernel"]["filter"],
    str(target["expected_launches"]),
    capture["capture_mode"],
    str(capture["warmup_action_chunks"]),
    str(capture["captured_action_chunks"]),
    capture["ncu_set"],
    capture["cache_control"],
    str(capture["cache_experiment"]).lower(),
    capture["replay_mode"],
    str(capture["launch_skip"]),
    capture["graph_profiling"],
    hashlib.sha256(path.read_bytes()).hexdigest(),
)
for value in values:
    sys.stdout.write(str(value) + "\0")
PY
  ) || fatal "cannot resolve NCU target $NCU_TARGET_ID"
  (( ${#TARGET_VALUES[@]} == 14 )) || fatal "NCU target resolver returned incomplete data"
  assign_target_value() {
    local name="$1" expected="$2" current="${!1:-}"
    if [[ -n "$current" && "$current" != "$expected" ]]; then
      fatal "$name=$current conflicts with target $NCU_TARGET_ID value $expected"
    fi
    printf -v "$name" '%s' "$expected"
  }
  assign_target_value NCU_MODULE "${TARGET_VALUES[0]}"
  assign_target_value NCU_CAPTURE_ACTION_CHUNK "${TARGET_VALUES[1]}"
  assign_target_value NCU_KERNEL_FILTER "${TARGET_VALUES[2]}"
  assign_target_value LAUNCH_COUNT "${TARGET_VALUES[3]}"
  assign_target_value NCU_CAPTURE_MODE "${TARGET_VALUES[4]}"
  assign_target_value WARMUP_ACTION_CHUNKS "${TARGET_VALUES[5]}"
  assign_target_value PROFILE_ACTION_CHUNKS "${TARGET_VALUES[6]}"
  assign_target_value NCU_DETAIL_LEVEL "${TARGET_VALUES[7]}"
  assign_target_value NCU_CACHE_CONTROL "${TARGET_VALUES[8]}"
  assign_target_value NCU_CACHE_EXPERIMENT "${TARGET_VALUES[9]}"
  assign_target_value NCU_REPLAY_MODE "${TARGET_VALUES[10]}"
  assign_target_value LAUNCH_SKIP "${TARGET_VALUES[11]}"
  assign_target_value NCU_GRAPH_PROFILING "${TARGET_VALUES[12]}"
  NCU_CONTRACT_SHA256="${TARGET_VALUES[13]}"
fi

NCU_MODULE="${NCU_MODULE:-denoise}"
case "$NCU_MODULE" in
  denoise) NVTX_RANGE="blk.dit_denoise" ;;
  refill)  NVTX_RANGE="blk.dit_kv_refill" ;;   # exact match; seed refills are blk.dit_kv_refill_seed (excluded)
  seed)    NVTX_RANGE="blk.dit_kv_refill_seed" ;;
  *) echo "FATAL: NCU_MODULE=denoise|refill|seed (got '$NCU_MODULE')"; exit 1 ;;
esac

NCU_CAPTURE_MODE="${NCU_CAPTURE_MODE:-kernel}"
NCU_DETAIL_LEVEL="${NCU_DETAIL_LEVEL:-summary}"
NCU_CACHE_CONTROL="${NCU_CACHE_CONTROL:-all}"
NCU_CACHE_EXPERIMENT="${NCU_CACHE_EXPERIMENT:-false}"
NCU_REPLAY_MODE="${NCU_REPLAY_MODE:-kernel}"
NCU_GRAPH_PROFILING="${NCU_GRAPH_PROFILING:-node}"
NCU_CLOCK_CONTROL="${NCU_CLOCK_CONTROL:-base}"
# The harness intentionally SIGTERMs the target after the bounded capture.
# Ignore that application status while still checking the native NCU wrapper RC.
NCU_CHECK_EXIT_CODE=no
INITIAL_INFERENCES=1
# Single-rank CFG evaluates both positive and negative prompt inputs locally.
# The two-rank deployment has one cold cache miss per rank; this one-rank NCU
# harness therefore has exactly two misses before the warmed capture window.
EXPECTED_PROMPT_CACHE_MISSES=2
CYCLE_ACTION_CHUNKS=4
WARMUP_ACTION_CHUNKS="${WARMUP_ACTION_CHUNKS:-4}"
PROFILE_ACTION_CHUNKS="${PROFILE_ACTION_CHUNKS:-12}"
PROFILE_VIDEO_DIR="${PROFILE_VIDEO_DIR:-}"
[[ -n "$PROFILE_VIDEO_DIR" ]] || fatal "set PROFILE_VIDEO_DIR to the profiling input clip"
LAUNCH_SKIP="${LAUNCH_SKIP:-0}"
NCU_SELECTION_ARGS=()
NCU_CAPTURE_ARGS=()
EXPECTED_SHAPE_PHASE=""
EXPECTED_SHAPE_KV=""

case "$NCU_DETAIL_LEVEL" in
  summary|full|source) ;;
  *) fatal "NCU_DETAIL_LEVEL=summary|full|source (got '$NCU_DETAIL_LEVEL')" ;;
esac
case "$NCU_CACHE_CONTROL" in
  all|none) NCU_CAPTURE_ARGS+=(--cache-control "$NCU_CACHE_CONTROL") ;;
  *) fatal "NCU_CACHE_CONTROL=all|none (got '$NCU_CACHE_CONTROL')" ;;
esac
case "$NCU_CACHE_EXPERIMENT" in
  true|false) ;;
  *) fatal "NCU_CACHE_EXPERIMENT=true|false (got '$NCU_CACHE_EXPERIMENT')" ;;
esac
case "$NCU_REPLAY_MODE" in
  kernel|application|range) NCU_CAPTURE_ARGS+=(--replay-mode "$NCU_REPLAY_MODE") ;;
  *) fatal "NCU_REPLAY_MODE=kernel|application|range (got '$NCU_REPLAY_MODE')" ;;
esac
[[ "$NCU_GRAPH_PROFILING" == node ]] || \
  fatal "NCU_GRAPH_PROFILING=node is required by the targeted capture contract"
case "$NCU_CLOCK_CONTROL" in
  base|none) ;;
  *) fatal "NCU_CLOCK_CONTROL=base|none (got '$NCU_CLOCK_CONTROL')" ;;
esac

for value_name in WARMUP_ACTION_CHUNKS PROFILE_ACTION_CHUNKS LAUNCH_SKIP; do
  value="${!value_name}"
  if [[ ! "$value" =~ ^[0-9]+$ ]]; then
    echo "FATAL: $value_name must be a non-negative integer (got '$value')."
    exit 2
  fi
done
if (( WARMUP_ACTION_CHUNKS < CYCLE_ACTION_CHUNKS ||
      WARMUP_ACTION_CHUNKS % CYCLE_ACTION_CHUNKS != 0 )); then
  echo "FATAL: WARMUP_ACTION_CHUNKS must be a positive multiple of $CYCLE_ACTION_CHUNKS."
  exit 2
fi
if (( PROFILE_ACTION_CHUNKS < CYCLE_ACTION_CHUNKS ||
      PROFILE_ACTION_CHUNKS % CYCLE_ACTION_CHUNKS != 0 )); then
  echo "FATAL: PROFILE_ACTION_CHUNKS must be a positive multiple of $CYCLE_ACTION_CHUNKS."
  exit 2
fi
PROFILE_WARMUP_INFERENCES=$((INITIAL_INFERENCES + WARMUP_ACTION_CHUNKS))
PROFILE_ACTIVE_INFERENCES=$PROFILE_ACTION_CHUNKS
NUM_CLIENT_ACTION_CHUNKS="${NUM_CLIENT_ACTION_CHUNKS:-$((WARMUP_ACTION_CHUNKS + PROFILE_ACTION_CHUNKS))}"

case "$NCU_CAPTURE_MODE" in
  kernel)
    if [[ -z "${NCU_KERNEL_FILTER:-}" ]]; then
      echo "FATAL: kernel mode requires NCU_KERNEL_FILTER (prefer an anchored exact/regex name from NSys)."
      exit 2
    fi
    LAUNCH_COUNT="${LAUNCH_COUNT:-1}"
    NCU_SELECTION_ARGS+=(--kernel-name "$NCU_KERNEL_FILTER")
    ;;
  stratum)
    if [[ -z "${NCU_CAPTURE_ACTION_CHUNK:-}" ]]; then
      echo "FATAL: stratum mode requires NCU_CAPTURE_ACTION_CHUNK."
      exit 2
    fi
    if [[ ! "$NCU_CAPTURE_ACTION_CHUNK" =~ ^[0-9]+$ ]]; then
      echo "FATAL: NCU_CAPTURE_ACTION_CHUNK must be a non-negative integer (got '$NCU_CAPTURE_ACTION_CHUNK')."
      exit 2
    fi
    if (( NCU_CAPTURE_ACTION_CHUNK < WARMUP_ACTION_CHUNKS ||
          NCU_CAPTURE_ACTION_CHUNK >= WARMUP_ACTION_CHUNKS + PROFILE_ACTION_CHUNKS )); then
      printf 'FATAL: NCU_CAPTURE_ACTION_CHUNK=%s is outside the action-chunk window [%s,%s].\n' \
        "$NCU_CAPTURE_ACTION_CHUNK" "$WARMUP_ACTION_CHUNKS" \
        "$((WARMUP_ACTION_CHUNKS + PROFILE_ACTION_CHUNKS - 1))"
      exit 2
    fi
    CYCLE_POSITION=$((NCU_CAPTURE_ACTION_CHUNK % CYCLE_ACTION_CHUNKS))
    if [[ "$NCU_MODULE" == "refill" && "$CYCLE_POSITION" -eq 3 ]]; then
      echo "FATAL: action chunk $NCU_CAPTURE_ACTION_CHUNK is a reset chunk: it has only blk.dit_kv_refill_seed, not regular TRT refill."
      exit 2
    fi
    if [[ "$NCU_MODULE" == "seed" && "$CYCLE_POSITION" -ne 3 ]]; then
      echo "FATAL: seed refill exists only on reset chunks (chunk index mod 4 == 3)."
      exit 2
    fi
    case "$NCU_MODULE:$CYCLE_POSITION" in
      denoise:0) EXPECTED_SHAPE_PHASE=denoise; EXPECTED_SHAPE_KV=2640 ;;
      denoise:1) EXPECTED_SHAPE_PHASE=denoise; EXPECTED_SHAPE_KV=4400 ;;
      denoise:2) EXPECTED_SHAPE_PHASE=denoise; EXPECTED_SHAPE_KV=6160 ;;
      denoise:3) EXPECTED_SHAPE_PHASE=denoise; EXPECTED_SHAPE_KV=880 ;;
      refill:0)  EXPECTED_SHAPE_PHASE=refill;  EXPECTED_SHAPE_KV=880 ;;
      refill:1)  EXPECTED_SHAPE_PHASE=refill;  EXPECTED_SHAPE_KV=2640 ;;
      refill:2)  EXPECTED_SHAPE_PHASE=refill;  EXPECTED_SHAPE_KV=4400 ;;
      seed:3)    EXPECTED_SHAPE_PHASE=refill;  EXPECTED_SHAPE_KV=0 ;;
      *) echo "FATAL: no expected shape for $NCU_MODULE at cycle position $CYCLE_POSITION"; exit 2 ;;
    esac
    if [[ -n "${NCU_KERNEL_FILTER:-}" ]]; then
      LAUNCH_COUNT="${LAUNCH_COUNT:-1}"
      NCU_SELECTION_ARGS+=(--kernel-name "$NCU_KERNEL_FILTER")
    else
      LAUNCH_COUNT="${LAUNCH_COUNT:-64}"
    fi
    # Match the complete NVTX push/pop stack so the stratum is one action chunk,
    # not the same phase name from every captured chunk.  The '[' anchors the
    # outer chunk range at the bottom of the default-domain push/pop stack.
    case "$NCU_MODULE" in
      denoise) DEFAULT_NVTX_INCLUDE="[action_chunk${NCU_CAPTURE_ACTION_CHUNK}/flow_matching/${NVTX_RANGE}" ;;
      refill|seed) DEFAULT_NVTX_INCLUDE="[action_chunk${NCU_CAPTURE_ACTION_CHUNK}/cache_update/${NVTX_RANGE}" ;;
    esac
    ;;
  *)
    echo "FATAL: NCU_CAPTURE_MODE=kernel|stratum (got '$NCU_CAPTURE_MODE')"
    exit 2
    ;;
esac

for value_name in NUM_CLIENT_ACTION_CHUNKS LAUNCH_COUNT; do
  value="${!value_name}"
  if [[ ! "$value" =~ ^[0-9]+$ ]]; then
    echo "FATAL: $value_name must be a non-negative integer (got '$value')."
    exit 2
  fi
done
if (( PROFILE_ACTION_CHUNKS < 1 || LAUNCH_COUNT < 1 ||
      NUM_CLIENT_ACTION_CHUNKS < WARMUP_ACTION_CHUNKS + PROFILE_ACTION_CHUNKS )); then
  printf '%s\n' "FATAL: require PROFILE_ACTION_CHUNKS>=1, LAUNCH_COUNT>=1, and NUM_CLIENT_ACTION_CHUNKS>=WARMUP_ACTION_CHUNKS+PROFILE_ACTION_CHUNKS."
  exit 2
fi
if [[ "$NCU_DETAIL_LEVEL" != "summary" ]]; then
  [[ -n "${NCU_KERNEL_FILTER:-}" ]] || \
    fatal "NCU_DETAIL_LEVEL=$NCU_DETAIL_LEVEL requires NCU_KERNEL_FILTER; broad full/source strata are forbidden"
  (( LAUNCH_COUNT <= 16 )) || \
    fatal "NCU_DETAIL_LEVEL=$NCU_DETAIL_LEVEL is limited to at most 16 filtered launches (got $LAUNCH_COUNT)"
fi

NVTX_INCLUDE="${NVTX_INCLUDE:-${DEFAULT_NVTX_INCLUDE:-${NVTX_RANGE}/}}"
NCU_SELECTION_ARGS+=(--launch-skip "$LAUNCH_SKIP" --launch-count "$LAUNCH_COUNT")

# Candidate names are resolved against the installed NCU/GPU metric catalog
# below. Optional counters that are not exposed remain absent; they are never
# emitted as numeric zero. The native long-form details export remains the
# canonical source for every metric actually exposed by full/source sets.
REQUIRED_PREFLIGHT_METRICS=(
  gpu__time_duration.sum
  sm__throughput.avg.pct_of_peak_sustained_elapsed
  gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed
  sm__warps_active.avg.pct_of_peak_sustained_active
)
SUMMARY_METRIC_CANDIDATES=(
  gpu__time_duration.sum
  sm__throughput.avg.pct_of_peak_sustained_elapsed
  gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed
  dram__throughput.avg.pct_of_peak_sustained_elapsed
  sm__warps_active.avg.pct_of_peak_sustained_active
  sm__maximum_warps_per_active_cycle_pct
  dram__bytes.sum
  dram__bytes_read.sum
  dram__bytes_write.sum
  lts__t_bytes.sum
  lts__t_bytes_op_read.sum
  lts__t_bytes_op_write.sum
  lts__t_sector_hit_rate.pct
  l1tex__t_bytes.sum
  l1tex__t_sector_hit_rate.pct
  l1tex__data_pipe_lsu_wavefronts_mem_shared.sum
  l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum
  smsp__issue_active.avg.pct_of_peak_sustained_active
  smsp__warps_eligible.avg.per_cycle_active
  smsp__warps_active.avg.per_cycle_active
  launch__registers_per_thread
  launch__shared_mem_per_block
  launch__occupancy_limit_registers
  launch__occupancy_limit_shared_mem
  launch__waves_per_multiprocessor
  smsp__inst_executed.sum
  smsp__inst_executed_pipe_tensor.sum
  smsp__inst_executed_pipe_fp16.sum
  smsp__inst_executed_pipe_fp32.sum
  smsp__inst_executed_pipe_fp64.sum
  smsp__sass_thread_inst_executed_op_integer_pred_on.sum
  smsp__sass_thread_inst_executed_op_control_pred_on.sum
  smsp__sass_thread_inst_executed_op_branch_pred_on.sum
  smsp__inst_executed_pipe_adu.sum
  smsp__inst_executed_pipe_lsu.sum
  smsp__inst_executed_pipe_cbu.sum
  sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32.sum
  sm__ops_path_tensor_op_hmma_src_fp16_dst_fp16.sum
  sm__ops_path_tensor_op_hmma_src_fp16_dst_fp32.sum
  sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32.sum
  sm__ops_path_tensor_op_utchmma_src_fp16_dst_fp16.sum
  sm__ops_path_tensor_op_utchmma_src_fp16_dst_fp32.sum
  sm__ops_path_tensor_op_utcomma_src_fp4_dst_fp32.sum
  sm__ops_path_tensor_op_utcqmma_src_fp4_fp6_fp8_dst_fp16.sum
  sm__ops_path_tensor_op_utcqmma_src_fp4_fp6_fp8_dst_fp32.sum
)

JOBID="${SLURM_JOB_ID:-manual_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
RUN_DIR="${RUN_DIR:-$ARTIFACT_ROOT/results/profile_ncu_unified_${NCU_MODULE}_job${JOBID}}"
CACHE_ROOT="${WAM_CACHE_DIR:-$ARTIFACT_ROOT/cache/profile_ncu_unified_${NCU_MODULE}_${JOBID}}"
ATTEMPT_LIFECYCLE_ARGS=(
  --artifact-root "$ARTIFACT_ROOT"
  --run-dir "$RUN_DIR"
  --module "$NCU_MODULE"
  --cache-experiment "$NCU_CACHE_EXPERIMENT"
  --cache-control "$NCU_CACHE_CONTROL"
)
if [[ -n "${NCU_TARGET_ID:-}" ]]; then
  ATTEMPT_LIFECYCLE_ARGS+=(--target-id "$NCU_TARGET_ID")
fi
# This must precede selector_validation.json and every other evidence write.
# A retry is allowed to remove only an entirely known, incomplete attempt.
python "$KV_DIR/profiling/ncu_attempt_lifecycle.py" prepare-run-dir \
  "${ATTEMPT_LIFECYCLE_ARGS[@]}" || \
  fatal "NCU RUN_DIR is not a safely replaceable failed attempt"
PORT=""
SERVER_LOG="$RUN_DIR/server.log"
SERVER_PID=""
TARGET_PROCESS_IDENTITY="$RUN_DIR/ncu_target_process.json"
TARGET_PROCESS_SHUTDOWN="$RUN_DIR/ncu_target_shutdown.json"
SELECTOR_INVENTORY_SHA256=""
SELECTOR_VALIDATION_SHA256=""
if [[ -n "${NCU_TARGET_ID:-}" ]]; then
  NCU_SELECTOR_PROFILE_DIR="${NCU_SELECTOR_PROFILE_DIR:-}"
  [[ -n "$NCU_SELECTOR_PROFILE_DIR" ]] || \
    fatal "contract captures require NCU_SELECTOR_PROFILE_DIR from the current NSys run"
  [[ -d "$NCU_SELECTOR_PROFILE_DIR" && ! -L "$NCU_SELECTOR_PROFILE_DIR" ]] || \
    fatal "NCU_SELECTOR_PROFILE_DIR must be a current regular profile directory"
  PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" python -m \
    groot.vla.profiling.ncu_campaign \
    --contract "$NCU_TARGETS_FILE" \
    --selector-profile-dir "$NCU_SELECTOR_PROFILE_DIR" \
    --target-id "$NCU_TARGET_ID" \
    --output "$RUN_DIR/selector_validation.json" || \
    fatal "current-NSys selector/phase/chunk/KV validation failed"
  read -r SELECTOR_INVENTORY_SHA256 < <(
    python - "$RUN_DIR/selector_validation.json" <<'PY'
import json
import pathlib
import sys

print(json.loads(pathlib.Path(sys.argv[1]).read_text())["inventory_sha256"])
PY
  )
  [[ "$SELECTOR_INVENTORY_SHA256" =~ ^[0-9a-f]{64}$ ]] || \
    fatal "selector validation emitted an invalid inventory SHA-256"
  SELECTOR_VALIDATION_SHA256="$(
    sha256sum "$RUN_DIR/selector_validation.json" | awk '{print $1}'
  )"
fi

signal_exact_profile_target() {
  local output_path="$1"
  python "$KV_DIR/profiling/ncu_target_process.py" signal \
    --identity "$TARGET_PROCESS_IDENTITY" \
    --wrapper-pid "$SERVER_PID" \
    --launcher-path "$KV_DIR/profiling/profile_launcher_unified.py" \
    --port "$PORT" \
    --rank-device "$RUN_DIR/rank_device_0.json" \
    --signal TERM > "$output_path"
}

cleanup() {
  local original_rc="$?" shutdown_rc target_signal_rc
  trap - EXIT
  if [[ -n "$SERVER_PID" ]]; then
    if [[ -n "$PORT" && -s "$TARGET_PROCESS_IDENTITY" ]]; then
      signal_exact_profile_target "$TARGET_PROCESS_SHUTDOWN"
      target_signal_rc=$?
      if (( target_signal_rc != 0 )); then
        echo "FATAL: EXIT cleanup refused to signal an unverified profiler target" >&2
        if (( original_rc == 0 )); then
          original_rc=$target_signal_rc
        fi
      fi
    fi
    wam_terminate_and_reap_child_bounded \
      "$SERVER_PID" "$EXIT_TERM_GRACE_SECONDS" "$EXIT_KILL_GRACE_SECONDS"
    shutdown_rc=$?
    if (( shutdown_rc != 0 )); then
      echo "FATAL: EXIT cleanup could not stop profiler PID $SERVER_PID within the bounded TERM/KILL deadline" >&2
      if (( original_rc == 0 )); then
        original_rc=$shutdown_rc
      fi
    fi
    SERVER_PID=""
  fi
  exit "$original_rc"
}
trap cleanup EXIT

ulimit -s 8192
[[ -z "${WAM_UCX_NET_DEVICES:-}" ]] || export UCX_NET_DEVICES="$WAM_UCX_NET_DEVICES"
export HF_HOME="${HF_HOME:-$ARTIFACT_ROOT/cache/huggingface}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton" TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

# --- canonical deployment golden (also sourced by serve_unified.sbatch) ---
source "$KV_DIR/golden_deployment_env.sh" || exit $?
dreamzero_assert_golden_env || exit $?

# --- profiling knobs (window = serve _DZProfiler; ncu honors it via NVTX filter) ---
export DZ_ANNOTATE=1 NVTX_STAGES=true
export PROFILE=nsys PROFILE_WARMUP="$PROFILE_WARMUP_INFERENCES" \
  PROFILE_ACTIVE="$PROFILE_ACTIVE_INFERENCES" PROFILE_DIR="$RUN_DIR"
export PROFILE_RANGE_PREFIX=action_chunk PROFILE_INDEX_OFFSET=$INITIAL_INFERENCES
# NCU replay deadlocks the two-rank NCCL deployment, so this diagnostic harness
# is the sole explicit one-rank exception accepted by the shared launcher.
export PROFILE_EXPECTED_WORLD_SIZE=1

cd "$REPO"
section() { printf '\n==== %s — %s ====\n' "$(date +%H:%M:%S)" "$1"; }
section "host / module=$NCU_MODULE mode=$NCU_CAPTURE_MODE"
printf "nvtx_include='%s' skip=%s count=%s warmup_action_chunks=%s profile_action_chunks=%s client_action_chunks=%s kernel_filter=%s\n" \
  "$NVTX_INCLUDE" "$LAUNCH_SKIP" "$LAUNCH_COUNT" "$WARMUP_ACTION_CHUNKS" \
  "$PROFILE_ACTION_CHUNKS" "$NUM_CLIENT_ACTION_CHUNKS" "${NCU_KERNEL_FILTER:-<none>}"
echo "host=$(hostname)  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader|head -1)"
echo "golden_config=$DREAMZERO_GOLDEN_CONFIG_ID"
echo "prompt_cache=$DZ_CACHE_PROMPT_EMBEDDINGS vae_compile=$DZ_COMPILE_VAE "\
"vae_warm=$DZ_WARM_VAE_COMPILE vae_trt=false seed_cudagraph=$DZ_SEED_CUDA_GRAPH"
"$NCU" --version > "$RUN_DIR/ncu_version.txt" 2>&1 || fatal "cannot query NCU version"
head -1 "$RUN_DIR/ncu_version.txt"

section "NCU installed-capability resolution"
"$NCU" --help > "$RUN_DIR/ncu_help.txt" 2>&1 || fatal "cannot query NCU help"
grep -q -- '--check-exit-code' "$RUN_DIR/ncu_help.txt" || \
  fatal "installed NCU lacks --check-exit-code required by target-TERM finalization"
NCU_EXPORT_ARGS=()
NCU_UNIT_ARGS=()
if grep -q -- '--print-metric-name' "$RUN_DIR/ncu_help.txt"; then
  NCU_EXPORT_ARGS+=(--print-metric-name name)
else
  fatal "installed NCU cannot export canonical metric names (--print-metric-name)"
fi
if grep -q -- '--print-units' "$RUN_DIR/ncu_help.txt"; then
  NCU_UNIT_ARGS+=(--print-units base)
elif grep -q -- '--units' "$RUN_DIR/ncu_help.txt"; then
  NCU_UNIT_ARGS+=(--units base)
else
  fatal "installed NCU cannot export canonical base units (--print-units/--units)"
fi
NCU_EXPORT_ARGS+=("${NCU_UNIT_ARGS[@]}")
printf '%s\n' "${NCU_EXPORT_ARGS[@]}" > "$RUN_DIR/native_export_options.txt"
if ! "$NCU" --list-sets > "$RUN_DIR/ncu_sets.txt" 2> "$RUN_DIR/ncu_sets.err"; then
  : > "$RUN_DIR/ncu_sets.txt"
fi
if ! "$NCU" --list-sections > "$RUN_DIR/ncu_sections.txt" 2> "$RUN_DIR/ncu_sections.err"; then
  : > "$RUN_DIR/ncu_sections.txt"
fi
if ! "$NCU" --query-metrics-mode all --query-metrics-collection profiling \
    --query-metrics > "$RUN_DIR/ncu_metrics.txt" 2> "$RUN_DIR/ncu_metrics.err"; then
  if ! "$NCU" --query-metrics > "$RUN_DIR/ncu_metrics.txt" \
      2>> "$RUN_DIR/ncu_metrics.err"; then
    fatal "cannot query installed NCU metrics"
  fi
fi
printf '%s\n' "${SUMMARY_METRIC_CANDIDATES[@]}" > "$RUN_DIR/requested_summary_metrics.txt"
python - \
  "$RUN_DIR/ncu_metrics.txt" \
  "$RUN_DIR/requested_summary_metrics.txt" \
  "$RUN_DIR/resolved_summary_metrics.txt" \
  "$RUN_DIR/unsupported_summary_metrics.txt" <<'PY' || \
  fatal "failed to resolve installed NCU metrics"
import pathlib
import re
import sys

catalog = pathlib.Path(sys.argv[1]).read_text(errors="replace")
requested = [line.strip() for line in pathlib.Path(sys.argv[2]).read_text().splitlines() if line.strip()]
resolved, missing = [], []
for metric in requested:
    pattern = rf"(?<![A-Za-z0-9_]){re.escape(metric)}(?![A-Za-z0-9_])"
    (resolved if re.search(pattern, catalog) else missing).append(metric)
pathlib.Path(sys.argv[3]).write_text("".join(f"{item}\n" for item in resolved))
pathlib.Path(sys.argv[4]).write_text("".join(f"{item}\n" for item in missing))
required = {
    "gpu__time_duration.sum",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
}
missing_required = sorted(required - set(resolved))
if missing_required:
    raise SystemExit(
        "installed metric catalog lacks required NCU metrics: "
        + ", ".join(missing_required)
    )
PY
SUMMARY_METRICS="$(paste -sd, "$RUN_DIR/resolved_summary_metrics.txt")"
[[ -n "$SUMMARY_METRICS" ]] || fatal "resolved NCU summary metric list is empty"
REQUIRED_PREFLIGHT_METRICS_CSV="$(
  IFS=,
  printf '%s' "${REQUIRED_PREFLIGHT_METRICS[*]}"
)"

SOURCE_CAPABILITY_STATUS=not_requested
SOURCE_CAPABILITY_REASON="source detail was not requested"
SOURCE_PRINT_SOURCE_SUPPORTED=false
case "$NCU_DETAIL_LEVEL" in
  summary)
    NCU_CAPTURE_ARGS+=(--metrics "$SUMMARY_METRICS")
    ;;
  full|source)
    grep -Eq '(^|[[:space:]])full([[:space:]]|$)' "$RUN_DIR/ncu_sets.txt" || \
      fatal "installed NCU does not advertise the full set"
    NCU_CAPTURE_ARGS+=(--set full)
    if [[ "$NCU_DETAIL_LEVEL" == source ]]; then
      SOURCE_CAPABILITY_STATUS=unavailable
      SOURCE_CAPABILITY_REASON="installed NCU lacks --print-source cuda,sass support"
      if grep -q -- '--print-source' "$RUN_DIR/ncu_help.txt" && \
          grep -q -- 'cuda,sass' "$RUN_DIR/ncu_help.txt"; then
        SOURCE_PRINT_SOURCE_SUPPORTED=true
        SOURCE_CAPABILITY_REASON="source page export supported; source/SASS import options unavailable"
      fi
      if grep -q -- '--import-sass' "$RUN_DIR/ncu_help.txt"; then
        NCU_CAPTURE_ARGS+=(--import-sass yes)
        if [[ "$SOURCE_PRINT_SOURCE_SUPPORTED" == true ]]; then
          SOURCE_CAPABILITY_STATUS=partial
          SOURCE_CAPABILITY_REASON="SASS import and source CSV export enabled; source line availability is kernel/compiler dependent"
        fi
      fi
      if grep -q -- '--import-source' "$RUN_DIR/ncu_help.txt"; then
        NCU_CAPTURE_ARGS+=(--import-source yes)
        if [[ "$SOURCE_PRINT_SOURCE_SUPPORTED" == true ]]; then
          SOURCE_CAPABILITY_STATUS=available
          SOURCE_CAPABILITY_REASON="source/SASS import and source CSV export enabled; individual generated kernels may still lack line mappings"
        fi
      fi
    fi
    ;;
esac

python - \
  "$RUN_DIR/ncu_capabilities.json" "$NCU_DETAIL_LEVEL" "$NCU_CACHE_CONTROL" \
  "$NCU_REPLAY_MODE" "$NCU_CLOCK_CONTROL" "$NCU_CHECK_EXIT_CODE" \
  "$SOURCE_CAPABILITY_STATUS" "$SOURCE_CAPABILITY_REASON" \
  "$RUN_DIR/ncu_version.txt" \
  "$RUN_DIR/resolved_summary_metrics.txt" "$RUN_DIR/unsupported_summary_metrics.txt" \
  "$RUN_DIR/ncu_sets.txt" "$RUN_DIR/ncu_sections.txt" \
  "$RUN_DIR/native_export_options.txt" <<'PY' || \
  fatal "failed to write NCU capability record"
import json
import pathlib
import sys

def lines(path):
    return [line.strip() for line in pathlib.Path(path).read_text(errors="replace").splitlines() if line.strip()]

payload = {
    "schema_version": 1,
    "detail_level": sys.argv[2],
    "cache_control": sys.argv[3],
    "replay_mode": sys.argv[4],
    "clock_control": sys.argv[5],
    "check_exit_code": sys.argv[6],
    "source_capture": {"status": sys.argv[7], "reason": sys.argv[8]},
    "ncu_version": pathlib.Path(sys.argv[9]).read_text(errors="replace").strip(),
    "summary_metrics": {
        "resolved": lines(sys.argv[10]),
        "unsupported": lines(sys.argv[11]),
    },
    "advertised_sets": lines(sys.argv[12]),
    "advertised_sections": lines(sys.argv[13]),
    "native_export_options": lines(sys.argv[14]),
    "missing_metric_policy": "absent, never numeric zero",
}
path = pathlib.Path(sys.argv[1])
path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY
echo "detail=$NCU_DETAIL_LEVEL cache=$NCU_CACHE_CONTROL replay=$NCU_REPLAY_MODE resolved_metrics=$(wc -l < "$RUN_DIR/resolved_summary_metrics.txt") unsupported_metrics=$(wc -l < "$RUN_DIR/unsupported_summary_metrics.txt")"
if [[ ! -f "$ENGINE" ]]; then
  echo "FATAL: engine not found: $ENGINE"
  exit 3
fi
ENGINE_SHA256="$(sha256sum "$ENGINE" | tee "$RUN_DIR/engine_sha256.txt" | awk '{print $1}')"
if [[ -n "${EXPECTED_ENGINE_SHA256:-}" ]]; then
  [[ "$EXPECTED_ENGINE_SHA256" =~ ^[0-9a-f]{64}$ ]] || \
    fatal "EXPECTED_ENGINE_SHA256 must be a lowercase SHA-256"
  [[ "$ENGINE_SHA256" == "$EXPECTED_ENGINE_SHA256" ]] || \
    fatal "engine sha256 mismatch: expected=$EXPECTED_ENGINE_SHA256 actual=$ENGINE_SHA256"
fi
: > "$RUN_DIR/source_sha256.txt"
while IFS= read -r -d '' source_file; do
  source_label="study:${source_file#"$STUDY/"}"
  source_sha="$(sha256sum "$source_file" | awk '{print $1}')" || exit 3
  printf '%s  %s\n' "$source_sha" "$source_label" >> "$RUN_DIR/source_sha256.txt"
done < <(
  find "$KV_DIR" -type f \( -name '*.py' -o -name '*.sh' -o -name '*.sbatch' \) -print0 | LC_ALL=C sort -z
)
for source_file in \
  "$STUDY/pyproject.toml" \
  "$STUDY/uv.lock" \
  "$STUDY_CONFIG"; do
  [[ -f "$source_file" ]] || continue
  source_sha="$(sha256sum "$source_file" | awk '{print $1}')" || exit 3
  printf '%s  study:%s\n' "$source_sha" "${source_file#"$STUDY/"}" >> "$RUN_DIR/source_sha256.txt"
done
while IFS= read -r -d '' source_file; do
  source_label="dreamzero:${source_file#"$REPO/"}"
  source_sha="$(sha256sum "$source_file" | awk '{print $1}')" || exit 3
  printf '%s  %s\n' "$source_sha" "$source_label" >> "$RUN_DIR/source_sha256.txt"
done < <(
  find "$REPO" \
    \( -type d \( -name .git -o -name .venv -o -name __pycache__ -o -name build -o -name dist \) -prune \) -o \
    \( -type f \( -name '*.py' -o -name '*.sh' -o -name '*.toml' -o -name '*.lock' \
       -o -name '*.cu' -o -name '*.cuh' -o -name '*.cc' -o -name '*.cpp' \
       -o -name '*.c' -o -name '*.h' -o -name '*.hpp' \) -print0 \) \
    | LC_ALL=C sort -z
)
SOURCE_BUNDLE_SHA256="$(sha256sum "$RUN_DIR/source_sha256.txt" | awk '{print $1}')"
DREAMZERO_SOURCE_SHA256="$(grep '  dreamzero:' "$RUN_DIR/source_sha256.txt" | sha256sum | awk '{print $1}')"
CONFIG_SHA256="${WAM_STUDY_CONFIG_SHA256:-}"
STUDY_SOURCE_SHA256="$(
  grep '  study:' "$RUN_DIR/source_sha256.txt" | sha256sum | awk '{print $1}'
)" || fatal "failed to compute controller source identity"
[[ "$CONFIG_SHA256" =~ ^[0-9a-f]{64}$ ]] || fatal "invalid canonical config digest"
[[ "$STUDY_SOURCE_SHA256" =~ ^[0-9a-f]{64}$ ]] || fatal "invalid study source digest"
[[ "$DREAMZERO_SOURCE_SHA256" =~ ^[0-9a-f]{64}$ ]] || fatal "invalid DreamZero source digest"
if [[ -n "$STUDY_CONFIG_EXPECTED_SHA256" ]]; then
  [[ "$STUDY_CONFIG_EXPECTED_SHA256" =~ ^[0-9a-f]{64}$ ]] || \
    fatal "WAM_STUDY_CONFIG_SHA256 must be a lowercase SHA-256"
  [[ "$CONFIG_SHA256" == "$STUDY_CONFIG_EXPECTED_SHA256" ]] || \
    fatal "study config digest mismatch: expected=$STUDY_CONFIG_EXPECTED_SHA256 actual=$CONFIG_SHA256"
fi
if [[ ! -d "$PROFILE_VIDEO_DIR" ]]; then
  echo "FATAL: PROFILE_VIDEO_DIR not found: $PROFILE_VIDEO_DIR"
  exit 3
fi
PROFILE_INPUT_FILES=(
  "$PROFILE_VIDEO_DIR/exterior_image_1_left.mp4"
  "$PROFILE_VIDEO_DIR/exterior_image_2_left.mp4"
  "$PROFILE_VIDEO_DIR/wrist_image_left.mp4"
)
for input_file in "${PROFILE_INPUT_FILES[@]}"; do
  [[ -f "$input_file" ]] || { echo "FATAL: missing profiling input: $input_file" >&2; exit 3; }
done
PROFILE_INPUT_BUNDLE_SHA256="$(
  PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" python -m groot.vla.profiling.cli \
    artifact-digest --workspace "$STUDY" --artifact-id profile_clip \
    --path "$PROFILE_VIDEO_DIR" --output "$RUN_DIR/profile_input_digest.json"
)" || fatal "failed to compute the profile_clip digest"
CHECKPOINT_BUNDLE_SHA256="$(
  PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" python -m groot.vla.profiling.cli \
    artifact-digest --workspace "$STUDY" --artifact-id checkpoint --path "$CKPT" \
    --exclude 'tensorrt/**' --exclude '.cache/**' --exclude '.git/**' \
    --output "$RUN_DIR/checkpoint_digest.json"
)" || fatal "failed to compute the checkpoint digest"
WAN_SNAPSHOT_BUNDLE_SHA256="$(
  PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" python -m groot.vla.profiling.cli \
    artifact-digest --workspace "$STUDY" --artifact-id wan_base_snapshot \
    --path "$WAN_SNAPSHOT" --exclude '.cache/**' \
    --output "$RUN_DIR/wan_snapshot_digest.json"
)" || fatal "failed to compute the Wan snapshot digest"
TOKENIZER_SNAPSHOT_BUNDLE_SHA256="$(
  PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" python -m groot.vla.profiling.cli \
    artifact-digest --workspace "$STUDY" --artifact-id umt5_tokenizer_snapshot \
    --path "$TOKENIZER_SNAPSHOT" --exclude '.cache/**' \
    --output "$RUN_DIR/tokenizer_snapshot_digest.json"
)" || fatal "failed to compute the tokenizer snapshot digest"
[[ "$PROFILE_INPUT_BUNDLE_SHA256" =~ ^[0-9a-f]{64}$ ]] || \
  fatal "artifact-digest returned a malformed profile_clip SHA-256"
[[ "$CHECKPOINT_BUNDLE_SHA256" =~ ^[0-9a-f]{64}$ ]] || \
  fatal "artifact-digest returned a malformed checkpoint SHA-256"
[[ "$WAN_SNAPSHOT_BUNDLE_SHA256" =~ ^[0-9a-f]{64}$ ]] || \
  fatal "artifact-digest returned a malformed Wan snapshot SHA-256"
[[ "$TOKENIZER_SNAPSHOT_BUNDLE_SHA256" =~ ^[0-9a-f]{64}$ ]] || \
  fatal "artifact-digest returned a malformed tokenizer snapshot SHA-256"
PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" python - \
  "$STUDY" "$PROFILE_VIDEO_DIR" "$CKPT" "$WAN_SNAPSHOT" "$TOKENIZER_SNAPSHOT" \
  "$RUN_DIR/profile_input_digest.json" "$PROFILE_INPUT_BUNDLE_SHA256" \
  "$RUN_DIR/checkpoint_digest.json" "$CHECKPOINT_BUNDLE_SHA256" \
  "$RUN_DIR/wan_snapshot_digest.json" "$WAN_SNAPSHOT_BUNDLE_SHA256" \
  "$RUN_DIR/tokenizer_snapshot_digest.json" "$TOKENIZER_SNAPSHOT_BUNDLE_SHA256" <<'PY' || \
  fatal "controller artifact digest validation failed"
import json
import pathlib
import re
import sys

study, profile_path, checkpoint_path, wan_path, tokenizer_path = map(
    pathlib.Path, sys.argv[1:6]
)
from groot.vla.profiling.artifact_digest import validate_digest_document


def validate(path_arg, expected_id, expected_path, expected_sha):
    path = pathlib.Path(path_arg)
    payload = json.loads(path.read_text())
    document = validate_digest_document(payload, artifact_id=expected_id)
    if document.result.algorithm != "wam-tree-sha256-v1":
        raise SystemExit(f"{path}: unexpected digest algorithm")
    if document.result.sha256 != expected_sha or not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
        raise SystemExit(f"{path}: digest/stdout mismatch")
    portable_path = pathlib.PurePosixPath(document.path)
    if (study / portable_path).resolve(strict=True) != expected_path.resolve(strict=True):
        raise SystemExit(f"{path}: configured artifact does not match the job input")
    return document


profile = validate(
    sys.argv[6], "profile_clip", profile_path, sys.argv[7]
)
checkpoint = validate(
    sys.argv[8],
    "checkpoint",
    checkpoint_path,
    sys.argv[9],
)
wan = validate(sys.argv[10], "wan_base_snapshot", wan_path, sys.argv[11])
tokenizer = validate(
    sys.argv[12], "umt5_tokenizer_snapshot", tokenizer_path, sys.argv[13]
)
profile_files = {
    entry.path
    for entry in profile.result.entries
    if entry.type == "file"
}
required = {
    "exterior_image_1_left.mp4",
    "exterior_image_2_left.mp4",
    "wrist_image_left.mp4",
}
if not required.issubset(profile_files):
    raise SystemExit("profile_clip digest lacks the three required camera streams")
if not any(entry.type == "file" for entry in checkpoint.result.entries):
    raise SystemExit("checkpoint digest contains no files")
if not any(entry.type == "file" for entry in wan.result.entries):
    raise SystemExit("Wan snapshot digest contains no files")
if not any(entry.type == "file" for entry in tokenizer.result.entries):
    raise SystemExit("tokenizer snapshot digest contains no files")
PY

PROFILED_GPU_RECORD="$(
  nvidia-smi --id=0 --query-gpu=name,uuid --format=csv,noheader,nounits | head -1
)" || fatal "failed to query the profiled GPU"
PROFILED_GPU_NAME="${PROFILED_GPU_RECORD%%,*}"
PROFILED_GPU_UUID="${PROFILED_GPU_RECORD#*,}"
PROFILED_GPU_NAME="$(printf '%s' "$PROFILED_GPU_NAME" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
PROFILED_GPU_UUID="$(printf '%s' "$PROFILED_GPU_UUID" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
[[ "$PROFILED_GPU_NAME" =~ (^|[^[:alnum:]])GB200([^[:alnum:]]|$) ]] || \
  fatal "profiled GPU is not GB200 class: $PROFILED_GPU_NAME"
[[ -n "$PROFILED_GPU_UUID" ]] || fatal "profiled GPU UUID is empty"
PROFILED_HOST="$(hostname -f 2>/dev/null || hostname)" || \
  fatal "failed to query the profiled host"
[[ -n "$PROFILED_HOST" ]] || fatal "profiled host identity is empty"
PROFILED_GPU_UUID_SHA256="$(
  printf '%s' "$PROFILED_GPU_UUID" | sha256sum | awk '{print $1}'
)"
PROFILED_HOST_SHA256="$(
  printf '%s' "$PROFILED_HOST" | sha256sum | awk '{print $1}'
)"

nvidia-smi \
  --query-gpu=name,memory.total,compute_cap,driver_version \
  --format=csv,noheader,nounits | LC_ALL=C sort > "$RUN_DIR/hardware_identity.txt" || \
  fatal "failed to capture comparable GPU identity"
[[ -s "$RUN_DIR/hardware_identity.txt" ]] || fatal "GPU identity is empty"
HARDWARE_BUNDLE_SHA256="$(sha256sum "$RUN_DIR/hardware_identity.txt" | awk '{print $1}')"
nvidia-smi --query-gpu=index,name,uuid,driver_version --format=csv,noheader \
  > "$RUN_DIR/gpu_inventory.csv" || fatal "failed to capture GPU inventory"

python "$KV_DIR/profiling/runtime_stack_identity.py" \
  > "$RUN_DIR/runtime_stack_identity.txt" || \
  fatal "failed to capture common runtime-stack identity"
[[ -s "$RUN_DIR/runtime_stack_identity.txt" ]] || \
  fatal "common runtime-stack identity is empty"
RUNTIME_STACK_SHA256="$(sha256sum "$RUN_DIR/runtime_stack_identity.txt" | awk '{print $1}')"

# Keep NCU and its optional VeloQ adapter out of the common runtime digest.
{
  printf 'profiler=ncu\n'
  cat "$RUN_DIR/ncu_version.txt"
  if [[ -n "$VELOQ" && -x "$VELOQ" ]]; then
    printf 'veloq_sha256=%s\n' "$(sha256sum "$VELOQ" | awk '{print $1}')"
    printf 'veloq_version=%s\n' "$("$VELOQ" --version 2>&1 | head -1 || true)"
  else
    printf 'veloq_status=not-configured\n'
  fi
} | LC_ALL=C sort > "$RUN_DIR/software_identity.txt" || \
  fatal "failed to capture NCU/VeloQ profiler identity"
SOFTWARE_BUNDLE_SHA256="$(sha256sum "$RUN_DIR/software_identity.txt" | awk '{print $1}')"
AVAILABLE_ACTION_CHUNKS=$(python - "$PROFILE_VIDEO_DIR" <<'PY'
import cv2
import os
import sys

files = ("exterior_image_1_left.mp4", "exterior_image_2_left.mp4", "wrist_image_left.mp4")
counts = []
for name in files:
    path = os.path.join(sys.argv[1], name)
    cap = cv2.VideoCapture(path)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
    cap.release()
    if count <= 0:
        raise SystemExit(f"cannot read profiling video: {path}")
    counts.append(count)
total = min(counts)
print(max(0, (total - 24) // 24 + 1))
PY
) || exit 3
if (( AVAILABLE_ACTION_CHUNKS < NUM_CLIENT_ACTION_CHUNKS )); then
  echo "FATAL: videos provide $AVAILABLE_ACTION_CHUNKS distinct action chunks, but this run needs $NUM_CLIENT_ACTION_CHUNKS."
  echo "Use the declared, verified >=480-frame profile clip; do not repeat or wrap frames."
  exit 3
fi

dreamzero_write_golden_manifest "$RUN_DIR/capture_manifest.env"
printf '%s\n' \
  "provenance_schema=dreamzero.profile-comparability.v2" \
  "run_id=$JOBID" \
  "target_id=${NCU_TARGET_ID:-manual}" \
  "contract_sha256=$NCU_CONTRACT_SHA256" \
  "study_config_path=$STUDY_CONFIG_RELATIVE" \
  "config_sha256=$CONFIG_SHA256" \
  "study_source_sha256=$STUDY_SOURCE_SHA256" \
  "dreamzero_source_sha256=$DREAMZERO_SOURCE_SHA256" \
  "engine_sha256=$ENGINE_SHA256" \
  "module=$NCU_MODULE" \
  "capture_mode=$NCU_CAPTURE_MODE" \
  "detail_level=$NCU_DETAIL_LEVEL" \
  "graph_profiling=$NCU_GRAPH_PROFILING" \
  "cache_control=$NCU_CACHE_CONTROL" \
  "cache_experiment=$NCU_CACHE_EXPERIMENT" \
  "replay_mode=$NCU_REPLAY_MODE" \
  "clock_control=$NCU_CLOCK_CONTROL" \
  "check_exit_code=$NCU_CHECK_EXIT_CODE" \
  "source_capture_status=$SOURCE_CAPABILITY_STATUS" \
  "nvtx_include=$NVTX_INCLUDE" \
  "kernel_filter=${NCU_KERNEL_FILTER:-}" \
  "launch_skip=$LAUNCH_SKIP" \
  "launch_count=$LAUNCH_COUNT" \
  "initial_inferences=$INITIAL_INFERENCES" \
  "expected_prompt_cache_misses=$EXPECTED_PROMPT_CACHE_MISSES" \
  "warmup_action_chunks=$WARMUP_ACTION_CHUNKS" \
  "profile_action_chunks=$PROFILE_ACTION_CHUNKS" \
  "profile_warmup_inferences=$PROFILE_WARMUP_INFERENCES" \
  "profile_active_inferences=$PROFILE_ACTIVE_INFERENCES" \
  "capture_action_chunk=${NCU_CAPTURE_ACTION_CHUNK:-}" \
  "outer_nvtx_range=${NCU_CAPTURE_ACTION_CHUNK:+action_chunk${NCU_CAPTURE_ACTION_CHUNK}}" \
  "expected_shape_phase=$EXPECTED_SHAPE_PHASE" \
  "expected_shape_kv=$EXPECTED_SHAPE_KV" \
  "num_client_action_chunks=$NUM_CLIENT_ACTION_CHUNKS" \
  "profile_video_dir=$PROFILE_VIDEO_DIR" \
  "profile_input_bundle_sha256=$PROFILE_INPUT_BUNDLE_SHA256" \
  "checkpoint_bundle_sha256=$CHECKPOINT_BUNDLE_SHA256" \
  "wan_snapshot_bundle_sha256=$WAN_SNAPSHOT_BUNDLE_SHA256" \
  "tokenizer_snapshot_bundle_sha256=$TOKENIZER_SNAPSHOT_BUNDLE_SHA256" \
  "hardware_bundle_sha256=$HARDWARE_BUNDLE_SHA256" \
  "software_bundle_sha256=$SOFTWARE_BUNDLE_SHA256" \
  "gpu_device_signature_sha256=$HARDWARE_BUNDLE_SHA256" \
  "gpu_model_class=GB200" \
  "profiled_gpu_name=$PROFILED_GPU_NAME" \
  "profiled_gpu_uuid_sha256=$PROFILED_GPU_UUID_SHA256" \
  "profiled_host_sha256=$PROFILED_HOST_SHA256" \
  "selector_inventory_sha256=$SELECTOR_INVENTORY_SHA256" \
  "selector_validation_sha256=$SELECTOR_VALIDATION_SHA256" \
  "runtime_stack_sha256=$RUNTIME_STACK_SHA256" \
  "available_action_chunks=$AVAILABLE_ACTION_CHUNKS" \
  "world_size=1" \
  "launcher_expected_world_size=$PROFILE_EXPECTED_WORLD_SIZE" \
  "shell_errexit=disabled-after-environment-activation" \
  "websocket_keepalive=disabled-for-profiler-controlled-run" \
  "rank_semantics=single-process diagnostic harness; not deployment-total serving work" \
  "source_bundle_sha256=$SOURCE_BUNDLE_SHA256" \
  "dreamzero_git_commit=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || printf unavailable)" \
  >> "$RUN_DIR/capture_manifest.env"

section "smoke test — permission check"
if ! "$NCU" --metrics "$REQUIRED_PREFLIGHT_METRICS_CSV" \
    --cache-control all --clock-control none -c 1 --csv --page details \
    --print-metric-name name "${NCU_UNIT_ARGS[@]}" \
    python -c "import torch;x=torch.randn(2048,2048,device='cuda',dtype=torch.bfloat16);print(float((x@x).sum()))" \
    > "$RUN_DIR/ncu_smoke.txt" 2>&1; then
  echo "FATAL: NCU smoke command failed"
  tail -30 "$RUN_DIR/ncu_smoke.txt"
  exit 10
fi
if grep -qiE "ERR_NVGPUCTRPERM|does not have permission|RmProfilingAdminOnly" "$RUN_DIR/ncu_smoke.txt"; then
  echo "NCU_PERM_BLOCKED (ERR_NVGPUCTRPERM); cannot self-fix."; tail -15 "$RUN_DIR/ncu_smoke.txt"; exit 11
fi
python - "$RUN_DIR/ncu_smoke.txt" "${REQUIRED_PREFLIGHT_METRICS[@]}" <<'PY' || \
  fatal "NCU smoke capture did not emit every required metric numerically"
import csv
import math
import pathlib
import sys

lines = pathlib.Path(sys.argv[1]).read_text(errors="replace").splitlines()
required = set(sys.argv[2:])
header_index = next(
    (
        index
        for index, line in enumerate(lines)
        if "Metric Name" in line and "Metric Value" in line
    ),
    None,
)
if header_index is None:
    raise SystemExit("NCU smoke output lacks a details CSV header")
rows = list(csv.DictReader(lines[header_index:]))
numeric = set()
for row in rows:
    name = str(row.get("Metric Name") or "").strip()
    if name not in required:
        continue
    raw = str(row.get("Metric Value") or "").strip().replace(",", "")
    try:
        value = float(raw)
    except ValueError:
        continue
    if math.isfinite(value):
        numeric.add(name)
missing = sorted(required - numeric)
if missing:
    raise SystemExit("required metrics missing/non-numeric: " + ", ".join(missing))
PY
echo "smoke OK"

section "select free policy-server port"
PORT_SELECTION_ARGS=()
if [[ -n "${WAM_PROFILE_SERVER_PORT:-}" ]]; then
  PORT_SELECTION_ARGS+=(--requested-port "$WAM_PROFILE_SERVER_PORT")
fi
PORT="$(python "$KV_DIR/profiling/profile_server_readiness.py" \
  select-port "${PORT_SELECTION_ARGS[@]}")" || \
  fatal "cannot select a free policy-server port"
[[ "$PORT" =~ ^[0-9]+$ ]] || fatal "port selector returned an invalid port: $PORT"
printf '%s\n' \
  "profile_server_port=$PORT" \
  "profile_server_health_path=/healthz" \
  >> "$RUN_DIR/capture_manifest.env"
echo "selected policy-server port $PORT"

section "start serve under ncu (NPROC=1, detail=$NCU_DETAIL_LEVEL, NVTX-scoped)"
: > "$SERVER_LOG"
LAUNCH=(python -m torch.distributed.run --standalone --nproc_per_node=1
        "$KV_DIR/profiling/profile_launcher_unified.py"
        --port "$PORT" --enable-dit-cache --model-path "$CKPT")
CUDA_VISIBLE_DEVICES=0 "$NCU" --target-processes all --nvtx --nvtx-include "$NVTX_INCLUDE" \
  --graph-profiling "$NCU_GRAPH_PROFILING" --profile-from-start off "${NCU_SELECTION_ARGS[@]}" \
  "${NCU_CAPTURE_ARGS[@]}" --clock-control "$NCU_CLOCK_CONTROL" \
  --check-exit-code "$NCU_CHECK_EXIT_CODE" --kernel-name-base demangled \
  -f -o "$RUN_DIR/ncu_unified_${NCU_MODULE}" \
  "${LAUNCH[@]}" >> "$SERVER_LOG" 2>&1 &
SERVER_PID=$!; echo "server PID=$SERVER_PID  log=$SERVER_LOG"

section "wait for policy health on port $PORT (<=${STARTUP_TIMEOUT_SECONDS}s; ncu injection slows startup)"
TIMEOUT=$STARTUP_TIMEOUT_SECONDS; elapsed=0
while ! python "$KV_DIR/profiling/profile_server_readiness.py" probe \
    --port "$PORT" --timeout-seconds 2; do
  kill -0 $SERVER_PID 2>/dev/null || { echo "FATAL: server died"; tail -150 "$SERVER_LOG"; exit 1; }
  (( elapsed >= TIMEOUT )) && {
    echo "FATAL: policy server health endpoint did not become ready"
    tail -150 "$SERVER_LOG"
    kill "$SERVER_PID"
    exit 1
  }
  sleep 5; elapsed=$((elapsed+5)); (( elapsed % 60 == 0 )) && echo "  [${elapsed}s] warming up under ncu..."
done
kill -0 "$SERVER_PID" 2>/dev/null || \
  fatal "profiler exited immediately after policy health became ready"
echo "policy server healthy after ${elapsed}s"

section "validate single-rank device identity"
RANK_DEVICE_TIMEOUT=60
rank_device_waited=0
while [[ ! -s "$RUN_DIR/rank_device_0.json" ]]; do
  kill -0 "$SERVER_PID" 2>/dev/null || {
    echo "FATAL: server died before rank/device identity was recorded"
    tail -150 "$SERVER_LOG"
    exit 1
  }
  (( rank_device_waited >= RANK_DEVICE_TIMEOUT )) && \
    fatal "rank/device identity was not recorded within ${RANK_DEVICE_TIMEOUT}s"
  sleep 2
  rank_device_waited=$((rank_device_waited + 2))
done
python - \
  "$RUN_DIR/rank_device_0.json" "$RUN_DIR/gpu_inventory.csv" \
  "$PROFILED_GPU_NAME" "$PROFILED_GPU_UUID" <<'PY' || \
  fatal "single-rank device identity validation failed"
import csv
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
record = json.loads(path.read_text())
inventory_rows = [
    [cell.strip() for cell in row]
    for row in csv.reader(pathlib.Path(sys.argv[2]).read_text().splitlines())
    if row
]
inventory = {
    row[2]: {"index": row[0], "name": row[1]}
    for row in inventory_rows
    if len(row) == 4
}
if (
    record.get("schema_version") != 1
    or record.get("rank") != 0
    or record.get("local_rank") != 0
    or record.get("world_size") != 1
    or record.get("expected_world_size") != 1
    or record.get("logical_cuda_device") != 0
    or record.get("cuda_visible_selector") != "0"
    or not isinstance(record.get("pid"), int)
    or record["pid"] <= 0
):
    raise SystemExit("rank 0 has invalid single-rank launch/device fields")
name = record.get("device_name")
uuid = record.get("gpu_uuid")
if name != sys.argv[3] or uuid != sys.argv[4]:
    raise SystemExit(
        "rank 0 physical device does not match the pre-capture profiled GPU"
    )
if not isinstance(name, str) or not name.startswith("NVIDIA GB200"):
    raise SystemExit(f"rank 0 is not running on NVIDIA GB200: {name!r}")
if not isinstance(uuid, str) or not uuid.startswith("GPU-"):
    raise SystemExit(f"rank 0 has an invalid GPU UUID: {uuid!r}")
if inventory.get(uuid) != {"index": "0", "name": name}:
    raise SystemExit("rank 0 physical device is not GPU index 0 in the inventory")
PY
RANK_DEVICE_0_SHA256="$(
  sha256sum "$RUN_DIR/rank_device_0.json" | awk '{print $1}'
)"
printf 'rank_device_0_sha256=%s\n' "$RANK_DEVICE_0_SHA256" \
  >> "$RUN_DIR/capture_manifest.env"

section "bind exact NCU target process to rank/device identity"
python "$KV_DIR/profiling/ncu_target_process.py" capture \
  --wrapper-pid "$SERVER_PID" \
  --launcher-path "$KV_DIR/profiling/profile_launcher_unified.py" \
  --port "$PORT" \
  --rank-device "$RUN_DIR/rank_device_0.json" \
  --output "$TARGET_PROCESS_IDENTITY" || \
  fatal "could not bind one exact live profiler target below the NCU wrapper"
TARGET_PROCESS_IDENTITY_SHA256="$(
  sha256sum "$TARGET_PROCESS_IDENTITY" | awk '{print $1}'
)"
printf '%s\n' \
  "ncu_target_process_sha256=$TARGET_PROCESS_IDENTITY_SHA256" \
  "target_shutdown_policy=exact-pidfd-TERM" \
  >> "$RUN_DIR/capture_manifest.env"

section "client --num-chunks $NUM_CLIENT_ACTION_CHUNKS (profile action chunks $WARMUP_ACTION_CHUNKS..$((WARMUP_ACTION_CHUNKS + PROFILE_ACTION_CHUNKS - 1)))"
command -v timeout >/dev/null 2>&1 || fatal "timeout is required to bound the NCU client phase"
timeout --signal=TERM --kill-after=60s "${CLIENT_TIMEOUT_SECONDS}s" \
  python test_client_AR.py --port "$PORT" --num-chunks "$NUM_CLIENT_ACTION_CHUNKS" \
  --video-dir "$PROFILE_VIDEO_DIR" --disable-websocket-keepalive \
  2>&1 | tee "$RUN_DIR/client.log"
CLIENT_RC=${PIPESTATUS[0]}
if (( CLIENT_RC != 0 )); then
  echo "FATAL: profiling client failed with exit code $CLIENT_RC"
  exit 4
fi
CLIENT_ACTION_CHUNKS=$(grep -c "=== Chunk [0-9].*: frames" "$RUN_DIR/client.log" || true)
if (( CLIENT_ACTION_CHUNKS != NUM_CLIENT_ACTION_CHUNKS )); then
  echo "FATAL: client sent $CLIENT_ACTION_CHUNKS/$NUM_CLIENT_ACTION_CHUNKS requested action chunks"
  exit 4
fi
if ! grep -q "\[profile\].* STOP " "$SERVER_LOG"; then
  echo "FATAL: profiler did not complete the requested active window"
  exit 5
fi
count_fixed_marker() {
  { grep -oF "$1" "$2" 2>/dev/null || true; } | wc -l | tr -d '[:space:]'
}
PROMPT_CACHE_ENABLED_COUNT="$(count_fixed_marker '[prompt-cache] enabled' "$SERVER_LOG")"
PROMPT_CACHE_MISS_COUNT="$(count_fixed_marker '[prompt-cache] miss encoded' "$SERVER_LOG")"
PROMPT_CACHE_DISABLED_COUNT="$(count_fixed_marker '[prompt-cache] disabled' "$SERVER_LOG")"
if (( PROMPT_CACHE_ENABLED_COUNT != 1 ||
      PROMPT_CACHE_MISS_COUNT != EXPECTED_PROMPT_CACHE_MISSES ||
      PROMPT_CACHE_DISABLED_COUNT != 0 )); then
  echo "FATAL: prompt-cache runtime contract failed: enabled=$PROMPT_CACHE_ENABLED_COUNT misses=$PROMPT_CACHE_MISS_COUNT disabled=$PROMPT_CACHE_DISABLED_COUNT"
  exit 5
fi
if grep -qE '\[vae-compile\]|\[vae-trt\]|\[seed-cudagraph\]' "$SERVER_LOG"; then
  echo "FATAL: a non-golden VAE/seed backend initialized"
  exit 5
fi

section "wait for capture (==PROF== stable 5 min or cap; <=$((CAPTURE_WAIT_TIMEOUT_SECONDS / 60)) min)"
prev=-1; stable=0; waited=0
while (( waited < CAPTURE_WAIT_TIMEOUT_SECONDS )); do
  cur=$(grep -ac "==PROF== Profiling" "$SERVER_LOG" || true)
  if (( cur >= LAUNCH_COUNT )); then echo "  cap reached ($cur)"; break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "  ncu already exited ($cur profiled)"; break; fi
  if (( cur == prev )); then stable=$((stable+60)); else stable=0; fi
  (( stable >= 300 )) && { echo "  count stable at $cur for 5 min"; break; }
  prev=$cur; sleep 60; waited=$((waited+60))
  (( waited % 600 == 0 )) && echo "  [$((waited/60))min] profiled=$cur"
done

section "graceful shutdown: TERM the TARGET, let ncu finalize"
signal_exact_profile_target "$TARGET_PROCESS_SHUTDOWN" || \
  fatal "exact profiler target validation/signaling failed; refusing pattern-based shutdown"
TARGET_PROCESS_SHUTDOWN_SHA256="$(
  sha256sum "$TARGET_PROCESS_SHUTDOWN" | awk '{print $1}'
)"
printf 'ncu_target_shutdown_sha256=%s\n' \
  "$TARGET_PROCESS_SHUTDOWN_SHA256" >> "$RUN_DIR/capture_manifest.env"
wam_wait_and_reap_child_bounded "$SERVER_PID" "$FINALIZATION_TIMEOUT_SECONDS"
FINALIZE_WAIT_RC=$?
if (( FINALIZE_WAIT_RC == 0 )); then
  NCU_RC="$WAM_PROCESS_CHILD_RC"
  SERVER_PID=""
else
  echo "NCU wrapper exceeded the ${FINALIZATION_TIMEOUT_SECONDS}s natural-finalization deadline; escalating TERM then KILL" >&2
  wam_terminate_and_reap_child_bounded \
    "$SERVER_PID" \
    "$FINALIZATION_TERM_GRACE_SECONDS" \
    "$FINALIZATION_KILL_GRACE_SECONDS"
  FINALIZE_STOP_RC=$?
  FINALIZE_STOP_PHASE="$WAM_PROCESS_PHASE"
  FINALIZE_CHILD_RC="${WAM_PROCESS_CHILD_RC:-unavailable}"
  SERVER_PID=""
  if (( FINALIZE_STOP_RC != 0 )); then
    fatal "NCU wrapper remained alive past the bounded TERM/KILL deadline; report may be incomplete"
  fi
  fatal "NCU wrapper required forced $FINALIZE_STOP_PHASE after finalization timeout (native rc=$FINALIZE_CHILD_RC); report may be incomplete"
fi
[[ "$NCU_RC" =~ ^[0-9]+$ ]] || \
  fatal "NCU wrapper exit status was not captured"
if (( NCU_RC != 0 )); then
  fatal "NCU wrapper exited nonzero (native rc=$NCU_RC); preserving logs and report for diagnosis"
fi
printf 'ncu_wrapper_native_rc=%s\n' "$NCU_RC" \
  >> "$RUN_DIR/capture_manifest.env"

REP="$RUN_DIR/ncu_unified_${NCU_MODULE}.ncu-rep"
section "in-job exports"
PROFILED=$(grep -ac "==PROF== Profiling" "$SERVER_LOG" || true)
echo "profiled launches: $PROFILED / cap $LAUNCH_COUNT"
if (( PROFILED < LAUNCH_COUNT )); then
  echo "FATAL: capture completed only $PROFILED/$LAUNCH_COUNT requested launches"
  exit 6
fi
if [[ -f "$REP" ]]; then
  # Canonical numeric interface: NCU's details-page CSV emits one native row
  # per launch/metric, including explicit metric names and base units. The raw
  # page is a wide table in NCU 2025.2 and does not support
  # --print-metric-name; downstream normalization therefore uses this native
  # long-form export and never recommendation prose.
  if ! "$NCU" --import "$REP" --csv --page details "${NCU_EXPORT_ARGS[@]}" \
      > "$RUN_DIR/per_launch_metrics.csv" 2> "$RUN_DIR/per_launch_metrics.err"; then
    echo "FATAL: per-launch native numeric export failed"
    exit 7
  fi
  if ! (( $(wc -l < "$RUN_DIR/per_launch_metrics.csv") > 1 )); then
    echo "FATAL: per-launch native numeric export is empty"
    exit 7
  fi
  if ! "$NCU" --import "$REP" --csv --page details "${NCU_EXPORT_ARGS[@]}" \
      --print-summary per-kernel \
      --metrics "$SUMMARY_METRICS" \
      > "$RUN_DIR/per_kernel_summary.csv" 2> "$RUN_DIR/per_kernel_summary.err"; then
    echo "FATAL: per-kernel CSV export failed"
    exit 7
  fi
  echo "per_kernel_summary.csv rows: $(wc -l < "$RUN_DIR/per_kernel_summary.csv")"
  if ! "$NCU" --import "$REP" --page details \
      > "$RUN_DIR/details.txt" 2> "$RUN_DIR/details.err"; then
    echo "FATAL: NCU details export failed"
    exit 7
  fi
  echo "details.txt: $(wc -l < "$RUN_DIR/details.txt") lines"
  grep -aE "Est. Speedup|OPT|WRN" "$RUN_DIR/details.txt" | sort | uniq -c | sort -rn | head -40 \
    > "$RUN_DIR/recommendations.txt" || true
  SOURCE_EXPORT_STATUS=not_requested
  SOURCE_EXPORT_REASON="source detail was not requested"
  SOURCE_CORRELATION_ROWS=0
  SOURCE_EXPORT_PATH=""
  if [[ "$NCU_DETAIL_LEVEL" == source ]]; then
    SOURCE_EXPORT_PATH="$RUN_DIR/source.csv"
    if [[ "$SOURCE_PRINT_SOURCE_SUPPORTED" != true ]]; then
      : > "$SOURCE_EXPORT_PATH"
      SOURCE_EXPORT_STATUS=unavailable
      SOURCE_EXPORT_REASON="installed NCU does not advertise --print-source cuda,sass"
    else
      if ! "$NCU" --import "$REP" --page source --print-source cuda,sass \
          > "$RUN_DIR/source.txt" 2> "$RUN_DIR/source.err"; then
        rm -f "$RUN_DIR/source.txt"
      fi
      if "$NCU" --import "$REP" --csv --page source --print-source cuda,sass \
        "${NCU_UNIT_ARGS[@]}" \
        > "$SOURCE_EXPORT_PATH" 2> "$RUN_DIR/source_csv.err"; then
        if SOURCE_CORRELATION_ROWS=$(python \
            "$KV_DIR/profiling/analyze_ncu_unified.py" \
            --validate-source-csv "$SOURCE_EXPORT_PATH" \
            2> "$RUN_DIR/source_validation.err"); then
          if [[ "$SOURCE_CORRELATION_ROWS" =~ ^[0-9]+$ ]] && \
              (( SOURCE_CORRELATION_ROWS > 0 )); then
            SOURCE_EXPORT_STATUS=available
            SOURCE_EXPORT_REASON="native source CSV contains validated SASS address-to-source/line correlation rows"
          else
            SOURCE_EXPORT_STATUS=unavailable
            SOURCE_EXPORT_REASON="native source CSV contains no validated SASS address-to-source/line correlation rows"
          fi
        else
          SOURCE_CORRELATION_ROWS=0
          SOURCE_EXPORT_STATUS=unavailable
          SOURCE_EXPORT_REASON="native source CSV is empty or unparseable"
        fi
      else
        SOURCE_EXPORT_STATUS=unavailable
        SOURCE_EXPORT_REASON="installed NCU or captured kernels could not export a native source CSV"
      fi
    fi
  fi
  NCU_ANALYSIS_ARGS=(
    --expected-launches "$LAUNCH_COUNT"
    --expected-phase "$NVTX_RANGE"
    --expected-first-action-chunk "$WARMUP_ACTION_CHUNKS"
    --expected-last-action-chunk "$((WARMUP_ACTION_CHUNKS + PROFILE_ACTION_CHUNKS - 1))"
  )
  if [[ -n "${NCU_KERNEL_FILTER:-}" ]]; then
    NCU_ANALYSIS_ARGS+=(--expected-kernel "$NCU_KERNEL_FILTER")
  fi
  if [[ "$NCU_CAPTURE_MODE" == "stratum" ]]; then
    NCU_ANALYSIS_ARGS+=(
      --expected-action-chunk "$NCU_CAPTURE_ACTION_CHUNK"
      --expected-shape-phase "$EXPECTED_SHAPE_PHASE"
      --expected-kv "$EXPECTED_SHAPE_KV"
    )
  fi
  if python "$KV_DIR/profiling/analyze_ncu_details.py" \
      "${NCU_ANALYSIS_ARGS[@]}" "$RUN_DIR/details.txt" > "$RUN_DIR/analysis.md"; then
    echo "analysis.md: $(wc -l < "$RUN_DIR/analysis.md") lines"
  else
    echo "FATAL: corrected details analysis failed"
    exit 6
  fi
  if ! python "$KV_DIR/profiling/analyze_ncu_unified.py" \
      --native-csv "$RUN_DIR/per_launch_metrics.csv" \
      --details "$RUN_DIR/details.txt" \
      --raw-report "$REP" \
      --per-launch-json "$RUN_DIR/launch_metrics.json" \
      --aggregate-json "$RUN_DIR/aggregate_metrics.json" \
      --output-csv "$RUN_DIR/launch_metrics.csv" \
      --markdown "$RUN_DIR/native_analysis.md"; then
    echo "FATAL: native per-launch structured analysis failed"
    exit 7
  fi
  VELOQ_STATUS=not-run
  VELOQ_REASON=veloq-executable-not-supplied
  VELOQ_VERSION=""
  if [[ -n "$VELOQ" && -x "$VELOQ" ]]; then
    VELOQ_VERSION="$($VELOQ --version 2>&1 | head -1 || true)"
    if [[ -z "$VELOQ_VERSION" ]]; then
      VELOQ_STATUS=incompatible
      VELOQ_REASON=veloq-version-unavailable
    elif "$VELOQ" ncu summary "$REP" > "$RUN_DIR/veloq_summary.json" \
        2> "$RUN_DIR/veloq_summary.err"; then
      VELOQ_STATUS=compatible
      VELOQ_REASON=""
    else
      VELOQ_STATUS=incompatible
      VELOQ_REASON=ncu-reader-rejected-report
      rm -f "$RUN_DIR/veloq_summary.json"
    fi
  fi
  python - \
    "$RUN_DIR/veloq_status.json" "$VELOQ_STATUS" "$VELOQ_VERSION" \
    "$VELOQ_REASON" <<'PY' || fatal "failed to record optional VeloQ capability"
import json
import pathlib
import sys

pathlib.Path(sys.argv[1]).write_text(
    json.dumps(
        {
            "schema_version": 1,
            "status": sys.argv[2],
            "tool_version": sys.argv[3] or None,
            "reason_code": sys.argv[4] or None,
        },
        indent=2,
        sort_keys=True,
    )
    + "\n"
)
PY
  gzip -f "$RUN_DIR/details.txt"
  RAW_REPORT_LOCATOR="${NCU_RAW_REPORT_LOCATOR:-artifact-relative:$(basename "$REP")}";
  python - \
    "$REP" "$RUN_DIR/raw_report.json" "$RAW_REPORT_LOCATOR" \
    "$RUN_DIR/ncu_version.txt" "$RUN_DIR/capture_manifest.env" \
    "$SOURCE_EXPORT_STATUS" "$SOURCE_EXPORT_REASON" \
    "$RUN_DIR/per_launch_metrics.csv" "$RUN_DIR/details.txt.gz" \
    "$RUN_DIR/launch_metrics.json" "$RUN_DIR/aggregate_metrics.json" \
    "$RUN_DIR/ncu_capabilities.json" \
    "$RUN_DIR/requested_summary_metrics.txt" \
    "$RUN_DIR/resolved_summary_metrics.txt" \
    "$RUN_DIR/unsupported_summary_metrics.txt" \
    "$RUN_DIR/rank_device_0.json" \
    "$SOURCE_CORRELATION_ROWS" "$SOURCE_EXPORT_PATH" \
    "$TARGET_PROCESS_IDENTITY" "$TARGET_PROCESS_SHUTDOWN" <<'PY' || \
    fatal "failed to record raw NCU report identity"
import gzip
import hashlib
import json
import pathlib
import sys

def sha256_stream(stream):
    digest = hashlib.sha256()
    size = 0
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
        size += len(chunk)
    return digest.hexdigest(), size

def file_identity(path):
    with path.open("rb") as stream:
        digest, size = sha256_stream(stream)
    return {"filename": path.name, "sha256": digest, "size_bytes": size}

def source_digest(value):
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()

report = pathlib.Path(sys.argv[1])
numeric = pathlib.Path(sys.argv[8])
details_gz = pathlib.Path(sys.argv[9])
structured_path = pathlib.Path(sys.argv[10])
aggregate_path = pathlib.Path(sys.argv[11])
capabilities_path = pathlib.Path(sys.argv[12])
requested_metrics_path = pathlib.Path(sys.argv[13])
resolved_metrics_path = pathlib.Path(sys.argv[14])
unsupported_metrics_path = pathlib.Path(sys.argv[15])
rank_device_path = pathlib.Path(sys.argv[16])
source_correlation_rows = int(sys.argv[17])
source_export_path = pathlib.Path(sys.argv[18]) if sys.argv[18] else None
target_process_path = pathlib.Path(sys.argv[19])
target_shutdown_path = pathlib.Path(sys.argv[20])
for path in (
    report,
    numeric,
    details_gz,
    structured_path,
    aggregate_path,
    capabilities_path,
    requested_metrics_path,
    resolved_metrics_path,
    rank_device_path,
    target_process_path,
    target_shutdown_path,
):
    if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
        raise ValueError(f"bound capture artifact is not a nonempty regular file: {path}")
if not unsupported_metrics_path.is_file() or unsupported_metrics_path.is_symlink():
    raise ValueError(
        "bound unsupported metric inventory is not a regular file: "
        f"{unsupported_metrics_path}"
    )
if source_export_path is not None and (
    not source_export_path.is_file() or source_export_path.is_symlink()
):
    raise ValueError(
        f"bound native source correlation export is not a regular file: {source_export_path}"
    )
source_status = sys.argv[6]
if source_status == "available" and (
    source_export_path is None
    or source_export_path.stat().st_size <= 0
    or source_correlation_rows <= 0
):
    raise ValueError("available source correlation requires a nonempty CSV and positive row count")
if source_status == "not_requested" and (
    source_export_path is not None or source_correlation_rows != 0
):
    raise ValueError("not-requested source correlation cannot bind an export")
if source_status == "unavailable" and source_export_path is None:
    raise ValueError("requested but unavailable source correlation must retain its native CSV")

raw_identity = file_identity(report)
numeric_identity = file_identity(numeric)
details_identity = file_identity(details_gz)
with gzip.open(details_gz, "rb") as stream:
    details_content_sha, details_content_size = sha256_stream(stream)
details_source_identity = {
    "filename": details_gz.name.removesuffix(".gz"),
    "sha256": details_content_sha,
    "size_bytes": details_content_size,
}
expected_sources = {
    "raw_report": raw_identity,
    "native_csv": numeric_identity,
    "details": details_source_identity,
}
expected_sources_sha = source_digest(expected_sources)
source_export_identity = (
    file_identity(source_export_path) if source_export_path is not None else None
)
rank_device_identity = file_identity(rank_device_path)
target_process_identity = file_identity(target_process_path)
target_shutdown_identity = file_identity(target_shutdown_path)
rank_device_record = json.loads(rank_device_path.read_text(encoding="utf-8"))
target_process_record = json.loads(target_process_path.read_text(encoding="utf-8"))
target_shutdown_record = json.loads(target_shutdown_path.read_text(encoding="utf-8"))
if (
    target_process_record.get("schema_version") != 1
    or target_process_record.get("kind")
    != "dreamzero.ncu-target-process-identity"
    or (target_process_record.get("target") or {}).get("pid")
    != rank_device_record.get("pid")
    or (target_process_record.get("rank_device") or {}).get("sha256")
    != rank_device_identity["sha256"]
):
    raise ValueError(
        "exact NCU target identity does not bind the verified rank/device process"
    )
if (
    target_shutdown_record.get("status") not in {"signaled", "already-exited"}
    or target_shutdown_record.get("pid") != rank_device_record.get("pid")
    or target_shutdown_record.get("signal") != "SIGTERM"
):
    raise ValueError("NCU target shutdown record is not an exact SIGTERM outcome")
structured = json.loads(structured_path.read_text(encoding="utf-8"))
if structured.get("source_artifacts") != expected_sources:
    raise ValueError("launch_metrics.json source artifacts do not match capture files")
if structured.get("source_artifacts_sha256") != expected_sources_sha:
    raise ValueError("launch_metrics.json source artifact digest does not match")
aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
if aggregate.get("authority") != "non-authoritative-derived-summary":
    raise ValueError("aggregate_metrics.json must remain explicitly non-authoritative")
if aggregate.get("source_artifacts") != expected_sources:
    raise ValueError("aggregate_metrics.json source artifacts do not match capture files")
if aggregate.get("source_artifacts_sha256") != expected_sources_sha:
    raise ValueError("aggregate_metrics.json source artifact digest does not match")

manifest = {}
for line in pathlib.Path(sys.argv[5]).read_text(errors="replace").splitlines():
    if line and not line.startswith("#") and "=" in line:
        key, value = line.split("=", 1)
        manifest[key] = value
if manifest.get("world_size") != "1" or manifest.get(
    "launcher_expected_world_size"
) != "1":
    raise ValueError("NCU manifest does not retain the explicit one-rank contract")
if manifest.get("rank_device_0_sha256") != rank_device_identity["sha256"]:
    raise ValueError("NCU manifest does not bind the verified rank_device_0.json")
if manifest.get("ncu_target_process_sha256") != target_process_identity["sha256"]:
    raise ValueError("NCU manifest does not bind the exact target-process identity")
if manifest.get("ncu_target_shutdown_sha256") != target_shutdown_identity["sha256"]:
    raise ValueError("NCU manifest does not bind the exact target shutdown record")
if manifest.get("target_shutdown_policy") != "exact-pidfd-TERM":
    raise ValueError("NCU manifest does not retain the exact target shutdown policy")
payload = {
    "schema_version": 1,
    "storage_locator": sys.argv[3],
    "filename": report.name,
    "size_bytes": raw_identity["size_bytes"],
    "sha256": raw_identity["sha256"],
    "ncu_version": pathlib.Path(sys.argv[4]).read_text(errors="replace").strip(),
    "native_reopen": {
        "status": "verified",
        "evidence": "per_launch_metrics.csv was exported from the closed report",
    },
    "artifact_binding": {
        "hash_algorithm": "sha256",
        "raw_report": raw_identity,
        "authoritative_exports": {
            "numeric_export": {
                **numeric_identity,
                "authority": "native-numeric-export",
            },
            "details_export": {
                **details_identity,
                "authority": "native-details-nvtx-export",
                "content_encoding": "gzip",
                "uncompressed_filename": details_source_identity["filename"],
                "uncompressed_sha256": details_content_sha,
                "uncompressed_size_bytes": details_content_size,
            },
            "structured_launch_export": {
                **file_identity(structured_path),
                "authority": "canonical-derived-per-launch-export",
                "source_artifacts_sha256": expected_sources_sha,
            },
        },
        "non_authoritative_exports": {
            "aggregate_metrics": {
                **file_identity(aggregate_path),
                "authority": "non-authoritative-derived-summary",
                "source_artifacts_sha256": expected_sources_sha,
            }
        },
        "capture_policy_artifacts": {
            "ncu_capabilities": {
                **file_identity(capabilities_path),
                "authority": "capture-policy-capability-record",
            },
            "requested_summary_metrics": {
                **file_identity(requested_metrics_path),
                "authority": "capture-policy-requested-metric-inventory",
            },
            "resolved_summary_metrics": {
                **file_identity(resolved_metrics_path),
                "authority": "capture-policy-resolved-metric-inventory",
            },
            "unsupported_summary_metrics": {
                **file_identity(unsupported_metrics_path),
                "authority": "capture-policy-unsupported-metric-inventory",
            },
            "rank_device_identity": {
                **rank_device_identity,
                "authority": "capture-policy-rank-device-identity",
            },
            "target_process_identity": {
                **target_process_identity,
                "authority": "capture-policy-exact-target-process-identity",
            },
            "target_process_shutdown": {
                **target_shutdown_identity,
                "authority": "capture-policy-exact-target-shutdown-record",
            },
        },
        "capability_exports": (
            {
                "source_correlation_csv": {
                    **source_export_identity,
                    "authority": "native-source-correlation-export",
                }
            }
            if source_export_identity is not None
            else {}
        ),
    },
    "normalized_capture_configuration": manifest,
    "source_export": {
        "status": source_status,
        "reason": sys.argv[7],
        "record_count": source_correlation_rows,
        "artifact": source_export_identity,
    },
    "retrieval_policy": "explicit selected retrieval with size and SHA-256 verification; never copied implicitly",
}
pathlib.Path(sys.argv[2]).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY
  if ! (( $(wc -l < "$RUN_DIR/per_kernel_summary.csv") > 1 )); then
    echo "NVTX_MATCH_FAILED — include '$NVTX_INCLUDE' matched 0 launches"
    exit 8
  fi
else
  echo "NO .ncu-rep produced; server log tail:"; tail -100 "$SERVER_LOG"
  exit 9
fi
python "$KV_DIR/profiling/ncu_attempt_lifecycle.py" mark-complete \
  "${ATTEMPT_LIFECYCLE_ARGS[@]}" \
  --contract-sha256 "$NCU_CONTRACT_SHA256" || \
  fatal "failed to commit the validated NCU capture completion marker"
section "artifacts"; ls -lh "$RUN_DIR" | grep -vE "triton_cache|inductor_cache" || true
echo "DONE_NCU_UNIFIED module=$NCU_MODULE"
