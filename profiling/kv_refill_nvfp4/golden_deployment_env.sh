#!/bin/bash
# Canonical DreamZero deployment environment.
#
# Source this file after defining REPO, CKPT, ENGINE, and ENGINE_MODE.  It
# deliberately overwrites or unsets experiment variables inherited through
# `sbatch --export=ALL`; a golden run must not depend on the submitter's shell.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "FATAL: golden_deployment_env.sh must be sourced, not executed" >&2
  exit 2
fi

for required_name in REPO CKPT ENGINE; do
  if [[ -z "${!required_name:-}" ]]; then
    echo "FATAL: source golden_deployment_env.sh after setting $required_name" >&2
    return 2
  fi
done

ENGINE_MODE="${ENGINE_MODE:-v6}"
if [[ "$ENGINE_MODE" != "v6" ]]; then
  echo "FATAL: the deployment golden requires ENGINE_MODE=v6 (got $ENGINE_MODE)" >&2
  return 2
fi

export DREAMZERO_GOLDEN_CONFIG_ID="unified_v6_prompt_cache_eager_vae_20260716"
export ENGINE_MODE
export NUM_DIT_STEPS=4
export DYNAMIC_CACHE_SCHEDULE=false
export ENABLE_TENSORRT=true
# Keep the previously validated host-helper compile setting.  Stock encoder
# compilation is independently disabled by ENABLE_TENSORRT=true, and the VAE
# backend is pinned explicitly below.
export DISABLE_TORCH_COMPILE=false
export COMPILE_DIT_BLOCKS=false
unset COMPILE_DIT_MODE

export DREAMZERO_ROOT="$REPO"
export DREAMZERO_CHECKPOINT="$CKPT"

# UMT5/text-encoder policy: compute once per exact token IDs + attention mask,
# retain the result on device, and bound the per-rank LRU.
export DZ_CACHE_PROMPT_EMBEDDINGS=true
export DZ_PROMPT_CACHE_MAX_ENTRIES=8
export DZ_PROMPT_CACHE_VERBOSE=false
export DZ_OFFLOAD_ENCODERS=false

# VAE policy: deployed eager BF16.  Both torch.compile and TensorRT candidates
# failed the serving fidelity gate; inherited engine paths must never arm them.
export DZ_COMPILE_VAE=false
export DZ_WARM_VAE_COMPILE=false
unset DZ_VAE_WARMUP_ITERS
unset DZ_VAE_T9_ENGINE DZ_VAE_T33_ENGINE
unset DZ_VAE_TRT_WARMUP_ITERS DZ_VAE_TRT_PREFLIGHT_INPUTS
unset DZ_VAE_TRT_PREFLIGHT_MAX_RELRMSE

# The exact seed/refill CUDA graph remains a validated experiment, not part of
# this conservative deployment golden.
export DZ_SEED_CUDA_GRAPH=false
export DZ_SEED_CUDA_GRAPH_VERIFY=false
export DZ_SEED_CUDA_GRAPH_VERIFY_STATE=false
unset DZ_SEED_CUDA_GRAPH_WARMUP_ITERS

# One v6 engine owns both denoise and steady refill.  Seed/reset refill remains
# resident eager BF16; legacy/dual engine variables are removed fail-closed.
unset LOAD_TRT_ENGINE LOAD_REFILL_TRT_ENGINE LOAD_REFILL_NVFP4_ENGINE
unset DZ_UNIFIED_ENGINE DZ_DUAL_REFILL_ENGINE
export DZ_UNIFIED_V6_ENGINE="$ENGINE"
export DZ_UNIFIED_SEED_MODE=eager-resident

dreamzero_assert_golden_env() {
  local failures=()
  [[ "$ENGINE_MODE" == "v6" ]] || failures+=("ENGINE_MODE=$ENGINE_MODE")
  [[ "$DZ_UNIFIED_V6_ENGINE" == "$ENGINE" ]] || failures+=("v6_engine_mismatch")
  [[ "$NUM_DIT_STEPS" == "4" ]] || failures+=("NUM_DIT_STEPS=$NUM_DIT_STEPS")
  [[ "$DYNAMIC_CACHE_SCHEDULE" == "false" ]] || failures+=("dynamic_cache=$DYNAMIC_CACHE_SCHEDULE")
  [[ "$ENABLE_TENSORRT" == "true" ]] || failures+=("ENABLE_TENSORRT=$ENABLE_TENSORRT")
  [[ "$DISABLE_TORCH_COMPILE" == "false" ]] || failures+=("DISABLE_TORCH_COMPILE=$DISABLE_TORCH_COMPILE")
  [[ "$COMPILE_DIT_BLOCKS" == "false" ]] || failures+=("COMPILE_DIT_BLOCKS=$COMPILE_DIT_BLOCKS")
  [[ "$DZ_CACHE_PROMPT_EMBEDDINGS" == "true" ]] || failures+=("prompt_cache=$DZ_CACHE_PROMPT_EMBEDDINGS")
  [[ "$DZ_PROMPT_CACHE_MAX_ENTRIES" == "8" ]] || failures+=("prompt_cache_entries=$DZ_PROMPT_CACHE_MAX_ENTRIES")
  [[ "$DZ_PROMPT_CACHE_VERBOSE" == "false" ]] || failures+=("prompt_cache_verbose=$DZ_PROMPT_CACHE_VERBOSE")
  [[ "$DZ_OFFLOAD_ENCODERS" == "false" ]] || failures+=("offload_encoders=$DZ_OFFLOAD_ENCODERS")
  [[ "$DZ_COMPILE_VAE" == "false" ]] || failures+=("vae_compile=$DZ_COMPILE_VAE")
  [[ "$DZ_WARM_VAE_COMPILE" == "false" ]] || failures+=("vae_warm=$DZ_WARM_VAE_COMPILE")
  [[ -z "${DZ_VAE_T9_ENGINE+x}" && -z "${DZ_VAE_T33_ENGINE+x}" ]] || failures+=("vae_trt_armed")
  [[ "$DZ_SEED_CUDA_GRAPH" == "false" ]] || failures+=("seed_graph=$DZ_SEED_CUDA_GRAPH")
  [[ "$DZ_UNIFIED_SEED_MODE" == "eager-resident" ]] || failures+=("seed_mode=$DZ_UNIFIED_SEED_MODE")
  [[ -z "${DZ_UNIFIED_ENGINE+x}" && -z "${DZ_DUAL_REFILL_ENGINE+x}" ]] || failures+=("legacy_engine_armed")
  if (( ${#failures[@]} )); then
    echo "FATAL: deployment golden environment drift: ${failures[*]}" >&2
    return 2
  fi
}

dreamzero_write_golden_manifest() {
  local output="${1:?manifest output path required}"
  {
    printf 'golden_config_id=%s\n' "$DREAMZERO_GOLDEN_CONFIG_ID"
    printf 'engine_mode=%s\n' "$ENGINE_MODE"
    printf 'engine=%s\n' "$ENGINE"
    printf 'num_dit_steps=%s\n' "$NUM_DIT_STEPS"
    printf 'dynamic_cache_schedule=%s\n' "$DYNAMIC_CACHE_SCHEDULE"
    printf 'enable_tensorrt=%s\n' "$ENABLE_TENSORRT"
    printf 'disable_torch_compile=%s\n' "$DISABLE_TORCH_COMPILE"
    printf 'compile_dit_blocks=%s\n' "$COMPILE_DIT_BLOCKS"
    printf 'prompt_cache=%s\n' "$DZ_CACHE_PROMPT_EMBEDDINGS"
    printf 'prompt_cache_max_entries=%s\n' "$DZ_PROMPT_CACHE_MAX_ENTRIES"
    printf 'prompt_cache_verbose=%s\n' "$DZ_PROMPT_CACHE_VERBOSE"
    printf 'offload_encoders=%s\n' "$DZ_OFFLOAD_ENCODERS"
    printf 'vae_backend=eager_bf16\n'
    printf 'vae_compile=%s\n' "$DZ_COMPILE_VAE"
    printf 'vae_trt=false\n'
    printf 'seed_cuda_graph=%s\n' "$DZ_SEED_CUDA_GRAPH"
    printf 'seed_mode=%s\n' "$DZ_UNIFIED_SEED_MODE"
  } > "$output"
}

dreamzero_assert_golden_env
