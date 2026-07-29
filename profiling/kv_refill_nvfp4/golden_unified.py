"""Golden acceptance test for the unified NVFP4 engine (refill + denoise + seed).

Mandatory pipeline position: semantic/liveness audit -> THIS direct gate ->
two-rank serving simulation -> prompt-cache A/B -> three-scene 30-episode campaign.

Checks, all against the bf16 eager DiT on identical inputs:
  refill mode  new-slice KV mean relRMSE at every runtime KV prefix
               {880, 2640, 4400}; hard default mean/layer limits 0.60/0.75
               (signature-drift canary — the real-calibrated v6 signature on
               randn probes is ~0.54; real-input quality is serving-sim's job)
  denoise mode video/action-pred relRMSE at every runtime KV prefix
               {880, 2640, 4400, 6160}; actions gated at 0.10 against
               --production-engine; video gated RELATIVELY (candidate's
               eager-distance may exceed production's by at most 0.02).
               Without that reference, the documented synthetic-input eager
               ceiling is 0.75.
  obs-live     dead-input canary: two different x MUST change refill outputs
               (bit-identical outputs = v1 observation-blind fiasco)
  NaN          every engine output must be finite

Run (GB200):
    ENABLE_TENSORRT=true torchrun --standalone --nproc_per_node=1 golden_unified.py \
        --model-path $CKPT --engine-path $CKPT/tensorrt/unified/WanModel_unified_nvfp4.trt \
        [--production-engine $CKPT/tensorrt/wan/WanModel_nvfp4.trt] \
        --out-json golden_unified.json
"""
import argparse
from collections import Counter
import json
import math
import os
import sys

# Keep the verdict logic importable in a CPU-only test environment. The actual
# model cases still require torch/CUDA and are guarded in main().
try:
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
except ModuleNotFoundError:  # pragma: no cover - exercised by CPU-only tests
    torch = None
    dist = None
    init_device_mesh = None

import common  # noqa: F401
from common import (
    ACTION_DIM, ACTION_HORIZON, CLIP_DIM, CLIP_TOKENS, CONTEXT_DIM, CONTEXT_LEN,
    DEFAULT_CKPT, FRAME_SEQLEN, H_LATENT, HEAD_DIM, IN_CHANNELS, NUM_HEADS,
    NUM_LAYERS, STATE_DIM, W_LATENT, Y_CHANNELS,
)
REFILL_RUNTIME_KV_LENS = (880, 2640, 4400)
DENOISE_RUNTIME_KV_LENS = (880, 2640, 4400, 6160)
DEFAULT_SEEDS = (0, 1, 2)
# Synthetic randn probes are OFF-distribution for a real-data-calibrated
# engine: the validated v6 golden signature is ~0.52-0.55 mean KV relRMSE
# (job 5018017 recorded 0.54 and passed release).  0.60 is a signature-drift
# canary, not a quality bound; real-input refill quality is gated by
# serving-sim (real serve-parity inputs) and the closed-loop campaign.  The
# historical 0.16 belongs to the dummy-calibration era, where the calibration
# distribution matched the probe distribution.
DEFAULT_MAX_REFILL_KV_RELRMSE = 0.60
DEFAULT_MAX_REFILL_LAYER_KV_RELRMSE = 0.75
DEFAULT_MAX_DENOISE_PRODUCTION_RELRMSE = 0.10
DEFAULT_MAX_DENOISE_EAGER_RELRMSE = 0.75
# Two independently calibrated NVFP4 engines legitimately sit ~0.19 apart on
# video latents while EACH sits ~0.68 from bf16 eager on the same randn
# probes (measured, job 5225016) — an absolute candidate-vs-production video
# bound is therefore miscalibrated by construction.  The release question is
# relative: the candidate may not sit FARTHER from eager than the production
# engine does, beyond this margin (observed v6 excess: <= 0.006).  Actions
# remain gated absolutely against production.
DEFAULT_MAX_VIDEO_EXCESS_VS_PRODUCTION = 0.02
REFERENCE_SENSITIVITY_FLOOR = 1e-6
DEPLOYED_DIT_STEP_INDICES = (0, 1, 4, 9)


def _no_grad(fn):
    """torch.no_grad which remains importable when torch is not installed."""
    if torch is None:
        return fn
    return torch.no_grad()(fn)


def rel_rmse(test, ref):
    test = test.float()
    ref = ref.float()
    denom = ref.pow(2).mean().sqrt().clamp_min(1e-12)
    return ((test - ref).pow(2).mean().sqrt() / denom).item()


def same_shape(test, ref):
    try:
        return tuple(test.shape) == tuple(ref.shape)
    except (AttributeError, TypeError):
        return False


def checked_rel_rmse(test, ref):
    """Return +inf instead of allowing accidental broadcasting."""
    if not same_shape(test, ref):
        return math.inf
    return rel_rmse(test, ref)


def kv_output_shape_ok(values, refs):
    return (
        len(values) == NUM_LAYERS
        and len(refs) == NUM_LAYERS
        and all(same_shape(value, ref) for value, ref in zip(values, refs))
    )


def deployed_timestep_pairs(action_head, device):
    """Reproduce the serving scheduler and return the four executed DiT pairs."""
    from groot.vla.model.dreamzero.modules.flow_unipc_multistep_scheduler import (
        FlowUniPCMultistepScheduler,
    )

    active_indices = tuple(
        index for index, enabled in enumerate(action_head.dit_step_mask) if enabled
    )
    if active_indices != DEPLOYED_DIT_STEP_INDICES:
        raise RuntimeError(
            "golden requires the deployed NUM_DIT_STEPS=4 ladder at indices "
            f"{DEPLOYED_DIT_STEP_INDICES}, got {active_indices}"
        )

    scheduler_args = {
        "num_train_timesteps": action_head.scheduler.num_train_timesteps,
        "shift": 1,
        "use_dynamic_shifting": False,
    }
    video_scheduler = FlowUniPCMultistepScheduler(**scheduler_args)
    action_scheduler = FlowUniPCMultistepScheduler(**scheduler_args)
    video_scheduler.set_timesteps(
        action_head.num_inference_steps,
        device=device,
        shift=action_head.sigma_shift,
    )
    action_scheduler.set_timesteps(
        action_head.num_inference_steps,
        device=device,
        shift=action_head.sigma_shift,
    )

    if action_head.config.decouple_inference_noise:
        final_noise = action_head.config.video_inference_final_noise
        sigma_max = video_scheduler.sigmas[0].item()
        video_scheduler.sigmas = (
            video_scheduler.sigmas * (sigma_max - final_noise) / sigma_max
            + final_noise
        )
        video_scheduler.timesteps = (
            video_scheduler.sigmas[:-1] * 1000
        ).to(torch.int64)

    pairs = tuple(
        (
            int(video_scheduler.timesteps[index].item()),
            int(action_scheduler.timesteps[index].item()),
        )
        for index in active_indices
    )
    if len(pairs) != 4:
        raise RuntimeError(f"expected four deployed timestep pairs, got {pairs}")
    return pairs


def make_inputs(kv_len, device, dtype, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    batch = 1

    def rnd(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float32).to(
            device=device, dtype=dtype)

    x = rnd(batch, IN_CHANNELS, 2, H_LATENT, W_LATENT)
    y = rnd(batch, Y_CHANNELS, 2, H_LATENT, W_LATENT)
    context = rnd(batch, CONTEXT_LEN, CONTEXT_DIM)
    clip_feature = rnd(batch, CLIP_TOKENS, CLIP_DIM)
    kv = [rnd(2, batch, kv_len, NUM_HEADS, HEAD_DIM) for _ in range(NUM_LAYERS)]
    timestep = torch.zeros(batch, 2, dtype=torch.int64, device=device)
    return x, y, context, clip_feature, kv, timestep


@_no_grad
def refill_case(dit, refill_engine, kv_len, device, dtype, seed):
    x, y, context, clip_feature, kv, timestep = make_inputs(kv_len, device, dtype, seed)
    seq_len = 2 * FRAME_SEQLEN

    ref_video, _, ref_updated = dit._forward_inference(
        x=x, timestep=timestep, context=context, seq_len=seq_len,
        kv_cache=[t.clone() for t in kv], crossattn_cache=None,
        y=y, clip_feature=clip_feature, action=None, timestep_action=None, state=None,
        current_start_frame=kv_len // FRAME_SEQLEN,
    )
    ref_slices = [u[:, :, -seq_len:] for u in ref_updated]

    vid, new_kv = refill_engine(x=x, timestep=timestep, context=context,
                                kv_cache=kv, y=y, clip_feature=clip_feature)

    kv_shape_ok = kv_output_shape_ok(new_kv, ref_slices)
    per_layer_a = [
        checked_rel_rmse(new_kv[layer], ref_slices[layer])
        if layer < len(new_kv) and layer < len(ref_slices) else math.inf
        for layer in range(NUM_LAYERS)
    ]

    # obs-live canary: different x must change the persisted new-KV output.
    # The refill video prediction is discarded by the serving cache-update
    # path, so it cannot rescue a dead KV canary.
    x2 = torch.flip(x, dims=(-1,)) + 0.5
    ref_video2, _, ref_updated2 = dit._forward_inference(
        x=x2, timestep=timestep, context=context, seq_len=seq_len,
        kv_cache=[t.clone() for t in kv], crossattn_cache=None,
        y=y, clip_feature=clip_feature, action=None, timestep_action=None,
        state=None, current_start_frame=kv_len // FRAME_SEQLEN,
    )
    ref_slices2 = [u[:, :, -seq_len:] for u in ref_updated2]
    vid2, new_kv2 = refill_engine(x=x2, timestep=timestep, context=context,
                                  kv_cache=kv, y=y, clip_feature=clip_feature)
    per_layer_b = [
        checked_rel_rmse(new_kv2[layer], ref_slices2[layer])
        if layer < len(new_kv2) and layer < len(ref_slices2) else math.inf
        for layer in range(NUM_LAYERS)
    ]
    # Gate both observations. Otherwise an engine could be accurate for the
    # baseline while producing arbitrary values for the liveness perturbation.
    per_layer = [max(a, b) for a, b in zip(per_layer_a, per_layer_b)]
    finite = (
        torch.isfinite(ref_video).all().item()
        and torch.isfinite(ref_video2).all().item()
        and all(torch.isfinite(s).all().item() for s in ref_slices)
        and all(torch.isfinite(s).all().item() for s in ref_slices2)
        and torch.isfinite(vid).all().item()
        and torch.isfinite(vid2).all().item()
        and all(torch.isfinite(s).all().item() for s in new_kv)
        and all(torch.isfinite(s).all().item() for s in new_kv2)
    )
    shape_ok = (
        kv_shape_ok
        and kv_output_shape_ok(new_kv2, ref_slices2)
        and same_shape(vid, ref_video)
        and same_shape(vid2, ref_video2)
    )
    changed_kv_layers = (
        sum(not torch.equal(a, b) for a, b in zip(new_kv, new_kv2))
        if len(new_kv) == NUM_LAYERS and len(new_kv2) == NUM_LAYERS else 0
    )
    eager_sensitivity = [
        checked_rel_rmse(b, a) for a, b in zip(ref_slices, ref_slices2)
    ]
    engine_sensitivity = (
        [checked_rel_rmse(b, a) for a, b in zip(new_kv, new_kv2)]
        if len(new_kv) == NUM_LAYERS and len(new_kv2) == NUM_LAYERS
        else [0.0] * NUM_LAYERS
    )
    sensitivity_ok = all(
        math.isfinite(eager_value)
        and eager_value > REFERENCE_SENSITIVITY_FLOOR
        and math.isfinite(engine_value)
        and engine_value > 0.1 * eager_value
        for eager_value, engine_value in zip(eager_sensitivity, engine_sensitivity)
    )
    obs_live = shape_ok and changed_kv_layers == NUM_LAYERS and sensitivity_ok

    return {
        "mode": "refill", "kv_len": kv_len, "seed": seed,
        "kv_relrmse_mean": sum(per_layer) / len(per_layer),
        "kv_relrmse_max": max(per_layer),
        "kv_relrmse_worst_layer": int(per_layer.index(max(per_layer))),
        "video_pred_relrmse": checked_rel_rmse(vid, ref_video),
        "shape_ok": bool(shape_ok),
        "all_finite": bool(finite),
        "obs_live": bool(obs_live),
        "obs_live_changed_kv_layers": int(changed_kv_layers),
        "obs_live_sensitivity_ok": bool(sensitivity_ok),
        "eager_kv_sensitivity_min": min(eager_sensitivity),
        "engine_kv_sensitivity_min": min(engine_sensitivity),
        "refill_video_live": bool(not torch.equal(vid, vid2)),
    }


@_no_grad
def seed_case(dit, refill_engine, device, dtype, seed):
    """Eager 1-frame seed vs engine pad-2/keep-880 (kv prefix empty).
    UNWIRED BY DESIGN: every served mode runs the seed refill eager (the launcher
    asserts it); kept only for a future engine-served-seed experiment."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    B = 1
    def rnd(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    x1 = rnd(B, IN_CHANNELS, 1, H_LATENT, W_LATENT)
    y1 = rnd(B, Y_CHANNELS, 1, H_LATENT, W_LATENT)
    context = rnd(B, CONTEXT_LEN, CONTEXT_DIM)
    clip_feature = rnd(B, CLIP_TOKENS, CLIP_DIM)
    kv_empty = [torch.zeros(2, B, 0, NUM_HEADS, HEAD_DIM, dtype=dtype, device=device)
                for _ in range(NUM_LAYERS)]
    timestep = torch.zeros(B, 1, dtype=torch.int64, device=device)

    ref_video, _, ref_updated = dit._forward_inference(
        x=x1, timestep=timestep, context=context, seq_len=FRAME_SEQLEN,
        kv_cache=[t.clone() for t in kv_empty], crossattn_cache=None,
        y=y1, clip_feature=clip_feature, action=None, timestep_action=None, state=None,
        current_start_frame=0,
    )
    ref_slices = [u[:, :, -FRAME_SEQLEN:] for u in ref_updated]

    vid, new_kv = refill_engine(x=x1, timestep=timestep, context=context,
                                kv_cache=kv_empty, y=y1, clip_feature=clip_feature)
    per_layer = [
        checked_rel_rmse(new_kv[layer], ref_slices[layer])
        if layer < len(new_kv) and layer < len(ref_slices) else math.inf
        for layer in range(NUM_LAYERS)
    ]
    finite = all(torch.isfinite(s).all().item() for s in new_kv)
    return {
        "mode": "seed_pad", "seed": seed,
        "kv_relrmse_mean": sum(per_layer) / len(per_layer),
        "kv_relrmse_max": max(per_layer),
        "all_finite": bool(finite),
        "shape_ok": bool(kv_output_shape_ok(new_kv, ref_slices)
                         and same_shape(vid, ref_video)),
    }


@_no_grad
def register_live_case(
    dit, denoise_engine, production_engine, kv_len, device, dtype, seed,
):
    """v6 canary: action and state registers must both reach action output."""
    x, y, context, clip_feature, kv, _ = make_inputs(kv_len, device, dtype, seed)
    B = 1
    g = torch.Generator(device="cpu").manual_seed(30_000 + seed)
    timestep = torch.full((B, 2), 500, dtype=torch.int64, device=device)
    ta = torch.full((B, ACTION_HORIZON), 500, dtype=torch.int64, device=device)
    state_a = torch.randn(B, 1, STATE_DIM, generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    state_b = torch.randn(B, 1, STATE_DIM, generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    act_a = torch.randn(B, ACTION_HORIZON, ACTION_DIM, generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    act_b = torch.randn(B, ACTION_HORIZON, ACTION_DIM, generator=g, dtype=torch.float32).to(device=device, dtype=dtype)

    def eager(a, state):
        _, act, _ = dit._forward_inference(
            x=x, timestep=timestep, context=context, seq_len=2 * FRAME_SEQLEN,
            kv_cache=[t.clone() for t in kv], crossattn_cache=None,
            y=y, clip_feature=clip_feature, action=a, timestep_action=ta, state=state,
            current_start_frame=kv_len // FRAME_SEQLEN)
        return act

    def engine(which, a, state):
        _, act = which(
            x, timestep, context, kv_cache=kv, y=y,
            clip_feature=clip_feature, action=a, timestep_action=ta, state=state,
        )
        return act

    eager_a, eager_b = eager(act_a, state_a), eager(act_b, state_a)
    eager_action_sens = checked_rel_rmse(eager_b, eager_a)
    engine_a = engine(denoise_engine, act_a, state_a)
    engine_b = engine(denoise_engine, act_b, state_a)
    engine_action_sens = checked_rel_rmse(engine_b, engine_a)
    action_register_live = (
        same_shape(engine_a, eager_a)
        and same_shape(engine_b, eager_b)
        and not torch.equal(engine_a, engine_b)
        and eager_action_sens > REFERENCE_SENSITIVITY_FLOOR
        and engine_action_sens > 0.1 * eager_action_sens
    )

    eager_state_b = eager(act_a, state_b)
    engine_state_b = engine(denoise_engine, act_a, state_b)
    eager_state_sens = checked_rel_rmse(eager_state_b, eager_a)
    engine_state_sens = checked_rel_rmse(engine_state_b, engine_a)
    state_register_live = (
        same_shape(engine_state_b, eager_state_b)
        and not torch.equal(engine_a, engine_state_b)
        and eager_state_sens > REFERENCE_SENSITIVITY_FLOOR
        and engine_state_sens > 0.1 * eager_state_sens
    )
    shape_ok = (
        same_shape(engine_a, eager_a)
        and same_shape(engine_b, eager_b)
        and same_shape(engine_state_b, eager_state_b)
    )
    register_live = action_register_live and state_register_live
    eager_outputs = (eager_a, eager_b, eager_state_b)
    candidate_outputs = (engine_a, engine_b, engine_state_b)
    result = {
        "mode": "register_live", "kv_len": kv_len, "seed": seed,
        "eager_action_sens": eager_action_sens,
        "engine_action_sens": engine_action_sens,
        "eager_state_sens": eager_state_sens,
        "engine_state_sens": engine_state_sens,
        "register_action_vs_eager_relrmse": max(
            checked_rel_rmse(candidate, eager)
            for candidate, eager in zip(candidate_outputs, eager_outputs)
        ),
        "action_register_live": bool(action_register_live),
        "state_register_live": bool(state_register_live),
        "register_live": bool(register_live),
        "shape_ok": bool(shape_ok),
        "all_finite": bool(all(
            torch.isfinite(value).all().item()
            for value in (*eager_outputs, *candidate_outputs)
        )),
    }
    if production_engine is not None:
        production_outputs = (
            engine(production_engine, act_a, state_a),
            engine(production_engine, act_b, state_a),
            engine(production_engine, act_a, state_b),
        )
        result["shape_ok"] = bool(result["shape_ok"] and all(
            same_shape(production, eager)
            for production, eager in zip(production_outputs, eager_outputs)
        ))
        result["all_finite"] = bool(result["all_finite"] and all(
            torch.isfinite(value).all().item() for value in production_outputs
        ))
        result["register_action_vs_production_relrmse"] = max(
            checked_rel_rmse(candidate, production)
            for candidate, production in zip(candidate_outputs, production_outputs)
        )
        result["register_production_action_vs_eager_relrmse"] = max(
            checked_rel_rmse(production, eager)
            for production, eager in zip(production_outputs, eager_outputs)
        )
    return result


@_no_grad
def denoise_case(
    dit, denoise_engine, production_engine, kv_len, device, dtype, seed,
    timestep_pairs,
):
    """Gate accuracy at every deployed ladder timestep and input liveness."""
    x, y, context, clip_feature, kv, _ = make_inputs(kv_len, device, dtype, seed)
    batch = 1
    g = torch.Generator(device="cpu").manual_seed(10_000 + seed)
    action = torch.randn(batch, ACTION_HORIZON, ACTION_DIM, generator=g,
                         dtype=torch.float32).to(device=device, dtype=dtype)
    state = torch.randn(batch, 1, STATE_DIM, generator=g,
                        dtype=torch.float32).to(device=device, dtype=dtype)

    def time_tensors(pair):
        video_value, action_value = pair
        timestep = torch.full(
            (batch, 2), int(video_value), dtype=torch.int64, device=device)
        timestep_action = torch.full(
            (batch, ACTION_HORIZON), int(action_value),
            dtype=torch.int64, device=device)
        return timestep, timestep_action

    def run_eager(pair, cache=kv):
        timestep, timestep_action = time_tensors(pair)
        video, action_pred, _ = dit._forward_inference(
            x=x, timestep=timestep, context=context, seq_len=2 * FRAME_SEQLEN,
            kv_cache=[value.clone() for value in cache], crossattn_cache=None,
            y=y, clip_feature=clip_feature, action=action,
            timestep_action=timestep_action, state=state,
            current_start_frame=kv_len // FRAME_SEQLEN,
        )
        return video, action_pred

    def run_engine(engine, pair, cache=kv):
        timestep, timestep_action = time_tensors(pair)
        return engine(
            x, timestep, context, kv_cache=cache, y=y,
            clip_feature=clip_feature, action=action,
            timestep_action=timestep_action, state=state,
        )

    def outputs_finite(outputs):
        return all(torch.isfinite(value).all().item() for value in outputs)

    runtime_metrics = []
    accuracy_metrics = []
    finite = True
    shape_ok = True

    def record_accuracy(label, pair, references, candidates, cache=kv,
                        runtime=False):
        """Record and gate candidate/reference accuracy for any canary input."""
        nonlocal finite, shape_ok
        ref_video_value, ref_action_value = references
        candidate_video, candidate_action = candidates
        finite = finite and outputs_finite(
            (ref_video_value, ref_action_value, candidate_video, candidate_action))
        shape_ok = (
            shape_ok
            and same_shape(candidate_video, ref_video_value)
            and same_shape(candidate_action, ref_action_value)
        )
        row = {
            "case": label,
            "video_timestep": int(pair[0]),
            "action_timestep": int(pair[1]),
            "video_vs_eager_relrmse": checked_rel_rmse(
                candidate_video, ref_video_value),
            "action_vs_eager_relrmse": checked_rel_rmse(
                candidate_action, ref_action_value),
        }
        if production_engine is not None:
            production_video, production_action = run_engine(
                production_engine, pair, cache)
            finite = finite and outputs_finite(
                (production_video, production_action))
            shape_ok = (
                shape_ok
                and same_shape(production_video, ref_video_value)
                and same_shape(production_action, ref_action_value)
            )
            row.update({
                "video_vs_production_relrmse": checked_rel_rmse(
                    candidate_video, production_video),
                "action_vs_production_relrmse": checked_rel_rmse(
                    candidate_action, production_action),
                "production_video_vs_eager_relrmse": checked_rel_rmse(
                    production_video, ref_video_value),
                "production_action_vs_eager_relrmse": checked_rel_rmse(
                    production_action, ref_action_value),
            })
        accuracy_metrics.append(row)
        if runtime:
            runtime_metrics.append(row)

    baseline = None
    for pair in timestep_pairs:
        pair = tuple(int(value) for value in pair)
        ref_video, ref_action = run_eager(pair)
        uni_video, uni_action = run_engine(denoise_engine, pair)
        record_accuracy(
            "deployed_ladder", pair, (ref_video, ref_action),
            (uni_video, uni_action), runtime=True,
        )
        if baseline is None:
            baseline = (pair, ref_video, ref_action, uni_video, uni_action)

    if not runtime_metrics or baseline is None:
        raise ValueError("denoise timestep_pairs must contain deployed ladder pairs")
    baseline_pair, ref_video, ref_action, uni_video, uni_action = baseline

    # Different cache contents (same shape) must change both outputs at a
    # sensitivity commensurate with eager.
    kv_b = [torch.flip(value, dims=(2,)) + 0.25 for value in kv]
    ref_video_b, ref_action_b = run_eager(baseline_pair, kv_b)
    uni_video_b, uni_action_b = run_engine(denoise_engine, baseline_pair, kv_b)
    record_accuracy(
        "cache_perturbation", baseline_pair,
        (ref_video_b, ref_action_b), (uni_video_b, uni_action_b), cache=kv_b,
    )
    eager_cache_sens_video = checked_rel_rmse(ref_video_b, ref_video)
    eager_cache_sens_action = checked_rel_rmse(ref_action_b, ref_action)
    engine_cache_sens_video = checked_rel_rmse(uni_video_b, uni_video)
    engine_cache_sens_action = checked_rel_rmse(uni_action_b, uni_action)
    cache_live = shape_ok \
        and not torch.equal(uni_video_b, uni_video) \
        and not torch.equal(uni_action_b, uni_action) \
        and eager_cache_sens_video > REFERENCE_SENSITIVITY_FLOOR \
        and eager_cache_sens_action > REFERENCE_SENSITIVITY_FLOOR \
        and engine_cache_sens_video > 0.1 * eager_cache_sens_video \
        and engine_cache_sens_action > 0.1 * eager_cache_sens_action

    # Prove the video and action timestep inputs independently. Varying both at
    # once can pass when one input is dead.
    video_lo, video_hi = (100, 500), (900, 500)
    ref_video_lo, ref_action_video_lo = run_eager(video_lo)
    ref_video_hi, ref_action_video_hi = run_eager(video_hi)
    uni_video_lo, uni_action_video_lo = run_engine(denoise_engine, video_lo)
    uni_video_hi, uni_action_video_hi = run_engine(denoise_engine, video_hi)

    action_lo, action_hi = (500, 100), (500, 900)
    ref_video_action_lo, ref_action_lo = run_eager(action_lo)
    ref_video_action_hi, ref_action_hi = run_eager(action_hi)
    uni_video_action_lo, uni_action_lo = run_engine(denoise_engine, action_lo)
    uni_video_action_hi, uni_action_hi = run_engine(denoise_engine, action_hi)

    for label, pair, references, candidates in (
        ("video_timestep_low", video_lo,
         (ref_video_lo, ref_action_video_lo),
         (uni_video_lo, uni_action_video_lo)),
        ("video_timestep_high", video_hi,
         (ref_video_hi, ref_action_video_hi),
         (uni_video_hi, uni_action_video_hi)),
        ("action_timestep_low", action_lo,
         (ref_video_action_lo, ref_action_lo),
         (uni_video_action_lo, uni_action_lo)),
        ("action_timestep_high", action_hi,
         (ref_video_action_hi, ref_action_hi),
         (uni_video_action_hi, uni_action_hi)),
    ):
        record_accuracy(label, pair, references, candidates)

    canary_outputs = (
        ref_video_lo, ref_action_video_lo, ref_video_hi, ref_action_video_hi,
        uni_video_lo, uni_action_video_lo, uni_video_hi, uni_action_video_hi,
        ref_video_action_lo, ref_action_lo, ref_video_action_hi, ref_action_hi,
        uni_video_action_lo, uni_action_lo, uni_video_action_hi, uni_action_hi,
    )
    finite = finite and outputs_finite(canary_outputs)
    shape_ok = shape_ok and all(
        same_shape(candidate, reference)
        for candidate, reference in (
            (uni_video_lo, ref_video_lo),
            (uni_action_video_lo, ref_action_video_lo),
            (uni_video_hi, ref_video_hi),
            (uni_action_video_hi, ref_action_video_hi),
            (uni_video_action_lo, ref_video_action_lo),
            (uni_action_lo, ref_action_lo),
            (uni_video_action_hi, ref_video_action_hi),
            (uni_action_hi, ref_action_hi),
        )
    )
    eager_video_t_sens = checked_rel_rmse(ref_video_hi, ref_video_lo)
    engine_video_t_sens = checked_rel_rmse(uni_video_hi, uni_video_lo)
    video_t_live = (
        shape_ok
        and not torch.equal(uni_video_hi, uni_video_lo)
        and eager_video_t_sens > REFERENCE_SENSITIVITY_FLOOR
        and engine_video_t_sens > 0.1 * eager_video_t_sens
    )
    eager_action_t_sens = checked_rel_rmse(ref_action_hi, ref_action_lo)
    engine_action_t_sens = checked_rel_rmse(uni_action_hi, uni_action_lo)
    action_t_live = (
        shape_ok
        and not torch.equal(uni_action_hi, uni_action_lo)
        and eager_action_t_sens > REFERENCE_SENSITIVITY_FLOOR
        and engine_action_t_sens > 0.1 * eager_action_t_sens
    )

    result = {
        "mode": "denoise", "kv_len": kv_len, "seed": seed,
        "runtime_timestep_metrics": runtime_metrics,
        "accuracy_metrics": accuracy_metrics,
        "video_vs_eager_relrmse": max(
            row["video_vs_eager_relrmse"] for row in accuracy_metrics),
        "action_vs_eager_relrmse": max(
            row["action_vs_eager_relrmse"] for row in accuracy_metrics),
        "eager_cache_sens_video": eager_cache_sens_video,
        "eager_cache_sens_action": eager_cache_sens_action,
        "engine_cache_sens_video": engine_cache_sens_video,
        "engine_cache_sens_action": engine_cache_sens_action,
        "cache_live": bool(cache_live),
        "eager_video_t_sens": eager_video_t_sens,
        "engine_video_t_sens": engine_video_t_sens,
        "eager_action_t_sens": eager_action_t_sens,
        "engine_action_t_sens": engine_action_t_sens,
        "video_t_live": bool(video_t_live),
        "action_t_live": bool(action_t_live),
        "t_live": bool(video_t_live and action_t_live),
        "shape_ok": bool(shape_ok),
        "all_finite": bool(finite),
    }
    if production_engine is not None:
        for key in (
            "video_vs_production_relrmse", "action_vs_production_relrmse",
            "production_video_vs_eager_relrmse",
            "production_action_vs_eager_relrmse",
        ):
            result[key] = max(row[key] for row in accuracy_metrics)
    return result


def evaluate_results(
    results,
    *,
    max_refill_kv_relrmse=DEFAULT_MAX_REFILL_KV_RELRMSE,
    max_refill_layer_kv_relrmse=DEFAULT_MAX_REFILL_LAYER_KV_RELRMSE,
    max_denoise_production_relrmse=DEFAULT_MAX_DENOISE_PRODUCTION_RELRMSE,
    max_denoise_eager_relrmse=DEFAULT_MAX_DENOISE_EAGER_RELRMSE,
    max_video_excess_vs_production=DEFAULT_MAX_VIDEO_EXCESS_VS_PRODUCTION,
    required_modes=("refill",),
    required_cases=(),
    required_timestep_pairs=(),
    require_production_reference=False,
):
    """Evaluate all numerical and liveness checks and explain every failure.

    Production-relative denoise error is preferred when present. The eager
    limit is a fallback for direct invocations without a production TRT
    reference; release jobs supply that engine and use the tighter 0.10 limit.
    """
    thresholds = {
        "max_refill_kv_relrmse": float(max_refill_kv_relrmse),
        "max_refill_layer_kv_relrmse": float(max_refill_layer_kv_relrmse),
        "max_denoise_production_relrmse": float(max_denoise_production_relrmse),
        "max_denoise_eager_relrmse": float(max_denoise_eager_relrmse),
        "max_video_excess_vs_production": float(max_video_excess_vs_production),
    }
    if any(not math.isfinite(value) or value < 0 for value in thresholds.values()):
        raise ValueError(f"thresholds must be finite and non-negative: {thresholds}")

    required_modes = tuple(required_modes)
    required_cases = set(required_cases)
    required_timestep_pairs = tuple(
        tuple(int(value) for value in pair) for pair in required_timestep_pairs
    )
    failures = []
    evaluated_modes = {result.get("mode") for result in results}
    missing_modes = sorted(set(required_modes) - evaluated_modes)
    case_counts = Counter(
        (result.get("mode"), result.get("kv_len"), result.get("seed"))
        for result in results
        if "kv_len" in result and "seed" in result
    )
    missing_cases = sorted(required_cases - set(case_counts))
    duplicate_cases = sorted(
        case for case in required_cases if case_counts.get(case, 0) != 1
        and case not in missing_cases
    )

    refill_results = [result for result in results if result.get("mode") == "refill"]
    denoise_results = [result for result in results if result.get("mode") == "denoise"]
    register_results = [
        result for result in results if result.get("mode") == "register_live"]

    timestep_coverage_failures = []
    if required_timestep_pairs:
        required_pair_counts = Counter(required_timestep_pairs)
        if not denoise_results:
            timestep_coverage_failures.append(
                "deployed timestep pairs were required but no denoise results exist"
            )
        for result in denoise_results:
            rows = result.get("runtime_timestep_metrics", ())
            observed = Counter(
                (row.get("video_timestep"), row.get("action_timestep"))
                for row in rows if isinstance(row, dict)
            )
            if observed != required_pair_counts:
                timestep_coverage_failures.append(
                    f"denoise kv={result.get('kv_len')} seed={result.get('seed')} "
                    f"timestep pairs={dict(observed)} expected={dict(required_pair_counts)}"
                )

    def canary_check(mode, mode_results, field):
        if not mode_results:
            return mode not in required_modes
        return all(bool(result.get(field, False)) for result in mode_results)

    production_keys = {
        "video_vs_production_relrmse", "action_vs_production_relrmse",
        "production_video_vs_eager_relrmse",
        "production_action_vs_eager_relrmse",
    }
    register_production_keys = {
        "register_action_vs_production_relrmse",
        "register_production_action_vs_eager_relrmse",
    }
    checks = {
        "mode_coverage": not missing_modes,
        "case_coverage": not missing_cases and not duplicate_cases,
        "all_finite": bool(results) and all(
            bool(result.get("all_finite", False)) for result in results),
        "shape_ok": bool(results) and all(
            bool(result.get("shape_ok", False)) for result in results),
        "obs_live": canary_check("refill", refill_results, "obs_live"),
        "obs_sensitivity": canary_check(
            "refill", refill_results, "obs_live_sensitivity_ok"),
        "cache_live": canary_check("denoise", denoise_results, "cache_live"),
        "video_t_live": canary_check(
            "denoise", denoise_results, "video_t_live"),
        "action_t_live": canary_check(
            "denoise", denoise_results, "action_t_live"),
        "timestep_coverage": not timestep_coverage_failures,
        "action_register_live": canary_check(
            "register_live", register_results, "action_register_live"),
        "state_register_live": canary_check(
            "register_live", register_results, "state_register_live"),
        "register_live": canary_check(
            "register_live", register_results, "register_live"),
        "production_reference": (
            not require_production_reference
            or (bool(denoise_results) and all(
                production_keys <= set(result) for result in denoise_results)
                and all(
                    register_production_keys <= set(result)
                    for result in register_results
                ))
        ),
        "refill_accuracy": True,
        "denoise_accuracy": True,
        "register_accuracy": True,
    }
    if missing_modes:
        failures.append(f"required modes were not evaluated: {missing_modes}")
    if missing_cases:
        failures.append(f"required cases were not evaluated: {missing_cases}")
    if duplicate_cases:
        failures.append(f"required cases were evaluated more than once: {duplicate_cases}")
    failures.extend(timestep_coverage_failures)
    for name in (
        "all_finite", "shape_ok", "obs_live", "obs_sensitivity",
        "cache_live", "video_t_live", "action_t_live", "timestep_coverage",
        "action_register_live", "state_register_live", "register_live",
        "production_reference",
    ):
        if not checks[name]:
            failures.append(name)

    if not refill_results:
        checks["refill_accuracy"] = False
        failures.append("no refill cases were evaluated")

    for result in refill_results:
        mean_value = float(result.get("kv_relrmse_mean", math.nan))
        mean_limit = thresholds["max_refill_kv_relrmse"]
        max_value = float(result.get("kv_relrmse_max", math.nan))
        max_limit = thresholds["max_refill_layer_kv_relrmse"]
        if not math.isfinite(mean_value) or mean_value > mean_limit:
            checks["refill_accuracy"] = False
            failures.append(
                f"refill kv={result.get('kv_len')} seed={result.get('seed')} "
                f"mean KV relRMSE={mean_value!r} > {mean_limit}"
            )
        if not math.isfinite(max_value) or max_value > max_limit:
            checks["refill_accuracy"] = False
            failures.append(
                f"refill kv={result.get('kv_len')} seed={result.get('seed')} "
                f"worst-layer KV relRMSE={max_value!r} > {max_limit}"
            )

    def gate_denoise_values(result, reference, limit, values):
        for output, value in values.items():
            if not math.isfinite(value) or value > limit:
                checks["denoise_accuracy"] = False
                failures.append(
                    f"denoise kv={result.get('kv_len')} seed={result.get('seed')} "
                    f"{output} vs-{reference} relRMSE={value!r} > {limit}"
                )

    for result in denoise_results:
        eager_limit = thresholds["max_denoise_eager_relrmse"]
        gate_denoise_values(result, "eager", eager_limit, {
            "video": float(result.get("video_vs_eager_relrmse", math.nan)),
            "action": float(result.get("action_vs_eager_relrmse", math.nan)),
        })

        has_production = production_keys <= set(result)
        if has_production:
            production_limit = thresholds["max_denoise_production_relrmse"]
            gate_denoise_values(result, "production", production_limit, {
                "action": float(result["action_vs_production_relrmse"]),
            })
            # Video is gated RELATIVELY: candidate-vs-production video relRMSE
            # compares two independent quantizations and is recorded as a
            # diagnostic only (see DEFAULT_MAX_VIDEO_EXCESS_VS_PRODUCTION).
            # The hard check is that the candidate sits no farther from bf16
            # eager than the production engine does, within the margin.
            video_excess_limit = thresholds["max_video_excess_vs_production"]
            video_excess = (
                float(result.get("video_vs_eager_relrmse", math.nan))
                - float(result["production_video_vs_eager_relrmse"])
            )
            if not math.isfinite(video_excess) or video_excess > video_excess_limit:
                checks["denoise_accuracy"] = False
                failures.append(
                    f"denoise kv={result.get('kv_len')} seed={result.get('seed')} "
                    f"video eager-distance excess vs production="
                    f"{video_excess!r} > {video_excess_limit}"
                )
            # A candidate matching a broken production reference must not pass.
            gate_denoise_values(result, "eager (production reference)", eager_limit, {
                "production video": float(result["production_video_vs_eager_relrmse"]),
                "production action": float(result["production_action_vs_eager_relrmse"]),
            })

    for result in register_results:
        eager_limit = thresholds["max_denoise_eager_relrmse"]
        eager_value = float(
            result.get("register_action_vs_eager_relrmse", math.nan))
        if not math.isfinite(eager_value) or eager_value > eager_limit:
            checks["register_accuracy"] = False
            failures.append(
                f"register kv={result.get('kv_len')} seed={result.get('seed')} "
                f"action vs-eager relRMSE={eager_value!r} > {eager_limit}"
            )
        if register_production_keys <= set(result):
            production_limit = thresholds["max_denoise_production_relrmse"]
            candidate_value = float(
                result["register_action_vs_production_relrmse"])
            production_value = float(
                result["register_production_action_vs_eager_relrmse"])
            if (not math.isfinite(candidate_value)
                    or candidate_value > production_limit):
                checks["register_accuracy"] = False
                failures.append(
                    f"register kv={result.get('kv_len')} seed={result.get('seed')} "
                    f"action vs-production relRMSE={candidate_value!r} > "
                    f"{production_limit}"
                )
            if not math.isfinite(production_value) or production_value > eager_limit:
                checks["register_accuracy"] = False
                failures.append(
                    f"register kv={result.get('kv_len')} seed={result.get('seed')} "
                    "production action vs-eager relRMSE="
                    f"{production_value!r} > {eager_limit}"
                )

    return {
        "verdict": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "thresholds": thresholds,
        "failures": failures,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=DEFAULT_CKPT)
    ap.add_argument("--engine-path", required=True)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--refill-v5", action="store_true",
        help="engine is the v5 refill-only graph (dual arm): run refill "
             "cases + canaries only",
    )
    mode.add_argument(
        "--unified-v6", action="store_true",
        help="engine is the v6 dynamic-register graph: refill runs at "
             "register length 0 (exact semantics); adds the register-live canary",
    )
    ap.add_argument("--production-engine", default=None,
                    help="production denoise engine for engine-to-engine comparison")
    ap.add_argument("--require-production-reference", action="store_true",
                    help="hard-fail every denoise case unless all production-reference "
                         "metrics are present (release jobs should set this)")
    ap.add_argument(
        "--refill-kv-lens", type=int, nargs="+",
        default=list(REFILL_RUNTIME_KV_LENS),
        help="must cover every reachable refill input prefix: %(default)s",
    )
    ap.add_argument(
        "--denoise-kv-lens", type=int, nargs="+",
        default=list(DENOISE_RUNTIME_KV_LENS),
        help="must cover every denoise input prefix: %(default)s",
    )
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS),
                    help="at least three distinct deterministic seeds")
    ap.add_argument("--max-refill-kv-relrmse", type=float,
                    default=DEFAULT_MAX_REFILL_KV_RELRMSE)
    ap.add_argument("--max-refill-layer-kv-relrmse", type=float,
                    default=DEFAULT_MAX_REFILL_LAYER_KV_RELRMSE)
    ap.add_argument("--max-denoise-production-relrmse", type=float,
                    default=DEFAULT_MAX_DENOISE_PRODUCTION_RELRMSE)
    ap.add_argument("--max-denoise-eager-relrmse", type=float,
                    default=DEFAULT_MAX_DENOISE_EAGER_RELRMSE)
    ap.add_argument("--max-video-excess-vs-production", type=float,
                    default=DEFAULT_MAX_VIDEO_EXCESS_VS_PRODUCTION,
                    help="max allowed candidate video eager-distance excess over "
                         "the production engine's eager-distance (relative gate)")
    # (--skip-seed-case removed: seed_case was never wired in — seed refills are
    # eager in every served mode, so there is nothing to gate.)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    missing_refill_kv_lens = sorted(
        set(REFILL_RUNTIME_KV_LENS) - set(args.refill_kv_lens))
    if missing_refill_kv_lens:
        ap.error(
            "acceptance coverage is missing reachable refill KV lengths "
            f"{missing_refill_kv_lens}"
        )
    missing_denoise_kv_lens = sorted(
        set(DENOISE_RUNTIME_KV_LENS) - set(args.denoise_kv_lens))
    if not args.refill_v5 and missing_denoise_kv_lens:
        ap.error(
            "acceptance coverage is missing denoise KV lengths "
            f"{missing_denoise_kv_lens}"
        )
    if len(set(args.seeds)) < len(DEFAULT_SEEDS):
        ap.error(f"acceptance coverage requires at least {len(DEFAULT_SEEDS)} distinct seeds")
    if args.require_production_reference and not args.production_engine:
        ap.error("--require-production-reference requires --production-engine")
    if os.getenv("ENABLE_TENSORRT", "").lower() != "true":
        ap.error("export ENABLE_TENSORRT=true before running")
    if torch is None:
        ap.error("torch is required to run model cases")

    from groot.vla.data.schema import EmbodimentTag
    from groot.vla.model.n1_5.sim_policy import GrootSimPolicy

    for k in ("LOAD_TRT_ENGINE", "LOAD_REFILL_TRT_ENGINE", "LOAD_REFILL_NVFP4_ENGINE",
              "DZ_UNIFIED_ENGINE", "DZ_DUAL_REFILL_ENGINE", "DZ_UNIFIED_V6_ENGINE"):
        os.environ.pop(k, None)

    dist.init_process_group("nccl")
    torch.cuda.set_device(dist.get_rank())
    mesh = init_device_mesh("cuda", (dist.get_world_size(),), mesh_dim_names=("ip",))
    policy = GrootSimPolicy(
        embodiment_tag=EmbodimentTag("oxe_droid"), model_path=args.model_path,
        device="cuda", device_mesh=mesh,
    )
    action_head = policy.trained_model.action_head
    dit = action_head.model
    dit.eval()
    device = next(dit.parameters()).device
    dtype = next(dit.parameters()).dtype

    if args.refill_v5:
        from unified_wrappers import WanTrtRefillV5
        denoise_engine = None
        refill_engine = WanTrtRefillV5(
            args.engine_path, dit=dit,
            concat_first_frame=getattr(dit, "concat_first_frame_latent", True))
    elif args.unified_v6:
        from unified_wrappers import load_unified_v6_pair
        denoise_engine, refill_engine = load_unified_v6_pair(
            args.engine_path, dit=dit,
            concat_first_frame=getattr(dit, "concat_first_frame_latent", True))
    else:
        from unified_wrappers import load_unified_pair
        denoise_engine, refill_engine = load_unified_pair(
            args.engine_path, dit=dit,
            concat_first_frame=getattr(dit, "concat_first_frame_latent", True))
    production_engine = None
    if args.production_engine:
        from groot.control.tensorrt_utils import load_tensorrt_engine
        production_engine = load_tensorrt_engine(args.production_engine, model_type="ar_14B_droid")
        print(f"[golden] production engine loaded: {args.production_engine}", flush=True)

    timestep_pairs = (
        () if args.refill_v5 else deployed_timestep_pairs(action_head, device)
    )
    if timestep_pairs:
        print(f"[golden] deployed DiT timestep pairs: {timestep_pairs}", flush=True)

    results = []
    for kv_len in args.refill_kv_lens:
        for seed in args.seeds:
            r = refill_case(dit, refill_engine, kv_len, device, dtype, seed)
            results.append(r)
            print(f"[golden] refill  kv={kv_len:5d} seed={seed}  "
                  f"KV relRMSE mean={r['kv_relrmse_mean']:.4f} max={r['kv_relrmse_max']:.4f} "
                  f"(layer {r['kv_relrmse_worst_layer']})  finite={r['all_finite']} "
                  f"obs_live={r['obs_live']}", flush=True)
    # v2 engine: seed refill is eager by design — no seed-pad case.
    for kv_len in ([] if args.refill_v5 else args.denoise_kv_lens):
        for seed in args.seeds:
            r = denoise_case(
                dit, denoise_engine, production_engine, kv_len, device, dtype,
                seed, timestep_pairs,
            )
            results.append(r)
            extra = (
                f"  t_live={r.get('video_t_live')}/{r.get('action_t_live')} "
                f"t_sens={r.get('engine_video_t_sens', 0):.3f}/"
                f"{r.get('eager_video_t_sens', 0):.3f},"
                f"{r.get('engine_action_t_sens', 0):.3f}/"
                f"{r.get('eager_action_t_sens', 0):.3f} "
                f"cache_live={r.get('cache_live')}"
            )
            if "video_vs_production_relrmse" in r:
                extra = (f"  vs-prod: video={r['video_vs_production_relrmse']:.4f} "
                         f"action={r['action_vs_production_relrmse']:.4f}")
            print(f"[golden] denoise kv={kv_len:5d} seed={seed}  "
                  f"vs-eager: video={r['video_vs_eager_relrmse']:.4f} "
                  f"action={r['action_vs_eager_relrmse']:.4f}  "
                  f"finite={r['all_finite']}{extra}", flush=True)

    register_kv_lens = [k for k in args.denoise_kv_lens if k >= 2640][:1]
    if args.unified_v6:
        for kv_len in register_kv_lens:
            for seed in args.seeds:
                r = register_live_case(
                    dit, denoise_engine, production_engine, kv_len, device,
                    dtype, seed,
                )
                results.append(r)
                print(f"[golden] register kv={kv_len:5d} seed={seed}  "
                      f"action sens engine={r['engine_action_sens']:.3f} "
                      f"eager={r['eager_action_sens']:.3f}  "
                      f"register_live={r['register_live']}", flush=True)

    required_cases = {
        ("refill", kv_len, seed)
        for kv_len in args.refill_kv_lens for seed in args.seeds
    }
    if not args.refill_v5:
        required_cases.update(
            ("denoise", kv_len, seed)
            for kv_len in args.denoise_kv_lens for seed in args.seeds
        )
    if args.unified_v6:
        required_cases.update(
            ("register_live", kv_len, seed)
            for kv_len in register_kv_lens for seed in args.seeds
        )

    evaluation = evaluate_results(
        results,
        max_refill_kv_relrmse=args.max_refill_kv_relrmse,
        max_refill_layer_kv_relrmse=args.max_refill_layer_kv_relrmse,
        max_denoise_production_relrmse=args.max_denoise_production_relrmse,
        max_denoise_eager_relrmse=args.max_denoise_eager_relrmse,
        max_video_excess_vs_production=args.max_video_excess_vs_production,
        required_modes=(
            ("refill",)
            if args.refill_v5
            else (("refill", "denoise", "register_live")
                  if args.unified_v6 else ("refill", "denoise"))
        ),
        required_cases=required_cases,
        required_timestep_pairs=timestep_pairs,
        require_production_reference=args.require_production_reference,
    )
    verdict = evaluation["verdict"]
    checks = " ".join(
        f"{name}={passed}" for name, passed in evaluation["checks"].items())
    print(f"[golden] hard gates: {checks} -> {verdict}", flush=True)
    for failure in evaluation["failures"]:
        print(f"[golden] FAIL: {failure}", flush=True)

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump({
                "results": results,
                "coverage": {
                    "refill_kv_lens": args.refill_kv_lens,
                    "denoise_kv_lens": args.denoise_kv_lens,
                    "deployed_timestep_pairs": [list(pair) for pair in timestep_pairs],
                    "seeds": args.seeds,
                    "required_cases": [list(case) for case in sorted(required_cases)],
                },
                **evaluation,
            }, f, indent=1)
        print(f"[golden] wrote {args.out_json}", flush=True)
    if verdict != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
