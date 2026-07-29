#!/usr/bin/env python
"""Zero-touch serve launcher: unified NVFP4 engine (denoise + KV refill, one weight set).

runpy wrapper over the DreamZero repo's socket_test_optimized_AR.py. No repo file is
modified; all patches are applied per-rank at import/post_initialize time.

Env:
  DZ_UNIFIED_ENGINE       path to the unified .trt (required to arm the unified path)
  DZ_UNIFIED_SEED_MODE    how the 1-frame SEED / window-reset refill runs
                          (there is no TRT pad mode; resident eager may optionally
                           be captured with DZ_SEED_CUDA_GRAPH):
                            eager-resident bf16 DiT stays on GPU (default; VRAM-heavier,
                                           latency-safe)
                            eager-paged    bf16 DiT lives on CPU, paged in per reset
                                           (GB200 C2C makes this ~tens of ms)
  DZ_CACHE_PROMPT_EMBEDDINGS
                          cache T5 outputs by exact token IDs + attention mask
                          (default: true; independent of encoder offloading)
  DZ_PROMPT_CACHE_MAX_ENTRIES
                          maximum cached prompt outputs per rank (default: 8)
  DZ_PROMPT_CACHE_VERBOSE 'true' -> log every cache hit (misses always logged)
  DZ_COMPILE_VAE          'true' -> compile only VAE encode while preserving the
                          unified DiT/TRT configuration (default: false)
  DZ_WARM_VAE_COMPILE     'true' -> compile/warm the static T=9 and T=33 VAE
                          specializations before server readiness (default: true
                          when DZ_COMPILE_VAE=true, otherwise false)
  DZ_VAE_WARMUP_ITERS     calls per shape during prewarm (default: 3)
  DZ_VAE_T9_ENGINE        fixed native-BF16 T=9 VAE TensorRT engine; set together
                          with DZ_VAE_T33_ENGINE (exclusive with DZ_COMPILE_VAE)
  DZ_VAE_T33_ENGINE       fixed native-BF16 T=33 VAE TensorRT engine
  DZ_VAE_TRT_WARMUP_ITERS startup enqueues per static VAE engine (default: 3)
  DZ_VAE_TRT_PREFLIGHT_INPUTS
                          nonzero DROID composites checked against deployed eager
                          before installing dispatch (default: 3)
  DZ_VAE_TRT_PREFLIGHT_MAX_RELRMSE
                          per-input latent parity limit at startup (default: 1e-3)
  DZ_SEED_CUDA_GRAPH      'true' -> lazily capture/replay the resident BF16
                          one-frame DiT seed/refill path (default: false)
  DZ_SEED_CUDA_GRAPH_VERIFY
                          bit-compare the first replay against eager (default: false)
  DZ_SEED_CUDA_GRAPH_VERIFY_STATE
                          audit all 14B parameter storages on every replay;
                          constant-time sentinels are always checked (default: false)
  DZ_SEED_CUDA_GRAPH_WARMUP_ITERS
                          eager side-stream warmups before capture (default: 3)
  DZ_OFFLOAD_ENCODERS     'true' -> T5 CPU-resident and CLIP paged to GPU around
                          encode_image; prompt results remain cached on the GPU
  NUM_DIT_STEPS           denoise ladder (4 = frozen-contract ladder mask)

This launcher is the portable study harness for the unified serve path.
(mask-confirm, runpy pattern, encoder offload) + refill_v2.py (prefix-splice
write-back) + this port's unified_wrappers (new-slice KV contract).
"""
import contextlib
import gc
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import common  # noqa: F401  (DreamZero sys.path bootstrap)
from common import DZ_ROOT
from prompt_result_cache import PromptResultCache

import runpy  # noqa: E402

import torch  # noqa: E402
import groot.vla.model.dreamzero.action_head.wan_flow_matching_action_tf as _wfm  # noqa: E402

# Frozen-contract ladder-4 mask: 4 real DiT forwards at scheduler indices 0,1,4,9.
LADDER4 = [True, True, False, False, True, False, False, False, False, True,
           False, False, False, False, False, False]

SEED_MODE = os.getenv("DZ_UNIFIED_SEED_MODE", "eager-resident")
if SEED_MODE not in ("eager-resident", "eager-paged"):
    raise ValueError(
        f"{SEED_MODE!r}: unified engines serve steady 2-frame passes only; "
        "seed must be eager"
    )

PROMPT_CACHE_ENABLED = os.getenv(
    "DZ_CACHE_PROMPT_EMBEDDINGS", "true"
).lower() == "true"
PROMPT_CACHE_MAX_ENTRIES = int(os.getenv("DZ_PROMPT_CACHE_MAX_ENTRIES", "8"))
if PROMPT_CACHE_MAX_ENTRIES < 1:
    raise ValueError("DZ_PROMPT_CACHE_MAX_ENTRIES must be at least 1")
PROMPT_CACHE_VERBOSE = os.getenv("DZ_PROMPT_CACHE_VERBOSE", "false").lower() == "true"
VAE_COMPILE_ENABLED = os.getenv("DZ_COMPILE_VAE", "false").lower() == "true"
VAE_COMPILE_WARMUP = os.getenv(
    "DZ_WARM_VAE_COMPILE", "true" if VAE_COMPILE_ENABLED else "false"
).lower() == "true"
VAE_WARMUP_ITERS = int(os.getenv("DZ_VAE_WARMUP_ITERS", "3"))
if VAE_COMPILE_WARMUP and VAE_WARMUP_ITERS < 1:
    raise ValueError("DZ_VAE_WARMUP_ITERS must be at least 1")
if VAE_COMPILE_WARMUP and not VAE_COMPILE_ENABLED:
    raise ValueError("DZ_WARM_VAE_COMPILE=true requires DZ_COMPILE_VAE=true")

VAE_T9_ENGINE = os.getenv("DZ_VAE_T9_ENGINE") or None
VAE_T33_ENGINE = os.getenv("DZ_VAE_T33_ENGINE") or None
if bool(VAE_T9_ENGINE) != bool(VAE_T33_ENGINE):
    raise ValueError("set both DZ_VAE_T9_ENGINE and DZ_VAE_T33_ENGINE, or neither")
VAE_TRT_ENABLED = VAE_T9_ENGINE is not None
VAE_TRT_WARMUP_ITERS = int(os.getenv("DZ_VAE_TRT_WARMUP_ITERS", "3"))
if VAE_TRT_ENABLED and VAE_TRT_WARMUP_ITERS < 1:
    raise ValueError("DZ_VAE_TRT_WARMUP_ITERS must be at least 1")
VAE_TRT_PREFLIGHT_INPUTS = int(os.getenv("DZ_VAE_TRT_PREFLIGHT_INPUTS", "3"))
if VAE_TRT_ENABLED and VAE_TRT_PREFLIGHT_INPUTS < 1:
    raise ValueError("DZ_VAE_TRT_PREFLIGHT_INPUTS must be at least 1")
VAE_TRT_PREFLIGHT_MAX_RELRMSE = float(
    os.getenv("DZ_VAE_TRT_PREFLIGHT_MAX_RELRMSE", "1e-3")
)
if (
    VAE_TRT_ENABLED
    and (
        not math.isfinite(VAE_TRT_PREFLIGHT_MAX_RELRMSE)
        or VAE_TRT_PREFLIGHT_MAX_RELRMSE < 0
    )
):
    raise ValueError(
        "DZ_VAE_TRT_PREFLIGHT_MAX_RELRMSE must be finite and non-negative"
    )
if VAE_TRT_ENABLED and VAE_COMPILE_ENABLED:
    raise ValueError("DZ_COMPILE_VAE and the static VAE TensorRT engines are exclusive")
if VAE_TRT_ENABLED and os.getenv("ENABLE_TENSORRT", "false").lower() != "true":
    raise ValueError("static VAE TensorRT requires ENABLE_TENSORRT=true")

SEED_CUDA_GRAPH_ENABLED = os.getenv("DZ_SEED_CUDA_GRAPH", "false").lower() == "true"
SEED_CUDA_GRAPH_VERIFY = os.getenv(
    "DZ_SEED_CUDA_GRAPH_VERIFY", "false"
).lower() == "true"
SEED_CUDA_GRAPH_VERIFY_STATE = os.getenv(
    "DZ_SEED_CUDA_GRAPH_VERIFY_STATE", "false"
).lower() == "true"
SEED_CUDA_GRAPH_WARMUP_ITERS = int(
    os.getenv("DZ_SEED_CUDA_GRAPH_WARMUP_ITERS", "3")
)
if SEED_CUDA_GRAPH_ENABLED and SEED_CUDA_GRAPH_WARMUP_ITERS < 1:
    raise ValueError("DZ_SEED_CUDA_GRAPH_WARMUP_ITERS must be at least 1")
if SEED_CUDA_GRAPH_ENABLED and SEED_MODE != "eager-resident":
    raise ValueError("DZ_SEED_CUDA_GRAPH requires DZ_UNIFIED_SEED_MODE=eager-resident")
if (SEED_CUDA_GRAPH_ENABLED
        and os.getenv("COMPILE_DIT_BLOCKS", "false").lower() == "true"):
    raise ValueError("DZ_SEED_CUDA_GRAPH cannot capture nested compiled DiT blocks")
if SEED_CUDA_GRAPH_ENABLED and not (
    os.getenv("DZ_UNIFIED_ENGINE")
    or os.getenv("DZ_UNIFIED_V6_ENGINE")
    or os.getenv("DZ_DUAL_REFILL_ENGINE")
):
    raise ValueError("DZ_SEED_CUDA_GRAPH requires a unified or dual-refill engine")


def _stock_encoder_compile_enabled():
    """Mirror WANPolicyHead's stock all-encoder torch.compile guard."""

    tensorrt = os.getenv("ENABLE_TENSORRT", "false").lower() == "true"
    disabled = os.getenv("DISABLE_TORCH_COMPILE", "false").lower() == "true"
    return not tensorrt and not disabled


def _assert_static_vae_contract(self, backend):
    """Reject checkpoints/shapes outside the two deployed DROID specializations."""

    height = getattr(self.config, "target_video_height", None) or 352
    width = getattr(self.config, "target_video_width", None) or 640
    actual = {
        "tiled": bool(getattr(self, "tiled", False)),
        "height": int(height),
        "width": int(width),
        "num_frames": int(getattr(self, "num_frames", -1)),
        "num_frame_per_block": int(getattr(self, "num_frame_per_block", -1)),
        "z_dim": int(getattr(self.vae, "z_dim", -1)),
    }
    expected = {
        "tiled": False,
        "height": 352,
        "width": 640,
        "num_frames": 33,
        "num_frame_per_block": 2,
        "z_dim": 16,
    }
    if actual != expected:
        raise RuntimeError(
            f"{backend} supports only the static DROID T=9/T=33 VAE contract; "
            f"got {actual}, expected {expected}"
        )
    return height, width


def _warm_static_vae_shapes(self):
    """Materialize the two DROID VAE specializations outside measured requests."""

    height, width = _assert_static_vae_contract(self, "DZ_WARM_VAE_COMPILE")
    device = torch.device(self._device)
    print(f"[vae-compile] warming T=9,T=33 at {height}x{width} "
          f"({VAE_WARMUP_ITERS} calls/shape)", flush=True)
    # The outer serving policy uses inference_mode.  T=33 runs inside
    # encode_image's BF16 autocast, while steady T=9 runs without autocast.
    # Matching both states prevents Dynamo from compiling a second variant in
    # the first measured request.
    with torch.inference_mode():
        for frames in (9, 33):
            video = torch.zeros(
                1, 3, frames, height, width, device=device, dtype=torch.bfloat16
            )
            autocast = (
                torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
                if frames == 33 else contextlib.nullcontext()
            )
            with autocast:
                for _ in range(VAE_WARMUP_ITERS):
                    output = self.vae.encode(video, tiled=False)
            del output, video
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    print("[vae-compile] static T=9,T=33 warmup complete", flush=True)


def _make_vae_trt_preflight_video(frames, device, seed):
    """Build a deterministic post-transform DROID three-camera composite.

    DreamTransform places the wrist view across the top half (repeating pixels
    horizontally) and the two exterior views in the bottom quadrants.  The
    action head then maps uint8 to [-1, 1] before constructing the T=9 or T=33
    temporal contract.  A local CPU generator avoids perturbing serving RNG.
    """

    if frames not in (9, 33):
        raise ValueError(f"unsupported VAE preflight frame count: {frames}")
    source_frames = 4 if frames == 9 else 1
    generator = torch.Generator(device="cpu").manual_seed(seed)
    cameras = torch.randint(
        0,
        255,
        (3, source_frames, 3, 176, 320),
        generator=generator,
        dtype=torch.uint8,
    )
    composite = torch.zeros(
        (1, 3, source_frames, 352, 640), dtype=torch.uint8
    )
    exterior_left = cameras[0].permute(1, 0, 2, 3)
    exterior_right = cameras[1].permute(1, 0, 2, 3)
    wrist = cameras[2].permute(1, 0, 2, 3).repeat_interleave(2, dim=-1)
    composite[:, :, :, :176, :] = wrist.unsqueeze(0)
    composite[:, :, :, 176:, :320] = exterior_left.unsqueeze(0)
    composite[:, :, :, 176:, 320:] = exterior_right.unsqueeze(0)
    # Match lazy_joint_video_action's ordering: /255 in FP32, cast to the
    # policy dtype, then torchvision Normalize(mean=.5, std=.5) in BF16.
    source = composite.float().div_(255.0).to(
        device=device, dtype=torch.bfloat16
    )
    source = source.sub(0.5).div(0.5)
    if frames == 9:
        return torch.cat(
            (source[:, :, :1], source.repeat_interleave(2, dim=2)), dim=2
        ).contiguous()
    zeros = torch.zeros(
        (1, 3, 32, 352, 640), device=device, dtype=torch.bfloat16
    )
    return torch.cat((source, zeros), dim=2).contiguous()


def _preflight_static_vae_trt(self, runners):
    """Warm and numerically gate TRT before replacing ``self.vae.encode``."""

    from vae_trt import verify_live_vae_weight_identity

    device = torch.device(self._device)
    eager_encode = self.vae.encode
    weight_identity = verify_live_vae_weight_identity(
        torch, self.vae.model, tuple(runners)
    )
    worst = {9: 0.0, 33: 0.0}
    with torch.inference_mode():
        for runner in runners:
            warmup_video = _make_vae_trt_preflight_video(
                runner.frames, device, seed=2026071500 + runner.frames
            )
            runner.stage(warmup_video)
            for _ in range(VAE_TRT_WARMUP_ITERS):
                runner.enqueue()
            del warmup_video
        torch.cuda.synchronize(device)

        for input_index in range(VAE_TRT_PREFLIGHT_INPUTS):
            for runner in runners:
                video = _make_vae_trt_preflight_video(
                    runner.frames,
                    device,
                    seed=2026071600 + 100 * input_index + runner.frames,
                )
                precision = (
                    torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
                    if runner.frames == 33
                    else contextlib.nullcontext()
                )
                with precision:
                    reference = eager_encode(video, tiled=False)
                actual = runner(video).clone()
                torch.cuda.synchronize(device)
                if not bool(torch.isfinite(reference).all()):
                    raise RuntimeError(
                        f"deployed eager VAE T={runner.frames} preflight is non-finite"
                    )
                if not bool(torch.isfinite(actual).all()):
                    raise RuntimeError(
                        f"static VAE TensorRT T={runner.frames} preflight produced NaN/Inf"
                    )
                ref_fp32 = reference.float()
                relrmse = float(
                    (
                        torch.linalg.vector_norm(actual.float() - ref_fp32)
                        / torch.clamp(
                            torch.linalg.vector_norm(ref_fp32), min=1e-12
                        )
                    ).item()
                )
                worst[runner.frames] = max(worst[runner.frames], relrmse)
                if relrmse > VAE_TRT_PREFLIGHT_MAX_RELRMSE:
                    raise RuntimeError(
                        f"static VAE TensorRT T={runner.frames} preflight relRMSE "
                        f"{relrmse:.6g} exceeds "
                        f"{VAE_TRT_PREFLIGHT_MAX_RELRMSE:.6g}"
                    )
                del video, reference, actual, ref_fp32
    return worst, weight_identity


# ── post_initialize wrap: mask-confirm + unified engine pair ─────────────────────
_orig_post_initialize = _wfm.WANPolicyHead.post_initialize


def _dz_post_initialize(self, *args, **kwargs):
    out = _orig_post_initialize(self, *args, **kwargs)

    if VAE_TRT_ENABLED:
        _assert_static_vae_contract(self, "static VAE TensorRT")
        from vae_trt import StaticVaeEncodeDispatch, load_static_vae_pair

        t9_runner, t33_runner = load_static_vae_pair(
            VAE_T9_ENGINE, VAE_T33_ENGINE, device=self._device,
        )
        self._dz_vae_trt_runners = (t9_runner, t33_runner)
        preflight_relrmse, weight_identity = _preflight_static_vae_trt(
            self, self._dz_vae_trt_runners
        )
        self._dz_vae_trt_dispatch = StaticVaeEncodeDispatch(t9_runner, t33_runner)
        self.vae.encode = self._dz_vae_trt_dispatch
        # post_initialize already placed the eager VAE correctly.  Suppress the
        # lazy mover because the installed callable owns non-Module TRT state.
        self._vae_device_ready = True
        self._dz_vae_compile_enabled = False
        print("[vae-trt] static native-BF16 T=9/T=33 engines installed "
              "and preflighted "
              f"({VAE_TRT_WARMUP_ITERS} warmup enqueues/shape, "
              f"{VAE_TRT_PREFLIGHT_INPUTS} nonzero eager-parity inputs/shape, "
              "exact live post-BF16 checkpoint identity "
              f"{weight_identity['live_post_bfloat16_vae_tensor_sha256'][:12]}..., "
              f"worst relRMSE T9={preflight_relrmse[9]:.3e} "
              f"T33={preflight_relrmse[33]:.3e}; untiled DROID contract, "
              "persistent contexts/buffers)", flush=True)
    elif VAE_COMPILE_ENABLED:
        if _stock_encoder_compile_enabled():
            raise RuntimeError(
                "isolated DZ_COMPILE_VAE requires ENABLE_TENSORRT=true or "
                "DISABLE_TORCH_COMPILE=true; stock mode compiles all encoders"
            )
        else:
            self.vae.model.encode = torch.compile(
                mode="reduce-overhead", fullgraph=True, dynamic=False,
            )(self.vae.model.encode)
            print("[vae-compile] isolated VAE encode compile enabled "
                  "(fullgraph=True, dynamic=False)", flush=True)
        self._dz_vae_compile_enabled = True
        if VAE_COMPILE_WARMUP:
            _warm_static_vae_shapes(self)
    else:
        self._dz_vae_compile_enabled = _stock_encoder_compile_enabled()

    mask = list(getattr(self, "dit_step_mask", []))
    mask_str = "".join("T" if m else "F" for m in mask)
    ladder4 = mask == LADDER4
    print(f"[mask-confirm] dit_step_mask={mask_str} real_forwards={sum(bool(m) for m in mask)} "
          f"NUM_DIT_STEPS={os.getenv('NUM_DIT_STEPS')} ladder4_exact={ladder4}", flush=True)
    if os.getenv("NUM_DIT_STEPS") == "4" and not ladder4:
        raise RuntimeError("[mask-confirm] FATAL: NUM_DIT_STEPS=4 but mask != ladder-4")

    dual_refill = os.getenv("DZ_DUAL_REFILL_ENGINE")
    if dual_refill:
        # DUAL arm: stock post_initialize already loaded the production denoise
        # engine via LOAD_TRT_ENGINE (self.trt_engine); we add the dedicated
        # dataset-calibrated v5 refill engine.
        import copy
        from unified_wrappers import WanTrtRefillV5
        if getattr(self, "trt_engine", None) is None:
            raise RuntimeError(
                "dual mode requires LOAD_TRT_ENGINE (production denoise engine)"
            )
        pe = copy.deepcopy(self.model.patch_embedding).to(device=self._device)
        ccf = getattr(self.model, "concat_first_frame_latent", True)
        self.refill_trt_engine = WanTrtRefillV5(
            dual_refill, dit=self.model, patch_embedding=pe, concat_first_frame=ccf)
        self._dz_seed_mode = SEED_MODE
        print(f"[dual] production denoise + v5 refill engines loaded; seed mode: {SEED_MODE}",
              flush=True)

    uni = os.getenv("DZ_UNIFIED_ENGINE")
    v6 = os.getenv("DZ_UNIFIED_V6_ENGINE")
    if uni and v6:
        raise RuntimeError(
            "set only one of DZ_UNIFIED_ENGINE / DZ_UNIFIED_V6_ENGINE"
        )
    if uni or v6:
        import copy
        print(f"[unified] loading ONE engine for denoise+refill: {uni or v6}"
              f"{' (v6 dynamic-register, exact refill semantics)' if v6 else ''}", flush=True)
        # The surgery-live engine takes x_tokens computed in torch: keep a GPU copy
        # of patch_embedding (0.74M params) that survives DiT offload.
        pe = copy.deepcopy(self.model.patch_embedding).to(device=self._device)
        ccf = getattr(self.model, "concat_first_frame_latent", True)
        if v6:
            from unified_wrappers import load_unified_v6_pair
            self.trt_engine, self.refill_trt_engine = load_unified_v6_pair(
                v6, dit=self.model, patch_embedding=pe, concat_first_frame=ccf)
        else:
            from unified_wrappers import load_unified_pair
            self.trt_engine, self.refill_trt_engine = load_unified_pair(
                uni, dit=self.model, patch_embedding=pe, concat_first_frame=ccf)
        self._dz_seed_mode = SEED_MODE
        print(f"[unified] seed mode: {SEED_MODE}", flush=True)
        if SEED_MODE == "eager-paged":
            self.model.to(device="cpu")
            gc.collect()
            torch.cuda.empty_cache()
            print("[unified] bf16 DiT moved to CPU", flush=True)
        alloc = torch.cuda.memory_allocated() / (1 << 30)
        print(f"[unified] post-init torch-allocated VRAM: {alloc:.2f} GiB "
              f"(engine buffers are TRT-side, see nvidia-smi)", flush=True)

    if SEED_CUDA_GRAPH_ENABLED:
        from seed_cuda_graph import SeedCudaGraphRunner

        self._dz_seed_cuda_graph = SeedCudaGraphRunner(
            self.model,
            seed_mode=SEED_MODE,
            warmup_iters=SEED_CUDA_GRAPH_WARMUP_ITERS,
            verify_first_call=SEED_CUDA_GRAPH_VERIFY,
            verify_model_state=SEED_CUDA_GRAPH_VERIFY_STATE,
        )
        print("[seed-cudagraph] armed for lazy one-frame capture "
              f"(warmup={SEED_CUDA_GRAPH_WARMUP_ITERS}, "
              f"verify_first={SEED_CUDA_GRAPH_VERIFY}, "
              f"verify_state={SEED_CUDA_GRAPH_VERIFY_STATE})", flush=True)
    else:
        self._dz_seed_cuda_graph = None

    offload = os.getenv("DZ_OFFLOAD_ENCODERS", "false").lower() == "true"
    self._offload_encoders = offload
    self._dz_prompt_result_cache = (
        PromptResultCache(PROMPT_CACHE_MAX_ENTRIES) if PROMPT_CACHE_ENABLED else None
    )
    self._dz_prompt_cache_verbose = PROMPT_CACHE_VERBOSE
    if PROMPT_CACHE_ENABLED:
        print("[prompt-cache] enabled "
              f"(max_entries={PROMPT_CACHE_MAX_ENTRIES}, key=input_ids+attention_mask)",
              flush=True)
    else:
        print("[prompt-cache] disabled", flush=True)
    if offload:
        self.text_encoder.to(device="cpu")
        self.image_encoder.to(device="cpu")
        gc.collect()
        torch.cuda.empty_cache()
        print("[unified] encoders offloaded (T5 CPU + prompt cache; CLIP paged)", flush=True)
    return out


_wfm.WANPolicyHead.post_initialize = _dz_post_initialize


# ── prompt-result cache + optional encoder offload ───────────────────────────────────
def _to_device(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(o, device) for o in obj)
    return obj


_orig_encode_prompt = _wfm.WANPolicyHead.encode_prompt


def _dz_encode_prompt(self, input_ids, attention_mask):
    def compute():
        enc_device = next(self.text_encoder.parameters()).device
        emb = _orig_encode_prompt(self, _to_device(input_ids, enc_device),
                                  _to_device(attention_mask, enc_device))
        emb = _to_device(emb, self._device)
        if getattr(self, "_offload_encoders", False):
            torch.cuda.empty_cache()
        return emb

    cache = getattr(self, "_dz_prompt_result_cache", None)
    if cache is None:
        return compute()

    emb, hit = cache.get_or_compute(input_ids, attention_mask, compute)
    if not hit:
        print(f"[prompt-cache] miss encoded (entries={len(cache)}, "
              f"evictions={cache.evictions})", flush=True)
    elif getattr(self, "_dz_prompt_cache_verbose", False):
        print(f"[prompt-cache] hit (entries={len(cache)}, hits={cache.hits})", flush=True)
    return emb


_wfm.WANPolicyHead.encode_prompt = _dz_encode_prompt

_orig_encode_image = _wfm.WANPolicyHead.encode_image


def _dz_encode_image(self, *args, **kwargs):
    if not getattr(self, "_offload_encoders", False):
        return _orig_encode_image(self, *args, **kwargs)
    self.image_encoder.to(device=self._device)
    try:
        return _orig_encode_image(self, *args, **kwargs)
    finally:
        self.image_encoder.to(device="cpu")
        torch.cuda.empty_cache()


_wfm.WANPolicyHead.encode_image = _dz_encode_image


# ── _run_diffusion_steps: unified refill branch + prefix-splice write-back ───────
if (os.getenv("DZ_UNIFIED_ENGINE") or os.getenv("DZ_DUAL_REFILL_ENGINE")
        or os.getenv("DZ_UNIFIED_V6_ENGINE")):

    def _eager_refill(self, noisy_input, timestep, prompt_emb, seq_len, y, clip_feature,
                      kv_cache, crossattn_cache, kv_cache_metadata):
        """SEED / window-reset refill on the bf16 DiT (paged if configured)."""
        paged = getattr(self, "_dz_seed_mode", "eager-resident") == "eager-paged"
        if paged:
            self.model.to(device=self._device)
        try:
            seed_graph = getattr(self, "_dz_seed_cuda_graph", None)
            if seed_graph is not None:
                obs_noise_pred, updated_kv_caches = seed_graph.run(
                    noisy_input, timestep, prompt_emb, seq_len, y, clip_feature,
                    kv_cache, crossattn_cache,
                    current_start_frame=kv_cache_metadata["start_frame"],
                )
                # The graph runner already returns independent clones.  Cloning
                # these ~720 MiB of seed KV a second time would erase the win.
                for block_index, updated_kv_cache in enumerate(updated_kv_caches):
                    kv_cache[block_index] = updated_kv_cache
            else:
                obs_noise_pred, _, updated_kv_caches = self.model(
                    noisy_input, timestep, action=None, timestep_action=None, state=None,
                    embodiment_id=None, context=prompt_emb, seq_len=seq_len, y=y,
                    clip_feature=clip_feature, kv_cache=kv_cache,
                    crossattn_cache=crossattn_cache,
                    current_start_frame=kv_cache_metadata["start_frame"],
                )
                for block_index, updated_kv_cache in enumerate(updated_kv_caches):
                    kv_cache[block_index] = updated_kv_cache.clone()
        finally:
            if paged:
                self.model.to(device="cpu")
                torch.cuda.empty_cache()
        return obs_noise_pred

    def _dz_run_diffusion_steps(
        self, noisy_input, timestep, action, timestep_action, state, embodiment_id,
        context, seq_len, y, clip_feature, kv_caches, crossattn_caches, kv_cache_metadata,
    ):
        predictions = []
        for index, prompt_emb in enumerate(context):
            kv_cache = kv_caches[index]
            crossattn_cache = crossattn_caches[index]

            if kv_cache_metadata["update_kv_cache"]:
                is_seed = noisy_input.shape[2] == 1
                if is_seed:
                    obs_noise_pred = _eager_refill(
                        self, noisy_input, timestep, prompt_emb, seq_len, y,
                        clip_feature, kv_cache, crossattn_cache, kv_cache_metadata)
                else:
                    # ── unified-engine refill: zeroed registers, new-slice splice ──
                    prefix_len = kv_cache[0].shape[2] if torch.is_tensor(kv_cache[0]) else 0
                    video_pred, new_kv_slices = self.refill_trt_engine(
                        x=noisy_input, timestep=timestep, context=prompt_emb,
                        kv_cache=kv_cache, y=y, clip_feature=clip_feature,
                    )
                    max_attn = self.model.blocks[0].self_attn.max_attention_size
                    for block_index, new_slice in enumerate(new_kv_slices):
                        prev = kv_cache[block_index]
                        if (not torch.is_tensor(prev)) or prev.shape[2] == 0:
                            merged = new_slice
                        else:
                            # prefix-splice: persisted bf16 prefix stays bit-exact.
                            merged = torch.cat([prev, new_slice], dim=2)
                        kv_cache[block_index] = merged[:, :, -max_attn:].clone()
                    obs_noise_pred = video_pred
                action_noise_pred = None

            elif self.trt_engine is not None:
                obs_noise_pred, action_noise_pred = self.trt_engine(
                    noisy_input, timestep, action=action, timestep_action=timestep_action,
                    state=state, context=prompt_emb, y=y, clip_feature=clip_feature,
                    kv_cache=kv_cache,
                )

            else:
                obs_noise_pred, action_noise_pred, updated_kv_caches = self.model(
                    noisy_input, timestep, action=action, timestep_action=timestep_action,
                    state=state, embodiment_id=embodiment_id, context=prompt_emb,
                    seq_len=seq_len, y=y, clip_feature=clip_feature, kv_cache=kv_cache,
                    crossattn_cache=crossattn_cache,
                    current_start_frame=kv_cache_metadata["start_frame"],
                )
                if kv_cache_metadata["update_kv_cache"]:
                    for block_index, updated_kv_cache in enumerate(updated_kv_caches):
                        kv_cache[block_index] = updated_kv_cache.clone()

            obs_noise_pred = obs_noise_pred.clone()
            if action_noise_pred is not None:
                action_noise_pred = action_noise_pred.clone()
            else:
                action_noise_pred = torch.tensor(0.0, device=obs_noise_pred.device)
            predictions.append((obs_noise_pred, action_noise_pred))

        return self._exchange_predictions(predictions)

    _wfm.WANPolicyHead._run_diffusion_steps = _dz_run_diffusion_steps
    print("[unified] _run_diffusion_steps replaced (unified refill + prefix-splice)", flush=True)

print(f"[dz-launcher] unified serve launcher armed "
      f"(DZ_UNIFIED_ENGINE={os.getenv('DZ_UNIFIED_ENGINE')!r}, "
      f"DZ_UNIFIED_V6_ENGINE={os.getenv('DZ_UNIFIED_V6_ENGINE')!r}, seed_mode={SEED_MODE}, "
      f"prompt_cache={PROMPT_CACHE_ENABLED}, vae_compile={VAE_COMPILE_ENABLED}, "
      f"vae_warmup={VAE_COMPILE_WARMUP}, vae_trt={VAE_TRT_ENABLED}, "
      f"seed_cudagraph={SEED_CUDA_GRAPH_ENABLED}, "
      f"DZ_OFFLOAD_ENCODERS={os.getenv('DZ_OFFLOAD_ENCODERS')!r})", flush=True)

if __name__ == "__main__":
    _TARGET = os.path.join(DZ_ROOT, "socket_test_optimized_AR.py")
    sys.argv[0] = _TARGET
    runpy.run_path(_TARGET, run_name="__main__")
