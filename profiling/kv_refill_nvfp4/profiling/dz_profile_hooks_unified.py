"""Zero-touch profiling instrumentation for the UNIFIED-engine DreamZero serve.

DreamZero profiling hooks adapted for `serve_launcher_unified.py`. The unified
launcher REPLACES WANPolicyHead._run_diffusion_steps at import time, so these
hooks must be installed AFTER importing serve_launcher_unified — they then wrap
the replacement (same 13-positional signature as stock, kv_cache_metadata at
args[12]) and the ranges fire on the real serving path.

Emitted ranges (record_function + NVTX, default domain):
  blk.text_encoder / blk.image_encoder / blk.vae_encode_obs / blk.vae_decode
  blk.cfg_p2p_exchange / blk.flow_scheduler_step
  blk.dit_denoise / blk.dit_kv_refill / blk.dit_kv_refill_seed   <- STABLE names,
      used by ncu --nvtx-include; do not rename without updating the sbatch.
  shape.denoise[...] / shape.refill[...]      <- NVTX-only nested ranges carrying
      the per-call tensor shapes (x, kv prefix len) for the shape analysis.
  trt.denoise_wrapper / trt.refill_wrapper    <- the unified TRT wrapper forwards
      (host-side patch_embedding/freqs/t_emb prep + engine execute), nested
      inside the blk.* ranges.
  mod.clip_image_encoder / mod.vae_encode / dit.*   <- eager-path internals
      (fire during seed/window-reset eager refills).

The capture window is OWNED by the serve's _DZProfiler (groot/vla/model/n1_5/
sim_policy.py, PROFILE=nsys|torch + PROFILE_WARMUP/PROFILE_ACTIVE), which also
pushes the outer chunk{i} NVTX ranges. Nothing here starts/stops the profiler.

Gated on DZ_ANNOTATE=1; a no-op otherwise.
"""

import functools
import os

import torch

_ANNOTATE = os.environ.get("DZ_ANNOTATE") == "1"
_RANK = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
_installed = False


def _log(msg):
    print(f"[dz_profile_unified rank{_RANK}] {msg}", flush=True)


class _Range:
    __slots__ = ("name", "_rf")

    def __init__(self, name):
        self.name = name
        self._rf = None

    def __enter__(self):
        self._rf = torch.profiler.record_function(self.name)
        self._rf.__enter__()
        torch.cuda.nvtx.range_push(self.name)
        return self

    def __exit__(self, *exc):
        torch.cuda.nvtx.range_pop()
        self._rf.__exit__(*exc)
        return False


def _shape_str(t):
    try:
        return "x".join(str(int(s)) for s in t.shape)
    except Exception:  # noqa: BLE001
        return "?"


def _wrap_method(cls, name, label, label_fn=None, shape_fn=None):
    """Wrap unbound cls.name in a range; label_fn(args, kwargs) may compute the
    label dynamically; shape_fn(args, kwargs) may return an NVTX-only nested
    shape range name (or None)."""
    orig = getattr(cls, name)

    @functools.wraps(orig)
    def wrapped(self, *args, **kwargs):
        lab = label_fn(args, kwargs) if label_fn is not None else label
        shp = None
        if shape_fn is not None:
            try:
                shp = shape_fn(args, kwargs)
            except Exception:  # noqa: BLE001
                shp = None
        with _Range(lab):
            if shp:
                torch.cuda.nvtx.range_push(shp)
            try:
                return orig(self, *args, **kwargs)
            finally:
                if shp:
                    torch.cuda.nvtx.range_pop()

    setattr(cls, name, wrapped)
    _log(f"wrapped method {cls.__name__}.{name}")


def _wrap_callable(obj, name, label):
    orig = getattr(obj, name)

    @functools.wraps(orig)
    def wrapped(*args, **kwargs):
        with _Range(label):
            return orig(*args, **kwargs)

    setattr(obj, name, wrapped)


def _wrap_module_forward(module, label):
    orig = module.forward

    @functools.wraps(orig)
    def wrapped(*args, **kwargs):
        with _Range(label):
            return orig(*args, **kwargs)

    module.forward = wrapped


def _try(fn, what):
    try:
        fn()
    except Exception as e:  # noqa: BLE001 - instrumentation must never break inference
        _log(f"SKIP {what}: {type(e).__name__}: {e}")


# --------------------------------------------------------------------------- #
# _run_diffusion_steps labels + shapes
# signature (stock AND the unified replacement): (noisy_input, timestep, action,
# timestep_action, state, embodiment_id, context, seq_len, y, clip_feature,
# kv_caches, crossattn_caches, kv_cache_metadata)
# --------------------------------------------------------------------------- #
def _get_md(args, kwargs):
    md = kwargs.get("kv_cache_metadata")
    if md is None and len(args) >= 13:
        md = args[12]
    return md


def _diff_label(args, kwargs):
    try:
        md = _get_md(args, kwargs)
        if md["update_kv_cache"]:
            x = kwargs.get("noisy_input", args[0] if args else None)
            if x is not None and x.shape[2] == 1:
                return "blk.dit_kv_refill_seed"
            return "blk.dit_kv_refill"
        return "blk.dit_denoise"
    except Exception:  # noqa: BLE001
        return "blk.dit_forward"


def _diff_shape(args, kwargs):
    x = kwargs.get("noisy_input", args[0] if args else None)
    kv = kwargs.get("kv_caches", args[10] if len(args) > 10 else None)
    kv_len = "?"
    try:
        first = kv[0][0]
        kv_len = int(first.shape[2]) if torch.is_tensor(first) else 0
    except Exception:  # noqa: BLE001
        pass
    md = _get_md(args, kwargs)
    phase = "refill" if (md or {}).get("update_kv_cache") else "denoise"
    return f"shape.{phase}[x={_shape_str(x)},kv={kv_len}]"


# --------------------------------------------------------------------------- #
# post-init module wraps
# --------------------------------------------------------------------------- #
def _install_module_wraps(head):
    _try(lambda: _wrap_callable(head.image_encoder, "encode_image", "mod.clip_image_encoder"),
         "clip_image_encoder")
    _try(lambda: _wrap_callable(head.vae, "encode", "mod.vae_encode"), "vae_encode")
    _try(lambda: _wrap_callable(head.vae, "decode", "blk.vae_decode"), "vae_decode")

    # unified TRT wrapper instances (nn.Modules created by the launcher's post_init)
    eng = getattr(head, "trt_engine", None)
    if eng is not None and hasattr(eng, "forward"):
        _try(lambda: _wrap_module_forward(eng, "trt.denoise_wrapper"), "trt_engine wrap")
    reng = getattr(head, "refill_trt_engine", None)
    if reng is not None and hasattr(reng, "forward"):
        _try(lambda: _wrap_module_forward(reng, "trt.refill_wrapper"), "refill_trt_engine wrap")

    m = getattr(head, "model", None)
    if m is None:
        _log("no head.model; skipping DiT-internal wraps")
        return
    _try(lambda: _wrap_module_forward(m.state_encoder, "dit.state_encoder"), "state_encoder")
    _try(lambda: _wrap_module_forward(m.action_encoder, "dit.action_encoder"), "action_encoder")
    _try(lambda: _wrap_module_forward(m.action_decoder, "dit.action_decoder"), "action_decoder")
    _try(lambda: _wrap_module_forward(m.patch_embedding, "dit.patch_embedding"), "patch_embedding")
    _try(lambda: _wrap_module_forward(m.head, "dit.video_head"), "video_head")
    try:
        for blk in m.blocks:
            _wrap_module_forward(blk, "dit.transformer_block")
        _log(f"wrapped {len(m.blocks)} DiT transformer blocks as dit.transformer_block")
    except Exception as e:  # noqa: BLE001
        _log(f"SKIP transformer_block wraps: {type(e).__name__}: {e}")
    _log("installed DiT-internal + conditioning module wraps")


# --------------------------------------------------------------------------- #
# install
# --------------------------------------------------------------------------- #
def install():
    global _installed
    if not _ANNOTATE or _installed:
        if not _ANNOTATE:
            print("[dz_profile_unified] DZ_ANNOTATE!=1 -> instrumentation disabled", flush=True)
        return
    _installed = True
    _log("installing (window owned by serve _DZProfiler)")

    from groot.vla.model.dreamzero.action_head import (
        wan_flow_matching_action_tf as AH,
    )
    HEAD = AH.WANPolicyHead

    # sentinel: verify the unified launcher's replacement is in place (ordering guard)
    rds = HEAD._run_diffusion_steps
    _log(f"_run_diffusion_steps in place: {getattr(rds, '__name__', rds)!r} "
         f"(unified-patched={'_dz_run_diffusion_steps' in str(getattr(rds, '__name__', ''))})")

    _try(lambda: _wrap_method(HEAD, "encode_prompt", "blk.text_encoder"), "encode_prompt")
    _try(lambda: _wrap_method(HEAD, "encode_image", "blk.image_encoder"), "encode_image")
    _try(lambda: _wrap_method(HEAD, "encode_video", "blk.vae_encode_obs"), "encode_video")
    _try(lambda: _wrap_method(HEAD, "_exchange_predictions", "blk.cfg_p2p_exchange"),
         "_exchange_predictions")
    _try(lambda: _wrap_method(HEAD, "_run_diffusion_steps", None,
                              label_fn=_diff_label, shape_fn=_diff_shape),
         "_run_diffusion_steps")

    def _wrap_scheduler():
        from groot.vla.model.dreamzero.modules.flow_unipc_multistep_scheduler import (
            FlowUniPCMultistepScheduler,
        )
        _wrap_method(FlowUniPCMultistepScheduler, "step", "blk.flow_scheduler_step")

    _try(_wrap_scheduler, "flow_scheduler_step")

    # module wraps AFTER the model (and the unified engines) are built. HEAD.post_initialize
    # is already the unified launcher's _dz_post_initialize at this point; we wrap that.
    orig_post = HEAD.post_initialize

    @functools.wraps(orig_post)
    def post_initialize(self, *args, **kwargs):
        out = orig_post(self, *args, **kwargs)
        _try(lambda: _install_module_wraps(self), "module_wraps")
        return out

    HEAD.post_initialize = post_initialize
    _log("install complete")
