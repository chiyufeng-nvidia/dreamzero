"""Runtime wrappers for the v2 ("dynpos") unified engine — one weight set, both phases.

Engine inputs (see forward_unified_v2.py): x_embedded, timestep, context,
kv_cache_packed (dyn dim3), clip_feature, action, timestep_action, state,
freqs, freqs_action_slice, freqs_state_slice. The wrapper computes per call:
  x_embedded = patch_embedding(cat(x, y))            (bf16 torch, 0.74M params)
  freqs*     = position tensors for the TRUE current_start_frame = kv_len // 880
so every appended KV slice and every denoise query carries correct RoPE positions
(v1 unified baked csf=2 at trace -> position-degenerate cache -> closed-loop 0/5,
2026-07-09).

WanTrtUnifiedDenoise — drop-in for action_head.trt_engine (video, action out).
WanTrtUnifiedRefill  — SAME Engine instance; zeroed registers (semantic probe:
                       0.0083 vs action=None); returns (video, new-slice KV list)
                       for prefix-splice write-back. STEADY (2-frame) only —
                       seed/reset passes must run on the eager bf16 DiT.
ZeroSafeEngine       — Engine.forward clone tolerating zero-size inputs.
"""
import copy
import logging

import torch

from common import ACTION_DIM, ACTION_HORIZON, DIM, FRAME_SEQLEN, HEAD_DIM, STATE_DIM
from forward_unified_v2 import (compute_freq_inputs, make_action_register,
                                make_freqs_register, make_t_emb, make_t_emb_video)

from groot.control.tensorrt_utils import Engine

logger = logging.getLogger(__name__)

_KV_OUT_NAMES = ("new_kv_packed", "out.2")
_VIDEO_OUT_NAMES = ("video_noise_pred", "out.0")
_ACTION_OUT_NAMES = ("action_noise_pred", "out.1")


def _get_out(output: dict, names):
    for n in names:
        if n in output:
            return output[n]
    raise KeyError(f"none of {names} in engine outputs {list(output)}")


class ZeroSafeEngine(Engine):
    """Engine.forward clone that survives zero-size inputs (data_ptr()==0 tensors
    make TRT enqueueV3 fail with 'Address is not set')."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._dummy = None

    def _addr(self, x):
        if x.numel() == 0:
            if self._dummy is None or self._dummy.device != x.device:
                self._dummy = torch.zeros(1, dtype=torch.float16, device=x.device)
            return self._dummy.data_ptr()
        return x.data_ptr()

    def forward(self, *args, **kwargs):
        return_list = kwargs.pop("return_list", False)
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(f"unexpected engine keyword arguments: {unexpected}")
        if len(args) != len(self.in_meta):
            raise ValueError(
                f"engine expects {len(self.in_meta)} positional inputs, got {len(args)}"
            )
        reference_tensors = []
        stream = torch.cuda.current_stream()
        for iarg, x in enumerate(args):
            name, shape, dtype = self.in_meta[iarg]
            if not isinstance(x, torch.Tensor):
                raise TypeError(f"Unsupported tensor type for input[{name}]: {type(x)}")
            runtime_shape = self.execution_context.get_tensor_shape(name)
            if tuple(runtime_shape) != tuple(x.shape):
                raise ValueError(
                    f"Invalid input[{name}] shape: {runtime_shape} != {x.shape}"
                )
            if dtype != x.dtype:
                raise TypeError(
                    f"Invalid tensor[{name}] dtype, expected {dtype}, got {x.dtype}"
                )
            if not x.is_cuda:
                raise ValueError(f"tensor[{name}] must be cuda, got {x.device}")
            x = x.cuda().contiguous()
            if not self.execution_context.set_tensor_address(name, self._addr(x)):
                raise RuntimeError(f"TensorRT rejected the address for input[{name}]")
            reference_tensors.append(x)

        for item in self.out_meta:
            name = item[0]
            runtime_shape = self.execution_context.get_tensor_shape(name)
            output_tensor = torch.zeros(
                *runtime_shape, dtype=item[2], device=reference_tensors[0].device
            )
            if not self.execution_context.set_tensor_address(
                name, self._addr(output_tensor)
            ):
                raise RuntimeError(f"TensorRT rejected the address for output[{name}]")
            reference_tensors.append(output_tensor)

        if not self.execution_context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execute_async_v3 failed")
        stream.synchronize()

        if return_list:
            return [reference_tensors[len(self.in_meta) + i]
                    for i, _ in enumerate(self.out_meta)]
        return {item[0]: reference_tensors[len(self.in_meta) + i]
                for i, item in enumerate(self.out_meta)}


class _UnifiedBase(torch.nn.Module):
    """Shared engine + per-call position/embedding computation."""

    def __init__(self, engine_path: str = None, shared_engine: Engine = None,
                 dit=None, patch_embedding: torch.nn.Module = None,
                 concat_first_frame: bool = True):
        super().__init__()
        self.engine = shared_engine if shared_engine is not None else ZeroSafeEngine(engine_path)
        if dit is None:
            raise ValueError("v2 wrappers need the DiT (freq tables + _create_freqs)")
        self.dit = dit
        # GPU copy of patch_embedding survives DiT offload to CPU.
        self.patch_embedding = patch_embedding if patch_embedding is not None \
            else copy.deepcopy(dit.patch_embedding)
        self.concat_first_frame = concat_first_frame
        self._input_order = [m[0] for m in self.engine.in_meta]
        expected = {"x_embedded", "t_emb_flat", "context", "kv_cache_packed",
                    "clip_feature", "action", "timestep_action", "state",
                    "freqs", "freqs_action_slice", "freqs_state_slice"}
        if set(self._input_order) != expected:
            raise RuntimeError(
                f"engine inputs {self._input_order} != v2 contract {sorted(expected)}"
            )
        logger.info("[unified-v2] engine inputs (positional order): %s", self._input_order)

    def _embed(self, x, y):
        xin = x
        if y is not None and self.concat_first_frame:
            xin = torch.cat([xin, y.to(dtype=xin.dtype)], dim=1)
        pe_dtype = next(self.patch_embedding.parameters()).dtype
        return self.patch_embedding(xin.to(pe_dtype))     # [B, 5120, 2, 22, 40]

    def _run(self, x, timestep, context, kv_cache, y, clip_feature,
             action, timestep_action, state):
        if x.shape[2] != 2:
            raise ValueError(
                f"v2 engine serves 2-frame passes only (got {x.shape[2]} frames); "
                "seed is eager"
            )
        kv_cache_packed = torch.stack(kv_cache, dim=0)
        kv_len = kv_cache_packed.shape[3]
        csf = kv_len // FRAME_SEQLEN
        freqs, fa, fs = compute_freq_inputs(self.dit, csf, x.device)
        x_embedded = self._embed(x, y)
        t_emb = make_t_emb(self.dit, timestep.float(), timestep_action.float()).to(x.device)
        named = {
            "x_embedded": x_embedded.to(torch.float16),
            "t_emb_flat": t_emb,
            "context": context.to(torch.float16),
            "kv_cache_packed": kv_cache_packed.to(torch.float16),
            "clip_feature": clip_feature.to(torch.float16),
            "action": action.to(torch.float16),
            "timestep_action": timestep_action.to(torch.float16),
            "state": state.to(torch.float16),
            "freqs": freqs,                       # fp32 (RoPE precision)
            "freqs_action_slice": fa,
            "freqs_state_slice": fs,
        }
        for name, t in named.items():
            self.engine.set_runtime_tensor_shape(name, t.shape)
        ordered = [named[n] for n in self._input_order]
        return self.engine(*ordered)


class WanTrtUnifiedDenoise(_UnifiedBase):
    def forward(self, x, timestep, context, kv_cache, y=None, clip_feature=None,
                action=None, timestep_action=None, state=None):
        output = self._run(x, timestep, context, kv_cache, y, clip_feature,
                           action, timestep_action, state)
        vid = _get_out(output, _VIDEO_OUT_NAMES).to(torch.bfloat16).contiguous()
        act = _get_out(output, _ACTION_OUT_NAMES).to(torch.bfloat16).contiguous()
        return vid, act


class WanTrtUnifiedRefill(_UnifiedBase):
    """Steady 2-frame refill through the SAME engine; zeroed registers.
    Returns (video_pred, new_kv_slices per layer [2,B,1760,40,128])."""

    def forward(self, x, timestep, context, kv_cache, y=None, clip_feature=None):
        dev = x.device
        B = x.shape[0]
        action = torch.zeros(B, ACTION_HORIZON, ACTION_DIM, dtype=torch.float16, device=dev)
        timestep_action = torch.zeros(B, ACTION_HORIZON, dtype=torch.float16, device=dev)
        state = torch.zeros(B, 1, STATE_DIM, dtype=torch.float16, device=dev)

        output = self._run(x, timestep, context, kv_cache, y, clip_feature,
                           action, timestep_action, state)
        vid = _get_out(output, _VIDEO_OUT_NAMES).to(torch.bfloat16).contiguous()
        kv = _get_out(output, _KV_OUT_NAMES).to(torch.bfloat16).contiguous()
        new_kv_slices = [kv[i] for i in range(kv.shape[0])]
        return vid, new_kv_slices


class WanTrtRefillV5(torch.nn.Module):
    """DUAL-arm dedicated refill engine (v5: exact action=None semantics).
    forward(x, timestep, context, kv_cache, y, clip_feature) ->
        (video_pred, new_kv_slices per layer [2,B,1760,40,128])"""

    def __init__(self, engine_path: str, dit, patch_embedding=None,
                 concat_first_frame: bool = True):
        super().__init__()
        self.engine = ZeroSafeEngine(engine_path)
        self.dit = dit
        self.patch_embedding = (
            patch_embedding
            if patch_embedding is not None
            else copy.deepcopy(dit.patch_embedding)
        )
        self.concat_first_frame = concat_first_frame
        self._input_order = [m[0] for m in self.engine.in_meta]
        expected = {"x_embedded", "t_emb_flat", "context", "kv_cache_packed",
                    "clip_feature", "freqs"}
        if set(self._input_order) != expected:
            raise RuntimeError(
                f"engine inputs {self._input_order} != v5 contract {sorted(expected)}"
            )
        logger.info("[dual-v5] refill engine inputs: %s", self._input_order)

    def forward(self, x, timestep, context, kv_cache, y=None, clip_feature=None):
        if x.shape[2] != 2:
            raise ValueError(
                f"v5 refill engine serves 2-frame passes only (got {x.shape[2]}); "
                "seed is eager"
            )
        kv_cache_packed = torch.stack(kv_cache, dim=0)
        csf = kv_cache_packed.shape[3] // FRAME_SEQLEN
        freqs, _, _ = compute_freq_inputs(self.dit, csf, x.device)
        xin = x
        if y is not None and self.concat_first_frame:
            xin = torch.cat([xin, y.to(dtype=xin.dtype)], dim=1)
        pe_dtype = next(self.patch_embedding.parameters()).dtype
        x_embedded = self.patch_embedding(xin.to(pe_dtype))
        t_emb = make_t_emb_video(self.dit, timestep.float()).to(x.device)
        named = {
            "x_embedded": x_embedded.to(torch.float16),
            "t_emb_flat": t_emb,
            "context": context.to(torch.float16),
            "kv_cache_packed": kv_cache_packed.to(torch.float16),
            "clip_feature": clip_feature.to(torch.float16),
            "freqs": freqs,
        }
        for name, t in named.items():
            self.engine.set_runtime_tensor_shape(name, t.shape)
        output = self.engine(*[named[n] for n in self._input_order])
        vid = _get_out(output, _VIDEO_OUT_NAMES).to(torch.bfloat16).contiguous()
        kv = _get_out(output, ("new_kv_packed", "out.1")).to(torch.bfloat16).contiguous()
        return vid, [kv[i] for i in range(kv.shape[0])]


def load_unified_pair(engine_path: str, dit, patch_embedding=None,
                      concat_first_frame: bool = True):
    """Deserialize once, wrap twice. Returns (denoise_wrapper, refill_wrapper)."""
    denoise = WanTrtUnifiedDenoise(engine_path, dit=dit, patch_embedding=patch_embedding,
                                   concat_first_frame=concat_first_frame)
    refill = WanTrtUnifiedRefill(shared_engine=denoise.engine, dit=dit,
                                 patch_embedding=denoise.patch_embedding,
                                 concat_first_frame=concat_first_frame)
    logger.info("[unified-v2] single engine from %s wrapped for both phases", engine_path)
    return denoise, refill


# ── v6: dynamic-register unified engine (exact semantics both phases) ────────────

class _UnifiedV6Base(torch.nn.Module):
    """One engine, register length L dynamic: L=25 denoise / L=0 refill (exact
    action=None semantics — the v4calib arm's zeroed-register approximation is
    gone). Small register modules (action/state encoder, action decoder) run
    HOST-side in bf16 on GPU copies that survive DiT offload, like patch_embedding."""

    V6_INPUTS = {"x_embedded", "t_emb_flat", "context", "kv_cache_packed",
                 "clip_feature", "action_register", "freqs", "freqs_register"}

    def __init__(self, engine_path: str = None, shared_engine: Engine = None,
                 dit=None, patch_embedding: torch.nn.Module = None,
                 register_modules: dict = None, concat_first_frame: bool = True):
        super().__init__()
        self.engine = shared_engine if shared_engine is not None else ZeroSafeEngine(engine_path)
        if dit is None:
            raise ValueError("v6 wrappers need the DiT (freq tables + register modules)")
        self.dit = dit
        self.patch_embedding = patch_embedding if patch_embedding is not None \
            else copy.deepcopy(dit.patch_embedding)
        if register_modules is None:
            register_modules = {
                "action_encoder": copy.deepcopy(dit.action_encoder),
                "state_encoder": copy.deepcopy(dit.state_encoder),
                "action_decoder": copy.deepcopy(dit.action_decoder),
            }
        self.register_modules = register_modules
        self.action_encoder = register_modules["action_encoder"]
        self.state_encoder = register_modules["state_encoder"]
        self.action_decoder = register_modules["action_decoder"]
        self.concat_first_frame = concat_first_frame
        self._input_order = [m[0] for m in self.engine.in_meta]
        if set(self._input_order) != self.V6_INPUTS:
            raise RuntimeError(
                f"engine inputs {self._input_order} != v6 contract "
                f"{sorted(self.V6_INPUTS)}"
            )
        logger.info("[unified-v6] engine inputs (positional order): %s", self._input_order)

    def _embed(self, x, y):
        xin = x
        if y is not None and self.concat_first_frame:
            xin = torch.cat([xin, y.to(dtype=xin.dtype)], dim=1)
        pe_dtype = next(self.patch_embedding.parameters()).dtype
        return self.patch_embedding(xin.to(pe_dtype))

    def _run(self, x, timestep, context, kv_cache, y, clip_feature,
             t_emb, action_register, freqs, freqs_register):
        if x.shape[2] != 2:
            raise ValueError(
                f"v6 engine serves 2-frame passes only (got {x.shape[2]} frames); "
                "seed is eager"
            )
        kv_cache_packed = torch.stack(kv_cache, dim=0)
        named = {
            "x_embedded": self._embed(x, y).to(torch.float16),
            "t_emb_flat": t_emb,
            "context": context.to(torch.float16),
            "kv_cache_packed": kv_cache_packed.to(torch.float16),
            "clip_feature": clip_feature.to(torch.float16),
            "action_register": action_register.to(torch.float16),
            "freqs": freqs,                       # fp32 (RoPE precision)
            "freqs_register": freqs_register,     # fp32
        }
        for name, t in named.items():
            self.engine.set_runtime_tensor_shape(name, t.shape)
        return self.engine(*[named[n] for n in self._input_order])


_REGISTER_OUT_NAMES = ("register_out", "out.1")


class WanTrtUnifiedV6Denoise(_UnifiedV6Base):
    def forward(self, x, timestep, context, kv_cache, y=None, clip_feature=None,
                action=None, timestep_action=None, state=None):
        dev = x.device
        csf = kv_cache[0].shape[2] // FRAME_SEQLEN
        freqs, freqs_register = make_freqs_register(self.dit, csf, dev)
        t_emb = make_t_emb(self.dit, timestep.float(), timestep_action.float()).to(dev)
        action_register = make_action_register(
            self.dit, action, timestep_action, state,
            action_encoder=self.action_encoder, state_encoder=self.state_encoder)
        output = self._run(x, timestep, context, kv_cache, y, clip_feature,
                           t_emb, action_register, freqs, freqs_register)
        vid = _get_out(output, _VIDEO_OUT_NAMES).to(torch.bfloat16).contiguous()
        reg = _get_out(output, _REGISTER_OUT_NAMES)
        dec_dtype = next(self.action_decoder.parameters()).dtype
        B = x.shape[0]
        emb_id = torch.zeros(B, dtype=torch.long, device=dev)
        act = self.action_decoder(reg[:, :ACTION_HORIZON].to(dec_dtype), emb_id)
        return vid, act.to(torch.bfloat16).contiguous()


class WanTrtUnifiedV6Refill(_UnifiedV6Base):
    """Steady 2-frame refill at register length 0 — EXACT eager action=None
    semantics through the same engine. Returns (video_pred, new_kv_slices)."""

    def forward(self, x, timestep, context, kv_cache, y=None, clip_feature=None):
        dev = x.device
        B = x.shape[0]
        csf = kv_cache[0].shape[2] // FRAME_SEQLEN
        freqs, _ = make_freqs_register(self.dit, csf, dev)
        t_emb = make_t_emb_video(self.dit, timestep.float()).to(dev)
        action_register = torch.zeros(B, 0, DIM, dtype=torch.float16, device=dev)
        freqs_register = torch.zeros(0, HEAD_DIM, dtype=torch.float32, device=dev)
        output = self._run(x, timestep, context, kv_cache, y, clip_feature,
                           t_emb, action_register, freqs, freqs_register)
        vid = _get_out(output, _VIDEO_OUT_NAMES).to(torch.bfloat16).contiguous()
        kv = _get_out(output, _KV_OUT_NAMES).to(torch.bfloat16).contiguous()
        return vid, [kv[i] for i in range(kv.shape[0])]


def load_unified_v6_pair(engine_path: str, dit, patch_embedding=None,
                         concat_first_frame: bool = True):
    """Deserialize once, wrap twice (denoise L=25, refill L=0)."""
    denoise = WanTrtUnifiedV6Denoise(engine_path, dit=dit, patch_embedding=patch_embedding,
                                     concat_first_frame=concat_first_frame)
    refill = WanTrtUnifiedV6Refill(shared_engine=denoise.engine, dit=dit,
                                   patch_embedding=denoise.patch_embedding,
                                   register_modules=denoise.register_modules,
                                   concat_first_frame=concat_first_frame)
    logger.info("[unified-v6] single dynamic-register engine from %s wrapped for both phases",
                engine_path)
    return denoise, refill
