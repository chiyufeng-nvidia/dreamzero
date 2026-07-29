"""CUDA-graph replay for the exact eager one-frame DiT seed refill.

The unified TensorRT engines only implement the steady two-frame refill.  At a
new attention window the first latent frame must therefore run through the BF16
PyTorch DiT.  :class:`SeedCudaGraphRunner` captures that fixed DROID workload
once, then copies each call's inputs into persistent buffers and returns clones
of the graph-owned outputs.

This is deliberately a narrow specialization, not a general dynamic-shape
wrapper.  A captured graph is valid only for the deployed ar_14B_droid seed
contract:

* batch 1, one 16x44x80 latent frame;
* one 20x44x80 I2V conditioning frame;
* 512 T5 tokens and 257 CLIP tokens;
* empty 40-layer KV cache, ``seq_len=880``, ``current_start_frame=0``; and
* a resident, eval-mode CUDA model whose parameter storage never changes.

The eager implementation materializes a CUDA ``grid_size`` tensor and calls
``.tolist()`` twice.  Device-to-host reads are illegal during stream capture.
During capture only, this module replaces ``_forward_inference`` with its exact
static-grid specialization and reuses the bit-identical RoPE tensor computed by
the original eager helper.  All model layers and arithmetic still execute
through the original model ``forward``.  ``verify_first_call=True`` compares the
first replay with a completely unmodified eager forward and raises on any
bitwise difference.

The runner has no eager fallback.  Unsupported inputs, eager-paged mode, model
mutation, or a different CUDA stream are rejected rather than silently running
a potentially stale graph.
"""

from __future__ import annotations

import contextlib
import math
import os
import types
from dataclasses import dataclass
from typing import Iterator, Sequence

import torch

from common import (
    CLIP_DIM,
    CLIP_TOKENS,
    CONTEXT_DIM,
    CONTEXT_LEN,
    FRAME_SEQLEN,
    HEAD_DIM,
    H_LATENT,
    IN_CHANNELS,
    NUM_HEADS,
    NUM_LAYERS,
    W_LATENT,
    Y_CHANNELS,
)


_FLOAT_DTYPE = torch.bfloat16
_GRID_SIZE = (1, H_LATENT // 2, W_LATENT // 2)
_PATCH_SIZE = (1, 2, 2)


@dataclass(frozen=True)
class _TensorMetadata:
    """State that must stay fixed for a CUDA-graph-referenced tensor."""

    tensor: torch.Tensor
    data_ptr: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    is_inference: bool
    # Inference tensors intentionally have no autograd version counter.  Their
    # storage/layout metadata is still sufficient for CUDA-graph validity: a
    # replay dereferences the same storage and observes any in-place value
    # update, while replacement/move/resize is caught by the other fields.
    version: int | None

    @classmethod
    def capture(cls, tensor: torch.Tensor) -> "_TensorMetadata":
        return cls(
            tensor=tensor,
            data_ptr=tensor.data_ptr(),
            shape=tuple(tensor.shape),
            stride=tuple(tensor.stride()),
            dtype=tensor.dtype,
            device=tensor.device,
            is_inference=torch.is_inference(tensor),
            version=_tensor_version(tensor),
        )


def _tensor_version(tensor: torch.Tensor) -> int | None:
    """Return the mutation counter when PyTorch provides one.

    Parameters loaded while ``torch.inference_mode()`` is active are inference
    tensors and deliberately do not track a version counter.  Probing
    ``tensor._version`` raises for those tensors, so represent that one valid
    state explicitly instead of rejecting an otherwise graph-safe resident
    model.  Storage identity and layout are audited independently.
    """

    if torch.is_inference(tensor):
        return None
    return tensor._version


def _base_model(model: torch.nn.Module) -> torch.nn.Module:
    """Return the module that owns the Wan shape helpers (unwrap PEFT if needed)."""

    def owns_helper(module: torch.nn.Module, name: str) -> bool:
        return name in vars(module) or any(name in cls.__dict__ for cls in type(module).mro())

    if owns_helper(model, "_create_freqs") and owns_helper(model, "unpatchify"):
        return model
    get_base_model = getattr(model, "get_base_model", None)
    if callable(get_base_model):
        base = get_base_model()
        if owns_helper(base, "_create_freqs") and owns_helper(base, "unpatchify"):
            return base
    raise TypeError(
        "SeedCudaGraphRunner requires a Wan DiT exposing _create_freqs and unpatchify"
    )


def _named_graph_tensors(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Collect registered state plus Wan's intentionally unregistered RoPE tensors."""

    tensors: dict[str, torch.Tensor] = {}
    seen: set[int] = set()

    for prefix, iterator in (
        ("parameter", model.named_parameters()),
        ("buffer", model.named_buffers()),
    ):
        for name, tensor in iterator:
            if id(tensor) in seen:
                continue
            seen.add(id(tensor))
            tensors[f"{prefix}:{name}"] = tensor

    base = _base_model(model)
    for name in ("freqs_action", "freqs_state"):
        tensor = getattr(base, name, None)
        if torch.is_tensor(tensor) and id(tensor) not in seen:
            seen.add(id(tensor))
            tensors[f"constant:{name}"] = tensor
    for index, tensor in enumerate(getattr(base, "freqs", ())):
        if torch.is_tensor(tensor) and id(tensor) not in seen:
            seen.add(id(tensor))
            tensors[f"constant:freqs[{index}]"] = tensor
    return tensors


@contextlib.contextmanager
def _static_seed_forward(
    model: torch.nn.Module,
    static_freqs: torch.Tensor,
) -> Iterator[None]:
    """Specialize the eager inference body to remove its two ``Tensor.tolist``s."""

    base = _base_model(model)
    instance_dict = vars(base)
    saved: dict[str, tuple[bool, object | None]] = {
        name: (name in instance_dict, instance_dict.get(name))
        for name in ("_forward_inference",)
    }

    def unpatchify_static(
        _self: torch.nn.Module,
        x: torch.Tensor,
    ) -> torch.Tensor:
        batch = x.shape[0]
        channels = int(_self.out_dim)
        if x.shape[1] != math.prod(_GRID_SIZE):
            raise RuntimeError(
                f"unexpected seed output token count {x.shape[1]}; "
                f"expected {math.prod(_GRID_SIZE)}"
            )
        x = x.view(batch, *_GRID_SIZE, *_PATCH_SIZE, channels)
        x = torch.einsum("bfhwpqrc->bcfphqwr", x)
        return x.reshape(
            batch,
            channels,
            *[grid * patch for grid, patch in zip(_GRID_SIZE, _PATCH_SIZE)],
        )

    def forward_inference_static(
        _self: torch.nn.Module,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        seq_len: int,
        kv_cache: list[torch.Tensor],
        crossattn_cache: list[torch.Tensor] | None,
        current_start_frame: int,
        y: torch.Tensor | None = None,
        clip_feature: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
        timestep_action: torch.Tensor | None = None,
        state: torch.Tensor | None = None,
        embodiment_id: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None, list[torch.Tensor]]:
        # crossattn_cache is an accepted but currently unused argument in the
        # original _forward_inference/_forward_blocks path.
        del crossattn_cache
        if current_start_frame != 0 or seq_len != FRAME_SEQLEN:
            raise RuntimeError("captured seed forward received a non-seed position")
        if action is not None or timestep_action is not None or state is not None:
            raise RuntimeError("captured seed forward does not support action registers")
        if embodiment_id is not None:
            raise RuntimeError("captured seed forward requires embodiment_id=None")
        if _self.model_type == "i2v" and (clip_feature is None or y is None):
            raise RuntimeError("captured I2V seed requires y and clip_feature")
        if context.shape[1] != _self.text_len:
            raise RuntimeError("captured seed received an unexpected text length")

        if y is not None and _self.concat_first_frame_latent:
            x = torch.cat([x, y.to(dtype=x.dtype)], dim=1)
        x = _self.patch_embedding(x)

        x_video, action_noise_pred, updated_kv = _self._forward_blocks(
            x=x,
            seq_len=seq_len,
            freqs=static_freqs,
            timestep=timestep,
            context=context,
            clip_feature=clip_feature,
            embodiment_id=embodiment_id,
            action=action,
            timestep_action=timestep_action,
            state=state,
            kv_cache=kv_cache,
            current_start_frame=current_start_frame,
        )
        x_video = x_video.clone()
        if action_noise_pred is not None:
            raise RuntimeError("captured one-frame seed unexpectedly produced actions")
        return unpatchify_static(_self, x_video), None, updated_kv

    base._forward_inference = types.MethodType(forward_inference_static, base)
    try:
        yield
    finally:
        for name, (was_instance_attribute, value) in saved.items():
            if was_instance_attribute:
                setattr(base, name, value)
            else:
                delattr(base, name)


class SeedCudaGraphRunner:
    """Lazy capture/replay of the resident eager BF16 one-frame seed refill.

    Args:
        model: The exact DiT module used by the serving eager seed path.
        seed_mode: Must be ``"eager-resident"``.  When omitted, the value is
            read from ``DZ_UNIFIED_SEED_MODE``.
        warmup_iters: Exact eager forwards issued on a side stream before capture.
        verify_first_call: Compare the first replay against an unmodified eager
            forward with ``torch.equal`` for the video and every KV layer.
        verify_model_state: Audit every parameter/buffer identity, storage
            address, metadata, inference status, and version when PyTorch
            provides one before every replay.  This is off by default because
            walking a 14B model can erase the launch-overhead gain; a
            constant-time sentinel check always remains enabled.

    ``run`` always returns independent clones.  Graph-owned outputs must never be
    handed to the cache directly because the next replay overwrites them.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        seed_mode: str | None = None,
        warmup_iters: int = 3,
        verify_first_call: bool = False,
        verify_model_state: bool = False,
    ) -> None:
        mode = seed_mode or os.getenv("DZ_UNIFIED_SEED_MODE", "eager-resident")
        if mode == "eager-paged":
            raise ValueError(
                "seed CUDA graphs require a resident model; eager-paged changes "
                "parameter addresses on every reset"
            )
        if mode != "eager-resident":
            raise ValueError(f"unsupported seed mode {mode!r}")
        if warmup_iters < 1:
            raise ValueError("warmup_iters must be at least 1")

        self.model = model
        self.warmup_iters = warmup_iters
        self.verify_first_call = verify_first_call
        self.verify_model_state = verify_model_state

        self._graph: torch.cuda.CUDAGraph | None = None
        self._capture_stream_handle: int | None = None
        self._static_noisy_input: torch.Tensor | None = None
        self._static_timestep: torch.Tensor | None = None
        self._static_prompt_emb: torch.Tensor | None = None
        self._static_y: torch.Tensor | None = None
        self._static_clip_feature: torch.Tensor | None = None
        self._static_kv_cache: list[torch.Tensor] | None = None
        self._static_crossattn_cache: list[torch.Tensor] | None = None
        self._static_freqs: torch.Tensor | None = None
        self._static_video: torch.Tensor | None = None
        self._static_updated_kv: list[torch.Tensor] | None = None
        self._model_state: dict[str, _TensorMetadata] | None = None
        self._model_sentinels: tuple[_TensorMetadata, ...] = ()

    @property
    def captured(self) -> bool:
        return self._graph is not None

    def _validate_model_contract(self, device: torch.device) -> None:
        base = _base_model(self.model)
        if self.model.training or base.training:
            raise RuntimeError("seed CUDA graph requires model.eval()")

        checks = {
            "model_type": "i2v",
            "num_layers": NUM_LAYERS,
            "num_heads": NUM_HEADS,
            "frame_seqlen": FRAME_SEQLEN,
            "text_len": CONTEXT_LEN,
            "in_dim": IN_CHANNELS + Y_CHANNELS,
            "out_dim": IN_CHANNELS,
        }
        for name, expected in checks.items():
            actual = getattr(base, name, None)
            if actual != expected:
                raise RuntimeError(
                    f"unsupported seed model: {name}={actual!r}, expected {expected!r}"
                )
        if tuple(getattr(base, "patch_size", ())) != _PATCH_SIZE:
            raise RuntimeError(
                f"unsupported patch_size={getattr(base, 'patch_size', None)!r}; "
                f"expected {_PATCH_SIZE}"
            )
        if not getattr(base, "concat_first_frame_latent", False):
            raise RuntimeError("seed CUDA graph requires concat_first_frame_latent=True")

        state = _named_graph_tensors(self.model)
        if not state:
            raise RuntimeError("seed CUDA graph model has no parameters")
        for name, tensor in state.items():
            if tensor.device != device:
                # Wan intentionally leaves its RoPE tables unregistered and
                # lazily moves them in _create_freqs on the first eager call.
                # _capture invokes that helper before warmup, then validates
                # the now-stable CUDA addresses again.
                if not self.captured and name.startswith("constant:"):
                    continue
                raise RuntimeError(
                    f"model tensor {name} is on {tensor.device}, expected resident {device}"
                )

    @staticmethod
    def _validate_tensor(
        name: str,
        tensor: torch.Tensor,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if not torch.is_tensor(tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tuple(tensor.shape) != shape:
            raise ValueError(f"unsupported {name} shape {tuple(tensor.shape)}; expected {shape}")
        if tensor.dtype != dtype:
            raise ValueError(f"unsupported {name} dtype {tensor.dtype}; expected {dtype}")
        if tensor.device != device:
            raise ValueError(f"{name} is on {tensor.device}; expected {device}")
        if tensor.requires_grad:
            raise ValueError(f"{name} must not require gradients")

    def _validate_inputs(
        self,
        noisy_input: torch.Tensor,
        timestep: torch.Tensor,
        prompt_emb: torch.Tensor,
        seq_len: int,
        y: torch.Tensor,
        clip_feature: torch.Tensor,
        kv_cache: Sequence[torch.Tensor],
        crossattn_cache: Sequence[torch.Tensor] | None,
        current_start_frame: int,
    ) -> torch.device:
        if not torch.cuda.is_available():
            raise RuntimeError("seed CUDA graph requires CUDA")
        if not torch.is_tensor(noisy_input) or noisy_input.device.type != "cuda":
            raise ValueError("noisy_input must be a CUDA tensor")
        device = noisy_input.device

        if seq_len != FRAME_SEQLEN:
            raise ValueError(f"unsupported seed seq_len={seq_len}; expected {FRAME_SEQLEN}")
        if current_start_frame != 0:
            raise ValueError(
                "seed CUDA graph only supports current_start_frame=0, "
                f"got {current_start_frame}"
            )

        self._validate_tensor(
            "noisy_input", noisy_input,
            (1, IN_CHANNELS, 1, H_LATENT, W_LATENT), _FLOAT_DTYPE, device,
        )
        self._validate_tensor("timestep", timestep, (1, 1), torch.int64, device)
        self._validate_tensor(
            "prompt_emb", prompt_emb,
            (1, CONTEXT_LEN, CONTEXT_DIM), _FLOAT_DTYPE, device,
        )
        self._validate_tensor(
            "y", y, (1, Y_CHANNELS, 1, H_LATENT, W_LATENT), _FLOAT_DTYPE, device,
        )
        self._validate_tensor(
            "clip_feature", clip_feature,
            (1, CLIP_TOKENS, CLIP_DIM), _FLOAT_DTYPE, device,
        )

        if len(kv_cache) != NUM_LAYERS:
            raise ValueError(
                f"seed KV cache has {len(kv_cache)} layers; expected {NUM_LAYERS}"
            )
        kv_shape = (2, 1, 0, NUM_HEADS, HEAD_DIM)
        for layer, tensor in enumerate(kv_cache):
            self._validate_tensor(
                f"kv_cache[{layer}]", tensor, kv_shape, _FLOAT_DTYPE, device,
            )

        if crossattn_cache is not None:
            if len(crossattn_cache) != NUM_LAYERS:
                raise ValueError(
                    f"seed cross-attention cache has {len(crossattn_cache)} layers; "
                    f"expected {NUM_LAYERS}"
                )
            cross_shape = (2, 1, CONTEXT_LEN, NUM_HEADS, HEAD_DIM)
            for layer, tensor in enumerate(crossattn_cache):
                self._validate_tensor(
                    f"crossattn_cache[{layer}]", tensor,
                    cross_shape, _FLOAT_DTYPE, device,
                )

        if not self.captured:
            self._validate_model_contract(device)
        else:
            self._validate_model_sentinels(device)
        return device

    def _call_model(
        self,
        noisy_input: torch.Tensor,
        timestep: torch.Tensor,
        prompt_emb: torch.Tensor,
        seq_len: int,
        y: torch.Tensor,
        clip_feature: torch.Tensor,
        kv_cache: Sequence[torch.Tensor],
        crossattn_cache: Sequence[torch.Tensor] | None,
    ) -> tuple[torch.Tensor, None, list[torch.Tensor]]:
        video, action, updated_kv = self.model(
            noisy_input,
            timestep,
            action=None,
            timestep_action=None,
            state=None,
            embodiment_id=None,
            context=prompt_emb,
            seq_len=seq_len,
            y=y,
            clip_feature=clip_feature,
            kv_cache=list(kv_cache),
            crossattn_cache=None if crossattn_cache is None else list(crossattn_cache),
            current_start_frame=0,
        )
        if action is not None:
            raise RuntimeError("one-frame seed unexpectedly produced an action output")
        return video, action, list(updated_kv)

    def _copy_inputs(
        self,
        noisy_input: torch.Tensor,
        timestep: torch.Tensor,
        prompt_emb: torch.Tensor,
        y: torch.Tensor,
        clip_feature: torch.Tensor,
        crossattn_cache: Sequence[torch.Tensor] | None,
    ) -> None:
        # The deployed Wan _forward_inference accepts this legacy argument but
        # never reads it; _forward_blocks has no cross-attention-cache input.
        # Avoid cloning/copying ~400 MiB and issuing 40 pointless D2D copies on
        # every seed replay.  _validate_inputs still checks the live contract.
        del crossattn_cache
        assert self._static_noisy_input is not None
        assert self._static_timestep is not None
        assert self._static_prompt_emb is not None
        assert self._static_y is not None
        assert self._static_clip_feature is not None
        self._static_noisy_input.copy_(noisy_input)
        self._static_timestep.copy_(timestep)
        self._static_prompt_emb.copy_(prompt_emb)
        self._static_y.copy_(y)
        self._static_clip_feature.copy_(clip_feature)

        assert self._static_crossattn_cache is None

    def _snapshot_model_state(self) -> None:
        graph_tensors = list(_named_graph_tensors(self.model).items())
        self._model_state = (
            {
                name: _TensorMetadata.capture(tensor)
                for name, tensor in graph_tensors
            }
            if self.verify_model_state else None
        )

        base = _base_model(self.model)
        candidates = [base.patch_embedding.weight]
        if graph_tensors:
            candidates.extend(
                graph_tensors[index][1]
                for index in {0, len(graph_tensors) // 2, len(graph_tensors) - 1}
            )
        assert self._static_freqs is not None
        candidates.append(self._static_freqs)
        seen: set[int] = set()
        sentinels = []
        for tensor in candidates:
            if id(tensor) in seen:
                continue
            seen.add(id(tensor))
            sentinels.append(_TensorMetadata.capture(tensor))
        self._model_sentinels = tuple(sentinels)

    def _validate_model_sentinels(self, device: torch.device) -> None:
        """Constant-time guard against model moves and obvious storage mutation."""

        if self.model.training or _base_model(self.model).training:
            raise RuntimeError("seed CUDA graph requires model.eval()")
        for saved in self._model_sentinels:
            tensor = saved.tensor
            actual = (
                tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()),
                tensor.dtype, tensor.device, torch.is_inference(tensor),
                _tensor_version(tensor),
            )
            expected = (
                saved.data_ptr, saved.shape, saved.stride,
                saved.dtype, saved.device, saved.is_inference, saved.version,
            )
            if actual != expected or tensor.device != device:
                raise RuntimeError(
                    "model storage changed after seed CUDA graph capture; "
                    "eager-paged/model moves are incompatible with replay"
                )

    def _validate_model_state(self) -> None:
        if not self.verify_model_state:
            return
        assert self._model_state is not None
        current = _named_graph_tensors(self.model)
        if current.keys() != self._model_state.keys():
            raise RuntimeError(
                "model parameter/buffer set changed after seed CUDA graph capture"
            )

        for name, saved in self._model_state.items():
            tensor = current[name]
            if tensor is not saved.tensor:
                raise RuntimeError(f"model tensor {name} was replaced after graph capture")
            actual = (
                tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()),
                tensor.dtype, tensor.device, torch.is_inference(tensor),
                _tensor_version(tensor),
            )
            expected = (
                saved.data_ptr, saved.shape, saved.stride,
                saved.dtype, saved.device, saved.is_inference, saved.version,
            )
            if actual != expected:
                raise RuntimeError(
                    f"model tensor {name} changed after seed CUDA graph capture; "
                    "captured graphs require stable parameter storage and layout"
                )

        assert self._static_freqs is not None
        if self._static_freqs.data_ptr() == 0:
            raise RuntimeError("captured seed RoPE storage is no longer valid")

    def _validate_outputs(self) -> None:
        assert self._static_video is not None
        assert self._static_updated_kv is not None
        expected_video = (1, IN_CHANNELS, 1, H_LATENT, W_LATENT)
        if tuple(self._static_video.shape) != expected_video:
            raise RuntimeError(
                f"seed graph video shape {tuple(self._static_video.shape)}; "
                f"expected {expected_video}"
            )
        if self._static_video.dtype != _FLOAT_DTYPE:
            raise RuntimeError(
                f"seed graph video dtype {self._static_video.dtype}; expected {_FLOAT_DTYPE}"
            )
        if len(self._static_updated_kv) != NUM_LAYERS:
            raise RuntimeError(
                f"seed graph returned {len(self._static_updated_kv)} KV layers; "
                f"expected {NUM_LAYERS}"
            )
        expected_kv = (2, 1, FRAME_SEQLEN, NUM_HEADS, HEAD_DIM)
        for layer, tensor in enumerate(self._static_updated_kv):
            if tuple(tensor.shape) != expected_kv or tensor.dtype != _FLOAT_DTYPE:
                raise RuntimeError(
                    f"seed graph KV[{layer}] is {tuple(tensor.shape)} {tensor.dtype}; "
                    f"expected {expected_kv} {_FLOAT_DTYPE}"
                )

    def _capture(
        self,
        noisy_input: torch.Tensor,
        timestep: torch.Tensor,
        prompt_emb: torch.Tensor,
        seq_len: int,
        y: torch.Tensor,
        clip_feature: torch.Tensor,
        kv_cache: Sequence[torch.Tensor],
        crossattn_cache: Sequence[torch.Tensor] | None,
        device: torch.device,
    ) -> None:
        self._static_noisy_input = noisy_input.clone()
        self._static_timestep = timestep.clone()
        self._static_prompt_emb = prompt_emb.clone()
        self._static_y = y.clone()
        self._static_clip_feature = clip_feature.clone()
        self._static_kv_cache = [tensor.clone() for tensor in kv_cache]
        # Current Wan inference does not consume crossattn_cache (see
        # _copy_inputs); do not reserve a redundant persistent copy.
        self._static_crossattn_cache = None

        base = _base_model(self.model)
        grid_size_cpu = torch.tensor(_GRID_SIZE, dtype=torch.long, device="cpu")
        self._static_freqs = base._create_freqs(grid_size_cpu, start_frame=0)
        for name, tensor in _named_graph_tensors(self.model).items():
            if tensor.device != device:
                raise RuntimeError(
                    f"model tensor {name} stayed on {tensor.device} after RoPE "
                    f"initialization; expected resident {device}"
                )

        static_args = (
            self._static_noisy_input,
            self._static_timestep,
            self._static_prompt_emb,
            seq_len,
            self._static_y,
            self._static_clip_feature,
            self._static_kv_cache,
            self._static_crossattn_cache,
        )

        current = torch.cuda.current_stream(device)
        side = torch.cuda.Stream(device=device)
        side.wait_stream(current)
        with torch.cuda.stream(side), torch.no_grad():
            warm_output = None
            for _ in range(self.warmup_iters):
                warm_output = self._call_model(*static_args)
        current.wait_stream(side)
        torch.cuda.synchronize(device)
        del warm_output

        # Warmup must be observational only.  Restore every persistent input in
        # case a future model implementation writes through a cache argument.
        self._copy_inputs(
            noisy_input, timestep, prompt_emb, y, clip_feature, crossattn_cache,
        )

        graph = torch.cuda.CUDAGraph()
        try:
            with torch.no_grad(), _static_seed_forward(self.model, self._static_freqs):
                with torch.cuda.graph(graph):
                    video, action, updated_kv = self._call_model(*static_args)
        except Exception as exc:
            raise RuntimeError(
                "failed to capture the eager one-frame seed CUDA graph; no eager "
                "fallback was installed"
            ) from exc

        if action is not None:
            raise RuntimeError("captured one-frame seed unexpectedly produced actions")
        self._graph = graph
        self._static_video = video
        self._static_updated_kv = list(updated_kv)
        self._capture_stream_handle = current.cuda_stream
        self._validate_outputs()
        self._snapshot_model_state()
        print(
            "[seed-cudagraph] capture complete: "
            f"video={tuple(self._static_video.shape)} kv_layers={len(self._static_updated_kv)}",
            flush=True,
        )

    @staticmethod
    def _assert_bit_exact(
        graph_video: torch.Tensor,
        graph_kv: Sequence[torch.Tensor],
        eager_video: torch.Tensor,
        eager_kv: Sequence[torch.Tensor],
    ) -> None:
        if not torch.equal(graph_video, eager_video):
            raise RuntimeError(
                "seed CUDA graph first-call verification failed: video output is not bit-exact"
            )
        if len(graph_kv) != len(eager_kv):
            raise RuntimeError(
                "seed CUDA graph first-call verification failed: KV layer count differs"
            )
        for layer, (graph_tensor, eager_tensor) in enumerate(zip(graph_kv, eager_kv)):
            if not torch.equal(graph_tensor, eager_tensor):
                raise RuntimeError(
                    "seed CUDA graph first-call verification failed: "
                    f"KV layer {layer} is not bit-exact"
                )

    @torch.no_grad()
    def run(
        self,
        noisy_input: torch.Tensor,
        timestep: torch.Tensor,
        prompt_emb: torch.Tensor,
        seq_len: int,
        y: torch.Tensor,
        clip_feature: torch.Tensor,
        kv_cache: Sequence[torch.Tensor],
        crossattn_cache: Sequence[torch.Tensor] | None = None,
        *,
        current_start_frame: int = 0,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Replay the seed graph and return cloned ``(video, updated_kv)`` outputs."""

        device = self._validate_inputs(
            noisy_input, timestep, prompt_emb, seq_len, y, clip_feature,
            kv_cache, crossattn_cache, current_start_frame,
        )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("SeedCudaGraphRunner.run cannot be nested in CUDA capture")

        first_call = not self.captured
        if first_call:
            self._capture(
                noisy_input, timestep, prompt_emb, seq_len, y, clip_feature,
                kv_cache, crossattn_cache, device,
            )

        assert self._graph is not None
        assert self._capture_stream_handle is not None
        current_stream = torch.cuda.current_stream(device)
        if current_stream.cuda_stream != self._capture_stream_handle:
            raise RuntimeError(
                "seed CUDA graph must replay on the stream used for lazy capture"
            )
        self._validate_model_state()
        self._copy_inputs(
            noisy_input, timestep, prompt_emb, y, clip_feature, crossattn_cache,
        )
        self._graph.replay()

        assert self._static_video is not None
        assert self._static_updated_kv is not None
        if first_call and self.verify_first_call:
            # Verification must not mutate either the caller's freshly created
            # live caches or the graph's persistent buffers.  Use an entirely
            # independent eager input set, even though today's Wan forward does
            # not write through its input cache tensors.
            eager_noisy_input = noisy_input.clone()
            eager_timestep = timestep.clone()
            eager_prompt_emb = prompt_emb.clone()
            eager_y = y.clone()
            eager_clip_feature = clip_feature.clone()
            eager_kv_input = [tensor.clone() for tensor in kv_cache]
            eager_crossattn_input = (
                None if crossattn_cache is None
                else [tensor.clone() for tensor in crossattn_cache]
            )
            eager_video, eager_action, eager_kv = self._call_model(
                eager_noisy_input, eager_timestep, eager_prompt_emb, seq_len,
                eager_y, eager_clip_feature, eager_kv_input,
                eager_crossattn_input,
            )
            if eager_action is not None:
                raise RuntimeError("eager seed verification unexpectedly produced actions")
            self._assert_bit_exact(
                self._static_video, self._static_updated_kv, eager_video, eager_kv,
            )
            print("[seed-cudagraph] first replay is bit-exact vs eager", flush=True)

        # These copies are intentional.  The next replay overwrites graph-owned
        # outputs, while the serving cache must keep this window's seed KV alive.
        return (
            self._static_video.clone(),
            [tensor.clone() for tensor in self._static_updated_kv],
        )

    __call__ = run
