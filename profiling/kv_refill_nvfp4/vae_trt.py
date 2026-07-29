"""Asynchronous fixed-shape TensorRT runtime for DreamZero's VAE encoder.

Each ``StaticVaeTrt`` instance owns exactly one TensorRT execution context and
one set of persistent BF16 input/output buffers.  Tensor addresses are bound
once during construction and never changed.  This is the contract required for
later CUDA Graph capture.

There is intentionally no stream synchronization in this module.  ``stage`` and
``enqueue`` issue work on the supplied/current PyTorch CUDA stream; callers own
dependency management and synchronization.  The returned output aliases the
persistent output buffer and is overwritten by the next enqueue on that runner.

The runtime is deliberately strict: only the production ``T=9`` and ``T=33``
engines, native BF16 I/O, batch one, and 352x640 inputs are accepted.  Instantiate
two runners for the two paths (and a separate runner/context for every captured
CUDA graph).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from vae_fp32_norm_diagnostic import DIAGNOSTIC_KIND


SUPPORTED_CONTRACTS = {
    9: {
        "input": (1, 3, 9, 352, 640),
        "output": (1, 16, 3, 44, 80),
    },
    33: {
        "input": (1, 3, 33, 352, 640),
        "output": (1, 16, 9, 44, 80),
    },
}

_WEIGHT_IDENTITY_FIELDS = (
    "source_kind",
    "vae_tensor_count",
    "vae_tensor_sha256",
    "post_bfloat16_vae_tensor_sha256",
    "index_sha256",
)


def _engine_weight_identity(metadata: dict[str, Any]) -> dict[str, Any]:
    """Return a validated, comparison-ready production weight identity."""

    weights = metadata.get("weights")
    if not isinstance(weights, dict):
        raise RuntimeError("VAE engine metadata is missing its weights object")
    identity = {field: weights.get(field) for field in _WEIGHT_IDENTITY_FIELDS}
    allowed_sources = {
        "dreamzero_droid_sharded_safetensors",
        "dreamzero_droid_single_safetensors",
    }
    errors: dict[str, Any] = {}
    if identity["source_kind"] not in allowed_sources:
        errors["source_kind"] = {
            "expected": sorted(allowed_sources),
            "actual": identity["source_kind"],
        }
    if identity["vae_tensor_count"] != 194:
        errors["vae_tensor_count"] = {
            "expected": 194,
            "actual": identity["vae_tensor_count"],
        }
    for field in ("vae_tensor_sha256", "post_bfloat16_vae_tensor_sha256"):
        value = identity[field]
        if not isinstance(value, str) or len(value) != 64 or any(
            character not in "0123456789abcdef" for character in value
        ):
            errors[field] = {
                "expected": "lowercase 64-character SHA256",
                "actual": value,
            }
    if identity["source_kind"] == "dreamzero_droid_sharded_safetensors":
        value = identity["index_sha256"]
        if not isinstance(value, str) or len(value) != 64 or any(
            character not in "0123456789abcdef" for character in value
        ):
            errors["index_sha256"] = {
                "expected": "lowercase 64-character SHA256",
                "actual": value,
            }
    if errors:
        raise RuntimeError(f"invalid production VAE weight identity: {errors}")
    return identity


def _require_matching_engine_weights(
    t9: "StaticVaeTrt", t33: "StaticVaeTrt"
) -> dict[str, Any]:
    """Reject a T=9/T=33 pair built from different checkpoint revisions."""

    identities = {
        9: _engine_weight_identity(t9.engine_metadata),
        33: _engine_weight_identity(t33.engine_metadata),
    }
    if identities[9] != identities[33]:
        mismatches = {
            field: {"t9": identities[9][field], "t33": identities[33][field]}
            for field in _WEIGHT_IDENTITY_FIELDS
            if identities[9][field] != identities[33][field]
        }
        raise RuntimeError(
            "T=9 and T=33 VAE engines were not built from the same checkpoint: "
            f"{mismatches}"
        )
    return identities[9]


def verify_live_vae_weight_identity(
    torch: Any, model: Any, runners: tuple["StaticVaeTrt", "StaticVaeTrt"]
) -> dict[str, Any]:
    """Bit-bind both engines to the BF16 VAE that serving actually loaded."""

    if len(runners) != 2:
        raise RuntimeError(f"expected two static VAE runners, got {len(runners)}")
    by_frames = {runner.frames: runner for runner in runners}
    if set(by_frames) != {9, 33}:
        raise RuntimeError(
            f"expected T=9/T=33 VAE runners, got {sorted(by_frames)}"
        )
    identity = _require_matching_engine_weights(by_frames[9], by_frames[33])
    state = dict(model.state_dict())
    if len(state) != 194:
        raise RuntimeError(
            "live Wan VAE architecture drift: expected 194 state tensors, got "
            f"{len(state)}"
        )
    non_bfloat16 = {
        name: str(value.dtype)
        for name, value in state.items()
        if getattr(value, "is_floating_point", lambda: False)()
        and value.dtype != torch.bfloat16
    }
    if non_bfloat16:
        raise RuntimeError(
            "live deployed VAE state is not uniformly BF16: "
            f"{dict(list(non_bfloat16.items())[:12])}"
        )
    # Keep the byte-level format in one implementation shared with export.
    from export_vae_onnx import _hash_vae_tensor_state

    live_digest = _hash_vae_tensor_state(torch, state)
    expected_digest = identity["post_bfloat16_vae_tensor_sha256"]
    if live_digest != expected_digest:
        raise RuntimeError(
            "static VAE engine checkpoint does not match the live deployed VAE: "
            f"engine_post_bfloat16_sha256={expected_digest} "
            f"live_post_bfloat16_sha256={live_digest}"
        )
    return {**identity, "live_post_bfloat16_vae_tensor_sha256": live_digest}


def _is_bf16(trt: Any, dtype: Any) -> bool:
    enum = getattr(getattr(trt, "DataType", object), "BF16", None)
    if enum is not None and dtype == enum:
        return True
    normalized = str(dtype).replace("_", "").lower()
    return "bfloat16" in normalized or "bf16" in normalized


def _check_engine_deployment_label(
    engine_path: Path, *, allow_diagnostic: bool
) -> dict[str, Any]:
    """Keep non-deployable experiment engines out of production by default."""

    metadata_path = engine_path.with_suffix(engine_path.suffix + ".json")
    if not metadata_path.is_file():
        raise RuntimeError(f"VAE engine metadata sidecar is required: {metadata_path}")
    try:
        metadata = json.loads(metadata_path.read_text())
    except json.JSONDecodeError as error:
        raise RuntimeError(f"invalid engine metadata {metadata_path}: {error}") from error
    if not isinstance(metadata, dict):
        raise RuntimeError(f"engine metadata must be an object: {metadata_path}")
    expected = (
        {
            "kind": DIAGNOSTIC_KIND,
            "diagnostic_only": True,
            "deployable": False,
            "frames": 9,
        }
        if allow_diagnostic
        else {
            "kind": "dreamzero_wan21_vae_encoder",
            "diagnostic_only": False,
            "deployable": True,
        }
    )
    mismatches = {
        key: {"expected": value, "actual": metadata.get(key)}
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if not allow_diagnostic and metadata.get("frames") not in (9, 33):
        mismatches["frames"] = {
            "expected": [9, 33],
            "actual": metadata.get("frames"),
        }
    recorded_sha256 = metadata.get("engine_sha256")
    if not isinstance(recorded_sha256, str) or len(recorded_sha256) != 64:
        mismatches["engine_sha256"] = {
            "expected": "64-character SHA256",
            "actual": recorded_sha256,
        }
    else:
        digest = hashlib.sha256()
        with engine_path.open("rb") as handle:
            while True:
                chunk = handle.read(8 << 20)
                if not chunk:
                    break
                digest.update(chunk)
        actual_sha256 = digest.hexdigest()
        if actual_sha256 != recorded_sha256:
            mismatches["engine_sha256"] = {
                "expected": recorded_sha256,
                "actual": actual_sha256,
            }
    if mismatches:
        mode = "diagnostic" if allow_diagnostic else "production"
        raise RuntimeError(f"invalid {mode} VAE engine metadata: {mismatches}")
    return metadata


class StaticVaeTrt:
    """One static VAE engine, context, and persistent I/O allocation.

    The class is not an ``nn.Module`` because it is a low-level asynchronous
    runner.  ``__call__`` is provided as a convenience alias for ``forward``.
    A runner is not re-entrant: do not overlap enqueues that use the same context
    or output buffer.
    """

    def __init__(
        self,
        engine_path: os.PathLike[str] | str,
        *,
        frames: int | None = None,
        device: str | int | Any = "cuda",
        logger_severity: str = "ERROR",
        allow_diagnostic: bool = False,
    ) -> None:
        import torch
        import tensorrt as trt

        self._torch = torch
        self._trt = trt
        engine_path = Path(engine_path).expanduser().resolve()
        if not engine_path.is_file():
            raise FileNotFoundError(f"TensorRT engine not found: {engine_path}")
        self.engine_metadata = _check_engine_deployment_label(
            engine_path, allow_diagnostic=allow_diagnostic
        )
        if not torch.cuda.is_available():
            raise RuntimeError("StaticVaeTrt requires CUDA")

        requested_device = torch.device(device)
        if requested_device.type != "cuda":
            raise ValueError(f"VAE TensorRT device must be CUDA, got {requested_device}")
        device_index = (
            torch.cuda.current_device()
            if requested_device.index is None
            else requested_device.index
        )
        self.device = torch.device("cuda", device_index)
        self.engine_path = engine_path

        severity = getattr(trt.Logger, logger_severity.upper(), None)
        if severity is None:
            raise ValueError(
                f"unknown TensorRT logger severity {logger_severity!r}; "
                "use INTERNAL_ERROR, ERROR, WARNING, INFO, or VERBOSE"
            )
        self._logger = trt.Logger(severity)
        trt.init_libnvinfer_plugins(self._logger, "")
        self._runtime = trt.Runtime(self._logger)
        serialized = engine_path.read_bytes()
        with torch.cuda.device(self.device):
            self._engine = self._runtime.deserialize_cuda_engine(serialized)
            self._context = (
                None if self._engine is None
                else self._engine.create_execution_context()
            )
        if self._engine is None:
            raise RuntimeError(f"failed to deserialize TensorRT engine: {engine_path}")
        if self._context is None:
            raise RuntimeError("failed to create TensorRT execution context")

        inputs: list[tuple[str, Any, tuple[int, ...]]] = []
        outputs: list[tuple[str, Any, tuple[int, ...]]] = []
        for index in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(index)
            mode = self._engine.get_tensor_mode(name)
            dtype = self._engine.get_tensor_dtype(name)
            shape = tuple(int(dim) for dim in self._engine.get_tensor_shape(name))
            item = (name, dtype, shape)
            if mode == trt.TensorIOMode.INPUT:
                inputs.append(item)
            elif mode == trt.TensorIOMode.OUTPUT:
                outputs.append(item)
            else:
                raise RuntimeError(f"unknown TensorRT I/O mode for {name!r}: {mode}")
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError(
                f"static VAE engine must have one input/output, got "
                f"{len(inputs)}/{len(outputs)}"
            )
        in_name, in_dtype, in_shape = inputs[0]
        out_name, out_dtype, out_shape = outputs[0]
        if in_name != "video" or out_name != "latent":
            raise RuntimeError(
                f"unexpected engine names: input={in_name!r}, output={out_name!r}"
            )
        if not _is_bf16(trt, in_dtype) or not _is_bf16(trt, out_dtype):
            raise RuntimeError(
                f"engine I/O must be native BF16, got input={in_dtype}, output={out_dtype}"
            )
        inferred_frames = in_shape[2] if len(in_shape) == 5 else None
        if inferred_frames not in SUPPORTED_CONTRACTS:
            raise RuntimeError(f"unsupported VAE engine input shape {in_shape}")
        if frames is not None and frames != inferred_frames:
            raise RuntimeError(
                f"requested T={frames}, but engine contract is T={inferred_frames}"
            )
        if self.engine_metadata.get("frames") != inferred_frames:
            raise RuntimeError(
                "engine metadata frame label does not match serialized contract: "
                f"{self.engine_metadata.get('frames')} != {inferred_frames}"
            )
        self.frames = int(inferred_frames)
        contract = SUPPORTED_CONTRACTS[self.frames]
        if in_shape != contract["input"] or out_shape != contract["output"]:
            raise RuntimeError(
                f"engine contract mismatch for T={self.frames}: "
                f"{in_shape}->{out_shape}, expected "
                f"{contract['input']}->{contract['output']}"
            )
        if any(dim <= 0 for dim in in_shape + out_shape):
            raise RuntimeError("engine must be fully static")

        self.input_name = in_name
        self.output_name = out_name
        self.input_shape = in_shape
        self.output_shape = out_shape
        with torch.cuda.device(self.device):
            self._input = torch.empty(
                in_shape, dtype=torch.bfloat16, device=self.device
            )
            self._output = torch.empty(
                out_shape, dtype=torch.bfloat16, device=self.device
            )

        # Fixed shapes and addresses are established exactly once.  No call to
        # forward mutates execution-context shape/profile/address state.
        if not self._context.set_tensor_address(in_name, self._input.data_ptr()):
            raise RuntimeError(f"failed to bind input tensor address for {in_name!r}")
        if not self._context.set_tensor_address(out_name, self._output.data_ptr()):
            raise RuntimeError(f"failed to bind output tensor address for {out_name!r}")
        runtime_in_shape = tuple(
            int(dim) for dim in self._context.get_tensor_shape(in_name)
        )
        runtime_out_shape = tuple(
            int(dim) for dim in self._context.get_tensor_shape(out_name)
        )
        if (runtime_in_shape, runtime_out_shape) != (in_shape, out_shape):
            raise RuntimeError(
                f"execution-context shapes changed: "
                f"{runtime_in_shape}->{runtime_out_shape}"
            )

    @property
    def input_buffer(self):
        """Persistent BF16 input staging tensor (address remains stable)."""
        return self._input

    @property
    def output_buffer(self):
        """Persistent BF16 output tensor, overwritten by each enqueue."""
        return self._output

    @property
    def execution_context(self):
        """Expose the owned context for diagnostics; do not mutate its bindings."""
        return self._context

    def _stream(self, stream: Any | None):
        torch = self._torch
        if stream is None:
            return torch.cuda.current_stream(self.device)
        stream_device = getattr(stream, "device", self.device)
        if torch.device(stream_device) != self.device:
            raise ValueError(
                f"stream device {stream_device} does not match runner {self.device}"
            )
        if not hasattr(stream, "cuda_stream"):
            raise TypeError("stream must be a torch.cuda.Stream")
        return stream

    def _check_video(self, video: Any) -> None:
        torch = self._torch
        if not isinstance(video, torch.Tensor):
            raise TypeError(f"video must be a torch.Tensor, got {type(video)}")
        if tuple(video.shape) != self.input_shape:
            raise ValueError(
                f"T={self.frames} VAE input shape must be {self.input_shape}, "
                f"got {tuple(video.shape)}"
            )
        if video.dtype != torch.bfloat16:
            raise TypeError(f"VAE input must be torch.bfloat16, got {video.dtype}")
        if video.device != self.device:
            raise ValueError(
                f"VAE input must be on {self.device}, got {video.device}"
            )
        if not video.is_contiguous():
            raise ValueError(
                "VAE input must be contiguous; make layout conversion explicit "
                "before calling the TensorRT runner"
            )

    def stage(self, video: Any, *, stream: Any | None = None):
        """Asynchronously copy one validated input into the persistent buffer."""
        self._check_video(video)
        stream = self._stream(stream)
        if video.data_ptr() != self._input.data_ptr():
            with self._torch.cuda.stream(stream):
                self._input.copy_(video, non_blocking=True)
        return self._input

    def enqueue(self, *, stream: Any | None = None):
        """Enqueue TensorRT with stable bindings; never synchronizes."""
        stream = self._stream(stream)
        ok = self._context.execute_async_v3(stream.cuda_stream)
        if not ok:
            raise RuntimeError(f"TensorRT enqueue failed for T={self.frames} VAE")
        return self._output

    def forward(self, video: Any, *, stream: Any | None = None):
        """Stage then enqueue asynchronously, returning the persistent output."""
        stream = self._stream(stream)
        self.stage(video, stream=stream)
        return self.enqueue(stream=stream)

    def __call__(self, video: Any, *, stream: Any | None = None):
        return self.forward(video, stream=stream)

    def clone_output(self):
        """Enqueue an async clone on the current stream when ownership is needed."""
        return self._output.clone()

    def __repr__(self) -> str:
        return (
            f"StaticVaeTrt(frames={self.frames}, device={self.device}, "
            f"engine={str(self.engine_path)!r})"
        )


def load_static_vae_pair(
    t9_engine: os.PathLike[str] | str,
    t33_engine: os.PathLike[str] | str,
    *,
    device: str | int | Any = "cuda",
) -> tuple[StaticVaeTrt, StaticVaeTrt]:
    """Load independent T=9 and T=33 contexts with independent persistent I/O."""
    runners = (
        StaticVaeTrt(t9_engine, frames=9, device=device),
        StaticVaeTrt(t33_engine, frames=33, device=device),
    )
    _require_matching_engine_weights(*runners)
    return runners


class StaticVaeEncodeDispatch:
    """``WanVideoVAE.encode``-compatible dispatch over the two static runners.

    Install this callable only for the deployed untiled inference path.  The
    caller should also set ``WANPolicyHead._vae_device_ready = True`` so the
    original eager VAE is not moved to the GPU by ``_ensure_vae_on_device``.
    Like ``WanVideoVAE.single_encode``, dispatch clones the latent before return;
    the clone is asynchronous on the same stream and gives the caller ownership
    independent of the runner's persistent output buffer.
    """

    def __init__(self, t9: StaticVaeTrt, t33: StaticVaeTrt) -> None:
        if t9.frames != 9 or t33.frames != 33:
            raise ValueError(
                f"dispatch requires T=9/T=33 runners, got {t9.frames}/{t33.frames}"
            )
        self.runners = {9: t9, 33: t33}

    def __call__(
        self,
        videos: Any,
        tiled: bool = False,
        tile_size: tuple[int, int] = (34, 34),
        tile_stride: tuple[int, int] = (18, 16),
    ):
        del tile_size, tile_stride
        if tiled:
            raise ValueError("static TensorRT VAE supports the deployed untiled path only")
        shape = getattr(videos, "shape", ())
        if len(shape) != 5:
            raise ValueError(f"VAE input must be rank five, got shape {tuple(shape)}")
        frames = int(shape[2])
        runner = self.runners.get(frames)
        if runner is None:
            raise ValueError(
                f"static TensorRT VAE supports T=9/T=33 only, got T={frames}"
            )
        return runner(videos).clone()
