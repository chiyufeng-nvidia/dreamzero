"""Export fixed-shape, native-BF16 Wan2.1 VAE encoder ONNX graphs.

The serving path has exactly two untiled encoder contracts:

* ``T=9``  -- steady observation chunks (one prefix frame plus eight frames)
* ``T=33`` -- window-reset conditioning (one live frame plus 32 zero frames)

Wan's encoder carries temporal convolution state in a Python list.  A dynamic-T
export would therefore retain Python control-flow semantics that TensorRT cannot
execute.  This exporter deliberately unrolls that loop for one of the two fixed
contracts instead.  It exports BF16 weights, input, and output; it performs no
FP16/FP8 conversion or quantization.

Run on a CUDA machine with the DreamZero environment, for example::

    python scripts/kv_refill_nvfp4/export_vae_onnx.py --frames 9
    python scripts/kv_refill_nvfp4/export_vae_onnx.py --frames 33

The module keeps heavyweight imports inside functions so ``--help`` and source
validation remain usable on development machines without PyTorch/CUDA.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
from typing import Any

from vae_fp32_norm_diagnostic import (
    DIAGNOSTIC_KIND,
    DIAGNOSTIC_PRECISION,
    fp32_rms_norm_context,
)


SUPPORTED_FRAMES = (9, 33)
BATCH = 1
CHANNELS = 3
HEIGHT = 352
WIDTH = 640
LATENT_CHANNELS = 16
LATENT_HEIGHT = HEIGHT // 8
LATENT_WIDTH = WIDTH // 8
DROID_VAE_KEY_PREFIX = "action_head.vae.model."
DROID_VAE_TENSOR_COUNT = 194
DROID_SAFETENSORS_INDEX = "model.safetensors.index.json"
DROID_SAFETENSORS_SINGLE = "model.safetensors"

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent
_DZ_ROOT = Path(
    os.environ.get("DREAMZERO_ROOT", _REPO_ROOT)
)
_DEFAULT_CKPT = Path(
    os.environ.get(
        "DREAMZERO_CHECKPOINT",
        _REPO_ROOT / "artifacts" / "inputs" / "checkpoint",
    )
)


def input_shape(frames: int) -> tuple[int, int, int, int, int]:
    _validate_frames(frames)
    return (BATCH, CHANNELS, frames, HEIGHT, WIDTH)


def output_shape(frames: int) -> tuple[int, int, int, int, int]:
    _validate_frames(frames)
    return (
        BATCH,
        LATENT_CHANNELS,
        (frames + 3) // 4,
        LATENT_HEIGHT,
        LATENT_WIDTH,
    )


def serve_precision_context(torch: Any, frames: int, device: str):
    """Mirror the current serve call site for each fixed encoder contract."""
    _validate_frames(frames)
    if frames == 33:
        # encode_image wraps the reset VAE in a BF16 autocast region.  The steady
        # T=9 call receives explicit BF16 tensors/weights without an outer region.
        return torch.amp.autocast(
            device_type=torch.device(device).type, dtype=torch.bfloat16
        )
    return contextlib.nullcontext()


def _validate_frames(frames: int) -> None:
    if frames not in SUPPORTED_FRAMES:
        raise ValueError(
            f"unsupported frame count {frames}; production contracts are "
            f"{SUPPORTED_FRAMES}"
        )


def default_output_path(frames: int, checkpoint_dir: os.PathLike[str] | str) -> Path:
    _validate_frames(frames)
    return Path(checkpoint_dir) / "tensorrt" / "vae" / f"WanVAE_encode_t{frames}_bf16.onnx"


def diagnostic_output_path(
    frames: int, checkpoint_dir: os.PathLike[str] | str
) -> Path:
    """Return the unmistakably non-production path for the FP32-norm experiment."""

    _validate_frames(frames)
    if frames != 9:
        raise ValueError("FP32 RMS_norm diagnostic export supports only T=9")
    return (
        Path(checkpoint_dir)
        / "tensorrt"
        / "vae_diagnostics"
        / "WanVAE_encode_t9_bf16_io_fp32_rmsnorm_DIAGNOSTIC_ONLY.onnx"
    )


def find_vae_weights(
    checkpoint_dir: os.PathLike[str] | str = _DEFAULT_CKPT,
    explicit_path: os.PathLike[str] | str | None = None,
) -> Path:
    """Resolve base Wan2.1 weights for an explicit diagnostic comparison only.

    These are *not* the deployed DreamZero-DROID VAE tensors.  Production model
    loading overwrites them from ``model.safetensors``; ``load_vae`` therefore
    never calls this function by default.
    """
    if explicit_path is not None:
        path = Path(explicit_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"VAE checkpoint not found: {path}")
        return path

    checkpoint_dir = Path(checkpoint_dir).expanduser()
    candidates = sorted(
        Path(p).resolve()
        for p in glob.glob(str(checkpoint_dir / "**" / "Wan2.1_VAE.pth"), recursive=True)
    )
    if candidates:
        return candidates[0]

    # Match serving's fallback without importing huggingface_hub on local tools.
    from huggingface_hub import hf_hub_download

    repo = "Wan-AI/Wan2.1-I2V-14B-480P"
    filename = "Wan2.1_VAE.pth"
    try:
        return Path(
            hf_hub_download(repo, filename, local_files_only=True)
        ).resolve()
    except Exception:
        return Path(hf_hub_download(repo, filename)).resolve()


def _load_wan_vae_module():
    source = _DZ_ROOT / "groot" / "vla" / "model" / "dreamzero" / "modules" / "wan_video_vae.py"
    if not source.is_file():
        raise FileNotFoundError(
            f"Wan VAE source not found at {source}; set DREAMZERO_ROOT to the "
            "DreamZero package root"
        )
    spec = importlib.util.spec_from_file_location("dreamzero_static_vae_export", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not create import spec for {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The export is untiled, but disabling tqdm prevents accidental progress
    # output if the wrapper is reused interactively.
    module.tqdm = lambda iterator, **_kwargs: iterator
    return module


def _torch_load_state_dict(torch: Any, path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch releases before weights_only was added.
        return torch.load(path, map_location="cpu")


def _sha256_file(path: Path, chunk_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_deployed_vae_entries(
    index: dict[str, Any], expected_keys: set[str]
) -> dict[str, tuple[str, str]]:
    """Map stripped VAE keys to ``(full_key, shard_name)`` with strict parity."""

    if len(expected_keys) != DROID_VAE_TENSOR_COUNT:
        raise RuntimeError(
            "Wan2.1 VAE architecture drift: expected "
            f"{DROID_VAE_TENSOR_COUNT} state tensors, model exposes "
            f"{len(expected_keys)}"
        )
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise RuntimeError("safetensors index is missing a weight_map object")

    entries: dict[str, tuple[str, str]] = {}
    for full_key, shard_name in weight_map.items():
        if not isinstance(full_key, str) or not full_key.startswith(
            DROID_VAE_KEY_PREFIX
        ):
            continue
        if not isinstance(shard_name, str) or not shard_name:
            raise RuntimeError(f"invalid shard name for {full_key!r}: {shard_name!r}")
        stripped = full_key[len(DROID_VAE_KEY_PREFIX):]
        if stripped in entries:
            raise RuntimeError(f"duplicate stripped VAE key in index: {stripped}")
        entries[stripped] = (full_key, shard_name)

    actual_keys = set(entries)
    missing = sorted(expected_keys - actual_keys)
    unexpected = sorted(actual_keys - expected_keys)
    if missing or unexpected or len(entries) != DROID_VAE_TENSOR_COUNT:
        raise RuntimeError(
            "deployed DreamZero-DROID VAE keys do not exactly match "
            f"vae.model.state_dict(): selected={len(entries)} "
            f"expected={DROID_VAE_TENSOR_COUNT} "
            f"missing={missing[:12]} unexpected={unexpected[:12]}"
        )
    return entries


def _hash_vae_tensor_state(torch: Any, state: dict[str, Any]) -> str:
    """Hash sorted key/dtype/shape plus exact contiguous tensor bytes."""

    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        header = json.dumps(
            {
                "key": key,
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        raw = tensor.view(torch.uint8).numpy().tobytes(order="C")
        digest.update(len(header).to_bytes(8, "little"))
        digest.update(header)
        digest.update(len(raw).to_bytes(8, "little"))
        digest.update(raw)
    return digest.hexdigest()


def _load_deployed_vae_state(
    torch: Any,
    checkpoint_dir: os.PathLike[str] | str,
    expected_keys: set[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Select only deployed VAE tensors from sharded or single-file DROID state."""

    checkpoint = Path(checkpoint_dir).expanduser().resolve()
    index_path = checkpoint / DROID_SAFETENSORS_INDEX
    single_path = checkpoint / DROID_SAFETENSORS_SINGLE

    from safetensors import safe_open

    index_bytes: bytes | None = None
    if index_path.is_file():
        index_bytes = index_path.read_bytes()
        try:
            index = json.loads(index_bytes)
        except json.JSONDecodeError as error:
            raise RuntimeError(
                f"invalid safetensors index {index_path}: {error}"
            ) from error
        source_kind = "dreamzero_droid_sharded_safetensors"
    elif single_path.is_file():
        # Match VLA.from_pretrained's unsharded fallback while still opening the
        # file lazily and selecting only action_head.vae.model.* tensors.
        with safe_open(str(single_path), framework="pt", device="cpu") as handle:
            single_keys = list(handle.keys())
        index = {
            "weight_map": {key: single_path.name for key in single_keys}
        }
        source_kind = "dreamzero_droid_single_safetensors"
    else:
        raise FileNotFoundError(
            "deployed VAE source is missing; expected DreamZero-DROID "
            f"{index_path.name} or {single_path.name} below {checkpoint}"
        )
    entries = _resolve_deployed_vae_entries(index, expected_keys)

    by_shard: dict[str, list[tuple[str, str]]] = {}
    for stripped, (full_key, shard_name) in entries.items():
        by_shard.setdefault(shard_name, []).append((stripped, full_key))

    state: dict[str, Any] = {}
    shards: list[dict[str, Any]] = []
    for shard_name in sorted(by_shard):
        shard_path = (checkpoint / shard_name).resolve()
        try:
            shard_path.relative_to(checkpoint)
        except ValueError as error:
            raise RuntimeError(
                f"safetensors index shard escapes checkpoint directory: {shard_name}"
            ) from error
        if not shard_path.is_file():
            raise FileNotFoundError(f"DROID checkpoint shard not found: {shard_path}")
        selected = sorted(by_shard[shard_name])
        with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
            available = set(handle.keys())
            absent = [full_key for _stripped, full_key in selected if full_key not in available]
            if absent:
                raise RuntimeError(
                    f"index points to keys absent from {shard_name}: {absent[:12]}"
                )
            for stripped, full_key in selected:
                # get_tensor selectively materializes only the 194 VAE tensors;
                # the ~5 GiB checkpoint shard is never loaded as a state dict.
                state[stripped] = handle.get_tensor(full_key)
        shards.append(
            {
                "name": shard_name,
                "path": str(shard_path),
                "bytes": shard_path.stat().st_size,
                "selected_vae_tensors": len(selected),
            }
        )

    if set(state) != expected_keys:
        raise RuntimeError("internal error: selectively loaded VAE state key drift")
    tensor_sha256 = _hash_vae_tensor_state(torch, state)
    provenance = {
        "source_kind": source_kind,
        "checkpoint_dir": str(checkpoint),
        "vae_key_prefix": DROID_VAE_KEY_PREFIX,
        "vae_tensor_count": len(state),
        "vae_tensor_sha256": tensor_sha256,
        "vae_tensor_sha256_format": (
            "sha256(length-prefixed canonical JSON {key,dtype,shape} followed "
            "by length-prefixed contiguous tensor.view(uint8) bytes, sorted by key)"
        ),
        "shards": shards,
    }
    if index_bytes is not None:
        provenance.update(
            {
                "index_path": str(index_path),
                "index_sha256": hashlib.sha256(index_bytes).hexdigest(),
            }
        )
    else:
        provenance.update(
            {
                "model_path": str(single_path),
                "model_bytes": single_path.stat().st_size,
            }
        )
    return state, provenance


def _load_explicit_base_vae_state(
    torch: Any, path: os.PathLike[str] | str, expected_keys: set[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load base Wan weights only for the explicitly labeled diagnostic path."""

    base_path = Path(path).expanduser().resolve()
    if not base_path.is_file():
        raise FileNotFoundError(f"base Wan VAE checkpoint not found: {base_path}")
    state = _torch_load_state_dict(torch, base_path)
    if not isinstance(state, dict) or set(state) != expected_keys:
        actual = set(state) if isinstance(state, dict) else set()
        raise RuntimeError(
            "base Wan VAE keys do not match vae.model.state_dict(): "
            f"missing={sorted(expected_keys - actual)[:12]} "
            f"unexpected={sorted(actual - expected_keys)[:12]}"
        )
    provenance = {
        "source_kind": "base_wan21_pth_diagnostic_only",
        "path": str(base_path),
        "file_bytes": base_path.stat().st_size,
        "file_sha256": _sha256_file(base_path),
        "vae_tensor_count": len(state),
        "vae_tensor_sha256": _hash_vae_tensor_state(torch, state),
    }
    return state, provenance


def load_vae(
    *,
    checkpoint_dir: os.PathLike[str] | str = _DEFAULT_CKPT,
    base_vae_weights: os.PathLike[str] | str | None = None,
    allow_base_vae_weights: bool = False,
    device: str = "cuda:0",
):
    """Load exact deployed DreamZero-DROID VAE tensors, then cast to BF16."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("static BF16 VAE export requires CUDA")
    module = _load_wan_vae_module()
    with torch.cuda.device(torch.device(device)):
        vae = module.WanVideoVAE(z_dim=LATENT_CHANNELS)
        expected_keys = set(vae.model.state_dict())
        if base_vae_weights is not None:
            if not allow_base_vae_weights:
                raise ValueError(
                    "base Wan2.1 VAE weights are diagnostic-only; the default and "
                    "production source is DreamZero-DROID model.safetensors"
                )
            state, provenance = _load_explicit_base_vae_state(
                torch, base_vae_weights, expected_keys
            )
        else:
            state, provenance = _load_deployed_vae_state(
                torch, checkpoint_dir, expected_keys
            )
        vae.model.load_state_dict(state, strict=True)
        del state
        vae.to(device=torch.device(device), dtype=torch.bfloat16)
        # mean/std/scale are plain tensor attributes in WanVideoVAE rather than
        # registered buffers, so nn.Module.to() does not move them.  Preserve the
        # already-computed FP32 inverse-std values while moving all scale tensors.
        vae.mean = vae.mean.to(device=torch.device(device))
        vae.std = vae.std.to(device=torch.device(device))
        vae.scale = [
            item.to(device=torch.device(device)) if isinstance(item, torch.Tensor) else item
            for item in vae.scale
        ]
    vae.eval().requires_grad_(False)
    provenance["post_bfloat16_vae_tensor_sha256"] = _hash_vae_tensor_state(
        torch, dict(vae.model.state_dict())
    )
    provenance["post_bfloat16_vae_tensor_sha256_format"] = (
        "same canonical key/dtype/shape/uint8-byte hash as vae_tensor_sha256, "
        "computed after strict load and production BF16 cast"
    )
    return torch, vae, provenance


def make_static_encoder(torch: Any, vae: Any, frames: int):
    """Return an nn.Module with the temporal feature-cache loop statically unrolled."""
    _validate_frames(frames)
    groups = 1 + (frames - 1) // 4

    class StaticWanVaeEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = vae.model.encoder
            self.conv1 = vae.model.conv1
            self.groups = groups
            self.frames = frames
            self.z_dim = LATENT_CHANNELS
            self._enc_conv_num = vae.model._enc_conv_num
            # Make scaling explicit BF16 ONNX constants.  The deployed eager
            # function performs the same casts immediately before normalization.
            self.register_buffer(
                "latent_mean",
                vae.scale[0].detach().to(dtype=torch.bfloat16).reshape(
                    1, self.z_dim, 1, 1, 1
                ),
            )
            self.register_buffer(
                "latent_inv_std",
                vae.scale[1].detach().to(dtype=torch.bfloat16).reshape(
                    1, self.z_dim, 1, 1, 1
                ),
            )

        def forward(self, video):
            # The list mutation is evaluated by the exporter while each group is
            # traced.  ``self.groups`` is a Python constant, not an ONNX loop.
            feat_map = [None] * self._enc_conv_num
            out = self.encoder(
                video[:, :, :1, :, :], feat_cache=feat_map, feat_idx=[0]
            )
            for i in range(1, self.groups):
                out_i = self.encoder(
                    video[:, :, 1 + 4 * (i - 1):1 + 4 * i, :, :],
                    feat_cache=feat_map,
                    feat_idx=[0],
                )
                out = torch.cat((out, out_i), dim=2)
            mu, _unused_log_var = self.conv1(out).chunk(2, dim=1)
            return (mu - self.latent_mean) * self.latent_inv_std

    return StaticWanVaeEncoder().eval().requires_grad_(False)


def _tensor_comparison(torch: Any, reference: Any, actual: Any) -> dict[str, Any]:
    """Small export-time numerical record; the full gate lives in the probe."""

    ref = reference.float()
    got = actual.float()
    delta = got - ref
    ref_norm = torch.linalg.vector_norm(ref)
    rel_l2 = torch.linalg.vector_norm(delta) / torch.clamp(ref_norm, min=1e-12)
    return {
        "bit_exact": bool(torch.equal(reference, actual)),
        "reference_finite": bool(torch.isfinite(ref).all()),
        "actual_finite": bool(torch.isfinite(got).all()),
        "max_abs": float(delta.abs().max().item()),
        "mean_abs": float(delta.abs().mean().item()),
        "relative_rmse": float(rel_l2.item()),
    }


def _audit_onnx(path: Path, frames: int) -> dict[str, Any]:
    import onnx

    model = onnx.load(path, load_external_data=False)
    graph = model.graph
    external_initializers = [
        item.name
        for item in graph.initializer
        if item.data_location == onnx.TensorProto.EXTERNAL or item.external_data
    ]
    if external_initializers:
        raise RuntimeError(
            "VAE ONNX must be self-contained so one SHA256 binds the graph; "
            f"external initializers found: {external_initializers[:12]}"
        )
    initializers = {item.name for item in graph.initializer}
    inputs = [item for item in graph.input if item.name not in initializers]
    if len(inputs) != 1 or len(graph.output) != 1:
        raise RuntimeError(
            f"expected one runtime input/output, got {len(inputs)}/{len(graph.output)}"
        )
    inp, out = inputs[0], graph.output[0]

    def tensor_contract(value_info):
        tensor_type = value_info.type.tensor_type
        dims = tuple(dim.dim_value for dim in tensor_type.shape.dim)
        return value_info.name, tensor_type.elem_type, dims

    in_name, in_type, in_dims = tensor_contract(inp)
    out_name, out_type, out_dims = tensor_contract(out)
    expected_in = input_shape(frames)
    expected_out = output_shape(frames)
    if (in_name, in_dims) != ("video", expected_in):
        raise RuntimeError(
            f"bad ONNX input contract: {(in_name, in_dims)} != {('video', expected_in)}"
        )
    if (out_name, out_dims) != ("latent", expected_out):
        raise RuntimeError(
            f"bad ONNX output contract: {(out_name, out_dims)} != {('latent', expected_out)}"
        )
    if in_type != onnx.TensorProto.BFLOAT16 or out_type != onnx.TensorProto.BFLOAT16:
        raise RuntimeError(
            f"ONNX I/O must remain BF16; got input type={in_type}, output type={out_type}"
        )
    direct_consumers = [node for node in graph.node if in_name in node.input]
    if not direct_consumers or all(node.op_type == "Shape" for node in direct_consumers):
        raise RuntimeError(
            "ONNX video input is not data-live (no non-Shape direct consumer)"
        )
    return {
        "opset": max(item.version for item in model.opset_import),
        "nodes": len(graph.node),
        "initializers": len(graph.initializer),
        "input_direct_consumers": [node.op_type for node in direct_consumers],
        "input": {"name": in_name, "dtype": "bfloat16", "shape": list(in_dims)},
        "output": {"name": out_name, "dtype": "bfloat16", "shape": list(out_dims)},
        "metadata_props": {item.key: item.value for item in model.metadata_props},
        "external_initializers": 0,
    }


def _audit_fp32_rms_norm_onnx(path: Path) -> dict[str, Any]:
    """Prove that every exported RMS reduction consumes an FP32 cast."""

    import onnx

    model = onnx.load(path, load_external_data=False)
    cast_to_fp32: set[str] = set()
    for node in model.graph.node:
        if node.op_type != "Cast":
            continue
        to_values = [attribute.i for attribute in node.attribute if attribute.name == "to"]
        if to_values == [onnx.TensorProto.FLOAT]:
            cast_to_fp32.update(node.output)

    reductions = [node for node in model.graph.node if node.op_type == "ReduceL2"]
    fp32_reductions = [
        node for node in reductions if node.input and node.input[0] in cast_to_fp32
    ]
    if not reductions:
        raise RuntimeError("diagnostic ONNX contains no ReduceL2 RMS_norm operations")
    if len(fp32_reductions) != len(reductions):
        raise RuntimeError(
            "diagnostic ONNX did not preserve FP32 inputs for every RMS_norm "
            f"reduction ({len(fp32_reductions)}/{len(reductions)})"
        )
    return {
        "reduce_l2_nodes": len(reductions),
        "reduce_l2_with_fp32_cast_input": len(fp32_reductions),
        "all_reduce_l2_inputs_fp32": True,
    }


def _embed_onnx_artifact_labels(
    path: Path,
    *,
    frames: int,
    diagnostic_only: bool,
    weights_sha256: str,
    post_bfloat16_weights_sha256: str,
    checkpoint_index_sha256: str | None,
) -> dict[str, str]:
    """Embed deployability labels in the ONNX protobuf, not only its sidecar."""

    import onnx

    model = onnx.load(path, load_external_data=False)
    properties = {item.key: item.value for item in model.metadata_props}
    properties.update(
        {
            "dreamzero.artifact_schema": "vae_encoder_v1",
            "dreamzero.kind": (
                DIAGNOSTIC_KIND
                if diagnostic_only
                else "dreamzero_wan21_vae_encoder"
            ),
            "dreamzero.frames": str(frames),
            "dreamzero.diagnostic_only": "true" if diagnostic_only else "false",
            "dreamzero.deployable": "false" if diagnostic_only else "true",
            "dreamzero.vae_tensor_sha256": weights_sha256,
            "dreamzero.post_bfloat16_vae_tensor_sha256": (
                post_bfloat16_weights_sha256
            ),
        }
    )
    if checkpoint_index_sha256 is not None:
        properties["dreamzero.checkpoint_index_sha256"] = (
            checkpoint_index_sha256
        )
    onnx.helper.set_model_props(model, properties)
    onnx.save(model, path)
    onnx.checker.check_model(str(path))
    return properties


def _pin_static_output_value_info(path: Path, frames: int) -> list[dict[str, Any]]:
    """Materialize the fixed output shape that legacy ONNX export leaves symbolic.

    PyTorch's legacy exporter propagates symbolic names through the final latent
    normalization ``Mul`` even when the input and every temporal loop bound are
    static.  The eager/static wrapper equality check immediately before export
    has already established the exact output shape.  Pin only the graph output
    ValueInfo here; TensorRT's parser/network audit remains an independent check
    that the executable graph itself is fully static.
    """

    import onnx

    model = onnx.load(path, load_external_data=False)
    if len(model.graph.output) != 1:
        raise RuntimeError(
            f"expected one ONNX output before shape pinning, got {len(model.graph.output)}"
        )
    output = model.graph.output[0]
    tensor_type = output.type.tensor_type
    dims = tensor_type.shape.dim
    expected = output_shape(frames)
    if output.name != "latent" or len(dims) != len(expected):
        raise RuntimeError(
            f"cannot pin unexpected ONNX output contract: {output.name!r}, rank={len(dims)}"
        )

    original = []
    for index, (dim, size) in enumerate(zip(dims, expected)):
        original.append(
            {
                "axis": index,
                "dim_value": int(dim.dim_value),
                "dim_param": str(dim.dim_param),
            }
        )
        # A conflicting concrete dimension is evidence of a bad export and must
        # not be hidden by the metadata repair.
        if int(dim.dim_value) not in (0, size):
            raise RuntimeError(
                f"ONNX latent axis {index} has concrete size {dim.dim_value}; "
                f"expected {size}"
            )
        dim.ClearField("dim_param")
        dim.dim_value = size

    onnx.save(model, path)
    # ONNX 1.19's optional full shape inference rejects BF16 Conv even though
    # the checker and TensorRT 10.13 accept it.  Run the structural/type checker
    # here; the builder's parsed-network audit is the executable shape gate.
    onnx.checker.check_model(str(path))
    return original


def export_vae_onnx(
    *,
    frames: int,
    output: os.PathLike[str] | str,
    checkpoint_dir: os.PathLike[str] | str = _DEFAULT_CKPT,
    base_vae_weights: os.PathLike[str] | str | None = None,
    device: str = "cuda:0",
    opset: int = 20,
    force: bool = False,
    diagnostic_fp32_rmsnorm: bool = False,
) -> Path:
    _validate_frames(frames)
    if diagnostic_fp32_rmsnorm and frames != 9:
        raise ValueError("FP32 RMS_norm diagnostic export supports only T=9")
    if base_vae_weights is not None and not diagnostic_fp32_rmsnorm:
        raise ValueError(
            "--base-vae-weights is permitted only with the diagnostic FP32 "
            "RMS_norm export; deployed DROID weights are mandatory otherwise"
        )
    output = Path(output).expanduser().resolve()
    if output.exists() and not force:
        raise FileExistsError(f"refusing to overwrite {output}; pass --force")
    output.parent.mkdir(parents=True, exist_ok=True)

    torch, vae, weight_provenance = load_vae(
        checkpoint_dir=checkpoint_dir,
        base_vae_weights=base_vae_weights,
        allow_base_vae_weights=diagnostic_fp32_rmsnorm,
        device=device,
    )
    weight_source = next(
        (
            weight_provenance[key]
            for key in ("index_path", "model_path", "path")
            if key in weight_provenance
        ),
        "unknown",
    )
    static_encoder = make_static_encoder(torch, vae, frames).to(device)
    generator = torch.Generator(device="cpu").manual_seed(20260715 + frames)
    video = torch.randn(input_shape(frames), generator=generator, dtype=torch.float32)
    video = video.to(device=device, dtype=torch.bfloat16).contiguous()

    # First validate the ordinary unpatched wrapper.  Diagnostic export retains
    # this production-equivalence proof before changing any instance method.
    with torch.inference_mode(), serve_precision_context(torch, frames, device):
        original_reference = vae.model.encode(video, vae.scale)
        original_static = static_encoder(video)
    if not torch.equal(original_reference, original_static):
        max_abs = (
            (original_reference.float() - original_static.float()).abs().max().item()
        )
        raise RuntimeError(
            f"static wrapper is not bit-identical to eager VAE encode (max_abs={max_abs})"
        )
    original_validation = _tensor_comparison(
        torch, original_reference, original_static
    )
    if diagnostic_fp32_rmsnorm and not (
        original_validation["reference_finite"]
        and original_validation["actual_finite"]
    ):
        raise RuntimeError("original eager/static T=9 validation output is non-finite")

    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": opset,
        "do_constant_folding": True,
        "input_names": ["video"],
        "output_names": ["latent"],
        "dynamic_axes": None,
        "verbose": False,
    }
    signature = inspect.signature(torch.onnx.export)
    if "dynamo" in signature.parameters:
        # Legacy tracing intentionally evaluates the Python feature-cache list and
        # unrolls the fixed group count.  The exported graph itself is static.
        export_kwargs["dynamo"] = False
    if "external_data" in signature.parameters:
        # Keep the ~108 MiB graph self-contained so one ONNX SHA256 binds every
        # initializer.  The post-export audit rejects external data as well.
        export_kwargs["external_data"] = False
    elif "use_external_data_format" in signature.parameters:
        export_kwargs["use_external_data_format"] = False

    diagnostic_metadata: dict[str, Any] | None = None
    if diagnostic_fp32_rmsnorm:
        print(
            "[DIAGNOSTIC ONLY — DO NOT DEPLOY] exporting T=9 with FP32 "
            "RMS_norm internals and BF16 I/O",
            flush=True,
        )
        with fp32_rms_norm_context(vae.model.encoder) as patch:
            with torch.inference_mode(), serve_precision_context(
                torch, frames, device
            ):
                patched_reference = vae.model.encode(video, vae.scale)
                patched_static = static_encoder(video)
            if not torch.equal(patched_reference, patched_static):
                max_abs = (
                    (patched_reference.float() - patched_static.float())
                    .abs()
                    .max()
                    .item()
                )
                raise RuntimeError(
                    "FP32 RMS_norm static wrapper is not bit-identical to patched "
                    f"eager VAE encode (max_abs={max_abs})"
                )
            if not torch.isfinite(patched_reference.float()).all():
                raise RuntimeError("patched eager FP32 RMS_norm output is non-finite")

            diagnostic_metadata = {
                "patch_scope": "vae.model.encoder",
                "rms_norm_modules_patched": patch.count,
                "rms_norm_module_names": list(patch.module_names),
                "original_static_vs_original_eager": original_validation,
                "patched_static_vs_patched_eager": _tensor_comparison(
                    torch, patched_reference, patched_static
                ),
                "patched_eager_vs_original_eager": _tensor_comparison(
                    torch, original_reference, patched_reference
                ),
            }
            print(
                f"Exporting patched static graph: input={input_shape(frames)} "
                f"output={output_shape(frames)} weights={weight_source} "
                f"RMS_norm_modules={patch.count}",
                flush=True,
            )
            with torch.inference_mode(), serve_precision_context(
                torch, frames, device
            ):
                torch.onnx.export(
                    static_encoder, (video,), str(output), **export_kwargs
                )

        # Prove that the helper did not leave the loaded model altered.
        with torch.inference_mode(), serve_precision_context(torch, frames, device):
            restored_reference = vae.model.encode(video, vae.scale)
        restored_validation = _tensor_comparison(
            torch, original_reference, restored_reference
        )
        diagnostic_metadata["restored_eager_vs_original_eager"] = (
            restored_validation
        )
        if not restored_validation["bit_exact"]:
            raise RuntimeError(
                "FP32 RMS_norm diagnostic context did not restore original eager output"
            )
    else:
        print(
            f"Exporting static BF16 VAE encoder: input={input_shape(frames)} "
            f"output={output_shape(frames)} weights={weight_source}",
            flush=True,
        )
        with torch.inference_mode(), serve_precision_context(torch, frames, device):
            torch.onnx.export(static_encoder, (video,), str(output), **export_kwargs)

    output_shape_before_pin = _pin_static_output_value_info(output, frames)
    embedded_labels = _embed_onnx_artifact_labels(
        output,
        frames=frames,
        diagnostic_only=diagnostic_fp32_rmsnorm,
        weights_sha256=weight_provenance["vae_tensor_sha256"],
        post_bfloat16_weights_sha256=weight_provenance[
            "post_bfloat16_vae_tensor_sha256"
        ],
        checkpoint_index_sha256=weight_provenance.get("index_sha256"),
    )
    audit = _audit_onnx(output, frames)
    if diagnostic_fp32_rmsnorm:
        audit["fp32_rms_norm"] = _audit_fp32_rms_norm_onnx(output)
    onnx_sha256 = _sha256_file(output)
    metadata = {
        "kind": (
            DIAGNOSTIC_KIND
            if diagnostic_fp32_rmsnorm
            else "dreamzero_wan21_vae_encoder"
        ),
        "precision": (
            DIAGNOSTIC_PRECISION
            if diagnostic_fp32_rmsnorm
            else "native_bfloat16"
        ),
        "frames": frames,
        "temporal_groups_unrolled": (frames + 3) // 4,
        "weights": weight_provenance,
        "torch_version": torch.__version__,
        "output_shape_before_static_pin": output_shape_before_pin,
        "embedded_artifact_labels": embedded_labels,
        "onnx": audit,
        "onnx_sha256": onnx_sha256,
        "diagnostic_only": bool(diagnostic_fp32_rmsnorm),
        "deployable": not diagnostic_fp32_rmsnorm,
    }
    if diagnostic_fp32_rmsnorm:
        metadata.update(
            {
                "diagnostic": diagnostic_metadata,
            }
        )
    metadata_path = output.with_suffix(output.suffix + ".json")
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print(f"ONNX exported and audited: {output}", flush=True)
    print(f"Metadata: {metadata_path}", flush=True)
    return output


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a fixed T=9 or T=33 native-BF16 Wan2.1 VAE encoder ONNX."
    )
    parser.add_argument("--frames", type=int, choices=SUPPORTED_FRAMES, required=True)
    parser.add_argument("--checkpoint-dir", default=str(_DEFAULT_CKPT))
    parser.add_argument(
        "--base-vae-weights",
        help=(
            "DIAGNOSTIC ONLY: explicit base Wan2.1_VAE.pth; requires "
            "--diagnostic-fp32-rmsnorm. Default is deployed DROID safetensors."
        ),
    )
    parser.add_argument("--output", help="output .onnx (default: checkpoint tensorrt/vae)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--opset", type=int, default=20)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--diagnostic-fp32-rmsnorm",
        action="store_true",
        help=(
            "DIAGNOSTIC ONLY: T=9 graph with RMS_norm math in FP32 and BF16 I/O; "
            "never use as a production artifact"
        ),
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.diagnostic_fp32_rmsnorm and args.frames != 9:
        raise ValueError("--diagnostic-fp32-rmsnorm supports only --frames 9")
    output = args.output or (
        diagnostic_output_path(args.frames, args.checkpoint_dir)
        if args.diagnostic_fp32_rmsnorm
        else default_output_path(args.frames, args.checkpoint_dir)
    )
    export_vae_onnx(
        frames=args.frames,
        output=output,
        checkpoint_dir=args.checkpoint_dir,
        base_vae_weights=args.base_vae_weights,
        device=args.device,
        opset=args.opset,
        force=args.force,
        diagnostic_fp32_rmsnorm=args.diagnostic_fp32_rmsnorm,
    )


if __name__ == "__main__":
    main()
