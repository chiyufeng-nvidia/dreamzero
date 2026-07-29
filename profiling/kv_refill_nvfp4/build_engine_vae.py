"""Build one fixed-shape native-BF16 TensorRT VAE encoder engine.

This builder accepts only the production DROID contracts emitted by
``export_vae_onnx.py``: ``[1,3,9,352,640]`` or ``[1,3,33,352,640]`` BF16 input,
with a static BF16 latent output.  There are no optimization profiles because a
different execution context/CUDA graph is required for each fixed shape anyway.

The default strongly-typed build preserves ONNX precision.  For TensorRT builds
where the parser cannot build the strongly-typed graph, ``--weakly-typed-bf16``
is an explicit fallback that enables only the BF16 builder flag.  This script
never enables FP16, FP8, INT8, or FP4.

Run on the target GB200 software stack, for example::

    python scripts/kv_refill_nvfp4/build_engine_vae.py \
      --onnx-path $CKPT/tensorrt/vae/WanVAE_encode_t9_bf16.onnx
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from vae_fp32_norm_diagnostic import DIAGNOSTIC_KIND


SUPPORTED_INPUTS = {
    (1, 3, 9, 352, 640): (1, 16, 3, 44, 80),
    (1, 3, 33, 352, 640): (1, 16, 9, 44, 80),
}
PRODUCTION_KIND = "dreamzero_wan21_vae_encoder"


def _is_bf16(trt: Any, dtype: Any) -> bool:
    enum = getattr(getattr(trt, "DataType", object), "BF16", None)
    if enum is not None and dtype == enum:
        return True
    normalized = str(dtype).replace("_", "").lower()
    return "bfloat16" in normalized or "bf16" in normalized


def _shape(tensor: Any) -> tuple[int, ...]:
    return tuple(int(dim) for dim in tensor.shape)


def _parse_onnx(parser: Any, path: Path) -> bool:
    # parse_from_file resolves any ONNX external-data files relative to the model.
    if hasattr(parser, "parse_from_file"):
        return bool(parser.parse_from_file(str(path)))
    data = path.read_bytes()
    try:
        return bool(parser.parse(data, path=str(path)))
    except TypeError:
        return bool(parser.parse(data))


def _audit_network(trt: Any, network: Any) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    if network.num_inputs != 1 or network.num_outputs != 1:
        raise RuntimeError(
            f"VAE engine requires one input/output, got "
            f"{network.num_inputs}/{network.num_outputs}"
        )
    inp = network.get_input(0)
    out = network.get_output(0)
    in_shape = _shape(inp)
    out_shape = _shape(out)
    if inp.name != "video" or out.name != "latent":
        raise RuntimeError(
            f"unexpected tensor names: input={inp.name!r}, output={out.name!r}"
        )
    if in_shape not in SUPPORTED_INPUTS:
        raise RuntimeError(
            f"unsupported static VAE input {in_shape}; expected one of "
            f"{tuple(SUPPORTED_INPUTS)}"
        )
    if out_shape != SUPPORTED_INPUTS[in_shape]:
        raise RuntimeError(
            f"bad latent shape {out_shape}; expected {SUPPORTED_INPUTS[in_shape]} "
            f"for input {in_shape}"
        )
    if any(dim <= 0 for dim in in_shape + out_shape):
        raise RuntimeError("VAE ONNX must be fully static; dynamic/zero dimensions found")
    if not _is_bf16(trt, inp.dtype) or not _is_bf16(trt, out.dtype):
        raise RuntimeError(
            f"VAE ONNX I/O must be BF16; got input={inp.dtype}, output={out.dtype}"
        )
    return in_shape[2], in_shape, out_shape


def _require_diagnostic_onnx_metadata(path: Path) -> dict[str, Any]:
    """Fail closed unless ``path`` is the opt-in T=9 diagnostic export."""

    metadata_path = path.with_suffix(path.suffix + ".json")
    if not metadata_path.is_file():
        raise RuntimeError(
            f"diagnostic build requires ONNX metadata sidecar: {metadata_path}"
        )
    metadata = json.loads(metadata_path.read_text())
    expected = {
        "kind": DIAGNOSTIC_KIND,
        "frames": 9,
        "diagnostic_only": True,
        "deployable": False,
    }
    mismatches = {
        key: {"expected": value, "actual": metadata.get(key)}
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    fp32_audit = metadata.get("onnx", {}).get("fp32_rms_norm", {})
    if fp32_audit.get("all_reduce_l2_inputs_fp32") is not True:
        mismatches["onnx.fp32_rms_norm.all_reduce_l2_inputs_fp32"] = {
            "expected": True,
            "actual": fp32_audit.get("all_reduce_l2_inputs_fp32"),
        }
    if mismatches:
        raise RuntimeError(
            f"refusing diagnostic build from unlabeled/unverified ONNX: {mismatches}"
        )
    return metadata


def _read_onnx_metadata(path: Path) -> dict[str, Any] | None:
    metadata_path = path.with_suffix(path.suffix + ".json")
    if not metadata_path.is_file():
        return None
    try:
        metadata = json.loads(metadata_path.read_text())
    except json.JSONDecodeError as error:
        raise RuntimeError(f"invalid ONNX metadata {metadata_path}: {error}") from error
    if not isinstance(metadata, dict):
        raise RuntimeError(f"ONNX metadata must be an object: {metadata_path}")
    return metadata


def _read_embedded_onnx_labels(path: Path) -> dict[str, str]:
    """Read labels that remain attached even when the JSON sidecar is moved."""

    import onnx

    model = onnx.load(path, load_external_data=False)
    external_initializers = [
        item.name
        for item in model.graph.initializer
        if item.data_location == onnx.TensorProto.EXTERNAL or item.external_data
    ]
    if external_initializers:
        raise RuntimeError(
            "VAE builder accepts only self-contained ONNX artifacts; external "
            f"initializers found: {external_initializers[:12]}"
        )
    labels = {item.key: item.value for item in model.metadata_props}
    required = {
        "dreamzero.artifact_schema",
        "dreamzero.kind",
        "dreamzero.frames",
        "dreamzero.diagnostic_only",
        "dreamzero.deployable",
        "dreamzero.vae_tensor_sha256",
        "dreamzero.post_bfloat16_vae_tensor_sha256",
    }
    missing = sorted(required - set(labels))
    if missing:
        raise RuntimeError(
            f"ONNX is missing embedded DreamZero artifact labels: {missing}"
        )
    if labels["dreamzero.artifact_schema"] != "vae_encoder_v1":
        raise RuntimeError(
            "unsupported embedded VAE artifact schema: "
            f"{labels['dreamzero.artifact_schema']!r}"
        )
    digest = labels["dreamzero.vae_tensor_sha256"]
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise RuntimeError("embedded VAE tensor SHA256 is malformed")
    post_bfloat16_digest = labels["dreamzero.post_bfloat16_vae_tensor_sha256"]
    if len(post_bfloat16_digest) != 64 or any(
        char not in "0123456789abcdef" for char in post_bfloat16_digest
    ):
        raise RuntimeError("embedded post-BF16 VAE tensor SHA256 is malformed")
    return labels


def _sha256_file(path: Path, chunk_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _validate_source_labels(
    path: Path, *, diagnostic_only: bool
) -> tuple[dict[str, Any], dict[str, str]]:
    """Cross-check embedded and sidecar labels before TensorRT sees the graph."""

    sidecar = _read_onnx_metadata(path)
    if sidecar is None:
        metadata_path = path.with_suffix(path.suffix + ".json")
        raise RuntimeError(f"ONNX metadata sidecar is required: {metadata_path}")
    labels = _read_embedded_onnx_labels(path)
    expected_kind = DIAGNOSTIC_KIND if diagnostic_only else PRODUCTION_KIND
    expected_labels = {
        "dreamzero.kind": expected_kind,
        "dreamzero.diagnostic_only": "true" if diagnostic_only else "false",
        "dreamzero.deployable": "false" if diagnostic_only else "true",
    }
    mismatches = {
        key: {"expected": value, "actual": labels.get(key)}
        for key, value in expected_labels.items()
        if labels.get(key) != value
    }
    expected_sidecar = {
        "kind": expected_kind,
        "diagnostic_only": diagnostic_only,
        "deployable": not diagnostic_only,
    }
    mismatches.update(
        {
            f"sidecar.{key}": {"expected": value, "actual": sidecar.get(key)}
            for key, value in expected_sidecar.items()
            if sidecar.get(key) != value
        }
    )
    weights = sidecar.get("weights")
    if not isinstance(weights, dict):
        mismatches["sidecar.weights"] = {
            "expected": "object with deployed checkpoint provenance",
            "actual": type(weights).__name__,
        }
    else:
        if weights.get("vae_tensor_count") != 194:
            mismatches["weights.vae_tensor_count"] = {
                "expected": 194,
                "actual": weights.get("vae_tensor_count"),
            }
        allowed_source_kinds = {
            "dreamzero_droid_sharded_safetensors",
            "dreamzero_droid_single_safetensors",
        }
        if not diagnostic_only and weights.get("source_kind") not in allowed_source_kinds:
            mismatches["weights.source_kind"] = {
                "expected": sorted(allowed_source_kinds),
                "actual": weights.get("source_kind"),
            }
        for sidecar_key, embedded_key in (
            ("vae_tensor_sha256", "dreamzero.vae_tensor_sha256"),
            (
                "post_bfloat16_vae_tensor_sha256",
                "dreamzero.post_bfloat16_vae_tensor_sha256",
            ),
            ("index_sha256", "dreamzero.checkpoint_index_sha256"),
        ):
            # A single-file production fallback has no checkpoint index digest.
            if sidecar_key == "index_sha256" and sidecar_key not in weights:
                continue
            if weights.get(sidecar_key) != labels.get(embedded_key):
                mismatches[f"weights.{sidecar_key}"] = {
                    "expected": labels.get(embedded_key),
                    "actual": weights.get(sidecar_key),
                }
    actual_onnx_sha256 = _sha256_file(path)
    if sidecar.get("onnx_sha256") != actual_onnx_sha256:
        mismatches["sidecar.onnx_sha256"] = {
            "expected": actual_onnx_sha256,
            "actual": sidecar.get("onnx_sha256"),
        }
    if mismatches:
        raise RuntimeError(f"ONNX embedded/sidecar label mismatch: {mismatches}")
    return sidecar, labels


def build_engine(
    onnx_path: os.PathLike[str] | str,
    engine_path: os.PathLike[str] | str,
    *,
    workspace_gib: int = 64,
    strongly_typed: bool = True,
    optimization_level: int = 5,
    diagnostic_only: bool = False,
) -> Path:
    """Build and atomically save one static VAE engine."""
    import tensorrt as trt

    onnx_path = Path(onnx_path).expanduser().resolve()
    engine_path = Path(engine_path).expanduser().resolve()
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX not found: {onnx_path}")
    embedded_labels = _read_embedded_onnx_labels(onnx_path)
    embedded_is_diagnostic = bool(
        embedded_labels.get("dreamzero.diagnostic_only") == "true"
        or embedded_labels.get("dreamzero.deployable") == "false"
        or embedded_labels.get("dreamzero.kind") == DIAGNOSTIC_KIND
    )
    if embedded_is_diagnostic and not diagnostic_only:
        raise RuntimeError(
            "refusing to build a diagnostic ONNX as a production engine; pass "
            "--diagnostic-only to preserve the non-deployable label"
        )
    source_metadata, embedded_labels = _validate_source_labels(
        onnx_path, diagnostic_only=diagnostic_only
    )
    diagnostic_onnx_metadata = (
        _require_diagnostic_onnx_metadata(onnx_path) if diagnostic_only else None
    )
    if workspace_gib <= 0:
        raise ValueError("workspace_gib must be positive")
    if not 0 <= optimization_level <= 5:
        raise ValueError("optimization_level must be between 0 and 5")
    engine_path.parent.mkdir(parents=True, exist_ok=True)

    logger = trt.Logger(trt.Logger.VERBOSE)
    trt.init_libnvinfer_plugins(logger, "")
    builder = trt.Builder(logger)
    if strongly_typed:
        if not hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED"):
            raise RuntimeError(
                "this TensorRT lacks STRONGLY_TYPED; rerun with --weakly-typed-bf16"
            )
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    else:
        flags = 0
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)

    print(f"TensorRT {trt.__version__} | parsing {onnx_path}", flush=True)
    if not _parse_onnx(parser, onnx_path):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        for index, error in enumerate(errors):
            print(f"ONNX parse error {index}: {error}", flush=True)
        raise RuntimeError("ONNX parse failed")

    frames, in_shape, out_shape = _audit_network(trt, network)
    if embedded_labels["dreamzero.frames"] != str(frames):
        raise RuntimeError(
            "embedded ONNX frame label does not match parsed network: "
            f"{embedded_labels['dreamzero.frames']} != {frames}"
        )
    print(
        f"Static BF16 contract: video={in_shape} -> latent={out_shape}; "
        f"T={frames}",
        flush=True,
    )

    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, workspace_gib * (1 << 30)
    )
    if hasattr(config, "builder_optimization_level"):
        config.builder_optimization_level = optimization_level
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    if strongly_typed:
        precision_mode = "strongly_typed_onnx_bf16"
        print(
            "Precision: strongly typed ONNX (no precision builder flags)", flush=True
        )
    else:
        bf16_flag = getattr(trt.BuilderFlag, "BF16", None)
        if bf16_flag is None:
            raise RuntimeError("weakly typed fallback requires TensorRT BF16 support")
        config.set_flag(bf16_flag)
        precision_mode = "weakly_typed_bf16_flag_only"
        print(
            "Precision: weakly typed with BF16 flag only (FP16/FP8 disabled)",
            flush=True,
        )

    print(
        f"Building engine with {workspace_gib} GiB workspace and "
        f"optimization level {optimization_level} ...",
        flush=True,
    )
    start = time.monotonic()
    serialized = builder.build_serialized_network(network, config)
    build_seconds = time.monotonic() - start
    if serialized is None:
        raise RuntimeError("TensorRT returned no serialized engine; inspect verbose log")

    temporary = engine_path.with_suffix(engine_path.suffix + ".partial")
    try:
        temporary.write_bytes(serialized)
        os.replace(temporary, engine_path)
    finally:
        if temporary.exists():
            temporary.unlink()

    engine_sha256 = _sha256_file(engine_path)
    source_weights = source_metadata["weights"]
    metadata = {
        "kind": DIAGNOSTIC_KIND if diagnostic_only else PRODUCTION_KIND,
        "diagnostic_only": bool(diagnostic_only),
        "deployable": not diagnostic_only,
        "frames": frames,
        "input": {"name": "video", "dtype": "bfloat16", "shape": list(in_shape)},
        "output": {"name": "latent", "dtype": "bfloat16", "shape": list(out_shape)},
        "precision": precision_mode,
        "precision_flags": [] if strongly_typed else ["BF16"],
        "tensorrt_version": trt.__version__,
        "workspace_gib": workspace_gib,
        "builder_optimization_level": optimization_level,
        "build_seconds": build_seconds,
        "onnx_path": str(onnx_path),
        "engine_bytes": engine_path.stat().st_size,
        "engine_sha256": engine_sha256,
        "source_onnx_sha256": source_metadata["onnx_sha256"],
        "weights": {
            "source_kind": source_weights.get("source_kind"),
            "vae_tensor_count": source_weights.get("vae_tensor_count"),
            "vae_tensor_sha256": source_weights["vae_tensor_sha256"],
            "post_bfloat16_vae_tensor_sha256": source_weights[
                "post_bfloat16_vae_tensor_sha256"
            ],
            "index_sha256": source_weights.get("index_sha256"),
        },
        "source_onnx_embedded_labels": embedded_labels,
    }
    if diagnostic_only:
        print("[DIAGNOSTIC ONLY — DO NOT DEPLOY] guarded engine build", flush=True)
        metadata.update(
            {
                "source_onnx_kind": diagnostic_onnx_metadata["kind"],
                "warning": "DIAGNOSTIC ONLY — DO NOT DEPLOY",
            }
        )
    metadata_path = engine_path.with_suffix(engine_path.suffix + ".json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        f"Engine saved: {engine_path} ({engine_path.stat().st_size / (1 << 20):.1f} MiB) "
        f"in {build_seconds:.1f}s",
        flush=True,
    )
    print(f"Metadata: {metadata_path}", flush=True)
    return engine_path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a fixed-shape native-BF16 DreamZero VAE TensorRT engine."
    )
    parser.add_argument("--onnx-path", required=True)
    parser.add_argument(
        "--engine-path", help="default: replace the ONNX suffix with .trt"
    )
    parser.add_argument("--workspace-gib", type=int, default=64)
    parser.add_argument("--optimization-level", type=int, choices=range(0, 6), default=5)
    parser.add_argument(
        "--weakly-typed-bf16",
        action="store_true",
        help="fallback: weak network with only BuilderFlag.BF16; never FP16/FP8",
    )
    parser.add_argument(
        "--diagnostic-only",
        action="store_true",
        help=(
            "require a labeled T=9 FP32-RMS_norm diagnostic ONNX and mark the "
            "engine metadata non-deployable"
        ),
    )
    parser.add_argument("--force", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    onnx_path = Path(args.onnx_path).expanduser().resolve()
    engine_path = (
        Path(args.engine_path).expanduser().resolve()
        if args.engine_path
        else onnx_path.with_suffix(".trt")
    )
    if engine_path.exists() and not args.force:
        raise FileExistsError(f"refusing to overwrite {engine_path}; pass --force")
    build_engine(
        onnx_path,
        engine_path,
        workspace_gib=args.workspace_gib,
        strongly_typed=not args.weakly_typed_bf16,
        optimization_level=args.optimization_level,
        diagnostic_only=args.diagnostic_only,
    )


if __name__ == "__main__":
    main()
