"""Fail-closed T=9 FP32-RMSNorm VAE diagnostic (never a serving launcher).

The probe compares three timed BF16-I/O backends:

* original deployed eager VAE;
* the same eager VAE under the reversible FP32 ``RMS_norm`` context;
* a strongly typed TensorRT engine exported under that same context.

It also computes an untimed full-FP32 numerical reference by promoting the
already-loaded BF16 deployed weights and inputs.  That reference is reported
separately: backend-to-backend BF16 deltas are not presented as ground truth.
Every run uses at least three independently generated, serving-preprocessed
DROID three-camera composite inputs and emits strict JSON before applying the
candidate-promotion thresholds.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from vae_fp32_norm_diagnostic import DIAGNOSTIC_KIND, fp32_rms_norm_context


FRAMES = 9
COMPARISONS = (
    "patched_eager_vs_original_eager",
    "trt_vs_patched_eager",
    "trt_vs_original_eager",
    "original_eager_vs_full_fp32",
    "patched_eager_vs_full_fp32",
    "trt_vs_full_fp32",
)


def _validate_args(args: argparse.Namespace) -> None:
    if args.warmup < 1 or args.iterations < 1:
        raise ValueError("--warmup and --iterations must be positive")
    if args.parity_inputs < 3:
        raise ValueError("--parity-inputs must be at least 3 for this diagnostic")
    for name in (
        "max_patched_vs_original_rel_rmse",
        "max_trt_vs_patched_rel_rmse",
        "max_trt_vs_original_rel_rmse",
        "min_trt_speedup_vs_original",
    ):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            raise ValueError(
                f"--{name.replace('_', '-')} must be finite and nonnegative"
            )


def _full_vae_encode(torch: Any, vae: Any, core: Callable, value: Any):
    """Match WanVideoVAE.encode(batch=1, tiled=False), including clone/stack."""

    hidden_states = []
    for sample in value:
        hidden = core(sample.unsqueeze(0), vae.scale).clone()
        hidden_states.append(hidden.squeeze(0))
    return torch.stack(hidden_states)


def _safe_metrics(torch: Any, reference: Any, actual: Any) -> dict[str, Any]:
    from probe_vae_backends import _metrics

    raw = _metrics(torch, reference, actual)
    result: dict[str, Any] = {
        "reference_finite": bool(torch.isfinite(reference.float()).all()),
        "actual_finite": bool(torch.isfinite(actual.float()).all()),
    }
    for key, value in raw.items():
        if isinstance(value, float) and not math.isfinite(value):
            result[key] = None
        else:
            result[key] = value
    return result


def _aggregate_comparison(
    rows: list[dict[str, Any]], comparison: str
) -> dict[str, Any]:
    metrics = [row["comparisons"][comparison] for row in rows]

    def all_numeric(field: str) -> bool:
        return all(isinstance(item.get(field), (int, float)) for item in metrics)

    return {
        "inputs": len(metrics),
        "max_relative_rmse": (
            max(float(item["relative_rmse"]) for item in metrics)
            if all_numeric("relative_rmse")
            else None
        ),
        "max_abs": (
            max(float(item["max_abs"]) for item in metrics)
            if all_numeric("max_abs")
            else None
        ),
        "max_mean_abs": (
            max(float(item["mean_abs"]) for item in metrics)
            if all_numeric("mean_abs")
            else None
        ),
        "min_cosine": (
            min(float(item["cosine"]) for item in metrics)
            if all_numeric("cosine")
            else None
        ),
        "all_reference_finite": all(item["reference_finite"] for item in metrics),
        "all_actual_finite": all(item["actual_finite"] for item in metrics),
        "all_bit_exact": all(item["bit_exact"] for item in metrics),
        "all_metrics_numeric": all(
            all_numeric(field)
            for field in ("relative_rmse", "max_abs", "mean_abs", "cosine")
        ),
    }


def _compare_weight_provenance(
    eager_weights: dict[str, Any], engine_metadata: dict[str, Any]
) -> dict[str, Any]:
    engine_weights = engine_metadata.get("weights")
    if not isinstance(engine_weights, dict):
        engine_weights = {}
    fields = (
        "source_kind",
        "vae_tensor_count",
        "vae_tensor_sha256",
        "post_bfloat16_vae_tensor_sha256",
        "index_sha256",
    )
    values = {
        field: {
            "eager": eager_weights.get(field),
            "engine": engine_weights.get(field),
        }
        for field in fields
    }
    mismatches = {
        field: item for field, item in values.items() if item["eager"] != item["engine"]
    }
    allowed = {
        "dreamzero_droid_sharded_safetensors",
        "dreamzero_droid_single_safetensors",
    }
    if eager_weights.get("source_kind") not in allowed:
        mismatches["source_kind_policy"] = {
            "expected": sorted(allowed),
            "actual": eager_weights.get("source_kind"),
        }
    return {"matches": not mismatches, "fields": values, "mismatches": mismatches}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f"JSON: {path}", flush=True)


def _capture(torch: Any, fn: Callable[[Any], Any], value: Any):
    output = fn(value)
    torch.cuda.synchronize()
    return output.clone()


def _full_fp32_references(
    torch: Any,
    vae: Any,
    videos: list[Any],
    device: str,
) -> tuple[list[Any], dict[str, Any]]:
    """Promote BF16 model/input, run references, and restore model in finally."""

    from export_vae_onnx import serve_precision_context

    parameter_dtypes = {name: value.dtype for name, value in vae.model.named_parameters()}
    buffer_dtypes = {
        name: value.dtype
        for name, value in vae.model.named_buffers()
        if value.is_floating_point()
    }
    if any(dtype != torch.bfloat16 for dtype in parameter_dtypes.values()):
        raise RuntimeError("full-FP32 reference requires a uniformly BF16 loaded VAE")

    outputs: list[Any] = []
    previous_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    previous_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        vae.model.to(dtype=torch.float32)
        with torch.inference_mode(), serve_precision_context(torch, FRAMES, device):
            for video in videos:
                output = _full_vae_encode(
                    torch, vae, vae.model.encode, video.float()
                )
                torch.cuda.synchronize()
                outputs.append(output.clone())
    finally:
        vae.model.to(dtype=torch.bfloat16)
        torch.backends.cuda.matmul.allow_tf32 = previous_matmul_tf32
        torch.backends.cudnn.allow_tf32 = previous_cudnn_tf32
        torch.cuda.synchronize()

    restored_parameters = {
        name: value.dtype for name, value in vae.model.named_parameters()
    }
    restored_buffers = {
        name: value.dtype
        for name, value in vae.model.named_buffers()
        if value.is_floating_point()
    }
    if restored_parameters != parameter_dtypes or restored_buffers != buffer_dtypes:
        raise RuntimeError("full-FP32 reference did not restore VAE dtypes exactly")
    return outputs, {
        "kind": "untimed_full_fp32_numerical_reference",
        "weights": "deployed BF16 parameter values promoted to FP32",
        "inputs": "serving-preprocessed BF16 values promoted to FP32",
        "outer_autocast": False,
        "tf32": False,
        "restored_parameter_dtypes": True,
        "restored_buffer_dtypes": True,
    }


def run_diagnostic(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    from export_vae_onnx import input_shape, load_vae, serve_precision_context
    from probe_vae_backends import (
        _benchmark,
        _make_preprocessed_droid_t9_video,
    )
    from vae_trt import StaticVaeTrt, _check_engine_deployment_label

    _validate_args(args)
    if not torch.cuda.is_available():
        raise RuntimeError("FP32 RMS_norm diagnostic requires CUDA")
    requested_device = torch.device(args.device)
    if requested_device.type != "cuda":
        raise ValueError("diagnostic device must be CUDA")
    device_index = (
        torch.cuda.current_device()
        if requested_device.index is None
        else requested_device.index
    )
    torch.cuda.set_device(device_index)
    device = str(torch.device("cuda", device_index))
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    torch_module, vae, eager_weight_provenance = load_vae(
        checkpoint_dir=args.checkpoint_dir,
        device=device,
    )
    if torch_module is not torch:
        raise RuntimeError("internal PyTorch module mismatch")

    engine_path = Path(args.engine).expanduser().resolve()
    engine_metadata = _check_engine_deployment_label(
        engine_path, allow_diagnostic=True
    )
    provenance = _compare_weight_provenance(
        eager_weight_provenance, engine_metadata
    )
    output_path = Path(args.json_output).expanduser().resolve()
    if not provenance["matches"]:
        payload = {
            "kind": DIAGNOSTIC_KIND,
            "diagnostic_only": True,
            "deployable": False,
            "verdict": "FAIL",
            "failure_stage": "checkpoint_identity_preflight",
            "weights": eager_weight_provenance,
            "engine": {"path": str(engine_path), "metadata": engine_metadata},
            "checkpoint_identity": provenance,
        }
        _write_json(output_path, payload)
        raise RuntimeError(
            f"engine/eager VAE checkpoint identity mismatch: {provenance['mismatches']}"
        )

    timed_video = _make_preprocessed_droid_t9_video(
        torch, args.seed, device
    )
    if tuple(timed_video.shape) != input_shape(FRAMES):
        raise RuntimeError(f"diagnostic input shape drift: {tuple(timed_video.shape)}")

    def eager(value):
        with torch.inference_mode(), serve_precision_context(torch, FRAMES, device):
            return _full_vae_encode(torch, vae, vae.model.encode, value)

    print(
        "[DIAGNOSTIC ONLY — DO NOT DEPLOY] original eager timing",
        flush=True,
    )
    original_timed, original_timing = _benchmark(
        torch, eager, timed_video, warmup=args.warmup, iterations=args.iterations
    )

    with fp32_rms_norm_context(vae.model.encoder) as patch:
        patch_names = list(patch.module_names)
        print(
            f"[DIAGNOSTIC ONLY] patched eager timing; RMS_norm_modules={patch.count}",
            flush=True,
        )
        patched_timed, patched_timing = _benchmark(
            torch, eager, timed_video, warmup=args.warmup, iterations=args.iterations
        )
    restored_after_patch = _capture(torch, eager, timed_video)
    patch_restoration = _safe_metrics(torch, original_timed, restored_after_patch)

    runner = StaticVaeTrt(
        engine_path,
        frames=FRAMES,
        device=device,
        allow_diagnostic=True,
    )

    def trt(value):
        # Match eager's ownership-producing clone in the timed region.
        return runner(value).clone()

    print("[DIAGNOSTIC ONLY] TensorRT timing", flush=True)
    trt_timed, trt_timing = _benchmark(
        torch, trt, timed_video, warmup=args.warmup, iterations=args.iterations
    )

    parity_videos = [
        _make_preprocessed_droid_t9_video(
            torch, args.seed + 1000 + index, device
        )
        for index in range(args.parity_inputs)
    ]
    original_outputs = [_capture(torch, eager, value) for value in parity_videos]
    trt_outputs = [_capture(torch, trt, value) for value in parity_videos]
    with fp32_rms_norm_context(vae.model.encoder) as parity_patch:
        if tuple(parity_patch.module_names) != tuple(patch_names):
            raise RuntimeError("RMS_norm patch discovery changed within one probe")
        patched_outputs = [_capture(torch, eager, value) for value in parity_videos]

    full_fp32_outputs, full_fp32_metadata = _full_fp32_references(
        torch, vae, parity_videos, device
    )
    restored_outputs = [_capture(torch, eager, value) for value in parity_videos]

    rows: list[dict[str, Any]] = []
    for index, (
        original,
        patched,
        trt_output,
        full_fp32,
        restored,
    ) in enumerate(
        zip(
            original_outputs,
            patched_outputs,
            trt_outputs,
            full_fp32_outputs,
            restored_outputs,
        )
    ):
        comparisons = {
            "patched_eager_vs_original_eager": _safe_metrics(
                torch, original, patched
            ),
            "trt_vs_patched_eager": _safe_metrics(torch, patched, trt_output),
            "trt_vs_original_eager": _safe_metrics(torch, original, trt_output),
            "original_eager_vs_full_fp32": _safe_metrics(
                torch, full_fp32, original
            ),
            "patched_eager_vs_full_fp32": _safe_metrics(
                torch, full_fp32, patched
            ),
            "trt_vs_full_fp32": _safe_metrics(torch, full_fp32, trt_output),
        }
        rows.append(
            {
                "input_index": index,
                "seed": args.seed + 1000 + index,
                "finite": {
                    "original_eager": bool(torch.isfinite(original.float()).all()),
                    "patched_eager": bool(torch.isfinite(patched.float()).all()),
                    "trt": bool(torch.isfinite(trt_output.float()).all()),
                    "full_fp32_reference": bool(
                        torch.isfinite(full_fp32.float()).all()
                    ),
                },
                "restored_original_bit_exact": bool(torch.equal(original, restored)),
                "comparisons": comparisons,
            }
        )

    aggregates = {
        comparison: _aggregate_comparison(rows, comparison)
        for comparison in COMPARISONS
    }
    finiteness = {
        backend: all(row["finite"][backend] for row in rows)
        for backend in (
            "original_eager",
            "patched_eager",
            "trt",
            "full_fp32_reference",
        )
    }
    original_ms = original_timing["median_ms"]
    timings = {
        "original_eager": original_timing,
        "patched_eager": {
            **patched_timing,
            "speedup_vs_original_eager": original_ms / patched_timing["median_ms"],
        },
        "trt": {
            **trt_timing,
            "speedup_vs_original_eager": original_ms / trt_timing["median_ms"],
            "speedup_vs_patched_eager": (
                patched_timing["median_ms"] / trt_timing["median_ms"]
            ),
        },
    }

    thresholds = {
        "max_patched_vs_original_rel_rmse": args.max_patched_vs_original_rel_rmse,
        "max_trt_vs_patched_rel_rmse": args.max_trt_vs_patched_rel_rmse,
        "max_trt_vs_original_rel_rmse": args.max_trt_vs_original_rel_rmse,
        "min_trt_speedup_vs_original": args.min_trt_speedup_vs_original,
    }
    violations: dict[str, Any] = {}
    for backend, finite in finiteness.items():
        if not finite:
            violations[f"{backend}.all_finite"] = False
    if not patch_restoration["bit_exact"]:
        violations["patch_context_restored_timed_input"] = patch_restoration
    if not all(row["restored_original_bit_exact"] for row in rows):
        violations["fp32_reference_restored_original"] = False

    comparison_gates = {
        "patched_eager_vs_original_eager": args.max_patched_vs_original_rel_rmse,
        "trt_vs_patched_eager": args.max_trt_vs_patched_rel_rmse,
        "trt_vs_original_eager": args.max_trt_vs_original_rel_rmse,
    }
    for comparison, limit in comparison_gates.items():
        observed = aggregates[comparison]["max_relative_rmse"]
        if observed is None or observed > limit:
            violations[f"{comparison}.max_relative_rmse"] = {
                "limit": limit,
                "observed": observed,
            }
    trt_speedup = timings["trt"]["speedup_vs_original_eager"]
    if trt_speedup < args.min_trt_speedup_vs_original:
        violations["trt.speedup_vs_original_eager"] = {
            "limit": args.min_trt_speedup_vs_original,
            "observed": trt_speedup,
        }

    payload = {
        "kind": DIAGNOSTIC_KIND,
        "diagnostic_only": True,
        "deployable": False,
        "warning": "DIAGNOSTIC ONLY — DO NOT DEPLOY",
        "verdict": "FAIL" if violations else "PASS",
        "frames": FRAMES,
        "input_shape": list(timed_video.shape),
        "dtype": "bfloat16",
        "input_generation": {
            "camera_views": ["left_exterior", "right_exterior", "wrist"],
            "synthetic_eval_transform_output": "3 views x 4 frames x 176x320 uint8",
            "upstream_omission": (
                "does not reproduce client 180x320-to-eval-transform 176x320 "
                "crop/resize pixels"
            ),
            "composite": (
                "352x640: wrist pixels repeat_interleave(2) across top; left/right "
                "exteriors on bottom"
            ),
            "normalization_order": (
                "uint8 -> FP32 /255 -> BF16 -> Normalize(mean=.5,std=.5)"
            ),
            "temporal_assembly": "f0,f0,f0,f1,f1,f2,f2,f3,f3",
        },
        "weights": eager_weight_provenance,
        "engine": {"path": str(engine_path), "metadata": engine_metadata},
        "checkpoint_identity": provenance,
        "device": torch.cuda.get_device_name(torch.device(device)),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "parity_inputs": args.parity_inputs,
        "patch": {
            "scope": "vae.model.encoder",
            "modules": patch_names,
            "count": len(patch_names),
            "timed_context_entry": False,
            "restoration_vs_original_timed_input": patch_restoration,
        },
        "full_fp32_reference": full_fp32_metadata,
        "timings": timings,
        "all_finite": finiteness,
        "comparisons": aggregates,
        "per_input": rows,
        "candidate_promotion_thresholds": thresholds,
        "threshold_interpretation": (
            "These are conservative promotion gates. BF16 execution-order deltas "
            "can exceed 1e-3 from rounding alone; use the separate full-FP32 "
            "reference comparisons to interpret fidelity."
        ),
        "violations": violations,
    }
    _write_json(output_path, payload)
    if violations:
        raise RuntimeError(f"FP32 RMS_norm diagnostic acceptance failed: {violations}")
    return payload


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "DIAGNOSTIC ONLY: compare original/patched eager and a labeled T=9 "
            "FP32-RMS_norm TensorRT engine"
        )
    )
    parser.add_argument("--engine", required=True)
    parser.add_argument(
        "--checkpoint-dir",
        default=os.environ.get(
            "DREAMZERO_CHECKPOINT",
            str(
                Path(__file__).resolve().parents[2]
                / "artifacts"
                / "dreamzero"
                / "inputs"
                / "checkpoint"
            ),
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--parity-inputs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument("--json-output", required=True)
    parser.add_argument(
        "--max-patched-vs-original-rel-rmse", type=float, default=1e-3
    )
    parser.add_argument(
        "--max-trt-vs-patched-rel-rmse", type=float, default=1e-3
    )
    parser.add_argument(
        "--max-trt-vs-original-rel-rmse", type=float, default=1e-3
    )
    parser.add_argument(
        "--min-trt-speedup-vs-original", type=float, default=1.0
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    run_diagnostic(args)


if __name__ == "__main__":
    main()
