"""Compare eager, torch.compile, TensorRT, and TRT CUDA-Graph VAE encoders.

This is a target-machine probe, not a deployment launcher.  It times the exact
fixed BF16 VAE encoder contract for either T=9 or T=33 and reports numerical
differences against eager.  Synchronization appears here only at measurement
boundaries; ``vae_trt.StaticVaeTrt`` itself remains fully asynchronous.

Examples::

    # Establish the isolated torch.compile result.
    python scripts/kv_refill_nvfp4/probe_vae_backends.py --frames 9

    # Compare a built static engine, with a separate context for graph capture.
    python scripts/kv_refill_nvfp4/probe_vae_backends.py --frames 33 \
      --engine $CKPT/tensorrt/vae/WanVAE_encode_t33_bf16.trt \
      --backends eager,compile,trt,trt-graph --json-output result_t33.json

TensorRT tactic selection and torch.compile fusion can change BF16 rounding, so
this probe reports (but does not hide) non-bit-exact results.  Final acceptance
still requires end-to-end action parity in the serving simulator.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Callable


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

SUPPORTED_BACKENDS = ("eager", "compile", "trt", "trt-graph")


def _parse_backends(text: str) -> list[str]:
    backends = [item.strip() for item in text.split(",") if item.strip()]
    if not backends:
        raise argparse.ArgumentTypeError("at least one backend is required")
    invalid = [item for item in backends if item not in SUPPORTED_BACKENDS]
    if invalid:
        raise argparse.ArgumentTypeError(
            f"unknown backends {invalid}; choices are {SUPPORTED_BACKENDS}"
        )
    if len(set(backends)) != len(backends):
        raise argparse.ArgumentTypeError("duplicate backend in --backends")
    return backends


def _make_droid_video(torch: Any, frames: int, seed: int, device: str):
    """Construct a target-resolution synthetic temporal-contract input.

    This samples floating-point noise directly at 352x640.  It matches the
    T=9/T=33 temporal layout and value range, but it does *not* reproduce
    serving's uint8 180x320 normalization and BF16 resize.  The focused FP32
    RMS_norm diagnostic uses ``_make_preprocessed_droid_t9_video`` below.
    """

    from export_vae_onnx import HEIGHT, WIDTH

    generator = torch.Generator(device="cpu").manual_seed(seed)
    source_frames = 4 if frames == 9 else 1
    source = torch.rand(
        (1, 3, source_frames, HEIGHT, WIDTH), generator=generator,
        dtype=torch.float32,
    )
    source = (source * 2.0 - 1.0).to(
        device=device, dtype=torch.bfloat16
    ).contiguous()
    if frames == 9:
        # lazy_joint_video_action repeats each of the four incoming frames twice,
        # then prepends the first frame: f0,f0,f0,f1,f1,f2,f2,f3,f3.
        return torch.cat((source[:, :, :1], source.repeat_interleave(2, dim=2)), dim=2)
    if frames == 33:
        # encode_image conditions on one live frame followed by an all-zero tail.
        zeros = torch.zeros(
            (1, 3, 32, HEIGHT, WIDTH), device=device, dtype=torch.bfloat16
        )
        return torch.cat((source, zeros), dim=2)
    raise ValueError(f"unsupported DROID VAE frame count {frames}")


def _make_preprocessed_droid_t9_video(torch: Any, seed: int, device: str):
    """Reproduce the deployed three-camera composite and normalization.

    The three synthetic views begin at the eval-transform output resolution
    (176x320).  This intentionally omits only upstream 180x320 camera resize/crop
    details; the composite presented to the action head and VAE is exact.
    """

    from export_vae_onnx import HEIGHT, WIDTH

    generator = torch.Generator(device="cpu").manual_seed(seed)
    # serving_sim's NumPy generator uses high=255 (exclusive), hence [0, 254].
    views = torch.randint(
        0,
        255,
        (3, 4, 3, 176, 320),
        generator=generator,
        dtype=torch.uint8,
        device="cpu",
    )
    left_exterior, right_exterior, wrist = views.unbind(dim=0)
    composite = torch.zeros((4, 3, HEIGHT, WIDTH), dtype=torch.uint8)
    # DreamTransform._prepare_video uses np.repeat(..., 2, axis=-1), which
    # doubles each wrist pixel horizontally rather than concatenating two views.
    composite[:, :, :176, :] = wrist.repeat_interleave(2, dim=-1)
    composite[:, :, 176:, :320] = left_exterior
    composite[:, :, 176:, 320:] = right_exterior

    source = composite.float().div_(255.0)
    # Match action-head ordering: /255 in FP32, cast to its BF16 dtype, then
    # torchvision Normalize(mean=.5, std=.5) in that dtype.
    source = source.to(device=device, dtype=torch.bfloat16)
    source = source.sub_(0.5).div_(0.5)
    source = source.permute(1, 0, 2, 3).unsqueeze(0).contiguous()
    # lazy_joint_video_action repeats four incoming frames twice and prepends f0.
    return torch.cat(
        (source[:, :, :1], source.repeat_interleave(2, dim=2)), dim=2
    ).contiguous()


def _metrics(torch: Any, reference: Any, actual: Any) -> dict[str, Any]:
    ref = reference.float()
    got = actual.float()
    delta = got - ref
    ref_norm = torch.linalg.vector_norm(ref)
    rel_l2 = torch.linalg.vector_norm(delta) / torch.clamp(ref_norm, min=1e-12)
    cosine = torch.nn.functional.cosine_similarity(
        ref.flatten(), got.flatten(), dim=0, eps=1e-12
    )
    relative_rmse = float(rel_l2.item())
    return {
        "bit_exact": bool(torch.equal(reference, actual)),
        "finite": bool(torch.isfinite(got).all()),
        "max_abs": float(delta.abs().max().item()),
        "mean_abs": float(delta.abs().mean().item()),
        # sqrt(mean(delta^2)) / sqrt(mean(reference^2)) equals relative L2;
        # publish both names to make the acceptance metric explicit.
        "relative_rmse": relative_rmse,
        "relative_l2": relative_rmse,
        "cosine": float(cosine.item()),
    }


def _benchmark(
    torch: Any,
    fn: Callable[[Any], Any],
    video: Any,
    *,
    warmup: int,
    iterations: int,
) -> tuple[Any, dict[str, float]]:
    output = None
    for _ in range(warmup):
        output = fn(video)
    torch.cuda.synchronize()

    samples: list[float] = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        output = fn(video)
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)))
    if output is None:
        raise RuntimeError("benchmark produced no output")
    # Decouple results from TensorRT's persistent output before another enqueue.
    saved_output = output.clone()
    torch.cuda.synchronize()
    return saved_output, {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.mean(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "iterations": iterations,
    }


def _make_trt_graph_runner(torch: Any, engine: Path, frames: int, device: str, video: Any):
    from vae_trt import StaticVaeTrt

    # This context belongs exclusively to this captured graph.  The regular TRT
    # backend (if selected) gets a different StaticVaeTrt instance/context.
    runner = StaticVaeTrt(engine, frames=frames, device=device)
    runner.stage(video)
    for _ in range(3):
        runner.enqueue()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        runner.enqueue()
    torch.cuda.synchronize()

    def replay(value):
        # Input copy is deliberately outside capture: only the persistent TRT
        # bindings are captured, so callers may provide a fresh source tensor.
        runner.stage(value)
        graph.replay()
        return runner.output_buffer.clone()

    return runner, graph, replay


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    from export_vae_onnx import input_shape, load_vae, serve_precision_context

    if not torch.cuda.is_available():
        raise RuntimeError("VAE backend probe requires CUDA")
    requested_device = torch.device(args.device)
    device_index = (
        torch.cuda.current_device()
        if requested_device.index is None
        else requested_device.index
    )
    device = str(torch.device("cuda", device_index))
    torch.cuda.set_device(device_index)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    torch_module, vae, weight_provenance = load_vae(
        checkpoint_dir=args.checkpoint_dir,
        base_vae_weights=args.base_vae_weights,
        allow_base_vae_weights=args.base_vae_weights is not None,
        device=device,
    )
    if torch_module is not torch:
        raise RuntimeError("internal PyTorch module mismatch")
    video = _make_droid_video(torch, args.frames, args.seed, device)
    if tuple(video.shape) != input_shape(args.frames):
        raise RuntimeError(f"internal DROID input shape mismatch: {tuple(video.shape)}")

    eager_core = vae.model.encode

    def full_vae_encode(core, value):
        # Match WanVideoVAE.encode(batch=1, tiled=False), including its clone,
        # squeeze, and final stack rather than timing only VideoVAE_.encode.
        hidden_states = []
        for sample in value:
            hidden = core(sample.unsqueeze(0), vae.scale).clone()
            hidden_states.append(hidden.squeeze(0))
        return torch.stack(hidden_states)

    def eager(value):
        with torch.inference_mode(), serve_precision_context(
            torch, args.frames, device
        ):
            return full_vae_encode(eager_core, value)

    backends: dict[str, Callable[[Any], Any]] = {"eager": eager}
    keepalive: list[Any] = [vae]
    if "compile" in args.backends:
        compiled_encode = torch.compile(
            vae.model.encode,
            mode=args.compile_mode,
            fullgraph=True,
            dynamic=False,
        )

        def compiled(value):
            with torch.inference_mode(), serve_precision_context(
                torch, args.frames, device
            ):
                return full_vae_encode(compiled_encode, value)

        backends["compile"] = compiled
        keepalive.append(compiled_encode)

    if any(name.startswith("trt") for name in args.backends):
        if args.engine is None:
            raise ValueError("--engine is required for trt/trt-graph backends")
        engine = Path(args.engine).expanduser().resolve()
        from vae_trt import StaticVaeTrt

        if "trt" in args.backends:
            trt_runner = StaticVaeTrt(engine, frames=args.frames, device=device)
            backends["trt"] = lambda value: trt_runner(value).clone()
            keepalive.append(trt_runner)
        if "trt-graph" in args.backends:
            graph_runner, graph, replay = _make_trt_graph_runner(
                torch, engine, args.frames, device, video
            )
            backends["trt-graph"] = replay
            keepalive.extend((graph_runner, graph))

    # Always establish eager as the numerical and latency reference, even when
    # the caller requested only an optimized backend.
    ordered = ["eager"] + [name for name in args.backends if name != "eager"]
    results: dict[str, Any] = {}
    outputs: dict[str, Any] = {}
    for name in ordered:
        print(f"[{name}] warmup={args.warmup} iterations={args.iterations}", flush=True)
        output, timing = _benchmark(
            torch,
            backends[name],
            video,
            warmup=args.warmup,
            iterations=args.iterations,
        )
        outputs[name] = output
        results[name] = {"timing": timing}
        print(
            f"[{name}] median={timing['median_ms']:.3f} ms "
            f"min={timing['min_ms']:.3f} max={timing['max_ms']:.3f}",
            flush=True,
        )

    eager_ms = results["eager"]["timing"]["median_ms"]
    for name in ordered:
        metrics = _metrics(torch, outputs["eager"], outputs[name])
        median_ms = results[name]["timing"]["median_ms"]
        results[name]["vs_eager"] = metrics
        results[name]["speedup_vs_eager"] = eager_ms / median_ms
        results[name]["gain_ms_vs_eager"] = eager_ms - median_ms
        print(
            f"[{name}] speedup={eager_ms / median_ms:.3f}x "
            f"relL2={metrics['relative_l2']:.3e} "
            f"maxAbs={metrics['max_abs']:.3e} bit_exact={metrics['bit_exact']}",
            flush=True,
        )

    # Numerical gate across multiple deterministic, distinct inputs.  Clone each
    # result after synchronization because TRT intentionally returns a persistent
    # buffer that the next enqueue overwrites.
    parity_rows: dict[str, list[dict[str, Any]]] = {name: [] for name in ordered}
    for input_index in range(args.parity_inputs):
        input_seed = args.seed + 1000 + input_index
        parity_video = _make_droid_video(
            torch, args.frames, input_seed, device
        )
        eager_output = eager(parity_video)
        torch.cuda.synchronize()
        eager_output = eager_output.clone()
        for name in ordered:
            if name == "eager":
                actual = eager_output
            else:
                actual = backends[name](parity_video)
                torch.cuda.synchronize()
                actual = actual.clone()
            row = _metrics(torch, eager_output, actual)
            row["input_index"] = input_index
            row["seed"] = input_seed
            parity_rows[name].append(row)

    for name in ordered:
        rows = parity_rows[name]
        parity = {
            "inputs": len(rows),
            "max_relative_rmse": max(row["relative_rmse"] for row in rows),
            "max_abs": max(row["max_abs"] for row in rows),
            "max_mean_abs": max(row["mean_abs"] for row in rows),
            "min_cosine": min(row["cosine"] for row in rows),
            "all_finite": all(row["finite"] for row in rows),
            "all_bit_exact": all(row["bit_exact"] for row in rows),
            "per_input": rows,
        }
        results[name]["parity"] = parity
        print(
            f"[{name}] parity n={len(rows)} "
            f"worstRelRMSE={parity['max_relative_rmse']:.3e} "
            f"worstMaxAbs={parity['max_abs']:.3e} "
            f"allFinite={parity['all_finite']}",
            flush=True,
        )

    payload = {
        "kind": "dreamzero_vae_backend_probe",
        "frames": args.frames,
        "input_shape": list(video.shape),
        "dtype": "bfloat16",
        "input_pattern": (
            "f0,f0,f0,f1,f1,f2,f2,f3,f3"
            if args.frames == 9 else "live_frame,zeros_x32"
        ),
        "input_generation": (
            "synthetic_target_resolution_uniform_float; temporal contract only; "
            "does not reproduce uint8 180x320 serving preprocessing"
        ),
        "weights": weight_provenance,
        "engine": str(Path(args.engine).expanduser().resolve()) if args.engine else None,
        "device": torch.cuda.get_device_name(torch.device(device)),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "compile_mode": args.compile_mode if "compile" in args.backends else None,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "parity_inputs": args.parity_inputs,
        "results": results,
        "acceptance_note": (
            "Module-level latent metrics are diagnostic; validate final actions "
            "in the serving simulator before deployment."
        ),
    }
    if args.json_output:
        output_path = Path(args.json_output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"JSON: {output_path}", flush=True)

    violations: dict[str, dict[str, Any]] = {}
    for name, item in results.items():
        parity = item["parity"]
        failures: dict[str, Any] = {}
        if not parity["all_finite"]:
            failures["all_finite"] = False
        if (
            args.max_relative_rmse is not None
            and parity["max_relative_rmse"] > args.max_relative_rmse
        ):
            failures["max_relative_rmse"] = parity["max_relative_rmse"]
        if args.max_abs is not None and parity["max_abs"] > args.max_abs:
            failures["max_abs"] = parity["max_abs"]
        if (
            name != "eager"
            and args.min_speedup is not None
            and item["speedup_vs_eager"] < args.min_speedup
        ):
            failures["speedup_vs_eager"] = item["speedup_vs_eager"]
        if failures:
            violations[name] = failures
    if violations:
        raise RuntimeError(f"VAE backend acceptance failed: {violations}")
    return payload


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Probe fixed-shape BF16 VAE backends.")
    parser.add_argument("--frames", type=int, choices=(9, 33), required=True)
    parser.add_argument(
        "--backends",
        type=_parse_backends,
        default=_parse_backends("eager,compile"),
        help=f"comma-separated subset of {SUPPORTED_BACKENDS}",
    )
    parser.add_argument("--engine", help="static .trt matching --frames")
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
    parser.add_argument(
        "--base-vae-weights",
        help=(
            "diagnostic comparison only: explicit base Wan2.1_VAE.pth; default "
            "loads exact deployed DreamZero-DROID safetensors"
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--compile-mode", default="reduce-overhead")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument(
        "--parity-inputs",
        type=int,
        default=3,
        help="number of distinct deterministic inputs in the numerical gate",
    )
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument("--json-output")
    parser.add_argument(
        "--max-rel-rmse",
        "--max-relative-l2",
        dest="max_relative_rmse",
        type=float,
        help="optional probe failure threshold; final action parity is still required",
    )
    parser.add_argument("--max-abs", type=float, help="optional worst max-abs threshold")
    parser.add_argument(
        "--min-speedup",
        type=float,
        help="optional minimum median speedup versus eager for optimized backends",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.warmup < 1 or args.iterations < 1 or args.parity_inputs < 1:
        raise ValueError(
            "--warmup, --iterations, and --parity-inputs must all be positive"
        )
    for name in ("max_relative_rmse", "max_abs", "min_speedup"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f"--{name.replace('_', '-')} must be finite and nonnegative")
    run_probe(args)


if __name__ == "__main__":
    main()
