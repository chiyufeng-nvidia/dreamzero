"""Build the unified NVFP4 TRT engine (denoise + KV refill, ONE weight set).

Build recipe for the validated unified engine:
  * TRT 10.x: weakly-typed network + FP16/BF16/FP8 BuilderFlags (trtexec
    production parity). STRONGLY_TYPED fails type validation on the fp32
    DQ-scale intermediates, and missing precision flags is the sole cause of
    every Myelin "no tactics ... fc" build failure in the July saga.
  * TRT 11: strongly-typed required (--strongly-typed), precision flags removed.
  * Never VERSION_COMPATIBLE (excludes the FP4 tactic class entirely).

Profiles: kv_cache_packed dim[3] is the dynamic cache-prefix axis.
  --kv-min 880  (default) current production band.  All current wrappers serve
                two-frame passes only; seed/window-reset refill remains eager.
  --kv-min 0    legacy experiment only.  It does not make the current wrappers
                serve the one-frame seed path and should not be described as a
                fully unified deployment.

Adapted for the portable DreamZero study workflow.
"""
import argparse
import os
import sys
import time

import tensorrt as trt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    ACTION_DIM, ACTION_HORIZON, CLIP_DIM, CLIP_TOKENS, CONTEXT_DIM, CONTEXT_LEN,
    DEFAULT_CKPT, DIM, FRAME_SEQLEN, FREQ_DIM, H_LATENT, HEAD_DIM, IN_CHANNELS,
    KV_ENGINE_MAX, KV_OPT_2FRAME, NUM_HEADS, NUM_LAYERS, REG_LEN, STATE_DIM,
    W_LATENT, Y_CHANNELS,
)


def build(onnx_path: str, engine_path: str, workspace_gib: int = 64,
          strongly_typed: bool = False, precision_flags: bool = True,
          kv_min: int = FRAME_SEQLEN, kv_opt: int = KV_OPT_2FRAME,
          kv_max: int = KV_ENGINE_MAX) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(engine_path)), exist_ok=True)

    logger = trt.Logger(trt.Logger.VERBOSE)
    trt.init_libnvinfer_plugins(logger, "")
    builder = trt.Builder(logger)

    net_flags = (1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)) if strongly_typed else 0
    network = builder.create_network(net_flags)
    parser = trt.OnnxParser(network, logger)

    print(f"TRT {trt.__version__}  |  parsing ONNX: {onnx_path}", flush=True)
    with open(onnx_path, "rb") as f:
        onnx_bytes = f.read()
    ok = parser.parse(onnx_bytes, path=onnx_path)
    if not ok:
        for i in range(parser.num_errors):
            print(f"  Parse error {i}: {parser.get_error(i)}", flush=True)
        raise RuntimeError("ONNX parse failed — see errors above.")

    print(f"Network: {network.num_layers} layers, {network.num_inputs} inputs, "
          f"{network.num_outputs} outputs", flush=True)
    for i in range(network.num_outputs):
        out = network.get_output(i)
        print(f"  Output {i}: {out.name!r:30s} shape={out.shape} dtype={out.dtype}", flush=True)

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gib * (1 << 30))
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    print(f"Workspace: {workspace_gib} GiB | strongly_typed={strongly_typed} "
          f"| precision_flags={precision_flags}", flush=True)
    if precision_flags:
        if strongly_typed:
            raise RuntimeError("precision flags and STRONGLY_TYPED are mutually exclusive")
        for fl in ("FP16", "BF16", "FP8"):
            if hasattr(trt.BuilderFlag, fl):
                config.set_flag(getattr(trt.BuilderFlag, fl))
        print("precision flags set: FP16+BF16+FP8 (trtexec-production parity)", flush=True)

    fixed = lambda shp: (shp, shp, shp)  # noqa: E731
    PROFILES = {
        "x":               fixed((1, IN_CHANNELS, 2, H_LATENT, W_LATENT)),
        "y":               fixed((1, Y_CHANNELS, 2, H_LATENT, W_LATENT)),
        "timestep":        fixed((1, 2)),
        "context":         fixed((1, CONTEXT_LEN, CONTEXT_DIM)),
        "clip_feature":    fixed((1, CLIP_TOKENS, CLIP_DIM)),
        "action":          fixed((1, ACTION_HORIZON, ACTION_DIM)),
        "timestep_action": fixed((1, ACTION_HORIZON)),
        "state":           fixed((1, 1, STATE_DIM)),
        "kv_cache_packed": (
            (NUM_LAYERS, 2, 1, kv_min, NUM_HEADS, HEAD_DIM),
            (NUM_LAYERS, 2, 1, kv_opt, NUM_HEADS, HEAD_DIM),
            (NUM_LAYERS, 2, 1, kv_max, NUM_HEADS, HEAD_DIM),
        ),
        # v6 dynamic-register graph: L=0 serves refill (exact action=None
        # semantics), L=REG_LEN serves denoise. Only consulted when the ONNX
        # declares these inputs dynamic.
        "action_register": (
            (1, 0, DIM), (1, REG_LEN, DIM), (1, REG_LEN, DIM),
        ),
        "freqs_register": (
            (0, HEAD_DIM), (REG_LEN, HEAD_DIM), (REG_LEN, HEAD_DIM),
        ),
        "t_emb_flat": (
            (2 * FRAME_SEQLEN, FREQ_DIM),
            (2 * FRAME_SEQLEN + REG_LEN, FREQ_DIM),
            (2 * FRAME_SEQLEN + REG_LEN, FREQ_DIM),
        ),
    }
    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        print(f"  Input {i}: {inp.name!r:20s} shape={tuple(inp.shape)} dtype={inp.dtype}", flush=True)
        if any(d < 0 for d in inp.shape):
            if inp.name not in PROFILES:
                raise RuntimeError(f"dynamic input {inp.name!r} has no optimization profile")
            mn, op, mx = PROFILES[inp.name]
            profile.set_shape(inp.name, mn, op, mx)
            print(f"    -> profile min={mn} opt={op} max={mx}", flush=True)
    config.add_optimization_profile(profile)

    print(f"\nBuilding unified NVFP4 engine (kv band {kv_min}/{kv_opt}/{kv_max}) ...", flush=True)
    t0 = time.time()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("Engine build returned None — check TRT VERBOSE logs above.")

    with open(engine_path, "wb") as f:
        f.write(serialized)
    size_gib = os.path.getsize(engine_path) / (1 << 30)
    print(f"\nEngine saved: {engine_path} ({size_gib:.2f} GiB)", flush=True)
    print(f"BUILD_TIME_S={time.time() - t0:.0f}", flush=True)
    print(f"TRT_VERSION={trt.__version__}", flush=True)

    parser.__del__()
    network.__del__()
    builder.__del__()


def main():
    ap = argparse.ArgumentParser(description="Build the unified NVFP4 TRT engine.")
    ap.add_argument("--onnx-path",
                    default=os.path.join(DEFAULT_CKPT, "tensorrt", "unified",
                                         "WanModel_unified_nvfp4.onnx"))
    ap.add_argument("--engine-path",
                    default=os.path.join(DEFAULT_CKPT, "tensorrt", "unified",
                                         "WanModel_unified_nvfp4.trt"))
    ap.add_argument("--workspace-gib", type=int, default=64)
    ap.add_argument("--strongly-typed", action="store_true",
                    help="TRT >= 11 only; mutually exclusive with precision flags")
    ap.add_argument("--no-precision-flags", action="store_true",
                    help="drop FP16+BF16+FP8 builder flags (NOT recommended on TRT 10)")
    ap.add_argument("--kv-min", type=int, default=FRAME_SEQLEN,
                    help="880 = current production band (seed stays eager); "
                         "0 = legacy profile experiment only")
    ap.add_argument("--kv-opt", type=int, default=KV_OPT_2FRAME)
    ap.add_argument("--kv-max", type=int, default=KV_ENGINE_MAX)
    args = ap.parse_args()
    build(args.onnx_path, args.engine_path, args.workspace_gib,
          strongly_typed=args.strongly_typed,
          precision_flags=not args.no_precision_flags and not args.strongly_typed,
          kv_min=args.kv_min, kv_opt=args.kv_opt, kv_max=args.kv_max)


if __name__ == "__main__":
    main()
