#!/usr/bin/env python
"""Dump TRT engine IO tensor shapes/dtypes + per-layer information as JSON.

Layer detail depends on the ProfilingVerbosity the engine was built with
(LAYER_NAMES_ONLY default -> names only; DETAILED -> shapes/tactics per layer).
Either way the IO block gives the authoritative engine-side shape contract.

Usage: python dump_engine_layerinfo.py <engine.trt>   (needs a GPU)
"""
import json
import sys

import tensorrt as trt


def main(path):
    logger = trt.Logger(trt.Logger.WARNING)
    rt = trt.Runtime(logger)
    with open(path, "rb") as f:
        eng = rt.deserialize_cuda_engine(f.read())
    if eng is None:
        raise SystemExit(f"failed to deserialize {path}")

    io = {}
    for i in range(eng.num_io_tensors):
        n = eng.get_tensor_name(i)
        entry = {
            "mode": str(eng.get_tensor_mode(n)).rsplit(".", 1)[-1],
            "dtype": str(eng.get_tensor_dtype(n)).rsplit(".", 1)[-1],
            "shape": [int(d) for d in eng.get_tensor_shape(n)],
        }
        if entry["mode"] == "INPUT":
            try:
                prof = [
                    [int(d) for d in eng.get_tensor_profile_shape(n, 0)[k]]
                    for k in range(3)
                ]
                entry["profile_min_opt_max"] = prof
            except Exception:  # noqa: BLE001
                pass
        io[n] = entry

    out = {"engine": path, "num_layers": eng.num_layers, "io": io}
    try:
        insp = eng.create_engine_inspector()
        info = insp.get_engine_information(trt.LayerInformationFormat.JSON)
        out["layers"] = json.loads(info)
    except Exception as e:  # noqa: BLE001
        out["layers_error"] = f"{type(e).__name__}: {e}"

    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
