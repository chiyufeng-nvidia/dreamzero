"""Graph surgery: make the unified NVFP4 ONNX observation-live.

CONFIRMED 2026-07-09 on the unified export: modelopt's get_onnx_bytes_and_metadata
constant-folds the un-quantized patch_embedding(cat(x,y)).flatten(2).T prefix into a
baked fp32 [1760, 5120] constant REGARDLESS of dynamic batch axes on x/y (golden
job 4417735: obs_live=False, refill relRMSE 0.2256 / layer-0 1.264 — the exact v1
dead-obs signature; backward BFS shows x reaching outputs only via shape edges;
baked constant onnx::Reshape_2431 present). Same conclusion the July sprint reached
for the lnfix refill graph — the export is not fixable from the torch side, so we
do what worked there (surgery_liveinput.py): swap ONLY the baked constant for a
new graph input with the same name/shape/dtype, and compute the token embedding in
torch at serve time (v3 wrapper pattern). Both phases (denoise + refill) flow
through this constant in the unified graph, so one swap makes both live.

Usage:
    python surgery_liveinput_unified.py --in WanModel_unified_nvfp4.onnx \
        --out WanModel_unified_nvfp4_live.onnx
Writes <out>.token with the token input's tensor name.

Adapted for the unified live-input TensorRT graph.
"""
import argparse
import os

import onnx
from onnx import TensorProto, helper


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="src", required=True)
    p.add_argument("--out", dest="dst", required=True)
    p.add_argument("--dims", type=int, nargs=2, default=[1760, 5120])
    args = p.parse_args()

    m = onnx.load(args.src, load_external_data=False)
    g = m.graph
    want = sorted(args.dims)

    target_node, target_out, arr_meta = None, None, None
    for n in g.node:
        if n.op_type != "Constant":
            continue
        for a in n.attribute:
            if a.name == "value":
                dims = list(a.t.dims)
                if sorted(dims) == want or dims == [1] + args.dims:
                    target_node, target_out = n, n.output[0]
                    arr_meta = (dims, a.t.data_type)
    if target_node is None:
        for t in g.initializer:
            dims = list(t.dims)
            if sorted(dims) == want or dims == [1] + args.dims:
                target_out, arr_meta = t.name, (dims, t.data_type)
                g.initializer.remove(t)
                break
    assert target_out is not None, "token-embedding constant not found"
    dims, dtype = arr_meta
    print(f"[surgery] replacing {target_out!r} shape={dims} "
          f"dtype={TensorProto.DataType.Name(dtype)}")

    if target_node is not None:
        g.node.remove(target_node)

    # Same name/shape/dtype so no consumer changes.
    g.input.append(helper.make_tensor_value_info(target_out, dtype, dims))

    consumers = [n.op_type for n in g.node if target_out in n.input]
    print(f"[surgery] new input consumers: {consumers[:8]}")
    assert consumers, "new input has no consumers?!"

    onnx.save(m, args.dst)
    with open(args.dst + ".token", "w") as f:
        f.write(target_out)
    print(f"[surgery] wrote {args.dst} (+.token)")
    print(f"[surgery] runtime graph inputs now include: {target_out!r} {dims}")
    # External-data refs are relative names; the .onnx_data / per-tensor files in
    # the SAME directory keep working for the new proto.
    src_dir = os.path.dirname(os.path.abspath(args.src))
    dst_dir = os.path.dirname(os.path.abspath(args.dst))
    if src_dir != dst_dir:
        print(f"[surgery] WARNING: dst dir differs from src dir — external data "
              f"files must be present in {dst_dir}")


if __name__ == "__main__":
    main()
