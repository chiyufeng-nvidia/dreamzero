"""NVFP4-quantize the DiT and export the UNIFIED ONNX (denoise + new-KV output).

One graph serves both phases:
  inputs : x, timestep, context, kv_cache_packed, y, clip_feature,
           action, timestep_action, state
  outputs: video_noise_pred, action_noise_pred, new_kv_packed [40,2,B,1760,40,128]

Recipe (the choices below are required by the validated refill export):
  * list-format quant_cfg with '*: enable=False' FIRST (dict-format NVFP4_DEFAULT_CONFIG
    sorts '*' last and silently disables everything — the zero-Q/DQ bug).
  * '*norm*' deny rule LAST (lnfix): the production denoise engine has ZERO
    LayerNorm/RMSNorm input quantizers; the un-denied config sweeps in 121 of them.
  * patch_embedding excluded (production parity; also the v1 constant-folding victim).
  * x/y get a dynamic batch axis so export_to_onnx_fp4 cannot constant-fold the
    un-quantized patch_embedding(cat(x,y)) prefix into a baked initializer — the
    v1 'observation-blind engine' fiasco. The post-export LIVENESS AUDIT hard-fails
    if any input feeds only Shape nodes.
  * Real-data calibration via lazy_joint_forward_causal (--dataset-path) strongly
    recommended; the v1 engine was calibrated on random dummies and it showed.

Run in the configured DreamZero GPU environment with no pre-built engines armed:
    ENABLE_TENSORRT=true torchrun --standalone --nproc_per_node=1 \
        quantize_export_unified.py --model-path "$DREAMZERO_CHECKPOINT" \
        [--dataset-path "$CALIBRATION_DATASET" --num-calibration-trajs 2]

Adapted for the portable DreamZero study workflow.
"""
import argparse
import logging
import os
import sys

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

if os.getenv("ENABLE_TENSORRT", "").lower() != "true":
    print("ERROR: export ENABLE_TENSORRT=true before running.", file=sys.stderr)
    sys.exit(1)

import common  # noqa: F401
from common import (
    ACTION_DIM, ACTION_HORIZON, CLIP_DIM, CLIP_TOKENS, CONTEXT_DIM, CONTEXT_LEN,
    DEFAULT_CKPT, H_LATENT, HEAD_DIM, IN_CHANNELS, KV_OPT_2FRAME, NUM_HEADS,
    NUM_LAYERS, STATE_DIM, W_LATENT, Y_CHANNELS,
)
from forward_unified_v2 import (attach_unified_v3_forward, attach_refill_v5_forward,
                                attach_unified_v6_forward, v6_attn_patch,
                                make_freqs_register, make_action_register,
                                compute_freq_inputs, make_t_emb, make_t_emb_video, GRID)

import modelopt.torch.quantization as mtq

from groot.vla.data.schema import EmbodimentTag
from groot.vla.model.n1_5.sim_policy import GrootSimPolicy

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# List format: '*: enable=False' first (deny-all baseline), specific rules override
# via last-match-wins, '*norm*' deny LAST so no norm input quantizers survive (lnfix).
NVFP4_UNIFIED_CONFIG = {
    "algorithm": "max",
    "quant_cfg": [
        {"quantizer_name": "*", "enable": False},
        {"quantizer_name": "*weight_quantizer",
         "cfg": {"num_bits": (2, 1), "axis": None,
                 "block_sizes": {-1: 16, "scale_bits": (4, 3), "type": "dynamic"}},
         "enable": True},
        {"quantizer_name": "*input_quantizer",
         "cfg": {"num_bits": (2, 1), "axis": None,
                 "block_sizes": {-1: 16, "scale_bits": (4, 3), "type": "dynamic"}},
         "enable": True},
        {"quantizer_name": "*output_quantizer", "enable": False},
        {"quantizer_name": "*patch_embedding*", "enable": False},
        # lnfix: production denoise engine has zero norm quantizers.
        {"quantizer_name": "*norm*", "enable": False},
    ],
}

INPUT_NAMES = ["x_embedded", "t_emb_flat", "context", "kv_cache_packed", "clip_feature",
               "action", "timestep_action", "state",
               "freqs", "freqs_action_slice", "freqs_state_slice"]
OUTPUT_NAMES = ["video_noise_pred", "action_noise_pred", "new_kv_packed"]


def make_refill_v5_test_inputs(dit, device="cuda", dtype=torch.bfloat16, kv_len=1760):
    """v5 refill-only inputs (exact action=None semantics)."""
    B = 1
    csf = kv_len // 880
    freqs, _, _ = compute_freq_inputs(dit, csf, device)
    timestep = torch.zeros(B, 2, device=device)   # refill always runs at t=0; liveness
    # of t is structural (input->Gemm), not value-dependent, so zeros are safe here
    # ONLY because t_emb is computed HOST-side (nothing left to fold in-graph).
    t_emb = make_t_emb_video(dit, timestep)
    return (
        torch.randn(B, 5120, 2, 22, 40, dtype=dtype, device=device),
        t_emb,
        torch.randn(B, CONTEXT_LEN, CONTEXT_DIM, dtype=dtype, device=device),
        torch.zeros(NUM_LAYERS, 2, B, kv_len, NUM_HEADS, HEAD_DIM, dtype=dtype, device=device),
        torch.randn(B, CLIP_TOKENS, CLIP_DIM, dtype=dtype, device=device),
        freqs,
    )


def make_unified_v6_test_inputs(dit, device="cuda", dtype=torch.bfloat16, kv_len=1760):
    """v6 trace inputs: registers PRESENT (L=25, random values — the traced graph
    must carry the register ops; L becomes dynamic via dynamic_axes) at true
    csf=2 positions. The engine serves refill by feeding L=0 at runtime."""
    from common import ACTION_HORIZON as AH, NUM_STATE_PER_BLOCK as NS
    B = 1
    csf = kv_len // 880
    freqs, freqs_register = make_freqs_register(dit, csf, device)
    timestep = torch.rand(B, 2, device=device) * 900 + 50
    timestep_action = torch.rand(B, AH, device=device) * 900 + 50
    t_emb = make_t_emb(dit, timestep, timestep_action)
    action_register = torch.randn(B, AH + NS, dit.dim, dtype=dtype, device=device)
    return (
        torch.randn(B, 5120, 2, 22, 40, dtype=dtype, device=device),   # x_embedded
        t_emb,
        torch.randn(B, CONTEXT_LEN, CONTEXT_DIM, dtype=dtype, device=device),
        torch.zeros(NUM_LAYERS, 2, B, kv_len, NUM_HEADS, HEAD_DIM, dtype=dtype, device=device),
        torch.randn(B, CLIP_TOKENS, CLIP_DIM, dtype=dtype, device=device),
        action_register,
        freqs,
        freqs_register,
    )


def make_unified_test_inputs(dit, device="cuda", dtype=torch.bfloat16, kv_len=1760):
    """v2 inputs. kv_len=1760 -> true csf=2 -> register idx 0 (trace-consistent)."""
    B = 1
    csf = kv_len // 880
    freqs, fa, fs = compute_freq_inputs(dit, csf, device)
    # v3: the video-timestep in-graph path folds even with random trace values
    # (export 4464495) -> the WHOLE time sinusoid is computed host-side.
    timestep = torch.rand(B, 2, device=device) * 900 + 50
    timestep_action = torch.rand(B, ACTION_HORIZON, device=device) * 900 + 50
    t_emb = make_t_emb(dit, timestep, timestep_action)
    return (
        torch.randn(B, 5120, 2, 22, 40, dtype=dtype, device=device),   # x_embedded
        t_emb,
        torch.randn(B, CONTEXT_LEN, CONTEXT_DIM, dtype=dtype, device=device),
        torch.zeros(NUM_LAYERS, 2, B, kv_len, NUM_HEADS, HEAD_DIM, dtype=dtype, device=device),
        torch.randn(B, CLIP_TOKENS, CLIP_DIM, dtype=dtype, device=device),
        torch.randn(B, ACTION_HORIZON, ACTION_DIM, dtype=dtype, device=device),
        timestep_action.to(dtype),
        torch.randn(B, 1, STATE_DIM, dtype=dtype, device=device),
        freqs, fa, fs,
    )


def _make_dummy_forward_loop():
    def forward_loop(model):
        # Call the unified method directly — model.forward stays ORIGINAL during
        # calibration (replacing it breaks any code path that calls model(...) with
        # the standard signature, e.g. the real-data loop below; the original
        # sprint script had this bug, which is why its --dataset-path mode never
        # actually worked and v1 shipped calibrated on dummies).
        attach_unified_v3_forward(model)
        for _ in range(16):
            inputs = make_unified_test_inputs(model)
            with torch.no_grad():
                model._forward_inference_trt_unified_v3(*inputs)
    return forward_loop




def _slice_video_frames(obs, n_frames):
    """Serve parity: the AR wrapper sends 1 frame on the first call and the LAST
    4 buffered frames afterwards (FRAMES_PER_CHUNK). Dataset step windows carry
    ~25 frames, which the steady-refill frame-count logic cannot digest
    (repeat_factor = 2 // (25//4) = 0 -> empty VAE input; job 4525962)."""
    for k in list(obs.keys()):
        if str(k).startswith("video.") and hasattr(obs[k], "shape") and obs[k].ndim >= 3:
            obs[k] = obs[k][-n_frames:]
    return obs

def _make_dataset_forward_loop(policy, dataset_path: str, num_trajs: int = 2):
    """Real-data calibration: run the closed-loop causal path for a few chunks so
    the observers see production activation distributions (both denoise and refill
    invocations go through _forward_inference and hence the attached quantizers)."""
    from groot.vla.data.dataset.lerobot import LeRobotSingleDataset
    from tianshou.data import Batch

    def forward_loop(model):
        logger.info("Calibration: %d trajectories from %s", num_trajs, dataset_path)
        dataset = LeRobotSingleDataset(
            dataset_path=dataset_path,
            modality_configs=policy.modality_configs,
            embodiment_tag=policy.embodiment_tag,
            video_backend="torchvision_av",
            video_backend_kwargs=None,
            transforms=None,
            use_global_metadata=False,
        )
        action_horizon = policy.trained_model.action_head.action_horizon
        num_frame_per_block = policy.trained_model.action_head.num_frame_per_block

        for traj_id in range(min(num_trajs, len(dataset.trajectory_lengths))):
            logger.info("Calibration traj %d/%d", traj_id + 1, num_trajs)
            traj_len = int(dataset.trajectory_lengths[traj_id])
            for ci, step in enumerate(range(0, min(traj_len, 5 * action_horizon),
                                            action_horizon)):
                indices = {
                    k: np.clip(v + step, 0, traj_len - 1)
                    for k, v in dataset.delta_indices.items()
                }
                obs = dataset.get_step_data(traj_id, indices)
                obs = _slice_video_frames(obs, 1 if ci == 0 else 4)
                batch = Batch(obs=obs)
                dist.barrier()
                with torch.no_grad():
                    # No latent loopback: serve parity (refill = VAE(real frames);
                    # the deployed server never passes latent_video).
                    result_batch, video_pred = policy.lazy_joint_forward_causal(batch)
                dist.barrier()
            ah = policy.trained_model.action_head
            ah.current_start_frame = 0
            ah.kv_cache1 = ah.kv_cache_neg = ah.crossattn_cache = ah.crossattn_cache_neg = None

    return forward_loop


def liveness_audit(onnx_path: str, expect_dynamic=None) -> None:
    """Hard-fail on observation-blindness.

    Two checks (both needed — golden job 4417735 proved the one-hop check alone is
    insufficient: modelopt bakes patch_embedding(cat(x,y)).flatten.T into a fp32
    [1760,5120] constant REGARDLESS of dynamic axes, while x still reaches the
    outputs through shape edges):
      1. VALUE-reachability: backward BFS from outputs that does NOT traverse
         through Shape nodes — every runtime input must be a value-ancestor.
      2. Baked-token-constant scan: any Constant/initializer with dims
         {1760, 5120} means the token embedding got folded -> surgery required
         (surgery_liveinput_unified.py) before building.
    """
    import onnx
    m = onnx.load(onnx_path, load_external_data=False)
    g = m.graph
    out_names = [o.name for o in g.output]
    print(f"[liveness] outputs: {out_names}", flush=True)
    # KV output = named, or the LAST positional output (out.2 in the 3-output
    # unified graph, out.1 in the 2-output refill-only graph).
    if not ("new_kv_packed" in out_names
            or (out_names and out_names[-1] in ("out.1", "out.2"))):
        raise RuntimeError(f"LIVENESS AUDIT FAILED: no KV output found in {out_names}")

    # 1. value-reachability (Shape nodes are barriers: their outputs carry only dims).
    # Nodes inside If/Loop/Scan subgraphs are included recursively, and If outputs
    # are connected to their branch-subgraph outputs — top-level-only maps produce
    # FALSE NEGATIVES for paths through control flow (found 2026-07-10: the e0/time
    # path runs through an If; exports 4464495/4467106 were wrongly failed).
    def all_nodes(graph):
        for n in graph.node:
            yield n
            for a in n.attribute:
                if a.type == onnx.AttributeProto.GRAPH:
                    yield from all_nodes(a.g)
                elif a.type == onnx.AttributeProto.GRAPHS:
                    for sub in a.graphs:
                        yield from all_nodes(sub)
    producer = {}
    extra_edges = {}
    for n in all_nodes(g):
        for o in n.output:
            producer[o] = n
        if n.op_type in ("If", "Loop", "Scan"):
            subs = [a.g for a in n.attribute if a.type == onnx.AttributeProto.GRAPH]
            for i, o in enumerate(n.output):
                edges = extra_edges.setdefault(o, [])
                for sub in subs:
                    if i < len(sub.output):
                        edges.append(sub.output[i].name)
    from collections import deque
    ancestors = set(out_names)
    frontier = deque(out_names)
    seen = set()
    while frontier:
        t = frontier.popleft()
        for extra in extra_edges.get(t, []):
            if extra not in ancestors:
                ancestors.add(extra)
                frontier.append(extra)
        n = producer.get(t)
        if n is None or id(n) in seen:
            continue
        seen.add(id(n))
        if n.op_type == "Shape":
            continue  # value flow stops here; only dims pass through
        for i in n.input:
            if i not in ancestors:
                ancestors.add(i)
                frontier.append(i)
    runtime_inputs = [i.name for i in g.input
                      if not i.name.endswith(("_f4", "_f8_scale", "_f32_scale", "scale"))
                      and "weight" not in i.name and "bias" not in i.name]
    dead = [ri for ri in runtime_inputs if ri not in ancestors]
    for ri in runtime_inputs:
        print(f"[liveness] input {ri!r}: value_ancestor_of_outputs={ri in ancestors}",
              flush=True)
    if dead:
        raise RuntimeError(
            f"LIVENESS AUDIT FAILED: inputs {dead} do not VALUE-reach the outputs "
            f"(shape-only influence). Run surgery_liveinput_unified.py.")

    # 2. baked token-embedding constant scan
    baked = []
    for n in g.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value" and sorted(a.t.dims) == [1760, 5120]:
                    baked.append(n.output[0])
    for t in g.initializer:
        if sorted(t.dims) == [1760, 5120]:
            baked.append(t.name)
    if baked:
        raise RuntimeError(
            f"LIVENESS AUDIT FAILED: baked [1760,5120] token-embedding constant(s) "
            f"{baked} — modelopt folded the patch_embedding prefix. Run "
            f"surgery_liveinput_unified.py on this ONNX, then build the _live graph.")

    # 3. dynamic-axis survival: torch.onnx can warn-and-drop a dynamic_axes entry;
    # a v6 graph whose register axis came out STATIC builds fine as a denoise-only
    # engine and dies on the first L=0 set_input_shape — a full GPU cycle late
    # (adversarial review 2026-07-13). dim_param set == the axis stayed symbolic.
    if expect_dynamic:
        by_name = {i.name: i for i in g.input}
        bad = []
        for name, dim in expect_dynamic:
            vi = by_name.get(name)
            if vi is None:
                bad.append(f"{name} (input missing entirely)")
                continue
            d = vi.type.tensor_type.shape.dim[dim]
            if not d.dim_param:
                bad.append(f"{name}[dim {dim}] static={d.dim_value}")
            else:
                print(f"[liveness] dynamic axis ok: {name}[{dim}]={d.dim_param!r}", flush=True)
        if bad:
            raise RuntimeError(
                f"LIVENESS AUDIT FAILED: declared dynamic axes did not survive "
                f"export: {bad}")
    print("[liveness] AUDIT PASSED", flush=True)


def quantize_and_export(policy, onnx_path: str, dataset_path=None, num_trajs=2,
                        refill_only=False, unified_v6=False) -> str:
    if refill_only and unified_v6:
        raise ValueError("--refill-only and --unified-v6 are exclusive")
    dit_model = policy.trained_model.action_head.model
    attach_unified_v3_forward(dit_model)
    attach_refill_v5_forward(dit_model)
    attach_unified_v6_forward(dit_model)

    # NOTE: model.forward stays ORIGINAL through quantization/calibration. All
    # quantizers in NVFP4_UNIFIED_CONFIG are dynamic (runtime block scales), so
    # calibration only needs to exercise the modules; the unified signature is
    # installed just before export_to_onnx_fp4 (which is when tracing happens).

    if dataset_path:
        fwd_loop = _make_dataset_forward_loop(policy, dataset_path, num_trajs)
    else:
        logger.warning("No --dataset-path: calibrating on random dummy inputs "
                       "(v1 lesson: real data strongly recommended).")
        fwd_loop = _make_dummy_forward_loop()

    logger.info("Applying NVFP4 quantization (lnfix config) ...")
    policy.trained_model.action_head.model = mtq.quantize(
        dit_model, NVFP4_UNIFIED_CONFIG, forward_loop=fwd_loop
    )
    mtq.print_quant_summary(policy.trained_model.action_head.model)

    dit_model = policy.trained_model.action_head.model
    attach_unified_v3_forward(dit_model)
    attach_refill_v5_forward(dit_model)
    attach_unified_v6_forward(dit_model)
    if refill_only:
        dit_model.forward = dit_model._forward_inference_trt_refill_v5
    elif unified_v6:
        dit_model.forward = dit_model._forward_inference_trt_unified_v6
    else:
        dit_model.forward = dit_model._forward_inference_trt_unified_v3
    dit_model.to(torch.float16)
    dit_model.eval()

    if refill_only:
        test_inputs = make_refill_v5_test_inputs(dit_model, dtype=torch.float16)
    elif unified_v6:
        test_inputs = make_unified_v6_test_inputs(dit_model, dtype=torch.float16)
    else:
        test_inputs = make_unified_test_inputs(dit_model, dtype=torch.float16)

    # x_embedded/freqs are INPUTS by construction (nothing left to fold); only
    # kv length is dynamic. new_kv_packed is static 1760.
    dynamic_axes = {
        "kv_cache_packed": {3: "prev_kv_len"},
    }
    if unified_v6:
        # register length L (0 at refill / 25 at denoise) + the flat token axis
        # of the host-side time sinusoid (B*(1760+L)).
        dynamic_axes.update({
            "action_register": {1: "reg_len"},
            "freqs_register": {0: "reg_len"},
            "t_emb_flat": {0: "flat_tokens"},
        })

    from groot.control.tensorrt_utils import export_to_onnx_fp4
    onnx_dir = os.path.dirname(os.path.abspath(onnx_path))
    os.makedirs(onnx_dir, exist_ok=True)

    # export_to_onnx_fp4 writes <dir>/<ClassName>.onnx (+ <ClassName>.onnx_data —
    # SHARED by every proto in the dir; export each mode/variant into its OWN dir).
    produced = os.path.join(onnx_dir, f"{type(dit_model).__name__}.onnx")
    if produced != os.path.abspath(onnx_path) and os.path.exists(produced):
        # a stale intermediate from an aborted run must not get promoted as fresh
        os.remove(produced)
        logger.info("Removed stale intermediate %s", produced)

    logger.info("Exporting unified NVFP4 ONNX to: %s", onnx_path)
    if unified_v6:
        # length-agnostic self-attention (no baked 1785/-25) for the dynamic
        # register axis; instance patch, applied for the trace only.
        with v6_attn_patch(dit_model):
            export_to_onnx_fp4(dit_model, test_inputs, onnx_path, dynamic_axes=dynamic_axes)
    else:
        export_to_onnx_fp4(dit_model, test_inputs, onnx_path, dynamic_axes=dynamic_axes)

    # export_to_onnx_fp4 SWALLOWS exceptions (prints + returns None) — hard-fail
    # here rather than auditing/renaming a nonexistent or stale file.
    audit_target = produced if produced != os.path.abspath(onnx_path) else onnx_path
    if not os.path.exists(audit_target):
        raise RuntimeError(
            f"export produced no ONNX at {audit_target} — export_to_onnx_fp4 "
            f"swallows exceptions; the real error is in the log above.")

    # AUDIT BEFORE RENAME: a failed audit must never leave a final-named ONNX
    # (the sbatch skip-if-exists branch would build it unaudited on resubmit).
    expect_dynamic = [("kv_cache_packed", 3)]
    if unified_v6:
        expect_dynamic += [("action_register", 1), ("freqs_register", 0),
                           ("t_emb_flat", 0)]
    liveness_audit(audit_target, expect_dynamic=expect_dynamic)

    if audit_target != os.path.abspath(onnx_path):
        os.rename(audit_target, onnx_path)
        logger.info("Renamed %s -> %s", audit_target, onnx_path)
    logger.info("Unified NVFP4 ONNX exported + audited: %s", onnx_path)
    return onnx_path


def main():
    ap = argparse.ArgumentParser(description="NVFP4-quantize DiT and export unified ONNX.")
    ap.add_argument("--model-path", default=DEFAULT_CKPT)
    ap.add_argument("--onnx-path", default=None)
    ap.add_argument("--dataset-path", default=None)
    ap.add_argument("--num-calibration-trajs", type=int, default=2)
    ap.add_argument("--refill-only", action="store_true",
                    help="export the v5 refill-only graph (exact action=None semantics) "
                         "for the DUAL-engine arm")
    ap.add_argument("--unified-v6", action="store_true",
                    help="export the v6 dynamic-register graph (ONE engine, exact "
                         "semantics both phases; register length 0..25 at runtime). "
                         "Run semantic_probe --v6 FIRST.")
    args = ap.parse_args()

    if args.onnx_path is None:
        default_name = ("WanModel_refill_v5.onnx" if args.refill_only
                        else "WanModel_unified_v6dynreg.onnx" if args.unified_v6
                        else "WanModel_unified_nvfp4.onnx")
        args.onnx_path = os.path.join(
            args.model_path, "tensorrt", "unified", default_name)

    # Calibration must run eager — pre-built engines make the observers blind.
    for _k in ("LOAD_TRT_ENGINE", "LOAD_REFILL_TRT_ENGINE", "LOAD_REFILL_NVFP4_ENGINE",
               "DZ_UNIFIED_ENGINE", "DZ_DUAL_REFILL_ENGINE", "DZ_UNIFIED_V6_ENGINE"):
        dropped = os.environ.pop(_k, None)
        if dropped:
            logger.info("Cleared %s (must run eager for calibration)", _k)

    # Serve-parity dynamo limits: real-data calibration replays the UniPC step
    # kernels, which recompile past the default cap (job 4528242).
    _dynamo = torch._dynamo.config
    for _attr, _v in (("cache_size_limit", 1000), ("recompile_limit", 800),
                      ("accumulated_cache_size_limit", 1000),
                      ("accumulated_recompile_limit", 2000)):
        if hasattr(_dynamo, _attr):
            setattr(_dynamo, _attr, _v)

    dist.init_process_group("nccl")
    torch.cuda.set_device(dist.get_rank())
    mesh = init_device_mesh("cuda", (dist.get_world_size(),), mesh_dim_names=("ip",))

    logger.info("Loading DreamZero from: %s", args.model_path)
    policy = GrootSimPolicy(
        embodiment_tag=EmbodimentTag("oxe_droid"),
        model_path=args.model_path,
        device="cuda",
        device_mesh=mesh,
    )
    quantize_and_export(policy, args.onnx_path, args.dataset_path,
                        args.num_calibration_trajs, refill_only=args.refill_only,
                        unified_v6=args.unified_v6)


if __name__ == "__main__":
    main()
