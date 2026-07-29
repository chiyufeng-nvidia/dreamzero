"""Extract DiT-block layer traces (weights / input activations / outputs) for
numerical-distribution studies, covering BOTH inference phases:

  refill  — KV-cache refill forward (clean latents, t=0, action=None)
  denoise — ladder forwards (noisy latents + action register, ladder timesteps)

Two drive modes:
  direct  (default)  synthetic inputs via semantic_probe.make_inputs; explicit
                     phase-tagged _forward_inference calls; runs immediately,
                     no dataset needed. Denoise timesteps = the REAL deployed
                     ladder values (UniPC 16 steps, shift 5.0, mask [0,1,4,9]).
  dataset            replays a DROID LeRobot trajectory through the true serving
                     path (lazy_joint_forward_causal); phases auto-tagged by
                     wrapping WANPolicyHead._run_diffusion_steps. Realistic
                     activation distributions (use once data is staged).

Run in the configured DreamZero GPU environment (bf16 eager, no TRT engines):
    ENABLE_TENSORRT=true torchrun --standalone --nproc_per_node=1 \
        extract_dit_traces.py --model-path "$DREAMZERO_CHECKPOINT" --out-dir "$OUT" \
        [--mode dataset --dataset-path "$CALIBRATION_DATASET" --chunks 5]

Then: python analyze_traces.py --trace-dir $OUT --fig-dir $OUT/figures
"""
import argparse
import os
import random
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_STUDY = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_STUDY, "kv_refill_nvfp4"))

import common  # noqa: F401,E402  (kv_refill_nvfp4/common.py: DZ repo sys.path bootstrap)
from common import (  # noqa: E402
    ACTION_DIM, ACTION_HORIZON, DEFAULT_CKPT, FRAME_SEQLEN, STATE_DIM,
)

if os.getenv("ENABLE_TENSORRT", "").lower() != "true":
    print("ERROR: export ENABLE_TENSORRT=true before running.", file=sys.stderr)
    sys.exit(1)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from torch.distributed.device_mesh import init_device_mesh  # noqa: E402

from tracer import TraceRecorder  # noqa: E402

LADDER_STEP_INDICES = [0, 1, 4, 9]   # NUM_DIT_STEPS=4 mask positions


def ladder_timesteps(device):
    """The deployed 4-forward ladder's actual timestep values (UniPC, shift 5)."""
    from groot.vla.model.dreamzero.modules.flow_unipc_multistep_scheduler import (
        FlowUniPCMultistepScheduler,
    )
    s = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1,
                                    use_dynamic_shifting=False)
    s.set_timesteps(16, device=device, shift=5.0)
    return [int(s.timesteps[i].item()) for i in LADDER_STEP_INDICES]


@torch.no_grad()
def run_direct(policy, rec, kv_len, seed):
    from semantic_probe import make_inputs
    dit = policy.trained_model.action_head.model
    device = next(dit.parameters()).device
    dtype = next(dit.parameters()).dtype
    seq_len = 2 * FRAME_SEQLEN

    x, y, context, clip_feature, kv, t0 = make_inputs(kv_len, device, dtype, seed)

    # ── refill forward (clean latents, t=0, no action register) ──────────────
    rec.set_context(phase="refill", chunk=0, step=0, timestep=0, raw=True,
                    sample_index=0, trajectory_index=None,
                    trajectory_step=None, cfg_role="unknown")
    rec.enabled = True
    _, _, updated = dit._forward_inference(
        x=x, timestep=t0, context=context, seq_len=seq_len,
        kv_cache=[t.clone() for t in kv], crossattn_cache=None,
        y=y, clip_feature=clip_feature, action=None, timestep_action=None, state=None,
        current_start_frame=kv_len // FRAME_SEQLEN,
    )
    rec.enabled = False

    # ── denoise ladder forwards (noisy latents + action register) ────────────
    g = torch.Generator(device="cpu").manual_seed(seed + 777)
    x_noisy = torch.randn(x.shape, generator=g, dtype=torch.float32).to(device, dtype)
    action = torch.randn(1, ACTION_HORIZON, ACTION_DIM, generator=g,
                         dtype=torch.float32).to(device, dtype)
    state = torch.randn(1, 1, STATE_DIM, generator=g,
                        dtype=torch.float32).to(device, dtype)
    for si, tval in enumerate(ladder_timesteps(device)):
        t = torch.full((1, 2), tval, dtype=torch.int64, device=device)
        ta = torch.full((1, ACTION_HORIZON), tval, dtype=torch.int64, device=device)
        rec.set_context(phase="denoise", chunk=0, step=si, timestep=tval,
                        raw=(si in (0, len(LADDER_STEP_INDICES) - 1)),
                        sample_index=0, trajectory_index=None,
                        trajectory_step=None, cfg_role="unknown")
        rec.enabled = True
        dit._forward_inference(
            x=x_noisy, timestep=t, context=context, seq_len=seq_len,
            kv_cache=[q.clone() for q in kv], crossattn_cache=None,
            y=y, clip_feature=clip_feature, action=action,
            timestep_action=ta, state=state,
            current_start_frame=kv_len // FRAME_SEQLEN,
        )
        rec.enabled = False
    return {"mode": "direct", "kv_len": kv_len, "random_seed": seed,
            "ladder_timesteps": ladder_timesteps(device)}




def _slice_video_frames(obs, n_frames):
    """Serve parity: the AR wrapper sends 1 frame on the first call and the LAST
    4 buffered frames afterwards (FRAMES_PER_CHUNK). Dataset step windows carry
    ~25 frames, which the steady-refill frame-count logic cannot digest
    (repeat_factor = 2 // (25//4) = 0 -> empty VAE input; job 4525962)."""
    for k in list(obs.keys()):
        if str(k).startswith("video.") and hasattr(obs[k], "shape") and obs[k].ndim >= 3:
            obs[k] = obs[k][-n_frames:]
    return obs

@torch.no_grad()
def run_dataset(policy, rec, dataset_path, num_chunks, seed, trajectory_index=0):
    """Replay one trajectory through the real serving path; auto-tag phases by
    wrapping _run_diffusion_steps (refill = update_kv_cache passes)."""
    from groot.vla.data.dataset.lerobot import LeRobotSingleDataset
    from tianshou.data import Batch

    ah = policy.trained_model.action_head
    ah.seed = seed
    if int(ah.seed) != seed:
        raise RuntimeError(
            f"action-head seed assignment failed: requested={seed} actual={ah.seed}"
        )
    orig = ah._run_diffusion_steps
    state = {"chunk": -1, "step": 0, "sample_index": None}

    def tagged(self, *a, **kw):
        meta = kw.get("kv_cache_metadata") or a[-1]
        is_refill = bool(meta["update_kv_cache"])
        ts = kw.get("timestep") if "timestep" in kw else a[1]
        tval = int(ts.flatten()[0].item()) if torch.is_tensor(ts) else -1
        if is_refill:
            rec.set_context(phase="refill", chunk=state["chunk"], step=0,
                            timestep=tval, raw=(state["chunk"] == 2),
                            sample_index=state["sample_index"],
                            trajectory_index=trajectory_index,
                            trajectory_step=state["sample_index"],
                            cfg_role="unknown")
        else:
            rec.set_context(phase="denoise", chunk=state["chunk"],
                            step=state["step"], timestep=tval,
                            raw=(state["chunk"] == 2 and state["step"] in (0, 3)),
                            sample_index=state["sample_index"],
                            trajectory_index=trajectory_index,
                            trajectory_step=state["sample_index"],
                            cfg_role="unknown")
            state["step"] += 1
        rec.enabled = True
        try:
            return orig(*a, **kw)
        finally:
            rec.enabled = False

    import types
    ah._run_diffusion_steps = types.MethodType(tagged, ah)

    dataset = LeRobotSingleDataset(
        dataset_path=dataset_path,
        modality_configs=policy.modality_configs,
        embodiment_tag=policy.embodiment_tag,
        video_backend="torchvision_av",
        video_backend_kwargs=None,
        transforms=None,
        use_global_metadata=False,
    )
    action_horizon = ah.action_horizon
    if not 0 <= trajectory_index < len(dataset.trajectory_lengths):
        raise ValueError(
            f"trajectory index {trajectory_index} outside dataset range "
            f"[0, {len(dataset.trajectory_lengths)})"
        )
    traj_len = int(dataset.trajectory_lengths[trajectory_index])
    print(f"[extract] trajectory {trajectory_index} length={traj_len}, "
          f"replaying {num_chunks} chunks",
          flush=True)
    for ci, step0 in enumerate(range(0, min(traj_len, num_chunks * action_horizon),
                                     action_horizon)):
        state["chunk"], state["step"], state["sample_index"] = ci, 0, step0
        indices = {k: np.clip(v + step0, 0, traj_len - 1)
                   for k, v in dataset.delta_indices.items()}
        obs = dataset.get_step_data(trajectory_index, indices)
        obs = _slice_video_frames(obs, 1 if ci == 0 else 4)
        batch = Batch(obs=obs)
        dist.barrier()
        policy.lazy_joint_forward_causal(batch)   # no latent loopback: serve parity
        dist.barrier()
        print(f"[extract] chunk {ci} done (csf={ah.current_start_frame})", flush=True)

    ah._run_diffusion_steps = orig
    return {
        "mode": "dataset",
        "dataset_path": dataset_path,
        "chunks": num_chunks,
        "trajectory_index": trajectory_index,
        "random_seed": seed,
        "action_head_seed": int(ah.seed),
    }


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=DEFAULT_CKPT)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", choices=["direct", "dataset"], default="direct")
    ap.add_argument("--dataset-path", default=None)
    ap.add_argument("--trajectory-index", type=int, default=0)
    ap.add_argument("--chunks", type=int, default=5)
    ap.add_argument("--kv-len", type=int, default=2640)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raw-blocks", type=int, nargs="+", default=[0, 1, 20, 39])
    args = ap.parse_args()
    if not 0 <= args.seed < 2**32:
        ap.error("--seed must be in [0, 2**32)")

    for k in ("LOAD_TRT_ENGINE", "LOAD_REFILL_TRT_ENGINE", "DZ_UNIFIED_ENGINE"):
        os.environ.pop(k, None)

    # Serve-parity dynamo limits: the UniPC step kernels recompile under varying
    # shapes; the default cap kills dataset-mode replay (same fix as serving_sim).
    _dynamo = torch._dynamo.config
    for _attr, _v in (("cache_size_limit", 1000), ("recompile_limit", 800),
                      ("accumulated_cache_size_limit", 1000),
                      ("accumulated_recompile_limit", 2000)):
        if hasattr(_dynamo, _attr):
            setattr(_dynamo, _attr, _v)

    dist.init_process_group("nccl")
    torch.cuda.set_device(dist.get_rank())
    _seed_everything(args.seed)
    mesh = init_device_mesh("cuda", (dist.get_world_size(),), mesh_dim_names=("ip",))

    from groot.vla.data.schema import EmbodimentTag
    from groot.vla.model.n1_5.sim_policy import GrootSimPolicy
    policy = GrootSimPolicy(embodiment_tag=EmbodimentTag("oxe_droid"),
                            model_path=args.model_path, device="cuda",
                            device_mesh=mesh)
    dit = policy.trained_model.action_head.model
    dit.eval()

    os.makedirs(args.out_dir, exist_ok=True)
    rec = TraceRecorder(args.out_dir, raw_blocks=args.raw_blocks,
                        rank=dist.get_rank())
    rec.attach(dit)
    rec.capture_weights(dit)

    if args.mode == "direct":
        info = run_direct(policy, rec, args.kv_len, args.seed)
    else:
        if not args.dataset_path:
            ap.error("--dataset-path is required for dataset mode")
        info = run_dataset(policy, rec, args.dataset_path, args.chunks, args.seed,
                           trajectory_index=args.trajectory_index)

    rec.detach()
    rec.flush(extra_manifest=info)
    print("[extract] DONE", flush=True)


if __name__ == "__main__":
    main()
