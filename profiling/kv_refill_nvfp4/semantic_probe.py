"""Semantic probe: is refill-through-the-denoise-graph (zeroed registers) sound?

The unified engine must run the KV refill through the action-PRESENT graph with
zeroed action/timestep_action/state registers. Video queries attend to the current
register block (training mask), so this deviates from the eager reference
(action=None, video-only attention). This probe quantifies that deviation in pure
bf16 PyTorch — NO quantization, NO TRT — isolating the semantic error that cell's
unified engine confounded with weight-only-quantization and build-recipe error.

For kv_len in {880, 2640, 4400}:
    ref  = _forward_inference(x_clean, t=0, action=None)            -> new K/V per layer
    test = _forward_inference(x_clean, t=0, action=0, state=0, ta=0) -> new K/V per layer
    report per-layer and mean relRMSE of the appended 1760 tokens, video pred relRMSE,
    NaN checks.

Decision rule (see README): mean KV relRMSE << 0.16 (the measured NVFP4 refill
quantization error) means register semantics are a second-order term and the
unified approach is worth building; ~>0.1 means zeroed-register refill is unsound
and the unified engine needs a zero-length-register graph instead.

Run on a GB200 node (needs the bf16 checkpoint, ~40 GB VRAM headroom):
    ENABLE_TENSORRT=true torchrun --standalone --nproc_per_node=1 \
        semantic_probe.py --model-path $CKPT --out-json probe.json
"""
import argparse
import json
import math
import os
import sys

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

if os.getenv("ENABLE_TENSORRT", "").lower() != "true":
    print("ERROR: export ENABLE_TENSORRT=true before running.", file=sys.stderr)
    sys.exit(1)

import common  # noqa: F401  (sys.path bootstrap)
from common import (
    ACTION_DIM, ACTION_HORIZON, CLIP_DIM, CLIP_TOKENS, CONTEXT_DIM, CONTEXT_LEN,
    DEFAULT_CKPT, FRAME_SEQLEN, H_LATENT, IN_CHANNELS, NUM_HEADS, NUM_LAYERS,
    HEAD_DIM, STATE_DIM, W_LATENT, Y_CHANNELS,
)

from groot.vla.data.schema import EmbodimentTag
from groot.vla.model.n1_5.sim_policy import GrootSimPolicy


def evaluate_zeroed_register_results(results: list[dict]) -> dict:
    """Classify the legacy zero-register semantic probe.

    This is an acceptance decision, not just a display label.  Missing or
    non-finite evidence therefore fails closed even when the finite subset
    would otherwise sit below the accuracy threshold.
    """

    if not results:
        return {
            "overall_mean": math.inf,
            "all_finite": False,
            "verdict": "UNSOUND",
        }

    values = [float(result.get("kv_relrmse_mean", math.nan)) for result in results]
    all_finite = all(
        bool(result.get("all_finite", False)) and math.isfinite(value)
        for result, value in zip(results, values)
    )
    mean_all = sum(values) / len(values) if all_finite else math.inf
    verdict = (
        "SOUND"
        if mean_all < 0.02
        else ("MARGINAL" if mean_all < 0.1 else "UNSOUND")
    )
    return {
        "overall_mean": mean_all,
        "all_finite": all_finite,
        "verdict": verdict,
    }


def rel_rmse(test: torch.Tensor, ref: torch.Tensor) -> float:
    test = test.float()
    ref = ref.float()
    denom = ref.pow(2).mean().sqrt().clamp_min(1e-12)
    return ((test - ref).pow(2).mean().sqrt() / denom).item()


def make_inputs(kv_len: int, device, dtype, seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)
    B = 1
    def rnd(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    x = rnd(B, IN_CHANNELS, 2, H_LATENT, W_LATENT)
    y = rnd(B, Y_CHANNELS, 2, H_LATENT, W_LATENT)
    context = rnd(B, CONTEXT_LEN, CONTEXT_DIM)
    clip_feature = rnd(B, CLIP_TOKENS, CLIP_DIM)
    kv = [rnd(2, B, kv_len, NUM_HEADS, HEAD_DIM) for _ in range(NUM_LAYERS)]
    timestep = torch.zeros(B, 2, dtype=torch.int64, device=device)
    return x, y, context, clip_feature, kv, timestep


@torch.no_grad()
def run_case(dit, kv_len: int, device, dtype, seed: int) -> dict:
    x, y, context, clip_feature, kv, timestep = make_inputs(kv_len, device, dtype, seed)
    seq_len = 2 * FRAME_SEQLEN
    current_start_frame = kv_len // FRAME_SEQLEN
    B = x.shape[0]

    # Reference: eager refill exactly as the serving loop runs it (action=None).
    ref_video, _, ref_updated = dit._forward_inference(
        x=x, timestep=timestep, context=context, seq_len=seq_len,
        kv_cache=[t.clone() for t in kv], crossattn_cache=None,
        y=y, clip_feature=clip_feature,
        action=None, timestep_action=None, state=None,
        current_start_frame=current_start_frame,
    )

    # Test: the unified-engine refill semantics (zeroed registers through the
    # action-present graph).
    action = torch.zeros(B, ACTION_HORIZON, ACTION_DIM, dtype=dtype, device=device)
    timestep_action = torch.zeros(B, ACTION_HORIZON, dtype=torch.int64, device=device)
    state = torch.zeros(B, 1, STATE_DIM, dtype=dtype, device=device)
    embodiment_id = torch.zeros(B, dtype=torch.long, device=device)
    test_video, _, test_updated = dit._forward_inference(
        x=x, timestep=timestep, context=context, seq_len=seq_len,
        kv_cache=[t.clone() for t in kv], crossattn_cache=None,
        y=y, clip_feature=clip_feature,
        action=action, timestep_action=timestep_action, state=state,
        embodiment_id=embodiment_id,
        current_start_frame=current_start_frame,
    )

    per_layer = []
    for li, (r, t) in enumerate(zip(ref_updated, test_updated)):
        r_new = r[:, :, -seq_len:]
        t_new = t[:, :, -seq_len:]
        per_layer.append(rel_rmse(t_new, r_new))
    finite = all(torch.isfinite(t).all().item() for t in test_updated)
    result = {
        "kv_len": kv_len,
        "kv_relrmse_mean": sum(per_layer) / len(per_layer),
        "kv_relrmse_max": max(per_layer),
        "kv_relrmse_worst_layer": int(per_layer.index(max(per_layer))),
        "kv_relrmse_per_layer": per_layer,
        "video_pred_relrmse": rel_rmse(test_video, ref_video),
        "all_finite": bool(finite),
    }
    return result


@torch.no_grad()
def run_v6_case(dit, kv_len: int, device, dtype, seed: int) -> dict:
    """v6 EXACTNESS gate (torch bf16, no quant/TRT): the patched dynamic-register
    forward must reproduce BOTH eager phases to fp-noise levels —
      refill : v6(L=0)  vs eager action=None   (the fix under test: expect ~1e-3,
               i.e. clearly below the 0.0083 zeroed-register semantic error)
      denoise: v6(L=25) vs eager action-present (must not perturb denoise at all)
    """
    from forward_unified_v2 import (attach_unified_v6_forward, v6_attn_patch,
                                    make_freqs_register, make_action_register,
                                    make_t_emb, make_t_emb_video)
    x, y, context, clip_feature, kv, timestep = make_inputs(kv_len, device, dtype, seed)
    seq_len = 2 * FRAME_SEQLEN
    csf = kv_len // FRAME_SEQLEN
    B = x.shape[0]
    attach_unified_v6_forward(dit)

    xin = torch.cat([x, y.to(dtype=x.dtype)], dim=1)
    x_embedded = dit.patch_embedding(xin.to(next(dit.patch_embedding.parameters()).dtype))
    freqs, freqs_register = make_freqs_register(dit, csf, device)
    kv_packed = torch.stack([t.clone() for t in kv], dim=0)

    # ── refill: L=0 vs eager action=None ─────────────────────────────────────
    ref_video, _, ref_updated = dit._forward_inference(
        x=x, timestep=timestep, context=context, seq_len=seq_len,
        kv_cache=[t.clone() for t in kv], crossattn_cache=None,
        y=y, clip_feature=clip_feature, action=None, timestep_action=None, state=None,
        current_start_frame=csf,
    )
    ref_slices = [u[:, :, -seq_len:] for u in ref_updated]

    t_emb_vid = make_t_emb_video(dit, timestep.float()).to(device)
    empty_reg = torch.zeros(B, 0, dit.dim, dtype=dtype, device=device)
    empty_freqs = torch.zeros(0, freqs_register.shape[1], dtype=torch.float32, device=device)
    with v6_attn_patch(dit):
        v6_video, v6_reg_out, v6_kv = dit._forward_inference_trt_unified_v6(
            x_embedded, t_emb_vid, context, kv_packed.clone(), clip_feature,
            empty_reg, freqs, empty_freqs)
    refill_kv_rr = [rel_rmse(v6_kv[i], ref_slices[i]) for i in range(len(ref_slices))]
    refill = {
        "kv_relrmse_mean": sum(refill_kv_rr) / len(refill_kv_rr),
        "kv_relrmse_max": max(refill_kv_rr),
        "video_relrmse": rel_rmse(v6_video, ref_video),
        "register_out_numel": int(v6_reg_out.numel()),
        "finite": bool(torch.isfinite(v6_video).all().item()
                       and torch.isfinite(v6_kv).all().item()),
    }

    # ── denoise: L=25 vs eager action-present ────────────────────────────────
    g = torch.Generator(device="cpu").manual_seed(20_000 + seed)
    t_d = torch.full((B, 2), 500, dtype=torch.int64, device=device)
    ta_d = torch.full((B, ACTION_HORIZON), 500, dtype=torch.int64, device=device)
    action = torch.randn(B, ACTION_HORIZON, ACTION_DIM, generator=g,
                         dtype=torch.float32).to(device=device, dtype=dtype)
    state = torch.randn(B, 1, STATE_DIM, generator=g,
                        dtype=torch.float32).to(device=device, dtype=dtype)
    emb_id = torch.zeros(B, dtype=torch.long, device=device)

    ref_video_d, ref_action_d, ref_updated_d = dit._forward_inference(
        x=x, timestep=t_d, context=context, seq_len=seq_len,
        kv_cache=[t.clone() for t in kv], crossattn_cache=None,
        y=y, clip_feature=clip_feature, action=action,
        timestep_action=ta_d, state=state, embodiment_id=emb_id,
        current_start_frame=csf,
    )
    ref_slices_d = [u[:, :, -seq_len:] for u in ref_updated_d]

    t_emb_d = make_t_emb(dit, t_d.float(), ta_d.float()).to(device)
    action_register = make_action_register(dit, action, ta_d, state)
    with v6_attn_patch(dit):
        v6_video_d, v6_reg_d, v6_kv_d = dit._forward_inference_trt_unified_v6(
            x_embedded, t_emb_d, context, kv_packed.clone(), clip_feature,
            action_register, freqs, freqs_register)
    v6_action_d = dit.action_decoder(v6_reg_d[:, :ACTION_HORIZON], emb_id)
    denoise_kv_rr = [rel_rmse(v6_kv_d[i], ref_slices_d[i]) for i in range(len(ref_slices_d))]
    denoise = {
        "video_relrmse": rel_rmse(v6_video_d, ref_video_d),
        "action_relrmse": rel_rmse(v6_action_d, ref_action_d),
        "kv_relrmse_mean": sum(denoise_kv_rr) / len(denoise_kv_rr),
        "kv_relrmse_max": max(denoise_kv_rr),
        "finite": bool(torch.isfinite(v6_video_d).all().item()
                       and torch.isfinite(v6_action_d).all().item()),
    }
    return {"kv_len": kv_len, "seed": seed, "refill": refill, "denoise": denoise}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=DEFAULT_CKPT)
    ap.add_argument("--kv-lens", type=int, nargs="+", default=[880, 2640, 4400])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--v6", action="store_true",
                    help="v6 exactness gate: dynamic-register torch forward vs both "
                         "eager phases (run BEFORE any v6 export)")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    # No TRT engines during the probe — both passes must be eager bf16.
    for k in ("LOAD_TRT_ENGINE", "LOAD_REFILL_TRT_ENGINE", "LOAD_REFILL_NVFP4_ENGINE",
              "DZ_UNIFIED_ENGINE", "DZ_DUAL_REFILL_ENGINE", "DZ_UNIFIED_V6_ENGINE"):
        os.environ.pop(k, None)

    dist.init_process_group("nccl")
    torch.cuda.set_device(dist.get_rank())
    mesh = init_device_mesh("cuda", (dist.get_world_size(),), mesh_dim_names=("ip",))

    policy = GrootSimPolicy(
        embodiment_tag=EmbodimentTag("oxe_droid"),
        model_path=args.model_path,
        device="cuda",
        device_mesh=mesh,
    )
    dit = policy.trained_model.action_head.model
    dit.eval()
    device = next(dit.parameters()).device
    dtype = next(dit.parameters()).dtype
    print(f"[probe] DiT on {device} dtype={dtype}", flush=True)

    if args.v6:
        results = []
        for kv_len in args.kv_lens:
            for seed in args.seeds:
                r = run_v6_case(dit, kv_len, device, dtype, seed)
                results.append(r)
                print(f"[probe-v6] kv={kv_len:5d} seed={seed}  "
                      f"refill: KV mean={r['refill']['kv_relrmse_mean']:.5f} "
                      f"max={r['refill']['kv_relrmse_max']:.5f} "
                      f"video={r['refill']['video_relrmse']:.5f} "
                      f"reg_numel={r['refill']['register_out_numel']}  |  "
                      f"denoise: video={r['denoise']['video_relrmse']:.5f} "
                      f"action={r['denoise']['action_relrmse']:.5f} "
                      f"KV mean={r['denoise']['kv_relrmse_mean']:.5f}  "
                      f"finite={r['refill']['finite'] and r['denoise']['finite']}",
                      flush=True)
        worst = max(max(r["refill"]["kv_relrmse_mean"], r["refill"]["video_relrmse"],
                        r["denoise"]["video_relrmse"], r["denoise"]["action_relrmse"],
                        r["denoise"]["kv_relrmse_mean"]) for r in results)
        finite = all(r["refill"]["finite"] and r["denoise"]["finite"] for r in results)
        reg_empty = all(r["refill"]["register_out_numel"] == 0 for r in results)
        verdict = "EXACT" if (worst < 0.005 and finite and reg_empty) else "FAIL"
        print(f"[probe-v6] worst relRMSE across phases = {worst:.5f} "
              f"finite={finite} refill_register_empty={reg_empty} -> v6 exactness: "
              f"{verdict} (gate 0.005; zeroed-register reference: 0.0083)", flush=True)
        if args.out_json:
            with open(args.out_json, "w") as f:
                json.dump({"results": results, "worst": worst, "verdict": verdict}, f, indent=1)
            print(f"[probe] wrote {args.out_json}", flush=True)
        if verdict != "EXACT":
            sys.exit(1)
        return

    results = []
    for kv_len in args.kv_lens:
        for seed in args.seeds:
            r = run_case(dit, kv_len, device, dtype, seed)
            r["seed"] = seed
            results.append(r)
            print(f"[probe] kv={kv_len:5d} seed={seed}  "
                  f"KV relRMSE mean={r['kv_relrmse_mean']:.5f} "
                  f"max={r['kv_relrmse_max']:.5f} (layer {r['kv_relrmse_worst_layer']})  "
                  f"video={r['video_pred_relrmse']:.5f}  finite={r['all_finite']}",
                  flush=True)

    evaluation = evaluate_zeroed_register_results(results)
    mean_all = evaluation["overall_mean"]
    verdict = evaluation["verdict"]
    print(f"[probe] OVERALL mean KV relRMSE = {mean_all:.5f} -> zeroed-register refill: "
          f"{verdict} (NVFP4 quantization reference band: 0.16)", flush=True)

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump({"results": results, **evaluation}, f, indent=1)
        print(f"[probe] wrote {args.out_json}", flush=True)

    if verdict != "SOUND":
        sys.exit(1)


if __name__ == "__main__":
    main()
