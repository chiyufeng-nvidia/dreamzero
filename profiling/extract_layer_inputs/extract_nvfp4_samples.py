"""Record NVFP4 per-layer operands (activations + weights) for RTL energy modeling.

Produces N (default 10) SAMPLES = real-data forwards through the FAKE-QUANT
network (mtq.quantize with the deployed v4calib recipe: NVFP4_UNIFIED_CONFIG +
real-DROID calibration), capturing at every quantized Linear in the 40 DiT blocks:

  in_codes_packed   uint8  FP4 E2M1 codes of the input activation, 2/byte
  in_bscales_e4m3   fp16   per-16-element block scales (E4M3-rounded values)
  in_tensor_scale   fp32   static per-tensor scale from the CALIBRATED amax
  out_fp16          fp16   layer output (only for --out-blocks, accumulator-side)

plus, once, the same encoding for every weight tensor. Activations are captured
INSIDE the quantized network, so upstream quantization error propagates — these
are deployment-faithful FP4 datapath operands, not bf16 re-encodings.

Samples span both FP4-served phases via serve-parity dataset replay (chunks 1-2:
each = 1 steady refill + 4 ladder denoise steps -> 10 model invocations and 20
single-rank CFG branch contexts; chunk 0's seed is skipped because it runs eager
bf16 in deployment).

Codec bit conventions + verification: nvfp4_codec.py (self-test vs the live
modelopt quantizer is run on real tensors and written to codec_selftest.json).

Run in the configured DreamZero GPU environment:
    ENABLE_TENSORRT=true torchrun --standalone --nproc_per_node=1 \
        extract_nvfp4_samples.py --dataset-path "$CALIBRATION_DATASET" --out-dir "$OUT"
"""
import argparse
import json
import os
import random
import sys
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
_STUDY = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_STUDY, "kv_refill_nvfp4"))

import common  # noqa: F401,E402
from common import DEFAULT_CKPT  # noqa: E402

if os.getenv("ENABLE_TENSORRT", "").lower() != "true":
    print("ERROR: export ENABLE_TENSORRT=true before running.", file=sys.stderr)
    sys.exit(1)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from torch.distributed.device_mesh import init_device_mesh  # noqa: E402

import nvfp4_codec as codec  # noqa: E402


def _seed_everything(seed):
    """Seed every RNG used by dataset replay and model execution."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _save_npz(path, payload: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Exclusive creation turns a naming collision into a hard failure instead
    # of silently replacing a previously recorded operand.
    with open(path, "xb") as output:
        np.savez(output, **payload)


def _cfg_branch_names(action_head, context_count):
    """Return stable identities in the order `_run_diffusion_steps` executes."""

    if context_count == 2:
        return ("conditional", "negative")
    if context_count != 1:
        raise RuntimeError(f"expected one or two CFG contexts, got {context_count}")
    if getattr(action_head, "ip_size", 1) > 1:
        return (
            "conditional"
            if getattr(action_head, "ip_rank", 0) == 0
            else "negative",
        )
    return ("conditional",)


class NVFP4Recorder:
    """Hooks every module with an input_quantizer inside dit.blocks."""

    def __init__(self, out_dir, out_blocks=(0, 20, 39)):
        self.out_dir = out_dir
        self.out_blocks = set(out_blocks)
        self.enabled = False
        self.sample = None      # dict(tag=..., dir=...)
        self._handles = []
        self.module_index = {}  # (block, name) -> {shapes, amax}
        self.selftests = []
        self._sample_module_calls = {}
        self._expected_modules = set()

    def begin_sample(self, sample):
        if self.enabled:
            raise RuntimeError("cannot begin a recorder sample while one is active")
        branches = tuple(sample.get("cfg_branches", ()))
        if not branches or len(set(branches)) != len(branches):
            raise ValueError(f"invalid CFG branch identities: {branches}")
        self.sample = {**sample, "cfg_branches": branches}
        self._sample_module_calls = {}
        self.enabled = True

    def end_sample(self, validate=True):
        sample = self.sample
        self.enabled = False
        self.sample = None
        if not validate or sample is None:
            return
        expected = len(sample["cfg_branches"])
        wrong = {
            f"block{block_idx:02d}.{mod_name}": count
            for (block_idx, mod_name), count in self._sample_module_calls.items()
            if count != expected
        }
        for block_idx, mod_name in self._expected_modules - set(
            self._sample_module_calls
        ):
            wrong[f"block{block_idx:02d}.{mod_name}"] = 0
        if wrong:
            preview = dict(list(sorted(wrong.items()))[:8])
            raise RuntimeError(
                f"incomplete CFG operand capture for {sample['tag']}: "
                f"expected {expected} calls per module, observed {preview}"
            )

    def _hook(self, block_idx, mod_name, quantizer):
        def hook(module, inputs, output):
            if not self.enabled or not inputs or not torch.is_tensor(inputs[0]):
                return
            x = inputs[0]
            amax = getattr(quantizer, "amax", None)
            amax_v = None if amax is None else amax.detach().float().max()
            enc = codec.encode(x, tensor_amax=amax_v)
            payload = {
                "in_codes_packed": enc["codes_packed"],
                "in_bscales_e4m3": enc["bscales_e4m3"],
                "in_tensor_scale": np.float32(enc["tensor_scale"]),
                "in_tensor_amax": np.float32(enc["tensor_amax"]),
                "in_shape": np.array(enc["shape"], dtype=np.int64),
                "calibrated_amax": np.bool_(amax_v is not None),
            }
            if block_idx in self.out_blocks and torch.is_tensor(output):
                payload["out_fp16"] = output.detach().to(torch.float16).cpu().numpy()
            key = (block_idx, mod_name)
            branch_index = self._sample_module_calls.get(key, 0)
            branches = self.sample["cfg_branches"]
            if branch_index >= len(branches):
                raise RuntimeError(
                    f"module block{block_idx:02d}.{mod_name} ran more than once "
                    f"for CFG branches {branches} in {self.sample['tag']}"
                )
            self._sample_module_calls[key] = branch_index + 1
            branch = branches[branch_index]
            fn = f"block{block_idx:02d}_{mod_name.replace('.', '-')}.npz"
            _save_npz(os.path.join(self.sample["dir"], f"cfg_{branch}", fn), payload)
            # one codec self-test per module on the first sample it appears in
            if key not in self.module_index:
                st = codec.selftest_vs_modelopt(quantizer, x)
                st.update({"block": block_idx, "module": mod_name,
                           "sample": self.sample["tag"], "cfg_branch": branch})
                self.selftests.append(st)
                self.module_index[key] = {"in_features": int(x.shape[-1]),
                                          "amax": None if amax_v is None
                                          else float(amax_v.item())}
        return hook

    @staticmethod
    def _is_fp4_linear(mod):
        """Only true nn.Linear with an ENABLED input quantizer runs in the FP4
        datapath. ModelOpt also attaches (disabled, lnfix) quantizer attrs to the
        LayerNorms — those run bf16 in the engine and WanLayerNorm may have
        weight=None (job 5002849 crash)."""
        q = getattr(mod, "input_quantizer", None)
        if q is None or not isinstance(mod, torch.nn.Linear):
            return False
        if getattr(mod, "weight", None) is None:
            return False
        enabled = getattr(q, "is_enabled", None)
        if enabled is None:
            enabled = not getattr(q, "_disabled", False)
        return bool(enabled)

    def attach(self, dit):
        n = 0
        for bi, block in enumerate(dit.blocks):
            for name, mod in block.named_modules():
                if self._is_fp4_linear(mod):
                    self._expected_modules.add((bi, name))
                    self._handles.append(
                        mod.register_forward_hook(
                            self._hook(bi, name, mod.input_quantizer)))
                    n += 1
        print(f"[nvfp4-rec] hooked {n} quantized Linears across {len(dit.blocks)} blocks",
              flush=True)
        return self

    def save_weights(self, dit):
        wdir = os.path.join(self.out_dir, "weights")
        for bi, block in enumerate(dit.blocks):
            for name, mod in block.named_modules():
                if not self._is_fp4_linear(mod):
                    continue
                w = mod.weight
                wq = getattr(mod, "weight_quantizer", None)
                amax = getattr(wq, "amax", None) if wq is not None else None
                amax_v = None if amax is None else amax.detach().float().max()
                enc = codec.encode(w, tensor_amax=amax_v)
                _save_npz(os.path.join(wdir, f"block{bi:02d}_{name.replace('.', '-')}.npz"), {
                    "w_codes_packed": enc["codes_packed"],
                    "w_bscales_e4m3": enc["bscales_e4m3"],
                    "w_tensor_scale": np.float32(enc["tensor_scale"]),
                    "w_tensor_amax": np.float32(enc["tensor_amax"]),
                    "w_shape": np.array(enc["shape"], dtype=np.int64),
                })
        print("[nvfp4-rec] weights encoded + saved", flush=True)

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []


def _slice_video_frames(obs, n_frames):
    for k in list(obs.keys()):
        if str(k).startswith("video.") and hasattr(obs[k], "shape") and obs[k].ndim >= 3:
            obs[k] = obs[k][-n_frames:]
    return obs


@torch.no_grad()
def replay_and_record(policy, rec, dataset_path, record_chunks=(1, 2), total_chunks=3):
    from groot.vla.data.dataset.lerobot import LeRobotSingleDataset
    from tianshou.data import Batch

    ah = policy.trained_model.action_head
    orig = ah._run_diffusion_steps
    state = {"chunk": -1, "step": 0, "count": 0}
    samples = []

    def tagged(self, *a, **kw):
        meta = kw.get("kv_cache_metadata") or a[-1]
        is_refill = bool(meta["update_kv_cache"])
        is_seed = (kw.get("noisy_input") if "noisy_input" in kw else a[0]).shape[2] == 1
        record = state["chunk"] in record_chunks and not (is_refill and is_seed)
        sample = None
        if record:
            phase = "refill" if is_refill else "denoise"
            step = 0 if is_refill else state["step"]
            tag = f"sample{state['count']:02d}_{phase}_c{state['chunk']}_s{step}"
            context = kw.get("context") if "context" in kw else a[6]
            branches = _cfg_branch_names(self, len(context))
            sample = {
                "tag": tag,
                "phase": phase,
                "chunk": state["chunk"],
                "step": step,
                "cfg_branches": list(branches),
            }
            rec.begin_sample({
                **sample,
                "dir": os.path.join(rec.out_dir, "samples", tag),
            })
        if not is_refill:
            state["step"] += 1
        try:
            result = orig(*a, **kw)
        except BaseException:
            if record:
                rec.end_sample(validate=False)
            raise
        if record:
            rec.end_sample()
            samples.append(sample)
            state["count"] += 1
        return result

    ah._run_diffusion_steps = types.MethodType(tagged, ah)
    try:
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
        traj_len = int(dataset.trajectory_lengths[0])
        for ci, step0 in enumerate(range(0, min(traj_len, total_chunks * action_horizon),
                                         action_horizon)):
            state["chunk"], state["step"] = ci, 0
            indices = {k: np.clip(v + step0, 0, traj_len - 1)
                       for k, v in dataset.delta_indices.items()}
            obs = _slice_video_frames(
                dataset.get_step_data(0, indices), 1 if ci == 0 else 4
            )
            dist.barrier()
            policy.lazy_joint_forward_causal(Batch(obs=obs))
            dist.barrier()
            print(
                f"[nvfp4-rec] chunk {ci} replayed "
                f"({state['count']} samples so far)",
                flush=True,
            )
    finally:
        rec.enabled = False
        rec.sample = None
        ah._run_diffusion_steps = orig
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=DEFAULT_CKPT)
    ap.add_argument("--dataset-path", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--record-chunks", type=int, nargs="+", default=[1, 2],
                    help="chunks whose refill+denoise forwards become samples "
                         "(2 chunks x 5 forwards = 10 samples)")
    ap.add_argument("--out-blocks", type=int, nargs="+", default=[0, 20, 39],
                    help="blocks whose layer OUTPUTS are stored as fp16")
    ap.add_argument("--calib-trajs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0,
                    help="Python, NumPy, and Torch RNG seed recorded in the manifest")
    args = ap.parse_args()

    if not 0 <= args.seed < 2**32:
        ap.error("--seed must be in [0, 2**32)")
    _seed_everything(args.seed)

    for k in ("LOAD_TRT_ENGINE", "LOAD_REFILL_TRT_ENGINE", "DZ_UNIFIED_ENGINE"):
        os.environ.pop(k, None)

    _dynamo = torch._dynamo.config
    for _attr, _v in (("cache_size_limit", 1000), ("recompile_limit", 800),
                      ("accumulated_cache_size_limit", 1000),
                      ("accumulated_recompile_limit", 2000)):
        if hasattr(_dynamo, _attr):
            setattr(_dynamo, _attr, _v)

    dist.init_process_group("nccl")
    torch.cuda.set_device(dist.get_rank())
    mesh = init_device_mesh("cuda", (dist.get_world_size(),), mesh_dim_names=("ip",))

    from groot.vla.data.schema import EmbodimentTag
    from groot.vla.model.n1_5.sim_policy import GrootSimPolicy
    import modelopt.torch.quantization as mtq
    from quantize_export_unified import NVFP4_UNIFIED_CONFIG, _make_dataset_forward_loop

    policy = GrootSimPolicy(embodiment_tag=EmbodimentTag("oxe_droid"),
                            model_path=args.model_path, device="cuda",
                            device_mesh=mesh)
    ah = policy.trained_model.action_head
    ah.seed = args.seed
    if int(ah.seed) != args.seed:
        raise RuntimeError(
            f"failed to apply action-head seed: observed {ah.seed!r}, expected {args.seed}"
        )
    dit = ah.model

    print("[nvfp4-rec] quantizing (v4calib recipe: NVFP4_UNIFIED_CONFIG + real-data "
          f"calibration, {args.calib_trajs} traj) ...", flush=True)
    fwd_loop = _make_dataset_forward_loop(policy, args.dataset_path, args.calib_trajs)
    policy.trained_model.action_head.model = mtq.quantize(
        dit, NVFP4_UNIFIED_CONFIG, forward_loop=fwd_loop)
    dit = policy.trained_model.action_head.model
    dit.eval()
    # reset AR state after calibration replay
    ah.current_start_frame = 0
    ah.kv_cache1 = ah.kv_cache_neg = ah.crossattn_cache = ah.crossattn_cache_neg = None
    ah.language = None

    os.makedirs(args.out_dir, exist_ok=True)
    rec = NVFP4Recorder(args.out_dir, out_blocks=args.out_blocks).attach(dit)
    rec.save_weights(dit)

    samples = replay_and_record(policy, rec, args.dataset_path,
                                record_chunks=tuple(args.record_chunks))
    rec.detach()

    with open(os.path.join(args.out_dir, "codec_selftest.json"), "w") as f:
        json.dump(rec.selftests, f, indent=1)
    worst = max((s["rel_rmse"] for s in rec.selftests), default=float("nan"))
    print(f"[nvfp4-rec] codec self-test vs modelopt: {len(rec.selftests)} modules, "
          f"worst rel_rmse={worst:.3e}", flush=True)

    module_manifest = {
        f"block{block:02d}.{module}": metadata
        for (block, module), metadata in rec.module_index.items()
    }
    cfg_context_count = sum(len(sample["cfg_branches"]) for sample in samples)
    manifest = {
        "record_format_version": 2,
        "random_seed": args.seed,
        "action_head_seed": int(ah.seed),
        "seeded_rngs": ["python", "numpy", "torch_cpu", "torch_cuda"],
        "purpose": "NVFP4 per-layer operand record for RTL energy modeling",
        "quantization": "NVFP4 W4A4: FP4 E2M1 elements, per-16 E4M3 block scales, "
                        "fp32 per-tensor scale (activations: CALIBRATED static amax; "
                        "weights: from data). Config = NVFP4_UNIFIED_CONFIG "
                        "(patch_embedding + norms excluded), real-DROID calibration "
                        "(v4calib recipe).",
        "fp4_bit_layout": "uint8 nibble [s][e1][e0][m]; 0x0..0x7 = +{0,0.5,1,1.5,2,3,4,6}; "
                          "0x8..0xF negative. Packing: even element -> LOW nibble.",
        "dequant": "value(code) * bscale_e4m3 * tensor_scale",
        "samples": samples,
        "sample_invocation_count": len(samples),
        "cfg_context_count": cfg_context_count,
        "out_blocks_fp16": sorted(rec.out_blocks),
        "modules": module_manifest,
        "module_count": len(module_manifest),
        "activation_record_count": cfg_context_count * len(module_manifest),
        "weight_record_count": len(module_manifest),
        "notes": "Activations captured INSIDE the fake-quant network (upstream "
                 "quantization effects included). Each invocation stores conditional "
                 "and negative CFG operands in separate cfg_* directories. Chunk 0 "
                 "seed skipped (eager bf16 in deployment). Layer outputs are "
                 "accumulator-side (not FP4).",
    }
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"[nvfp4-rec] DONE: {len(samples)} samples at {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
