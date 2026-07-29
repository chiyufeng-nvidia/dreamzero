"""Forward-hook tracer for DiT-block Linears: weights, input activations, outputs.

Captures, for every nn.Linear inside selected CausalWanModel blocks, during
tagged phases (KV-cache refill vs denoise):
  * SUMMARY records for every hooked forward on every selected block:
    moments (mean/std/skew/excess-kurtosis), min/max/absmax, percentiles,
    a 256-bin histogram — cheap enough to run on all 40 blocks.
  * RAW float16 .npy dumps for a small set of blocks/forwards (deep dives,
    e.g. per-16-element-block absmax spread relevant to NVFP4 group scales).
  * WEIGHT stats (+ raw for raw-blocks) captured once.

Usage (see extract_dit_traces.py):
    rec = TraceRecorder(out_dir, raw_blocks=[0, 1, 20, 39])
    rec.attach(dit)                       # hooks dit.blocks[*] Linears
    rec.capture_weights(dit)
    rec.set_context(phase="refill", chunk=2, step=0, timestep=0,
                    sample_index=32, trajectory_index=0, cfg_role="unknown")
    rec.enabled = True
    ... forward ...
    rec.enabled = False
    rec.flush()                           # writes stats.jsonl + manifest.json
"""
import json
import os

import numpy as np
import torch

SCHEMA_VERSION = 2
CANONICAL_KINDS = frozenset({"input", "output", "weight"})
PCTS = [0.001, 0.01, 0.25, 0.50, 0.75, 0.99, 0.999]
HIST_BINS = 256
QUANTILE_SUBSAMPLE = 4_000_000


def _tensor_stats(t: torch.Tensor) -> dict:
    x = t.detach().float().flatten()
    n = x.numel()
    if n == 0:
        return {"n": 0, "finite_count": 0, "nonfinite_count": 0}

    finite = torch.isfinite(x)
    finite_count = int(finite.sum().item())
    nonfinite_count = int(n - finite_count)
    if finite_count == 0:
        return {
            "n": int(n),
            "finite_count": 0,
            "nonfinite_count": nonfinite_count,
            "mean": None,
            "std": None,
            "skew": None,
            "exkurt": None,
            "min": None,
            "max": None,
            "absmax": None,
            "pcts": {},
            "hist_counts": [0] * HIST_BINS,
            "hist_lo": None,
            "hist_hi": None,
        }

    # Statistics describe the finite population only.  Non-finite values remain
    # visible through the two explicit cardinality fields and are never silently
    # coerced to zero or allowed to poison the histogram bounds.
    xf = x[finite]
    mean = xf.mean()
    diff = xf - mean
    var = diff.pow(2).mean()
    std = var.sqrt()
    z = diff / std.clamp_min(1e-12)
    skew = z.pow(3).mean()
    exkurt = z.pow(4).mean() - 3.0
    mn, mx = xf.min(), xf.max()
    absmax = xf.abs().max()
    xs = (xf[torch.randint(0, finite_count, (QUANTILE_SUBSAMPLE,), device=xf.device)]
          if finite_count > QUANTILE_SUBSAMPLE else xf)
    q = torch.quantile(xs, torch.tensor(PCTS, device=xf.device))
    hist = torch.histc(xf, bins=HIST_BINS, min=mn.item(), max=mx.item())
    return {
        "n": int(n),
        "finite_count": finite_count,
        "nonfinite_count": nonfinite_count,
        "mean": mean.item(), "std": std.item(),
        "skew": skew.item(), "exkurt": exkurt.item(),
        "min": mn.item(), "max": mx.item(), "absmax": absmax.item(),
        "pcts": {str(p): v for p, v in zip(PCTS, q.tolist())},
        "hist_counts": hist.tolist(),
        "hist_lo": mn.item(), "hist_hi": mx.item(),
    }


class TraceRecorder:
    def __init__(self, out_dir: str, raw_blocks=(0, 1, 20, 39),
                 stat_blocks=None, raw_max_bytes=20 << 30, rank=None):
        self.out_dir = out_dir
        self.rank = self._resolve_rank(rank)
        self.raw_blocks = set(raw_blocks)
        self.stat_blocks = None if stat_blocks is None else set(stat_blocks)
        self.records = []
        self.enabled = False
        self.raw_this_forward = False
        self.ctx = {
            "phase": "unknown",
            "chunk": -1,
            "step": -1,
            "timestep": -1,
            "sample_index": None,
            "trajectory_index": None,
            "trajectory_step": None,
            "cfg_role": "unknown",
            "invocation_index": None,
        }
        self._handles = []
        self._raw_bytes = 0
        self._raw_max_bytes = raw_max_bytes
        os.makedirs(os.path.join(out_dir, "raw"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "weights"), exist_ok=True)
        stats_path = os.path.join(out_dir, "stats.jsonl")
        self._next_invocation_index, self._next_observation_index = (
            self._resume_identity_counters(stats_path)
        )
        self._stats_f = open(stats_path, "a")

    @staticmethod
    def _resolve_rank(rank):
        if rank is not None:
            return int(rank)
        if (torch.distributed.is_available()
                and torch.distributed.is_initialized()):
            return int(torch.distributed.get_rank())
        for name in ("RANK", "SLURM_PROCID", "LOCAL_RANK"):
            value = os.getenv(name)
            if value is not None:
                return int(value)
        # A process outside a distributed launcher is rank zero by definition.
        return 0

    def _resume_identity_counters(self, stats_path):
        """Continue v2 identities if a trace directory is intentionally appended."""
        next_invocation = 0
        next_observation = 0
        if not os.path.exists(stats_path):
            return next_invocation, next_observation
        with open(stats_path) as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("schema_version") != SCHEMA_VERSION:
                    continue
                if record.get("rank") != self.rank:
                    continue
                invocation = record.get("invocation_index")
                observation = record.get("observation_index")
                if isinstance(invocation, int):
                    next_invocation = max(next_invocation, invocation + 1)
                if isinstance(observation, int):
                    next_observation = max(next_observation, observation + 1)
        return next_invocation, next_observation

    def set_context(self, phase, chunk=-1, step=-1, timestep=-1, raw=False,
                    *, sample_index=None, trajectory_index=None,
                    trajectory_step=None, cfg_role="unknown"):
        """Start one logical DiT invocation and attach its known identity.

        ``cfg_role`` must be supplied by a caller that can actually distinguish
        branches.  The default is deliberately ``unknown``; hook order is not
        used to guess conditional versus unconditional execution.
        """
        invocation_index = self._next_invocation_index
        self._next_invocation_index += 1
        self.ctx = {
            "phase": str(phase),
            "chunk": int(chunk),
            "step": int(step),
            "timestep": int(timestep),
            "sample_index": (None if sample_index is None else int(sample_index)),
            "trajectory_index": (None if trajectory_index is None
                                   else int(trajectory_index)),
            "trajectory_step": (None if trajectory_step is None
                                  else int(trajectory_step)),
            "cfg_role": "unknown" if cfg_role is None else str(cfg_role),
            "invocation_index": invocation_index,
        }
        self.raw_this_forward = bool(raw)

    def _record(self, block_idx, mod_name, kind, tensor):
        if self.stat_blocks is not None and block_idx not in self.stat_blocks:
            return
        if kind not in CANONICAL_KINDS:
            raise ValueError(f"unsupported trace kind: {kind}")
        if kind != "weight" and self.ctx.get("invocation_index") is None:
            raise RuntimeError(
                "set_context() must be called before recording dynamic tensors"
            )
        observation_index = self._next_observation_index
        self._next_observation_index += 1
        rec = {
            "schema_version": SCHEMA_VERSION,
            "rank": self.rank,
            "observation_index": observation_index,
            "block": block_idx,
            "module": mod_name,
            "kind": kind,
            **self.ctx,
        }
        rec.update(_tensor_stats(tensor))
        rec["shape"] = list(tensor.shape)
        rec["dtype"] = str(tensor.dtype)
        self._stats_f.write(json.dumps(rec) + "\n")
        if (self.raw_this_forward and block_idx in self.raw_blocks
                and self._raw_bytes < self._raw_max_bytes):
            c = self.ctx
            fn = (f"r{self.rank}_i{c['invocation_index']}_o{observation_index}_"
                  f"{c['phase']}_c{c['chunk']}_s{c['step']}"
                  f"_block{block_idx:02d}_{mod_name.replace('.', '-')}_{kind}.npy")
            arr = tensor.detach().to(torch.float16).cpu().numpy()
            np.save(os.path.join(self.out_dir, "raw", fn), arr)
            self._raw_bytes += arr.nbytes

    def _make_hook(self, block_idx, mod_name):
        def hook(module, inputs, output):
            if not self.enabled:
                return
            with torch.no_grad():
                if inputs and torch.is_tensor(inputs[0]):
                    self._record(block_idx, mod_name, "input", inputs[0])
                if torch.is_tensor(output):
                    self._record(block_idx, mod_name, "output", output)
        return hook

    def attach(self, dit):
        n_hooked = 0
        for bi, block in enumerate(dit.blocks):
            for name, mod in block.named_modules():
                if isinstance(mod, torch.nn.Linear):
                    self._handles.append(
                        mod.register_forward_hook(self._make_hook(bi, name)))
                    n_hooked += 1
        print(f"[tracer] hooked {n_hooked} Linear modules across {len(dit.blocks)} blocks",
              flush=True)
        return self

    def capture_weights(self, dit):
        for bi, block in enumerate(dit.blocks):
            for name, mod in block.named_modules():
                if isinstance(mod, torch.nn.Linear):
                    saved_ctx = self.ctx
                    self.ctx = {
                        "phase": "static", "chunk": -1, "step": -1,
                        "timestep": -1, "sample_index": None,
                        "trajectory_index": None, "trajectory_step": None,
                        "cfg_role": "not_applicable", "invocation_index": None,
                    }
                    self._record(bi, name, "weight", mod.weight)
                    self.ctx = saved_ctx
                    if bi in self.raw_blocks:
                        fn = f"block{bi:02d}_{name.replace('.', '-')}_w.npy"
                        np.save(os.path.join(self.out_dir, "weights", fn),
                                mod.weight.detach().to(torch.float16).cpu().numpy())
        print("[tracer] weights captured", flush=True)

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def flush(self, extra_manifest=None):
        self._stats_f.flush()
        manifest = {"schema_version": SCHEMA_VERSION,
                    "rank": self.rank,
                    "record_kinds": sorted(CANONICAL_KINDS),
                    "dynamic_identity_fields": [
                        "rank", "invocation_index", "observation_index",
                        "sample_index", "trajectory_index", "trajectory_step",
                        "cfg_role",
                    ],
                    "cfg_role_policy": (
                        "unknown unless the caller supplies an observed branch role; "
                        "hook order is never treated as CFG evidence"
                    ),
                    "statistics_population": (
                        "finite tensor elements; n, finite_count, and "
                        "nonfinite_count retain total cardinality"
                    ),
                    "raw_blocks": sorted(self.raw_blocks),
                    "raw_bytes": self._raw_bytes,
                    "hist_bins": HIST_BINS, "pcts": PCTS}
        if extra_manifest:
            manifest.update(extra_manifest)
        with open(os.path.join(self.out_dir, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=1)
        print(f"[tracer] flushed. raw bytes written: {self._raw_bytes/1e9:.2f} GB",
              flush=True)
