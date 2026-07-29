"""Analyze DiT layer traces: classify numerical distributions and plot figures.

Inputs: a trace dir produced by extract_dit_traces.py
  stats.jsonl   summary records (per block/module/kind/phase: moments + 256-bin hist)
  raw/*.npy     full float16 tensors for the raw-blocks (optional, deep dives)
  weights/*.npy raw weights for the raw-blocks (optional)

Outputs (fig dir):
  block{ii}_{phase}.png      per-block grid: module histograms (log-y), fitted
                             normal + Laplace overlays, shape classification
  trends_{metric}.png        std / absmax / excess-kurtosis / skew vs block index,
                             per module type, refill vs denoise vs weights
  raw_{...}.png              deep dives per raw tensor: linear+log histograms,
                             normal/Laplace overlay, and the NVFP4-relevant
                             per-16-element-group absmax spread
  distribution_summary.csv   versioned v2 rows with capture identity, tensor
                             metadata, finite/non-finite counts, and shape class

Shape classification (moment-based, validated against the histogram):
  ~uniform        excess kurtosis < -1.0
  ~normal         |skew| < 0.3 and |exkurt| < 0.5
  ~laplace        |skew| < 0.5 and 2 < exkurt < 5
  heavy-tailed    exkurt >= 5 (leptokurtic beyond Laplace)
  skewed          |skew| >= 1
  intermediate    otherwise
  (+ ' bimodal?' flag if the smoothed histogram has 2+ well-separated modes)

Runs anywhere with numpy/matplotlib (no torch). scipy optional.
"""
import argparse
import collections
import csv
import glob
import json
import math
import os

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError:  # Summary conversion remains usable report-side.
    matplotlib = None
    plt = None

SUMMARY_SCHEMA_VERSION = 2
KIND_ALIASES = {
    "in": "input",
    "input": "input",
    "out": "output",
    "output": "output",
    "weight": "weight",
}
STAT_FIELDS = ("mean", "std", "min", "max", "absmax", "skew", "exkurt")


def require_plotting():
    if plt is None:
        raise RuntimeError(
            "matplotlib is required for distribution figures; install the GPU "
            "analysis environment or run only load_records/summary_csv"
        )


def classify(skew, exkurt, hist):
    if exkurt < -1.0:
        base = "~uniform"
    elif abs(skew) < 0.3 and abs(exkurt) < 0.5:
        base = "~normal"
    elif abs(skew) < 0.5 and 2.0 < exkurt < 5.0:
        base = "~laplace"
    elif exkurt >= 5.0:
        base = "heavy-tailed"
    elif abs(skew) >= 1.0:
        base = "skewed"
    else:
        base = "intermediate"
    h = np.asarray(hist, dtype=float)
    if h.sum() > 0:
        k = np.ones(9) / 9.0
        hs = np.convolve(h / h.max(), k, mode="same")
        peaks = [i for i in range(2, len(hs) - 2)
                 if hs[i] > hs[i - 2] and hs[i] > hs[i + 2] and hs[i] > 0.15]
        merged = []
        for p in peaks:
            if not merged or p - merged[-1] > 16:
                merged.append(p)
        if len(merged) >= 2:
            base += " bimodal?"
    return base


def overlay_pdfs(ax, lo, hi, mean, std, total, bins):
    xs = np.linspace(lo, hi, 400)
    w = (hi - lo) / bins
    if std > 0:
        ax.plot(xs, total * w * np.exp(-0.5 * ((xs - mean) / std) ** 2)
                / (std * np.sqrt(2 * np.pi)), lw=1.0, color="tab:red", label="normal fit")
        b = std / np.sqrt(2)
        ax.plot(xs, total * w * np.exp(-np.abs(xs - mean) / b) / (2 * b),
                lw=1.0, color="tab:green", ls="--", label="laplace fit")


def load_records(trace_dir):
    recs = []
    with open(os.path.join(trace_dir, "stats.jsonl")) as f:
        for line_number, line in enumerate(f, 1):
            raw = json.loads(line)
            kind = raw.get("kind")
            if kind not in KIND_ALIASES:
                raise ValueError(
                    f"stats.jsonl line {line_number} has unknown kind {kind!r}"
                )
            record = dict(raw)
            record["kind"] = KIND_ALIASES[kind]
            record["schema_version"] = int(raw.get("schema_version", 1))

            # Version-1 traces did not capture these identities.  Keep them
            # readable, but leave unavailable evidence blank rather than
            # synthesizing a rank, invocation, sample, or branch role.
            for field in (
                "rank", "invocation_index", "observation_index",
                "sample_index", "trajectory_index", "trajectory_step",
            ):
                record.setdefault(field, None)
            record.setdefault("cfg_role", "unknown")
            record.setdefault("shape", None)
            record.setdefault("dtype", None)
            record.setdefault("finite_count", None)
            record.setdefault("nonfinite_count", None)
            recs.append(record)
    return recs


def has_finite_statistics(record):
    if record.get("n", 0) == 0:
        return False
    finite_count = record.get("finite_count")
    if finite_count is not None and int(finite_count) == 0:
        return False
    return all(
        isinstance(record.get(field), (int, float))
        and math.isfinite(float(record[field]))
        for field in STAT_FIELDS
    )


def shape_class(record):
    if not has_finite_statistics(record):
        return "unclassified-no-finite-values"
    return classify(record["skew"], record["exkurt"], record["hist_counts"])


def module_type(m):
    for t in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
              "cross_attn.q", "cross_attn.k_img", "cross_attn.v_img",
              "cross_attn.k", "cross_attn.v", "cross_attn.o",
              "ffn.0", "ffn.2"):
        if m == t or m.endswith(t):
            return t
    return m


def per_block_grids(recs, fig_dir):
    require_plotting()
    keys = collections.defaultdict(list)
    for r in recs:
        if not has_finite_statistics(r) or r["kind"] == "weight":
            continue
        keys[(r["block"], r["phase"])].append(r)
    for (block, phase), rows in sorted(keys.items()):
        # one representative record per (module, kind): first occurrence
        seen, cells = set(), []
        for r in rows:
            k = (r["module"], r["kind"])
            if k not in seen:
                seen.add(k)
                cells.append(r)
        cells.sort(key=lambda r: (module_type(r["module"]), r["kind"]))
        n = len(cells)
        cols = 6
        rows_n = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows_n, cols, figsize=(4 * cols, 2.6 * rows_n))
        axes = np.atleast_2d(axes)
        for i, r in enumerate(cells):
            ax = axes[i // cols][i % cols]
            h = np.asarray(r["hist_counts"], float)
            edges = np.linspace(r["hist_lo"], r["hist_hi"], len(h) + 1)
            ax.stairs(h, edges, fill=True, alpha=0.6)
            overlay_pdfs(ax, r["hist_lo"], r["hist_hi"], r["mean"], r["std"],
                         h.sum(), len(h))
            cls = shape_class(r)
            ax.set_title(f"{r['module']} [{r['kind']}]\n{cls}  "
                         f"sk={r['skew']:.2f} xk={r['exkurt']:.1f}", fontsize=7)
            ax.set_yscale("log")
            ax.tick_params(labelsize=6)
        for j in range(n, rows_n * cols):
            axes[j // cols][j % cols].axis("off")
        fig.suptitle(f"block {block:02d} — {phase} (log-y hist, red=normal, green=laplace)",
                     fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(os.path.join(fig_dir, f"block{block:02d}_{phase}.png"), dpi=110)
        plt.close(fig)
        print(f"[analyze] wrote block{block:02d}_{phase}.png ({n} panels)")


def trend_figures(recs, fig_dir):
    require_plotting()
    groups = collections.defaultdict(dict)   # (phase,kind,mtype) -> {block: rec}
    for r in recs:
        if not has_finite_statistics(r):
            continue
        key = (r["phase"], r["kind"], module_type(r["module"]))
        groups[key].setdefault(r["block"], r)   # first record per block
    metrics = ["std", "absmax", "exkurt", "skew"]
    mtypes = sorted({k[2] for k in groups})
    for metric in metrics:
        fig, axes = plt.subplots(3, 4, figsize=(20, 10), sharex=True)
        for i, mt in enumerate(mtypes[:12]):
            ax = axes[i // 4][i % 4]
            for (phase, kind), style in [(("refill", "input"), "tab:blue"),
                                         (("denoise", "input"), "tab:orange"),
                                         (("refill", "output"), "tab:cyan"),
                                         (("denoise", "output"), "tab:red"),
                                         (("static", "weight"), "black")]:
                g = groups.get((phase, kind, mt))
                if not g:
                    continue
                xs = sorted(g)
                ax.plot(xs, [g[b][metric] for b in xs], color=style, lw=1.2,
                        label=f"{phase}/{kind}")
            ax.set_title(mt, fontsize=9)
            ax.tick_params(labelsize=7)
            if metric in ("absmax", "std"):
                ax.set_yscale("log")
        axes[0][0].legend(fontsize=6)
        fig.suptitle(f"{metric} vs block index (per module type)", fontsize=12)
        fig.supxlabel("block index")
        fig.tight_layout(rect=(0, 0.02, 1, 0.97))
        fig.savefig(os.path.join(fig_dir, f"trends_{metric}.png"), dpi=110)
        plt.close(fig)
        print(f"[analyze] wrote trends_{metric}.png")


def raw_deep_dives(trace_dir, fig_dir, group=16, max_files=64):
    require_plotting()
    all_files = sorted(glob.glob(os.path.join(trace_dir, "raw", "*.npy")))
    # Round-robin across (block, phase) groups so every raw block gets coverage
    # instead of alphabetical bias toward block00/01.
    import re
    buckets = collections.defaultdict(list)
    for f in all_files:
        m = re.search(r"(refill|denoise).*block(\d+)", os.path.basename(f))
        buckets[(m.group(2), m.group(1)) if m else ("?", "?")].append(f)
    files, i = [], 0
    while len(files) < min(max_files, len(all_files)):
        added = False
        for k in sorted(buckets):
            if i < len(buckets[k]):
                files.append(buckets[k][i])
                added = True
                if len(files) >= max_files:
                    break
        if not added:
            break
        i += 1
    for fp in files:
        arr = np.load(fp).astype(np.float32)
        flat = arr.reshape(-1)
        name = os.path.basename(fp)[:-4]
        fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
        for ax, log in ((axes[0], False), (axes[1], True)):
            h, edges = np.histogram(flat, bins=256)
            ax.stairs(h, edges, fill=True, alpha=0.6)
            overlay_pdfs(ax, edges[0], edges[-1], flat.mean(), flat.std(),
                         flat.size, 256)
            if log:
                ax.set_yscale("log")
            ax.set_title(("log-y " if log else "") + "histogram", fontsize=9)
        # NVFP4-relevant: per-16-element-group absmax spread along the last dim
        g = arr.reshape(-1, arr.shape[-1])
        usable = (g.shape[-1] // group) * group
        gm = np.abs(g[:, :usable].reshape(g.shape[0], -1, group)).max(axis=-1).reshape(-1)
        axes[2].hist(np.log2(gm[gm > 0] / gm.max()), bins=128)
        axes[2].set_title(f"per-{group}-elem group absmax\n(log2 rel. to tensor absmax)",
                          fontsize=9)
        axes[2].set_xlabel("log2(group_absmax / tensor_absmax)")
        sk = ((flat - flat.mean()) ** 3).mean() / (flat.std() ** 3 + 1e-12)
        xk = ((flat - flat.mean()) ** 4).mean() / (flat.std() ** 4 + 1e-12) - 3
        fig.suptitle(f"{name}   n={flat.size:,}  std={flat.std():.4g} "
                     f"absmax={np.abs(flat).max():.4g} skew={sk:.2f} exkurt={xk:.1f}",
                     fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(os.path.join(fig_dir, f"raw_{name}.png"), dpi=110)
        plt.close(fig)
        print(f"[analyze] wrote raw_{name}.png")


def summary_csv(recs, fig_dir):
    path = os.path.join(fig_dir, "distribution_summary.csv")
    cols = [
        "schema_version", "rank", "invocation_index", "observation_index",
        "sample_index", "trajectory_index", "trajectory_step", "cfg_role",
        "phase", "chunk", "step", "timestep", "block", "module", "kind",
        "shape", "dtype", "n", "finite_count", "nonfinite_count",
        "mean", "std", "min", "max", "absmax", "skew", "exkurt",
        "shape_class",
    ]
    emitted = 0
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in recs:
            if r.get("n", 0) == 0:
                continue
            row = {field: r.get(field) for field in cols}
            # The output contract is v2 even when its source row was a readable
            # v1 record.  Missing v1 identity stays empty in the CSV.
            row["schema_version"] = SUMMARY_SCHEMA_VERSION
            row["shape"] = (json.dumps(r.get("shape"), separators=(",", ":"))
                            if r.get("shape") is not None else None)
            row["shape_class"] = shape_class(r)
            w.writerow({key: "" if value is None else value
                        for key, value in row.items()})
            emitted += 1
    print(f"[analyze] wrote {path} ({emitted} records, schema v2)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--fig-dir", default=None)
    ap.add_argument("--skip-raw", action="store_true")
    args = ap.parse_args()
    fig_dir = args.fig_dir or os.path.join(args.trace_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    recs = load_records(args.trace_dir)
    print(f"[analyze] {len(recs)} stat records loaded")
    summary_csv(recs, fig_dir)
    trend_figures(recs, fig_dir)
    per_block_grids(recs, fig_dir)
    if not args.skip_raw:
        raw_deep_dives(args.trace_dir, fig_dir)
    # headline: shape-class census
    census = collections.Counter(
        (r["phase"], r["kind"], shape_class(r))
        for r in recs if r.get("n", 0)
    )
    print("[analyze] shape-class census (phase, kind, class -> count):")
    for k, v in sorted(census.items()):
        print("   ", k, v)


if __name__ == "__main__":
    main()
