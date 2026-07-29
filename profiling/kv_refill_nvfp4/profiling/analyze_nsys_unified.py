#!/usr/bin/env python3
"""Op-type / phase / shape analysis of the unified-engine nsys capture.

Inputs (from profile_nsys_unified.sbatch harvest, cwd = results dir):
  cuda_gpu_kern_sum.csv   global per-kernel totals (both ranks, capture window)
  nvtx_kern_sum.csv       kernels grouped by every enclosing NVTX range
  nvtx_sum.csv            elapsed duration of the outer action-chunk ranges
Outputs: markdown tables on stdout.

Conventions: rank 0 can be supplied as RANK0_PID.  If it is absent, the
lowest PID is used as a legacy fallback and is explicitly labeled an
assumption.  NVTX phase values are attributed kernel-duration sums, not a
hardware GPU-utilization metric or interval-union busy time.
"""
import csv
import os
import re
from collections import defaultdict


CAPTURE_MODE = os.environ.get("NSYS_CAPTURE_MODE", "unspecified")
EXPECTED_PROMPT_CACHE_HITS_ONLY = (
    os.environ.get("EXPECTED_PROMPT_CACHE_HITS_ONLY", "0") == "1"
)

RE_FAMILY = [
    ("nccl (CFG p2p)",            r"ncclDevKernel"),
    ("NVFP4 block-scaled GEMM",   r"block_scaled_ue4m3xf4"),
    ("attention (gemm_mha)",      r"_gemm_mha_v2|fmha|flash"),
    ("conv GEMM (bf16, VAE)",     r"implicit_gemm_fprop"),
    ("GEMM bf16/fp16 (nvjet)",    r"nvjet"),
    ("GEMM other tensorop",       r"cutlass.*gemm"),
    ("layout nchw<->nhwc",        r"nchwToNhwc|nhwcToNchw"),
    ("myelin norm fusion",        r"__myl_.*(MeanSubMulMeanAddSqrt|MulMeanAddSqrt)"),
    ("myelin concat/move",        r"__myl_.*(Conc\w*Move|ConcResh)"),
    ("myelin slice/reshape",      r"__myl_.*(SlicResh|ReshResh)"),
    ("myelin other fusion",       r"__myl_"),
    ("torch copy/cat/gather",     r"direct_copy|copy_kernel|CatArrayBatchedCopy|gather|scatter|index_"),
    ("torch reduce/norm/softmax", r"reduce_kernel|softmax|norm_kernel|welford"),
    # Keep vectorized_layer_norm_kernel out of the broad vectorized_ bucket.
    ("torch elementwise",         r"elementwise_kernel|vectorized_"),
    ("triton",                    r"^triton_"),
    ("other",                     r"."),
]


def family(name):
    for fam, pat in RE_FAMILY:
        if re.search(pat, name):
            return fam
    return "other"


def fmt_ms(ns):
    return f"{ns/1e6:,.1f}"


def read_rows(path):
    rows = list(csv.reader(open(path)))
    hdr_i = next(i for i, r in enumerate(rows) if r and r[0] in ("Time (%)", "NVTX Range"))
    hdr = rows[hdr_i]
    return hdr, [r for r in rows[hdr_i + 1:] if len(r) == len(hdr)]


def chunk_number(name):
    """Return the integer suffix of chunk/action_chunk range names."""
    match = re.fullmatch(r"(?:action_)?chunk-?(\d+)", name.lstrip(":"))
    return int(match.group(1)) if match else None


def expected_chunk_numbers():
    count = int(os.environ.get("EXPECTED_PROFILE_CHUNKS", "0"))
    first_raw = os.environ.get("EXPECTED_FIRST_ACTION_CHUNK")
    if not count or first_raw is None:
        return None
    first = int(first_raw)
    return set(range(first, first + count))


def expected_semantic_counts(chunk_numbers, pid_count):
    """Expected NVTX phase and KV-shape instances for the four-chunk cycle."""
    phase_counts = defaultdict(int)
    shape_counts = defaultdict(int)
    denoise_kv_by_position = {0: 2640, 1: 4400, 2: 6160, 3: 880}
    refill_kv_by_position = {0: 880, 1: 2640, 2: 4400}
    for chunk in chunk_numbers:
        position = chunk % 4
        phase_counts["blk.dit_denoise"] += 4 * pid_count
        shape_counts[("denoise", denoise_kv_by_position[position])] += 4 * pid_count
        if position == 3:
            phase_counts["blk.dit_kv_refill_seed"] += pid_count
            shape_counts[("refill", 0)] += pid_count
        else:
            phase_counts["blk.dit_kv_refill"] += pid_count
            shape_counts[("refill", refill_kv_by_position[position])] += pid_count
    return dict(phase_counts), dict(shape_counts)


def table(title, fam_ns, fam_n, total, inst_note=""):
    print(f"\n### {title}  (total {total/1e9:.3f} s GPU-kernel time{inst_note})\n")
    print("| op type | time ms | % | launches |")
    print("|---|---:|---:|---:|")
    for fam, ns in sorted(fam_ns.items(), key=lambda kv: -kv[1]):
        share = f"{100*ns/total:.1f}%" if total > 0 else "--"
        print(f"| {fam} | {fmt_ms(ns)} | {share} | {fam_n[fam]:,} |")


print(f"NSys capture mode: {CAPTURE_MODE}.")
if CAPTURE_MODE == "timing":
    print(
        "Timing mode uses graph-level CUDA Graph tracing. CUDA Graph node "
        "activities are intentionally absent, so all kernel-attribution tables "
        "below cover only visible non-graph kernel activities and must not be "
        "read as a complete kernel mix or GPU-active-time budget. Outer NVTX "
        "elapsed times and NVTX instance/cardinality checks remain valid."
    )


# ---------------- global ----------------
hdr, rows = read_rows("cuda_gpu_kern_sum.csv")
I = {c: hdr.index(c) for c in ("Total Time (ns)", "Instances", "Name")}
fam_ns, fam_n = defaultdict(float), defaultdict(int)
gtotal = 0.0
for r in rows:
    ns = float(r[I["Total Time (ns)"]])
    fam_ns[family(r[I["Name"]])] += ns
    fam_n[family(r[I["Name"]])] += int(r[I["Instances"]])
    gtotal += ns
table(
    "GLOBAL visible-kernel mix — captured window, BOTH CFG ranks",
    fam_ns,
    fam_n,
    gtotal,
)

# ---------------- per-phase (rank 0) ----------------
hdr, rows = read_rows("nvtx_kern_sum.csv")
I = {c: hdr.index(c) for c in
     ("NVTX Range", "PID", "NVTX Inst", "Kern Inst", "Total Time (ns)", "Kernel Name")}
pids = sorted({int(r[I["PID"]]) for r in rows})
expected_pid_count = int(os.environ.get("EXPECTED_PROFILE_PIDS", "0"))
if expected_pid_count and len(pids) != expected_pid_count:
    raise SystemExit(
        f"expected {expected_pid_count} profiled PIDs, found {len(pids)}: {pids}"
    )
rank0_env = os.environ.get("RANK0_PID")
if rank0_env is not None:
    rank0 = int(rank0_env)
    if rank0 not in pids:
        raise SystemExit(f"RANK0_PID={rank0} is not present in trace PIDs {pids}")
    rank_note = "explicit RANK0_PID"
else:
    rank0 = pids[0]
    rank_note = "legacy lowest-PID assumption; set RANK0_PID to make this explicit"
print(f"\nranks: PIDs={pids} -> selected rank0={rank0} ({rank_note})")

phases = defaultdict(lambda: [defaultdict(float), defaultdict(int), 0.0, 0, defaultdict(float)])
shape_rows = defaultdict(lambda: [0.0, 0, 0])
chunk_ns = defaultdict(float)
chunk_ns_by_pid = defaultdict(lambda: defaultdict(float))
text_encoder_kernel_instances = 0
text_encoder_kernel_ns = 0.0

for r in rows:
    pid = int(r[I["PID"]])
    rng = r[I["NVTX Range"]].lstrip(":")
    ns = float(r[I["Total Time (ns)"]])
    kn = int(r[I["Kern Inst"]])
    name = r[I["Kernel Name"]]
    if rng == "blk.text_encoder":
        # Count every profiled PID.  A warmed prompt-result cache hit may still
        # enter the Python/NVTX wrapper, but it must not launch text-encoder GPU
        # work anywhere in the active capture window.
        text_encoder_kernel_instances += kn
        text_encoder_kernel_ns += ns
    if chunk_number(rng) is not None:
        chunk_ns_by_pid[pid][rng] += ns
        if pid == rank0:
            chunk_ns[rng] += ns
        continue
    if pid != rank0:
        continue
    if rng.startswith("shape."):
        key = rng
        shape_rows[key][0] += ns
        shape_rows[key][1] += kn
        shape_rows[key][2] = max(shape_rows[key][2], int(r[I["NVTX Inst"]]))
        continue
    if not rng.startswith("blk.") and not rng.startswith("trt.") and not rng.startswith("mod."):
        continue
    ph = phases[rng]
    ph[0][family(name)] += ns
    ph[1][family(name)] += kn
    ph[2] += ns
    ph[3] = max(ph[3], int(r[I["NVTX Inst"]]))
    if "ncclDevKernel" in name:
        ph[4]["nccl"] += ns

if EXPECTED_PROMPT_CACHE_HITS_ONLY:
    if text_encoder_kernel_instances:
        raise SystemExit(
            "prompt-cache-only active window contains "
            f"{text_encoder_kernel_instances} blk.text_encoder GPU kernel "
            f"instance(s), totaling {text_encoder_kernel_ns / 1e6:.3f} ms"
        )
    print(
        "\nvalidated prompt-cache-only active window: "
        "blk.text_encoder GPU kernel instances=0"
    )

print("\n### Phase budget — selected rank, captured window\n")
print("| phase | NVTX inst | attributed kernel ms | ex-NCCL ms | ms/instance (ex-NCCL) |")
print("|---|---:|---:|---:|---:|")
for rng, ph in sorted(phases.items(), key=lambda kv: -kv[1][2]):
    ex = ph[2] - ph[4]["nccl"]
    inst = ph[3] or 1
    print(f"| {rng} | {ph[3]} | {fmt_ms(ph[2])} | {fmt_ms(ex)} | {ex/inst/1e6:.2f} |")
tot_chunk = sum(chunk_ns.values())
expected_chunks = int(os.environ.get("EXPECTED_PROFILE_CHUNKS", "0"))
if expected_chunks and len(chunk_ns) != expected_chunks:
    raise SystemExit(
        f"expected {expected_chunks} outer chunk ranges, found {len(chunk_ns)}: "
        f"{sorted(chunk_ns)}"
    )
expected_numbers = expected_chunk_numbers()
actual_numbers = {chunk_number(name) for name in chunk_ns}
if expected_numbers is not None and actual_numbers != expected_numbers:
    raise SystemExit(
        f"outer kernel-attribution ranges are {sorted(actual_numbers)}, expected "
        f"{sorted(expected_numbers)}"
    )
if expected_numbers is not None:
    for pid in pids:
        pid_numbers = {chunk_number(name) for name in chunk_ns_by_pid[pid]}
        if pid_numbers != expected_numbers:
            raise SystemExit(
                f"PID {pid} outer ranges are {sorted(pid_numbers)}, expected "
                f"{sorted(expected_numbers)}"
            )
chunk_names = sorted(chunk_ns, key=chunk_number)
print(f"\nouter ranges {chunk_names[0] if chunk_names else '?'}.."
      f"{chunk_names[-1] if chunk_names else '?'} selected-rank attributed-kernel total: "
      f"{tot_chunk/1e9:.3f} s -> avg "
      f"{tot_chunk/max(len(chunk_ns),1)/1e6:.1f} ms/chunk over {len(chunk_ns)} chunks")

# ---------------- outer action-chunk elapsed time ----------------
# nvtx_sum aggregates the two rank-local instances under each unique chunk
# label. Total/Instances is therefore the mean elapsed duration across ranks.
# This is wall-clock scope duration, not GPU busy time and not additive with the
# attributed kernel-duration total above.
wall_hdr, wall_rows = read_rows("nvtx_sum.csv")
WI = {c: wall_hdr.index(c) for c in
      ("Total Time (ns)", "Instances", "Min (ns)", "Max (ns)", "Range")}
wall_chunks = {}
wall_range_instances = defaultdict(int)
wall_shape_instances = defaultdict(int)
for row in wall_rows:
    name = row[WI["Range"]].lstrip(":")
    instances = int(row[WI["Instances"]])
    wall_range_instances[name] += instances
    shape_match = re.fullmatch(r"shape\.(denoise|refill)\[.*(?:^|,)kv=(\d+)\]", name)
    if shape_match:
        wall_shape_instances[(shape_match.group(1), int(shape_match.group(2)))] += instances
    number = chunk_number(name)
    if number is None:
        continue
    if instances <= 0:
        raise SystemExit(f"outer range {name} has invalid instance count {instances}")
    if expected_pid_count and instances != expected_pid_count:
        raise SystemExit(
            f"outer range {name} has {instances} instances; expected one on "
            f"each of {expected_pid_count} profiled PIDs"
        )
    wall_chunks[number] = {
        "name": name,
        "instances": instances,
        "mean_ns": float(row[WI["Total Time (ns)"]]) / instances,
        "min_ns": float(row[WI["Min (ns)"]]),
        "max_ns": float(row[WI["Max (ns)"]]),
    }
if expected_chunks and len(wall_chunks) != expected_chunks:
    raise SystemExit(
        f"expected {expected_chunks} elapsed outer ranges, found "
        f"{len(wall_chunks)}: {sorted(wall_chunks)}"
    )
if expected_numbers is not None and set(wall_chunks) != expected_numbers:
    raise SystemExit(
        f"elapsed outer ranges are {sorted(wall_chunks)}, expected "
        f"{sorted(expected_numbers)}"
    )
if expected_numbers is not None:
    semantic_pids = expected_pid_count or len(pids)
    expected_phases, expected_shapes = expected_semantic_counts(
        expected_numbers, semantic_pids
    )
    actual_phases = {
        name: wall_range_instances.get(name, 0) for name in expected_phases
    }
    if actual_phases != expected_phases:
        raise SystemExit(
            f"phase NVTX instance counts are {actual_phases}, expected "
            f"{expected_phases} for chunks {sorted(expected_numbers)}"
        )
    actual_shapes = dict(wall_shape_instances)
    if actual_shapes != expected_shapes:
        raise SystemExit(
            f"KV-shape NVTX instance counts are {actual_shapes}, expected "
            f"{expected_shapes} for chunks {sorted(expected_numbers)}"
        )
    if EXPECTED_PROMPT_CACHE_HITS_ONLY:
        reset_chunks = sum(
            number % 4 == 3 for number in expected_numbers
        )
        expected_pipeline = {
            "blk.text_encoder": len(expected_numbers) * semantic_pids,
            "mod.vae_encode": len(expected_numbers) * semantic_pids,
            "blk.image_encoder": reset_chunks * semantic_pids,
            "mod.clip_image_encoder": reset_chunks * semantic_pids,
        }
        actual_pipeline = {
            name: wall_range_instances.get(name, 0)
            for name in expected_pipeline
        }
        if actual_pipeline != expected_pipeline:
            raise SystemExit(
                f"golden pipeline NVTX instance counts are {actual_pipeline}, "
                f"expected {expected_pipeline} for chunks "
                f"{sorted(expected_numbers)}"
            )
        print(
            "validated golden pipeline instances: "
            + ", ".join(
                f"{name}={count}" for name, count in expected_pipeline.items()
            )
        )
    print(
        "\nvalidated phase instances: "
        + ", ".join(f"{name}={count}" for name, count in expected_phases.items())
    )
    print(
        "validated KV-shape instances: "
        + ", ".join(
            f"shape.{phase}[kv={kv}]={count}"
            for (phase, kv), count in sorted(expected_shapes.items())
        )
    )

print("\n### Action-chunk policy-scope elapsed time (outer NVTX; mean across ranks)\n")
print("This is rank-local policy-call scope duration, including CPU work and waits. "
      "It excludes socket receive/dispatch, serialization/network, and profiler "
      "finalization; it is not request end-to-end latency, GPU utilization, or an "
      "additive GPU-busy metric.\n")
print("| action chunk | rank instances | mean ms | min ms | max ms |")
print("|---:|---:|---:|---:|---:|")
for number, values in sorted(wall_chunks.items()):
    print(f"| {number} | {values['instances']} | {values['mean_ns']/1e6:.2f} | "
          f"{values['min_ns']/1e6:.2f} | {values['max_ns']/1e6:.2f} |")
mean_rank_window_ns = sum(values["mean_ns"] for values in wall_chunks.values())
print(f"\nMean-rank policy-scope time for the full {len(wall_chunks)}-action-chunk "
      f"window: {mean_rank_window_ns/1e9:.3f} s "
      f"({mean_rank_window_ns/max(len(wall_chunks), 1)/1e6:.2f} ms/action chunk).")

for rng in ("blk.dit_denoise", "blk.dit_kv_refill", "blk.dit_kv_refill_seed"):
    if rng not in phases:
        continue
    ph = phases[rng]
    table(f"{rng} op-type mix (rank 0)", ph[0], ph[1], ph[2],
          inst_note=f", {ph[3]} instances")

# ---------------- shapes ----------------
print("\n### Shape ranges (rank 0): engine-call cost vs KV prefix length\n")
print("| shape range | calls | kernel ms total | ms/call | launches/call |")
print("|---|---:|---:|---:|---:|")
def kvlen(s):
    m = re.search(r"kv=(\d+)", s)
    return int(m.group(1)) if m else -1
for rng, (ns, kn, inst) in sorted(shape_rows.items(),
                                  key=lambda kv: (kv[0].split("[")[0], kvlen(kv[0]))):
    inst = inst or 1
    print(f"| {rng} | {inst} | {fmt_ms(ns)} | {ns/inst/1e6:.2f} | {kn//inst} |")

# ---------------- top kernels per DiT phase ----------------
for want in ("blk.dit_denoise", "blk.dit_kv_refill"):
    agg = defaultdict(lambda: [0.0, 0])
    for r in rows:
        if int(r[I["PID"]]) != rank0 or r[I["NVTX Range"]].lstrip(":") != want:
            continue
        agg[r[I["Kernel Name"]]][0] += float(r[I["Total Time (ns)"]])
        agg[r[I["Kernel Name"]]][1] += int(r[I["Kern Inst"]])
    tot = sum(v[0] for v in agg.values()) or 1
    print(f"\n### {want}: top 12 kernels (rank 0)\n")
    print("| % | ms | n | kernel |")
    print("|---:|---:|---:|---|")
    for name, (ns, n) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:12]:
        print(f"| {100*ns/tot:.1f}% | {fmt_ms(ns)} | {n:,} | `{name[:110]}` |")
