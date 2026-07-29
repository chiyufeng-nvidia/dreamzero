#!/usr/bin/env python3
"""Aggregate launch metrics from an ``ncu --page details`` text export.

The details page is useful when a per-kernel CSV export omits metrics on a new
architecture.  Only numeric table rows are parsed here.  In particular, NCU's
English recommendation text is *not* parsed as warp-stall data: it is prose,
can wrap across lines, and is not a stable metric interface.

Usage: analyze_ncu_details.py <details.txt(.gz)> [<details.txt(.gz)> ...]

Durations captured with ``--clock-control base`` are suitable for weighting
the sampled launches, not for serving-latency claims.  Use Nsight Systems for
serving-timeline and phase timing.
"""

from __future__ import annotations

import argparse
import gzip
import math
import os
import re
import sys
from collections import defaultdict
from collections.abc import Iterable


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
    ("other",                     r"."),
]


def family(name: str) -> str:
    for fam, pattern in RE_FAMILY:
        if re.search(pattern, name):
            return fam
    return "other"


FIELD = {
    "Compute (SM) Throughput": "sm_sol",
    "Memory Throughput": "mem_sol",  # select only the percentage instance
    "DRAM Throughput": "dram_sol",
    "Duration": "dur_us",
    "Achieved Occupancy": "occ",
}

# NCU's details table has two or more spaces between its three columns.  Keep
# the accepted unit deliberately broad; FIELD limits which table rows matter.
ROW = re.compile(
    r"^\s{4}(.+?)\s{2,}(\S*)\s+"
    r"([-+]?(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*$"
)
HEADER = re.compile(
    r"^\s{2}(.*?)\s+\((\d+),\s*(\d+),\s*(\d+)\)x"
    r"\((\d+),\s*(\d+),\s*(\d+)\), Context\s+(\d+),\s*"
    r"Stream\s+(\d+),\s*Device\s+(\d+),\s*CC\s+([0-9.]+)"
)
NVTX_STACK_ENTRY = re.compile(r"^\s{8}<\d+,(.+)>\s*$")
ACTION_CHUNK_RANGE = re.compile(r"^(?:action_)?chunk-?(\d+)$")
SHAPE_RANGE = re.compile(r"^shape\.(denoise|refill)\[.*?,kv=(\d+)\]$")


def duration_us(value: float, unit: str) -> float:
    """Normalize an NCU duration value to microseconds."""

    factors = {"ns": 1e-3, "us": 1.0, "ms": 1e3, "s": 1e6}
    try:
        return value * factors[unit]
    except KeyError as exc:
        raise ValueError(f"unsupported Duration unit: {unit!r}") from exc


def parse(path: str) -> list[dict[str, object]]:
    launches: list[dict[str, object]] = []
    cur: dict[str, object] | None = None
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", errors="replace") as stream:
        for line in stream:
            header = HEADER.match(line.rstrip())
            if header:
                cur = {
                    "launch_index": len(launches),
                    "kernel": header.group(1),
                    "grid": tuple(int(header.group(i)) for i in range(2, 5)),
                    "block": tuple(int(header.group(i)) for i in range(5, 8)),
                    "context": int(header.group(8)),
                    "stream": int(header.group(9)),
                    "device": int(header.group(10)),
                    "compute_capability": header.group(11),
                    "nvtx_stack": [],
                    "sampling_unreliable": False,
                }
                launches.append(cur)
                continue
            if cur is None:
                continue
            stack_entry = NVTX_STACK_ENTRY.match(line.rstrip())
            if stack_entry:
                cur["nvtx_stack"].append(stack_entry.group(1))
                continue
            if "Sampling interval is larger than 10% of the workload duration" in line:
                cur["sampling_unreliable"] = True
                continue
            match = ROW.match(line.rstrip())
            if not match:
                continue
            metric_name, unit, raw_value = (
                match.group(1).strip(),
                match.group(2),
                match.group(3),
            )
            key = FIELD.get(metric_name)
            if key is None:
                continue
            value = float(raw_value.replace(",", ""))
            if key == "dur_us":
                cur[key] = duration_us(value, unit)
            elif key == "mem_sol" and unit != "%":
                # A later section also has a bandwidth-valued "Memory
                # Throughput" row.  It is not the SOL percentage.
                continue
            elif unit == "%":
                cur.setdefault(key, value)
    for launch in launches:
        stack = [str(item) for item in launch["nvtx_stack"]]
        chunks = [
            int(match.group(1))
            for item in stack
            if (match := ACTION_CHUNK_RANGE.fullmatch(item)) is not None
        ]
        if len(chunks) == 1:
            launch["action_chunk"] = chunks[0]
        phases = [item for item in stack if item.startswith("blk.dit_")]
        if len(phases) == 1:
            launch["phase"] = phases[0]
        shapes = [match for item in stack if (match := SHAPE_RANGE.fullmatch(item))]
        if len(shapes) == 1:
            launch["shape_phase"] = shapes[0].group(1)
            launch["expected_kv"] = int(shapes[0].group(2))
    return launches


def _validated_launches(path: str) -> list[dict[str, object]]:
    launches = parse(path)
    if not launches:
        raise ValueError(f"no NCU kernel launches found in {path}")
    for index, launch in enumerate(launches):
        duration = launch.get("dur_us")
        if duration is None:
            raise ValueError(
                f"launch {index} ({launch['kernel']}) has no Duration metric in {path}"
            )
        duration = float(duration)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(
                f"launch {index} ({launch['kernel']}) Duration must be finite and "
                f"positive, got {duration!r} us"
            )
    return launches


def _kernel_matches(kernel: str, expected: str) -> bool:
    if expected.startswith("regex:"):
        return re.search(expected.removeprefix("regex:"), kernel) is not None
    return kernel == expected


def validate_capture(
    launches: list[dict[str, object]],
    *,
    expected_launches: int | None = None,
    expected_phase: str | None = None,
    expected_kernel: str | None = None,
    expected_action_chunk: int | None = None,
    expected_first_action_chunk: int | None = None,
    expected_last_action_chunk: int | None = None,
    expected_shape_phase: str | None = None,
    expected_kv: int | None = None,
) -> None:
    """Fail closed when report metadata disagrees with the requested capture."""

    if expected_launches is not None and len(launches) != expected_launches:
        raise ValueError(
            f"report contains {len(launches)} launches; expected {expected_launches}"
        )
    require_action_range = any(
        value is not None
        for value in (
            expected_action_chunk,
            expected_first_action_chunk,
            expected_last_action_chunk,
        )
    )
    for index, launch in enumerate(launches):
        stack = [str(name) for name in launch.get("nvtx_stack", [])]
        kernel = str(launch["kernel"])
        action_chunks = [
            int(match.group(1))
            for name in stack
            if (match := ACTION_CHUNK_RANGE.fullmatch(name)) is not None
        ]
        if require_action_range and len(action_chunks) != 1:
            raise ValueError(
                f"launch {index} ({kernel}) has action ranges {action_chunks}; "
                "expected exactly one action_chunk range"
            )
        action_chunk = action_chunks[0] if action_chunks else None
        if expected_action_chunk is not None and action_chunk != expected_action_chunk:
            raise ValueError(
                f"launch {index} is in action_chunk{action_chunk}; expected "
                f"action_chunk{expected_action_chunk}"
            )
        if (
            expected_first_action_chunk is not None
            and action_chunk < expected_first_action_chunk
        ) or (
            expected_last_action_chunk is not None
            and action_chunk > expected_last_action_chunk
        ):
            raise ValueError(
                f"launch {index} is in action_chunk{action_chunk}, outside requested "
                f"window [{expected_first_action_chunk}, {expected_last_action_chunk}]"
            )
        if expected_phase is not None and expected_phase not in stack:
            raise ValueError(
                f"launch {index} ({kernel}) lacks expected NVTX phase "
                f"{expected_phase!r}; stack={stack}"
            )
        if expected_kernel is not None and not _kernel_matches(kernel, expected_kernel):
            raise ValueError(
                f"launch {index} kernel {kernel!r} does not match "
                f"{expected_kernel!r}"
            )
        if expected_shape_phase is not None or expected_kv is not None:
            if expected_shape_phase is None or expected_kv is None:
                raise ValueError(
                    "expected_shape_phase and expected_kv must be specified together"
                )
            shape_prefix = f"shape.{expected_shape_phase}["
            shape_ranges = [name for name in stack if name.startswith(shape_prefix)]
            expected_suffix = f",kv={expected_kv}]"
            if len(shape_ranges) != 1 or not shape_ranges[0].endswith(expected_suffix):
                raise ValueError(
                    f"launch {index} ({kernel}) has shape ranges {shape_ranges}; "
                    f"expected one {shape_prefix}...,kv={expected_kv}] range"
                )


def _format_average(values: dict[str, float], key: str) -> str:
    denominator = values.get(f"{key}_w", 0.0)
    if not denominator:
        return "—"
    return f"{values[key] / denominator:.1f}"


def _render(path: str, launches: list[dict[str, object]]) -> str:
    name = os.path.basename(os.path.dirname(os.path.abspath(path))) or path
    families: defaultdict[str, defaultdict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    for launch in launches:
        fam = family(str(launch["kernel"]))
        weight = float(launch.get("dur_us", 0.0))
        values = families[fam]
        values["t"] += weight
        values["n"] += 1
        for key in ("sm_sol", "mem_sol", "dram_sol", "occ"):
            if key in launch and weight > 0:
                values[key] += float(launch[key]) * weight
                values[f"{key}_w"] += weight

    total = sum(values["t"] for values in families.values())
    lines = [
        f"\n## {name}: intra-kernel profile "
        f"({len(launches)} launches, details-derived)\n",
        "| family | time % | launches | SM SOL % | Mem SOL % | DRAM SOL % | achieved occ % |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for fam, values in sorted(families.items(), key=lambda item: -item[1]["t"]):
        time_share = "—" if total <= 0 else f"{100 * values['t'] / total:.1f}%"
        lines.append(
            f"| {fam} | {time_share} | {values['n']:.0f} | "
            f"{_format_average(values, 'sm_sol')} | "
            f"{_format_average(values, 'mem_sol')} | "
            f"{_format_average(values, 'dram_sol')} | "
            f"{_format_average(values, 'occ')} |"
        )

    unreliable = sum(bool(launch.get("sampling_unreliable")) for launch in launches)
    lines.extend(
        [
            "",
            f"Sampling warning: {unreliable}/{len(launches)} launches report an "
            "interval larger than 10% of kernel duration; per-PC sampling evidence "
            "for those launches is low-confidence.",
            "",
            "Warp stalls are intentionally not inferred from NCU recommendation prose. "
            "Query explicit sampled counters instead, for example "
            "`veloq ncu warp-stalls REPORT.ncu-rep --row-id launch:N --by reason`.",
        ]
    )
    return "\n".join(lines)


def render(path: str) -> str:
    return _render(path, _validated_launches(path))


def main(argv: Iterable[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--expected-launches", type=int)
    parser.add_argument("--expected-phase")
    parser.add_argument("--expected-kernel")
    parser.add_argument("--expected-action-chunk", type=int)
    parser.add_argument("--expected-first-action-chunk", type=int)
    parser.add_argument("--expected-last-action-chunk", type=int)
    parser.add_argument("--expected-shape-phase", choices=("denoise", "refill"))
    parser.add_argument("--expected-kv", type=int)
    args = parser.parse_args(list(argv))
    if (args.expected_shape_phase is None) != (args.expected_kv is None):
        parser.error("--expected-shape-phase and --expected-kv must be used together")
    for path in args.paths:
        launches = _validated_launches(path)
        validate_capture(
            launches,
            expected_launches=args.expected_launches,
            expected_phase=args.expected_phase,
            expected_kernel=args.expected_kernel,
            expected_action_chunk=args.expected_action_chunk,
            expected_first_action_chunk=args.expected_first_action_chunk,
            expected_last_action_chunk=args.expected_last_action_chunk,
            expected_shape_phase=args.expected_shape_phase,
            expected_kv=args.expected_kv,
        )
        print(_render(path, launches))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
