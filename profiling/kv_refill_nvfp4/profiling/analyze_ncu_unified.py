#!/usr/bin/env python3
"""Parse native NCU CSV evidence and render kernel-family summaries.

Usage: analyze_ncu_unified.py <module_dir> [<module_dir> ...]
       analyze_ncu_unified.py --native-csv RAW.csv --output-dir OUT [--details DETAILS]

Each directory must contain ``per_kernel_summary.csv``.  Rows are grouped by
``(kernel name, grid, block)`` because one generated kernel name may be used at
multiple shapes with very different performance.  Missing counters remain
missing; they are never converted to a numeric zero.

The native mode consumes the long-form CSV produced by ``ncu --page details
--csv --print-metric-name name``.  It preserves every requested metric
(including unknown metrics) and keys launches by their native
launch/process/device/context/kernel/shape identity.  Numeric normalization is
descriptor-driven; the raw value and unit are retained alongside every
normalized value.

Durations captured with ``--clock-control base`` are suitable for weighting
the sample only.  Use Nsight Systems for serving-timeline timing.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import re
import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    from groot.vla.profiling.ncu_source import parse_source_correlation_csv
except ModuleNotFoundError:
    # Direct execution places only this script's directory on sys.path.
    repository_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repository_root))
    from groot.vla.profiling.ncu_source import parse_source_correlation_csv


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


def family(name: str) -> str:
    for fam, pattern in RE_FAMILY:
        if re.search(pattern, name):
            return fam
    return "other"


@dataclass(frozen=True)
class MetricDescriptor:
    """Semantic and normalization policy for one native NCU metric."""

    semantic: str
    family: str
    kind: str
    canonical_unit: str | None
    aggregation: str


def _descriptor(
    semantic: str,
    family_name: str,
    kind: str,
    unit: str | None,
    aggregation: str,
) -> MetricDescriptor:
    return MetricDescriptor(semantic, family_name, kind, unit, aggregation)


# Exact names get stable, short semantic aliases. Architecture- or
# version-specific metrics are still retained by ``describe_metric`` under
# their native name and assigned to a broader evidence family.
KNOWN_METRICS: dict[str, MetricDescriptor] = {
    "gpu__time_duration.sum": _descriptor(
        "dur_us", "duration", "duration", "us", "sum"
    ),
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": _descriptor(
        "sm_sol", "sm_sol", "percentage", "%", "duration_weighted_mean"
    ),
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed": _descriptor(
        "mem_sol", "memory_sol", "percentage", "%", "duration_weighted_mean"
    ),
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": _descriptor(
        "dram_sol", "dram_sol", "percentage", "%", "duration_weighted_mean"
    ),
    "sm__warps_active.avg.pct_of_peak_sustained_active": _descriptor(
        "occ", "occupancy_resources_waves", "percentage", "%", "duration_weighted_mean"
    ),
    "sm__maximum_warps_per_active_cycle_pct": _descriptor(
        "theoretical_occ",
        "occupancy_resources_waves",
        "percentage",
        "%",
        "duration_weighted_mean",
    ),
    "dram__bytes.sum": _descriptor(
        "dram_b", "dram_total", "bytes", "byte", "sum"
    ),
    "dram__bytes_read.sum": _descriptor(
        "dram_read_b", "dram_read", "bytes", "byte", "sum"
    ),
    "dram__bytes_write.sum": _descriptor(
        "dram_write_b", "dram_write", "bytes", "byte", "sum"
    ),
    "lts__t_bytes.sum": _descriptor(
        "l2_b", "l2_total", "bytes", "byte", "sum"
    ),
    "lts__t_bytes_op_read.sum": _descriptor(
        "l2_read_b", "l2_read", "bytes", "byte", "sum"
    ),
    "lts__t_bytes_op_write.sum": _descriptor(
        "l2_write_b", "l2_write", "bytes", "byte", "sum"
    ),
    "lts__t_sector_hit_rate.pct": _descriptor(
        "l2_hit_pct", "l2_hit", "percentage", "%", "duration_weighted_mean"
    ),
    "l1tex__t_sector_hit_rate.pct": _descriptor(
        "l1_tex_hit_pct", "l1_tex", "percentage", "%", "duration_weighted_mean"
    ),
    # These are deliberately distinct native measurements.  In particular,
    # ADU/CBU pipeline counts must not be added to SASS per-thread operation
    # counts merely because they are candidates for the same diagnostic role.
    "smsp__sass_thread_inst_executed_op_integer_pred_on.sum": _descriptor(
        "sass_integer_inst",
        "instruction_integer",
        "count",
        "count",
        "sum",
    ),
    "smsp__inst_executed_pipe_adu.sum": _descriptor(
        "adu_pipe_inst",
        "instruction_integer",
        "count",
        "count",
        "sum",
    ),
    "smsp__sass_thread_inst_executed_op_control_pred_on.sum": _descriptor(
        "sass_control_inst",
        "instruction_control",
        "count",
        "count",
        "sum",
    ),
    "smsp__sass_thread_inst_executed_op_branch_pred_on.sum": _descriptor(
        "sass_branch_inst",
        "instruction_control",
        "count",
        "count",
        "sum",
    ),
    "smsp__inst_executed_pipe_cbu.sum": _descriptor(
        "cbu_pipe_inst",
        "instruction_control",
        "count",
        "count",
        "sum",
    ),
}


# NCU metric spellings and availability vary by release and architecture.  A
# role therefore names candidates rather than pretending that one spelling is
# universally present.  Candidate metrics remain separate throughout parsing
# and aggregation because SASS per-thread counts and pipeline instruction
# counts do not have interchangeable semantics.
DIAGNOSTIC_METRIC_CANDIDATES: dict[str, tuple[str, ...]] = {
    "theoretical_occupancy": (
        "sm__maximum_warps_per_active_cycle_pct",
    ),
    "integer_instructions": (
        "smsp__sass_thread_inst_executed_op_integer_pred_on.sum",
        "smsp__inst_executed_pipe_adu.sum",
    ),
    "control_instructions": (
        "smsp__sass_thread_inst_executed_op_control_pred_on.sum",
        "smsp__sass_thread_inst_executed_op_branch_pred_on.sum",
        "smsp__inst_executed_pipe_cbu.sum",
    ),
}

_DIAGNOSTIC_METRIC_LABELS = {
    "sm__maximum_warps_per_active_cycle_pct": "theoretical occ",
    "smsp__sass_thread_inst_executed_op_integer_pred_on.sum": "SASS integer",
    "smsp__inst_executed_pipe_adu.sum": "ADU pipe",
    "smsp__sass_thread_inst_executed_op_control_pred_on.sum": "SASS control",
    "smsp__sass_thread_inst_executed_op_branch_pred_on.sum": "SASS branch",
    "smsp__inst_executed_pipe_cbu.sum": "CBU pipe",
}

# Compatibility surface used by the historical per-kernel summary parser.
METRICS = {name: descriptor.semantic for name, descriptor in KNOWN_METRICS.items()}


def classify_metric(metric_name: str) -> str:
    """Classify a native counter without inferring unavailable evidence."""

    name = metric_name.lower()
    exact = KNOWN_METRICS.get(metric_name)
    if exact is not None:
        return exact.family
    if "time_duration" in name:
        return "duration"
    if name.startswith("dram__"):
        if "read" in name:
            return "dram_read"
        if "write" in name:
            return "dram_write"
        if "throughput" in name:
            return "dram_sol"
        return "dram_total"
    if name.startswith(("lts__", "ltc__")):
        if "hit" in name:
            return "l2_hit"
        if "read" in name:
            return "l2_read"
        if "write" in name:
            return "l2_write"
        return "l2_total"
    if name.startswith("launch__") and any(
        token in name
        for token in (
            "occupancy",
            "registers_per_thread",
            "shared_mem_per_block",
            "waves_per_multiprocessor",
            "blocks_per_sm",
        )
    ):
        return "occupancy_resources_waves"
    if "bank_conflict" in name or "bank_conflicts" in name:
        return "shared_bank_conflicts"
    if "shared" in name and name.startswith(("l1tex__", "sm__", "smsp__", "launch__")):
        return "shared_memory"
    if name.startswith("l1tex__") or "tex__" in name:
        return "l1_tex"
    if "issue_stalled" in name or re.search(r"(?:^|__)stalls?(?:_|\.)", name):
        return "explicit_stalls"
    if any(
        token in name
        for token in (
            "occupancy",
            "registers_per_thread",
            "shared_mem_per_block",
            "waves_per_multiprocessor",
            "warps_active",
            "blocks_per_sm",
        )
    ):
        return "occupancy_resources_waves"
    if any(
        token in name
        for token in (
            "warps_eligible",
            "eligible_warps",
            "issue_active",
            "scheduler",
            "warps_launched",
        )
    ):
        return "scheduler_eligible"

    if "ops_path_tensor_op" in name:
        return "tensor_math_operations"

    has_instruction_count = any(
        token in name
        for token in (
            "inst_executed",
            "inst_issued",
            "instruction",
            "sass_thread_inst",
        )
    )
    if not has_instruction_count:
        if "pipe_tensor" in name:
            return "tensor_pipeline"
        if "pipe_fp" in name:
            return "fp_pipeline"
        if "pipe_alu" in name:
            return "integer_pipeline"
        if "pipe_lsu" in name:
            return "load_store_pipeline"
    is_instruction = has_instruction_count
    if is_instruction:
        if any(token in name for token in ("tensor", "wgmma", "hmma", "imma", "mma")):
            return "instruction_tensor"
        if any(
            token in name
            for token in (
                "load",
                "store",
                "ldst",
                "pipe_lsu",
                "_op_ld",
                "_op_st",
                "_op_memory",
            )
        ):
            return "instruction_load_store"
        if any(
            token in name
            for token in (
                "branch",
                "control",
                "jump",
                "_op_bra",
                "barrier",
                "pipe_cbu",
            )
        ):
            return "instruction_control"
        if any(
            token in name
            for token in (
                "integer",
                "_op_iadd",
                "_op_imul",
                "_op_imad",
                "pipe_alu",
                "pipe_adu",
            )
        ):
            return "instruction_integer"
        if any(
            token in name
            for token in (
                "_op_fadd",
                "_op_fmul",
                "_op_ffma",
                "_op_dadd",
                "_op_dmul",
                "_op_dfma",
                "fp16",
                "fp32",
                "fp64",
                "pipe_fp",
            )
        ):
            return "instruction_fp"
        return "instruction"
    if metric_name == "sm__throughput.avg.pct_of_peak_sustained_elapsed":
        return "sm_sol"
    if metric_name == "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed":
        return "memory_sol"
    return "unknown"


_MISSING_VALUES = {"", "-", "--", "n/a", "na", "not available"}


def _numeric_value(raw_value: str) -> float | None:
    cleaned = raw_value.strip()
    if cleaned.lower() in _MISSING_VALUES:
        return None
    try:
        value = float(cleaned.replace(",", ""))
    except ValueError:
        return None
    if not math.isfinite(value):
        raise ValueError(
            f"metric value must be finite and positive where required, got {raw_value!r}"
        )
    return value


_DURATION_FACTORS = {
    "ns": 1e-3,
    "nsecond": 1e-3,
    "nseconds": 1e-3,
    "us": 1.0,
    "µs": 1.0,
    "μs": 1.0,
    "usecond": 1.0,
    "useconds": 1.0,
    "ms": 1e3,
    "msecond": 1e3,
    "mseconds": 1e3,
    "s": 1e6,
    "second": 1e6,
    "seconds": 1e6,
}
_BYTE_FACTORS = {
    "b": 1.0,
    "byte": 1.0,
    "bytes": 1.0,
    "kbyte": 1e3,
    "kbytes": 1e3,
    "kb": 1e3,
    "mbyte": 1e6,
    "mbytes": 1e6,
    "mb": 1e6,
    "gbyte": 1e9,
    "gbytes": 1e9,
    "gb": 1e9,
    "tbyte": 1e12,
    "tbytes": 1e12,
    "tb": 1e12,
    "kib": 1024.0,
    "mib": 1024.0**2,
    "gib": 1024.0**3,
    "tib": 1024.0**4,
}


def _looks_like_byte_unit(unit: str) -> bool:
    lowered = unit.strip().lower()
    return lowered in _BYTE_FACTORS or lowered.endswith(("byte", "bytes", "ib"))


def _count_factor(unit: str) -> float:
    compact = unit.strip().replace(" ", "")
    if not compact:
        return 1.0
    lowered = compact.lower()
    if lowered in {
        "count",
        "counts",
        "inst",
        "instruction",
        "instructions",
        "sector",
        "sectors",
        "request",
        "requests",
        "sample",
        "samples",
        "cycle",
        "cycles",
        "warp",
        "warps",
        "wave",
        "waves",
        "register",
        "registers",
    }:
        return 1.0
    prefixes = {"k": 1e3, "m": 1e6, "g": 1e9, "t": 1e12}
    if len(lowered) > 1 and lowered[0] in prefixes:
        remainder = lowered[1:]
        if remainder in {
            "inst",
            "instruction",
            "instructions",
            "sector",
            "sectors",
            "request",
            "requests",
            "sample",
            "samples",
            "cycle",
            "cycles",
            "warp",
            "warps",
        }:
            return prefixes[lowered[0]]
    if lowered in prefixes:
        return prefixes[lowered]
    # NCU exposes many dimensionless count units. Preserve the value rather
    # than rejecting a new architecture's spelling.
    return 1.0


def _kind_for_metric(metric_name: str, unit: str, family_name: str) -> str:
    lowered_name = metric_name.lower()
    lowered_unit = unit.strip().lower()
    # A suffix such as `.sum` is not enough to establish the semantics of a
    # future/vendor metric. Keep unknown metrics raw until their family is
    # explicitly understood.
    if family_name == "unknown":
        return "raw"
    if family_name == "duration":
        return "duration"
    if lowered_unit in {"%", "percent", "percentage"} or ".pct" in lowered_name:
        return "percentage"
    if "/s" in lowered_unit or "per_second" in lowered_name:
        return "rate"
    if "__bytes" in lowered_name or "_bytes" in lowered_name or _looks_like_byte_unit(unit):
        return "bytes"
    if lowered_name.endswith((".sum", ".sum.peak_sustained")):
        return "count"
    if any(token in lowered_name for token in ("ratio", "per_", "waves_per", "registers_per")):
        return "ratio"
    return "count"


def describe_metric(metric_name: str, unit: str = "") -> MetricDescriptor:
    """Return an exact or family-derived descriptor for a native metric."""

    exact = KNOWN_METRICS.get(metric_name)
    if exact is not None:
        return exact
    family_name = classify_metric(metric_name)
    kind = _kind_for_metric(metric_name, unit, family_name)
    if kind in {"bytes", "count"} and metric_name.lower().endswith(".sum"):
        aggregation = "sum"
    elif kind == "duration":
        aggregation = "sum"
    elif kind in {"percentage", "rate"}:
        aggregation = "duration_weighted_mean"
    elif kind in {"count", "ratio"}:
        aggregation = "mean"
    else:
        aggregation = "none"
    canonical_unit = {
        "duration": "us",
        "bytes": "byte",
        "percentage": "%",
        "count": "count",
        "ratio": unit or None,
        "rate": unit or None,
        "raw": None,
    }[kind]
    return MetricDescriptor(metric_name, family_name, kind, canonical_unit, aggregation)


def normalize_metric_value(
    descriptor: MetricDescriptor, raw_value: str, raw_unit: str
) -> tuple[float, str | None] | None:
    """Normalize one value while preserving absence as absence."""

    # Unknown counters are intentionally lossless raw evidence. In particular,
    # a vendor diagnostic containing NaN/N/A must not abort parsing of otherwise
    # valid launch counters.
    if descriptor.kind == "raw":
        return None
    value = _numeric_value(raw_value)
    if value is None:
        return None
    unit = raw_unit.strip()
    lowered = unit.lower()
    if descriptor.kind == "duration":
        try:
            normalized = value * _DURATION_FACTORS[lowered]
        except KeyError as exc:
            raise ValueError(f"unsupported duration unit {raw_unit!r}") from exc
        if normalized <= 0:
            raise ValueError(
                f"duration metric {descriptor.semantic!r} must be finite and positive, "
                f"got {raw_value!r} {raw_unit!r}"
            )
        return normalized, "us"
    if descriptor.kind == "bytes":
        try:
            normalized = value * _BYTE_FACTORS[lowered]
        except KeyError as exc:
            raise ValueError(f"unsupported byte unit {raw_unit!r}") from exc
        if normalized < 0:
            raise ValueError(
                f"byte metric {descriptor.semantic!r} must be non-negative, got {raw_value!r} {raw_unit!r}"
            )
        return normalized, "byte"
    if descriptor.kind == "percentage":
        if lowered not in {"", "%", "percent", "percentage"}:
            raise ValueError(f"unsupported percentage unit {raw_unit!r}")
        return value, "%"
    if descriptor.kind == "count":
        normalized = value * _count_factor(unit)
        if descriptor.aggregation == "sum" and normalized < 0:
            raise ValueError(
                f"additive metric {descriptor.semantic!r} must be non-negative, got {raw_value!r} {raw_unit!r}"
            )
        return normalized, descriptor.canonical_unit
    if descriptor.kind == "rate":
        rate_match = re.fullmatch(r"(.+?)/(?:s|sec|second)", lowered)
        if rate_match and rate_match.group(1) in _BYTE_FACTORS:
            return value * _BYTE_FACTORS[rate_match.group(1)], "byte/s"
        return value, descriptor.canonical_unit
    if descriptor.kind == "ratio":
        return value, descriptor.canonical_unit
    return None


_SEMANTIC_DESCRIPTORS = {
    descriptor.semantic: descriptor for descriptor in KNOWN_METRICS.values()
}


def _convert_value(metric: str, raw_value: str, unit: str) -> float:
    """Compatibility normalizer used by the historical summary parser."""

    descriptor = _SEMANTIC_DESCRIPTORS.get(metric)
    if descriptor is None:
        descriptor = describe_metric(metric, unit)
    normalized = normalize_metric_value(descriptor, raw_value, unit)
    if normalized is None:
        raise ValueError(f"metric {metric!r} has no numeric value: {raw_value!r}")
    return normalized[0]


KernelKey = tuple[str, str, str]


def load_summary(path: str) -> dict[KernelKey, dict[str, object]]:
    """Load the summary without merging same-name kernels at other shapes."""

    per_kernel: dict[KernelKey, dict[str, object]] = {}
    with open(path, newline="") as stream:
        for row in csv.DictReader(stream):
            metric_name = row["Metric Name"]
            descriptor = describe_metric(metric_name, row["Metric Unit"])
            metric = descriptor.semantic
            key = (row["Kernel Name"], row["Grid Size"], row["Block Size"])
            values = per_kernel.setdefault(
                key,
                {
                    "kernel": key[0],
                    "grid": key[1],
                    "block": key[2],
                    "n": int(row["Invocations"]),
                },
            )
            invocations = int(row["Invocations"])
            if values["n"] != invocations:
                raise ValueError(
                    f"inconsistent invocation count for {key}: "
                    f"{values['n']} vs {invocations}"
                )
            normalized = normalize_metric_value(
                descriptor, row["Average"], row["Metric Unit"]
            )
            if normalized is None:
                raw_metrics = values.setdefault("raw_metrics", {})
                assert isinstance(raw_metrics, dict)
                raw_metrics[metric_name] = {
                    "value": row["Average"],
                    "unit": row["Metric Unit"],
                }
                continue
            if metric in values:
                raise ValueError(f"duplicate metric {metric_name!r} for {key}")
            values[metric] = normalized[0]

    if not per_kernel:
        raise ValueError(f"no NCU kernel launches found in {path}")
    for key, values in per_kernel.items():
        invocations = int(values["n"])
        if invocations <= 0:
            raise ValueError(f"non-positive invocation count for {key}: {invocations}")
        duration = values.get("dur_us")
        if duration is None:
            raise ValueError(f"missing gpu__time_duration.sum for {key}")
        duration = float(duration)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(
                f"duration must be finite and positive for {key}: {duration!r} us"
            )
    return per_kernel


def _weighted_average(values: dict[str, float], metric: str) -> str:
    denominator = values.get(f"{metric}_w", 0.0)
    if not denominator:
        return "—"
    return f"{values[metric] / denominator:.1f}"


def _number(value: object, digits: int = 0) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def render(module_dir: str) -> str:
    name = os.path.basename(module_dir.rstrip("/"))
    kernels = load_summary(os.path.join(module_dir, "per_kernel_summary.csv"))
    families: defaultdict[str, defaultdict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    for values in kernels.values():
        fam = family(str(values["kernel"]))
        count = int(values["n"])
        duration = values.get("dur_us")
        weight = float(duration) * count if duration is not None else 0.0
        aggregate = families[fam]
        aggregate["t"] += weight
        aggregate["n"] += count
        for metric in ("sm_sol", "mem_sol", "dram_sol", "occ"):
            if metric in values and weight > 0:
                aggregate[metric] += float(values[metric]) * weight
                aggregate[f"{metric}_w"] += weight
        if "dram_b" in values:
            aggregate["dram_b"] += float(values["dram_b"]) * count
            aggregate["dram_b_present"] = 1.0

    total = sum(values["t"] for values in families.values())
    sampled = sum(int(values["n"]) for values in kernels.values())
    lines = [
        f"\n## {name}: per-family intra-kernel profile ({sampled} launches sampled)\n",
        "| family | time % | launches | SM SOL % | Mem SOL % | DRAM SOL % | achieved occ % | GB moved |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fam, values in sorted(families.items(), key=lambda item: -item[1]["t"]):
        time_share = "—" if total <= 0 else f"{100 * values['t'] / total:.1f}%"
        moved = "—"
        if values.get("dram_b_present"):
            moved = f"{values['dram_b'] / 1e9:.2f}"
        lines.append(
            f"| {fam} | {time_share} | {values['n']:.0f} | "
            f"{_weighted_average(values, 'sm_sol')} | "
            f"{_weighted_average(values, 'mem_sol')} | "
            f"{_weighted_average(values, 'dram_sol')} | "
            f"{_weighted_average(values, 'occ')} | {moved} |"
        )

    lines.extend(
        [
            f"\n### {name}: top kernel-shapes by sampled time\n",
            "| time % | n | SM/Mem/DRAM SOL | occ | grid×block | kernel |",
            "|---:|---:|---|---:|---|---|",
        ]
    )
    ranked = sorted(
        kernels.values(),
        key=lambda values: -float(values.get("dur_us", 0.0)) * int(values["n"]),
    )
    for values in ranked[:12]:
        weight = float(values.get("dur_us", 0.0)) * int(values["n"])
        time_share = "—" if total <= 0 else f"{100 * weight / total:.1f}%"
        sol = "/".join(
            _number(values.get(metric)) for metric in ("sm_sol", "mem_sol", "dram_sol")
        )
        lines.append(
            f"| {time_share} | {values['n']} | {sol} | "
            f"{_number(values.get('occ'))} | {values['grid']}×{values['block']} | "
            f"`{str(values['kernel'])[:90]}` |"
        )

    missing = {
        metric: sum(metric not in values for values in kernels.values())
        for metric in (
            "dur_us",
            "sm_sol",
            "mem_sol",
            "dram_sol",
            "occ",
            "dram_b",
            "l2_b",
        )
    }
    lines.extend(
        [
            "",
            "Missing counters are shown as `—` and excluded from weighted averages "
            "(never treated as zero). Missing kernel-shape groups: "
            + ", ".join(f"{metric}={count}" for metric, count in missing.items())
            + ".",
            "",
            "Warp stalls are intentionally not inferred from `details.txt` recommendation "
            "prose. Use explicit report evidence, e.g. "
            "`veloq ncu warp-stalls REPORT.ncu-rep --row-id launch:N --by reason`.",
        ]
    )
    return "\n".join(lines)


def _header_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lstrip("\ufeff").strip().lower())


_NATIVE_FIELDS: dict[str, tuple[str, ...]] = {
    "launch_id": ("launchid", "kernelid", "id"),
    "process_id": ("processid", "pid"),
    "process_name": ("processname",),
    "host_name": ("hostname",),
    "device": ("device", "deviceid"),
    "context": ("context", "contextid"),
    "stream": ("stream", "streamid"),
    "kernel": ("kernelname",),
    "grid": ("gridsize", "grid"),
    "block": ("blocksize", "block"),
    "cc": ("cc", "compute capability", "computecapability"),
    "section": ("sectionname", "section"),
    "range": ("nvtxrange", "rangename"),
    "metric_name": ("metricname", "countername"),
    "metric_unit": ("metricunit", "unit"),
    "metric_value": ("metricvalue", "value", "average"),
    "invocations": ("invocations",),
}
_NATIVE_FIELDS = {
    key: tuple(_header_token(alias) for alias in aliases)
    for key, aliases in _NATIVE_FIELDS.items()
}

_MALFORMED_NCU_NVTX_HEADER = (
    "id",
    "processid",
    "processname",
    "hostname",
    "threaddomainpushpoprangepltypeplvalueclrtypecolormsgtypemsg",
    "iddomainstartstoprangepltypeplvalueclrtypecolormsgtypemsg",
    "kernelname",
    "context",
    "stream",
    "blocksize",
    "gridsize",
    "device",
    "cc",
    "sectionname",
    "metricname",
    "metricunit",
    "metricvalue",
    "rulename",
    "ruletype",
    "ruledescription",
    "estimatedspeeduptype",
    "estimatedspeedup",
)
_CSV_QUOTED_FIELD = r'"(?:[^"]|"")*"'
_NATIVE_PREFIX_RE = re.compile(rf"^(?:{_CSV_QUOTED_FIELD},){{4}}")
_NATIVE_TYPED_SUFFIX_RE = re.compile(
    rf",(?P<kernel>{_CSV_QUOTED_FIELD}),"
    rf'(?P<context>"\d+"),'
    rf'(?P<stream>"\d+"),'
    rf'(?P<block>"\(\d+\s*,\s*\d+\s*,\s*\d+\)"),'
    rf'(?P<grid>"\(\d+\s*,\s*\d+\s*,\s*\d+\)"),'
    rf'(?P<device>"\d+"),'
    rf'(?P<cc>"\d+(?:\.\d+)?"),'
)


def _set_max_csv_field_size_limit() -> int:
    """Use the largest CSV field size supported by this Python platform."""

    candidate = sys.maxsize
    while True:
        try:
            csv.field_size_limit(candidate)
            return candidate
        except OverflowError:
            candidate //= 10
            if candidate <= 0:
                raise


def _strict_csv_line(raw_line: str) -> list[str]:
    return next(csv.reader([raw_line], strict=True))


def _repair_malformed_ncu_nvtx_row(
    raw_line: str,
    *,
    header: list[str],
    row_number: int,
    path: str | os.PathLike[str],
) -> list[str]:
    """Discard two malformed custom NVTX cells while preserving CSV alignment."""

    if tuple(header) != _MALFORMED_NCU_NVTX_HEADER:
        raise ValueError(
            "native NCU CSV row "
            f"{row_number} cannot be repaired safely because its header does not "
            f"match the supported 22-column NVTX export: {path}"
        )

    prefix_match = _NATIVE_PREFIX_RE.match(raw_line)
    suffix_matches = list(_NATIVE_TYPED_SUFFIX_RE.finditer(raw_line))
    if prefix_match is None or len(suffix_matches) != 1:
        raise ValueError(
            "native NCU CSV row "
            f"{row_number} has ambiguous malformed NVTX boundaries "
            f"(prefix={prefix_match is not None}, typed_suffixes={len(suffix_matches)}): "
            f"{path}"
        )

    prefix = _strict_csv_line(raw_line[: prefix_match.end() - 1])
    suffix_match = suffix_matches[0]
    suffix = _strict_csv_line(raw_line[suffix_match.start() + 1 :])
    if len(prefix) != 4:
        raise ValueError(
            f"native NCU CSV row {row_number} has {len(prefix)} identity-prefix "
            f"fields instead of 4: {path}"
        )
    if len(suffix) not in (12, 16):
        raise ValueError(
            f"native NCU CSV row {row_number} has unsupported repaired suffix "
            f"field count {len(suffix)} (expected 12 metric or 16 rule fields): {path}"
        )

    launch_id, process_id, process_name, host_name = prefix
    (
        kernel,
        context,
        stream,
        block,
        grid,
        device,
        cc,
        _section,
        metric_name,
        metric_unit,
        metric_value,
        rule_name,
        *rule_fields,
    ) = suffix
    if (
        not launch_id.isdigit()
        or not process_id.isdigit()
        or not process_name
        or not host_name
        or not kernel
        or not context.isdigit()
        or not stream.isdigit()
        or _dimension_tuple(block) is None
        or _dimension_tuple(grid) is None
        or not device.isdigit()
        or re.fullmatch(r"\d+(?:\.\d+)?", cc) is None
    ):
        raise ValueError(
            f"native NCU CSV row {row_number} has invalid repaired target identity: {path}"
        )
    if len(suffix) == 12:
        if not metric_name or rule_name or rule_fields:
            raise ValueError(
                f"native NCU CSV row {row_number} is not a valid metric row after "
                f"NVTX repair: {path}"
            )
    elif metric_name or metric_unit or metric_value or not rule_name or len(rule_fields) != 4:
        raise ValueError(
            f"native NCU CSV row {row_number} is not a valid rule row after "
            f"NVTX repair: {path}"
        )

    # The native parser does not consume these two custom NVTX columns;
    # details.txt is the authoritative, validated NVTX source. Their malformed
    # payload can exceed hundreds of KiB, so keep canonical placeholders only.
    repaired = [*prefix, "", "", *suffix]
    repaired.extend([""] * (len(header) - len(repaired)))
    if len(repaired) != len(header):
        raise ValueError(
            f"native NCU CSV row {row_number} repaired to {len(repaired)} fields "
            f"instead of {len(header)}: {path}"
        )
    return repaired


def _native_csv_rows(
    path: str | os.PathLike[str],
) -> Iterable[tuple[int, dict[str, str]]]:
    """Stream NCU CSV rows after ignoring profiler banner/preamble lines."""

    _set_max_csv_field_size_limit()
    opener = gzip.open if str(path).endswith(".gz") else open
    header: list[str] | None = None
    with opener(path, "rt", encoding="utf-8-sig", errors="replace", newline="") as stream:
        for row_number, raw_line in enumerate(stream, 1):
            if not raw_line.strip():
                continue
            try:
                cells = _strict_csv_line(raw_line)
            except csv.Error as exc:
                if header is None:
                    raise ValueError(
                        f"native NCU CSV row {row_number} is malformed before "
                        f"the metric header: {path}"
                    ) from exc
                cells = _repair_malformed_ncu_nvtx_row(
                    raw_line,
                    header=header,
                    row_number=row_number,
                    path=path,
                )

            if header is None:
                tokens = {_header_token(cell) for cell in cells}
                if "metricname" not in tokens or not tokens.intersection(
                    {"metricvalue", "value", "average"}
                ):
                    continue
                header = [_header_token(cell) for cell in cells]
                nonempty_header = [token for token in header if token]
                if len(set(nonempty_header)) != len(nonempty_header):
                    duplicates = sorted(
                        token
                        for token in set(nonempty_header)
                        if nonempty_header.count(token) > 1
                    )
                    raise ValueError(
                        f"native NCU CSV has duplicate columns {duplicates}: {path}"
                    )
                continue

            if [_header_token(cell) for cell in cells] == header:
                continue
            if len(cells) == 1 and cells[0].startswith("==PROF=="):
                continue
            if len(cells) > len(header):
                cells = _repair_malformed_ncu_nvtx_row(
                    raw_line,
                    header=header,
                    row_number=row_number,
                    path=path,
                )
            if len(cells) < len(header):
                cells = [*cells, *([""] * (len(header) - len(cells)))]
            if len(cells) != len(header):
                raise ValueError(
                    f"native NCU CSV row {row_number} has {len(cells)} fields "
                    f"instead of {len(header)}: {path}"
                )
            record = {
                key: value.strip()
                for key, value in zip(header, cells, strict=True)
            }
            yield row_number, record

    if header is None:
        raise ValueError(f"native NCU CSV has no metric header: {path}")


def _native_value(row: dict[str, str], field: str) -> str:
    for alias in _NATIVE_FIELDS[field]:
        if alias in row:
            return row[alias]
    return ""


def _dimension_tuple(value: object) -> tuple[int, int, int] | None:
    if isinstance(value, (tuple, list)) and len(value) == 3:
        try:
            dimensions = tuple(int(item) for item in value)
        except (TypeError, ValueError):
            return None
    else:
        match = re.fullmatch(
            r"\s*[([]?\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*,\s*"
            r"([+-]?\d+)\s*[)\]]?\s*",
            str(value),
        )
        if match is None:
            return None
        dimensions = tuple(int(item) for item in match.groups())
    if any(dimension <= 0 for dimension in dimensions):
        return None
    return dimensions  # type: ignore[return-value]


def _launch_key(fields: dict[str, str]) -> str:
    # JSON-array encoding is unambiguous even when a demangled name contains
    # punctuation used by ad-hoc delimiter formats.
    return json.dumps(
        [
            fields["launch_id"],
            fields["process_id"],
            fields["device"],
            fields["context"],
            fields["stream"],
            fields["kernel"],
            fields["grid"],
            fields["block"],
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _sort_identifier(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value)


def _record_metric(
    launch: dict[str, Any],
    *,
    metric_name: str,
    raw_value: str,
    raw_unit: str,
    section: str,
    row_number: int,
) -> None:
    descriptor = describe_metric(metric_name, raw_unit)
    normalized = normalize_metric_value(descriptor, raw_value, raw_unit)
    raw_instance: dict[str, Any] = {
        "value": raw_value,
        "unit": raw_unit,
        "source_row": row_number,
    }
    if section:
        raw_instance["section"] = section
    entry = launch["metrics"].get(metric_name)
    if entry is None:
        entry = {
            "metric_name": metric_name,
            **asdict(descriptor),
            "raw": [raw_instance],
        }
        if normalized is not None:
            entry["value"], entry["unit"] = normalized
        launch["metrics"][metric_name] = entry
        return

    entry["raw"].append(raw_instance)
    if normalized is None:
        if entry["kind"] != "raw" and "value" in entry:
            entry.pop("value", None)
            entry.pop("unit", None)
            entry["ambiguous"] = True
        return
    value, unit = normalized
    if "value" not in entry:
        # A prior row was missing/non-numeric. Retain both raw rows but do not
        # let the later row silently convert the metric into complete evidence.
        entry["ambiguous"] = True
        return
    if entry["unit"] != unit or not math.isclose(
        float(entry["value"]), value, rel_tol=1e-12, abs_tol=0.0
    ):
        entry.pop("value", None)
        entry.pop("unit", None)
        entry["ambiguous"] = True


def parse_native_csv(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Parse a long-form native NCU CSV into lossless per-launch records.

    Aggregate ``--print-summary per-kernel`` rows are accepted only when their
    invocation count is exactly one. A multi-invocation summary cannot be
    relabeled as per-launch evidence and fails closed.
    """

    launches: dict[str, dict[str, Any]] = {}
    synthetic_ids: dict[tuple[str, ...], str] = {}
    for row_number, row in _native_csv_rows(path):
        metric_name = _native_value(row, "metric_name")
        if not metric_name or _header_token(metric_name) == "metricname":
            continue
        fields = {
            name: _native_value(row, name)
            for name in (
                "launch_id",
                "process_id",
                "process_name",
                "host_name",
                "device",
                "context",
                "stream",
                "kernel",
                "grid",
                "block",
                "cc",
                "range",
            )
        }
        if not fields["kernel"]:
            raise ValueError(f"native NCU CSV row {row_number} has no kernel name")
        for dimension_field in ("grid", "block"):
            if _dimension_tuple(fields[dimension_field]) is None:
                raise ValueError(
                    f"native NCU CSV row {row_number} has invalid positive "
                    f"{dimension_field} dimensions: {fields[dimension_field]!r}"
                )
        if not fields["launch_id"]:
            invocations = _native_value(row, "invocations")
            try:
                invocation_count = int(invocations)
            except ValueError as exc:
                raise ValueError(
                    f"native NCU CSV row {row_number} has no launch ID"
                ) from exc
            if invocation_count != 1:
                raise ValueError(
                    "per-kernel summary cannot be treated as per-launch evidence: "
                    f"row {row_number} represents {invocation_count} invocations"
                )
            identity = tuple(
                fields[name]
                for name in (
                    "process_id",
                    "device",
                    "context",
                    "stream",
                    "kernel",
                    "grid",
                    "block",
                )
            )
            fields["launch_id"] = synthetic_ids.setdefault(
                identity, f"single-summary:{len(synthetic_ids)}"
            )

        key = _launch_key(fields)
        launch = launches.get(key)
        if launch is None:
            launch = {
                "key": key,
                **fields,
                "metrics": {},
            }
            if fields["range"]:
                launch["native_nvtx_range"] = fields["range"]
            launches[key] = launch
        else:
            for field in (
                "process_name",
                "host_name",
                "stream",
                "cc",
                "range",
            ):
                current = str(launch.get(field, ""))
                incoming = fields[field]
                if current and incoming and current != incoming:
                    raise ValueError(
                        f"inconsistent {field} for native launch {key}: "
                        f"{current!r} vs {incoming!r}"
                    )
                if not current and incoming:
                    launch[field] = incoming
        _record_metric(
            launch,
            metric_name=metric_name,
            raw_value=_native_value(row, "metric_value"),
            raw_unit=_native_value(row, "metric_unit"),
            section=_native_value(row, "section"),
            row_number=row_number,
        )

    if not launches:
        raise ValueError(f"no NCU launch metrics found in {path}")
    return sorted(
        launches.values(),
        key=lambda launch: (
            _sort_identifier(str(launch["launch_id"])),
            str(launch["process_id"]),
            str(launch["device"]),
            str(launch["context"]),
            str(launch["stream"]),
            str(launch["kernel"]),
        ),
    )


# Public alias that reads naturally next to the historical ``load_summary``.
load_native_csv = parse_native_csv


_DETAIL_ID = re.compile(r"^\s*\[(\d+)](?:\s|$)")
_DETAIL_HEADER = re.compile(
    r"^\s{2}(.*?)\s+\((\d+),\s*(\d+),\s*(\d+)\)x"
    r"\((\d+),\s*(\d+),\s*(\d+)\), Context (\d+), Stream (\d+), "
    r"Device (\d+),"
)
_DETAIL_STACK_ENTRY = re.compile(r"^\s{8}<\d+,(.+)>\s*$")
_ACTION_CHUNK_RANGE = re.compile(r"^(?:action_)?chunk-?(\d+)$")
_SHAPE_RANGE = re.compile(r"^shape\.(denoise|refill)\[.*(?:^|,)kv=(\d+)\]$")
_DIT_PHASE_RANGES = frozenset(
    {"blk.dit_denoise", "blk.dit_kv_refill", "blk.dit_kv_refill_seed"}
)


def _details_nvtx_records(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    opener = gzip.open if str(path).endswith(".gz") else open
    pending_id = ""
    records: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    with opener(path, "rt", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if match := _DETAIL_ID.match(line):
                pending_id = match.group(1)
                continue
            if match := _DETAIL_HEADER.match(line.rstrip()):
                current = {
                    "launch_id": pending_id,
                    "kernel": match.group(1),
                    "grid": tuple(int(match.group(index)) for index in range(2, 5)),
                    "block": tuple(int(match.group(index)) for index in range(5, 8)),
                    "context": match.group(8),
                    "stream": match.group(9),
                    "device": match.group(10),
                    "nvtx_stack": [],
                }
                records.append(current)
                pending_id = ""
                continue
            if current is not None and (match := _DETAIL_STACK_ENTRY.match(line.rstrip())):
                current["nvtx_stack"].append(match.group(1))
    if not records:
        raise ValueError(f"details export has no NCU launches: {path}")
    return records


def _validate_details_identity(native: dict[str, Any], detail: dict[str, Any]) -> None:
    mismatches: list[str] = []
    if native["kernel"] != detail["kernel"]:
        mismatches.append("kernel")
    if _dimension_tuple(native["grid"]) != _dimension_tuple(detail["grid"]):
        mismatches.append("grid")
    if _dimension_tuple(native["block"]) != _dimension_tuple(detail["block"]):
        mismatches.append("block")
    for field in ("device", "context", "stream"):
        if native.get(field) and detail.get(field) and str(native[field]) != str(detail[field]):
            mismatches.append(field)
    if mismatches:
        raise ValueError(
            f"details/native launch identity mismatch for {native['key']}: {mismatches}"
        )


def _semantic_nvtx_projection(stack: Iterable[object]) -> tuple[str, ...]:
    """Project a details stack onto the exact scopes used for attribution."""

    projection: list[str] = []
    for raw_item in stack:
        item = str(raw_item)
        if (
            _ACTION_CHUNK_RANGE.fullmatch(item) is not None
            or item in _DIT_PHASE_RANGES
            or _SHAPE_RANGE.fullmatch(item) is not None
        ):
            projection.append(item)
    return tuple(projection)


def _complete_semantic_nvtx_projection(projection: Iterable[str]) -> bool:
    items = tuple(projection)
    return (
        sum(_ACTION_CHUNK_RANGE.fullmatch(item) is not None for item in items) == 1
        and sum(item in _DIT_PHASE_RANGES for item in items) == 1
        and sum(_SHAPE_RANGE.fullmatch(item) is not None for item in items) == 1
        and len(items) == 3
    )


def join_details_nvtx(
    launches: list[dict[str, Any]], path: str | os.PathLike[str]
) -> list[dict[str, Any]]:
    """Join full NVTX metadata exactly, or a complete shared semantic projection.

    Duplicate shape identities without usable launch IDs never use ordinal
    pairing for varying metadata. They may share only the action/phase/shape
    projection proven identical across the complete duplicate group.
    """

    details = _details_nvtx_records(path)
    if len(details) != len(launches):
        raise ValueError(
            f"details/native launch counts differ: {len(details)} vs {len(launches)}"
        )

    native_ids = [str(launch["launch_id"]) for launch in launches]
    detail_ids = [str(detail["launch_id"]) for detail in details]
    pairs: list[
        tuple[dict[str, Any], dict[str, Any], tuple[str, ...], str]
    ]
    if (
        all(native_ids)
        and all(detail_ids)
        and len(set(native_ids)) == len(native_ids)
        and len(set(detail_ids)) == len(detail_ids)
        and set(native_ids) == set(detail_ids)
    ):
        by_id = {str(detail["launch_id"]): detail for detail in details}
        pairs = [
            (
                launch,
                by_id[str(launch["launch_id"])],
                tuple(
                    str(item)
                    for item in by_id[str(launch["launch_id"])]["nvtx_stack"]
                ),
                "native_launch_id",
            )
            for launch in launches
        ]
    else:
        def shape_key(record: dict[str, Any]) -> tuple[Any, ...]:
            return (
                record["kernel"],
                _dimension_tuple(record["grid"]),
                _dimension_tuple(record["block"]),
                str(record.get("device", "")),
                str(record.get("context", "")),
                str(record.get("stream", "")),
            )

        native_by_shape: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        detail_by_shape: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for launch in launches:
            native_by_shape[shape_key(launch)].append(launch)
        for detail in details:
            detail_by_shape[shape_key(detail)].append(detail)
        if set(native_by_shape) != set(detail_by_shape):
            raise ValueError(
                "details/NVTX cannot be joined safely: launch IDs are unavailable or "
                "non-unique and kernel/device/context/shape identities differ"
            )
        pairs = []
        for key, native_group in native_by_shape.items():
            detail_group = detail_by_shape[key]
            if len(native_group) != len(detail_group):
                raise ValueError(
                    "details/NVTX cannot be joined safely: launch IDs are unavailable "
                    "or non-unique and kernel/device/context/shape multiplicities differ"
                )
            method = "unique_kernel_device_context_shape"
            joined_stack: tuple[str, ...] | None = None
            if len(native_group) > 1:
                nvtx_stacks = {
                    tuple(str(item) for item in detail["nvtx_stack"])
                    for detail in detail_group
                }
                if len(nvtx_stacks) == 1:
                    joined_stack = next(iter(nvtx_stacks))
                    method = (
                        "identical_nvtx_duplicate_kernel_device_context_shape"
                    )
                else:
                    semantic_projections = {
                        _semantic_nvtx_projection(detail["nvtx_stack"])
                        for detail in detail_group
                    }
                    if len(semantic_projections) != 1:
                        raise ValueError(
                            "details/NVTX cannot be joined safely: duplicate "
                            "kernel/device/context/shape records carry different "
                            "semantic NVTX metadata"
                        )
                    joined_stack = next(iter(semantic_projections))
                    if not _complete_semantic_nvtx_projection(joined_stack):
                        raise ValueError(
                            "details/NVTX cannot be joined safely: duplicate "
                            "kernel/device/context/shape records with differing "
                            "metadata require a complete action/phase/shape "
                            "semantic NVTX projection"
                        )
                    method = (
                        "semantic_nvtx_consensus_duplicate_"
                        "kernel_device_context_shape"
                    )
            if joined_stack is None:
                joined_stack = tuple(
                    str(item) for item in detail_group[0]["nvtx_stack"]
                )
            # Pair order is not used to attach varying inner frames. For a
            # duplicate semantic-consensus group, every native row receives
            # only the projection proven identical across the full detail
            # group; multiplicity and the complete shape identity were already
            # checked above.
            pairs.extend(
                (
                    native,
                    detail,
                    joined_stack,
                    method,
                )
                for native, detail in zip(native_group, detail_group, strict=True)
            )

    for launch, detail, _joined_stack, _method in pairs:
        _validate_details_identity(launch, detail)
    for launch_index, (launch, _detail, joined_stack, method) in enumerate(pairs):
        launch["nvtx_stack"] = list(joined_stack)
        launch["launch_index"] = launch_index
        action_chunks = [
            int(match.group(1))
            for item in joined_stack
            if (match := _ACTION_CHUNK_RANGE.fullmatch(item)) is not None
        ]
        phases = [
            item
            for item in joined_stack
            if item in _DIT_PHASE_RANGES
        ]
        shapes = [
            (match.group(1), int(match.group(2)))
            for item in joined_stack
            if (match := _SHAPE_RANGE.fullmatch(item)) is not None
        ]
        if len(action_chunks) == 1:
            launch["action_chunk"] = action_chunks[0]
        if len(phases) == 1:
            launch["phase"] = phases[0]
        if len(shapes) == 1:
            launch["shape_phase"], launch["expected_kv"] = shapes[0]
        launch["details_join"] = {
            "method": method,
            "source": str(path),
        }
    return launches


def _metric_value_by_semantic(launch: dict[str, Any], semantic: str) -> float | None:
    matches = [
        float(metric["value"])
        for metric in launch["metrics"].values()
        if metric["semantic"] == semantic and "value" in metric
    ]
    return matches[0] if len(matches) == 1 else None


def _sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_artifact_identities(
    *,
    raw_report: str | os.PathLike[str],
    native_csv: str | os.PathLike[str],
    details: str | os.PathLike[str],
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for role, value in (
        ("raw_report", raw_report),
        ("native_csv", native_csv),
        ("details", details),
    ):
        path = Path(value)
        if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
            raise ValueError(f"{role} source must be a nonempty regular file: {path}")
        result[role] = {
            "filename": path.name,
            "sha256": _sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
    return result


def _source_artifacts_sha256(source_artifacts: dict[str, dict[str, Any]]) -> str:
    encoded = json.dumps(
        source_artifacts,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def per_launch_payload(
    launches: list[dict[str, Any]],
    *,
    source_csv: str | os.PathLike[str],
    source_artifacts: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "record_kind": "ncu_native_per_launch_metrics",
        "source_csv": str(source_csv),
        "launch_key_fields": [
            "launch_id",
            "process_id",
            "device",
            "context",
            "stream",
            "kernel",
            "grid",
            "block",
        ],
        "launch_count": len(launches),
        "launches": launches,
    }
    if source_artifacts is not None:
        payload["source_artifacts"] = source_artifacts
        payload["source_artifacts_sha256"] = _source_artifacts_sha256(
            source_artifacts
        )
    return payload


def _aggregate_metrics(
    launches: list[dict[str, Any]],
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    """Apply the canonical aggregation policy to one exact launch set."""

    metric_names = sorted(
        {name for launch in launches for name in launch["metrics"]}
    )
    metric_aggregates: dict[str, dict[str, Any]] = {}
    family_metrics: defaultdict[str, list[str]] = defaultdict(list)
    headline: dict[str, dict[str, Any]] = {}
    for metric_name in metric_names:
        present = [launch for launch in launches if metric_name in launch["metrics"]]
        entries = [launch["metrics"][metric_name] for launch in present]
        descriptor = entries[0]
        family_metrics[str(descriptor["family"])].append(metric_name)
        numeric: list[tuple[float, float | None]] = []
        units: set[str | None] = set()
        for launch, entry in zip(present, entries):
            if "value" not in entry:
                continue
            units.add(entry.get("unit"))
            numeric.append(
                (
                    float(entry["value"]),
                    _metric_value_by_semantic(launch, "dur_us"),
                )
            )
        aggregate: dict[str, Any] = {
            "semantic": descriptor["semantic"],
            "family": descriptor["family"],
            "kind": descriptor["kind"],
            "aggregation": descriptor["aggregation"],
            "present_launches": len(present),
            "numeric_launches": len(numeric),
            "unavailable_launches": len(present) - len(numeric),
            "missing_launches": len(launches) - len(present),
            "complete": len(numeric) == len(launches),
        }
        if len(units) == 1:
            aggregate["unit"] = next(iter(units))
        elif len(units) > 1:
            aggregate["unit_mismatch"] = sorted(str(unit) for unit in units)
        if numeric and len(units) <= 1:
            values = [value for value, _ in numeric]
            aggregate["minimum"] = min(values)
            aggregate["maximum"] = max(values)
            policy = str(descriptor["aggregation"])
            if policy == "sum":
                aggregate["sum"] = sum(values)
            elif policy == "duration_weighted_mean":
                if all(weight is not None and weight > 0 for _, weight in numeric):
                    denominator = sum(float(weight) for _, weight in numeric)
                    aggregate["duration_weighted_mean"] = sum(
                        value * float(weight) for value, weight in numeric
                    ) / denominator
                else:
                    aggregate["aggregation_blocked"] = (
                        "complete positive duration weights are required"
                    )
            elif policy == "mean":
                aggregate["mean"] = sum(values) / len(values)
            else:
                aggregate["aggregation_blocked"] = (
                    f"unsupported aggregation policy {policy!r}"
                )
        elif numeric:
            aggregate["aggregation_blocked"] = "normalized units differ"
        metric_aggregates[metric_name] = aggregate

        known = KNOWN_METRICS.get(metric_name)
        if (
            known is not None
            and known.semantic not in headline
            and numeric
            and aggregate["complete"]
        ):
            for statistic in ("sum", "duration_weighted_mean", "mean"):
                if statistic in aggregate:
                    headline[known.semantic] = {
                        "metric_name": metric_name,
                        "statistic": statistic,
                        "value": aggregate[statistic],
                        "unit": aggregate.get("unit"),
                        "present_launches": aggregate["present_launches"],
                        "missing_launches": aggregate["missing_launches"],
                    }
                    break

    families = {
        name: {"metric_count": len(metrics), "metrics": sorted(metrics)}
        for name, metrics in sorted(family_metrics.items())
    }
    return metric_aggregates, families, headline


def _diagnostic_candidate_summary(
    metric_aggregates: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Report candidate coverage without synthesizing absent measurements.

    Only candidates present in the native export appear under ``metrics``.
    When no candidate was emitted the role is explicitly ``absent`` and has no
    numeric value field.  Multiple present candidates remain separate because
    their native counting domains can differ.
    """

    result: dict[str, dict[str, Any]] = {}
    for role, candidates in DIAGNOSTIC_METRIC_CANDIDATES.items():
        present: list[dict[str, Any]] = []
        for metric_name in candidates:
            aggregate = metric_aggregates.get(metric_name)
            if aggregate is None:
                continue
            record: dict[str, Any] = {
                "metric_name": metric_name,
                "family": aggregate["family"],
                "present_launches": aggregate["present_launches"],
                "numeric_launches": aggregate["numeric_launches"],
                "unavailable_launches": aggregate["unavailable_launches"],
                "missing_launches": aggregate["missing_launches"],
                "complete": aggregate["complete"],
            }
            if "unit" in aggregate:
                record["unit"] = aggregate["unit"]
            for statistic in ("sum", "duration_weighted_mean", "mean"):
                if statistic in aggregate:
                    record["statistic"] = statistic
                    record["value"] = aggregate[statistic]
                    break
            present.append(record)
        if not present:
            status = "absent"
        elif any(
            record["complete"] and record["numeric_launches"] > 0
            for record in present
        ):
            status = "measured"
        elif any(record["numeric_launches"] > 0 for record in present):
            status = "partial"
        else:
            status = "present-unavailable"
        result[role] = {
            "status": status,
            "candidate_metric_names": list(candidates),
            "metrics": present,
            "missing_policy": "absent-not-zero",
        }
    return result


def _kernel_shape_key(
    kernel_name: str,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
) -> str:
    """Encode an exact kernel/shape identity without delimiter ambiguity."""

    return json.dumps(
        [kernel_name, list(grid), list(block)],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _launch_identity(launch: dict[str, Any]) -> dict[str, Any]:
    identity = {
        field: launch[field]
        for field in (
            "key",
            "launch_id",
            "process_id",
            "device",
            "context",
            "stream",
        )
    }
    for field in (
        "launch_index",
        "action_chunk",
        "phase",
        "shape_phase",
        "expected_kv",
    ):
        if field in launch:
            identity[field] = launch[field]
    return identity


def _kernel_shape_groups(launches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build deterministic summaries for exact kernel/grid/block groups."""

    grouped: defaultdict[
        tuple[str, tuple[int, int, int], tuple[int, int, int]],
        list[dict[str, Any]],
    ] = defaultdict(list)
    for launch in launches:
        grid = _dimension_tuple(launch.get("grid"))
        block = _dimension_tuple(launch.get("block"))
        if grid is None or block is None:
            raise ValueError(
                "cannot aggregate native launch with invalid positive grid/block "
                f"dimensions: {launch.get('key', '<unknown>')}"
            )
        grouped[(str(launch["kernel"]), grid, block)].append(launch)

    groups: list[dict[str, Any]] = []
    for kernel_name, grid, block in sorted(grouped):
        group_launches = sorted(
            grouped[(kernel_name, grid, block)],
            key=lambda launch: (
                _sort_identifier(str(launch["launch_id"])),
                str(launch["process_id"]),
                str(launch["device"]),
                str(launch["context"]),
                str(launch["stream"]),
                str(launch["key"]),
            ),
        )
        metrics, families, headline = _aggregate_metrics(group_launches)
        groups.append(
            {
                "key": _kernel_shape_key(kernel_name, grid, block),
                "kernel_name": kernel_name,
                "grid": list(grid),
                "block": list(block),
                "launch_count": len(group_launches),
                "launch_identities": [
                    _launch_identity(launch) for launch in group_launches
                ],
                "metrics": metrics,
                "families": families,
                "headline": headline,
                "diagnostic_candidates": _diagnostic_candidate_summary(metrics),
            }
        )
    return groups


def aggregate_launches(
    launches: list[dict[str, Any]],
    *,
    source_csv: str | os.PathLike[str] | None = None,
    source_artifacts: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Create compact aggregates without replacing missing counters by zero."""

    metric_aggregates, families, headline = _aggregate_metrics(launches)
    kernel_shape_groups = _kernel_shape_groups(launches)

    result: dict[str, Any] = {
        "schema_version": 1,
        "record_kind": "ncu_native_aggregate_metrics",
        "authority": "non-authoritative-derived-summary",
        "launch_count": len(launches),
        "metrics": metric_aggregates,
        "families": families,
        "headline": headline,
        "diagnostic_candidates": _diagnostic_candidate_summary(metric_aggregates),
        "kernel_shape_group_key_fields": ["kernel_name", "grid", "block"],
        "kernel_shape_group_count": len(kernel_shape_groups),
        "kernel_shape_groups": kernel_shape_groups,
    }
    if source_csv is not None:
        result["source_csv"] = str(source_csv)
    if source_artifacts is not None:
        result["source_artifacts"] = source_artifacts
        result["source_artifacts_sha256"] = _source_artifacts_sha256(
            source_artifacts
        )
    return result


def _markdown_escape(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _format_native_value(value: float | None, unit: str = "") -> str:
    if value is None:
        return "—"
    magnitude = abs(value)
    if magnitude >= 1e9:
        rendered = f"{value:.3e}"
    elif magnitude >= 1000:
        rendered = f"{value:,.1f}"
    else:
        rendered = f"{value:.3f}".rstrip("0").rstrip(".")
    return f"{rendered} {unit}".rstrip()


def _headline_value(summary: dict[str, Any], semantic: str) -> float | None:
    value = summary.get("headline", {}).get(semantic, {}).get("value")
    return float(value) if value is not None else None


def _launch_candidate_values(launch: dict[str, Any], role: str) -> str:
    rendered: list[str] = []
    for metric_name in DIAGNOSTIC_METRIC_CANDIDATES[role]:
        metric = launch["metrics"].get(metric_name)
        if metric is None:
            continue
        label = _DIAGNOSTIC_METRIC_LABELS[metric_name]
        value = float(metric["value"]) if "value" in metric else None
        rendered.append(
            f"{label}: {_format_native_value(value, str(metric.get('unit') or ''))}"
        )
    return "; ".join(rendered) if rendered else "—"


def _group_candidate_values(group: dict[str, Any], role: str) -> str:
    rendered: list[str] = []
    candidate = group["diagnostic_candidates"][role]
    for metric in candidate["metrics"]:
        label = _DIAGNOSTIC_METRIC_LABELS[str(metric["metric_name"])]
        value = float(metric["value"]) if "value" in metric else None
        coverage = f"{metric['numeric_launches']}/{group['launch_count']}"
        rendered.append(
            f"{label}: {_format_native_value(value, str(metric.get('unit') or ''))} "
            f"({coverage})"
        )
    return "; ".join(rendered) if rendered else "—"


def render_native_markdown(
    launches: list[dict[str, Any]], aggregate: dict[str, Any]
) -> str:
    lines = [
        f"# Native NCU launch metrics ({len(launches)} launches)",
        "",
        "Missing counters are shown as `—` and are never converted to zero. "
        "Byte counters describe kernel memory-system traffic; they are not NSys memcpy bytes.",
        "",
        "| launch | device/context | duration us | SM/Mem/DRAM SOL % | achieved/theoretical occupancy % | integer/control instruction candidates | DRAM R/W/T bytes | L2 bytes | kernel |",
        "|---|---|---:|---|---|---|---|---:|---|",
    ]
    for launch in launches:
        semantic = lambda name: _metric_value_by_semantic(launch, name)
        sol = "/".join(
            _format_native_value(semantic(name))
            for name in ("sm_sol", "mem_sol", "dram_sol")
        )
        dram = "/".join(
            _format_native_value(semantic(name))
            for name in ("dram_read_b", "dram_write_b", "dram_b")
        )
        occupancy = "/".join(
            _format_native_value(semantic(name))
            for name in ("occ", "theoretical_occ")
        )
        instructions = "/".join(
            _launch_candidate_values(launch, role)
            for role in ("integer_instructions", "control_instructions")
        )
        lines.append(
            f"| {_markdown_escape(launch['launch_id'])} | "
            f"{_markdown_escape(launch['device'])}/{_markdown_escape(launch['context'])} | "
            f"{_format_native_value(semantic('dur_us'))} | {sol} | "
            f"{occupancy} | {instructions} | {dram} | "
            f"{_format_native_value(semantic('l2_b'))} | "
            f"`{_markdown_escape(str(launch['kernel'])[:100])}` |"
        )

    lines.extend(
        [
            "",
            "## Per-kernel/per-shape aggregates",
            "",
            "Groups use the exact `(kernel name, grid, block)` identity. NCU replay "
            "duration is included only as an intra-kernel weighting value, never as "
            "serving latency. A headline is `—` unless that metric is numerically "
            "complete for every launch in the group.",
            "",
            "| group | launches | replay duration us | SM/Mem/DRAM SOL % | achieved/theoretical occupancy % | integer/control instruction candidates | DRAM R/W/T bytes | L2 R/W/T bytes | complete metrics | grid×block | kernel |",
            "|---:|---:|---:|---|---|---|---|---|---:|---|---|",
        ]
    )
    for group_index, group in enumerate(aggregate["kernel_shape_groups"]):
        sol = "/".join(
            _format_native_value(_headline_value(group, semantic))
            for semantic in ("sm_sol", "mem_sol", "dram_sol")
        )
        dram = "/".join(
            _format_native_value(_headline_value(group, semantic))
            for semantic in ("dram_read_b", "dram_write_b", "dram_b")
        )
        l2 = "/".join(
            _format_native_value(_headline_value(group, semantic))
            for semantic in ("l2_read_b", "l2_write_b", "l2_b")
        )
        complete_metrics = sum(
            bool(metric["complete"]) for metric in group["metrics"].values()
        )
        grid = "×".join(str(value) for value in group["grid"])
        block = "×".join(str(value) for value in group["block"])
        occupancy = "/".join(
            _format_native_value(_headline_value(group, semantic))
            for semantic in ("occ", "theoretical_occ")
        )
        instructions = "/".join(
            _group_candidate_values(group, role)
            for role in ("integer_instructions", "control_instructions")
        )
        lines.append(
            f"| {group_index} | {group['launch_count']} | "
            f"{_format_native_value(_headline_value(group, 'dur_us'))} | {sol} | "
            f"{occupancy} | {instructions} | {dram} | {l2} | "
            f"{complete_metrics}/{len(group['metrics'])} | {grid}×{block} | "
            f"`{_markdown_escape(str(group['kernel_name'])[:100])}` |"
        )

    lines.extend(
        [
            "",
            "## Counter coverage and aggregates",
            "",
            "| family | metric | raw / numeric coverage | statistic | value | unit |",
            "|---|---|---:|---|---:|---|",
        ]
    )
    for metric_name, values in aggregate["metrics"].items():
        statistic = "raw only"
        number: float | None = None
        for candidate in ("sum", "duration_weighted_mean", "mean"):
            if candidate in values:
                statistic = candidate
                number = float(values[candidate])
                break
        lines.append(
            f"| {_markdown_escape(values['family'])} | `{_markdown_escape(metric_name)}` | "
            f"{values['present_launches']}/{aggregate['launch_count']} / "
            f"{values['numeric_launches']}/{aggregate['launch_count']} | {statistic} | "
            f"{_format_native_value(number)} | {_markdown_escape(values.get('unit') or '—')} |"
        )
    lines.extend(
        [
            "",
            "## Diagnostic candidate coverage",
            "",
            "Candidate spellings are checked independently. SASS per-thread operation "
            "counts and pipeline instruction counts are never combined. An absent "
            "candidate is shown as `—`, not numeric zero.",
            "",
            "| role | status | native metric | numeric coverage | statistic | value |",
            "|---|---|---|---:|---|---:|",
        ]
    )
    for role, candidate in aggregate["diagnostic_candidates"].items():
        if not candidate["metrics"]:
            lines.append(f"| {role} | absent | — | — | — | — |")
            continue
        for metric in candidate["metrics"]:
            lines.append(
                f"| {role} | {candidate['status']} | "
                f"`{_markdown_escape(metric['metric_name'])}` | "
                f"{metric['numeric_launches']}/{aggregate['launch_count']} | "
                f"{metric.get('statistic', 'unavailable')} | "
                f"{_format_native_value(metric.get('value'), str(metric.get('unit') or ''))} |"
            )
    lines.extend(
        [
            "",
            "Explicit stall counters are reported only when present in the CSV. "
            "Recommendation prose is never interpreted as stall evidence.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_launch_csv(path: str | os.PathLike[str], launches: list[dict[str, Any]]) -> None:
    columns = [
        "launch_key",
        "launch_id",
        "process_id",
        "device",
        "context",
        "stream",
        "action_chunk",
        "phase",
        "shape_phase",
        "expected_kv",
        "launch_index",
        "kernel_name",
        "grid_size",
        "block_size",
        "nvtx_stack",
        "metric_name",
        "semantic",
        "family",
        "kind",
        "aggregation",
        "metric_instance",
        "canonical_row",
        "raw_value",
        "raw_unit",
        "normalized_value",
        "normalized_unit",
        "ambiguous",
    ]
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for launch in launches:
            for metric_name, metric in sorted(launch["metrics"].items()):
                for instance_index, raw in enumerate(metric["raw"]):
                    writer.writerow(
                        {
                            "launch_key": launch["key"],
                            "launch_id": launch["launch_id"],
                            "process_id": launch["process_id"],
                            "device": launch["device"],
                            "context": launch["context"],
                            "stream": launch["stream"],
                            "action_chunk": launch.get("action_chunk", ""),
                            "phase": launch.get("phase", ""),
                            "shape_phase": launch.get("shape_phase", ""),
                            "expected_kv": launch.get("expected_kv", ""),
                            "launch_index": launch.get("launch_index", ""),
                            "kernel_name": launch["kernel"],
                            "grid_size": launch["grid"],
                            "block_size": launch["block"],
                            "nvtx_stack": json.dumps(
                                launch.get("nvtx_stack", []), ensure_ascii=False
                            ),
                            "metric_name": metric_name,
                            "semantic": metric["semantic"],
                            "family": metric["family"],
                            "kind": metric["kind"],
                            "aggregation": metric["aggregation"],
                            "metric_instance": instance_index,
                            "canonical_row": instance_index == 0,
                            "raw_value": raw["value"],
                            "raw_unit": raw["unit"],
                            "normalized_value": metric.get("value", "")
                            if instance_index == 0
                            else "",
                            "normalized_unit": metric.get("unit", "")
                            if instance_index == 0
                            else "",
                            "ambiguous": bool(metric.get("ambiguous")),
                        }
                    )


def _write_json(path: str | os.PathLike[str], payload: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_text(path: str | os.PathLike[str], text: str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding="utf-8")


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module_dirs", nargs="*", help="legacy per-kernel summary directories")
    parser.add_argument(
        "--native-csv",
        help=(
            "native long-form `ncu --page details --csv "
            "--print-metric-name name` export"
        ),
    )
    parser.add_argument("--details", help="optional native details export carrying NVTX stacks")
    parser.add_argument(
        "--validate-source-csv",
        help=(
            "validate a native `ncu --csv --page source` export and print the "
            "number of address-to-source/line correlation rows"
        ),
    )
    parser.add_argument(
        "--raw-report",
        help="closed .ncu-rep to bind cryptographically into structured outputs",
    )
    parser.add_argument(
        "--output-dir",
        help="write launch_metrics.json/csv, aggregate_metrics.json, and analysis.md",
    )
    parser.add_argument("--per-launch-json", "--json", dest="per_launch_json")
    parser.add_argument("--aggregate-json")
    parser.add_argument("--output-csv", dest="output_csv")
    parser.add_argument("--markdown", "--markdown-output", dest="markdown_output")
    return parser


def main(arguments: Iterable[str] | None = None) -> int:
    args = _argument_parser().parse_args(list(arguments) if arguments is not None else None)
    if args.validate_source_csv:
        if args.native_csv or args.module_dirs:
            raise ValueError(
                "--validate-source-csv cannot be combined with native or legacy analysis"
            )
        print(len(parse_source_correlation_csv(args.validate_source_csv)))
        return 0
    if args.native_csv:
        if args.module_dirs:
            raise ValueError("module directories cannot be combined with --native-csv")
        source_artifacts = None
        if args.raw_report:
            if not args.details:
                raise ValueError("--raw-report provenance binding requires --details")
            source_artifacts = source_artifact_identities(
                raw_report=args.raw_report,
                native_csv=args.native_csv,
                details=args.details,
            )
        launches = parse_native_csv(args.native_csv)
        if args.details:
            join_details_nvtx(launches, args.details)
        if source_artifacts is not None:
            after = source_artifact_identities(
                raw_report=args.raw_report,
                native_csv=args.native_csv,
                details=args.details,
            )
            if after != source_artifacts:
                raise ValueError("native NCU source artifacts changed during analysis")
        per_launch = per_launch_payload(
            launches,
            source_csv=args.native_csv,
            source_artifacts=source_artifacts,
        )
        aggregate = aggregate_launches(
            launches,
            source_csv=args.native_csv,
            source_artifacts=source_artifacts,
        )
        markdown = render_native_markdown(launches, aggregate)

        per_launch_json = args.per_launch_json
        aggregate_json = args.aggregate_json
        output_csv = args.output_csv
        markdown_output = args.markdown_output
        if args.output_dir:
            output_dir = Path(args.output_dir)
            per_launch_json = per_launch_json or str(output_dir / "launch_metrics.json")
            aggregate_json = aggregate_json or str(output_dir / "aggregate_metrics.json")
            output_csv = output_csv or str(output_dir / "launch_metrics.csv")
            markdown_output = markdown_output or str(output_dir / "analysis.md")
        if per_launch_json:
            _write_json(per_launch_json, per_launch)
        if aggregate_json:
            _write_json(aggregate_json, aggregate)
        if output_csv:
            write_launch_csv(output_csv, launches)
        if markdown_output:
            _write_text(markdown_output, markdown)
        if not any((per_launch_json, aggregate_json, output_csv, markdown_output)):
            print(markdown, end="")
        return 0

    if args.details or args.raw_report or args.output_dir or any(
        (args.per_launch_json, args.aggregate_json, args.output_csv, args.markdown_output)
    ):
        raise ValueError("native output options require --native-csv")
    if not args.module_dirs:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    for module_dir in args.module_dirs:
        print(render(module_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
