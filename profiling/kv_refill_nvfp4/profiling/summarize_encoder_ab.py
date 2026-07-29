#!/usr/bin/env python3
"""Summarize the policy timing lines from an encoder serving-sim A/B run.

The serving path prints one ``Time taken: ...`` record for the initialization
request and one for every action chunk.  This tool is deliberately pure stdlib
so the SLURM harness can run it without importing torch or the model tree.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path


_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_TIMING_RE = re.compile(
    rf"Time taken:\s*Total\s+(?P<total>{_NUMBER})\s+seconds,\s*"
    rf"Text Encoder\s+(?P<text_encoder>{_NUMBER})\s+seconds,\s*"
    rf"Image Encoder\s+(?P<image_encoder>{_NUMBER})\s+seconds,\s*"
    rf"VAE\s+(?P<vae>{_NUMBER})\s+seconds,\s*"
    rf"KV Cache Creation\s+(?P<kv_cache_creation>{_NUMBER})\s+seconds,\s*"
    rf"Diffusion\s+(?P<diffusion>{_NUMBER})\s+seconds,\s*"
    rf"DIT Compute Steps\s+(?P<dit_compute_steps>\d+)\s+steps,\s*"
    rf"Scheduler\s+(?P<scheduler>{_NUMBER})\s+seconds"
)
_FLOAT_FIELDS = (
    "total",
    "text_encoder",
    "image_encoder",
    "vae",
    "kv_cache_creation",
    "diffusion",
    "scheduler",
)
_MARKERS = {
    "prompt_cache_enabled": "[prompt-cache] enabled",
    "prompt_cache_miss": "[prompt-cache] miss encoded",
    "vae_compile_enabled": "[vae-compile] isolated VAE encode compile enabled",
    "vae_warmup_complete": "[vae-compile] static T=9,T=33 warmup complete",
}


def _phase(call_index: int) -> tuple[str, int | None]:
    if call_index == 0:
        return "initial", None
    chunk = call_index - 1
    return ("reset" if chunk % 4 == 3 else "steady"), chunk


def parse_log(path: Path, chunks: int) -> dict:
    text = path.read_text(errors="replace")
    calls = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        match = _TIMING_RE.search(line)
        if match is None:
            continue
        phase, chunk = _phase(len(calls))
        record = {
            "call": len(calls),
            "chunk": chunk,
            "phase": phase,
            "line": line_number,
            **{field: float(match.group(field)) for field in _FLOAT_FIELDS},
            "dit_compute_steps": int(match.group("dit_compute_steps")),
        }
        if not all(math.isfinite(record[field]) for field in _FLOAT_FIELDS):
            raise ValueError(f"{path}:{line_number}: non-finite timing value")
        calls.append(record)

    expected = chunks + 1
    if len(calls) != expected:
        raise ValueError(
            f"{path}: expected {expected} policy timing lines "
            f"(initial + {chunks} chunks), found {len(calls)}"
        )

    return {
        "path": str(path.resolve()),
        "markers": {name: text.count(marker) for name, marker in _MARKERS.items()},
        "calls": calls,
        "summary": summarize_calls(calls),
    }


def _stats(records: list[dict], field: str) -> dict:
    values = [record[field] for record in records]
    return {
        "count": len(values),
        "mean_s": statistics.fmean(values),
        "median_s": statistics.median(values),
        "min_s": min(values),
        "max_s": max(values),
    }


def summarize_calls(calls: list[dict]) -> dict:
    groups = {
        "initial": [record for record in calls if record["phase"] == "initial"],
        "steady": [record for record in calls if record["phase"] == "steady"],
        "reset": [record for record in calls if record["phase"] == "reset"],
        "action_all": [record for record in calls if record["chunk"] is not None],
        "all": calls,
    }
    return {
        group: {field: _stats(records, field) for field in _FLOAT_FIELDS}
        for group, records in groups.items()
    }


def compare_summaries(baseline: dict, candidate: dict) -> dict:
    comparison = {}
    for group in baseline:
        comparison[group] = {}
        for field in _FLOAT_FIELDS:
            base = baseline[group][field]["mean_s"]
            cand = candidate[group][field]["mean_s"]
            comparison[group][field] = {
                "baseline_mean_s": base,
                "candidate_mean_s": cand,
                "delta_s": cand - base,
                "reduction_pct": (100.0 * (base - cand) / base) if base else None,
                "speedup": (base / cand) if cand else None,
            }
    return comparison


def read_config(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    config = {}
    for line_number, raw in enumerate(path.read_text().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"{path}:{line_number}: expected key=value")
        key, value = line.split("=", 1)
        config[key] = value
    return config


def _fmt(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_markdown(payload: dict) -> str:
    labels = payload["labels"]
    comparison = payload["comparison"]
    lines = [
        "# Encoder serving-sim A/B timing",
        "",
        f"Baseline: `{labels['baseline']}`; candidate: `{labels['candidate']}`. ",
        "Times are parsed from rank-0 policy timing lines and exclude VAE compile prewarm.",
        "",
        "| Phase | Calls | Baseline total (s) | Candidate total (s) | Total reduction | "
        "Attributed component | Baseline component (s) | Candidate component (s) | "
        "Component reduction |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    candidate_summary = payload["candidate"]["summary"]
    for group in ("initial", "steady", "reset", "action_all"):
        total = comparison[group]["total"]
        # DreamZero brackets T=33 inside encode_image, so its GPU time is
        # printed under Image Encoder.  Only the steady T=9 call is bracketed
        # by the VAE event.  Keep action_all component-free rather than mixing
        # two mutually exclusive attribution buckets.
        component_field = {
            "initial": "image_encoder",
            "steady": "vae",
            "reset": "image_encoder",
            "action_all": None,
        }[group]
        calls = candidate_summary[group]["total"]["count"]
        if component_field is None:
            component_name = component_base = component_candidate = component_reduction = "n/a"
        else:
            component = comparison[group][component_field]
            component_name = component_field.replace("_", " ")
            component_base = _fmt(component["baseline_mean_s"])
            component_candidate = _fmt(component["candidate_mean_s"])
            component_reduction = f"{_fmt(component['reduction_pct'], 2)}%"
        lines.append(
            f"| {group} | {calls} | {_fmt(total['baseline_mean_s'])} | "
            f"{_fmt(total['candidate_mean_s'])} | {_fmt(total['reduction_pct'], 2)}% | "
            f"{component_name} | {component_base} | {component_candidate} | "
            f"{component_reduction} |"
        )
    lines.extend((
        "",
        "Positive reduction percentages mean the compiled candidate is faster.",
        "T=33 reset/initial VAE work is attributed to `Image Encoder` by the source events; "
        "steady T=9 work is attributed to `VAE`.",
        "Source timing lines are rounded to 0.01 s; use CUDA events or Nsight for small deltas.",
        "Numerical parity is gated separately by `serving_sim.py --compare` for both ranks.",
        "",
    ))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline_log", type=Path)
    parser.add_argument("candidate_log", type=Path)
    parser.add_argument("--chunks", type=int, required=True)
    parser.add_argument("--baseline-label", default="vae_eager")
    parser.add_argument("--candidate-label", default="vae_compiled")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-markdown", type=Path, required=True)
    args = parser.parse_args()
    if args.chunks < 1:
        parser.error("--chunks must be positive")

    baseline = parse_log(args.baseline_log, args.chunks)
    candidate = parse_log(args.candidate_log, args.chunks)
    payload = {
        "schema_version": 1,
        "labels": {
            "baseline": args.baseline_label,
            "candidate": args.candidate_label,
        },
        "config": read_config(args.config),
        "baseline": baseline,
        "candidate": candidate,
        "comparison": compare_summaries(
            baseline["summary"], candidate["summary"]
        ),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    args.out_markdown.write_text(render_markdown(payload))
    print(render_markdown(payload), end="")


if __name__ == "__main__":
    main()
