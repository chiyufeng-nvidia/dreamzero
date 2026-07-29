"""Shared prompt-result-cache timing validation.

The serving harness and the release-evidence collector both call this module so
that a producer cannot emit a permissive PASS that a later consumer interprets
with a different timing policy.  The first complete four-chunk KV cycle is an
explicit, unmeasured warm-up.  Only the subsequent paired action chunks
contribute to the performance verdict.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any, Mapping


SCHEMA_VERSION = 2
MIN_WARMUP_ACTION_CHUNKS = 4
KV_CYCLE_ACTION_CHUNKS = 4
TIMING_COMPONENT_FIELDS = (
    "text_encoder",
    "image_encoder",
    "vae",
    "kv_cache_creation",
    "diffusion",
    "scheduler",
)
TIMING_FIELDS = ("total", *TIMING_COMPONENT_FIELDS)


class PromptCacheValidationError(ValueError):
    """Raised when prompt-cache timing inputs are malformed."""


def _finite(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PromptCacheValidationError(f"{context} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise PromptCacheValidationError(f"{context} must be finite")
    if result < 0:
        raise PromptCacheValidationError(f"{context} must be non-negative")
    return result


def _config_int(config: Mapping[str, str], key: str) -> int:
    try:
        raw = config[key]
        result = int(raw)
    except (KeyError, TypeError, ValueError) as exc:
        raise PromptCacheValidationError(
            f"prompt-cache config {key!r} must be an integer"
        ) from exc
    if str(result) != str(raw).strip():
        raise PromptCacheValidationError(
            f"prompt-cache config {key!r} must use canonical integer syntax"
        )
    return result


def _config_float(config: Mapping[str, str], key: str) -> float:
    try:
        raw = config[key]
        result = float(raw)
    except (KeyError, TypeError, ValueError) as exc:
        raise PromptCacheValidationError(
            f"prompt-cache config {key!r} must be numeric"
        ) from exc
    if not math.isfinite(result):
        raise PromptCacheValidationError(
            f"prompt-cache config {key!r} must be finite"
        )
    return result


def _calls(timing: Mapping[str, Any], side: str, total_chunks: int) -> list[dict[str, Any]]:
    arm = timing.get(side)
    calls = arm.get("calls") if isinstance(arm, Mapping) else None
    if not isinstance(calls, list) or any(not isinstance(call, Mapping) for call in calls):
        raise PromptCacheValidationError(
            f"prompt-cache timing {side}.calls must be an array of objects"
        )
    if len(calls) != total_chunks + 1:
        raise PromptCacheValidationError(
            f"prompt-cache timing {side}.calls must contain one initial call and "
            f"{total_chunks} action calls; found {len(calls)}"
        )

    normalized: list[dict[str, Any]] = []
    for index, call in enumerate(calls):
        expected_chunk = None if index == 0 else index - 1
        if call.get("chunk") != expected_chunk:
            raise PromptCacheValidationError(
                f"prompt-cache timing {side}.calls[{index}].chunk must be "
                f"{expected_chunk!r}"
            )
        normalized_call: dict[str, Any] = {"chunk": expected_chunk}
        for field in TIMING_FIELDS:
            value = _finite(
                call.get(field),
                f"prompt-cache timing {side}.calls[{index}].{field}",
            )
            if field == "total" and value == 0:
                raise PromptCacheValidationError(
                    f"prompt-cache timing {side}.calls[{index}].total "
                    "must be positive"
                )
            normalized_call[field] = value
        normalized.append(normalized_call)
    return normalized


def _read_config(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise PromptCacheValidationError(
                f"{path}:{line_number}: expected key=value"
            )
        key, value = line.split("=", 1)
        values[key] = value
    return values


def validate_prompt_cache_timing(
    timing: Mapping[str, Any],
    config: Mapping[str, str],
    *,
    expected_measured_chunks: int | None = None,
    expected_warmup_chunks: int | None = None,
    expected_world_size: int | None = None,
    expected_cache_entries: int | None = None,
) -> dict[str, Any]:
    """Return the deterministic timing verdict used by producer and consumer."""

    if timing.get("schema_version") != 1:
        raise PromptCacheValidationError(
            "prompt-cache timing summary must use schema_version 1"
        )
    if timing.get("labels") != {
        "baseline": "prompt_cache_off",
        "candidate": "prompt_cache_on",
    }:
        raise PromptCacheValidationError(
            "prompt-cache timing labels must identify the off/on arms"
        )

    measured_chunks = _config_int(config, "chunks")
    warmup_chunks = _config_int(config, "warmup_chunks")
    total_chunks = _config_int(config, "total_chunks")
    world_size = _config_int(config, "world_size")
    cache_entries = _config_int(config, "prompt_cache_max_entries")
    timing_resolution_s = _config_float(config, "timing_resolution_s")

    if measured_chunks < KV_CYCLE_ACTION_CHUNKS or (
        measured_chunks % KV_CYCLE_ACTION_CHUNKS
    ):
        raise PromptCacheValidationError(
            "prompt-cache measured chunks must be a positive whole number of KV cycles"
        )
    if warmup_chunks < MIN_WARMUP_ACTION_CHUNKS or (
        warmup_chunks % KV_CYCLE_ACTION_CHUNKS
    ):
        raise PromptCacheValidationError(
            "prompt-cache warm-up must contain at least one complete four-chunk KV cycle"
        )
    if total_chunks != warmup_chunks + measured_chunks:
        raise PromptCacheValidationError(
            "prompt-cache total_chunks must equal warmup_chunks + chunks"
        )
    if world_size != 2:
        raise PromptCacheValidationError(
            "prompt-cache timing must use the deployed two-rank topology"
        )
    if cache_entries <= 0:
        raise PromptCacheValidationError(
            "prompt-cache capacity must be positive"
        )
    if not (0.0 < timing_resolution_s <= 0.1):
        raise PromptCacheValidationError(
            "prompt-cache timing_resolution_s must be in (0, 0.1]"
        )
    if expected_measured_chunks is not None and measured_chunks != expected_measured_chunks:
        raise PromptCacheValidationError(
            "prompt-cache measured chunks differ from the study configuration"
        )
    if expected_warmup_chunks is not None and warmup_chunks != expected_warmup_chunks:
        raise PromptCacheValidationError(
            "prompt-cache warm-up chunks differ from the study configuration"
        )
    if expected_world_size is not None and world_size != expected_world_size:
        raise PromptCacheValidationError(
            "prompt-cache world size differs from the expected topology"
        )
    if expected_cache_entries is not None and cache_entries != expected_cache_entries:
        raise PromptCacheValidationError(
            "prompt-cache capacity differs from the study configuration"
        )

    baseline = _calls(timing, "baseline", total_chunks)
    candidate = _calls(timing, "candidate", total_chunks)
    baseline_actions = baseline[1:]
    candidate_actions = candidate[1:]
    warmed_baseline = baseline_actions[warmup_chunks:]
    warmed_candidate = candidate_actions[warmup_chunks:]
    if len(warmed_baseline) != measured_chunks or len(warmed_candidate) != measured_chunks:
        raise PromptCacheValidationError(
            "prompt-cache warmed timing coverage does not match measured chunks"
        )

    failures: list[str] = []
    if baseline[0]["text_encoder"] <= 0 or any(
        call["text_encoder"] <= 0 for call in baseline_actions
    ):
        failures.append(
            "cache-off text encoder must be non-zero for the initial and every action call"
        )
    if candidate[0]["text_encoder"] <= 0:
        failures.append("cache-on initial miss must execute the text encoder")
    if any(call["text_encoder"] != 0 for call in candidate_actions):
        failures.append("cache-on action calls must eliminate text-encoder time")

    baseline_values = [call["total"] for call in warmed_baseline]
    candidate_values = [call["total"] for call in warmed_candidate]
    paired_improvements = [
        baseline_value - candidate_value
        for baseline_value, candidate_value in zip(
            baseline_values, candidate_values, strict=True
        )
    ]
    baseline_mean = statistics.fmean(baseline_values)
    candidate_mean = statistics.fmean(candidate_values)
    improvement_s = baseline_mean - candidate_mean
    reduction_pct = 100.0 * improvement_s / baseline_mean if baseline_mean else None
    strict_threshold = timing_resolution_s / 2.0
    improved_pairs = sum(value > strict_threshold for value in paired_improvements)
    non_regressing_pairs = sum(
        value >= -timing_resolution_s for value in paired_improvements
    )
    required_improved_pairs = math.ceil(0.75 * measured_chunks)

    if baseline_mean <= 0:
        failures.append("cache-off warmed action mean must be positive")
    if improvement_s <= strict_threshold:
        failures.append(
            "cache-on warmed action mean does not improve beyond timing quantization"
        )
    if non_regressing_pairs != measured_chunks:
        failures.append(
            "one or more warmed paired action calls regress beyond timing quantization"
        )
    if improved_pairs < required_improved_pairs:
        failures.append(
            f"only {improved_pairs}/{measured_chunks} warmed pairs improve beyond "
            f"timing quantization; require {required_improved_pairs}"
        )

    positions: dict[str, dict[str, float]] = {}
    for position in range(KV_CYCLE_ACTION_CHUNKS):
        base_position = [
            value
            for call, value in zip(warmed_baseline, baseline_values, strict=True)
            if int(call["chunk"]) % KV_CYCLE_ACTION_CHUNKS == position
        ]
        candidate_position = [
            value
            for call, value in zip(warmed_candidate, candidate_values, strict=True)
            if int(call["chunk"]) % KV_CYCLE_ACTION_CHUNKS == position
        ]
        if not base_position or len(base_position) != len(candidate_position):
            raise PromptCacheValidationError(
                f"prompt-cache warmed KV position {position} lacks paired coverage"
            )
        base_mean = statistics.fmean(base_position)
        candidate_position_mean = statistics.fmean(candidate_position)
        position_improvement = base_mean - candidate_position_mean
        positions[str(position)] = {
            "baseline_mean_s": base_mean,
            "candidate_mean_s": candidate_position_mean,
            "improvement_s": position_improvement,
        }
        if position_improvement < -strict_threshold:
            failures.append(
                f"warmed KV position {position} regresses beyond half the timing resolution"
            )

    off_text_mean = statistics.fmean(
        call["text_encoder"] for call in warmed_baseline
    )
    on_text_mean = statistics.fmean(
        call["text_encoder"] for call in warmed_candidate
    )
    text_saved = off_text_mean - on_text_mean
    if text_saved <= strict_threshold:
        failures.append(
            "cache-on warmed text-encoder saving does not exceed timing quantization"
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "protocol": {
            "warmup_action_chunks": warmup_chunks,
            "measured_action_chunks": measured_chunks,
            "total_action_chunks": total_chunks,
            "kv_cycle_action_chunks": KV_CYCLE_ACTION_CHUNKS,
            "timing_resolution_s": timing_resolution_s,
            "paired_warmed_calls": measured_chunks,
        },
        "warmed_action_total": {
            "baseline_mean_s": baseline_mean,
            "candidate_mean_s": candidate_mean,
            "improvement_s": improvement_s,
            "improvement_ms": improvement_s * 1000.0,
            "reduction_pct": reduction_pct,
            "paired_improvement_count": improved_pairs,
            "paired_non_regression_count": non_regressing_pairs,
            "required_improvement_count": required_improved_pairs,
            "kv_position_means": positions,
        },
        "text_encoder": {
            "cache_off_initial_s": baseline[0]["text_encoder"],
            "cache_on_initial_s": candidate[0]["text_encoder"],
            "cache_off_warmed_action_mean_s": off_text_mean,
            "cache_on_warmed_action_mean_s": on_text_mean,
            "saved_s_per_warmed_action_call": text_saved,
        },
        "action_text_encoder_saved_s_per_call": text_saved,
        "verdict": "FAIL" if failures else "PASS",
        "failures": failures,
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    protocol = report["protocol"]
    action = report["warmed_action_total"]
    text = report["text_encoder"]
    return "\n".join(
        (
            "# Prompt-result-cache serving timing",
            "",
            (
                f"Unmeasured warm-up: `{protocol['warmup_action_chunks']}` action chunks; "
                f"measured paired window: `{protocol['measured_action_chunks']}` action chunks."
            ),
            "",
            "| Metric | Cache off | Cache on | Improvement |",
            "|---|---:|---:|---:|",
            (
                f"| Warmed action mean | {action['baseline_mean_s']:.4f}s | "
                f"{action['candidate_mean_s']:.4f}s | "
                f"{action['improvement_ms']:.2f}ms ({action['reduction_pct']:.2f}%) |"
            ),
            (
                f"| Warmed text encoder mean | "
                f"{text['cache_off_warmed_action_mean_s']:.4f}s | "
                f"{text['cache_on_warmed_action_mean_s']:.4f}s | "
                f"{text['saved_s_per_warmed_action_call']:.4f}s |"
            ),
            "",
            (
                "Paired calls improving beyond half the timing resolution: "
                f"`{action['paired_improvement_count']}/"
                f"{protocol['measured_action_chunks']}`."
            ),
            f"Timing gate verdict: `{report['verdict']}`.",
            "",
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timing-summary", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-markdown", type=Path, required=True)
    parser.add_argument("--expected-measured-chunks", type=int)
    parser.add_argument("--expected-warmup-chunks", type=int)
    parser.add_argument("--expected-world-size", type=int)
    parser.add_argument("--expected-cache-entries", type=int)
    args = parser.parse_args()

    timing = json.loads(args.timing_summary.read_text(encoding="utf-8"))
    config = _read_config(args.config)
    report = validate_prompt_cache_timing(
        timing,
        config,
        expected_measured_chunks=args.expected_measured_chunks,
        expected_warmup_chunks=args.expected_warmup_chunks,
        expected_world_size=args.expected_world_size,
        expected_cache_entries=args.expected_cache_entries,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown = render_markdown(report)
    args.out_markdown.write_text(markdown, encoding="utf-8")
    print(markdown, end="")
    if report["verdict"] != "PASS":
        for failure in report["failures"]:
            print(f"FATAL: {failure}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
