#!/usr/bin/env python3
"""Reproducible arithmetic used by the DreamZero profiling reports.

This module intentionally has no Torch/CUDA dependency.  It covers report
calculations that previously drifted from their source definitions:

* logical DiT GEMM/attention FLOPs grouped by the selected TensorRT engine's
  operand, accumulator, and result dtypes;
* logical VAE conv + attention-matmul FLOPs for cached ``1 + 4n`` encodes;
* a cadence-weighted, warmed four-action-chunk model decomposition including
  reset seed, T=33 VAE, CLIP, patch, and register-adapter work;
* aggregate-only confidence intervals for closed-loop success proportions.

The quality calculation is deliberately labeled *unpaired*.  A paired
noninferiority claim requires the per-seed/per-scene outcome pairs, not just
two aggregate success counts.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class FlopRow:
    name: str
    flops: int

    @property
    def tflop(self) -> float:
        return self.flops / 1e12


@dataclass(frozen=True)
class PrecisionFlopRow:
    """One logical-matmul bucket with an explicit arithmetic signature."""

    name: str
    lhs_dtype: str
    rhs_dtype: str
    accumulator_dtype: str
    result_dtype: str
    flops: int
    evidence: str

    @property
    def tflop(self) -> float:
        return self.flops / 1e12


def matmul_flops(m: int, k: int, n: int, instances: int = 1) -> int:
    """Logical matrix-multiply FLOPs, counting one multiply-add as two."""

    return 2 * m * k * n * instances


# Selected 14B DiT / unified-v6 engine invariants.  The 488 GEMM layer count
# and the two result-format groups are checked independently from the detailed
# TensorRT engine-inspector JSON by ``inspect_engine_precision`` below.
DIT_DIM = 5120
DIT_FFN_DIM = 13824
DIT_LAYERS = 40
DIT_HEADS = 40
DIT_HEAD_DIM = 128
TEXT_TOKENS = 512
IMAGE_TOKENS = 257
VIDEO_TOKENS = 1760
VIDEO_OUT_DIM = 64
DIT_PATCH_IN_CHANNELS = 36
DIT_PATCH_VOLUME = 4
ACTION_TOKENS = 24
ACTION_DIM = 32
STATE_DIM = 64
REGISTER_HIDDEN_DIM = 1024


def _dit_linear_gemm_flops(tokens: int, *, video_output_tokens: int) -> int:
    """Return all 488 DiT linear/head GEMM FLOPs for one forward."""

    d = DIT_DIM
    f = DIT_FFN_DIM
    layers = DIT_LAYERS
    return (
        matmul_flops(tokens, d, d, 4 * layers)  # self q/k/v/o
        + matmul_flops(tokens, d, d, 2 * layers)  # cross q/o
        + matmul_flops(TEXT_TOKENS, d, d, 2 * layers)  # text k/v
        + matmul_flops(IMAGE_TOKENS, d, d, 2 * layers)  # image k/v
        + matmul_flops(tokens, d, f, layers)  # FFN up
        + matmul_flops(tokens, f, d, layers)  # FFN down
        + matmul_flops(TEXT_TOKENS, 4096, d)
        + matmul_flops(TEXT_TOKENS, d, d)
        + matmul_flops(tokens, 256, d)
        + matmul_flops(tokens, d, d)
        + matmul_flops(tokens, d, 6 * d)
        + matmul_flops(IMAGE_TOKENS, 1280, 1280)
        + matmul_flops(IMAGE_TOKENS, 1280, d)
        + matmul_flops(video_output_tokens, d, VIDEO_OUT_DIM)
    )


def _dit_attention_flops(tokens: int, kv_prefix: int) -> int:
    """Logical self/cross QK and PV FLOPs for one DiT forward."""

    self_attention = (
        4
        * tokens
        * DIT_HEAD_DIM
        * (kv_prefix + tokens)
        * DIT_HEADS
        * DIT_LAYERS
    )
    cross_attention = (
        4
        * tokens
        * DIT_HEAD_DIM
        * (TEXT_TOKENS + IMAGE_TOKENS)
        * DIT_HEADS
        * DIT_LAYERS
    )
    return self_attention + cross_attention


def _dit_engine_gemm_flops(tokens: int) -> tuple[int, int]:
    """Return selected-engine NVFP4 GEMM FLOPs by result format.

    Every physical GEMM tactic has block-scaled NVFP4 A and B operands and an
    FP32 accumulator.  Forty FFN-up layers plus the first text, time, and image
    projection (43 layers total) fuse the next NVFP4 quantization into the
    epilogue.  The other 445 GEMMs emit FP16.
    """

    d = DIT_DIM
    f = DIT_FFN_DIM
    layers = DIT_LAYERS

    nvfp4_result = (
        matmul_flops(TEXT_TOKENS, 4096, d)
        + matmul_flops(tokens, 256, d)
        + matmul_flops(IMAGE_TOKENS, 1280, d)
        + matmul_flops(tokens, d, f, layers)
    )
    total = _dit_linear_gemm_flops(tokens, video_output_tokens=VIDEO_TOKENS)
    return total - nvfp4_result, nvfp4_result


def deployed_dit_precision_flops(
    *, tokens: int, kv_prefix: int, forwards: int
) -> list[PrecisionFlopRow]:
    """Logical FLOPs for one fixed-shape unified-engine phase case.

    This scope is intentionally the TensorRT engine only.  It excludes the
    eager BF16 patch/action/state adapters around the engine, and it excludes
    normalization, activation, bias, softmax, copies, and tile padding.
    """

    fp16_result, nvfp4_result = _dit_engine_gemm_flops(tokens)
    return [
        PrecisionFlopRow(
            "TensorRT linear GEMMs; FP16 epilogue result",
            "NVFP4 (E2M1 + UE4M3 scale)",
            "NVFP4 (E2M1 + UE4M3 scale)",
            "FP32",
            "FP16",
            fp16_result * forwards,
            "445 selected GEMM tactics in detailed engine inspector",
        ),
        PrecisionFlopRow(
            "TensorRT linear GEMMs; fused requantized result",
            "NVFP4 (E2M1 + UE4M3 scale)",
            "NVFP4 (E2M1 + UE4M3 scale)",
            "FP32",
            "NVFP4 (E2M1 + UE4M3 scale)",
            nvfp4_result * forwards,
            "43 selected GEMM tactics in detailed engine inspector",
        ),
        PrecisionFlopRow(
            "TensorRT fused self/cross-attention QK and PV matmuls",
            "FP16",
            "FP16",
            "not exposed by engine inspector",
            "FP16 layer boundary",
            _dit_attention_flops(tokens, kv_prefix) * forwards,
            "120 _gemm_mha_v2 layers with Half Q/K/V inputs and Half output",
        ),
    ]


_VAE_POINTWISE_NAMES = {
    "stage-1 shortcut 96->192",
    "stage-2 shortcut 192->384",
    "middle attention qkv + projection",
    "post-encoder 1x1 32->32",
}


def _deployed_vae_precision_flops(input_frames: int = 9) -> list[PrecisionFlopRow]:
    vae_rows = deployed_vae_encoder_flops(input_frames)
    vae_pointwise = sum(
        row.flops for row in vae_rows if row.name in _VAE_POINTWISE_NAMES
    )
    vae_attention = next(
        row.flops for row in vae_rows if row.name == "middle attention QK^T + PV"
    )
    vae_total = sum(row.flops for row in vae_rows)
    return [
        PrecisionFlopRow(
                "eager VAE non-pointwise convolutions (implicit GEMM)",
                "BF16",
                "BF16",
                "FP32",
                "BF16",
                vae_total - vae_pointwise - vae_attention,
                "source shapes; observed CUTLASS implicit-GEMM symbols encode "
                "bf16_bf16_f32...bf16",
        ),
        PrecisionFlopRow(
                "eager VAE GEMM-equivalent 1×1 convolutions",
                "BF16",
                "BF16",
                "not exposed by retained NVJET kernel symbols",
                "BF16",
                vae_pointwise,
                "source Conv2d/CausalConv3d shapes and eager-BF16 boundary; "
                "NVJET symbol does not encode accumulator dtype",
        ),
        PrecisionFlopRow(
                "eager VAE middle-attention QK and PV matmuls",
                "BF16",
                "BF16",
                "not exposed by available trace",
                "BF16 layer boundary",
                vae_attention,
                "source shapes and BF16 fused-attention kernel boundary",
        ),
    ]


def deployed_precision_flops() -> dict[str, list[PrecisionFlopRow]]:
    """Return the three non-additive fixed phase cases used by the report."""

    return {
        "denoise": deployed_dit_precision_flops(
            tokens=1785, kv_prefix=6160, forwards=4
        ),
        "refill": deployed_dit_precision_flops(
            tokens=1760, kv_prefix=4400, forwards=1
        ),
        "vae": _deployed_vae_precision_flops(),
    }


_NVFP4_TACTIC = re.compile(
    r"gemm_block_scaled_ue4m3x(?:e2m1|f4)_ue4m3x(?:e2m1|f4)_f32_f16_"
)
_SELECTED_ENGINE_GEMM_RESULTS = {"FP16": 445, "NVFP4": 43}
_SELECTED_ENGINE_MHA_LAYERS = 120


def inspect_engine_precision(layer_info: dict) -> dict:
    """Fail-closed inventory of dtype signatures in detailed TRT layer info."""

    layers_obj = layer_info.get("layers", {})
    layers = layers_obj.get("Layers") if isinstance(layers_obj, dict) else None
    if not isinstance(layers, list):
        raise ValueError("layer-info JSON lacks layers.Layers detailed inspector data")

    gemm_result_counts = {"FP16": 0, "NVFP4": 0}
    mha_count = 0
    for layer in layers:
        layer_type = layer.get("LayerType")
        tactic = str(layer.get("TacticName", ""))
        if layer_type == "gemm":
            if not _NVFP4_TACTIC.search(tactic):
                raise ValueError(
                    f"unrecognized/non-NVFP4 GEMM tactic for {layer.get('Name')}: {tactic}"
                )
            input_formats = tuple(
                value.get("Format/Datatype") for value in layer.get("Inputs", [])
            )
            if input_formats != ("FP4E2M1", "FP8"):
                raise ValueError(
                    f"unexpected GEMM activation/scale formats for {layer.get('Name')}: "
                    f"{input_formats}"
                )
            outputs = layer.get("Outputs", [])
            if not outputs:
                raise ValueError(f"GEMM layer has no inspector output: {layer.get('Name')}")
            output_formats = tuple(value.get("Format/Datatype") for value in outputs)
            if output_formats == ("Half",):
                gemm_result_counts["FP16"] += 1
            elif output_formats == ("FP4E2M1", "FP8"):
                gemm_result_counts["NVFP4"] += 1
            else:
                raise ValueError(
                    f"unsupported GEMM result format for {layer.get('Name')}: "
                    f"{output_formats}"
                )
        elif tactic.startswith("_gemm_mha_v2"):
            input_formats = [x.get("Format/Datatype") for x in layer.get("Inputs", [])]
            output_formats = [x.get("Format/Datatype") for x in layer.get("Outputs", [])]
            if input_formats != ["Half", "Half", "Half"] or output_formats != ["Half"]:
                raise ValueError(
                    f"unexpected MHA boundary formats for {layer.get('Name')}: "
                    f"{input_formats} -> {output_formats}"
                )
            mha_count += 1

    gemm_count = sum(gemm_result_counts.values())
    if not gemm_count:
        raise ValueError("no detailed GEMM tactics found in layer-info JSON")
    inventory = {
        "gemm_layers": gemm_count,
        "gemm_signature": {
            "lhs": "NVFP4 (E2M1 + UE4M3 block scale)",
            "rhs": "NVFP4 (E2M1 + UE4M3 block scale)",
            "accumulator": "FP32",
        },
        "gemm_result_layers": gemm_result_counts,
        "mixed_nvfp4_fp16_gemm_layers": 0,
        "fused_mha_layers": mha_count,
        "fused_mha_boundary": "FP16 Q/K/V -> FP16",
        "fused_mha_accumulator": "not exposed by engine inspector",
    }
    validate_selected_engine_inventory(inventory)
    return inventory


def validate_selected_engine_inventory(inventory: dict) -> None:
    """Keep the report arithmetic coupled to the exact selected engine."""

    observed_results = inventory.get("gemm_result_layers")
    observed_mha = inventory.get("fused_mha_layers")
    if (
        observed_results != _SELECTED_ENGINE_GEMM_RESULTS
        or observed_mha != _SELECTED_ENGINE_MHA_LAYERS
    ):
        raise ValueError(
            "selected-engine dtype inventory changed: "
            f"GEMM results={observed_results}, MHA={observed_mha}; expected "
            f"GEMM results={_SELECTED_ENGINE_GEMM_RESULTS}, "
            f"MHA={_SELECTED_ENGINE_MHA_LAYERS}"
        )


def conv_flops(
    *,
    output_frames: int,
    height: int,
    width: int,
    in_channels: int,
    out_channels: int,
    kernel: tuple[int, int, int] = (3, 3, 3),
    instances: int = 1,
) -> int:
    """Logical convolution FLOPs, counting one multiply-add as two FLOPs."""

    kt, kh, kw = kernel
    return (
        2
        * output_frames
        * height
        * width
        * in_channels
        * out_channels
        * kt
        * kh
        * kw
        * instances
    )


def deployed_vae_encoder_flops(input_frames: int = 9) -> list[FlopRow]:
    """Return source-derived conv/attention-matmul FLOPs for one VAE encode.

    This deliberately excludes normalization, activation, bias/add, attention
    scaling/softmax, padding/cache copies, and latent normalization.  It is a
    logical batch-1, untiled operator inventory, not measured hardware FLOPs.

    Source invariants:
      * the encoder consumes ``1 + 4n`` RGB frames in cached calls of 1 then 4;
      * residual blocks run before each spatial/temporal downsample;
      * for T=9, temporal levels therefore see 9, 9, 5, and 3 frames;
      * cached temporal-downsample convolutions execute only on the 4-frame
        calls; the initial one-frame call only seeds the cache;
      * channel-changing residual blocks include 1x1 shortcuts.
    """

    if input_frames < 1 or (input_frames - 1) % 4:
        raise ValueError("VAE input_frames must have the cached form 1 + 4n")
    cached_calls = (input_frames - 1) // 4
    stage2_frames = 1 + 2 * cached_calls
    stage3_frames = 1 + cached_calls
    temporal1_output_frames = 2 * cached_calls
    temporal2_output_frames = cached_calls

    rows = [
        FlopRow("rgb stem 3->96", conv_flops(
            output_frames=input_frames, height=352, width=640,
            in_channels=3, out_channels=96)),
        FlopRow("stage-0 residual 96->96 (4 convs)", conv_flops(
            output_frames=input_frames, height=352, width=640,
            in_channels=96, out_channels=96, instances=4)),
        FlopRow("downsample-0 spatial", conv_flops(
            output_frames=input_frames, height=176, width=320,
            in_channels=96, out_channels=96, kernel=(1, 3, 3))),
        FlopRow("stage-1 entry 96->192", conv_flops(
            output_frames=input_frames, height=176, width=320,
            in_channels=96, out_channels=192)),
        FlopRow("stage-1 residual 192->192 (3 convs)", conv_flops(
            output_frames=input_frames, height=176, width=320,
            in_channels=192, out_channels=192, instances=3)),
        FlopRow("stage-1 shortcut 96->192", conv_flops(
            output_frames=input_frames, height=176, width=320,
            in_channels=96, out_channels=192, kernel=(1, 1, 1))),
        FlopRow("downsample-1 spatial", conv_flops(
            output_frames=input_frames, height=88, width=160,
            in_channels=192, out_channels=192, kernel=(1, 3, 3))),
        FlopRow("downsample-1 temporal (cached calls only)", conv_flops(
            output_frames=temporal1_output_frames, height=88, width=160,
            in_channels=192, out_channels=192, kernel=(3, 1, 1))),
        FlopRow("stage-2 entry 192->384", conv_flops(
            output_frames=stage2_frames, height=88, width=160,
            in_channels=192, out_channels=384)),
        FlopRow("stage-2 residual 384->384 (3 convs)", conv_flops(
            output_frames=stage2_frames, height=88, width=160,
            in_channels=384, out_channels=384, instances=3)),
        FlopRow("stage-2 shortcut 192->384", conv_flops(
            output_frames=stage2_frames, height=88, width=160,
            in_channels=192, out_channels=384, kernel=(1, 1, 1))),
        FlopRow("downsample-2 spatial", conv_flops(
            output_frames=stage2_frames, height=44, width=80,
            in_channels=384, out_channels=384, kernel=(1, 3, 3))),
        FlopRow("downsample-2 temporal (cached calls only)", conv_flops(
            output_frames=temporal2_output_frames, height=44, width=80,
            in_channels=384, out_channels=384, kernel=(3, 1, 1))),
        FlopRow("stage-3 + middle residuals (8 convs)", conv_flops(
            output_frames=stage3_frames, height=44, width=80,
            in_channels=384, out_channels=384, instances=8)),
        FlopRow("middle attention qkv + projection", conv_flops(
            output_frames=stage3_frames, height=44, width=80,
            in_channels=384, out_channels=384,
            kernel=(1, 1, 1), instances=4)),
        FlopRow(
            "middle attention QK^T + PV",
            4 * stage3_frames * (44 * 80) ** 2 * 384,
        ),
        FlopRow("encoder head 384->32", conv_flops(
            output_frames=stage3_frames, height=44, width=80,
            in_channels=384, out_channels=32)),
        FlopRow("post-encoder 1x1 32->32", conv_flops(
            output_frames=stage3_frames, height=44, width=80,
            in_channels=32, out_channels=32, kernel=(1, 1, 1))),
    ]
    return rows


def _quarter_cycle_average(flops: int) -> int:
    """Average an exact four-chunk-cycle total without silent rounding."""

    quotient, remainder = divmod(flops, 4)
    if remainder:
        raise AssertionError(f"four-chunk FLOP total is not divisible by four: {flops}")
    return quotient


def _dit_patch_embedding_flops(output_tokens: int) -> int:
    return matmul_flops(
        output_tokens,
        DIT_PATCH_IN_CHANNELS * DIT_PATCH_VOLUME,
        DIT_DIM,
    )


def _dit_register_adapter_flops() -> int:
    """Host-side action/state encoder and action decoder for one denoise call."""

    action_encoder = (
        matmul_flops(ACTION_TOKENS, ACTION_DIM, DIT_DIM)
        + matmul_flops(ACTION_TOKENS, 2 * DIT_DIM, DIT_DIM)
        + matmul_flops(ACTION_TOKENS, DIT_DIM, DIT_DIM)
    )
    state_encoder = (
        matmul_flops(1, STATE_DIM, REGISTER_HIDDEN_DIM)
        + matmul_flops(1, REGISTER_HIDDEN_DIM, DIT_DIM)
    )
    action_decoder = (
        matmul_flops(ACTION_TOKENS, DIT_DIM, REGISTER_HIDDEN_DIM)
        + matmul_flops(ACTION_TOKENS, REGISTER_HIDDEN_DIM, ACTION_DIM)
    )
    return action_encoder + state_encoder + action_decoder


def _clip_reset_flops() -> tuple[int, int, int]:
    """Return patch, linear, and attention FLOPs for the 31-block CLIP reset."""

    tokens = 257
    dim = 1280
    ffn_dim = 4 * dim
    blocks = 31
    patch = conv_flops(
        output_frames=1,
        height=16,
        width=16,
        in_channels=3,
        out_channels=dim,
        kernel=(1, 14, 14),
    )
    linear = blocks * (
        matmul_flops(tokens, dim, 3 * dim)
        + matmul_flops(tokens, dim, dim)
        + matmul_flops(tokens, dim, ffn_dim)
        + matmul_flops(tokens, ffn_dim, dim)
    )
    attention = blocks * 4 * tokens * tokens * dim
    return patch, linear, attention


def deployed_prompt_miss_precision_flops() -> list[PrecisionFlopRow]:
    """Source-derived UMT5 work for one exact prompt-cache miss per rank."""

    tokens = 512
    dim = 4096
    ffn_dim = 10240
    layers = 24
    linears = layers * (
        matmul_flops(tokens, dim, dim, instances=4)
        + matmul_flops(tokens, dim, ffn_dim, instances=2)
        + matmul_flops(tokens, ffn_dim, dim)
    )
    attention = layers * 4 * tokens * tokens * dim
    return [
        PrecisionFlopRow(
            "UMT5 linear GEMMs on an exact prompt-cache miss",
            "BF16",
            "BF16",
            "not exposed by retained NVJET kernel symbols",
            "BF16 layer boundary",
            linears,
            "source shapes: 24 layers, four attention projections and three gated-FFN projections",
        ),
        PrecisionFlopRow(
            "UMT5 attention QK and PV matmuls on an exact prompt-cache miss",
            "BF16",
            "BF16",
            "not exposed by available trace",
            "BF16 layer boundary",
            attention,
            "source shapes: 24 layers at the padded 512-token prompt length",
        ),
    ]


def deployed_average_chunk_precision_flops() -> list[PrecisionFlopRow]:
    """Warmed four-chunk-cycle average, per rank/GPU and per action chunk.

    The cycle contains four denoise calls at each KV prefix 880, 2640, 4400,
    and 6160; one refill at each of 880, 2640, and 4400; three T=9 VAEs;
    and one reset containing a T=33 VAE, eager seed, and 31-block CLIP pass.
    Exact prompt-cache hits contribute no text-encoder GEMMs.
    """

    denoise_fp16, denoise_nvfp4 = _dit_engine_gemm_flops(tokens=1785)
    refill_fp16, refill_nvfp4 = _dit_engine_gemm_flops(tokens=1760)
    engine_fp16 = _quarter_cycle_average(16 * denoise_fp16 + 3 * refill_fp16)
    engine_nvfp4 = _quarter_cycle_average(
        16 * denoise_nvfp4 + 3 * refill_nvfp4
    )
    engine_attention = _quarter_cycle_average(
        sum(
            4 * _dit_attention_flops(1785, kv_prefix)
            for kv_prefix in (880, 2640, 4400, 6160)
        )
        + sum(
            _dit_attention_flops(1760, kv_prefix)
            for kv_prefix in (880, 2640, 4400)
        )
    )

    vae9 = _deployed_vae_precision_flops(9)
    vae33 = _deployed_vae_precision_flops(33)
    vae_nonpoint = _quarter_cycle_average(3 * vae9[0].flops + vae33[0].flops)
    vae_pointwise = _quarter_cycle_average(3 * vae9[1].flops + vae33[1].flops)
    vae_attention = _quarter_cycle_average(3 * vae9[2].flops + vae33[2].flops)

    seed_linear = _quarter_cycle_average(
        _dit_linear_gemm_flops(880, video_output_tokens=880)
    )
    seed_attention = _quarter_cycle_average(_dit_attention_flops(880, 0))
    clip_patch, clip_linear, clip_attention = _clip_reset_flops()
    clip_patch = _quarter_cycle_average(clip_patch)
    clip_linear = _quarter_cycle_average(clip_linear)
    clip_attention = _quarter_cycle_average(clip_attention)

    dit_patch = _quarter_cycle_average(
        19 * _dit_patch_embedding_flops(1760)
        + _dit_patch_embedding_flops(880)
    )
    register_adapters = 4 * _dit_register_adapter_flops()

    return [
        PrecisionFlopRow(
            "TensorRT linear GEMMs; FP16 epilogue result",
            "NVFP4 (E2M1 + UE4M3 scale)",
            "NVFP4 (E2M1 + UE4M3 scale)",
            "FP32",
            "FP16",
            engine_fp16,
            "selected engine inspector plus the measured four-chunk phase cadence",
        ),
        PrecisionFlopRow(
            "TensorRT linear GEMMs; fused requantized result",
            "NVFP4 (E2M1 + UE4M3 scale)",
            "NVFP4 (E2M1 + UE4M3 scale)",
            "FP32",
            "NVFP4 (E2M1 + UE4M3 scale)",
            engine_nvfp4,
            "selected engine inspector plus the measured four-chunk phase cadence",
        ),
        PrecisionFlopRow(
            "TensorRT fused self/cross-attention QK and PV matmuls",
            "FP16",
            "FP16",
            "not exposed by engine inspector",
            "FP16 layer boundary",
            engine_attention,
            "resolved KV ladder and 120 Half-boundary MHA layers per engine forward",
        ),
        PrecisionFlopRow(
            "BF16 VAE non-pointwise and DiT patch implicit GEMMs",
            "BF16",
            "BF16",
            "FP32",
            "BF16",
            vae_nonpoint + dit_patch,
            "source shapes; retained CUTLASS symbols encode bf16_bf16_f32...bf16",
        ),
        PrecisionFlopRow(
            "BF16 VAE GEMM-equivalent 1×1 convolutions",
            "BF16",
            "BF16",
            "not exposed by retained NVJET kernel symbols",
            "BF16",
            vae_pointwise,
            "source Conv2d/CausalConv3d shapes and observed BF16 boundaries",
        ),
        PrecisionFlopRow(
            "BF16 CLIP patch Conv2d",
            "BF16",
            "BF16",
            "not exposed by retained convolution trace",
            "BF16",
            clip_patch,
            "source shape and precomputed_convolve_sgemm<bf16> runtime symbol",
        ),
        PrecisionFlopRow(
            "BF16 eager seed/CLIP linears and register-adapter BMMs",
            "BF16",
            "BF16",
            "not exposed by retained NVJET kernel symbols",
            "BF16 layer boundary",
            seed_linear + clip_linear + register_adapters,
            "source shapes and BF16 wrapper boundaries; no mixed BF16xFP16 GEMM found",
        ),
        PrecisionFlopRow(
            "BF16 eager seed/VAE/CLIP attention QK and PV matmuls",
            "BF16",
            "BF16",
            "not exposed by available trace",
            "BF16 layer boundary",
            seed_attention + vae_attention + clip_attention,
            "source shapes and observed BF16 fused-attention boundaries",
        ),
    ]


def deployed_average_chunk_component_flops() -> list[FlopRow]:
    """Reconciliation of the warmed average by model component."""

    overall_rows = deployed_average_chunk_precision_flops()
    engine = sum(row.flops for row in overall_rows[:3])
    vae9 = sum(row.flops for row in deployed_vae_encoder_flops(9))
    vae33 = sum(row.flops for row in deployed_vae_encoder_flops(33))
    vae = _quarter_cycle_average(3 * vae9 + vae33)
    seed = _quarter_cycle_average(
        _dit_linear_gemm_flops(880, video_output_tokens=880)
        + _dit_attention_flops(880, 0)
    )
    clip = _quarter_cycle_average(sum(_clip_reset_flops()))
    wrappers = (
        _quarter_cycle_average(
            19 * _dit_patch_embedding_flops(1760)
            + _dit_patch_embedding_flops(880)
        )
        + 4 * _dit_register_adapter_flops()
    )
    return [
        FlopRow("TensorRT denoise + regular refill", engine),
        FlopRow("VAE encode (3x T=9 + 1x T=33 per cycle)", vae),
        FlopRow("eager BF16 reset seed, excluding patch embedding", seed),
        FlopRow("CLIP reset image encoder", clip),
        FlopRow("DiT patch embedding + action/state adapters", wrappers),
    ]


def deployed_chunk_cycle_flops() -> list[FlopRow]:
    """Exact per-rank totals at each position of the rolling four-chunk cycle."""

    vae9 = sum(row.flops for row in deployed_vae_encoder_flops(9))
    vae33 = sum(row.flops for row in deployed_vae_encoder_flops(33))
    patch2 = _dit_patch_embedding_flops(1760)
    adapters = _dit_register_adapter_flops()
    regular_host = 5 * patch2 + 4 * adapters
    positions = []
    for index, (denoise_kv, refill_kv) in enumerate(
        ((2640, 880), (4400, 2640), (6160, 4400))
    ):
        engine = sum(
            row.flops
            for row in deployed_dit_precision_flops(
                tokens=1785, kv_prefix=denoise_kv, forwards=4
            )
        ) + sum(
            row.flops
            for row in deployed_dit_precision_flops(
                tokens=1760, kv_prefix=refill_kv, forwards=1
            )
        )
        positions.append(FlopRow(f"regular cycle position {index}", engine + vae9 + regular_host))

    reset_engine = sum(
        row.flops
        for row in deployed_dit_precision_flops(
            tokens=1785, kv_prefix=880, forwards=4
        )
    )
    seed_core = (
        _dit_linear_gemm_flops(880, video_output_tokens=880)
        + _dit_attention_flops(880, 0)
    )
    reset_host = (
        4 * patch2
        + _dit_patch_embedding_flops(880)
        + 4 * adapters
    )
    positions.append(
        FlopRow(
            "reset cycle position 3",
            reset_engine + vae33 + seed_core + sum(_clip_reset_flops()) + reset_host,
        )
    )
    return positions


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("require 0 <= successes <= trials and trials > 0")
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    radius = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return center - radius, center + radius


def newcombe_unpaired_difference_interval(
    candidate_successes: int,
    candidate_trials: int,
    reference_successes: int,
    reference_trials: int,
    z: float = 1.959963984540054,
) -> tuple[float, float, float]:
    """Newcombe-Wilson interval for two independent proportions.

    This is an aggregate-only diagnostic.  Do not substitute it for a paired
    analysis when the same seeds/scenes were evaluated in both arms.
    """

    p_candidate = candidate_successes / candidate_trials
    p_reference = reference_successes / reference_trials
    candidate_low, candidate_high = wilson_interval(
        candidate_successes, candidate_trials, z)
    reference_low, reference_high = wilson_interval(
        reference_successes, reference_trials, z)
    difference = p_candidate - p_reference
    low = difference - math.sqrt(
        (p_candidate - candidate_low) ** 2
        + (reference_high - p_reference) ** 2
    )
    high = difference + math.sqrt(
        (candidate_high - p_candidate) ** 2
        + (p_reference - reference_low) ** 2
    )
    return difference, low, high


def _vae_payload(input_frames: int = 9) -> dict:
    rows = deployed_vae_encoder_flops(input_frames)
    return {
        "method": (
            "logical conv + attention-matmul, multiply-add=2 FLOPs; "
            f"batch-1 untiled source-derived cached T={input_frames} encode; excludes "
            "normalization/activation/bias-add/softmax/padding-copy work"
        ),
        "input_frames": input_frames,
        "rows": [{**asdict(row), "tflop": row.tflop} for row in rows],
        "total_flops": sum(row.flops for row in rows),
        "total_tflop": sum(row.flops for row in rows) / 1e12,
    }


def _precision_payload(layer_info_path: Path | None = None) -> dict:
    phases = deployed_precision_flops()
    payload: dict[str, object] = {
        "method": (
            "logical matrix multiply, multiply-add=2 FLOPs; TensorRT GEMM "
            "dtype signatures from the selected engine's detailed inspector; "
            "attention FLOPs from resolved source/runtime shapes; no tile "
            "padding, predicates, softmax, normalization, activation, bias, or copies"
        ),
        "phase_cases_are_not_additive": True,
        "scope_gaps": [
            "normalization, activation, bias/add, softmax, copies, and tile padding",
            "prompt-cache misses in the warmed average; add the supplied per-miss delta",
        ],
        "phases": {},
    }
    phase_payload: dict[str, object] = {}
    payload["phases"] = phase_payload
    for phase, rows in phases.items():
        total = sum(row.flops for row in rows)
        phase_payload[phase] = {
            "rows": [
                {
                    **asdict(row),
                    "tflop": row.tflop,
                    "share": row.flops / total,
                }
                for row in rows
            ],
            "total_flops": total,
            "total_tflop": total / 1e12,
        }

    overall_rows = deployed_average_chunk_precision_flops()
    overall_total = sum(row.flops for row in overall_rows)
    component_rows = deployed_average_chunk_component_flops()
    cycle_rows = deployed_chunk_cycle_flops()
    prompt_miss_rows = deployed_prompt_miss_precision_flops()
    prompt_miss_total = sum(row.flops for row in prompt_miss_rows)
    payload["overall_average_chunk"] = {
        "basis": (
            "per rank/GPU; warmed four-chunk cycle with denoise KV prefixes "
            "880/2640/4400/6160, three regular TRT refills, three T=9 VAEs, "
            "and one reset seed + T=33 VAE + CLIP"
        ),
        "rows": [
            {
                **asdict(row),
                "tflop": row.tflop,
                "share": row.flops / overall_total,
            }
            for row in overall_rows
        ],
        "components": [
            {
                **asdict(row),
                "tflop": row.tflop,
                "share": row.flops / overall_total,
            }
            for row in component_rows
        ],
        "cycle_positions": [
            {**asdict(row), "tflop": row.tflop} for row in cycle_rows
        ],
        "total_flops_per_rank": overall_total,
        "total_tflop_per_rank": overall_total / 1e12,
        "total_flops_two_rank": 2 * overall_total,
        "total_tflop_two_rank": 2 * overall_total / 1e12,
        "prompt_cache_hit_text_encoder_flops": 0,
        "prompt_cache_miss_delta_flops_per_rank": prompt_miss_total,
        "prompt_cache_miss_delta_tflop_per_rank": prompt_miss_total / 1e12,
        "prompt_cache_miss_rows": [
            {**asdict(row), "tflop": row.tflop} for row in prompt_miss_rows
        ],
    }
    if layer_info_path is not None:
        payload["engine_layerinfo"] = str(layer_info_path)
        inventory = inspect_engine_precision(json.loads(layer_info_path.read_text()))
        payload["engine_inventory"] = inventory
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    vae = sub.add_parser("vae", help="print deployed VAE logical FLOP inventory")
    vae.add_argument("--input-frames", type=int, default=9)
    vae.add_argument("--json", action="store_true")
    precision = sub.add_parser(
        "precision", help="print logical FLOPs grouped by arithmetic dtype path"
    )
    precision.add_argument(
        "--engine-layerinfo",
        type=Path,
        help="optional detailed TensorRT engine-inspector JSON to validate",
    )
    precision.add_argument("--json", action="store_true")
    precision.add_argument(
        "--out-json",
        type=Path,
        help="write the validated logical-compute payload atomically",
    )
    quality = sub.add_parser("quality", help="aggregate-only unpaired quality interval")
    quality.add_argument("--candidate-successes", type=int, required=True)
    quality.add_argument("--candidate-trials", type=int, required=True)
    quality.add_argument("--reference-successes", type=int, required=True)
    quality.add_argument("--reference-trials", type=int, required=True)
    quality.add_argument("--noninferiority-margin", type=float, default=0.10)
    args = parser.parse_args()

    if args.command == "vae":
        payload = _vae_payload(args.input_frames)
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            for row in payload["rows"]:
                print(f"{row['name']}: {row['tflop']:.6f} TFLOP")
            print(f"total: {payload['total_tflop']:.6f} TFLOP")
        return

    if args.command == "precision":
        payload = _precision_payload(args.engine_layerinfo)
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            serialized = json.dumps(
                payload, indent=2, sort_keys=True, allow_nan=False
            ) + "\n"
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=args.out_json.parent,
                prefix=f".{args.out_json.name}.",
                delete=False,
            ) as output:
                output.write(serialized)
                temporary = Path(output.name)
            temporary.replace(args.out_json)
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            overall = payload["overall_average_chunk"]
            print(
                "overall warmed average: "
                f"{overall['total_tflop_per_rank']:.6f} TFLOP/rank/chunk; "
                f"{overall['total_tflop_two_rank']:.6f} TFLOP/two-rank chunk"
            )
            for row in overall["rows"]:
                signature = (
                    f"{row['lhs_dtype']} x {row['rhs_dtype']} -> "
                    f"{row['accumulator_dtype']} acc -> {row['result_dtype']}"
                )
                print(
                    f"  {row['tflop']:.6f} TFLOP "
                    f"({100 * row['share']:.3f}%): {signature}"
                )
            for phase, phase_data in payload["phases"].items():
                print(f"{phase}: {phase_data['total_tflop']:.6f} TFLOP")
                for row in phase_data["rows"]:
                    signature = (
                        f"{row['lhs_dtype']} x {row['rhs_dtype']} -> "
                        f"{row['accumulator_dtype']} acc -> {row['result_dtype']}"
                    )
                    print(
                        f"  {row['tflop']:.6f} TFLOP "
                        f"({100 * row['share']:.3f}%): {signature}"
                    )
            if "engine_inventory" in payload:
                inventory = payload["engine_inventory"]
                print(
                    "engine: "
                    f"{inventory['gemm_layers']} NVFP4xNVFP4 GEMMs; "
                    f"results={inventory['gemm_result_layers']}; "
                    f"{inventory['fused_mha_layers']} FP16-boundary MHA layers"
                )
        return

    difference, low, high = newcombe_unpaired_difference_interval(
        args.candidate_successes,
        args.candidate_trials,
        args.reference_successes,
        args.reference_trials,
    )
    margin = args.noninferiority_margin
    payload = {
        "method": "aggregate-only unpaired Newcombe-Wilson 95% interval",
        "paired_analysis_required_for_paired_trials": True,
        "difference": difference,
        "ci95": [low, high],
        "noninferiority_margin": margin,
        "aggregate_evidence_establishes_noninferiority": low > -margin,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
