"""Reversible, diagnostic-only FP32 execution for Wan VAE ``RMS_norm``.

The production DreamZero implementation intentionally remains untouched.  This
module patches only the selected *instances* for the lifetime of a context
manager, which lets ONNX export and eager probing exercise exactly the same
temporary implementation.  Entering the context does not change parameters or
state-dict keys, and every instance attribute is restored in ``finally``.

This helper is for the T=9 numerical investigation only.  It is not a serving
backend and must not be installed into a production model.
"""

from __future__ import annotations

import contextlib
import types
from dataclasses import dataclass
from typing import Any, Iterator


DIAGNOSTIC_KIND = "dreamzero_wan21_vae_t9_fp32_rmsnorm_diagnostic"
DIAGNOSTIC_PRECISION = "bfloat16_io_fp32_rmsnorm_diagnostic_only"
_PATCH_MARKER = "_dreamzero_fp32_rmsnorm_diagnostic_patch"
_MISSING = object()


@dataclass(frozen=True)
class Fp32RmsNormPatch:
    """Description of the module instances patched by one context."""

    module_names: tuple[str, ...]

    @property
    def count(self) -> int:
        return len(self.module_names)


def _is_wan_rms_norm(module: Any) -> bool:
    """Recognize Wan's locally loaded class without importing vendored source."""

    return (
        module.__class__.__name__ == "RMS_norm"
        and hasattr(module, "channel_first")
        and hasattr(module, "scale")
        and hasattr(module, "gamma")
        and hasattr(module, "bias")
    )


def _fp32_rms_norm_forward(module: Any, value: Any):
    """Run the norm, affine scale, and bias in FP32, then restore I/O dtype."""

    # Import lazily so CPU-only contract tests can import and exercise context
    # restoration without requiring a local PyTorch installation.
    import torch.nn.functional as functional

    original_dtype = value.dtype
    dim = 1 if module.channel_first else -1
    normalized = functional.normalize(value.float(), dim=dim)
    gamma = module.gamma.float()
    bias = module.bias.float() if hasattr(module.bias, "float") else module.bias
    result = normalized * module.scale * gamma + bias
    return result.to(dtype=original_dtype)


def _named_modules(root: Any) -> list[tuple[str, Any]]:
    if not hasattr(root, "named_modules"):
        raise TypeError("FP32 RMS_norm patch root must provide named_modules()")
    return list(root.named_modules())


@contextlib.contextmanager
def fp32_rms_norm_context(root: Any) -> Iterator[Fp32RmsNormPatch]:
    """Temporarily replace Wan ``RMS_norm.forward`` on modules below ``root``.

    The patch is deliberately instance-local and non-reentrant.  If discovery,
    assignment, the caller body, or restoration raises, all instances already
    changed by this invocation are still restored in reverse order.
    """

    saved: list[tuple[Any, Any, Any]] = []
    names: list[str] = []
    try:
        for name, module in _named_modules(root):
            if not _is_wan_rms_norm(module):
                continue
            instance_attributes = vars(module)
            if instance_attributes.get(_PATCH_MARKER, False):
                label = name or "<root>"
                raise RuntimeError(
                    f"RMS_norm diagnostic patch is already active for {label}"
                )
            previous_forward = instance_attributes.get("forward", _MISSING)
            previous_marker = instance_attributes.get(_PATCH_MARKER, _MISSING)
            saved.append((module, previous_forward, previous_marker))
            setattr(module, _PATCH_MARKER, True)
            module.forward = types.MethodType(_fp32_rms_norm_forward, module)
            names.append(name or "<root>")

        if not names:
            raise RuntimeError("no Wan RMS_norm modules found below patch root")
        yield Fp32RmsNormPatch(tuple(names))
    finally:
        for module, previous_forward, previous_marker in reversed(saved):
            if previous_forward is _MISSING:
                if "forward" in vars(module):
                    delattr(module, "forward")
            else:
                module.forward = previous_forward
            if previous_marker is _MISSING:
                if _PATCH_MARKER in vars(module):
                    delattr(module, _PATCH_MARKER)
            else:
                setattr(module, _PATCH_MARKER, previous_marker)
