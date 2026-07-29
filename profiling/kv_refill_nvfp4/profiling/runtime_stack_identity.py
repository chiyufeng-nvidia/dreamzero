#!/usr/bin/env python3
"""Emit the profiler-independent identity shared by profiling captures.

Keep profiler and adapter versions out of this record.  The capture scripts
hash this exact output so runs from the same runtime remain comparable even
when they necessarily use different profiler executables.
"""

from __future__ import annotations

import importlib.metadata
import platform


PACKAGES = (
    "numpy",
    "opencv-python",
    "torch",
    "torchvision",
    "tensorrt",
    "nvidia-modelopt",
    "flask",
    "python-socketio",
)


def main() -> None:
    print(f"os={platform.system()} {platform.release()} {platform.machine()}")
    print(f"python={platform.python_version()}")
    for distribution in PACKAGES:
        try:
            version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            version = "not-installed"
        print(f"package:{distribution}={version}")

    try:
        import torch
    except Exception as error:  # pragma: no cover - exercised on capture hosts
        print(f"torch_import=failed:{type(error).__name__}")
    else:
        print(f"torch_cuda={torch.version.cuda}")
        print(f"torch_cudnn={torch.backends.cudnn.version()}")


if __name__ == "__main__":
    main()
