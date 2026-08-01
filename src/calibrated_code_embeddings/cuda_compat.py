"""Fail closed when a CUDA environment cannot target the Pascal compute lane."""

from __future__ import annotations

import re
from typing import Any


def _major_minor(version: str, *, label: str) -> tuple[int, int]:
    match = re.match(r"^(\d+)\.(\d+)", version)
    if match is None:
        raise RuntimeError(f"cannot parse {label} version {version!r}")
    return int(match.group(1)), int(match.group(2))


def require_pascal_cuda(
    torch: Any,
    *,
    workload: str,
    require_bf16: bool,
    required_capability: tuple[int, int] | None = None,
) -> dict[str, object]:
    """Validate the shared CUDA 12.6 / PyTorch 2.13 compatibility contract.

    P100 is the preferred device for coarse FP64 optimization work. Encoder
    training, calibration, and teacher inference require BF16 and must remain on
    an accelerator that actually reports BF16 support, normally the RTX 3090 Ti.
    """

    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is unavailable for {workload}")

    cuda_version = torch.version.cuda
    if cuda_version is None:
        raise RuntimeError(f"PyTorch was built without CUDA support for {workload}")
    cuda_major_minor = _major_minor(cuda_version, label="CUDA")
    if cuda_major_minor[0] >= 13:
        raise RuntimeError(
            f"{workload} refuses CUDA {cuda_version}: CUDA 13 removed Pascal support; "
            "use the pinned CUDA 12.6 / PyTorch 2.13 environment"
        )
    if cuda_major_minor != (12, 6):
        raise RuntimeError(
            f"{workload} refuses CUDA {cuda_version}: use the pinned CUDA 12.6 "
            "toolchain for the shared P100-compatible environment"
        )

    torch_version = str(torch.__version__).split("+", 1)[0]
    torch_major_minor = _major_minor(torch_version, label="PyTorch")
    if torch_major_minor != (2, 13):
        raise RuntimeError(
            f"{workload} refuses PyTorch {torch.__version__}: use PyTorch 2.13.x "
            "for the shared Pascal-compatible environment"
        )

    arch_list = list(torch.cuda.get_arch_list())
    if "sm_60" not in arch_list:
        raise RuntimeError(
            f"{workload} refuses a CUDA wheel without sm_60; compiled architectures: "
            f"{', '.join(arch_list)}"
        )

    device_index = torch.cuda.current_device()
    capability = tuple(torch.cuda.get_device_capability(device_index))
    device_name = torch.cuda.get_device_name(device_index)
    bf16_supported = bool(torch.cuda.is_bf16_supported())
    if required_capability is not None and capability != required_capability:
        expected = f"sm_{required_capability[0]}{required_capability[1]}"
        actual = f"sm_{capability[0]}{capability[1]}"
        raise RuntimeError(
            f"{workload} requires {expected}, but {device_name} reports {actual}; "
            "select a P100 explicitly"
        )
    if require_bf16 and not bf16_supported:
        raise RuntimeError(
            f"{workload} requires native BF16, but {device_name} sm_{capability[0]}"
            f"{capability[1]} does not report BF16 support; keep this stage on the 3090 Ti"
        )

    return {
        "workload": workload,
        "cuda": cuda_version,
        "torch": str(torch.__version__),
        "device_index": device_index,
        "device": device_name,
        "compute_capability": list(capability),
        "bf16_supported": bf16_supported,
        "compiled_architectures": arch_list,
        "required_compute_capability": (
            list(required_capability) if required_capability is not None else None
        ),
        "role": (
            "bf16_compute"
            if require_bf16
            else "p100_compute"
            if required_capability == (6, 0)
            else "fp64_optimizer"
        ),
    }
