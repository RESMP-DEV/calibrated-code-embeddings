from types import SimpleNamespace

import pytest

from calibrated_code_embeddings.cuda_compat import require_pascal_cuda


class FakeCuda:
    def __init__(
        self,
        *,
        bf16: bool = True,
        capability: tuple[int, int] = (8, 6),
        arch_list: tuple[str, ...] = ("sm_60", "sm_86"),
    ) -> None:
        self.bf16 = bf16
        self.capability = capability
        self.arch_list = arch_list

    def is_available(self):
        return True

    def current_device(self):
        return 0

    def get_device_capability(self, _index):
        return self.capability

    def get_device_name(self, _index):
        return "fake gpu"

    def is_bf16_supported(self):
        return self.bf16

    def get_arch_list(self):
        return list(self.arch_list)


def fake_torch(cuda: str, torch: str = "2.13.0+cu126", **cuda_options):
    return SimpleNamespace(
        __version__=torch,
        version=SimpleNamespace(cuda=cuda),
        cuda=FakeCuda(**cuda_options),
    )


def test_accepts_cuda_12_p100_for_fp64_role():
    report = require_pascal_cuda(
        fake_torch("12.6", bf16=False, capability=(6, 0)),
        workload="surrogate fit",
        require_bf16=False,
    )

    assert report["role"] == "fp64_optimizer"
    assert report["compute_capability"] == [6, 0]


def test_p100_lane_rejects_an_ampere_device() -> None:
    with pytest.raises(RuntimeError, match="select a P100 explicitly"):
        require_pascal_cuda(
            fake_torch("12.6", capability=(8, 6)),
            workload="signed INT4 calibration",
            require_bf16=False,
            required_capability=(6, 0),
        )


def test_rejects_cuda_13_even_on_ampere():
    with pytest.raises(RuntimeError, match="CUDA 13 removed Pascal support"):
        require_pascal_cuda(fake_torch("13.1"), workload="calibration", require_bf16=True)


def test_rejects_cuda_12_minor_version_drift():
    with pytest.raises(RuntimeError, match="pinned CUDA 12.6"):
        require_pascal_cuda(
            fake_torch("12.8", bf16=False, capability=(6, 0)),
            workload="surrogate fit",
            require_bf16=False,
        )


def test_rejects_p100_for_bf16_stage():
    with pytest.raises(RuntimeError, match="keep this stage on the 3090 Ti"):
        require_pascal_cuda(
            fake_torch("12.6", bf16=False, capability=(6, 0)),
            workload="calibration",
            require_bf16=True,
        )


def test_rejects_unpinned_pytorch_even_with_cuda_12():
    with pytest.raises(RuntimeError, match="PyTorch 2.13.x"):
        require_pascal_cuda(
            fake_torch("12.6", torch="2.9.1+cu126"),
            workload="calibration",
            require_bf16=True,
        )


def test_rejects_wheel_without_pascal_code():
    with pytest.raises(RuntimeError, match="without sm_60"):
        require_pascal_cuda(
            fake_torch("12.6", arch_list=("sm_70", "sm_86")),
            workload="surrogate fit",
            require_bf16=False,
        )
