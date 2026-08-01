import importlib.util

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch absent")


@pytest.mark.parametrize("group_size", (32, 128))
def test_signed_int4_gptq_never_regresses_rtn(group_size: int) -> None:
    import torch

    from calibrated_code_embeddings.metal_int4_calibration import quantize_symmetric_gptq

    torch.manual_seed(19)
    weight = torch.randn(5, group_size * 2)
    hessian = torch.stack((torch.eye(group_size), torch.eye(group_size)))
    codes, scales, restored, metrics = quantize_symmetric_gptq(
        weight,
        hessian,
        group_size=group_size,
        scale_multipliers=(0.8, 0.9, 1.0, 1.1),
        row_chunk=3,
        damp=0.01,
        torch=torch,
    )

    assert codes.shape == weight.shape
    assert scales.shape == (5, 2)
    assert restored.shape == weight.shape
    assert int(codes.min()) >= -7
    assert int(codes.max()) <= 7
    assert metrics["weighted_error_calibrated"] <= metrics["weighted_error_rtn"]
