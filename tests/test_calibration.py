import importlib.util

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="MLX not installed")


def test_block_gptq_emits_native_mxfp4_and_never_regresses_rtn() -> None:
    import mlx.core as mx

    from calibrated_code_embeddings.calibration import quantize_matrix_block_gptq_mxfp4

    mx.random.seed(7)
    weight = mx.random.normal((5, 64)).astype(mx.float32)
    activations = mx.random.normal((128, 64)).astype(mx.float32)
    grouped = activations.reshape(128, 2, 32)
    hessian = mx.einsum("tgi,tgj->gij", grouped, grouped)
    packed, scales, metrics = quantize_matrix_block_gptq_mxfp4(weight, hessian, row_chunk=3)
    restored = mx.dequantize(
        packed,
        scales,
        group_size=32,
        bits=4,
        mode="mxfp4",
        dtype=mx.float32,
    )
    mx.eval(restored)
    assert packed.shape == (5, 8)
    assert scales.shape == (5, 2)
    assert restored.shape == weight.shape
    assert metrics["weighted_error_calibrated"] <= metrics["weighted_error_rtn"] * 1.00001


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch not installed")
@pytest.mark.parametrize(("mode", "bits"), (("mxfp4", 4), ("mxfp8", 8)))
def test_cuda_codec_matches_native_mlx_rtn(mode: str, bits: int) -> None:
    import mlx.core as mx
    import numpy as np
    import torch

    from calibrated_code_embeddings.cuda_calibration import quantize_matrix

    generator = np.random.default_rng(11)
    weights = generator.normal(size=(3, 64)).astype(np.float32)
    hessian = np.stack((np.eye(32, dtype=np.float32),) * 2)
    packed, scales, _ = quantize_matrix(
        torch.tensor(weights),
        torch.tensor(hessian),
        mode=mode,
        offsets=(0,),
        row_chunk=3,
        damp=0.01,
        torch=torch,
    )
    expected_packed, expected_scales = mx.quantize(
        mx.array(weights), group_size=32, bits=bits, mode=mode
    )
    mx.eval(expected_packed, expected_scales)

    assert np.array_equal(packed.numpy(), np.array(expected_packed))
    assert np.array_equal(scales.numpy(), np.array(expected_scales))
