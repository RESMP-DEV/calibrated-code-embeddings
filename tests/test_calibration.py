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
