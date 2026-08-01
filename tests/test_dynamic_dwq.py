import importlib.util

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch absent")


def test_affine_quantization_and_precision_budget() -> None:
    import torch

    from calibrated_code_embeddings.dynamic_dwq import (
        affine_quantize,
        choose_high_precision_layers,
        mxfp_quantize,
    )

    weight = torch.linspace(-2, 3, 128).reshape(2, 64)
    codes, scales, biases, restored = affine_quantize(weight, 4, 32, torch)
    assert codes.shape == (2, 2, 32)
    assert scales.shape == biases.shape == (2, 2, 1)
    assert restored.shape == weight.shape
    assert float((restored - weight).abs().max()) < 0.18

    mx_codes, mx_scales, mx_exponents, mx_restored = mxfp_quantize(
        weight, "mxfp4", 32, torch
    )
    assert mx_codes.shape == (2, 2, 32)
    assert mx_scales.shape == mx_exponents.shape == (2, 2, 1)
    assert mx_restored.shape == weight.shape

    layers = [
        {"path": "a", "parameters": 100, "sensitivity": 3.0},
        {"path": "b", "parameters": 100, "sensitivity": 2.0},
        {"path": "c", "parameters": 100, "sensitivity": 1.0},
        {"path": "d", "parameters": 100, "sensitivity": 0.0},
    ]
    assert choose_high_precision_layers(layers, 5.0, 4, 8) == {"a"}
