import importlib.util

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("mlx") is None, reason="MLX not installed"
)


@pytest.mark.parametrize(("mode", "bits"), (("mxfp4", 4), ("mxfp8", 8)))
def test_dense_cache_preserves_native_mx_linear(mode: str, bits: int) -> None:
    import mlx.core as mx
    import mlx.nn as nn

    from calibrated_code_embeddings.metal_dense_cache import (
        install_calibrated_dense_cache,
    )

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.projection = nn.Linear(64, 32, bias=False)

        def __call__(self, inputs):
            return self.projection(inputs)

    mx.random.seed(31)
    model = Model()
    nn.quantize(model, group_size=32, bits=bits, mode=mode)
    values = mx.random.normal((17, 64)).astype(mx.bfloat16)
    expected = model(values)
    mx.eval(expected)

    assert install_calibrated_dense_cache(model) == 1
    actual = model(values)
    mx.eval(actual)

    assert isinstance(model.projection, nn.Linear)
    assert mx.allclose(actual, expected, rtol=1e-2, atol=1e-2).item()
