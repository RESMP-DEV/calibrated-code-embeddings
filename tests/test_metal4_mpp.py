import importlib.util

import pytest

from calibrated_code_embeddings.metal4_mpp import Metal4Int4Region3

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("mlx") is None, reason="MLX not installed"
)


def test_full_region_routes_supported_batches_and_falls_back_elsewhere() -> None:
    import mlx.core as mx

    calls = {"native": 0, "layer": 0, "norm": 0}

    def native(values, token_mask, weights, *, stream):
        calls["native"] += 1
        assert token_mask.shape == (values.shape[0] * 64,)
        assert weights == []
        assert stream == mx.gpu
        return values

    def layer(values, attention_mask, token_mask):
        calls["layer"] += 1
        return values + 2

    def final_norm(values):
        calls["norm"] += 1
        return values + 3

    region = Metal4Int4Region3.__new__(Metal4Int4Region3)
    region.originals = (layer,)
    region.final_norm = final_norm
    region.weights = []
    region._native = native
    region._gpu = mx.gpu
    region._bfloat16 = mx.bfloat16

    for batch in range(1, 5):
        values = mx.zeros((batch, 64, 1024), dtype=mx.bfloat16)
        mask = mx.ones((batch, 64), dtype=mx.bool_)
        result = region(values, token_mask=mask)
        assert result.shape == values.shape

    fallback = region(
        mx.zeros((5, 64, 1024), dtype=mx.bfloat16),
        token_mask=mx.ones((5, 64), dtype=mx.bool_),
    )
    mx.eval(fallback)
    assert bool(mx.all(fallback == 5).item())
    assert calls == {"native": 4, "layer": 1, "norm": 1}
