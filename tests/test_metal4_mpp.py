import importlib.util

import numpy as np
import pytest

from calibrated_code_embeddings.metal4_mpp import Metal4Int4Region3
from calibrated_code_embeddings.model import Lfm2CodeMLX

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


def test_encoder_mode_batches_and_pads_only_short_inputs() -> None:
    import mlx.core as mx

    class Tokenizer:
        def __call__(
            self, texts, *, padding, truncation, max_length, return_tensors
        ):
            assert truncation is True
            assert return_tensors == "np"
            length = 70 if any("long" in text for text in texts) else 5
            if padding == "max_length":
                length = max_length
            return {
                "input_ids": np.ones((len(texts), length), dtype=np.int32),
                "attention_mask": np.ones((len(texts), length), dtype=bool),
            }

    class Model:
        def __init__(self) -> None:
            self.shapes = []

        def __call__(self, input_ids, *, attention_mask):
            self.shapes.append(tuple(input_ids.shape))
            return mx.ones((*input_ids.shape, 2), dtype=mx.bfloat16)

    encoder = Lfm2CodeMLX.__new__(Lfm2CodeMLX)
    encoder.mx = mx
    encoder.embedding_config = {
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
    }
    encoder.metal4_int4_mode = "encoder"
    encoder.tokenizer = Tokenizer()
    encoder.model = Model()

    short = encoder.encode([f"symbol {index}" for index in range(5)])
    assert len(short.vectors) == 5
    assert encoder.model.shapes == [(4, 64), (1, 64)]

    long = encoder.encode(["long input"], truncate=256)
    assert len(long.vectors) == 1
    assert encoder.model.shapes[-1] == (1, 70)
