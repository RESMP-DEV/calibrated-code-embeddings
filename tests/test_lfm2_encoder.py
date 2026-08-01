from calibrated_code_embeddings.lfm2_encoder import normalize_lfm2_weights


class Array:
    def __init__(self, shape):
        self.shape = shape

    def transpose(self, *axes):
        return Array(tuple(self.shape[index] for index in axes))


def test_normalize_lfm2_transformers_names_and_conv_layout():
    weights = {
        "lfm2.embed_tokens.weight": Array((4, 2)),
        "lfm2.layers.0.conv.conv.weight": Array((2, 1, 3)),
        "lm_head.weight": Array((4, 2)),
    }

    normalized = normalize_lfm2_weights(weights)

    assert set(normalized) == {"embed_tokens.weight", "layers.0.conv.conv.weight"}
    assert normalized["layers.0.conv.conv.weight"].shape == (2, 3, 1)
