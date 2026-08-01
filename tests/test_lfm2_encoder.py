import numpy as np

from calibrated_code_embeddings.lfm2_encoder import normalize_lfm2_weights


def test_normalize_lfm2_transformers_names_and_conv_layout():
    weights = {
        "lfm2.embed_tokens.weight": np.zeros((4, 2)),
        "lfm2.layers.0.conv.conv.weight": np.zeros((2, 1, 3)),
        "lm_head.weight": np.zeros((4, 2)),
    }

    normalized = normalize_lfm2_weights(weights)

    assert set(normalized) == {"embed_tokens.weight", "layers.0.conv.conv.weight"}
    assert normalized["layers.0.conv.conv.weight"].shape == (2, 3, 1)
