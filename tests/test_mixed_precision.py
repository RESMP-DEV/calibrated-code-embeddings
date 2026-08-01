from calibrated_code_embeddings.mixed_precision import normalized_weight_name


def test_normalized_weight_name_accepts_transformers_and_mlx_namespaces():
    expected = "layers.11.feed_forward.w2.weight"
    assert normalized_weight_name(expected) == expected
    assert normalized_weight_name("lfm2." + expected) == expected
    assert normalized_weight_name("model.lfm2." + expected) == expected

