from calibrated_code_embeddings.coreml_export import torchscript_layer_index


def test_torchscript_layer_index_supports_observed_scope_shapes():
    assert torchscript_layer_index(["backbone", "11", "conv"]) == 11
    assert torchscript_layer_index(["backbone", "layers", "13", "conv"]) == 13
    assert torchscript_layer_index(["wrapper", "layers", "13"]) is None
