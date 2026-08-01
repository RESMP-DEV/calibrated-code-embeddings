from calibrated_code_embeddings.metal_tile_benchmark import parse_ints


def test_parse_ints() -> None:
    assert parse_ints("128,384,") == (128, 384)
