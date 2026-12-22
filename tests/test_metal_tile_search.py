from calibrated_code_embeddings.metal_tile_search import Tile, parse_shapes


def test_parse_shapes() -> None:
    assert parse_shapes("128x1,384x8") == ((128, 1), (384, 8))


def test_tile_constraints() -> None:
    assert Tile(32, 32, 32, 2, 2).valid()
    assert Tile(64, 32, 32, 4, 2).valid()
    assert not Tile(128, 64, 64, 3, 2).valid()
    assert not Tile(256, 128, 128, 8, 8).valid()
    assert not Tile(256, 128, 32, 1, 2).valid()
    assert not Tile(64, 64, 64, 1, 2).valid()
