import argparse

import pytest

from calibrated_code_embeddings.metal_projection_tile_benchmark import (
    parse_tile,
    tile_name,
)


def test_parse_tile() -> None:
    tile = parse_tile("64/32/32/1/4")

    assert tile_name(tile) == "bm64-bn32-bk32-wm1-wn4"
    assert tile.environment()["MLX_QMM_BM"] == "64"


def test_parse_tile_rejects_invalid_geometry() -> None:
    with pytest.raises(argparse.ArgumentTypeError, match="invalid active-QMM"):
        parse_tile("64/64/64/1/2")


def test_parse_tile_rejects_wrong_arity() -> None:
    with pytest.raises(argparse.ArgumentTypeError, match="BM/BN/BK/WM/WN"):
        parse_tile("64/32/32")
