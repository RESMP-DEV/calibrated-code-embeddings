from types import SimpleNamespace

from calibrated_code_embeddings.metal_tile_benchmark import (
    file_sha256,
    mlx_runtime_receipt,
    parse_ints,
)


def test_parse_ints() -> None:
    assert parse_ints("128,384,") == (128, 384)


def test_runtime_receipt_hashes_core_dylib_and_metallib(tmp_path) -> None:
    package = tmp_path / "mlx"
    library = package / "lib"
    library.mkdir(parents=True)
    core = package / "core.fake.so"
    dylib = library / "libmlx.dylib"
    metallib = library / "mlx.metallib"
    core.write_bytes(b"core")
    dylib.write_bytes(b"dylib")
    metallib.write_bytes(b"metal")
    mx = SimpleNamespace(
        __file__=str(core),
        default_device=lambda: "gpu",
        device_info=lambda: {"architecture": "test"},
    )

    receipt = mlx_runtime_receipt(mx)

    assert receipt["mlx_core_sha256"] == file_sha256(core)
    assert receipt["libmlx_sha256"] == file_sha256(dylib)
    assert receipt["mlx_metallib_sha256"] == file_sha256(metallib)
