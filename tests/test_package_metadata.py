from pathlib import Path

import pytest

from calibrated_code_embeddings.package_metadata import (
    REQUIRED_METADATA_FILES,
    complete_metadata,
)


def test_complete_metadata_fails_when_required_source_is_missing(tmp_path: Path):
    bf16 = tmp_path / "bf16"
    quantized = tmp_path / "quantized"
    bf16.mkdir()
    quantized.mkdir()

    with pytest.raises(FileNotFoundError, match="required BF16 metadata"):
        complete_metadata(bf16, quantized)


def test_complete_metadata_copies_every_required_file(tmp_path: Path):
    bf16 = tmp_path / "bf16"
    quantized = tmp_path / "quantized"
    bf16.mkdir()
    quantized.mkdir()
    for name in REQUIRED_METADATA_FILES:
        (bf16 / name).write_text(name)

    result = complete_metadata(bf16, quantized)

    assert set(result["copied"]) == set(REQUIRED_METADATA_FILES)
    assert all((quantized / name).is_file() for name in REQUIRED_METADATA_FILES)
