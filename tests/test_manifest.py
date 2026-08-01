import hashlib
import json

from calibrated_code_embeddings.manifest import build_manifest


def test_manifest_hashes_artifact_files(tmp_path):
    (tmp_path / "weights.bin").write_bytes(b"weights")

    manifest = build_manifest(tmp_path)

    assert manifest["files"]["weights.bin"] == {
        "bytes": 7,
        "sha256": hashlib.sha256(b"weights").hexdigest(),
    }
    assert json.loads((tmp_path / "artifact_manifest.json").read_text()) == manifest
