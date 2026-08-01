"""Write a deterministic file-size and SHA-256 manifest for a model artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def build_manifest(artifact: Path) -> dict[str, object]:
    files = {}
    for path in sorted(item for item in artifact.rglob("*") if item.is_file()):
        relative = path.relative_to(artifact).as_posix()
        if relative == "artifact_manifest.json" or relative.startswith(".cache/"):
            continue
        files[relative] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    manifest = {
        "schema_version": 1,
        "artifact": artifact.name,
        "files": files,
        "total_bytes": sum(int(item["bytes"]) for item in files.values()),
    }
    (artifact / "artifact_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args()
    print(json.dumps(build_manifest(args.artifact), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
