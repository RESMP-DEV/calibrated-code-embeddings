"""Materialize the pinned, permissively licensed source-repository manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def run(*command: str, cwd: Path | None = None) -> str:
    return subprocess.run(
        command,
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def license_files(repo: Path) -> list[dict[str, str]]:
    paths = sorted(
        path
        for path in repo.iterdir()
        if path.is_file()
        and (path.name.lower().startswith("license") or path.name.lower().startswith("copying"))
    )
    if not paths:
        raise RuntimeError(f"no top-level license file found in {repo}")
    return [{"path": path.name, "sha256": file_sha256(path)} for path in paths]


def materialize(manifest_path: Path, destination: Path) -> dict[str, object]:
    manifest = json.loads(manifest_path.read_text())
    destination.mkdir(parents=True, exist_ok=True)
    receipts = []
    for item in manifest["repositories"]:
        repo = destination / item["name"]
        if not repo.exists():
            run(
                "git",
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                item["url"],
                str(repo),
            )
            run("git", "checkout", "--detach", item["revision"], cwd=repo)
        head = run("git", "rev-parse", "HEAD", cwd=repo)
        if head != item["revision"]:
            raise RuntimeError(f"{item['name']} is at {head}, expected {item['revision']}")
        status = run("git", "status", "--porcelain=v1", "--untracked-files=all", cwd=repo)
        if status:
            raise RuntimeError(f"{item['name']} checkout is dirty")
        receipts.append(
            {
                **item,
                "head": head,
                "license_files": license_files(repo),
            }
        )
    receipt = {
        "schema_version": 1,
        "manifest_sha256": file_sha256(manifest_path),
        "destination": str(destination.resolve()),
        "repositories": receipts,
    }
    (destination / "source-receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    )
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("sources/repos.json"))
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(materialize(args.manifest, args.destination), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
