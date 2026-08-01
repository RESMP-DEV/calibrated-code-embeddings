"""Complete calibrated artifacts with required metadata from their BF16 source."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

REQUIRED_METADATA_FILES = (
    "training_report.json",
    "chat_template.jinja",
    "LICENSE",
    "MODIFICATIONS.md",
    "modeling_lfm2_bidirectional.py",
    "embedding_config.json",
    "modules.json",
)
OPTIONAL_METADATA_FILES = ("special_tokens_map.json",)


def complete_metadata(bf16: Path, quantized: Path) -> dict[str, object]:
    missing_sources = [name for name in REQUIRED_METADATA_FILES if not (bf16 / name).is_file()]
    if missing_sources:
        raise FileNotFoundError("missing required BF16 metadata: " + ", ".join(missing_sources))
    copied = []
    for name in (*REQUIRED_METADATA_FILES, *OPTIONAL_METADATA_FILES):
        source = bf16 / name
        destination = quantized / name
        if source.exists() and not destination.exists():
            shutil.copy2(source, destination)
            copied.append(name)
    missing_destinations = [
        name for name in REQUIRED_METADATA_FILES if not (quantized / name).is_file()
    ]
    if missing_destinations:
        raise FileNotFoundError(
            "missing required quantized metadata: " + ", ".join(missing_destinations)
        )
    return {"bf16": str(bf16), "quantized": str(quantized), "copied": copied}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bf16", type=Path, required=True)
    parser.add_argument("--quantized", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(complete_metadata(args.bf16, args.quantized), indent=2))


if __name__ == "__main__":
    main()
