"""Restore selected encoder layers to BF16 inside a calibrated MLX artifact."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


def normalized_weight_name(name: str) -> str:
    for prefix in ("model.lfm2.", "lfm2.", "model."):
        if name.startswith(prefix):
            return name.removeprefix(prefix)
    return name


def build_mixed_precision(
    bf16_path: Path,
    quantized_path: Path,
    output: Path,
    *,
    keep_first: int,
    keep_last: int,
    keep_patterns: tuple[str, ...] = (),
) -> dict[str, object]:
    import mlx.core as mx

    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    config = json.loads((quantized_path / "config.json").read_text())
    layer_count = int(config["num_hidden_layers"])
    kept_layers = sorted(
        set(range(min(keep_first, layer_count)))
        | set(range(max(0, layer_count - keep_last), layer_count))
    )
    bf16 = dict(mx.load(str(bf16_path / "model.safetensors")))
    weights = dict(mx.load(str(quantized_path / "model.safetensors")))
    quantized_names = {normalized_weight_name(name): name for name in weights}
    restored = []
    for name, value in bf16.items():
        if not name.endswith(".weight"):
            continue
        normalized = normalized_weight_name(name)
        in_kept_layer = any(
            normalized.startswith(f"layers.{layer}.") for layer in kept_layers
        )
        matches_pattern = any(pattern in normalized for pattern in keep_patterns)
        if not in_kept_layer and not matches_pattern:
            continue
        weight_name = quantized_names.get(normalized)
        scale_name = quantized_names.get(normalized.removesuffix(".weight") + ".scales")
        if weight_name is None or scale_name is None:
            continue
        weights[weight_name] = value
        del weights[scale_name]
        restored.append(normalized.removesuffix(".weight"))

    if (kept_layers or keep_patterns) and not restored:
        raise ValueError("requested BF16 restoration matched no quantized linear modules")

    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    shutil.copytree(quantized_path, temporary)
    try:
        mx.save_safetensors(str(temporary / "model.safetensors"), weights)
        config["quantization"]["mixed_precision_bf16_layers"] = kept_layers
        (temporary / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        report = {
            "schema_version": 1,
            "bf16_source": str(bf16_path),
            "quantized_source": str(quantized_path),
            "bf16_layers": kept_layers,
            "bf16_name_patterns": list(keep_patterns),
            "restored_linear_modules": restored,
        }
        (temporary / "mixed_precision_report.json").write_text(json.dumps(report, indent=2) + "\n")
        modification_path = temporary / "MODIFICATIONS.md"
        mode = str(config.get("quantization", {}).get("mode", "mxfp4")).upper()
        modification_path.write_text(
            modification_path.read_text()
            + f"\nTo limit retrieval drift, encoder layers {kept_layers} retain BF16 linear "
            f"weights; all other eligible linear layers remain calibrated {mode}.\n"
        )
        os.replace(temporary, output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bf16", type=Path, required=True)
    parser.add_argument("--quantized", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--keep-first", type=int, default=0)
    parser.add_argument("--keep-last", type=int, default=0)
    parser.add_argument("--keep-pattern", action="append", default=[])
    args = parser.parse_args()
    report = build_mixed_precision(
        args.bf16,
        args.quantized,
        args.output,
        keep_first=args.keep_first,
        keep_last=args.keep_last,
        keep_patterns=tuple(args.keep_pattern),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
