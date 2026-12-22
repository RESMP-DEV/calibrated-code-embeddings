"""Measure active MLX QMM tiles by projection geometry and flattened row count."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

from .metal_tile_benchmark import (
    DEFAULT_PROJECTIONS,
    cosine,
    mlx_runtime_receipt,
    parse_ints,
)
from .metal_tile_search import Tile

DEFAULT_TILES = (
    Tile(32, 32, 32, 2, 2),
    Tile(64, 32, 32, 1, 2),
    Tile(64, 32, 32, 1, 4),
    Tile(32, 32, 32, 2, 1),
    Tile(64, 64, 32, 1, 4),
)


def tile_name(tile: Tile) -> str:
    return f"bm{tile.bm}-bn{tile.bn}-bk{tile.bk}-wm{tile.wm}-wn{tile.wn}"


def parse_tile(value: str) -> Tile:
    parts = tuple(int(item) for item in value.split("/"))
    if len(parts) != 5:
        raise argparse.ArgumentTypeError("tile must be BM/BN/BK/WM/WN")
    tile = Tile(*parts)
    if not tile.valid():
        raise argparse.ArgumentTypeError(f"invalid active-QMM tile geometry: {value}")
    return tile


def _median(samples: list[float]) -> float:
    ordered = sorted(samples)
    return ordered[len(ordered) // 2]


def timed_tiles(
    reference_module,
    candidate_module,
    values,
    candidate_values,
    tiles: tuple[Tile, ...],
    mx,
    *,
    warmups: int,
    trials: int,
    seed: int,
) -> tuple[dict[str, dict[str, object]], dict[str, object]]:
    """Round-robin tiles so run order and thermal drift are not tile aliases."""
    outputs: dict[str, object] = {}
    samples = {
        tile_name(tile): {"bf16": [], "quantized": []}
        for tile in tiles
    }
    for warmup in range(warmups):
        for index, tile in enumerate(tiles):
            os.environ.update(tile.environment())
            operations = (
                ("bf16", reference_module, values),
                ("quantized", candidate_module, candidate_values),
            )
            if (warmup + index) % 2:
                operations = tuple(reversed(operations))
            for variant, module, inputs in operations:
                outputs[variant] = module(inputs)
                mx.eval(outputs[variant])

    randomizer = random.Random(seed)
    for trial in range(trials):
        ordered_tiles = list(tiles)
        randomizer.shuffle(ordered_tiles)
        for index, tile in enumerate(ordered_tiles):
            name = tile_name(tile)
            os.environ.update(tile.environment())
            operations = (
                ("bf16", reference_module, values),
                ("quantized", candidate_module, candidate_values),
            )
            if (trial + index) % 2:
                operations = tuple(reversed(operations))
            for variant, module, inputs in operations:
                started = time.perf_counter()
                outputs[variant] = module(inputs)
                mx.eval(outputs[variant])
                samples[name][variant].append(time.perf_counter() - started)

    measured = {
        name: {
            "bf16_median_seconds": _median(tile_samples["bf16"]),
            "quantized_median_seconds": _median(tile_samples["quantized"]),
            "bf16_samples_seconds": sorted(tile_samples["bf16"]),
            "quantized_samples_seconds": sorted(tile_samples["quantized"]),
        }
        for name, tile_samples in samples.items()
    }
    return measured, outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bf16", type=Path, required=True)
    parser.add_argument("--quantized", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", default="384,512,1536,3072,6144")
    parser.add_argument("--projections", default=",".join(DEFAULT_PROJECTIONS))
    parser.add_argument("--tile", action="append", type=parse_tile, dest="tiles")
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--trials", type=int, default=9)
    parser.add_argument(
        "--quantized-dtype", choices=("bfloat16", "float16"), default="bfloat16"
    )
    args = parser.parse_args()

    import mlx.core as mx

    from .model import load_mlx_embedding_model

    tiles = tuple(args.tiles or DEFAULT_TILES)
    bf16 = load_mlx_embedding_model(args.bf16)
    quantized = load_mlx_embedding_model(args.quantized)
    quantized_dtype = getattr(mx, args.quantized_dtype)
    if quantized_dtype != mx.bfloat16:
        quantized.model.set_dtype(quantized_dtype)
        mx.eval(quantized.model.parameters())
    bf16_modules = dict(bf16.model.named_modules())
    quantized_modules = dict(quantized.model.named_modules())
    projection_names = tuple(item for item in args.projections.split(",") if item)
    measurements = []

    mx.random.seed(17)
    for projection in projection_names:
        reference_module = bf16_modules[projection]
        candidate_module = quantized_modules[projection]
        input_width = int(reference_module.weight.shape[-1])
        output_width = int(reference_module.weight.shape[0])
        for row_count in parse_ints(args.rows):
            values = mx.random.normal((row_count, input_width)).astype(mx.bfloat16)
            candidate_values = values.astype(quantized_dtype)
            tile_measurements, outputs = timed_tiles(
                reference_module,
                candidate_module,
                values,
                candidate_values,
                tiles,
                mx,
                warmups=args.warmups,
                trials=args.trials,
                seed=17 + row_count + input_width + output_width,
            )
            for tile in tiles:
                tile_measurement = tile_measurements[tile_name(tile)]
                bf16_median = float(tile_measurement["bf16_median_seconds"])
                quantized_median = float(tile_measurement["quantized_median_seconds"])
                measurements.append(
                    {
                        "projection": projection,
                        "quantization_mode": getattr(candidate_module, "mode", None),
                        "input_width": input_width,
                        "output_width": output_width,
                        "rows": row_count,
                        "tile": tile.__dict__,
                        "tile_name": tile_name(tile),
                        "bf16_median_seconds": bf16_median,
                        "quantized_median_seconds": quantized_median,
                        "quantized_to_bf16_latency": quantized_median / bf16_median,
                        "bf16_samples_seconds": tile_measurement["bf16_samples_seconds"],
                        "quantized_samples_seconds": tile_measurement[
                            "quantized_samples_seconds"
                        ],
                        "bf16_quantized_cosine": cosine(
                            outputs["bf16"], outputs["quantized"], mx
                        ),
                    }
                )

    oracle = []
    for projection in projection_names:
        for row_count in parse_ints(args.rows):
            candidates = [
                row
                for row in measurements
                if row["projection"] == projection and row["rows"] == row_count
            ]
            best = min(candidates, key=lambda row: row["quantized_median_seconds"])
            oracle.append(
                {
                    "projection": projection,
                    "input_width": best["input_width"],
                    "output_width": best["output_width"],
                    "quantization_mode": best["quantization_mode"],
                    "rows": row_count,
                    "best_tile": best["tile"],
                    "best_tile_name": best["tile_name"],
                    "quantized_to_bf16_latency": best["quantized_to_bf16_latency"],
                }
            )

    result = {
        "schema_version": 1,
        "runtime": mlx_runtime_receipt(mx),
        "configuration": {
            "bf16": str(args.bf16),
            "quantized": str(args.quantized),
            "projections": projection_names,
            "rows": parse_ints(args.rows),
            "tiles": [tile.__dict__ for tile in tiles],
            "warmups": args.warmups,
            "trials": args.trials,
            "quantized_dtype": args.quantized_dtype,
        },
        "measurements": measurements,
        "oracle": oracle,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(result, indent=2) + "\n"
    args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
