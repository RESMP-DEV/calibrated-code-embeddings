"""Benchmark the calibrated dense cache and shape-aware Steel GEMM policy."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .metal_tile_benchmark import (
    cosine,
    mlx_runtime_receipt,
    parse_ints,
    timed_pair,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bf16", type=Path, required=True)
    parser.add_argument("--quantized", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence-lengths", default="128,384")
    parser.add_argument("--batch-sizes", default="1,2,4,8,16")
    parser.add_argument("--warmups", type=int, default=4)
    parser.add_argument("--trials", type=int, default=11)
    parser.add_argument("--policy", default="lfm25_350m_dense")
    args = parser.parse_args()

    import mlx.core as mx

    from .metal_dense_cache import install_calibrated_dense_cache
    from .model import load_mlx_embedding_model

    bf16 = load_mlx_embedding_model(args.bf16)
    cached = load_mlx_embedding_model(args.quantized)
    replacements = install_calibrated_dense_cache(cached.model)
    rows = []

    def select_policy(value: str | None) -> None:
        if value is None:
            os.environ.pop("MLX_GEMM_SHAPE_POLICY", None)
        else:
            os.environ["MLX_GEMM_SHAPE_POLICY"] = value

    for sequence_length in parse_ints(args.sequence_lengths):
        for batch_size in parse_ints(args.batch_sizes):
            input_ids = mx.full((batch_size, sequence_length), 42, dtype=mx.int32)
            attention_mask = mx.ones((batch_size, sequence_length), dtype=mx.bool_)

            def run(
                wrapper,
                policy,
                input_ids=input_ids,
                attention_mask=attention_mask,
            ):
                select_policy(policy)
                return wrapper.model(input_ids, attention_mask=attention_mask)

            medians, samples, outputs = timed_pair(
                {
                    "bf16": lambda: run(bf16, None),
                    "cache_stock": lambda: run(cached, None),
                    "cache_policy": lambda: run(cached, args.policy),
                },
                mx,
                warmups=args.warmups,
                trials=args.trials,
            )
            rows.append(
                {
                    "sequence_length": sequence_length,
                    "batch_size": batch_size,
                    "flattened_rows": sequence_length * batch_size,
                    "median_seconds": medians,
                    "samples_seconds": samples,
                    "ratio_to_bf16": {
                        name: value / medians["bf16"]
                        for name, value in medians.items()
                    },
                    "cosine_to_bf16": {
                        name: cosine(outputs["bf16"], output, mx)
                        for name, output in outputs.items()
                    },
                }
            )

    result = {
        "schema_version": 1,
        "runtime": mlx_runtime_receipt(mx),
        "configuration": {
            "bf16": str(args.bf16),
            "calibrated_source": str(args.quantized),
            "dense_cache_dtype": "bfloat16",
            "dense_cache_layers": replacements,
            "policy": args.policy,
            "warmups": args.warmups,
            "trials": args.trials,
        },
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    select_policy(None)


if __name__ == "__main__":
    main()
