"""Benchmark the opt-in LFM MXFP4 Metal fusion against native MLX."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence-lengths", default="128,384")
    parser.add_argument("--batch-sizes", default="1,4,8")
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()

    import mlx.core as mx

    from .model import load_mlx_embedding_model

    os.environ.pop("CODE_EMBEDDING_MEGAKERNEL", None)
    native = load_mlx_embedding_model(args.model)
    os.environ["CODE_EMBEDDING_MEGAKERNEL"] = "fused"
    fused = load_mlx_embedding_model(args.model)
    rows = []
    for sequence_length in map(int, args.sequence_lengths.split(",")):
        for batch_size in map(int, args.batch_sizes.split(",")):
            input_ids = mx.full((batch_size, sequence_length), 42, dtype=mx.int32)
            attention_mask = mx.ones((batch_size, sequence_length), dtype=mx.bool_)
            outputs = {}
            for name, wrapper in (("native", native), ("fused", fused)):
                def operation(wrapper=wrapper, input_ids=input_ids, attention_mask=attention_mask):
                    return wrapper.model(input_ids, attention_mask=attention_mask)

                for _ in range(2):
                    mx.eval(operation())
                timings = []
                for _ in range(args.trials):
                    started = time.perf_counter()
                    output = operation()
                    mx.eval(output)
                    timings.append(time.perf_counter() - started)
                timings.sort()
                median = timings[len(timings) // 2]
                outputs[name] = output
                rows.append(
                    {
                        "sequence_length": sequence_length,
                        "batch_size": batch_size,
                        "path": name,
                        "median_seconds": median,
                    }
                )
            reference = outputs["native"].astype(mx.float32).reshape(-1)
            candidate = outputs["fused"].astype(mx.float32).reshape(-1)
            rows.append(
                {
                    "sequence_length": sequence_length,
                    "batch_size": batch_size,
                    "path": "parity",
                    "cosine": float(
                        (
                            reference
                            @ candidate
                            / (mx.linalg.norm(reference) * mx.linalg.norm(candidate))
                        ).item()
                    ),
                    "relative_l2": float(
                        (mx.linalg.norm(reference - candidate) / mx.linalg.norm(reference)).item()
                    ),
                }
            )
    result = {
        "schema_version": 1,
        "model": str(args.model),
        "device": str(mx.default_device()),
        "mlx_peak_memory_bytes": mx.get_peak_memory(),
        "implementation": "mxfp4_w1_w3_swiglu_fusion_then_native_w2",
        "installed_layers": fused.megakernel_layers,
        "accepted": False,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(result, indent=2) + "\n"
    args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
