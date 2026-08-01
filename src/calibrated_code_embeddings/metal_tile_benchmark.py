"""Benchmark MLX Metal matrix tiles on the exact LFM encoder projections."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from importlib import metadata
from pathlib import Path

DEFAULT_PROJECTIONS = (
    "layers.0.feed_forward.w1",
    "layers.0.feed_forward.w2",
    "layers.0.conv.in_proj",
    "layers.0.conv.out_proj",
)


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in value.split(",") if item)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mlx_runtime_receipt(mx) -> dict[str, object]:
    core_path = Path(mx.__file__).resolve()
    library_path = core_path.parent / "lib" / "libmlx.dylib"
    metallib_path = core_path.parent / "lib" / "mlx.metallib"
    receipt: dict[str, object] = {
        "mlx_version": metadata.version("mlx"),
        "mlx_core_path": str(core_path),
        "mlx_core_sha256": file_sha256(core_path),
        "device": str(mx.default_device()),
        "device_info": mx.device_info(),
        "platform": platform.platform(),
    }
    if library_path.is_file():
        receipt["libmlx_path"] = str(library_path)
        receipt["libmlx_sha256"] = file_sha256(library_path)
    if metallib_path.is_file():
        receipt["mlx_metallib_path"] = str(metallib_path)
        receipt["mlx_metallib_sha256"] = file_sha256(metallib_path)
    return receipt


def timed(operation, mx, *, warmups: int, trials: int) -> tuple[float, list[float], object]:
    output = None
    for _ in range(warmups):
        output = operation()
        mx.eval(output)
    samples = []
    for _ in range(trials):
        started = time.perf_counter()
        output = operation()
        mx.eval(output)
        samples.append(time.perf_counter() - started)
    samples.sort()
    return samples[len(samples) // 2], samples, output


def timed_pair(operations, mx, *, warmups: int, trials: int):
    """Interleave both paths so thermal and frequency drift do not favor one path."""
    items = tuple(operations.items())
    outputs = {}
    samples = {name: [] for name in operations}
    for warmup in range(warmups):
        order = items if warmup % 2 == 0 else tuple(reversed(items))
        for name, operation in order:
            outputs[name] = operation()
            mx.eval(outputs[name])
    for trial in range(trials):
        order = items if trial % 2 == 0 else tuple(reversed(items))
        for name, operation in order:
            started = time.perf_counter()
            outputs[name] = operation()
            mx.eval(outputs[name])
            samples[name].append(time.perf_counter() - started)
    medians = {}
    for name in operations:
        samples[name].sort()
        medians[name] = samples[name][len(samples[name]) // 2]
    return medians, samples, outputs


def cosine(reference, candidate, mx) -> float:
    reference = reference.astype(mx.float32).reshape(-1)
    candidate = candidate.astype(mx.float32).reshape(-1)
    denominator = mx.linalg.norm(reference) * mx.linalg.norm(candidate)
    return float((reference @ candidate / denominator).item())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bf16", type=Path, required=True)
    parser.add_argument("--quantized", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", default="128,256,384,512,1024,1536,3072,6144")
    parser.add_argument("--sequence-lengths", default="128,384")
    parser.add_argument("--batch-sizes", default="1,2,4,8,16")
    parser.add_argument("--projections", default=",".join(DEFAULT_PROJECTIONS))
    parser.add_argument("--scope", choices=("encoder", "projection"), default="encoder")
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--trials", type=int, default=7)
    args = parser.parse_args()

    import mlx.core as mx

    from .model import load_mlx_embedding_model

    bf16 = load_mlx_embedding_model(args.bf16)
    quantized = load_mlx_embedding_model(args.quantized)
    bf16_modules = dict(bf16.model.named_modules())
    quantized_modules = dict(quantized.model.named_modules())
    rows = []

    mx.random.seed(17)
    projection_names = (
        tuple(item for item in args.projections.split(",") if item)
        if args.scope == "projection"
        else ()
    )
    for projection in projection_names:
        reference_module = bf16_modules[projection]
        candidate_module = quantized_modules[projection]
        input_width = int(reference_module.weight.shape[-1])
        for row_count in parse_ints(args.rows):
            values = mx.random.normal((row_count, input_width)).astype(mx.bfloat16)
            medians, samples, outputs = timed_pair(
                {
                    "bf16": lambda module=reference_module, values=values: module(values),
                    "quantized": lambda module=candidate_module, values=values: module(values),
                },
                mx,
                warmups=args.warmups,
                trials=args.trials,
            )
            for variant in ("bf16", "quantized"):
                output = outputs[variant]
                rows.append(
                    {
                        "scope": "projection",
                        "projection": projection,
                        "quantization_mode": getattr(candidate_module, "mode", None),
                        "input_width": input_width,
                        "output_width": int(output.shape[-1]),
                        "rows": row_count,
                        "variant": variant,
                        "median_seconds": medians[variant],
                        "samples_seconds": samples[variant],
                    }
                )
            rows.append(
                {
                    "scope": "projection_parity",
                    "projection": projection,
                    "rows": row_count,
                    "bf16_quantized_cosine": cosine(outputs["bf16"], outputs["quantized"], mx),
                }
            )

    sequence_lengths = (
        parse_ints(args.sequence_lengths) if args.scope == "encoder" else ()
    )
    for sequence_length in sequence_lengths:
        for batch_size in parse_ints(args.batch_sizes):
            input_ids = mx.full((batch_size, sequence_length), 42, dtype=mx.int32)
            attention_mask = mx.ones((batch_size, sequence_length), dtype=mx.bool_)
            operations = {}
            for variant, wrapper in (("bf16", bf16), ("quantized", quantized)):
                def operation(wrapper=wrapper, input_ids=input_ids, attention_mask=attention_mask):
                    return wrapper.model(input_ids, attention_mask=attention_mask)

                operations[variant] = operation
            medians, samples, outputs = timed_pair(
                operations,
                mx,
                warmups=args.warmups,
                trials=args.trials,
            )
            for variant in ("bf16", "quantized"):
                rows.append(
                    {
                        "scope": "encoder",
                        "sequence_length": sequence_length,
                        "batch_size": batch_size,
                        "variant": variant,
                        "median_seconds": medians[variant],
                        "samples_seconds": samples[variant],
                    }
                )
            rows.append(
                {
                    "scope": "encoder_parity",
                    "sequence_length": sequence_length,
                    "batch_size": batch_size,
                    "bf16_quantized_cosine": cosine(outputs["bf16"], outputs["quantized"], mx),
                }
            )

    result = {
        "schema_version": 1,
        "runtime": mlx_runtime_receipt(mx),
        "configuration": {
            "bf16": str(args.bf16),
            "quantized": str(args.quantized),
            "warmups": args.warmups,
            "trials": args.trials,
            "scope": args.scope,
            "kernel_environment": {
                key: os.environ[key]
                for key in sorted(os.environ)
                if key.startswith(("MLX_QMM_", "MLX_DUAL_QMM_"))
                or key == "CODE_EMBEDDING_MEGAKERNEL"
            },
        },
        "mlx_peak_memory_bytes": mx.get_peak_memory(),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(result, indent=2) + "\n"
    args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
