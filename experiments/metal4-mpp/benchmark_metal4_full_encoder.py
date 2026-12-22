"""Paired benchmark for the single-submission 16-layer Metal 4 encoder body."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import mlx.core as mx
from benchmark_metal4_region3 import paired_benchmark

from calibrated_code_embeddings.metal4_mpp import install_metal4_int4_encoder
from calibrated_code_embeddings.model import Lfm2CodeMLX


def preflight_median_ms(function, *, rounds: int = 3, inner: int = 5) -> float:
    for _ in range(3):
        mx.eval(function())
    samples = []
    for _ in range(rounds):
        started = time.perf_counter_ns()
        for _ in range(inner):
            mx.eval(function())
        samples.append((time.perf_counter_ns() - started) / inner / 1e6)
    return statistics.median(samples)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--batch-size", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--inner", type=int, default=20)
    parser.add_argument(
        "--max-dense-ms",
        type=float,
        help="BF16 ceiling; defaults to 8 ms times the square root of batch size",
    )
    parser.add_argument(
        "--operator-mode", choices=("bf16", "int4-per-channel"), default="bf16"
    )
    parser.add_argument(
        "--pooled-output",
        action="store_true",
        help="benchmark the fused masked-mean and L2-normalized embedding output",
    )
    args = parser.parse_args()
    max_dense_ms = (
        args.max_dense_ms
        if args.max_dense_ms is not None
        else 8.0 * args.batch_size**0.5
    )
    encoder = Lfm2CodeMLX(args.artifact)
    tokens = encoder.tokenizer(
        [
            "export async function indexRepository"
            f"{index}(root: string) {{ return embed(await readFile(root)); }}"
            for index in range(args.batch_size)
        ],
        padding="max_length",
        truncation=True,
        max_length=64,
        return_tensors="np",
    )
    input_ids = mx.array(tokens["input_ids"])
    mask = mx.array(tokens["attention_mask"].astype(bool))
    additive_mask = mx.where(
        mask[:, None, None, :],
        mx.array(0, dtype=mx.bfloat16),
        mx.array(-1e9, dtype=mx.bfloat16),
    )
    embedded = mx.array(encoder.model.embed_tokens(input_ids))
    mx.eval(embedded)
    dense_layers = tuple(encoder.model.layers)
    dense_final_norm = encoder.model.embedding_norm
    install_metal4_int4_encoder(
        encoder.model,
        args.artifact,
        quantize_operators=args.operator_mode == "int4-per-channel",
    )
    native_layers = tuple(encoder.model.layers)
    native_final_norm = encoder.model.embedding_norm

    def pool(hidden):
        hidden = hidden.astype(mx.float32)
        float_mask = mask[..., None].astype(mx.float32)
        pooled = mx.sum(hidden * float_mask, axis=1) / mx.maximum(
            mx.sum(float_mask, axis=1), 1
        )
        return pooled / mx.maximum(
            mx.linalg.norm(pooled, axis=-1, keepdims=True), 1e-12
        )

    def dense_hidden():
        values = embedded
        for layer in dense_layers:
            values = layer(values, additive_mask, mask)
        return dense_final_norm(values)

    def dense_body():
        hidden = dense_hidden()
        return pool(hidden) if args.pooled_output else hidden

    def native_body():
        if args.pooled_output:
            return native_layers[0].encode_pooled(embedded, mask)
        return native_layers[0](embedded, additive_mask, mask)

    def whole(layers, final_norm):
        encoder.model.layers[:] = layers
        encoder.model.embedding_norm = final_norm
        return encoder.model(input_ids, attention_mask=mask)

    def dense_whole():
        hidden = whole(dense_layers, dense_final_norm)
        return pool(hidden) if args.pooled_output else hidden

    def native_whole():
        if args.pooled_output:
            encoder.model.layers[:] = native_layers
            encoder.model.embedding_norm = native_final_norm
            return native_layers[0].encode_pooled(
                encoder.model.embed_tokens(input_ids), mask
            )
        return whole(native_layers, native_final_norm)

    preflight = {
        "isolated_body_dense_median_ms": preflight_median_ms(dense_body),
        "whole_encoder_dense_median_ms": preflight_median_ms(
            dense_whole
        ),
    }
    if any(value > max_dense_ms for value in preflight.values()):
        print(
            json.dumps(
                {
                    "artifact": str(args.artifact),
                    "status": "rejected_control_envelope",
                    "max_dense_ms": max_dense_ms,
                    "preflight": preflight,
                },
                indent=2,
                sort_keys=True,
            )
        )
        raise SystemExit(2)

    isolated_body = paired_benchmark(dense_body, native_body, args.rounds, args.inner)
    whole_encoder = paired_benchmark(
        dense_whole,
        native_whole,
        args.rounds,
        args.inner,
    )
    control_valid = all(
        float(result["dense_median_ms"]) <= max_dense_ms
        for result in (isolated_body, whole_encoder)
    )
    report = {
        "artifact": str(args.artifact),
        "shape": [args.batch_size, 64, 1024],
        "layers": list(range(16)),
        "rounds": args.rounds,
        "inner": args.inner,
        "max_dense_ms": max_dense_ms,
        "control_envelope_valid": control_valid,
        "preflight": preflight,
        "operator_mode": args.operator_mode,
        "pooled_output": args.pooled_output,
        "perchannel_gate_tile_n": int(os.environ.get("MLX_METAL4_GATE_TILE", "32")),
        "perchannel_gate_simdgroups": int(
            os.environ.get("MLX_METAL4_GATE_SIMDGROUPS", "4")
        ),
        "down_variant": os.environ.get(
            "MLX_METAL4_DOWN_VARIANT", "auto_b1_n8_sg4_else_n16_sg8"
        ),
        "conv_projection_variant": os.environ.get(
            "MLX_METAL4_CONV_PROJECTION_VARIANT", "n64_sg4"
        ),
        "fuse_conv_prepare": os.environ.get("MLX_METAL4_FUSE_CONV_PREPARE", "0")
        == "1",
        "fuse_swiglu": os.environ.get("MLX_METAL4_FUSE_SWIGLU", "1") == "1",
        "isolated_body": isolated_body,
        "whole_encoder": whole_encoder,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if not control_valid:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
