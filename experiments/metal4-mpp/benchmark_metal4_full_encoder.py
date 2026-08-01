"""Paired benchmark for the single-submission 16-layer Metal 4 encoder body."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mlx.core as mx
from benchmark_metal4_region3 import paired_benchmark

from calibrated_code_embeddings.metal4_mpp import install_metal4_int4_encoder
from calibrated_code_embeddings.model import Lfm2CodeMLX


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--inner", type=int, default=20)
    parser.add_argument(
        "--operator-mode", choices=("bf16", "int4-per-channel"), default="bf16"
    )
    args = parser.parse_args()
    encoder = Lfm2CodeMLX(args.artifact)
    tokens = encoder.tokenizer(
        [
            "export async function indexRepository(root: string) "
            "{ return embed(await readFile(root)); }"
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

    def dense_body():
        values = embedded
        for layer in dense_layers:
            values = layer(values, additive_mask, mask)
        return dense_final_norm(values)

    def native_body():
        return native_layers[0](embedded, additive_mask, mask)

    def whole(layers, final_norm):
        encoder.model.layers[:] = layers
        encoder.model.embedding_norm = final_norm
        return encoder.model(input_ids, attention_mask=mask)

    report = {
        "artifact": str(args.artifact),
        "shape": [1, 64, 1024],
        "layers": list(range(16)),
        "rounds": args.rounds,
        "inner": args.inner,
        "operator_mode": args.operator_mode,
        "perchannel_gate_tile_n": int(os.environ.get("MLX_METAL4_GATE_TILE", "32")),
        "isolated_body": paired_benchmark(
            dense_body, native_body, args.rounds, args.inner
        ),
        "whole_encoder": paired_benchmark(
            lambda: whole(dense_layers, dense_final_norm),
            lambda: whole(native_layers, native_final_norm),
            args.rounds,
            args.inner,
        ),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
