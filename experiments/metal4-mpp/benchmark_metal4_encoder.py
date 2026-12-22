"""Paired whole-encoder acceptance benchmark for the Metal 4 FFN wrapper."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from calibrated_code_embeddings.metal4_mpp import install_metal4_int4_attention_layers
from calibrated_code_embeddings.model import Lfm2CodeMLX


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--inner", type=int, default=20)
    args = parser.parse_args()
    encoder = Lfm2CodeMLX(args.artifact)
    tokens = encoder.tokenizer(
        ["export async function indexRepository(root: string) { return embed(await readFile(root)); }"],
        padding="max_length",
        truncation=True,
        max_length=64,
        return_tensors="np",
    )
    input_ids = mx.array(tokens["input_ids"])
    mask = mx.array(tokens["attention_mask"].astype(bool))
    dense_layer = encoder.model.layers[10]
    install_metal4_int4_attention_layers(encoder.model, args.artifact)
    native_layer = encoder.model.layers[10]

    def run(layer):
        encoder.model.layers[10] = layer
        output = encoder.model(input_ids, attention_mask=mask)
        mx.eval(output)
        return output

    def timed(layer) -> float:
        started = time.perf_counter_ns()
        for _ in range(args.inner):
            run(layer)
        return (time.perf_counter_ns() - started) / args.inner / 1e6

    for _ in range(10):
        run(dense_layer)
        run(native_layer)
    dense_reference = mx.array(run(dense_layer))
    native_reference = mx.array(run(native_layer))
    mx.eval(dense_reference, native_reference)

    rng = random.Random(20260801)
    dense_ms, native_ms, ratios = [], [], []
    for _ in range(args.rounds):
        order = [("dense", dense_layer), ("native", native_layer)]
        rng.shuffle(order)
        result = {name: timed(layer) for name, layer in order}
        dense_ms.append(result["dense"])
        native_ms.append(result["native"])
        ratios.append(result["native"] / result["dense"])

    dense_float = dense_reference.astype(mx.float32)
    native_float = native_reference.astype(mx.float32)
    difference = mx.abs(dense_float - native_float)
    cosine = mx.sum(dense_float * native_float) / (
        mx.sqrt(mx.sum(dense_float * dense_float))
        * mx.sqrt(mx.sum(native_float * native_float))
    )
    mx.eval(difference, cosine)
    bootstrap_rng = np.random.default_rng(20260801)
    ratio_array = np.asarray(ratios)
    bootstrap = np.asarray(
        [
            np.median(
                bootstrap_rng.choice(ratio_array, ratio_array.size, replace=True)
            )
            for _ in range(20_000)
        ]
    )
    print(
        json.dumps(
            {
                "shape": [1, 64, 1024],
                "rounds": args.rounds,
                "inner": args.inner,
                "dense_median_ms": statistics.median(dense_ms),
                "native_median_ms": statistics.median(native_ms),
                "median_paired_ratio": statistics.median(ratios),
                "paired_ratio_bootstrap_95ci": [
                    float(np.quantile(bootstrap, 0.025)),
                    float(np.quantile(bootstrap, 0.975)),
                ],
                "parity": {
                    "maximum_absolute_error": float(mx.max(difference)),
                    "mean_absolute_error": float(mx.mean(difference)),
                    "cosine_similarity": float(cosine),
                },
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
