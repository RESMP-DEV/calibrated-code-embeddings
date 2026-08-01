"""Paired acceptance benchmark for the three-layer Metal 4 encoder region."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from calibrated_code_embeddings.metal4_mpp import install_metal4_int4_region3
from calibrated_code_embeddings.model import Lfm2CodeMLX


def parity(reference, candidate) -> dict[str, float]:
    reference = reference.astype(mx.float32)
    candidate = candidate.astype(mx.float32)
    difference = mx.abs(reference - candidate)
    cosine = mx.sum(reference * candidate) / (
        mx.sqrt(mx.sum(reference * reference))
        * mx.sqrt(mx.sum(candidate * candidate))
    )
    mx.eval(difference, cosine)
    return {
        "maximum_absolute_error": float(mx.max(difference)),
        "mean_absolute_error": float(mx.mean(difference)),
        "cosine_similarity": float(cosine),
    }


def paired_benchmark(dense, native, rounds: int, inner: int) -> dict[str, object]:
    def timed(function) -> float:
        started = time.perf_counter_ns()
        for _ in range(inner):
            mx.eval(function())
        return (time.perf_counter_ns() - started) / inner / 1e6

    for _ in range(10):
        mx.eval(dense(), native())
    dense_reference = mx.array(dense())
    native_reference = mx.array(native())
    mx.eval(dense_reference, native_reference)
    rng = random.Random(20260801)
    dense_ms, native_ms, ratios = [], [], []
    for _ in range(rounds):
        order = [("dense", dense), ("native", native)]
        rng.shuffle(order)
        result = {name: timed(function) for name, function in order}
        dense_ms.append(result["dense"])
        native_ms.append(result["native"])
        ratios.append(result["native"] / result["dense"])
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
    return {
        "dense_median_ms": statistics.median(dense_ms),
        "native_median_ms": statistics.median(native_ms),
        "median_paired_ratio": statistics.median(ratios),
        "paired_ratio_bootstrap_95ci": [
            float(np.quantile(bootstrap, 0.025)),
            float(np.quantile(bootstrap, 0.975)),
        ],
        "parity": parity(dense_reference, native_reference),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--inner", type=int, default=20)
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
    hidden = encoder.model.embed_tokens(input_ids)
    for layer in encoder.model.layers[:10]:
        hidden = layer(hidden, additive_mask, mask)
    hidden = mx.array(hidden)
    mx.eval(hidden)

    dense_layers = tuple(encoder.model.layers[10:13])
    install_metal4_int4_region3(encoder.model, args.artifact)
    native_layers = tuple(encoder.model.layers[10:13])

    def dense_region():
        values = hidden
        for layer in dense_layers:
            values = layer(values, additive_mask, mask)
        return values

    def native_region():
        return native_layers[0](hidden, additive_mask, mask)

    def whole(layers):
        encoder.model.layers[10:13] = layers
        return encoder.model(input_ids, attention_mask=mask)

    report = {
        "shape": [1, 64, 1024],
        "layers": [10, 11, 12],
        "rounds": args.rounds,
        "inner": args.inner,
        "isolated_region": paired_benchmark(
            dense_region, native_region, args.rounds, args.inner
        ),
        "whole_encoder": paired_benchmark(
            lambda: whole(dense_layers),
            lambda: whole(native_layers),
            args.rounds,
            args.inner,
        ),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
