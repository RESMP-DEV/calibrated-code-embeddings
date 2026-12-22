"""Paired benchmark for the experimental M=64 Metal 4 INT4/BF16 FFN."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--inner", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dense = mx.load(str(args.artifact / "model.safetensors"))
    packed = mx.load(str(args.artifact / "metal_int4.safetensors"))
    prefix = "layers.10.feed_forward"
    w1p = packed[f"{prefix}.w1.weight.packed_weight"]
    s1 = packed[f"{prefix}.w1.weight.scales"]
    w3p = packed[f"{prefix}.w3.weight.packed_weight"]
    s3 = packed[f"{prefix}.w3.weight.scales"]
    w1 = dense[f"{prefix}.w1.weight"]
    w2t = mx.contiguous(dense[f"{prefix}.w2.weight"].T)
    w3 = dense[f"{prefix}.w3.weight"]
    x = (mx.random.normal((64, 1024)) * 0.08).astype(mx.bfloat16)
    residual = (mx.random.normal((64, 1024)) * 0.08).astype(mx.bfloat16)
    mx.eval(w1p, s1, w3p, s3, w1, w2t, w3, x, residual)

    def native():
        return mx.fast.metal4_int4_ffn(
            x, w1p, s1, w3p, s3, w2t, residual, stream=mx.gpu
        )

    def bf16():
        gate = x @ w1.T
        up = x @ w3.T
        return (gate * mx.sigmoid(gate) * up) @ w2t + residual

    def timed(function) -> float:
        started = time.perf_counter_ns()
        for _ in range(args.inner):
            mx.eval(function())
        return (time.perf_counter_ns() - started) / args.inner / 1e6

    for _ in range(100):
        mx.eval(native(), bf16())
    native_output, bf16_output = native(), bf16()
    mx.eval(native_output, bf16_output)
    nf, bf = native_output.astype(mx.float32), bf16_output.astype(mx.float32)
    difference = mx.abs(nf - bf)
    cosine = mx.sum(nf * bf) / (
        mx.sqrt(mx.sum(nf * nf)) * mx.sqrt(mx.sum(bf * bf))
    )
    mx.eval(difference, cosine)

    rng = random.Random(20260801)
    native_ms, bf16_ms, ratios = [], [], []
    for _ in range(args.rounds):
        order = [("native", native), ("bf16", bf16)]
        rng.shuffle(order)
        result = {name: timed(function) for name, function in order}
        native_ms.append(result["native"])
        bf16_ms.append(result["bf16"])
        ratios.append(result["native"] / result["bf16"])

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
    median_ratio = statistics.median(ratios)
    print(
        json.dumps(
            {
                "shape": [64, 1024, 4608],
                "rounds": args.rounds,
                "inner": args.inner,
                "native_median_ms": statistics.median(native_ms),
                "bf16_median_ms": statistics.median(bf16_ms),
                "median_paired_ratio": median_ratio,
                "median_speedup_percent": (1.0 - median_ratio) * 100.0,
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
