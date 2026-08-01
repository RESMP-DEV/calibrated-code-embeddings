"""Persistent constrained Optuna search over the active MLX simdgroup QMM tiles."""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

from .metal_tile_benchmark import mlx_runtime_receipt, timed_pair


@dataclass(frozen=True)
class Tile:
    bm: int
    bn: int
    bk: int
    wm: int
    wn: int

    @property
    def threads(self) -> int:
        return 32 * self.wm * self.wn

    @property
    def threadgroup_bytes(self) -> int:
        # M4 stages one activation and one decoded-weight tile in BF16.
        return (self.bm + self.bn) * (self.bk + 8) * 2

    def valid(self) -> bool:
        if self.bm % self.wm or self.bn % self.wn:
            return False
        if (self.bm // self.wm) % 8 or (self.bn // self.wn) % 8:
            return False
        if self.bk < 32 or self.bk % 32:
            return False
        if self.threads > 1024 or self.threadgroup_bytes > 32 * 1024:
            return False
        # The loader assigns an integral number of packed reads to every thread
        # for both MXFP4 and MXFP8 layers in the mixed artifact.
        activation_integral = (self.bm * self.bk) % self.threads == 0
        if not activation_integral:
            return False
        activation_reads = (self.bm * self.bk) // self.threads
        if activation_reads > self.bk or self.bk % activation_reads:
            return False
        for pack_factor in (1, 2):
            packed_values = (self.bk * self.bn) // pack_factor
            if packed_values % self.threads:
                return False
            weight_reads = max(1, packed_values // self.threads)
            if weight_reads * pack_factor > 32:
                return False
        return True

    def environment(self) -> dict[str, str]:
        return {
            "MLX_QMM_BM": str(self.bm),
            "MLX_QMM_BN": str(self.bn),
            "MLX_QMM_BK": str(self.bk),
            "MLX_QMM_WM": str(self.wm),
            "MLX_QMM_WN": str(self.wn),
        }


def parse_shapes(value: str) -> tuple[tuple[int, int], ...]:
    return tuple(tuple(map(int, item.split("x"))) for item in value.split(","))


def suggest_tile(trial) -> Tile:
    return Tile(
        bm=trial.suggest_categorical("bm", [32, 64, 128, 256]),
        bn=trial.suggest_categorical("bn", [32, 64, 128]),
        bk=trial.suggest_categorical("bk", [32, 64, 128]),
        wm=trial.suggest_categorical("wm", [1, 2, 4, 8]),
        wn=trial.suggest_categorical("wn", [1, 2, 4, 8]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bf16", type=Path, required=True)
    parser.add_argument("--quantized", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--storage", required=True)
    parser.add_argument("--study-name", default="lfm25-m4-simdgroup-tiles")
    parser.add_argument(
        "--shapes",
        default="128x1,128x4,128x16,384x1,384x4,384x8,384x16",
    )
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    import mlx.core as mx
    import optuna

    from .model import load_mlx_embedding_model

    shapes = parse_shapes(args.shapes)
    bf16 = load_mlx_embedding_model(args.bf16)
    quantized = load_mlx_embedding_model(args.quantized)
    inputs = {
        shape: (
            mx.full((shape[1], shape[0]), 42, dtype=mx.int32),
            mx.ones((shape[1], shape[0]), dtype=mx.bool_),
        )
        for shape in shapes
    }

    def constraints(trial) -> tuple[float]:
        return tuple(trial.user_attrs.get("constraints", (1.0,)))

    sampler = optuna.samplers.TPESampler(
        seed=17,
        multivariate=True,
        constraints_func=constraints,
        n_startup_trials=12,
    )
    study = optuna.create_study(
        study_name=args.study_name,
        storage=args.storage,
        sampler=sampler,
        direction="minimize",
        load_if_exists=True,
    )
    if not study.trials:
        for bm, wm in ((32, 2), (64, 4), (128, 8)):
            study.enqueue_trial({"bm": bm, "bn": 32, "bk": 32, "wm": wm, "wn": 2})

    def objective(trial) -> float:
        tile = suggest_tile(trial)
        if not tile.valid():
            raise optuna.TrialPruned("invalid Metal tile geometry")
        os.environ.update(tile.environment())
        measured = []
        ratios = []
        try:
            for sequence_length, batch_size in shapes:
                input_ids, attention_mask = inputs[(sequence_length, batch_size)]

                def bf16_operation(
                    input_ids=input_ids, attention_mask=attention_mask
                ):
                    return bf16.model(input_ids, attention_mask=attention_mask)

                def quantized_operation(
                    input_ids=input_ids, attention_mask=attention_mask
                ):
                    return quantized.model(input_ids, attention_mask=attention_mask)

                medians, samples, _outputs = timed_pair(
                    {"bf16": bf16_operation, "quantized": quantized_operation},
                    mx,
                    warmups=args.warmups,
                    trials=args.repeats,
                )
                ratio = medians["quantized"] / medians["bf16"]
                ratios.append(ratio)
                measured.append(
                    {
                        "sequence_length": sequence_length,
                        "batch_size": batch_size,
                        "bf16_median_seconds": medians["bf16"],
                        "quantized_median_seconds": medians["quantized"],
                        "ratio": ratio,
                        "bf16_samples_seconds": samples["bf16"],
                        "quantized_samples_seconds": samples["quantized"],
                    }
                )
        except RuntimeError as error:
            raise optuna.TrialPruned(f"Metal tile failed: {error}") from error
        score = math.exp(sum(math.log(ratio) for ratio in ratios) / len(ratios))
        worst_ratio = max(ratios)
        trial.set_user_attr("tile", tile.__dict__)
        trial.set_user_attr("threads", tile.threads)
        trial.set_user_attr("threadgroup_bytes", tile.threadgroup_bytes)
        trial.set_user_attr("measurements", measured)
        trial.set_user_attr("worst_ratio", worst_ratio)
        trial.set_user_attr("constraints", [worst_ratio - 1.0])
        return score

    def snapshot(_study, _trial) -> None:
        completed = [
            trial
            for trial in study.trials
            if trial.state == optuna.trial.TrialState.COMPLETE
        ]
        frontier = sorted(
            completed,
            key=lambda trial: (
                max(0.0, float(trial.user_attrs["worst_ratio"]) - 1.0),
                float(trial.value),
            ),
        )
        result = {
            "schema_version": 1,
            "study_name": study.study_name,
            "storage": args.storage,
            "runtime": mlx_runtime_receipt(mx),
            "configuration": {
                "bf16": str(args.bf16),
                "quantized": str(args.quantized),
                "shapes": shapes,
                "warmups": args.warmups,
                "repeats": args.repeats,
            },
            "trial_counts": {
                state.name: sum(trial.state == state for trial in study.trials)
                for state in optuna.trial.TrialState
            },
            "frontier": [
                {
                    "number": trial.number,
                    "score": trial.value,
                    "params": trial.params,
                    "user_attrs": trial.user_attrs,
                }
                for trial in frontier[:10]
            ],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")

    study.optimize(objective, n_trials=args.trials, callbacks=[snapshot])
    snapshot(study, study.trials[-1])
    print(args.output.read_text(), end="")


if __name__ == "__main__":
    main()
