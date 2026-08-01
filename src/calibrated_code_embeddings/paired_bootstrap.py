"""Paired bootstrap uncertainty for two retrieval embedding receipts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def reciprocal_ranks(queries: np.ndarray, passages: np.ndarray, chunk: int = 256) -> np.ndarray:
    values = []
    for start in range(0, len(queries), chunk):
        scores = queries[start : start + chunk] @ passages.T
        rows = np.arange(len(scores))
        positives = scores[rows, np.arange(start, start + len(scores))]
        ranks = 1 + np.sum(scores > positives[:, None], axis=1)
        values.append(1.0 / ranks)
    return np.concatenate(values)


def paired_bootstrap(
    candidate: np.ndarray,
    reference: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> dict[str, float | int]:
    if candidate.shape != reference.shape:
        raise ValueError("candidate and reference scores must have matching shapes")
    difference = candidate - reference
    generator = np.random.default_rng(seed)
    draws = np.empty(samples, dtype=np.float64)
    for start in range(0, samples, 256):
        count = min(256, samples - start)
        indices = generator.integers(0, len(difference), size=(count, len(difference)))
        draws[start : start + count] = np.mean(difference[indices], axis=1)
    lower, upper = np.quantile(draws, (0.025, 0.975))
    return {
        "pairs": int(len(difference)),
        "bootstrap_samples": samples,
        "seed": seed,
        "candidate_mrr": float(np.mean(candidate)),
        "reference_mrr": float(np.mean(reference)),
        "mrr_difference": float(np.mean(difference)),
        "difference_ci_95_lower": float(lower),
        "difference_ci_95_upper": float(upper),
        "probability_difference_le_zero": float(np.mean(draws <= 0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    with np.load(args.candidate) as candidate, np.load(args.reference) as reference:
        candidate_scores = reciprocal_ranks(candidate["queries"], candidate["passages"])
        reference_scores = reciprocal_ranks(reference["queries"], reference["passages"])
    result = paired_bootstrap(
        candidate_scores,
        reference_scores,
        samples=args.samples,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
