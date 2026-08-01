"""Paired bootstrap uncertainty for two retrieval embedding receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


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


def load_paired_embeddings(candidate_path: Path, reference_path: Path):
    with np.load(candidate_path) as candidate, np.load(reference_path) as reference:
        required = {"queries", "passages", "row_ids", "corpus_sha256"}
        for label, receipt in (("candidate", candidate), ("reference", reference)):
            missing = required - set(receipt.files)
            if missing:
                raise ValueError(f"{label} receipt is missing: {', '.join(sorted(missing))}")
        if str(candidate["corpus_sha256"].item()) != str(reference["corpus_sha256"].item()):
            raise ValueError("candidate and reference corpus hashes do not match")
        if not np.array_equal(candidate["row_ids"], reference["row_ids"]):
            raise ValueError("candidate and reference row order does not match")
        return (
            candidate["queries"].copy(),
            candidate["passages"].copy(),
            reference["queries"].copy(),
            reference["passages"].copy(),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    candidate_queries, candidate_passages, reference_queries, reference_passages = (
        load_paired_embeddings(args.candidate, args.reference)
    )
    candidate_scores = reciprocal_ranks(candidate_queries, candidate_passages)
    reference_scores = reciprocal_ranks(reference_queries, reference_passages)
    result = paired_bootstrap(
        candidate_scores,
        reference_scores,
        samples=args.samples,
        seed=args.seed,
    )
    result.update(
        {
            "candidate_embeddings": args.candidate.name,
            "candidate_embeddings_sha256": sha256_file(args.candidate),
            "reference_embeddings": args.reference.name,
            "reference_embeddings_sha256": sha256_file(args.reference),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
