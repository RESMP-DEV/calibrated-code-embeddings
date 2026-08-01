"""Held-out code retrieval benchmark for BF16 and native MX artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from .model import load_mlx_embedding_model


def load_rows(path: Path, limit: int, language: str | None = None) -> list[dict[str, object]]:
    rows = []
    with path.open() as source:
        for line in source:
            row = json.loads(line)
            if language is not None and row["language"] != language:
                continue
            rows.append(row)
            if len(rows) == limit:
                break
    if not rows:
        raise ValueError("benchmark corpus is empty")
    return rows


def metrics(similarity: np.ndarray) -> dict[str, float]:
    order = np.argsort(-similarity, axis=1)
    target = np.arange(similarity.shape[0])[:, None]
    ranks = np.argmax(order == target, axis=1) + 1
    return {
        "recall_at_1": float(np.mean(ranks <= 1)),
        "recall_at_5": float(np.mean(ranks <= 5)),
        "recall_at_10": float(np.mean(ranks <= 10)),
        "mrr": float(np.mean(1.0 / ranks)),
        "ndcg_at_10": float(np.mean(np.where(ranks <= 10, 1.0 / np.log2(ranks + 1), 0.0))),
        "mean_rank": float(np.mean(ranks)),
    }


def benchmark(
    model_path: Path, corpus: Path, limit: int, language: str | None = None
) -> dict[str, object]:
    rows = load_rows(corpus, limit, language)
    model = load_mlx_embedding_model(model_path)
    started = time.perf_counter()
    queries = np.asarray(
        model.encode([str(row["query"]) for row in rows], input_type="query").vectors,
        dtype=np.float32,
    )
    query_seconds = time.perf_counter() - started
    started = time.perf_counter()
    passages = np.asarray(
        model.encode(
            [str(row.get("passage", row.get("text", ""))) for row in rows],
            input_type="passage",
        ).vectors,
        dtype=np.float32,
    )
    passage_seconds = time.perf_counter() - started
    similarity = queries @ passages.T
    result: dict[str, object] = {
        "model_path": str(model_path),
        "corpus": str(corpus),
        "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
        "samples": len(rows),
        "language": language or "all",
        "query_seconds": query_seconds,
        "passage_seconds": passage_seconds,
        "queries_per_second": len(rows) / query_seconds,
        "passages_per_second": len(rows) / passage_seconds,
        **metrics(similarity),
    }
    numeric_values = (value for value in result.values() if isinstance(value, float))
    if not all(math.isfinite(float(value)) for value in numeric_values):
        raise RuntimeError("non-finite benchmark result")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--language")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = benchmark(args.model, args.corpus, args.limit, args.language)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
