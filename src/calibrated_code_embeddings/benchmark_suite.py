"""Run the complete held-out retrieval and language-generalization benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .benchmark import load_rows, metrics
from .model import load_mlx_embedding_model


def artifact_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def retrieval_metrics(
    queries: np.ndarray, passages: np.ndarray, indices: np.ndarray
) -> dict[str, float]:
    return metrics(queries[indices] @ passages[indices].T)


def drift_metrics(candidate: np.ndarray, reference: np.ndarray, prefix: str) -> dict[str, float]:
    cosine = np.sum(candidate * reference, axis=1)
    return {
        f"{prefix}_mean_cosine_to_bf16": float(np.mean(cosine)),
        f"{prefix}_minimum_cosine_to_bf16": float(np.min(cosine)),
        f"{prefix}_mse_to_bf16": float(np.mean(np.square(candidate - reference))),
    }


def top_k_overlap(
    queries: np.ndarray,
    passages: np.ndarray,
    reference_queries: np.ndarray,
    reference_passages: np.ndarray,
    k: int = 10,
) -> float:
    candidate_order = np.argpartition(-(queries @ passages.T), kth=k - 1, axis=1)[:, :k]
    reference_order = np.argpartition(
        -(reference_queries @ reference_passages.T), kth=k - 1, axis=1
    )[:, :k]
    overlaps = [
        len(set(candidate.tolist()) & set(reference.tolist())) / k
        for candidate, reference in zip(candidate_order, reference_order, strict=True)
    ]
    return float(np.mean(overlaps))


def run(args: argparse.Namespace) -> dict[str, object]:
    rows = load_rows(args.corpus, args.limit)
    row_ids = np.asarray([str(row["pair_id"]) for row in rows])
    corpus_sha256 = hashlib.sha256(args.corpus.read_bytes()).hexdigest()
    languages = np.asarray([str(row["language"]) for row in rows])
    model = load_mlx_embedding_model(args.model)
    started = time.perf_counter()
    queries = np.asarray(
        model.encode(
            [str(row["query"])[: args.max_query_chars] for row in rows],
            input_type="query",
            truncate=args.query_tokens,
        ).vectors,
        dtype=np.float32,
    )
    query_seconds = time.perf_counter() - started
    started = time.perf_counter()
    passages = np.asarray(
        model.encode(
            [
                str(row.get("passage", row.get("text", "")))[: args.max_passage_chars]
                for row in rows
            ],
            input_type="passage",
            truncate=args.passage_tokens,
        ).vectors,
        dtype=np.float32,
    )
    passage_seconds = time.perf_counter() - started

    all_indices = np.arange(len(rows))
    slices = {"all": retrieval_metrics(queries, passages, all_indices)}
    counts = Counter(languages.tolist())
    for language in sorted(counts):
        indices = np.flatnonzero(languages == language)
        slices[language] = {
            "samples": int(indices.size),
            **retrieval_metrics(queries, passages, indices),
        }

    result: dict[str, object] = {
        "schema_version": 1,
        "model_path": str(args.model),
        "quantization": model.config.get("quantization", "bf16"),
        "artifact_bytes": artifact_bytes(args.model),
        "corpus": str(args.corpus),
        "corpus_sha256": corpus_sha256,
        "samples": len(rows),
        "input_limits": {
            "max_query_chars": args.max_query_chars,
            "max_passage_chars": args.max_passage_chars,
            "query_tokens": args.query_tokens,
            "passage_tokens": args.passage_tokens,
        },
        "language_counts": dict(sorted(counts.items())),
        "query_seconds": query_seconds,
        "passage_seconds": passage_seconds,
        "queries_per_second": len(rows) / query_seconds,
        "passages_per_second": len(rows) / passage_seconds,
        "mlx_peak_memory_bytes": model.mx.get_peak_memory(),
        "slices": slices,
    }
    if args.reference_embeddings:
        with np.load(args.reference_embeddings) as reference:
            reference_queries = reference["queries"]
            reference_passages = reference["passages"]
            reference_row_ids = reference["row_ids"]
            reference_corpus_sha256 = str(reference["corpus_sha256"].item())
        if reference_corpus_sha256 != corpus_sha256 or not np.array_equal(
            reference_row_ids, row_ids
        ):
            raise ValueError("reference embedding corpus identity or row order does not match")
        if reference_queries.shape != queries.shape or reference_passages.shape != passages.shape:
            raise ValueError("reference embedding shapes do not match")
        result["drift"] = {
            **drift_metrics(queries, reference_queries, "query"),
            **drift_metrics(passages, reference_passages, "passage"),
            "retrieval_top_10_overlap_with_bf16": top_k_overlap(
                queries, passages, reference_queries, reference_passages
            ),
        }
    if args.embeddings_output:
        args.embeddings_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.embeddings_output,
            queries=queries,
            passages=passages,
            row_ids=row_ids,
            corpus_sha256=np.asarray(corpus_sha256),
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="zero means the complete corpus")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--embeddings-output", type=Path)
    parser.add_argument("--reference-embeddings", type=Path)
    parser.add_argument("--max-query-chars", type=int, default=1200)
    parser.add_argument("--max-passage-chars", type=int, default=4000)
    parser.add_argument("--query-tokens", type=int, default=512)
    parser.add_argument("--passage-tokens", type=int, default=2048)
    args = parser.parse_args()
    result = run(args)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
