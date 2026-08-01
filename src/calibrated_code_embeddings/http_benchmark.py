"""Benchmark an OpenAI-compatible embedding endpoint on the frozen retrieval corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

from .benchmark import load_rows, metrics


def request_embeddings(
    url: str,
    model: str,
    texts: list[str],
    *,
    input_type: str | None,
) -> np.ndarray:
    payload: dict[str, object] = {"model": model, "input": texts, "encoding_format": "float"}
    if input_type:
        payload["input_type"] = input_type
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    error = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                body = json.load(response)
            break
        except OSError as caught:
            error = caught
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    else:  # pragma: no cover
        raise RuntimeError("embedding request failed") from error
    ordered = sorted(body["data"], key=lambda item: item["index"])
    return np.asarray([item["embedding"] for item in ordered], dtype=np.float32)


def checkpoint_key(args: argparse.Namespace) -> str:
    configuration = {
        "schema_version": 1,
        "url": args.url,
        "model": args.model,
        "corpus_sha256": hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
        "limit": args.limit,
        "batch_size": args.batch_size,
        "query_prefix": args.query_prefix,
        "passage_prefix": args.passage_prefix,
        "send_input_type": args.send_input_type,
        "max_query_chars": args.max_query_chars,
        "max_passage_chars": args.max_passage_chars,
    }
    payload = json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def encode(args, texts: list[str], kind: str) -> tuple[np.ndarray, float, int]:
    prefix = args.query_prefix if kind == "query" else args.passage_prefix
    input_type = kind if args.send_input_type else None
    checkpoint = args.output.with_suffix(args.output.suffix + ".parts") / checkpoint_key(args)
    checkpoint.mkdir(parents=True, exist_ok=True)
    vectors = []
    request_seconds = 0.0
    reused_batches = 0
    for start in range(0, len(texts), args.batch_size):
        part = checkpoint / f"{kind}-{start:08d}.npy"
        timing = part.with_suffix(".json")
        if part.exists() and timing.exists():
            batch = np.load(part)
            request_seconds += float(json.loads(timing.read_text())["request_seconds"])
            reused_batches += 1
        else:
            started = time.perf_counter()
            batch = request_embeddings(
                args.url,
                args.model,
                [prefix + text for text in texts[start : start + args.batch_size]],
                input_type=input_type,
            )
            elapsed = time.perf_counter() - started
            np.save(part, batch)
            timing.write_text(json.dumps({"request_seconds": elapsed}) + "\n")
            request_seconds += elapsed
        expected = min(args.batch_size, len(texts) - start)
        if batch.ndim != 2 or batch.shape[0] != expected:
            raise ValueError(f"invalid checkpoint batch in {part}: {batch.shape}")
        vectors.append(batch)
    output = np.concatenate(vectors)
    norms = np.linalg.norm(output, axis=1, keepdims=True)
    return output / np.maximum(norms, 1e-12), request_seconds, reused_batches


def run(args: argparse.Namespace) -> dict[str, object]:
    rows = load_rows(args.corpus, args.limit)
    languages = np.asarray([str(row["language"]) for row in rows])
    queries, query_seconds, query_reused = encode(
        args,
        [str(row["query"])[: args.max_query_chars] for row in rows],
        "query",
    )
    passages, passage_seconds, passage_reused = encode(
        args,
        [str(row.get("passage", row.get("text", "")))[: args.max_passage_chars] for row in rows],
        "passage",
    )
    slices = {"all": metrics(queries @ passages.T)}
    counts = Counter(languages.tolist())
    for language in sorted(counts):
        indices = np.flatnonzero(languages == language)
        slices[language] = {
            "samples": int(indices.size),
            **metrics(queries[indices] @ passages[indices].T),
        }
    return {
        "schema_version": 1,
        "endpoint": args.url,
        "model": args.model,
        "dimensions": int(queries.shape[1]),
        "corpus_sha256": hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
        "samples": len(rows),
        "input_limits": {
            "max_query_chars": args.max_query_chars,
            "max_passage_chars": args.max_passage_chars,
        },
        "language_counts": dict(sorted(counts.items())),
        "query_prefix": args.query_prefix,
        "passage_prefix": args.passage_prefix,
        "send_input_type": args.send_input_type,
        "checkpoint_key": checkpoint_key(args),
        "checkpoint_batches_reused": {
            "query": query_reused,
            "passage": passage_reused,
        },
        "query_seconds": query_seconds,
        "passage_seconds": passage_seconds,
        "queries_per_second": len(rows) / query_seconds,
        "passages_per_second": len(rows) / passage_seconds,
        "slices": slices,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:1234/v1/embeddings")
    parser.add_argument("--model", required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--query-prefix", default="")
    parser.add_argument("--passage-prefix", default="")
    parser.add_argument("--send-input-type", action="store_true")
    parser.add_argument("--max-query-chars", type=int, default=1200)
    parser.add_argument("--max-passage-chars", type=int, default=4000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
