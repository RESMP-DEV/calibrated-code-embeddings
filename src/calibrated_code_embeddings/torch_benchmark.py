"""Run the held-out BF16 benchmark with the PyTorch CUDA reference backend."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .benchmark import load_rows
from .benchmark_suite import artifact_bytes, retrieval_metrics
from .cuda_compat import require_pascal_cuda
from .train import encode


def run(args: argparse.Namespace) -> dict[str, object]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    cuda_environment = require_pascal_cuda(
        torch, workload="PyTorch BF16 benchmark", require_bf16=True
    )
    rows = load_rows(args.corpus, args.limit)
    languages = np.asarray([str(row["language"]) for row in rows])
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        args.model,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation=args.attention_implementation,
    ).cuda()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    query_vectors = encode(
        model,
        tokenizer,
        [str(row["query"])[: args.max_query_chars] for row in rows],
        "query: ",
        args.query_tokens,
        args.query_batch_size,
        torch.device("cuda"),
        torch,
    )
    query_seconds = time.perf_counter() - started
    started = time.perf_counter()
    passage_vectors = encode(
        model,
        tokenizer,
        [str(row.get("passage", row.get("text", "")))[: args.max_passage_chars] for row in rows],
        "passage: ",
        args.passage_tokens,
        args.passage_batch_size,
        torch.device("cuda"),
        torch,
    )
    passage_seconds = time.perf_counter() - started
    queries = query_vectors.numpy()
    passages = passage_vectors.numpy()
    indices = np.arange(len(rows))
    slices = {"all": retrieval_metrics(queries, passages, indices)}
    counts = Counter(languages.tolist())
    for language in sorted(counts):
        language_indices = np.flatnonzero(languages == language)
        slices[language] = {
            "samples": int(language_indices.size),
            **retrieval_metrics(queries, passages, language_indices),
        }
    return {
        "schema_version": 1,
        "backend": "pytorch_cuda_bf16",
        "model_path": str(args.model),
        "artifact_bytes": artifact_bytes(args.model),
        "corpus": str(args.corpus),
        "corpus_sha256": hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
        "samples": len(rows),
        "input_limits": {
            "max_query_chars": args.max_query_chars,
            "max_passage_chars": args.max_passage_chars,
            "query_tokens": args.query_tokens,
            "passage_tokens": args.passage_tokens,
        },
        "batch_sizes": {
            "query": args.query_batch_size,
            "passage": args.passage_batch_size,
        },
        "attention_implementation": args.attention_implementation,
        "cuda": {
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "peak_memory_bytes": torch.cuda.max_memory_allocated(),
            "compatibility": cuda_environment,
        },
        "language_counts": dict(sorted(counts.items())),
        "query_seconds": query_seconds,
        "passage_seconds": passage_seconds,
        "queries_per_second": len(rows) / query_seconds,
        "passages_per_second": len(rows) / passage_seconds,
        "slices": slices,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-query-chars", type=int, default=1200)
    parser.add_argument("--max-passage-chars", type=int, default=4000)
    parser.add_argument("--query-tokens", type=int, default=512)
    parser.add_argument("--passage-tokens", type=int, default=2048)
    parser.add_argument("--query-batch-size", type=int, default=64)
    parser.add_argument("--passage-batch-size", type=int, default=8)
    parser.add_argument(
        "--attention-implementation", choices=("eager", "sdpa"), default="sdpa"
    )
    args = parser.parse_args()
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
