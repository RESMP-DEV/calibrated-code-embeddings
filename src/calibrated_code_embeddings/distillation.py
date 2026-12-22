"""Generate and consume content-addressed Qwen logit-distillation targets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cuda_compat import require_pascal_cuda
from .train import balance_languages, load_rows, sha256_file

CODE_RETRIEVAL_TASK = (
    "Given a natural-language code search query, retrieve relevant source-code passages"
)
RERANKER_PREFIX = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
    'and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
RERANKER_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def query_instruction(query: str) -> str:
    return f"Instruct: {CODE_RETRIEVAL_TASK}\nQuery:{query}"


def reranker_instruction(query: str, passage: str) -> str:
    return f"<Instruct>: {CODE_RETRIEVAL_TASK}\n<Query>: {query}\n<Document>: {passage}"


def target_identity(configuration: dict[str, object]) -> str:
    encoded = json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def mine_candidates(
    query_vectors: np.ndarray,
    passage_vectors: np.ndarray,
    *,
    candidate_count: int,
    teacher_temperature: float,
    dense_logits: Path,
    chunk_size: int = 256,
    torch_module=None,
    device=None,
) -> np.ndarray:
    if query_vectors.shape != passage_vectors.shape:
        raise ValueError("query and passage embedding matrices must have matching shapes")
    if candidate_count < 2 or candidate_count > len(query_vectors):
        raise ValueError("candidate_count must be between 2 and the number of rows")
    logits = np.lib.format.open_memmap(
        dense_logits,
        mode="w+",
        dtype=np.float32,
        shape=(len(query_vectors), len(passage_vectors)),
    )
    candidates = np.empty((len(query_vectors), candidate_count), dtype=np.int32)
    passage_tensor = None
    if torch_module is not None:
        passage_tensor = torch_module.from_numpy(passage_vectors).to(device)
    for start in range(0, len(query_vectors), chunk_size):
        stop = min(start + chunk_size, len(query_vectors))
        if passage_tensor is None:
            scores = (query_vectors[start:stop] @ passage_vectors.T) / teacher_temperature
        else:
            query_tensor = torch_module.from_numpy(query_vectors[start:stop]).to(device)
            scores = (
                (query_tensor @ passage_tensor.T) / teacher_temperature
            ).float().cpu().numpy()
        logits[start:stop] = scores
        for offset, row_scores in enumerate(scores):
            row_index = start + offset
            mining_scores = row_scores.copy()
            mining_scores[row_index] = -np.inf
            negatives = np.argpartition(
                -mining_scores, kth=candidate_count - 2
            )[: candidate_count - 1]
            negatives = negatives[np.argsort(-mining_scores[negatives])]
            candidates[row_index, 0] = row_index
            candidates[row_index, 1:] = negatives
    logits.flush()
    return candidates


def hard_negative_batches(
    row_count: int,
    candidates: np.ndarray,
    batch_size: int,
    seed: int,
) -> list[list[int]]:
    if candidates.shape[0] != row_count:
        raise ValueError("candidate rows do not match the training rows")
    order = list(range(row_count))
    random.Random(seed).shuffle(order)
    unused = set(order)
    result: list[list[int]] = []
    for anchor in order:
        if anchor not in unused:
            continue
        batch: list[int] = []
        frontier = [anchor]
        while frontier and len(batch) < batch_size:
            current = frontier.pop(0)
            if current not in unused:
                continue
            unused.remove(current)
            batch.append(current)
            frontier.extend(int(index) for index in candidates[current, 1:] if index in unused)
        if len(batch) < batch_size:
            for index in order:
                if index in unused:
                    unused.remove(index)
                    batch.append(index)
                    if len(batch) == batch_size:
                        break
        if len(batch) == batch_size:
            result.append(batch)
    return result


@dataclass
class DistillationTargets:
    root: Path
    receipt: dict[str, object]
    row_ids: list[str]
    similarity_logits: np.ndarray
    reranker_candidates: np.ndarray
    reranker_logits: np.ndarray


def load_targets(root: Path, rows: list[dict[str, object]], corpus: Path) -> DistillationTargets:
    receipt = json.loads((root / "receipt.json").read_text())
    if receipt["corpus_sha256"] != sha256_file(corpus):
        raise ValueError("distillation target corpus hash does not match")
    row_ids = json.loads((root / "row_ids.json").read_text())
    expected_ids = [str(row["pair_id"]) for row in rows]
    if row_ids != expected_ids:
        raise ValueError("distillation target row order does not match training")
    files = receipt["files"]
    assert isinstance(files, dict)
    for name, expected_hash in files.items():
        if sha256_file(root / name) != expected_hash:
            raise ValueError(f"distillation target hash mismatch: {name}")
    return DistillationTargets(
        root=root,
        receipt=receipt,
        row_ids=row_ids,
        similarity_logits=np.load(root / "similarity_logits.npy", mmap_mode="r"),
        reranker_candidates=np.load(root / "reranker_candidates.npy", mmap_mode="r"),
        reranker_logits=np.load(root / "reranker_logits.npy", mmap_mode="r"),
    )


def _last_token_pool(hidden, attention_mask, torch):
    if bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item()):
        return hidden[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), sequence_lengths]


def _embed(model, tokenizer, texts, batch_size, max_length, device, torch) -> np.ndarray:
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            inputs = tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                hidden = model(**inputs).last_hidden_state
            pooled = _last_token_pool(hidden, inputs["attention_mask"], torch)
            vectors.append(torch.nn.functional.normalize(pooled.float(), dim=-1).cpu().numpy())
    return np.concatenate(vectors)


def _reranker_scores(
    model,
    tokenizer,
    queries: list[str],
    passages: list[str],
    candidates: np.ndarray,
    batch_size: int,
    max_length: int,
    device,
    torch,
) -> np.ndarray:
    false_id = tokenizer.convert_tokens_to_ids("no")
    true_id = tokenizer.convert_tokens_to_ids("yes")
    prefix_tokens = tokenizer.encode(RERANKER_PREFIX, add_special_tokens=False)
    suffix_tokens = tokenizer.encode(RERANKER_SUFFIX, add_special_tokens=False)
    output = np.empty(candidates.shape, dtype=np.float32)
    flat_output = output.reshape(-1)
    pair_count = candidates.size
    with torch.inference_mode():
        for start in range(0, pair_count, batch_size):
            stop = min(start + batch_size, pair_count)
            pairs = []
            for flat_index in range(start, stop):
                row, column = divmod(flat_index, candidates.shape[1])
                pairs.append(
                    reranker_instruction(
                        queries[row], passages[int(candidates[row, column])]
                    )
                )
            encoded = tokenizer(
                pairs,
                padding=False,
                truncation="longest_first",
                return_attention_mask=False,
                max_length=max_length - len(prefix_tokens) - len(suffix_tokens),
            )
            encoded["input_ids"] = [
                prefix_tokens + values + suffix_tokens for values in encoded["input_ids"]
            ]
            inputs = tokenizer.pad(encoded, padding=True, return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                final_logits = model(**inputs, logits_to_keep=1).logits[:, -1, :]
            score = final_logits[:, true_id] - final_logits[:, false_id]
            flat_output[start:stop] = score.float().cpu().numpy()
    return output


def generate(args: argparse.Namespace) -> Path:
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Qwen teacher target generation")
    cuda_environment = require_pascal_cuda(
        torch, workload="Qwen teacher target generation", require_bf16=True
    )
    source_rows = load_rows(args.train, args.train_limit or None)
    rows = balance_languages(source_rows, args.rows_per_language, args.seed)
    configuration = {
        "schema_version": 1,
        "corpus_sha256": sha256_file(args.train),
        "row_ids_sha256": hashlib.sha256(
            "\n".join(str(row["pair_id"]) for row in rows).encode()
        ).hexdigest(),
        "embedding_model": args.embedding_model,
        "embedding_revision": args.embedding_revision,
        "embedding_license": "Apache-2.0",
        "reranker_model": args.reranker_model,
        "reranker_revision": args.reranker_revision,
        "reranker_license": "Apache-2.0",
        "candidate_count": args.candidate_count,
        "teacher_temperature": args.teacher_temperature,
        "query_length": args.query_length,
        "passage_length": args.passage_length,
        "reranker_length": args.reranker_length,
        "rows_per_language": args.rows_per_language,
        "seed": args.seed,
    }
    identity = target_identity(configuration)
    output = args.output_root / identity
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    temporary = args.output_root / f".{identity}.tmp-{os.getpid()}"
    temporary.mkdir(parents=True)
    try:
        device = torch.device("cuda")
        embedding_source = snapshot_download(
            args.embedding_model, revision=args.embedding_revision
        )
        tokenizer = AutoTokenizer.from_pretrained(embedding_source, padding_side="left")
        model = AutoModel.from_pretrained(
            embedding_source,
            dtype=torch.bfloat16,
            attn_implementation=args.attention,
        ).eval().to(device)
        queries = [str(row["query"]) for row in rows]
        passages = [str(row["passage"]) for row in rows]
        query_vectors = _embed(
            model,
            tokenizer,
            [query_instruction(query) for query in queries],
            args.embedding_batch_size,
            args.query_length,
            device,
            torch,
        )
        passage_vectors = _embed(
            model,
            tokenizer,
            passages,
            args.embedding_batch_size,
            args.passage_length,
            device,
            torch,
        )
        embedding_dimensions = int(query_vectors.shape[1])
        np.save(temporary / "query_embeddings.npy", query_vectors)
        np.save(temporary / "passage_embeddings.npy", passage_vectors)
        del model, tokenizer
        torch.cuda.empty_cache()
        candidates = mine_candidates(
            query_vectors,
            passage_vectors,
            candidate_count=args.candidate_count,
            teacher_temperature=args.teacher_temperature,
            dense_logits=temporary / "similarity_logits.npy",
            chunk_size=args.logit_chunk_size,
            torch_module=torch,
            device=device,
        )
        np.save(temporary / "reranker_candidates.npy", candidates)
        del query_vectors, passage_vectors
        torch.cuda.empty_cache()

        reranker_source = snapshot_download(args.reranker_model, revision=args.reranker_revision)
        tokenizer = AutoTokenizer.from_pretrained(reranker_source, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(
            reranker_source,
            dtype=torch.bfloat16,
            attn_implementation=args.attention,
        ).eval().to(device)
        reranker_logits = _reranker_scores(
            model,
            tokenizer,
            queries,
            passages,
            candidates,
            args.reranker_batch_size,
            args.reranker_length,
            device,
            torch,
        )
        np.save(temporary / "reranker_logits.npy", reranker_logits)
        (temporary / "row_ids.json").write_text(
            json.dumps([str(row["pair_id"]) for row in rows], indent=2) + "\n"
        )
        file_names = (
            "passage_embeddings.npy",
            "query_embeddings.npy",
            "reranker_candidates.npy",
            "reranker_logits.npy",
            "row_ids.json",
            "similarity_logits.npy",
        )
        receipt = {
            **configuration,
            "identity": identity,
            "rows": len(rows),
            "source_rows": len(source_rows),
            "embedding_dimensions": embedding_dimensions,
            "files": {name: sha256_file(temporary / name) for name in file_names},
            "cuda": {
                "device": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "compatibility": cuda_environment,
            },
        }
        (temporary / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        os.replace(temporary, output)
        return output
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--embedding-model", default="Qwen/Qwen3-Embedding-8B")
    parser.add_argument(
        "--embedding-revision", default="1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"
    )
    parser.add_argument("--reranker-model", default="Qwen/Qwen3-Reranker-8B")
    parser.add_argument(
        "--reranker-revision", default="77d193c791ed757ca307ee72715aa132723da912"
    )
    parser.add_argument("--candidate-count", type=int, default=8)
    parser.add_argument("--teacher-temperature", type=float, default=0.05)
    parser.add_argument("--embedding-batch-size", type=int, default=16)
    parser.add_argument("--reranker-batch-size", type=int, default=4)
    parser.add_argument("--logit-chunk-size", type=int, default=256)
    parser.add_argument("--query-length", type=int, default=512)
    parser.add_argument("--passage-length", type=int, default=2048)
    parser.add_argument("--reranker-length", type=int, default=2048)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--rows-per-language", type=int, default=3000)
    parser.add_argument("--attention", default="sdpa")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    print(generate(args))


if __name__ == "__main__":
    main()
