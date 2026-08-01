"""Contrastively fine-tune an LFM2.5 bidirectional encoder for code retrieval."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

from .cuda_compat import require_pascal_cuda

QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def load_rows(path: Path, limit: int | None = None) -> list[dict[str, object]]:
    rows = []
    with path.open() as source:
        for line in source:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def balance_languages(
    rows: list[dict[str, object]], rows_per_language: int, seed: int
) -> list[dict[str, object]]:
    if rows_per_language <= 0:
        return rows
    buckets: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        buckets[str(row["language"])].append(row)
    selected = []
    for _language, values in sorted(buckets.items()):
        selected.extend(
            sorted(
                values,
                key=lambda row: hashlib.sha256(
                    f"language-balance-v1\0{seed}\0{row['pair_id']}".encode()
                ).digest(),
            )[:rows_per_language]
        )
    return selected


def mean_pool(hidden, attention_mask, torch):
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    return torch.nn.functional.normalize(pooled.float(), dim=-1)


def tokenize(texts, tokenizer, max_length, device):
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return {key: value.to(device) for key, value in encoded.items()}


def encode(model, tokenizer, texts, prefix, max_length, batch_size, device, torch):
    vectors = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = tokenize(
                [prefix + text for text in texts[start : start + batch_size]],
                tokenizer,
                max_length,
                device,
            )
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                hidden = model(**batch).last_hidden_state
            vectors.append(mean_pool(hidden, batch["attention_mask"], torch).cpu())
    return torch.cat(vectors)


def retrieval_metrics(model, tokenizer, rows, args, device, torch):
    queries = [str(item["query"]) for item in rows]
    passages = [str(item["passage"]) for item in rows]
    query_vectors = encode(
        model,
        tokenizer,
        queries,
        QUERY_PREFIX,
        args.query_length,
        args.eval_batch_size,
        device,
        torch,
    )
    passage_vectors = encode(
        model,
        tokenizer,
        passages,
        PASSAGE_PREFIX,
        args.passage_length,
        args.eval_batch_size,
        device,
        torch,
    )
    ranks = []
    chunk = 256
    for start in range(0, len(rows), chunk):
        scores = query_vectors[start : start + chunk] @ passage_vectors.T
        positives = scores[
            torch.arange(scores.shape[0]), torch.arange(start, start + scores.shape[0])
        ]
        ranks.extend((scores > positives[:, None]).sum(dim=1).add(1).tolist())
    return {
        "pairs": len(rows),
        "mrr": sum(1.0 / rank for rank in ranks) / len(ranks),
        "recall_at_1": sum(rank <= 1 for rank in ranks) / len(ranks),
        "recall_at_5": sum(rank <= 5 for rank in ranks) / len(ranks),
        "recall_at_10": sum(rank <= 10 for rank in ranks) / len(ranks),
    }


def batches(rows, batch_size, seed):
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        if len(indices) == batch_size:
            yield [rows[index] for index in indices]


def symmetric_logit_kl(student_logits, teacher_logits, temperature, torch, F):
    teacher_probabilities = F.softmax(teacher_logits / temperature, dim=-1)
    query_to_passage = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=-1),
        teacher_probabilities,
        reduction="batchmean",
    )
    passage_to_query = F.kl_div(
        F.log_softmax(student_logits.T / temperature, dim=-1),
        F.softmax(teacher_logits.T / temperature, dim=-1),
        reduction="batchmean",
    )
    return (query_to_passage + passage_to_query) * (temperature**2) / 2


def masked_reranker_kl(student_logits, teacher_logits, temperature, torch, F):
    losses = []
    for row in range(student_logits.shape[0]):
        mask = torch.isfinite(teacher_logits[row])
        if int(mask.sum().item()) < 2:
            continue
        losses.append(
            F.kl_div(
                F.log_softmax(student_logits[row, mask] / temperature, dim=-1),
                F.softmax(teacher_logits[row, mask] / temperature, dim=-1),
                reduction="sum",
            )
            * (temperature**2)
        )
    if not losses:
        return student_logits.new_zeros(())
    return torch.stack(losses).mean()


def save_artifact(model, tokenizer, output: Path, source: Path, receipt: dict[str, object]) -> None:
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    temporary.mkdir(parents=True)
    try:
        model.save_pretrained(temporary, safe_serialization=True)
        tokenizer.save_pretrained(temporary)
        training_method = (
            "with supervised contrastive training plus Qwen similarity- and reranker-logit "
            "distillation"
            if receipt["algorithm"] == "qwen_similarity_and_reranker_logit_distillation"
            else "with supervised contrastive training"
        )
        (temporary / "MODIFICATIONS.md").write_text(
            "# Modifications by RESMP.DEV\n\n"
            "This is a derivative of the identified LiquidAI LFM2.5 Encoder checkpoint, "
            "not an official LiquidAI release. RESMP.DEV removed the masked-language-model "
            f"head and fine-tuned the complete encoder body for code retrieval {training_method} "
            "using the procedure and corpus hashes in `training_report.json`. The resulting "
            "weights are stored in BF16.\n"
        )
        for name in (
            "modeling_lfm2_bidirectional.py",
            "LICENSE",
            "LICENSE.md",
            "NOTICE",
            "NOTICE.txt",
        ):
            if (source / name).exists():
                shutil.copy2(source / name, temporary / name)
        hidden_size = int(model.config.hidden_size)
        (temporary / "embedding_config.json").write_text(
            json.dumps(
                {
                    "pooling": "attention_mask_mean",
                    "normalize": True,
                    "dimensions": hidden_size,
                    "query_prefix": QUERY_PREFIX,
                    "passage_prefix": PASSAGE_PREFIX,
                },
                indent=2,
            )
            + "\n"
        )
        (temporary / "1_Pooling").mkdir()
        (temporary / "1_Pooling" / "config.json").write_text(
            json.dumps(
                {
                    "word_embedding_dimension": hidden_size,
                    "pooling_mode_cls_token": False,
                    "pooling_mode_mean_tokens": True,
                    "pooling_mode_max_tokens": False,
                    "pooling_mode_mean_sqrt_len_tokens": False,
                    "pooling_mode_weightedmean_tokens": False,
                    "pooling_mode_lasttoken": False,
                    "include_prompt": True,
                },
                indent=2,
            )
            + "\n"
        )
        (temporary / "modules.json").write_text(
            json.dumps(
                [
                    {
                        "idx": 0,
                        "name": "0",
                        "path": "",
                        "type": "sentence_transformers.models.Transformer",
                    },
                    {
                        "idx": 1,
                        "name": "1",
                        "path": "1_Pooling",
                        "type": "sentence_transformers.models.Pooling",
                    },
                ],
                indent=2,
            )
            + "\n"
        )
        (temporary / "training_report.json").write_text(json.dumps(receipt, indent=2) + "\n")
        os.replace(temporary, output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--query-length", type=int, default=96)
    parser.add_argument("--passage-length", type=int, default=384)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--distillation-targets", type=Path)
    parser.add_argument("--distillation-temperature", type=float, default=1.0)
    parser.add_argument("--infonce-weight", type=float, default=1.0)
    parser.add_argument("--similarity-kl-weight", type=float, default=1.0)
    parser.add_argument("--reranker-kl-weight", type=float, default=0.5)
    parser.add_argument("--validation-limit", type=int, default=3000)
    parser.add_argument("--train-limit", type=int, default=0, help="zero means all rows")
    parser.add_argument(
        "--rows-per-language",
        type=int,
        default=3000,
        help="deterministic cap per language; zero disables balancing",
    )
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")

    import numpy as np
    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForMaskedLM, AutoTokenizer, get_cosine_schedule_with_warmup

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training")
    cuda_environment = require_pascal_cuda(
        torch, workload="encoder training", require_bf16=True
    )
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    requested_model = Path(args.model).expanduser()
    source = (
        requested_model.resolve()
        if requested_model.exists()
        else Path(snapshot_download(args.model, revision=args.revision))
    )
    tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=True)
    masked_lm = AutoModelForMaskedLM.from_pretrained(
        source,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    model = masked_lm.lfm2
    del masked_lm
    model.config.architectures = ["Lfm2BidirectionalModel"]
    with contextlib.suppress(AttributeError, ValueError):
        model.gradient_checkpointing_enable()
    model.train()

    source_train_rows = load_rows(args.train, args.train_limit or None)
    train_rows = balance_languages(source_train_rows, args.rows_per_language, args.seed)
    targets = None
    target_row_positions = None
    if args.distillation_targets:
        from .distillation import load_targets

        targets = load_targets(args.distillation_targets, train_rows, args.train)
        target_row_positions = {pair_id: index for index, pair_id in enumerate(targets.row_ids)}
    validation_rows = load_rows(args.validation, args.validation_limit)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    batches_per_epoch = len(train_rows) // args.batch_size
    update_steps = math.ceil(batches_per_epoch / args.gradient_accumulation) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(update_steps * args.warmup_ratio)),
        num_training_steps=update_steps,
    )
    initial_metrics = retrieval_metrics(model, tokenizer, validation_rows, args, device, torch)
    history = []
    best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    best_mrr = float(initial_metrics["mrr"])
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    update = 0
    for epoch in range(args.epochs):
        running_loss = 0.0
        running_infonce_loss = 0.0
        running_similarity_kl = 0.0
        running_reranker_kl = 0.0
        micro_steps = 0
        model.train()
        if targets is None:
            epoch_batches = list(batches(train_rows, args.batch_size, args.seed + epoch))
        else:
            from .distillation import hard_negative_batches

            epoch_batches = [
                [train_rows[index] for index in indices]
                for indices in hard_negative_batches(
                    len(train_rows),
                    targets.reranker_candidates,
                    args.batch_size,
                    args.seed + epoch,
                )
            ]
        for batch_index, batch_rows in enumerate(epoch_batches, start=1):
            query_batch = tokenize(
                [QUERY_PREFIX + str(item["query"]) for item in batch_rows],
                tokenizer,
                args.query_length,
                device,
            )
            passage_batch = tokenize(
                [PASSAGE_PREFIX + str(item["passage"]) for item in batch_rows],
                tokenizer,
                args.passage_length,
                device,
            )
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                query_hidden = model(**query_batch).last_hidden_state
                passage_hidden = model(**passage_batch).last_hidden_state
                query_vectors = mean_pool(query_hidden, query_batch["attention_mask"], torch)
                passage_vectors = mean_pool(passage_hidden, passage_batch["attention_mask"], torch)
                logits = query_vectors @ passage_vectors.T / args.temperature
                labels = torch.arange(logits.shape[0], device=device)
                infonce_loss = (
                    F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
                ) / 2
                loss = infonce_loss * args.infonce_weight
                similarity_kl = logits.new_zeros(())
                reranker_kl = logits.new_zeros(())
                if targets is not None:
                    assert target_row_positions is not None
                    target_indices = np.asarray(
                        [target_row_positions[str(item["pair_id"])] for item in batch_rows]
                    )
                    teacher_similarity = torch.from_numpy(
                        np.asarray(
                            targets.similarity_logits[np.ix_(target_indices, target_indices)]
                        ).copy()
                    ).to(device)
                    similarity_kl = symmetric_logit_kl(
                        logits,
                        teacher_similarity,
                        args.distillation_temperature,
                        torch,
                        F,
                    )
                    local_positions = {
                        int(global_index): local_index
                        for local_index, global_index in enumerate(target_indices)
                    }
                    teacher_reranker = torch.full_like(logits, float("nan"))
                    for local_row, global_row in enumerate(target_indices):
                        for candidate, score in zip(
                            targets.reranker_candidates[int(global_row)],
                            targets.reranker_logits[int(global_row)],
                            strict=True,
                        ):
                            local_column = local_positions.get(int(candidate))
                            if local_column is not None:
                                teacher_reranker[local_row, local_column] = float(score)
                    reranker_kl = masked_reranker_kl(
                        logits,
                        teacher_reranker,
                        args.distillation_temperature,
                        torch,
                        F,
                    )
                    loss = (
                        loss
                        + similarity_kl * args.similarity_kl_weight
                        + reranker_kl * args.reranker_kl_weight
                    )
                loss = loss / args.gradient_accumulation
            loss.backward()
            running_loss += loss.item() * args.gradient_accumulation
            running_infonce_loss += infonce_loss.item()
            running_similarity_kl += similarity_kl.item()
            running_reranker_kl += reranker_kl.item()
            micro_steps += 1
            if batch_index % args.gradient_accumulation == 0 or batch_index == batches_per_epoch:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                update += 1
                if update % 50 == 0:
                    print(
                        json.dumps(
                            {
                                "epoch": epoch + 1,
                                "update": update,
                                "loss": running_loss / micro_steps,
                                "infonce_loss": running_infonce_loss / micro_steps,
                                "similarity_kl": running_similarity_kl / micro_steps,
                                "reranker_kl": running_reranker_kl / micro_steps,
                                "learning_rate": scheduler.get_last_lr()[0],
                            }
                        ),
                        flush=True,
                    )
        metrics = retrieval_metrics(model, tokenizer, validation_rows, args, device, torch)
        metrics.update({"epoch": epoch + 1, "train_loss": running_loss / micro_steps})
        if targets is not None:
            metrics["train_infonce_loss"] = running_infonce_loss / micro_steps
            metrics["train_similarity_kl"] = running_similarity_kl / micro_steps
            metrics["train_reranker_kl"] = running_reranker_kl / micro_steps
        history.append(metrics)
        print(json.dumps(metrics), flush=True)
        if metrics["mrr"] > best_mrr:
            best_mrr = metrics["mrr"]
            best_state = {
                name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            }

    model.load_state_dict(best_state)
    receipt = {
        "schema_version": 1,
        "algorithm": (
            "qwen_similarity_and_reranker_logit_distillation"
            if targets is not None
            else "symmetric_in_batch_infonce"
        ),
        "source_model": args.model,
        "source_revision": args.revision,
        "train_sha256": sha256_file(args.train),
        "validation_sha256": sha256_file(args.validation),
        "train_rows": len(train_rows),
        "source_train_rows": len(source_train_rows),
        "training_language_counts": dict(
            sorted(Counter(str(row["language"]) for row in train_rows).items())
        ),
        "validation_rows": len(validation_rows),
        "distillation": (
            {
                "target_identity": targets.receipt["identity"],
                "target_receipt_sha256": sha256_file(targets.root / "receipt.json"),
                "embedding_model": targets.receipt["embedding_model"],
                "embedding_revision": targets.receipt["embedding_revision"],
                "reranker_model": targets.receipt["reranker_model"],
                "reranker_revision": targets.receipt["reranker_revision"],
            }
            if targets is not None
            else None
        ),
        "configuration": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "initial_validation": initial_metrics,
        "history": history,
        "best_validation_mrr": best_mrr,
        "elapsed_seconds": time.perf_counter() - started,
        "cuda": {
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "peak_memory_bytes": torch.cuda.max_memory_allocated(),
            "compatibility": cuda_environment,
        },
    }
    save_artifact(model, tokenizer, args.output, source, receipt)
    print(json.dumps(receipt, indent=2, default=str))


if __name__ == "__main__":
    main()
