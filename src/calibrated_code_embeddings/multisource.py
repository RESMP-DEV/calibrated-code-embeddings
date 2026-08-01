"""Build a balanced, deduplicated code-retrieval corpus from natural and local pairs."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from .corpus import Chunk, NgramDeduplicator, query_for, read_chunks, sha256_text, write_jsonl

CODESEARCHNET_REPO = "code-search-net/code_search_net"
CODESEARCHNET_REVISION = "bd0cf261e357a3eb5c8fba490d23ec1a1cd59555"
CODESEARCHNET_LANGUAGES = ("go", "java", "javascript", "php", "python", "ruby")
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "


@dataclass(frozen=True)
class Pair:
    pair_id: str
    source: str
    repository: str
    path: str
    language: str
    split: str
    query: str
    passage: str
    provenance: str


def normalize_query(value: str) -> str:
    lines = [line.strip(" \t/*#-") for line in value.replace("\r", "\n").split("\n")]
    text = " ".join(line for line in lines if line)
    return " ".join(text.split())


def codesearchnet_url(language: str, split: str) -> str:
    return (
        f"https://huggingface.co/datasets/{CODESEARCHNET_REPO}/resolve/"
        f"{CODESEARCHNET_REVISION}/{language}/{split}-00000-of-00001.parquet"
    )


def codesearchnet_pairs(
    language: str, split: str, limit: int, local_root: Path | None = None
) -> list[Pair]:
    import duckdb

    connection = duckdb.connect()
    connection.execute("SET enable_progress_bar=false")
    rows = connection.execute(
        """
        SELECT repository_name, func_path_in_repository, func_name,
               func_code_string, func_documentation_string, func_code_url
        FROM read_parquet(?)
        WHERE length(trim(func_documentation_string)) BETWEEN 16 AND 1200
          AND length(trim(func_code_string)) BETWEEN 80 AND 12000
        ORDER BY hash(func_code_url, func_documentation_string)
        LIMIT ?
        """,
        [
            str(local_root / language / f"{split}-00000-of-00001.parquet")
            if local_root
            else codesearchnet_url(language, split),
            limit,
        ],
    ).fetchall()
    pairs = []
    for repository, path, function, code, documentation, url in rows:
        query = normalize_query(documentation)
        if len(query) < 16:
            query = f"How is {function} implemented?"
        pair_id = sha256_text(f"codesearchnet\0{url}\0{query}\0{code}")[:24]
        pairs.append(
            Pair(
                pair_id=pair_id,
                source="codesearchnet",
                repository=repository,
                path=path,
                language=language,
                split=split,
                query=query,
                passage=code.strip(),
                provenance=url,
            )
        )
    return pairs


def local_pairs(source: Path, manifest_path: Path, per_repo_language: int) -> list[Pair]:
    manifest = json.loads(manifest_path.read_text())
    split_by_repo = {item["name"]: item["split"] for item in manifest["repositories"]}
    buckets: dict[tuple[str, str], list[Pair]] = defaultdict(list)
    for chunk in read_chunks(source, max_file_bytes=262_144):
        if chunk.repo not in split_by_repo:
            continue
        pair = Pair(
            pair_id=chunk.chunk_id,
            source="pinned_repository",
            repository=chunk.repo,
            path=chunk.path,
            language=chunk.language,
            split=split_by_repo[chunk.repo],
            query=query_for(chunk),
            passage=chunk.text,
            provenance=f"{chunk.repo}:{chunk.path}#L{chunk.start_line}-L{chunk.end_line}",
        )
        buckets[(chunk.repo, chunk.language)].append(pair)

    selected = []
    for pairs in buckets.values():
        selected.extend(
            sorted(pairs, key=lambda pair: sha256_text(f"local-sample-v1\0{pair.pair_id}"))[
                :per_repo_language
            ]
        )
    return selected


def as_chunk(pair: Pair) -> Chunk:
    return Chunk(
        chunk_id=pair.pair_id,
        repo=pair.repository,
        path=pair.path,
        language=pair.language,
        start_line=0,
        end_line=0,
        text=pair.passage,
        content_sha256=sha256_text(pair.passage),
    )


def deduplicate(pairs: list[Pair], threshold: float) -> tuple[list[Pair], list[dict[str, object]]]:
    deduper = NgramDeduplicator(threshold)
    unique = []
    duplicates = []
    split_priority = {"test": 0, "validation": 1, "train": 2}
    for pair in sorted(pairs, key=lambda item: (split_priority[item.split], item.pair_id)):
        decision = deduper.add(as_chunk(pair))
        if decision.duplicate:
            duplicates.append(
                {
                    "pair_id": pair.pair_id,
                    "canonical_id": decision.canonical_id,
                    "kind": decision.kind,
                    "similarity": round(decision.similarity, 6),
                    "split": pair.split,
                    "language": pair.language,
                    "repository": pair.repository,
                }
            )
        else:
            unique.append(pair)
    return unique, duplicates


def balanced(pairs: list[Pair], limits: dict[str, int]) -> list[Pair]:
    buckets: dict[tuple[str, str], list[Pair]] = defaultdict(list)
    for pair in pairs:
        buckets[(pair.split, pair.language)].append(pair)
    output = []
    for (split, _language), values in buckets.items():
        output.extend(
            sorted(values, key=lambda pair: sha256_text(f"balance-v1\0{pair.pair_id}"))[
                : limits[split]
            ]
        )
    return sorted(output, key=lambda pair: (pair.split, pair.language, pair.pair_id))


def language_round_robin(pairs: list[Pair], limit: int) -> list[Pair]:
    buckets: dict[str, list[Pair]] = defaultdict(list)
    for pair in pairs:
        buckets[pair.language].append(pair)
    ordered = {
        language: sorted(values, key=lambda pair: sha256_text(f"calibration-v2\0{pair.pair_id}"))
        for language, values in sorted(buckets.items())
    }
    selected = []
    index = 0
    while len(selected) < limit:
        added = False
        for values in ordered.values():
            if index < len(values):
                selected.append(values[index])
                added = True
                if len(selected) == limit:
                    break
        if not added:
            break
        index += 1
    return selected


def row(pair: Pair) -> dict[str, object]:
    return {
        **asdict(pair),
        "query_input": QUERY_PREFIX + pair.query,
        "passage_input": PASSAGE_PREFIX + pair.passage,
        "passage_sha256": sha256_text(pair.passage),
    }


def build(args: argparse.Namespace) -> dict[str, object]:
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    pairs = local_pairs(args.local_source.resolve(), args.repo_manifest, args.per_repo_language)
    requested = {
        "train": args.train_per_language,
        "validation": args.validation_per_language,
        "test": args.test_per_language,
    }
    for language in CODESEARCHNET_LANGUAGES:
        for split, limit in requested.items():
            pairs.extend(codesearchnet_pairs(language, split, limit * 2, args.codesearchnet_root))

    unique, duplicates = deduplicate(pairs, args.near_duplicate_threshold)
    selected = balanced(unique, requested)
    by_split: dict[str, list[Pair]] = defaultdict(list)
    for pair in selected:
        by_split[pair.split].append(pair)

    artifacts = {}
    for split in ("train", "validation", "test"):
        count, digest = write_jsonl(output / f"{split}.jsonl", map(row, by_split[split]))
        artifacts[f"{split}.jsonl"] = {"rows": count, "sha256": digest}
    calibration = language_round_robin(by_split["train"], args.calibration_rows)
    count, digest = write_jsonl(output / "calibration.jsonl", map(row, calibration))
    artifacts["calibration.jsonl"] = {"rows": count, "sha256": digest}
    count, digest = write_jsonl(output / "duplicates.jsonl", duplicates)
    artifacts["duplicates.jsonl"] = {"rows": count, "sha256": digest}

    counts = Counter((pair.split, pair.language, pair.source) for pair in selected)
    receipt = {
        "schema_version": 1,
        "codesearchnet": {
            "repository": CODESEARCHNET_REPO,
            "revision": CODESEARCHNET_REVISION,
            "languages": CODESEARCHNET_LANGUAGES,
            "local_root": (
                str(args.codesearchnet_root.resolve()) if args.codesearchnet_root else None
            ),
        },
        "local_source": str(args.local_source.resolve()),
        "repo_manifest": str(args.repo_manifest.resolve()),
        "configuration": {
            **requested,
            "per_repo_language": args.per_repo_language,
            "calibration_rows": args.calibration_rows,
            "near_duplicate_threshold": args.near_duplicate_threshold,
            "ngram_size": 8,
            "evaluation_precedence_during_dedup": ["test", "validation", "train"],
            "calibration_sampling": "deterministic_language_round_robin_v2",
        },
        "input_pairs": len(pairs),
        "unique_pairs": len(unique),
        "selected_pairs": len(selected),
        "counts": {
            f"{split}/{language}/{source}": count
            for (split, language, source), count in sorted(counts.items())
        },
        "artifacts": artifacts,
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-source", type=Path, required=True)
    parser.add_argument("--repo-manifest", type=Path, default=Path("sources/repos.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--codesearchnet-root", type=Path)
    parser.add_argument("--train-per-language", type=int, default=6000)
    parser.add_argument("--validation-per-language", type=int, default=750)
    parser.add_argument("--test-per-language", type=int, default=750)
    parser.add_argument("--per-repo-language", type=int, default=3000)
    parser.add_argument("--calibration-rows", type=int, default=4096)
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.82)
    args = parser.parse_args()
    print(json.dumps(build(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
