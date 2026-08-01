"""Build a deterministic, deduplicated code calibration and retrieval corpus."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
import re
import subprocess
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

QUERY_PREFIX = "Find the most relevant code snippet given the following query:\n"
PASSAGE_PREFIX = "Candidate code snippet:\n"

LANGUAGES = {
    ".c": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cu": "cuda",
    ".cuh": "cuda",
    ".go": "go",
    ".h": "c",
    ".hpp": "cpp",
    ".java": "java",
    ".js": "javascript",
    ".jsx": "javascript",
    ".metal": "metal",
    ".php": "php",
    ".py": "python",
    ".rb": "ruby",
    ".rs": "rust",
    ".sh": "shell",
    ".swift": "swift",
    ".toml": "toml",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".zig": "zig",
}

EXCLUDED_DIRS = {
    ".cache",
    ".git",
    ".gradle",
    ".mypy_cache",
    ".next",
    ".pytest_cache",
    ".ruff_cache",
    ".sindexer",
    ".tox",
    ".venv",
    "__pycache__",
    "artifacts",
    "build",
    "coverage",
    "data",
    "dist",
    "generated",
    "node_modules",
    "site-packages",
    "target",
    "vendor",
    "venv",
}

EXCLUDED_NAMES = {
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
}

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+|[^\s]", re.UNICODE)
SYMBOL_RE = re.compile(
    r"(?:\b(?:async\s+)?(?:def|fn|function|class|struct|enum|trait|interface)\s+)"
    r"([A-Za-z_][A-Za-z_0-9]*)"
)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    repo: str
    path: str
    language: str
    start_line: int
    end_line: int
    text: str
    content_sha256: str


@dataclass(frozen=True)
class DedupDecision:
    duplicate: bool
    canonical_id: str
    similarity: float
    kind: str


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize_code(text: str) -> str:
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def normalized_for_dedup(text: str) -> str:
    return " ".join(TOKEN_RE.findall(text.lower()))


def token_ngrams(text: str, n: int = 8) -> set[int]:
    tokens = TOKEN_RE.findall(text.lower())
    if not tokens:
        return set()
    if len(tokens) < n:
        return {int.from_bytes(hashlib.blake2b(" ".join(tokens).encode(), digest_size=8).digest())}
    return {
        int.from_bytes(
            hashlib.blake2b(" ".join(tokens[index : index + n]).encode(), digest_size=8).digest()
        )
        for index in range(len(tokens) - n + 1)
    }


def jaccard(left: set[int], right: set[int]) -> float:
    if not left and not right:
        return 1.0
    union = len(left | right)
    return len(left & right) / union if union else 0.0


def blocking_keys(ngrams: set[int], count: int = 12) -> tuple[int, ...]:
    """Bottom-k N-gram fingerprints used only to find exact-Jaccard candidates."""
    return tuple(heapq.nsmallest(count, ngrams))


class NgramDeduplicator:
    """Exact-hash and near-duplicate detector with bounded N-gram candidate lookup."""

    def __init__(self, threshold: float = 0.82) -> None:
        self.threshold = threshold
        self.by_exact: dict[str, str] = {}
        self.ngrams_by_id: dict[str, set[int]] = {}
        self.block_index: dict[int, set[str]] = defaultdict(set)

    def add(self, chunk: Chunk) -> DedupDecision:
        exact_key = sha256_text(normalized_for_dedup(chunk.text))
        if canonical := self.by_exact.get(exact_key):
            return DedupDecision(True, canonical, 1.0, "exact")

        shingles = token_ngrams(chunk.text)
        candidates: set[str] = set()
        for key in blocking_keys(shingles):
            candidates.update(self.block_index[key])

        best_id = ""
        best_score = 0.0
        for candidate_id in sorted(candidates):
            score = jaccard(shingles, self.ngrams_by_id[candidate_id])
            if score > best_score:
                best_id, best_score = candidate_id, score
        if best_score >= self.threshold:
            return DedupDecision(True, best_id, best_score, "near")

        self.by_exact[exact_key] = chunk.chunk_id
        self.ngrams_by_id[chunk.chunk_id] = shingles
        for key in blocking_keys(shingles):
            self.block_index[key].add(chunk.chunk_id)
        return DedupDecision(False, chunk.chunk_id, best_score, "unique")


def is_source_file(path: Path) -> bool:
    return path.suffix.lower() in LANGUAGES and path.name not in EXCLUDED_NAMES


def iter_source_files(root: Path, own_output: Path | None = None) -> Iterator[tuple[str, Path]]:
    for repo_root in sorted(path for path in root.iterdir() if path.is_dir()):
        if repo_root.name == "jina-code-mlx":
            continue
        for current, dirs, files in os.walk(repo_root):
            current_path = Path(current)
            dirs[:] = sorted(
                directory
                for directory in dirs
                if directory not in EXCLUDED_DIRS
                and not directory.startswith(".")
                and (own_output is None or (current_path / directory) != own_output)
            )
            for name in sorted(files):
                path = current_path / name
                if is_source_file(path):
                    yield repo_root.name, path


def chunk_text(
    text: str,
    *,
    target_chars: int = 1400,
    min_chars: int = 240,
    max_chars: int = 2400,
) -> Iterator[tuple[int, int, str]]:
    """Chunk at blank-line boundaries, with hard line-window fallback."""
    lines = text.splitlines()
    start = 0
    buffer: list[str] = []
    buffer_chars = 0

    def emit(end: int) -> tuple[int, int, str] | None:
        normalized = normalize_code("\n".join(buffer))
        if len(normalized) < min_chars:
            return None
        return start + 1, end, normalized

    for index, line in enumerate(lines):
        line_size = len(line) + 1
        should_break = buffer and (
            buffer_chars + line_size > max_chars
            or (buffer_chars >= target_chars and not line.strip())
        )
        if should_break:
            result = emit(index)
            if result:
                yield result
            buffer = []
            buffer_chars = 0
            start = index
        buffer.append(line)
        buffer_chars += line_size
    if buffer:
        result = emit(len(lines))
        if result:
            yield result


def read_chunks(source: Path, max_file_bytes: int) -> Iterator[Chunk]:
    for repo, path in iter_source_files(source):
        try:
            if path.stat().st_size > max_file_bytes:
                continue
            raw = path.read_bytes()
            if b"\x00" in raw:
                continue
            text = raw.decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        relative = path.relative_to(source / repo).as_posix()
        language = LANGUAGES[path.suffix.lower()]
        for start_line, end_line, content in chunk_text(text):
            identity = f"{repo}\0{relative}\0{start_line}\0{end_line}\0{content}"
            yield Chunk(
                chunk_id=sha256_text(identity)[:24],
                repo=repo,
                path=relative,
                language=language,
                start_line=start_line,
                end_line=end_line,
                text=content,
                content_sha256=sha256_text(content),
            )


def balanced_sample(chunks: Iterable[Chunk], per_repo_language: int) -> list[Chunk]:
    """Keep the lowest deterministic hash ranks in every repo/language stratum."""
    buckets: dict[tuple[str, str], list[tuple[int, str, Chunk]]] = defaultdict(list)
    for chunk in chunks:
        bucket = buckets[(chunk.repo, chunk.language)]
        rank = int(sha256_text(f"sample-v1\0{chunk.chunk_id}"), 16)
        item = (-rank, chunk.chunk_id, chunk)
        if len(bucket) < per_repo_language:
            heapq.heappush(bucket, item)
        elif item > bucket[0]:
            heapq.heapreplace(bucket, item)
    return sorted(
        (entry[2] for bucket in buckets.values() for entry in bucket),
        key=lambda chunk: (chunk.repo, chunk.language, chunk.chunk_id),
    )


def split_for(cluster_id: str) -> str:
    value = int(sha256_text(f"split-v1\0{cluster_id}")[:8], 16) / 0xFFFFFFFF
    if value < 0.70:
        return "calibration"
    if value < 0.85:
        return "validation"
    return "test"


def query_for(chunk: Chunk) -> str:
    if match := SYMBOL_RE.search(chunk.text):
        return f"How is {match.group(1)} implemented in {chunk.path}?"
    words = re.sub(r"[_\-.]+", " ", Path(chunk.path).stem).strip()
    return f"Find code related to {words} in the {chunk.repo} repository."


def git_provenance(path: Path) -> dict[str, object]:
    root_result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "--show-toplevel"],
        check=False,
        capture_output=True,
        text=True,
    )
    revision = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    status = subprocess.run(
        [
            "git",
            "-C",
            str(path),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "--",
            ".",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    status_text = status.stdout if status.returncode == 0 else ""
    return {
        "git_root": root_result.stdout.strip() if root_result.returncode == 0 else None,
        "head": revision.stdout.strip() if revision.returncode == 0 else None,
        "dirty": bool(status_text),
        "status_sha256": sha256_text(status_text),
    }


def write_jsonl(path: Path, rows: Iterable[dict[str, object]]) -> tuple[int, str]:
    digest = hashlib.sha256()
    count = 0
    with path.open("wb") as output:
        for row in rows:
            line = (json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode()
            output.write(line)
            digest.update(line)
            count += 1
    return count, digest.hexdigest()


def build(args: argparse.Namespace) -> dict[str, object]:
    source = args.source.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    scanned = Counter()

    def counted_chunks() -> Iterator[Chunk]:
        for chunk in read_chunks(source, args.max_file_bytes):
            scanned["chunks"] += 1
            scanned[f"repo:{chunk.repo}"] += 1
            scanned[f"language:{chunk.language}"] += 1
            yield chunk

    sampled = balanced_sample(counted_chunks(), args.per_repo_language)
    deduper = NgramDeduplicator(args.near_duplicate_threshold)
    unique: list[tuple[Chunk, DedupDecision]] = []
    duplicates: list[dict[str, object]] = []
    for chunk in sorted(sampled, key=lambda item: item.chunk_id):
        decision = deduper.add(chunk)
        if decision.duplicate:
            duplicates.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "canonical_id": decision.canonical_id,
                    "kind": decision.kind,
                    "similarity": round(decision.similarity, 6),
                    "repo": chunk.repo,
                    "path": chunk.path,
                }
            )
        else:
            unique.append((chunk, decision))

    by_split: dict[str, list[dict[str, object]]] = defaultdict(list)
    language_counts: Counter[str] = Counter()
    repo_counts: Counter[str] = Counter()
    for chunk, decision in unique:
        split = split_for(decision.canonical_id)
        query = query_for(chunk)
        by_split[split].append(
            {
                **asdict(chunk),
                "split": split,
                "cluster_id": decision.canonical_id,
                "query": query,
                "query_input": QUERY_PREFIX + query,
                "passage_input": PASSAGE_PREFIX + chunk.text,
            }
        )
        language_counts[chunk.language] += 1
        repo_counts[chunk.repo] += 1

    artifacts: dict[str, dict[str, object]] = {}
    for split in ("calibration", "validation", "test"):
        path = output / f"{split}.jsonl"
        count, digest = write_jsonl(path, by_split[split])
        artifacts[path.name] = {"rows": count, "sha256": digest}
    duplicate_count, duplicate_sha = write_jsonl(output / "duplicates.jsonl", duplicates)
    artifacts["duplicates.jsonl"] = {"rows": duplicate_count, "sha256": duplicate_sha}

    repos = {
        path.name: git_provenance(path)
        for path in sorted(source.iterdir())
        if path.is_dir() and path.name != "jina-code-mlx"
    }
    receipt: dict[str, object] = {
        "schema_version": 1,
        "source": str(source),
        "configuration": {
            "max_file_bytes": args.max_file_bytes,
            "per_repo_language": args.per_repo_language,
            "near_duplicate_threshold": args.near_duplicate_threshold,
            "ngram_size": 8,
            "split_percentages": {"calibration": 70, "validation": 15, "test": 15},
        },
        "scanned_chunks": scanned["chunks"],
        "sampled_chunks": len(sampled),
        "unique_chunks": len(unique),
        "duplicate_chunks": len(duplicates),
        "languages": dict(sorted(language_counts.items())),
        "repositories": dict(sorted(repo_counts.items())),
        "source_git": repos,
        "artifacts": artifacts,
    }
    receipt_path = output / "receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    subparsers = root.add_subparsers(dest="command", required=True)
    build_parser = subparsers.add_parser("build", help="build the corpus")
    build_parser.add_argument("--source", type=Path, required=True)
    build_parser.add_argument("--output", type=Path, required=True)
    build_parser.add_argument("--max-file-bytes", type=int, default=262_144)
    build_parser.add_argument("--per-repo-language", type=int, default=750)
    build_parser.add_argument("--near-duplicate-threshold", type=float, default=0.82)
    build_parser.set_defaults(func=build)
    return root


def main() -> None:
    args = parser().parse_args()
    receipt = args.func(args)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
