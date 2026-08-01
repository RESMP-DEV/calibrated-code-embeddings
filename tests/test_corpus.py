from pathlib import Path

from calibrated_code_embeddings.corpus import (
    Chunk,
    NgramDeduplicator,
    chunk_text,
    normalize_code,
    split_for,
)
from calibrated_code_embeddings.model import prepare_input


def make_chunk(identifier: str, text: str) -> Chunk:
    return Chunk(identifier, "repo", "src/lib.rs", "rust", 1, 20, text, identifier)


def test_normalize_code_preserves_indentation() -> None:
    assert normalize_code("\r\n  fn main() {  \r\n    ok();\t\r\n}\r\n") == (
        "  fn main() {\n    ok();\n}"
    )


def test_chunk_text_is_bounded_and_line_addressable() -> None:
    source = "\n".join(f"let value_{index} = {index};" for index in range(100))
    chunks = list(chunk_text(source, target_chars=120, min_chars=40, max_chars=180))
    assert len(chunks) > 2
    assert chunks[0][0] == 1
    assert all(len(text) <= 220 for _, _, text in chunks)


def test_exact_and_near_duplicates() -> None:
    base = "fn calibrate_matrix() { " + " ".join(f"token_{i}" for i in range(80)) + " }"
    near = base.replace("token_79", "changed_tail")
    deduper = NgramDeduplicator(threshold=0.80)
    assert not deduper.add(make_chunk("a", base)).duplicate
    exact = deduper.add(make_chunk("b", base))
    assert exact.duplicate and exact.kind == "exact" and exact.canonical_id == "a"
    similar = deduper.add(make_chunk("c", near))
    assert similar.duplicate and similar.kind == "near" and similar.canonical_id == "a"


def test_split_is_deterministic() -> None:
    assert split_for("stable-cluster") == split_for("stable-cluster")
    assert split_for("stable-cluster") in {"calibration", "validation", "test"}


def test_gitignore_contract() -> None:
    root = Path(__file__).parents[1]
    assert ".sindexer/" in (root / ".gitignore").read_text().splitlines()


def test_jina_retrieval_prefixes_are_exact() -> None:
    assert prepare_input("needle", "query") == (
        "Find the most relevant code snippet given the following query:\nneedle"
    )
    assert prepare_input("haystack", "passage") == "Candidate code snippet:\nhaystack"
    assert prepare_input("raw", "raw") == "raw"
