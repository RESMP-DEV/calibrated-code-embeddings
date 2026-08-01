from calibrated_code_embeddings.multisource import Pair, deduplicate


def pair(identifier: str, split: str, passage: str) -> Pair:
    return Pair(
        pair_id=identifier,
        source="test",
        repository="repo",
        path=f"{identifier}.py",
        language="python",
        split=split,
        query="find the function",
        passage=passage,
        provenance=identifier,
    )


def test_deduplication_protects_evaluation_splits():
    passage = "def parse_value(value):\n    return value.strip().lower()"
    unique, duplicates = deduplicate(
        [pair("train", "train", passage), pair("test", "test", passage)], 0.82
    )

    assert [item.pair_id for item in unique] == ["test"]
    assert duplicates[0]["pair_id"] == "train"
    assert duplicates[0]["canonical_id"] == "test"
