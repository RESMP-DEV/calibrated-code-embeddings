from calibrated_code_embeddings.multisource import Pair, deduplicate, language_round_robin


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


def test_calibration_sampling_round_robins_languages():
    pairs = [pair(f"python-{index}", "train", f"python {index}") for index in range(5)] + [
        Pair(
            **{
                **pair(f"typescript-{index}", "train", f"typescript {index}").__dict__,
                "language": "typescript",
            }
        )
        for index in range(5)
    ]

    selected = language_round_robin(pairs, 6)

    assert sum(item.language == "python" for item in selected) == 3
    assert sum(item.language == "typescript" for item in selected) == 3
