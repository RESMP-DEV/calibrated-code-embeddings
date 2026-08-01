from calibrated_code_embeddings.train import balance_languages


def test_balance_languages_caps_each_language_deterministically():
    rows = [{"pair_id": f"python-{index}", "language": "python"} for index in range(5)] + [
        {"pair_id": f"typescript-{index}", "language": "typescript"} for index in range(3)
    ]

    selected = balance_languages(rows, rows_per_language=3, seed=17)

    assert sum(row["language"] == "python" for row in selected) == 3
    assert sum(row["language"] == "typescript" for row in selected) == 3
    assert selected == balance_languages(rows, rows_per_language=3, seed=17)
