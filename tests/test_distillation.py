import json
from pathlib import Path

import numpy as np
import pytest

from calibrated_code_embeddings.distillation import (
    hard_negative_batches,
    load_targets,
    mine_candidates,
    query_instruction,
    target_identity,
)
from calibrated_code_embeddings.train import sha256_file


def test_mine_candidates_writes_dense_logits_and_positive_first(tmp_path: Path):
    queries = np.eye(3, dtype=np.float32)
    passages = np.asarray(
        [[1.0, 0.0, 0.0], [0.8, 0.2, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    dense = tmp_path / "logits.npy"

    candidates = mine_candidates(
        queries,
        passages,
        candidate_count=2,
        teacher_temperature=0.5,
        dense_logits=dense,
    )

    assert candidates[:, 0].tolist() == [0, 1, 2]
    assert candidates[0, 1] == 1
    np.testing.assert_allclose(np.load(dense), queries @ passages.T / 0.5)


def test_hard_negative_batches_co_locate_teacher_candidates():
    candidates = np.asarray([[0, 1], [1, 0], [2, 3], [3, 2]], dtype=np.int32)

    batches = hard_negative_batches(4, candidates, batch_size=2, seed=17)

    assert {frozenset(batch) for batch in batches} == {frozenset({0, 1}), frozenset({2, 3})}


def test_target_identity_and_instruction_are_stable():
    assert target_identity({"b": 2, "a": 1}) == target_identity({"a": 1, "b": 2})
    assert query_instruction("parse JSON").endswith("Query:parse JSON")


def test_load_targets_rejects_file_hash_drift(tmp_path: Path):
    corpus = tmp_path / "train.jsonl"
    corpus.write_text('{"pair_id":"a","query":"q","passage":"p","language":"python"}\n')
    root = tmp_path / "targets"
    root.mkdir()
    (root / "row_ids.json").write_text('["a"]\n')
    np.save(root / "similarity_logits.npy", np.ones((1, 1), dtype=np.float32))
    np.save(root / "reranker_candidates.npy", np.zeros((1, 1), dtype=np.int32))
    np.save(root / "reranker_logits.npy", np.ones((1, 1), dtype=np.float32))
    files = {
        name: sha256_file(root / name)
        for name in (
            "row_ids.json",
            "similarity_logits.npy",
            "reranker_candidates.npy",
            "reranker_logits.npy",
        )
    }
    (root / "receipt.json").write_text(
        json.dumps({"corpus_sha256": sha256_file(corpus), "files": files})
    )
    np.save(root / "reranker_logits.npy", np.zeros((1, 1), dtype=np.float32))

    with pytest.raises(ValueError, match="hash mismatch"):
        load_targets(
            root,
            [{"pair_id": "a", "query": "q", "passage": "p", "language": "python"}],
            corpus,
        )
