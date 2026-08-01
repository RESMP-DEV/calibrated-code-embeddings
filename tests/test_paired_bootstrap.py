import numpy as np
import pytest

from calibrated_code_embeddings.paired_bootstrap import (
    load_paired_embeddings,
    paired_bootstrap,
    reciprocal_ranks,
    sha256_file,
)


def test_reciprocal_ranks_and_paired_bootstrap_detect_improvement() -> None:
    passages = np.eye(4, dtype=np.float32)
    reference_queries = np.asarray(
        [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    candidate_queries = passages.copy()
    reference = reciprocal_ranks(reference_queries, passages, chunk=2)
    candidate = reciprocal_ranks(candidate_queries, passages, chunk=2)
    result = paired_bootstrap(candidate, reference, samples=1000, seed=3)

    assert result["candidate_mrr"] == 1.0
    assert result["candidate_mrr"] > result["reference_mrr"]
    assert result["difference_ci_95_lower"] >= 0.0


def test_load_paired_embeddings_rejects_reordered_rows(tmp_path) -> None:
    embeddings = np.eye(2, dtype=np.float32)
    common = {
        "queries": embeddings,
        "passages": embeddings,
        "corpus_sha256": np.asarray("abc"),
    }
    candidate = tmp_path / "candidate.npz"
    reference = tmp_path / "reference.npz"
    np.savez(candidate, **common, row_ids=np.asarray(["a", "b"]))
    np.savez(reference, **common, row_ids=np.asarray(["b", "a"]))

    with pytest.raises(ValueError, match="row order"):
        load_paired_embeddings(candidate, reference)

    assert sha256_file(candidate) != sha256_file(reference)
