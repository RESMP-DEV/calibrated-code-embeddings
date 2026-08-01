import numpy as np

from calibrated_code_embeddings.paired_bootstrap import paired_bootstrap, reciprocal_ranks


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
