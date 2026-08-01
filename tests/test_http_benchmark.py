from argparse import Namespace

import numpy as np

from calibrated_code_embeddings import http_benchmark


def arguments(tmp_path, corpus):
    return Namespace(
        url="http://127.0.0.1:1234/v1/embeddings",
        model="teacher-a",
        corpus=corpus,
        limit=0,
        batch_size=2,
        query_prefix="query: ",
        passage_prefix="passage: ",
        send_input_type=False,
        max_query_chars=1200,
        max_passage_chars=4000,
        output=tmp_path / "benchmark.json",
    )


def test_checkpoint_key_covers_request_inputs(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text('{"query":"q","passage":"p"}\n')
    args = arguments(tmp_path, corpus)
    initial = http_benchmark.checkpoint_key(args)
    args.model = "teacher-b"
    assert http_benchmark.checkpoint_key(args) != initial
    args.model = "teacher-a"
    args.send_input_type = True
    assert http_benchmark.checkpoint_key(args) != initial


def test_resumed_batches_preserve_endpoint_timing(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text('{"query":"q","passage":"p"}\n')
    args = arguments(tmp_path, corpus)
    calls = []

    def fake_request(_url, _model, texts, *, input_type):
        calls.append((texts, input_type))
        return np.ones((len(texts), 4), dtype=np.float32)

    monkeypatch.setattr(http_benchmark, "request_embeddings", fake_request)
    first, first_seconds, first_reused = http_benchmark.encode(
        args, ["one", "two", "three"], "query"
    )
    second, second_seconds, second_reused = http_benchmark.encode(
        args, ["one", "two", "three"], "query"
    )

    assert len(calls) == 2
    assert first_reused == 0
    assert second_reused == 2
    assert second_seconds == first_seconds
    np.testing.assert_array_equal(first, second)
