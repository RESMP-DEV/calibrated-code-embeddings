# Jina Code MLX

An isolated workbench for producing a code-focused calibration and retrieval corpus from
AlphaHENG `contrib`, converting the canonical Jina Code Embeddings 1.5B BF16 checkpoint to
native MLX, calibrating MXFP4 weights, and serving embeddings without LM Studio.

The first stage is dependency-free:

```bash
uv run jina-code-corpus build \
  --source /Users/kearm/AlphaHENG/contrib \
  --output data/contrib-v1
```

The calibrated weights, model card, source, and machine-readable benchmark receipts are
published at
[`RESMP-DEV/jina-code-embeddings-1.5b-mxfp4-block-gptq`](https://huggingface.co/RESMP-DEV/jina-code-embeddings-1.5b-mxfp4-block-gptq).

The builder scans only source-like files, ignores build/vendor/cache trees, normalizes and
chunks code, balances samples by repository and language, removes exact duplicates, finds
near duplicates using token N-grams, and assigns whole duplicate clusters to deterministic
calibration/validation/test splits. It writes JSONL datasets plus a provenance receipt.

Jina retrieval inputs use the model's canonical prefixes:

- query: `Find the most relevant code snippet given the following query:\n`
- passage: `Candidate code snippet:\n`

Quantization and serving are intentionally gated on Torch-to-MLX BF16 parity and held-out
retrieval measurements. A calibrated model is not called better until it beats the controls.

See [held-out benchmark results](docs/BENCHMARKS.md) and the
[publishing contract](docs/PUBLISHING.md). The code is MIT-licensed. Converted Jina weights
remain subject to the upstream `CC-BY-NC-4.0` license.

The required matched comparison is:

```bash
jina-code-rtn --model "$BF16_MODEL" --output artifacts/jina-code-rtn-mxfp4
jina-code-calibrate --model "$BF16_MODEL" --corpus data/contrib-v1/calibration.jsonl \
  --output artifacts/jina-code-calibrated-mxfp4
jina-code-benchmark --model "$BF16_MODEL" --corpus data/contrib-v1/test.jsonl
jina-code-benchmark --model artifacts/jina-code-rtn-mxfp4 --corpus data/contrib-v1/test.jsonl
jina-code-benchmark --model artifacts/jina-code-calibrated-mxfp4 \
  --corpus data/contrib-v1/test.jsonl
```
