# Calibrated Code Embeddings Workbench

- Treat every pinned upstream BF16 checkpoint and fine-tuned BF16 artifact as immutable controls.
- Do not import or relabel third-party quantized weights.
- Keep calibration, validation, and test clusters disjoint; split only after deduplication.
- Claims require matched BF16, native RTN MXFP4, and calibrated MXFP4 controls.
- Preserve source provenance, model revision, configuration, and artifact hashes in receipts.
- Native serving means direct MLX inference behind an OpenAI-compatible local HTTP API; LM Studio is not a runtime dependency.
- Never replace the production semantic-index embedding provider until the held-out retrieval gate passes.
