# Changelog

## Unreleased

- Generalize the Jina workbench into a reusable LFM2.5 code-embedding training pipeline.
- Add full-backbone symmetric InfoNCE training and BF16 artifact receipts.
- Add native bidirectional LFM2.5 inference with PyTorch-to-MLX parity.
- Add CUDA block-GPTQ calibration that emits standard native MLX MXFP4 weights.
- Add deterministic, repository/language-balanced code sampling.
- Add exact and token N-gram near-duplicate removal with cluster-safe dataset splits.
