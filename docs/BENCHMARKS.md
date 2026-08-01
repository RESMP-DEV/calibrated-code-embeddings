# Held-out benchmark protocol

Results are populated only after both backbones finish training and all matched artifacts
pass native MLX parity. The frozen test split contains 6,995 pairs and is never used for
training, checkpoint selection, or MXFP4 calibration.

For each 230M and 350M backbone, report:

| Variant | Purpose |
|---|---|
| Trained BF16 | quality reference and public artifact |
| Native MLX RTN MXFP4 | matched data-free quantization control |
| Calibrated block-GPTQ MXFP4 | candidate public Apple artifact |

Also report current production Nomic and the existing calibrated Jina code encoder as
external baselines. Comparisons use identical query/passage pairs and retrieval metrics:
MRR, Recall@1/5/10, NDCG@10, per-language slices, artifact size, MLX peak memory,
throughput, embedding cosine drift from BF16, and top-10 retrieval overlap.

Required corpus receipts:

- train: 42,626 rows, SHA-256
  `426ebfaad34b14d7627ba6e668ae36e08e548c9d057b0edc208bcfa6fe527629`
- validation: 5,319 rows, SHA-256
  `9ac88b3138de4ca94c2ef3a87ccf19381fc76265c2bc9d65b4791983d0315096`
- test: 6,995 rows, SHA-256
  `9ed10842a12132b6bfb5421df1e2f88dbcfbf6f6e960f36b22eb9ea6e3c72315`
- calibration: 4,096 rows, SHA-256
  `2df9318fe7ca53aaa2c7f2c63dba09b626dadc6fa5674c61250f675143dd3dcd`

The model card must distinguish measured results from hypotheses. A per-language win,
especially on a small slice, is not evidence of general superiority.
