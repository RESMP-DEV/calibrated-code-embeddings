# Held-out benchmark results

The frozen test split contains 6,995 multilingual query/code pairs and is never used for
training, checkpoint selection, or MX calibration. Inputs are capped at 1,200 query
characters and 4,000 passage characters. LFM runs additionally cap queries at 512 tokens
and passages at 2,048 tokens. All Metal rows were measured natively on the same M4 Max.

| Model | MRR | R@1 | R@5 | R@10 | NDCG@10 | Python MRR | TypeScript MRR | Artifact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Jina Code calibrated MXFP4 | 0.6645 | 0.6133 | 0.7221 | 0.7571 | 0.6832 | 0.9462 | 0.5057 | existing artifact |
| Nomic Embed Text v1.5 service | 0.5439 | 0.4968 | 0.5954 | 0.6236 | 0.5595 | 0.9289 | 0.3617 | service |
| LFM2.5 230M BF16 | 0.3960 | 0.3212 | 0.4756 | 0.5375 | 0.4235 | 0.8360 | 0.2527 | 464.2 MB |
| LFM2.5 230M calibrated MXFP8 | 0.3934 | 0.3197 | 0.4715 | 0.5342 | 0.4207 | 0.8394 | 0.2447 | 306.8 MB |
| LFM2.5 230M RTN MXFP8 | 0.3878 | 0.3162 | 0.4622 | 0.5245 | 0.4139 | 0.8322 | 0.2459 | 306.7 MB |
| LFM2.5 230M calibrated MXFP4 | 0.2110 | 0.1620 | 0.2572 | 0.3029 | 0.2262 | 0.7113 | 0.0693 | 225.5 MB |
| LFM2.5 230M RTN MXFP4 | 0.0806 | 0.0609 | 0.0931 | 0.1139 | 0.0844 | 0.4435 | 0.0191 | 225.4 MB |
| LFM2.5 350M BF16 | 0.3705 | 0.2996 | 0.4422 | 0.5061 | 0.3963 | 0.7969 | 0.1917 | 713.7 MB |
| LFM2.5 350M calibrated MXFP8 | 0.3710 | 0.3019 | 0.4430 | 0.5045 | 0.3962 | 0.7985 | 0.1903 | 435.5 MB |
| LFM2.5 350M RTN MXFP8 | 0.3684 | 0.2965 | 0.4427 | 0.5054 | 0.3945 | 0.7957 | 0.1932 | 435.4 MB |
| LFM2.5 350M calibrated MXFP4 | 0.1585 | 0.1169 | 0.1971 | 0.2317 | 0.1697 | 0.5795 | 0.0542 | 291.8 MB |
| LFM2.5 350M RTN MXFP4 | 0.0555 | 0.0422 | 0.0618 | 0.0773 | 0.0576 | 0.3204 | 0.0157 | 291.8 MB |

The existing 1.5B Jina artifact remains the strongest quality result. Its direct native
MLX path was checked against the live service at cosine 0.99999988 or better before the
full run; it embeds the held-out set at 105.2 queries/s and 7.68 passages/s on the M4 Max.

The calibrated MXFP8 point is the useful smaller edge result. At 230M it gives up 0.0026 MRR
to BF16 while reducing the artifact by 33.9%; a paired 10,000-sample bootstrap gives a
95% interval of `[-0.0042, -0.0010]`. At 350M its point estimate is 0.0005 above BF16,
but the interval `[-0.0010, 0.0021]` crosses zero, so this is not evidence of a quality
win. Calibration does improve both MXFP8 point estimates over their matched RTN controls.

Pure MXFP4 is an aggressive compression artifact, not a BF16 replacement. Calibration
substantially improves it over RTN—2.62 times the 230M RTN MRR and 2.85 times the 350M
RTN MRR—but both calibrated MXFP4 variants remain well below BF16 and Nomic.

The smaller trained backbone is also better on this test: 230M BF16 exceeds 350M BF16
overall and on both the Python and TypeScript slices. Model size alone did not determine
retrieval quality after identical two-epoch contrastive tuning.

## Cross-runtime BF16 check

The full BF16 artifacts were independently run on the B550 machine's RTX 3090 Ti with
PyTorch 2.13.0+cu130 and SDPA. The 230M result was 0.3963 MRR at 755.7 queries/s and
190.8 passages/s with 736.2 MB peak CUDA allocation. The 350M result was 0.3709 MRR at
616.2 queries/s and 139.1 passages/s with 1,109.0 MB peak allocation. These closely
match the Metal quality results. CUDA and Metal throughput are intentionally not compared
as if they were the same deployment target.

The CUDA 13 runtime above is historical evidence, not an accepted environment
for new work. New CUDA runs use the pinned CUDA 12.6 wheel with verified `sm_60`.

## Corpus and calibration receipts

- train: 42,626 rows, SHA-256
  `426ebfaad34b14d7627ba6e668ae36e08e548c9d057b0edc208bcfa6fe527629`
- validation: 5,319 rows, SHA-256
  `9ac88b3138de4ca94c2ef3a87ccf19381fc76265c2bc9d65b4791983d0315096`
- test: 6,995 rows, SHA-256
  `9ed10842a12132b6bfb5421df1e2f88dbcfbf6f6e960f36b22eb9ea6e3c72315`
- calibration: 4,096 language-round-robin rows, SHA-256
  `ee9edaf80a6854c18053b96521090a51bdb76642abeb98618d7aed36e70b6de9`

Training deterministically caps each language at 3,000 pairs. The resulting 24,626-pair
view contains 3,000 Python, 2,945 TypeScript, and 2,980 Rust pairs while retaining the
smaller C, C++, CUDA, configuration, and shell strata. Exact and token 8-gram duplicate
clusters are assigned with test-before-validation-before-train precedence.

All JSON receipts, per-language results, drift measurements, throughput, peak memory,
and artifact hashes are shipped with the public model repositories. Per-language results
with very small sample counts are descriptive only.
