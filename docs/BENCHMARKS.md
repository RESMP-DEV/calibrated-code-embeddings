# Held-out benchmark results

These results use all 949 examples in the untouched `contrib-v1` test split. Each query is
ranked against every passage in the relevant slice. The canonical BF16, native MLX MXFP4
round-to-nearest (RTN), and 32,768-token CUDA-calibrated block-GPTQ MXFP4 artifacts use the
same model revision, tokenizer, prompts, last-token pooling, 1536 dimensions, and evaluation
code.

## Overall

| Variant | Artifact | Peak MLX | MRR | R@5 | R@10 | Query/s | Passage/s | BF16 top-10 overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Canonical BF16 | 3.09 GB | 3.56 GB | 0.58466 | 0.66807 | 0.73235 | 20.52 | 5.87 | 1.000 |
| Native RTN MXFP4 | 1.17 GB | 2.05 GB | 0.56345 | 0.64700 | 0.70390 | 35.93 | 3.70 | 0.819 |
| Calibrated block-GPTQ MXFP4 | 1.17 GB | 2.05 GB | 0.57833 | 0.66175 | 0.71549 | 24.88 | 3.70 | 0.851 |

The calibrated model reduces artifact size by 62.2% and measured peak MLX memory by 42.4%
versus BF16. It recovers most of the RTN quality loss, but it does not beat BF16 overall.
MXFP4 query throughput improves in this harness; long-passage throughput regresses, so no
blanket speedup is claimed.

## Language slices

| Language | Samples | BF16 MRR | RTN MRR | Calibrated MRR |
|---|---:|---:|---:|---:|
| Python | 434 | 0.68911 | 0.68454 | 0.68843 |
| Rust | 249 | 0.72659 | 0.69627 | 0.71486 |
| Metal | 124 | 0.19079 | 0.16678 | 0.18486 |
| C++ | 110 | 0.47359 | 0.43903 | 0.45829 |
| TypeScript | 22 | 0.60911 | 0.60811 | **0.63047** |

Calibration beats RTN on every listed slice. It nearly matches BF16 on Python and beats BF16
on this TypeScript slice, including Recall@1 (0.54545 vs 0.50000) and Recall@10 (0.90909 vs
0.86364). In a paired comparison against BF16, calibrated MXFP4 improved four queries,
regressed two, and tied sixteen. A paired bootstrap 95% interval for the MRR delta was
`[-0.00576, +0.06939]`, with 76.0% of draws above zero. The sample is too small for a
conclusive claim, so this remains a hypothesis to validate on a larger external corpus.

## Reproducibility receipts

- Canonical revision: `39aeb4fb9b60f930934c78ae5d749a46287c248a`
- Test JSONL SHA-256: `8ca65a8b8fad6b166294bf3ba3e811dfef10bca9b3083de003a49f23d7d0ac27`
- Calibration JSONL SHA-256: `3bc24ff6718944f15be98a93785fa04de388fe6fe45e3101ebe6e40d0abd1d6f`
- Calibration token SHA-256: `1594ce4891fc875a15b5c0126b429ceeab9bd602c3a0d2c736d50ff69c765315`
- Calibrated safetensors SHA-256: `9cadd568e6757e15358d960e4688bb0792a7edcd9889ef3d37f2361f4db6b756`
- CUDA device: NVIDIA RTX A6000; Torch `2.13.0+cu130`
- CUDA calibration time: 206.72 seconds; 196 matrices; 32,768 tokens
- Aggregate activation-weighted improvement versus RTN: 42.47%

Machine-readable benchmark receipts live under the ignored local `artifacts/benchmarks/`
directory and are published under `benchmarks/` in the Hugging Face model repository.
