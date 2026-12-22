# Retrieval dynamic quantization and DWQ

`code-embedding-dynamic-dwq` adapts MLX-LM's learned-quantization sequence to a
bidirectional embedding model. It estimates per-linear-layer sensitivity from the
gradient alignment between low- and high-precision fake-quantized weights. The loss is
symmetric KL over in-batch query/passage similarity logits from the BF16 teacher, not
causal vocabulary logits.

DWQ trains only affine scales and quantization biases, or continuous scale exponents for
MX formats. Four deterministic batches are withheld for checkpoint selection. MX scale
exponents are projected back to legal E8M0 values before the acceptance loss is measured.
The calibration report records both pre- and post-projection loss.

```bash
# Standard public/runtime-compatible affine model.
code-embedding-dynamic-dwq \
  --model artifacts/LFM2.5-Encoder-230M-Code-BF16 \
  --corpus /path/to/public/calibration.jsonl \
  --output artifacts/230m-affine-dwq-checkpoint \
  --low-mode affine --high-mode affine --group-size 32 \
  --target-bpw 5 --learning-rate 1e-7 --dwq-steps 256

code-embedding-dynamic-mx-export \
  --base artifacts/LFM2.5-Encoder-230M-Code-BF16 \
  --checkpoint artifacts/230m-affine-dwq-checkpoint \
  --output artifacts/LFM2.5-Encoder-230M-Code-Dynamic-Affine-DWQ-MLX
```

Native MXFP4/MXFP8 is also supported with `--low-mode mxfp4 --high-mode mxfp8` and
group size 32. It must be evaluated after E8M0 projection and on the actual Apple fused
kernels. Continuous DWQ loss is not evidence that the projected MX artifact improved.

## Initial M4 Max findings

The 5.0-bpw mixed MXFP4/MXFP8 artifacts were rejected as general retrieval releases.
On a 512-pair held-out slice, MRR fell from 0.1248 to 0.0842 for 230M and from 0.1022
to 0.0608 for 350M. The fused path was 6-7% faster than BF16 only at sequence length
128 and batch size 1; it was slower at batch 2 and above and at every tested batch for
sequence length 384.

The corrected affine run reduced its four-batch validation KL by 55.6% for 230M and
51.8% for 350M. On the complete 6,995-pair set, 230M MRR was 0.395548 versus BF16
0.395981. The affine artifact was 60.6% of BF16 size, query throughput was 1.162x, and
long-passage throughput was 0.492x. On a matched 4,096-pair gate, 350M MRR was 0.408772
versus BF16 0.409146. It was 54.7% of BF16 size, with 0.838x query and 0.445x passage
throughput. The quality deltas are small, but neither artifact is the production
throughput default. Exact receipts live under `benchmarks/dynamic-mx/`.
