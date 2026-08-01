# Native Metal kernel plan

The BF16, calibrated MXFP8, and calibrated MXFP4 artifacts are correctness oracles for
an Apple-focused inference path. Kernel work must start from captured Metal timings and
memory counters on the target device; operator count alone is not evidence of a useful
fusion.

## Candidate fusions

1. Fuse native MX unpack/dequantization with the linear projection and bias operation.
2. Fuse residual addition with RMS normalization around encoder sublayers.
3. Fuse the centered, non-causal short convolution's projection, gate, depthwise
   convolution, and output projection where threadgroup memory permits.
4. Fuse attention projection and output epilogues before attempting a complete encoder
   block megakernel.

A whole-block megakernel is worthwhile only when profiling shows command submission,
kernel launch, and intermediate-memory traffic dominate. Register pressure, reduced
occupancy, and compilation time are explicit rejection criteria.

## Acceptance matrix

Every candidate must be tested on the same inputs against the native MLX implementation:

- maximum and mean embedding cosine drift;
- retrieval MRR and top-10 overlap on the frozen test set;
- short-query and long-passage latency distributions;
- peak resident and wired memory;
- sustained throughput and device energy for 230M and 350M;
- BF16, calibrated MXFP8, and calibrated MXFP4 separately.

The 230M iPhone-class path is the first target. A fused kernel is retained only if it
improves an observed bottleneck without changing the published model semantics.
