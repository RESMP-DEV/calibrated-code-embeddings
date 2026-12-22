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

## LFM2.5 230M MXFP4 FFN megakernel probe

The workbench contains an opt-in fixed-shape Metal implementation for the
1024-to-2560-to-1024 LFM FFN. `CODE_EMBEDDING_MEGAKERNEL=full` selects the literal
single-dispatch `w1 + w3 + SwiGLU + w2 + residual` kernel. It keeps four tokens of the
2560-wide intermediate in threadgroup memory. This correct path was rejected: at 384
tokens one FFN took 6.93 ms versus 1.23 ms through native MLX.

`CODE_EMBEDDING_MEGAKERNEL=fused` selects the stronger two-stage experiment. A tiled
simdgroup-matrix kernel fuses `w1`, `w3`, SiLU, and multiplication, then retains MLX's
native MXFP4 `w2`. Across all 14 encoder FFNs it remained 2.1-3.1x slower than native
MLX on the measured 128/384-token, batch 1/4/8 matrix. It is therefore experimental and
never enabled by default. The receipt under `benchmarks/megakernel/` is authoritative;
the result must not be described as an optimization.

The failure establishes a real boundary: custom Metal simdgroup matrices do not match
MLX's native quantized GEMM throughput, while a complete FFN intermediate is too large
for useful multi-token residency in one threadgroup. Future work should preserve the
native matrix path and target graph/epilogue fusion rather than replacing its GEMM.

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

## Core ML and ANE path

The 230M encoder also has a private, local-only Core ML research path. It uses calibrated
W8A8 linear quantization because INT8 activations and fixed query/passage shapes are the
relevant ANE contract. Native MLX MXFP8 packing is not assumed to map directly to ANE
execution. The export must preserve bidirectional attention, the centered short
convolution, masked mean pooling, and normalization.

Acceptance requires more than a successful conversion:

- compare embeddings and frozen-set retrieval against the published BF16 oracle;
- test fixed mobile query and passage shapes separately;
- run with `CPU_AND_NE`, `CPU_AND_GPU`, and `ALL` compute-unit policies;
- use Instruments and device power measurements to establish actual ANE placement;
- reject graph partitions that silently move the dominant encoder blocks back to CPU or
  GPU.

The Core ML artifact must be labeled independently from native MLX MXFP8 because their
weight formats, kernels, and numerical behavior are not interchangeable.

FluidAudio's Parakeet deployment is the operational precedent: isolate a fixed-shape
encoder, select compute units per component, and measure residency and latency. Its own
M-series results show why placement is empirical: CPU+ANE remains the power-oriented
default, while CPU+GPU was faster for that encoder. A successful `.mlpackage` conversion
therefore remains only an intermediate result, not proof of an ANE speedup.

For this code-indexing workload, `ALL` is the default bulk-ingestion policy so Core ML
may use ANE and GPU partitions together. `CPU_AND_NE` is the low-power/background policy;
neither is accepted without measured latency, throughput, energy, and compute-plan
residency. The blanket FP16 conversion currently fails in the late short-convolution
stack, while an FP32 graph matches PyTorch. See `COREML_LFM_HANDOFF.md` for the bisection
and the rejected calibrated W8A8 experiment.

The first M4 Max compute plan found no ANE placement: both the correct FP32 control and
the experimental W8A8 graph ran entirely on GPU under `ALL`; forcing CPU+ANE ran the
entire graph on CPU. W8A8 matched FP32 GPU latency at roughly 6.36 ms/query but had only
0.754 sample cosine, so it is rejected. The next iteration must establish a numerically
safe mixed-precision boundary before additional activation calibration.
