# Core ML precision reproducer for LFM2.5 Encoder 230M

This is a narrow engineering handoff, not a claim that LFM2.5 is incompatible with
Core ML. The same traced, fixed-shape bidirectional encoder is numerically correct when
Core ML preserves FP32 and fails only after blanket FP16 lowering.

## Pinned input

- base: `LiquidAI/LFM2.5-Encoder-230M`
- base revision: `0b649ad0c684378b03d4d8304f7577a662ab89bc`
- converted model: the code-retrieval-tuned BF16 artifact produced by this repository
- shape: batch 1, sequence length 128, fixed padding mask
- deployment target: iOS 18
- frontend: PyTorch trace to Core ML ML Program
- Core ML Tools: 9.0

The exporter patches only three trace-hostile helpers into equivalent fixed-shape tensor
operations: the bidirectional padding mask, rotary `rotate_half`, and GQA key/value
repetition. PyTorch eager and traced outputs are identical.

## Isolation result

| Graph endpoint | PyTorch norm | Core ML FP16 norm | Maximum absolute error |
|---|---:|---:|---:|
| Through layer 11 (zero based 10) | 40.6685 | 40.6501 | 0.0573 |
| Through layer 12 (zero based 11, short convolution) | 45.9197 | 44.8574 | 6.9767 |
| Through layer 13 (zero based 12) | 37.1454 | 24.6496 | 5.4023 |
| Full 14-layer encoder | 19.5737 | 0.0000 | all-zero output |

The first large divergence appears when zero-based layer 11, a centered short-convolution
block with cache length 3, is included. It compounds through the final attention and
convolution blocks. This does not prove that layer 11 itself is the root cause; it is the
first useful bisection boundary.

Converting the complete graph with `compute_precision=FLOAT32` produces norm 19.573654
versus PyTorch 19.573671, maximum absolute error `7.57e-6`, and cosine
`1.000000119`. That control rules out the high-level graph rewrite and focuses the
reproducer on FP16 lowering or execution in the late short-convolution stack.

Selective lowering is also content-sensitive. Preserving every convolution in FP32
still yielded an all-zero output. Preserving all operations scoped to zero-based layers
11 through 13 produced finite outputs for several queries, but still returned an all-zero
embedding for `query: add two numbers`. It is therefore not a valid workaround; parity
must be evaluated over a representative corpus rather than a single trace sample.

## Separate Core ML Tools 9 activation-quantization issue

Calibrated activation quantization of the FP32 graph exposes an independent toolchain
failure. The prefix pass derives FP16 scales from collected statistics and attaches them
to an FP32 activation; MIL rejects the generated quantize op because input and scale
dtypes differ. Some fixed-padding ranges are also exactly zero. The local exporter
normalizes zero ranges and promotes activation scales to FP32 before constructing W8A8.
These are exporter workarounds, not changes to LFM weights or layers.

## Compute-plan evidence on M4 Max

FluidInference's `coreml-cli` was run against compiled fixed-shape query packages. The
public `MLComputePlan` result for the correct FP32 model was 100% GPU under `all` at a
6.36 ms median and 100% CPU under `cpu_and_neural_engine` at 23.68 ms. The current W8A8
experiment was likewise 100% GPU under `all` at 6.36 ms and 100% CPU under
`cpu_and_neural_engine` at 27.44 ms. It does not use ANE and provides no measured GPU
latency benefit.

Fallback analysis attributes 821 operations to invalid FP32 output format, 154 inserted
quantize operations to FP32 input format, and 9 mask/embedding-edge operations to INT32.
This demonstrates that successful W8A8 conversion is not evidence of ANE placement.
The current W8A8 sample cosine is only 0.754 after eight calibration examples, so it is
retained strictly as a failed research artifact.

## Reproduction

Run `code-embedding-coreml-export` from this repository against the produced 230M BF16
artifact. It emits the FP32 control, calibrated activation intermediate, final W8A8
package, and a JSON parity report. The Core ML artifacts remain private/local-only.

Useful next probes for the model and compiler teams are the zero-based layer 11
short-convolution intermediates, FP16 accumulation around its gated convolution, and
whether selective FP32 precision on the late convolution blocks avoids the failure while
retaining ANE-compatible INT8 conv/linear operations.
