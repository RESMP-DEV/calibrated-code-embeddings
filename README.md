# Calibrated Code Embeddings

An end-to-end workbench for training code-retrieval encoders and producing calibrated,
native MLX MXFP4 and MXFP8 artifacts. The first release fine-tunes LiquidAI's bidirectional
LFM2.5 Encoder 230M and 350M backbones with symmetric in-batch InfoNCE, then compares
their BF16, native round-to-nearest (RTN), and activation-calibrated block-GPTQ MXFP4
variants on one untouched multilingual retrieval test set.

The corpus combines a pinned CodeSearchNet snapshot with pinned, permissively licensed
TypeScript, JavaScript, Rust, C++, Python, Go, and Java repositories. Exact and token
8-gram near-duplicates are removed with test-before-validation-before-train precedence.
Every generated dataset and model includes hashes and provenance receipts.

## Build the corpus

```bash
uv sync --extra data --extra dev
code-embedding-sources \
  --destination /path/to/source-repos
code-embedding-multisource \
  --local-source /path/to/source-repos \
  --codesearchnet-root /path/to/code-search-net \
  --output /path/to/corpus-v1
```

The exact upstream repositories and revisions are in `sources/repos.json`. CodeSearchNet
is pinned in `multisource.py`; use that revision when materializing the local Parquet
snapshot.

## Train and quantize

```bash
uv sync --extra train
code-embedding-train \
  --model LiquidAI/LFM2.5-Encoder-230M \
  --revision 0b649ad0c684378b03d4d8304f7577a662ab89bc \
  --train /path/to/corpus-v1/train.jsonl \
  --validation /path/to/corpus-v1/validation.jsonl \
  --output artifacts/LFM2.5-Encoder-230M-Code-BF16

code-embedding-cuda-calibrate \
  --model artifacts/LFM2.5-Encoder-230M-Code-BF16 \
  --corpus /path/to/corpus-v1/calibration.jsonl \
  --output artifacts/LFM2.5-Encoder-230M-Code-MXFP4-GPTQ

# Preserve more quality with the same calibrated path and native MXFP8 packing.
code-embedding-cuda-calibrate \
  --model artifacts/LFM2.5-Encoder-230M-Code-BF16 \
  --corpus /path/to/corpus-v1/calibration.jsonl \
  --mode mxfp8 \
  --output artifacts/LFM2.5-Encoder-230M-Code-MXFP8-GPTQ
```

Task-aware mixed precision and DWQ are available through
`code-embedding-dynamic-dwq`, followed by `code-embedding-dynamic-mx-export`.
The retrieval objective, held-out checkpoint selection, E8M0 projection gate, and
measured Apple batch-shape tradeoffs are documented in
[`docs/DYNAMIC_DWQ.md`](docs/DYNAMIC_DWQ.md).

The CUDA calibrator computes an exact 32-by-32 activation Hessian within each native
MX group, performs GPTQ error propagation, searches nearby E8M0 scales, and always
retains native RTN as a per-group fallback. The result remains standard MLX
`mode="mxfp4"` or `mode="mxfp8"`, group size 32, with E2M1 or E4M3 values and E8M0 scales.

CUDA workloads use the Pascal-compatible lock: PyTorch 2.13.0 with CUDA 12.6.
CUDA 13 is rejected at runtime because it cannot target the P100 (`sm_60`). Use
P100s for separable FP64 optimizer work and a BF16-capable GPU such as the RTX
3090 Ti for training, calibration, distillation, and reference benchmarking.
The runtime also verifies that the installed wheel actually contains `sm_60`.
When compiling CUDA extensions, set `CUDA_HOME` to an explicit 12.6 toolkit path.

The experimental Metal 4 signed-INT4 path is separate from native MLX MXFP.
It currently targets only the layer-10 gate/up pair at group 128 and dispatches
only below the measured flattened-row crossover:

```bash
# Quality-only RTN control on the authoritative Mac.
code-embedding-metal-int4 \
  --model artifacts/LFM2.5-Encoder-350M-Code-BF16 \
  --group-size 128 --layer-indices 10 \
  --output artifacts/LFM2.5-Encoder-350M-Code-Metal-INT4-G128-FakeQuant

# Task-aware calibration. This refuses anything except a P100, CUDA 12.x,
# PyTorch 2.13.x, and a wheel with native sm_60 code.
CUDA_HOME=/usr/local/cuda-12.6 code-embedding-metal-int4-calibrate \
  --model artifacts/LFM2.5-Encoder-350M-Code-BF16 \
  --corpus /path/to/corpus-v1/calibration.jsonl \
  --group-size 128 --layer-indices 10 \
  --output artifacts/LFM2.5-Encoder-350M-Code-Metal-INT4-G128-GPTQ
```

The RTN controls are not accepted for production. Quantizing only the
sensitivity-selected layer 10 loses 2.03% relative MRR; quantizing every FFN at
group 1024 loses 31.48% relative MRR. The complete M=64 Metal 4 FFN primitive
is 11.43% faster than its BF16 control, while a one-layer integration remains
slower end to end because it crosses back to MLX's legacy queue.

`CODE_EMBEDDING_METAL4_INT4=encoder` is the larger research boundary: one MTL4
command buffer spans all 16 layers plus final RMSNorm. With interleaved gate/up,
group-1024 scales, and the measured N32 tile, the exact B=1,L=64 whole encoder
is 1.25% faster than BF16 (paired 95% ratio interval 0.9824-0.9933). It remains
opt-in and non-production because the current RTN artifact fails retrieval;
P100 calibration is still required. The primitive now routes B=1..4,L=64
natively with exact sequence isolation, although only B=1 has an uncontaminated
throughput acceptance result. Larger batches and other sequence lengths fall
back to dense BF16. The public `encode()` path groups at most four short inputs
and pads only inputs already within 64 tokens to the native shape; it does not
silently truncate longer inputs. `CODE_EMBEDDING_METAL4_INT4=1` selects the
older exact-M=64 FFN probe and `CODE_EMBEDDING_METAL4_INT4=layer` selects the
fixed B=1..4,L=64 attention+FFN probe. Every path requires the experimental MLX
source patch and falls back to dense BF16 for unsupported shapes. Exact timings,
hashes, negative controls, and the pending P100 status are in
[`docs/METAL_KERNEL_LAB.md`](docs/METAL_KERNEL_LAB.md).

## Run natively on Apple Silicon

```bash
uv sync --extra mlx
CODE_EMBEDDING_MODEL_PATH=/path/to/model \
CODE_EMBEDDING_MODEL_NAME=lfm25-code-mxfp4 \
code-embedding-serve --port 1235
```

This is a direct MLX OpenAI-compatible embeddings service; LM Studio is not involved.
The native bidirectional LFM2.5 body uses non-causal attention, centered short
convolutions, attention-mask mean pooling, and L2 normalization.

The patched MLX 0.32 compressed-QMM path can keep the calibrated MXFP4/MXFP8
weights packed while running the encoder graph and QMM accumulators in FP16:

```bash
CODE_EMBEDDING_QMM_DTYPE=float16 \
MLX_QMM_SHAPE_POLICY=lfm25_350m_fp16 \
code-embedding-serve --port 1235
```

This is distinct from the dense cache below: weights remain compressed and are
decoded inside the active Metal QMM. The policy is M4 Max-specific and requires
`patches/mlx-v0.32-active-qmm-native-epilogues.patch`.

For bulk ingestion on a memory-rich Mac, a calibrated MXFP4/MXFP8 artifact can
trade residency for speed by decoding its linears once into a BF16 cache:

```bash
CODE_EMBEDDING_DENSE_CACHE=bfloat16 \
MLX_GEMM_SHAPE_POLICY=lfm25_350m_dense \
code-embedding-serve --port 1235
```

The GEMM policy requires the separate pinned MLX patch below. It is opt-in and
specific to the measured 350M projection geometries on `applegpu_g16s`.

The Metal 4 MPP research path is packaged as a second patch applied after the
active-QMM patch:

```bash
git apply patches/mlx-v0.32-active-qmm-native-epilogues.patch
git apply patches/mlx-metal4-mpp-int4-layer.patch
```

It requires macOS 26.4 or newer and is deliberately not part of the default
runtime. The exact-shape full encoder is faster than BF16, but its current RTN
weights fail held-out retrieval and must be replaced by a P100-calibrated
payload before production acceptance.

See `docs/BENCHMARKS.md` for measured results and `docs/PUBLISHING.md` for the artifact
contract. `docs/METAL_KERNELS.md` defines the measured path toward fused mobile Metal
kernels. `docs/METAL_KERNEL_LAB.md` records the silicon-probed M4 experiments and
rejections. The corresponding clean MLX v0.32 patch is
`patches/mlx-v0.32-active-qmm-native-epilogues.patch`; it adds active simdgroup-QMM
tile controls, the measured 350M projection-shape policy, and experimental dual
gate/up SwiGLU and down-plus-residual primitives. It also includes the measured
FP16 projection policy and the bit-exact endpoint-barrier elimination. Apply it only to the pinned MLX
v0.32 source and retain the `libmlx.dylib` hash in benchmark receipts. The
decoded-cache Steel GEMM scheduler is independently packaged as
`patches/mlx-v0.32-lfm25-dense-gemm-policy.patch`.
Workbench code is MIT licensed. LFM2.5-derived model weights retain the LFM
Open License v1.0 and its attribution and commercial-use conditions.
