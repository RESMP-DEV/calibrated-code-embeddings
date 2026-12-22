# Metal 4 packed-tensor probe

This probe compares direct Metal Performance Primitives matrix paths on
Apple silicon:

- FP16 activations by FP16 weights to FP16 output;
- FP16 activations by signed INT4 weights to FP16 output;
- INT8 activations by signed INT4 weights to INT32 output.
- fused FP16 gate/up projections plus SwiGLU;
- fused signed-INT4 gate/up projections plus SwiGLU, both unscaled and with
  per-output symmetric scales at a compile-time input group size.

All paths use the same `matmul2d` tile and execution scope. The benchmark binds
real `MTLTensor` resources through a Metal 4 argument table, places them in a
residency set, alternates candidates, checks an exact all-ones result, and
reports median wall time per dispatch. The grouped path accumulates each K group
in FP32 cooperative registers, applies group-major FP16 scales, and writes one
FP16 SwiGLU result. The host validates all six outputs against the same bounded
input rather than accepting a timing-only pipeline.

Build and run on macOS 26.4 or newer:

```bash
build_dir=$(mktemp -d /tmp/mpp-bench.XXXXXX)
xcrun -sdk macosx metal -std=metal4.0 \
  -DMPP_TILE_M=64 -DMPP_TILE_N=32 -DMPP_SIMDGROUPS=2 \
  -DMPP_GROUP_SIZE=128 \
  -c experiments/metal4-mpp/mpp_projection_bench.metal \
  -o "$build_dir/bench.air"
xcrun -sdk macosx metallib "$build_dir/bench.air" \
  -o /tmp/mpp_tensor_probe.metallib
xcrun -sdk macosx clang -fobjc-arc -fblocks -fmodules \
  -mmacosx-version-min=26.4 \
  experiments/metal4-mpp/mpp_projection_bench.m \
  -framework Foundation -framework Metal -o "$build_dir/bench"
"$build_dir/bench" 384 1024 4608 64 32 2 128
```

The host currently loads `/tmp/mpp_tensor_probe.metallib` deliberately, making
each compiler variant explicit. `M`, `N`, and `K` must divide the selected
tiles; sub-byte K is a multiple of 32 and must divide the scale group. See
`benchmarks/metal-int4/metal4-mpp-g128-ffn-m4.json` for the current 350M
quality, crossover, hashes, and CUDA-calibration status.

The repository MLX patch also exposes a full 16-layer B=1..4,L=64 encoder
region and `metal4_int4_encoder_pooled`, which keeps final masked-mean pooling
and FP32 L2 normalization in the same MTL4 command buffer. Run the matched
end-to-end control with:

```bash
python experiments/metal4-mpp/benchmark_metal4_full_encoder.py \
  artifacts/LFM2.5-Encoder-350M-Code-Metal-INT4-G1024-Full-FakeQuant \
  --pooled-output
```

The harness rejects timings when its BF16 control exceeds the allowed envelope;
functional parity is recorded separately in
`benchmarks/metal4-mpp-encoder-pooled-parity-20260801.json`.

The retained full-encoder schedule also fuses the N32 SG4 combined gate/up
projection with SwiGLU through a BF16 threadgroup tile. It is enabled by default;
set `MLX_METAL4_FUSE_SWIGLU=0` only for the split-path negative control. See
`benchmarks/metal4-mpp-encoder-swiglu-fusion-20260801.json` for clean paired
timings, N64 and direct-token negative controls, parity, and confidence intervals.

Down projection is shape-aware: B=1 uses N8 SG4, while B=2..4 use N16 SG8.
Forced controls are available through `MLX_METAL4_DOWN_VARIANT` with
`n8_sg4`, `n8_sg8`, `n16_sg4`, `n16_sg8`, or `n32_sg8`.
