# Metal 4 packed-tensor probe

This probe compares three direct Metal Performance Primitives matrix paths on
Apple silicon:

- FP16 activations by FP16 weights to FP16 output;
- FP16 activations by signed INT4 weights to FP16 output;
- INT8 activations by signed INT4 weights to INT32 output.

All paths use the same `matmul2d` tile and execution scope. The benchmark binds
real `MTLTensor` resources through a Metal 4 argument table, places them in a
residency set, alternates candidates, checks an exact all-ones result, and
reports median wall time per dispatch. It intentionally excludes activation
quantization and output dequantization, so the integer result is an optimistic
lower bound for a deployable dynamic-quantized layer.

Build and run on macOS 26.4 or newer:

```bash
build_dir=$(mktemp -d /tmp/mpp-bench.XXXXXX)
xcrun -sdk macosx metal -std=metal4.0 \
  -DMPP_TILE_M=64 -DMPP_TILE_N=32 -DMPP_SIMDGROUPS=2 \
  -c experiments/metal4-mpp/mpp_projection_bench.metal \
  -o "$build_dir/bench.air"
xcrun -sdk macosx metallib "$build_dir/bench.air" \
  -o /tmp/mpp_tensor_probe.metallib
xcrun -sdk macosx clang -fobjc-arc -fblocks -fmodules \
  -mmacosx-version-min=26.4 \
  experiments/metal4-mpp/mpp_projection_bench.m \
  -framework Foundation -framework Metal -o "$build_dir/bench"
"$build_dir/bench" 384 1024 2560 64 32 2
```

The host currently loads `/tmp/mpp_tensor_probe.metallib` deliberately, making
each compiler variant explicit. `M`, `N`, and `K` must divide the selected
tiles; sub-byte K is a multiple of 32. See the benchmark receipt for the full
tile and projection sweep.
