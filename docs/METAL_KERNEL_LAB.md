# LFM2.5 Metal kernel lab notebook

This is the durable engineering record for making calibrated LFM2.5 encoder
inference faster than the matched BF16 control on Apple silicon. It records failed
paths as carefully as retained paths. A microbenchmark is evidence about one
primitive, not evidence that the full encoder or ingestion workload improved.

## Frozen test context

- Hardware: Apple M4 Max, 40-core GPU, Metal 4.
- OS and tools: macOS 26.6, Xcode 26.6, Metal compiler 32023.883.
- Runtime: MLX 0.32.0 and MLX-LM 0.31.3.
- MLX source oracle: tag `v0.32.0`, commit
  `7a1d4f5c12ac82f4b4d0a6e71538d89ca0605247`.
- Device architecture reported live by MLX: `applegpu_g16s`.
- Important correction: MLX 0.32.0 enables NAX only for generation 17 or newer
  (`Device::is_nax_available()`); the M4 Max is generation 16. Every accepted M4
  result must therefore exercise `fp_quantized.h`, not `fp_quantized_nax.h`.
- Current acceptance encoder: `LFM2.5-Encoder-350M-Code`, hidden width 1024,
  FFN width 4608, 16 layers. Sections explicitly labelled as earlier 230M
  measurements retain their original 2560-wide, 14-layer context.
- Controls: the immutable BF16 artifact and the retrieval-calibrated dynamic
  MXFP4/MXFP8 artifact. Pure MXFP4 is useful for isolating kernels but has already
  failed the retrieval-quality gate and cannot establish a production win.

The ingestion acceptance shapes are sequence lengths 128 and 384 with batches
1, 2, 4, 8, and 16. Timings must include `mx.eval`, exclude compilation warm-up,
and report medians from the same process and power state.

Projection and full-encoder measurements must run in separate fresh processes.
Running the complete projection sweep first raised subsequent encoder medians by
roughly 2x on this machine. The durable benchmark therefore defaults to
`--scope encoder`; use a second invocation with `--scope projection` for the
primitive sweep.

## What MLX 0.32.0 actually dispatches

The following is derived from the live device report and MLX source
(`device.cpp`, `quantized.cpp`, and `fp_quantized.h`), not API documentation.

1. `QuantizedMatmul::eval_gpu` flattens a row-contiguous non-batched input to
   `M = x.size() / K`. Encoder batch and token axes therefore become one GEMM M
   dimension; for sequence 384 and batch 8, `M=3072`.
2. A device-dependent `vector_limit` selects QMV below the threshold and QMM at
   or above it.
3. Transposed, non-batched QMM first enters `qmm_splitk`. Split-K is useful only
   while the M-by-N tile count is small; otherwise it falls back to ordinary QMM.
4. On this M4 Max, `is_nax_available()` is false. Transposed MXFP4/MXFP8 QMM
   therefore uses the simdgroup `fp_qmm_t` / `fp_qmm_t_impl` path.
5. The shipped active tile is `BM=32`, `BN=32`, `BK=32`, `WM=2`, `WN=2`.
   Its threadgroup is `32 * WM * WN = 128` threads.
6. Each threadgroup decodes one weight tile into threadgroup memory and consumes
   it with `BlockMMA` simdgroup matrix operations.
7. A different M tile repeats the weight decode. Increasing BM can improve reuse,
   but only if the corresponding SIMD layout and occupancy remain favorable.

This creates a concrete optimization hypothesis: search BM, BN, BK, WM, and WN
on the active simdgroup path, then compose the winning QMM schedule with native
FFN fusion. Reuse and occupancy cannot be inferred from tile area alone.

## Measurements before the MLX source change

The earlier matched 230M shape sweep showed the crossover clearly:

| Shape | BF16 | Dynamic MX | Dynamic/BF16 throughput |
|---|---:|---:|---:|
| 128 x 1 | 5.312 ms | 5.011 ms | 1.060x |
| 128 x 16 | 51.101 ms | 57.171 ms | 0.894x |
| 384 x 1 | 11.872 ms | 12.411 ms | 0.957x |
| 384 x 16 | 151.976 ms | 172.100 ms | 0.883x |

Thus quantization is already faster at the smallest query shape, while its
relative performance worsens as M grows. That contradicts a launch-overhead-only
explanation and is consistent with repeated tile dequantization or an inferior
large-M tile schedule.

## Rejected custom kernels

### Literal FFN megakernel

One dispatch performed native MXFP4 decode, `w1`, `w3`, SwiGLU, `w2`, and the
residual. It retained four tokens of the 2560-wide FFN intermediate in 20 KiB of
threadgroup memory. At 384 tokens, one FFN took 6.93 ms versus 1.23 ms through
native MLX. Scalar FP4 decode and scalar multiply-accumulate discarded the
native matrix path, so eliminated launches could not recover the lost matrix
throughput.

### Simdgroup-matrix gate/up fusion

A tiled kernel fused `w1`, `w3`, SiLU, and the elementwise product, then retained
native MLX MXFP4 for `w2`. Across all 14 layers it was 2.1-3.1x slower than native
MLX. End-to-end cosine was 0.99926-0.99973, so this was a performance rejection,
not a compilation failure. This prototype also did not use MLX's optimized
`BlockMMA` and loader implementation, so it does not reject native integration.

## Profiling and toolchain facts

- `mx.metal.start_capture()` successfully produced full BF16 and dynamic-MX
  `.gputrace` bundles for one 384-by-1 encoder pass.
- The captures were approximately 867 MiB and 966 MiB. They are intentionally
  not checked into Git.
- `xcrun xctrace export --toc` cannot export these GPU captures; it returns
  `Document Missing Template Error` with exit code 10. They must be inspected in
  Xcode's GPU debugger.
- Automated Xcode inspection was attempted, but the local computer-control pipe
  failed before application startup. This is a tooling limitation, not absence
  of a valid capture.
- Xcode can be present while its separately delivered Metal compiler component
  is absent. The symptom is `cannot execute tool 'metal' due to missing Metal
  Toolchain` even though `xcrun --find metal` returns a path.
- The repair on this machine was `xcodebuild -downloadComponent MetalToolchain`,
  which installed Metal Toolchain 17F109. Verification is
  `xcrun -sdk macosx metal --version`.

## Acceptance gates for every tile candidate

1. Low-level BF16 versus MXFP4/MXFP8 QMM across the exact current LFM projection
   shapes, including 1024-to-4608, 4608-to-1024, and 1024-to-1024.
2. Full 16-layer encoder latency for the frozen shape matrix.
3. Same-process A/B with compilation warm-up and synchronized `mx.eval`.
4. Numerical parity against the unmodified MLX quantized path.
5. Held-out retrieval metrics against BF16; a faster pure-MXFP4 artifact that
   already failed retrieval remains rejected.
6. Peak memory and sustained ingestion throughput, not only one hot iteration.
7. Retain a candidate only if it beats BF16 on the intended ingestion shapes;
   record shape-specific wins honestly rather than averaging away regressions.

## Experiment log

### Invalidated: BM128 / WM4 NAX QMM

This experiment did not alter the active M4 execution path. Its timing
differences are retained as a warning about run noise, not as scheduler evidence.

The first MLX source variant changes the transposed NAX QMM tile from
`BM64/WM2` to `BM128/WM4`, holding `BN64/BK64/WN2` constant. It is designed to
halve repeated weight-tile dequantization at large M while preserving the
per-SIMD output tile. It improved the controlled seven-shape geometric-mean
quantized/BF16 ratio from 1.0791 to 1.0648 and reduced the worst ratio from
1.1571 to 1.1282. It is a real improvement, but still fails the BF16 gate.

### Invalidated: BM256 / WM8 NAX QMM

This experiment also modified only the inactive NAX source on M4 and is not an
accepted result.

Doubling M reuse again was not monotonic. It produced a 1.0702 geometric mean
and 1.1547 worst ratio in the interleaved controlled run. Some narrow-output
projections improved, while larger threadgroups lost elsewhere. Reuse and
occupancy must both be search dimensions.

### Invalidated: constrained NAX Optuna search

The original study varied NAX-only environment controls. Because M4 reports
generation 16, those controls never changed its active kernel. The optimizer
therefore fitted thermal and run-order noise. Its receipts remain useful only as
an example of why kernel identity must be proved before black-box optimization.

The manual phase was replaced by a persistent Optuna TPE study over BM, BN, BK,
WM, and WN. Invalid thread counts, matrix fragment geometry, threadgroup memory,
and non-integral MXFP4/MXFP8 loader assignments are pruned before dispatch. Each
trial interleaves BF16 and dynamic-MX encoder passes, records all raw samples,
minimizes geometric-mean latency ratio, and supplies worst-shape regression as a
hard feasibility constraint.

The first 18 requested trials yielded 13 completed and five geometry-pruned
trials. No fixed tile was feasible. The best worst-case tile was
`BM64/BN128/BK64/WM2/WN8`: worst ratio 1.1267, geometric mean 1.0736. The best
geometric mean remained `BM128/BN64/BK64/WM4/WN2`: 1.0648 with worst ratio
1.1282. Even an oracle selecting the best observed tile per shape still lost
BF16 at 128x4, 128x16, 384x1, 384x4, 384x8, and 384x16. Fixed QMM tiling is
therefore insufficient by itself.

Optuna is appropriate for the initial conditional discrete search because each
objective evaluation is far more expensive than fitting the surrogate. BoTorch
or Ax becomes useful when the search expands to per-shape policies and multiple
continuous objectives. A CUDA GPU can fit that surrogate, but cannot evaluate a
Metal objective; M4 silicon remains authoritative.

### Active simdgroup QMM search

The corrected study parameterizes `fp_qmm_t_impl` in `fp_quantized.h` and embeds
BM, BN, BK, WM, and WN in each JIT kernel name. Eighteen requested Optuna trials
produced ten completed candidates and eight compile-time geometry prunes. The
best constrained candidate was `BM64/BN32/BK32/WM1/WN2`; the deliberately large
`BM128/WM8` control was substantially worse. This is direct evidence that the M4
path changed, not an inference from an environment variable.

A fresh nine-sample encoder sweep retained `BM64/BN32/BK32/WM1/WN2`. It beat
BF16 at 128x1 (7.835 versus 8.272 ms), but trailed at the other nine shapes. The
quantized/BF16 ratios ranged from 1.016 at 128x8 to 1.073 at 384x1. The tile is a
real improvement over stock quantized scheduling, but it does not pass the
full-encoder BF16 gate. The raw receipt is
`benchmarks/metal-tiles/mlx-0.32.0-active-bm64-bn32-wm1-stock-m4.json`.

### Native dual-accumulator simdgroup fusion

A real MLX primitive now stages the activation once, decodes `w1` and `w3` into
two threadgroup tiles, accumulates both with `BlockMMA`, and applies SwiGLU in
registers before one store. Isolated gate/up measurements improved by roughly
4-6% versus two stock 32x32 QMM calls, proving that the fusion can save work.

It did not compose with the tuned active tile. With the tuned ordinary QMM and a
32x32 fused tile, the full encoder was slower than leaving gate/up unfused.
Retiling the fused primitive to `BM64/BN32/BK32/WM1/WN2` remained slower: its
quantized/BF16 ratios were 1.019 at 128x1 and 1.028-1.096 elsewhere. Two decoded
weight tiles increase threadgroup storage and register pressure enough to erase
the saved activation load and launch. The receipts ending in
`native-dual-m4.json` and `native-dual64-m4.json` retain both rejections. The next
fusion candidate should target a different boundary (notably `w2` plus residual)
or reduce dual-tile residency rather than merely enlarging BM.

Correctness was checked directly against the unfused quantized model at 128x1,
128x4, 384x1, and 384x4. Full-encoder cosine was 0.99968-0.99973; the nonzero
differences come from applying the fused epilogue before BF16 rounding. The
receipt is `benchmarks/metal-tiles/mlx-0.32.0-native-dual-parity-m4.json`. This
passes the experimental numerical gate but does not override the performance
rejection or the still-required held-out retrieval gate.

The exact native source changes are retained as
`patches/mlx-v0.32-active-qmm-native-epilogues.patch`. `git apply --check` passes
against the pinned upstream v0.32.0 commit. The patch intentionally excludes
every invalidated NAX experiment.

### Native down projection plus residual epilogue

The next native primitive keeps the `w2` accumulators live and adds the residual
through the existing `BlockMMA` epilogue before one final store. Direct layer-0
`w2` measurements showed the intended small gain once the flattened row count
was large: roughly 1-3% at 1024-6144 rows, with a larger regression at 128 rows.

That primitive did not improve the full encoder. A 1024-row threshold and an
always-fused policy were both approximately flat to 1.6% slower in interleaved
same-process A/B. Caching the Python fast-function lookups did not recover the
loss. The fused arithmetic is numerically valid, but the custom primitive and
scheduling overhead is larger than the elementwise add it removes. It remains
an opt-in experiment under `CODE_EMBEDDING_MEGAKERNEL=native-residual`, not an
accepted production policy. The separate-process control receipts end in
`residual-base-m4.json` and `native-residual1024-m4.json`.

### Per-shape active-QMM searches

A fixed tile hides real shape specialization. Three 40-trial searches over the
active simdgroup kernel found different best schedules:

| Shape | Best BM/BN/BK/WM/WN | Quantized/BF16 latency |
|---|---|---:|
| 128 x 4 | 64/32/32/1/4 | 1.0499x |
| 384 x 1 | 32/32/32/2/1 | 1.0427x |
| 384 x 16 | 64/64/32/1/4 | 1.0319x |

The searches narrow the gap but do not beat BF16. They also establish that the
next scheduler must see projection geometry as well as flattened M: a single
global environment tile cannot be optimal for the 512-, 1024-, 3072-, and
4608-wide projections in this encoder. The receipts are the three
`optuna-active-*.json` files under `benchmarks/metal-tiles/`.

### Projection-geometry shape policy

The follow-up sweep round-robins five valid active-QMM tiles within every trial
across seven representative FFN, convolution, and attention projections. This
was necessary because the first sequential sweep became thermally bimodal and
produced a false 60% outlier. That invalid receipt is retained with
`sequential-invalid` in its name; it must not be used for scheduler decisions.

The corrected sweep showed a 0.9725 geometric-mean oracle latency relative to
the retained fixed `BM64/BN32/BK32/WM1/WN2` tile across 35 projection/row
combinations. The selected tile depends on flattened M, N, K, and sometimes MX
mode. An opt-in backend policy, `MLX_QMM_SHAPE_POLICY=lfm25_350m`, encodes the
measured exact 350M geometries while leaving unmeasured shapes on the retained
fixed tile.

In a fresh full-encoder run the policy reduced quantized latency from 26.002 to
25.348 ms at 128-by-4 and from 20.566 to 19.843 ms at 384-by-1, improvements of
2.5% and 3.5%. The corresponding quantized/BF16 ratios improved from 1.0744 to
1.0479 and from 1.0747 to 1.0305. Other shapes were roughly flat to 0.8% faster,
apart from noise-level regressions at shapes whose flattened M was not changed.
This policy is retained as a real kernel-scheduling improvement, but it still
does not pass the all-shape BF16 gate. The control and policy receipts end in
`projection-policy-control-m4.json` and
`projection-policy-lfm25-350m-m4.json`; both hash the policy backend as
`14d5f520002cdce099f6aa5d7c7d87c99172c592c785f86449d9e665fe1b6c04`.

### Rejected E8M0 SIMD scale sharing

Adjacent lanes decode weights with a shared E8M0 block scale, so broadcasting a
single decoded scale looked like a cheap way to remove redundant loads and
conversions. A first implementation used `simd_broadcast` with a lane-dependent
source index. Metal requires that source index to be uniform; the kernel ran but
corrupted the full-encoder result. This is an important correctness trap.

Replacing it with `simd_shuffle` restored projection and full-encoder parity,
but made most shapes slower. The shuffle cost exceeded the saved scale work;
only the hottest 384-by-16 result moved in the favorable direction, which was
not enough to retain the change. The source was reverted, and rebuilding
returned `libmlx.dylib` to SHA-256
`513c2fa5e615c027016a0a5292ab65cf53b0864e4fd1fd5f2048c1948e760068`.
Both failed receipts remain in `benchmarks/metal-tiles/` so this path is not
rediscovered without its correctness and performance history.

### Stacked native gate/up dispatch

Compatible `w1` and `w3` packed weights and scales were concatenated so native
MLX QMM could issue one 5120-output projection, split it, apply SwiGLU, and
retain native quantized `w2`. Twelve of fourteen dynamic-MX FFNs were compatible;
the other two used different MXFP4/MXFP8 modes for gate and up. Stacked and
unstacked outputs were bit-identical at 384x4 (`max_abs=0`, `mean_abs=0`).

This did not improve throughput. Representative stock versus stacked quantized
medians were 4.979 versus 5.013 ms at 128x1, 44.128 versus 44.675 ms at 384x4,
and 174.253 versus 179.836 ms at 384x16. One larger QMM dispatch does not make
different N tiles share activation loads; a useful fusion needs a dual-accumulator
kernel with an actual fused epilogue.

### FP16 weight staging inside NAX

This historical experiment modified an inactive M4 source path and is therefore
invalidated; the small timing differences below are run noise.

MLX normally decodes MXFP4/MXFP8 weight tiles into threadgroup `bfloat`. Changing
the `fp_qmm_t_nax` staging type to `half` compiled and ran, but produced no useful
speedup. Representative stock versus half-stage quantized medians were 4.979
versus 4.956 ms at 128x1, 44.128 versus 44.535 ms at 384x4, and 174.253 versus
174.353 ms at 384x16. This path is rejected pending no further work; the tiny
differences are within run-to-run variation.

### Invalidated custom NAX probe

The NAX JIT preamble and `QuantizedBlockLoader` compiled, and the loader alone
was bit-exact against `mx.dequantize`. The matrix operation then produced
nonsensical output. The live `applegpu_g16s` discovery explains the result: this
M4 does not support the NAX path MLX was asked to execute. The failure does not
establish a generic `mx.fast.metal_kernel` ABI problem and must not be used to
reject custom kernels. It does establish a stricter rule: prove the runtime's
device feature predicate before directly invoking a private Metal primitive.

Native MLX backend integration remains the acceptance path for the current
dual-accumulator work because it provides the exact optimized `BlockMMA` loaders,
JIT specialization, and command-encoder dispatch used by the real simdgroup QMM.

### Rejected direct-register weight decode

The active non-NAX QMM was modified to decode compressed weights directly into
`BlockMMA` register fragments for `WM=1`, bypassing threadgroup weight storage,
the barrier, and the reload. Both the naive implementation and an optimized
version that hoisted E8M0 scales and shared packed FP4 bytes across paired lanes
were bit-exact against the staged kernel. They were decisively slower: isolated
FP4 projections regressed by 20-51%, and MXFP8 also regressed end to end. The
coalesced threadgroup loader is worth more than the removed synchronization on
this silicon. The `direct-register*.json` receipts retain the negative result.

### Rejected FP4 decode rewrites

A 16-entry constant lookup for E2M1 values and a branchless inline bit
reconstruction were both bit-exact. The lookup showed small favorable movements
at a few middle shapes but was thermally unstable at the largest shape; the
inline reconstruction was neutral to slower. Neither survived the full-encoder
gate. `mlx-0.32.0-active-fp4-lut-m4.json` is retained as a thermally invalid
large-shape receipt and must not be used as evidence of a win.

### Calibrated dense cache and shape-aware GEMM

The compressed artifact can now opt into a decoded dense cache with
`CODE_EMBEDDING_DENSE_CACHE=bfloat16`. The on-disk source remains the calibrated
mixed MXFP4/MXFP8 model; 92 quantized linears are decoded once at load time.
This is deliberately a resident-memory-for-throughput trade, not a claim that
the compressed QMM itself became faster.

Probing MLX 0.32.0 exposed a coarse scheduler boundary: `applegpu_g16s` is
classified as a medium device, so every regular BF16 GEMM starts from the same
`BM64/BN64/BK16/WM2/WN2` tile. Round-robin exact-geometry sweeps found large,
bit-exact isolated improvements from alternate Steel tiles, including 13% for
`M=128,N=4608,K=1024`, 19% for `M=384,N=3072,K=1024`, and 14% for
`M=512,N=4608,K=1024`. The opt-in MLX patch
`mlx-v0.32-lfm25-dense-gemm-policy.patch` adds manual tile probes and the
`MLX_GEMM_SHAPE_POLICY=lfm25_350m_dense` policy. Unmeasured geometries retain
the stock scheduler.

An 11-sample, alternating-order full-encoder run placed the cache plus policy
below the BF16 artifact at all ten measured shapes. Ratios ranged from 0.9472
at 128-by-1 to 0.9997 at 384-by-8. The latter is statistical parity, so the
current result is an all-shape point-estimate win, not yet a universal speedup
claim. Cache output remained aligned with native quantized execution: cosine
was 0.999885 at 128-by-1 and effectively exact at 384-by-16. The reproducible receipt is
`benchmarks/metal-tiles/mlx-0.32.0-dense-cache-policy-m4.json`; it pins both MLX
binary hashes. This result changes the next kernel target: retain compressed
storage, but make the native QMM approach the tuned dense path without paying
for a permanent BF16 cache.

### Larger QMM M-tile reuse

`BM=128` and `BM=256` active-QMM tiles were probed to reuse each decoded weight
tile across more activation rows. Across gate and down projections at flattened
M values 128, 512, 1024, 2048, and 6144, the retained `BM=64` tile remained best
in 9 of 10 geometry/row groups. A `BM=128/WM=4` down-projection result at M=128
moved from noise-level in one run to a 17.7% isolated improvement in a hotter
run, so it is not stable enough to retain. `BM=256` consistently lost occupancy.
The receipt is `mlx-0.32.0-active-large-bm-reuse-m4.json`. Larger M tiles do not
solve repeated decode generally; the next true-QMM attempt needs cross-tile or
cross-projection reuse without multiplying per-thread accumulator pressure.

### Native FP16 QMM and endpoint-fence elimination

Casting the quantized model with `model.set_dtype(mx.float16)` leaves its packed
MXFP4/MXFP8 weights and E8M0 scales intact while moving the residual graph and
active QMM arithmetic to FP16. It is therefore a true compressed-QMM path, not
the decoded dense cache. A projection-geometry sweep required a separate
`MLX_QMM_SHAPE_POLICY=lfm25_350m_fp16`; reusing the BF16-oriented policy lost as
much as 5.5% at a measured large shape.

The most useful lower-level finding was in the aligned transposed-QMM loop. The
stock loop fences threadgroup memory before the first cooperative load and again
after the last MMA, even though no earlier MMA can race with the first load and
the final accumulator is already register-resident. A compile-time kernel variant
removes only those two endpoint barriers while retaining both fences between K
tiles. Same-process alternating A/B measurement found the trimmed kernel 1.0-4.3%
faster than the otherwise identical FP16-QMM path over eight encoder shapes. The
outputs were bit-exact at the largest `384 x 16` shape (`max_abs=0`). It moved the
`384 x 8` point estimate from 1.0052x to 0.9786x BF16 latency in the controlled
A/B run. At `384 x 16`, it improved 1.0397x to 1.0224x but did not beat BF16.

This experiment also established several rejection boundaries:

- optimizing a single named 1024-by-1024 MXFP4 projection overfit a dispatch key
  shared by convolution and attention layers and regressed the full encoder;
- one global QMM tile was inferior to projection-aware scheduling at every large
  shape tested;
- BF16 graph boundaries around FP16 QMM inserted 184 casts and erased the gain;
- stacked gate/up, residual fusion, a one-buffer dual loader, direct-register
  decode, and direct E8M0 half construction were neutral or slower;
- an FP4 constant lookup helped only the 3,072-row case and is selected there
  only by the FP16 policy; forcing it at 6,144 rows regressed.

A follow-up packed-byte specialization reconstructs both FP4 nibbles as one
`half2`, applies the shared E8M0 scale vectorially, and emits one threadgroup
store. It was bit-exact and 0.25-0.93% faster than scalar decode at all four
large shapes tested. The policy retains it except at 3,072 rows, where the
constant LUT remains stronger. In the controlled run, the half2 path narrowed
the 6,144-row result from 1.0223x to 1.0128x BF16 latency. Replacing the
inter-tile threadgroup-memory fence with an execution-only barrier was also
bit-exact, but ranged from a 0.3% improvement to a 1.1% regression and was
rejected.

Cross-projection activation reuse was then tested in MLX itself. A raw dual K/V
kernel sharing one activation tile was bit-exact and up to 1.5% faster than two
isolated QMM calls. At full-encoder scale it ranged from a 1.6% win to a 0.8%
loss depending on the resident BF16 control and thermal schedule, so it is not
retained. A raw dual FFN gate/up projection was 3.6% faster in isolation, but
returning `[gate | up]` made both split views non-row-contiguous and forced large
copies before SiLU and `w2`. A planar `[2, ..., N]` result remained slower because
MLX slicing did not preserve the row-contiguous contract consumed by QMM.

The existing in-register dual-QMM SwiGLU avoids those copies and reached a 5.2%
isolated projection win after endpoint-fence elimination. It still made the
384-by-16 encoder 2.2% slower than ordinary compressed QMM. The custom primitive
breaks enough whole-graph scheduling and fusion to erase its local arithmetic
win. Its output also cannot be bit-exact with MLX's separately compiled FP16
SiLU graph; tested one-, two-, and three-round epilogues all drifted. Do not
retry cross-projection fusion as a custom primitive without either native
multi-output contiguous arrays or a graph-compiler fusion that preserves the
surrounding schedule.

Graph-level scheduling probes did not close the final large-row gap. Splitting
384-by-16 into two 384-by-8 calls was exact but 1.34% slower than one quantized
call. Whole-body `mx.compile` was also exact and improved quantized latency by
0.45%, but improved the BF16 control by 0.81%, worsening the relative result.
Compiling or materializing each encoder layer separately added 0.2-1.3%.
The retained 384-by-16 result therefore varies from statistical parity to a
roughly 2% miss with sustained heat; it is not yet a repeatable BF16 win. The
next experiment must use GPU counters and a controlled thermal protocol rather
than another graph wrapper.

The large-batch miss is now narrower and better localized. Further work should
target inter-tile load/MMA overlap or projection-specific dispatch identity, not
repeat global tile search or add graph-level casts.

### Paired Metal trace and runtime-coherency finding

The next measurement used one process, loaded both models, warmed both paths,
and alternated three BF16/QMM blocks separated by 750 ms. Metal System Trace
showed essentially the same 56 command buffers per evaluation for both paths;
the remaining difference was GPU service inside recurring projection buffers,
not excess command-buffer submission. Apple's `Metal GPU Counters` profile was
rejected by the M4 Max driver, so no occupancy, cache-hit, or bandwidth number
is inferred from unavailable counters.

This experiment also exposed a runtime-coherency trap. A first paired trace
measured QMM 5-8% slower. Rebuilding and copying `core`, `libmlx.dylib`, and
`mlx.metallib` together changed the same retained source to repeatable parity or
a narrow win. The old metallib was not hashed before replacement, so the exact
stale component cannot be proven; the evidence supports an incoherent runtime
or shader-cache artifact rather than a source-level regression. Future kernel
receipts must fingerprint all three runtime files, not just the Python extension
and dylib.

With the synchronized runtime, the three 384-by-16 block medians were
266.86/266.72, 267.80/267.03, and 267.07/266.04 ms for BF16/QMM. The aggregate
point estimate is 0.9976x BF16 wall latency. Target-process Metal GPU service is
0.9979x BF16 across the same blocks. This is a measured 0.24% wall-clock win,
but it is deliberately described as narrow because the shared GPU still had
WindowServer, Discord, iTerm2, and Node activity.

A same-build follow-up that encoded FP4 signs directly in the reconstructed
`half2` bit pattern was bit-exact but about 0.4% slower, so the existing vector
`select` decoder remains retained. Full hashes, block measurements, GPU service,
command-buffer counts, and profiling limitations are in
`benchmarks/metal-tiles/mlx-0.32.0-fp16-paired-metal-trace-m4.json`.

### Sustained-load and overlap probes

Longer continuous pairing changed the acceptance target. The retained policy is
at parity or narrowly faster while cool, but its late-window ratio moves from
1.0036x BF16 near the start of a sustained session to roughly 1.0252x after
several back-to-back full-model searches. All 16 layers remain individually at
or below BF16 latency when materialized one at a time, so the residual loss is
an uninterrupted-graph thermal/scheduling interaction rather than one uniformly
slow layer.

The projection-aware policy remains decisive. Four global tiles ended between
1.0092x and 1.0674x BF16 under continuous load. Forcing BK64 after the policy
was also worse than the adjacent BK32 control. A globally forced FP4 LUT reduced
one hot gap but did not cross BF16 and retained its cold regression.

Two FP8 vector loaders demonstrate why isolated kernel results are insufficient.
Paired-byte `half2` decode was bit-exact and moved a full-encoder alternating
sweep by 0.10-0.24%, but did not remain favorable at hot 6144-row operation.
Four-byte `half4` decode was exact and 1.0-5.4% faster on every representative
isolated FP8 projection, yet lost about 1% in two sustained full-model brackets
while the scalar control between them won by 0.8%. It is rejected rather than
being selected from the attractive isolated numbers.

A weight-only double buffer then issued decoded tile `k+1` before the MMA for
tile `k`, while retaining a single activation tile. It was 1.39% slower at 6144
rows and failed exact parity (`cosine=0.999658`). Ordinary Metal threadgroup
loads plus a later barrier do not establish safe asynchronous-copy semantics on
this AGX path. A future megakernel must use true warp specialization or an
explicitly supported asynchronous primitive and prove the synchronization
contract before performance is considered.

The benchmark receipt now fingerprints `mlx.metallib` in addition to the Python
extension and `libmlx.dylib`; shader/runtime coherency is part of every future
acceptance record. Full sustained measurements and rejected variants are in
`benchmarks/metal-tiles/mlx-0.32.0-sustained-qmm-metal-probes-m4.json`.

### Metal 4 packed tensor operations

The macOS 26.6 / Xcode 26.6 toolchain exposes Metal Performance Primitives
`matmul2d` operations for `half x int4b_format` and `int8_t x int4b_format`.
This was probed end to end rather than inferred from the headers. A Metal 4
kernel compiled with the required sub-byte `K` multiple of 32, its pipeline was
created on the Apple M4 Max with a 32-wide execution width and zero static
threadgroup memory, and an all-ones `half x INT4` multiplication produced the
exact expected result. The host uses `MTL4ArgumentTable`, `gpuResourceID`, and a
residency set, following the actual tensor binding contract.

The live device reports Apple families 7, 8, and 9 plus Metal 4, but not Apple
family 10. A subprocess-isolated API probe attempted raw `MTLTensorDataType`
values 139 through 180. Only signed INT4 (143) and unsigned INT4 (144) were
accepted. Every undeclared adjacent value was rejected by tensor validation, so
there is no hidden E2M1 or UE8M0 tensor resource in this installed runtime.

Native packed tensors remove the software decoder but do not produce an M4
throughput win. Eleven matched tile/scope combinations were tested at
`M=384,K=1024,N=2560`. The best packed ratio was 1.0029x FP16 at `64x64` with
two SIMD groups in that sweep; the `64x32` two-group policy gave the best FP16
absolute time and placed packed INT4 0.77% behind. Across full FFN geometries
and `M=128` through 6144, `half x INT4` ranged from 1.0014x to 1.0379x FP16.

`INT8 x INT4 -> INT32` was also rejected. At the `64x32` two-group tile it was
3.4-3.7% slower than FP16 at 384 rows and 3.9-4.1% slower at 6144 rows, before
including activation quantization or output dequantization. The M4 MPP
sub-byte branch is therefore closed unless a future OS/compiler exposes a
different block-scaled primitive or changes the generated implementation.
Reproducible sources live in `experiments/metal4-mpp/`; the complete contract,
tile, shape, repeatability, version, and hash receipt is
`benchmarks/metal-tiles/metal4-mpp-packed-tensor-m4.json`.

### Reopened: grouped signed INT4 gate/up plus SwiGLU

The unscaled conclusion above does not cover a complete FFN block. Metal 4 can
run two packed signed-INT4 MPP matmuls into cooperative tensors, retain both
results in registers, apply per-output symmetric scales, evaluate SwiGLU, and
store once. The retained kernel does exactly that. It uses FP32 cooperative
accumulators across K groups and converts only the final activation to FP16.
The installed compiler contract differs from early sample text: cooperative
tensors expose `is_valid_element`, `get`, `set`, and `get_extent`; neither
`get_mask` nor `extents()` exists. A cooperative-tensor store also requires the
source and destination element type to match, so the FP32 accumulator needs an
explicit cooperative FP16 conversion before store.

At the real 350M geometry `K=1024,N=4608`, group 128 is the current Pareto
point. A same-turn live curve against MLX BF16 `silu(w1(x))*w3(x)` measured:

| flattened rows | Metal grouped INT4 | MLX BF16 | ratio |
|---:|---:|---:|---:|
| 64 | 0.1358 ms | 0.6329 ms | 0.2145x |
| 128 | 0.2565 ms | 0.6916 ms | 0.3708x |
| 256 | 0.4771 ms | 0.5612 ms | 0.8501x |
| 384 | 0.7638 ms | 0.7905 ms | 0.9663x |
| 512 | 1.2250 ms | 0.9477 ms | 1.2926x |
| 1024 | 2.5340 ms | 1.6577 ms | 1.5286x |
| 2048 | 5.3879 ms | 3.0616 ms | 1.7598x |
| 6144 | 16.9830 ms | 10.2347 ms | 1.6593x |

This is a conditional dispatch result, not a universal INT4 win. The native
path is retained only for flattened `M <= 384`; BF16 remains the fallback from
512 rows upward. At 64 and 128 rows the margin is large, while at 384 it is only
3.4%, so end-to-end integration must include dispatch, tensor binding, and
batching overhead before accepting the boundary.

Quality is also conditional. Symmetric RTN over all 16 FFN gate/up pairs failed
badly. On the matched 512-row control, BF16 MRR was 0.102191, all-layer group-32
was 0.077096, and all-layer group-128 was 0.073518. Retrieval-sensitivity
narrowing was monotonic but four pairs still reached only 0.092868. The least
sensitive complete pair, layer 10, is the viable calibration target. Its
group-128 4,096-row result was 0.400854 MRR versus BF16 0.409146, a 2.03%
relative loss. Python remained effectively flat, while C++, Java, and
JavaScript accounted for most of the loss. Mean embedding cosine alone was not
a sufficient acceptance metric.

`code-embedding-metal-int4` now emits two explicitly different artifacts: a
dense dequantized checkpoint for honest MLX retrieval testing and a K-major
two's-complement nibble payload with group-major FP16 scales for MTLTensor. The
P100-only `code-embedding-metal-int4-calibrate` captures activation Hessians in
FP16, performs block GPTQ with symmetric scale search, and refuses execution
unless the live device is exactly `sm_60`, CUDA is below 13, PyTorch is 2.13.x,
and the wheel contains `sm_60` code. The local compute host remained unreachable
after Wake-on-LAN, and live Prime inventory contained no P100, so calibrated
quality is not claimed yet. The complete retained receipt is
`benchmarks/metal-int4/metal4-mpp-g128-ffn-m4.json`.

### Complete Metal 4 FFN integration: kernel win, encoder loss

The grouped gate/up result was then integrated into an actual MLX primitive.
`MTLBuffer.newTensorWithDescriptor:offset:error:` provides a zero-copy tensor
view over MLX allocations, including BF16 and signed INT4. Residency remains
mandatory: omitting the residency set completed without an API error but
returned all zeros. A residency set containing the backing buffers is
sufficient; the tensor wrapper objects do not also need to be resident.

The complete primitive now encodes two operations into one Metal 4 command
buffer: grouped signed-INT4 gate/up plus fused SwiGLU, followed by a BF16 down
projection and residual addition. Mutable submission state is pooled only after
Metal 4 completion: argument tables, residency sets, command allocators, static
weight tensor views, and the intermediate BF16 workspace. A shared event uses
monotonically increasing values. Caching bindings by temporary/output address
was rejected because retaining the tensor also retained the MLX allocation,
prevented allocator reuse, and increased latency from roughly 0.55 to 0.74 ms.

The down projection required an independent tile search. The winning M=64
schedule is `tileM=64,tileN=16,execution_simdgroups=8`; the earlier 64-by-64
four-group schedule left the full primitive around 0.52-0.54 ms. The retained
schedule produced the following randomized paired result over 40 rounds of 100
evaluations:

| path | median latency |
|---|---:|
| Metal 4 INT4 gate/up + BF16 down | 0.4245 ms |
| MLX BF16 complete FFN | 0.4838 ms |

The median paired ratio is 0.8857x, or an 11.43% FFN speedup. A 20,000-resample
bootstrap interval for the median ratio is 0.8493-0.9023, entirely below
parity. Stress-input output parity was cosine 0.999987, maximum absolute error
0.03125, and mean absolute error 0.001477. This proves the mixed INT4/BF16
arithmetic can beat BF16 at the complete-FFN boundary on M4 Max.

It does **not** yet prove a production encoder win. Replacing layer 10 behind
an opt-in wrapper and alternating both paths inside the same loaded encoder gave
6.0010 ms native versus 5.6723 ms dense BF16. The paired ratio was 1.0594x with
a 95% bootstrap interval of 1.0555-1.0631. Full-encoder parity remained high
(cosine 0.999898), but the Metal 4 path was 5.94% slower. Dense MLX amortizes
its legacy command submission across the graph; the native primitive ends the
legacy encoder, crosses to a distinct Metal 4 queue, and waits before the next
layer. The isolated FFN control includes a submission boundary for both paths,
while the full encoder exposes this asymmetric bridge cost.

The bridge cannot be bypassed through the legacy compute encoder on the tested
runtime. Two silicon probes bound tensor arguments using (1) each tensor's
`gpuResourceID` as inline bytes and (2) its backing `MTLBuffer`; both dispatched
without a command-buffer error but returned zero instead of 0.731059. Runtime
selector enumeration exposed no tensor or generic resource-ID binding method
on `MTLComputeCommandEncoder`. Metal 4 argument tables remain the only working
MPP tensor binding path observed here.

Rejected neighboring variants are important:

- two SIMD groups on the BF16 down projection regressed the complete FFN to
  roughly 0.70 ms; eight groups were required;
- down tile widths 128 and 64 were slower, width 32 reached about 0.459 ms,
  width 16 won, and width 8 did not improve further;
- naïve group-128 RTN INT4 for the down projection required 36 scaled reduction
  groups and regressed the complete primitive to about 0.72 ms, so BF16 down is
  retained until calibrated quantization and a better reduction kernel exist;
- reusing 64-row tiles at M=128, 256, and 384 produced native/BF16 ratios of
  1.1494, 1.2100, and 1.2226; a 128-row specialization at M=128 was worse at
  1.5038. The callable production wrapper therefore dispatches natively only at
  exactly 64 flattened rows.

Reproduction sources are `experiments/metal4-mpp/benchmark_metal4_ffn.py`,
`experiments/metal4-mpp/benchmark_metal4_encoder.py`, and
`experiments/metal4-mpp/legacy_tensor_binding_probe.m`. The machine-readable
acceptance and negative-control receipt is
`benchmarks/metal4-mpp-ffn-20260801.json`. The next optimization boundary is a
larger Metal 4 region (at least an entire encoder layer) or a future MLX Metal 4
submission backend; another isolated FFN wrapper cannot remove the measured
queue tax.

That larger-region probe was subsequently implemented for the fixed layer-10
attention path. One Metal 4 command buffer now performs operator RMSNorm, one
K-major fused QKV BF16 MPP projection, per-head Q/K RMSNorm and nontraditional
RoPE, 16-query-head/8-KV-head grouped-query attention, BF16 output projection,
residual plus FFN RMSNorm, calibrated INT4 gate/up SwiGLU, and BF16 down plus
residual. The working attention layout required both QKV and output weights to
be physically transposed into K-major storage; using ordinary N-by-K storage
produced cosine 0.844 despite correct tensor extents.

After the layout correction, the complete native layer reached cosine
0.999994 versus dense BF16 and measured 0.5288 ms versus 0.5438 ms, a 2.4%
isolated layer win. The full encoder nevertheless remained slower: 5.9456 ms
native versus 5.6292 ms BF16, ratio 1.0563x with a 95% paired bootstrap interval
of 1.0527-1.0611. Batching independent fixed-length sequences in one submission
also failed to cross over: native/dense layer ratios were 1.0431x at B=2 and
1.1720x at B=4. The MPP gate/up schedule loses efficiency as flattened rows
grow, while the BF16 control becomes more efficient.

The decisive conclusion is therefore narrower than “fuse a layer.” Any region
that returns to MLX's legacy queue still pays roughly the same end-to-end tax.
The next viable boundary must cover multiple contiguous encoder layers, or MLX
itself must acquire a Metal 4 submission backend. The fixed attention-layer
primitive remains an opt-in research path (`CODE_EMBEDDING_METAL4_INT4=layer`),
not a production dispatch.

## Heterogeneous FP64 side finding

The live B550 box currently exposes an RX 5700 and RTX 3090 Ti; no P100 is
physically visible. A real ROCm 7.14 / PyTorch 2.12 matrix benchmark measured the
RX 5700 at a stable 0.522-0.524 TFLOP/s FP64 for square GEMMs of size 2048, 4096,
and 6144. Its FP32 result was 4.69-4.91 TFLOP/s in the same harness.

The historically installed NVIDIA environment was PyTorch 2.13 with CUDA 13 and
is excluded from new work; it is not an accepted benchmark or build lane.
NVIDIA's CUDA 13 release notes confirm that offline compilation
and library support for Pascal was removed at 13.0. The repository now pins
PyTorch to 2.13.0 from the official CUDA 12.6 index. Direct inspection of the
official wheel's `libtorch_cuda.so` found explicit
`compute_60,code=sm_60`; Pascal support is present in the binary, not merely in
documentation. Every CUDA training, calibration, distillation, and benchmark
entry point fails closed when `torch.version.cuda >= 13`, the PyTorch version is
not 2.13.x, or the wheel's compiled architecture list omits `sm_60`.
The binary hash, wheel hash, size, and embedded gencode string are retained in
`benchmarks/cuda/pytorch-2.13.0-cu126-pascal-probe.json`.

The dependency audit is not perfectly clean. OSV reports a macOS
Unicode-normalization sdist-packaging issue in setuptools 81, while PyTorch
2.13.0 requires setuptools below 82. The repository does not build untrusted
source distributions. This is an explicit compatibility waiver, not a claim
that no advisory exists. The PyTorch advisory present in 2.12.1 is removed while
retaining CUDA 12.6 and Pascal code.

The target split is deliberate:

- P100 (`sm_60`) owns coarse, separable FP64 surrogate/optimizer stages under
  CUDA 12.6. All new CUDA environments must stay below CUDA 13. It is accepted
  by the compatibility probe when BF16 is not needed.
- RTX 3090 Ti owns BF16 model execution and CUDA kernel work. A P100 is rejected
  for these stages because it does not report native BF16 support.
- `CUDA_HOME` must point at an explicit 12.6 toolkit when compiling extensions;
  never rely on `/usr/local/cuda`. Live B550 has `/usr/local/cuda-12.6` as well
  as the incompatible default CUDA 13.1 toolkit. A remembered P100 installation
  at `/usr/local/cuda-12.8` must be rebuilt or explicitly treated as a separate
  supported 12.x lane before use.

At the latest probe B550 exposed only one RTX 3090 Ti, while the `gpu` host timed
out during SSH banner exchange, so no P100 execution claim is made yet. When the
P100s become visible, record `nvidia-smi`, compute capability, PyTorch/CUDA
versions, and a complete FP64 objective fit before accepting the lane.

Cross-vendor RX-to-NVIDIA offload is not automatically beneficial: without
direct P2P it adds host-staged PCIe copies and synchronization, so an FP64 phase
must be separable and large enough to amortize transfer. Probe the live topology
and benchmark the complete pipeline before retaining it.

## Single-submission 16-layer encoder result

The queue-tax hypothesis was confirmed by extending the Metal 4 region across
all 16 LFM2.5 encoder layers and the final embedding RMSNorm. One MTL4 command
buffer now owns every intermediate and returns to MLX only after the complete
body. Operator projections and the down projection remain BF16 MPP operations;
the two FFN input projections are interleaved into one signed-INT4 matrix and
one MPP pass, followed by a pointwise SwiGLU kernel. This removes the legacy
queue crossing between layers and halves the repeated gate/up submissions.

GPU counter sampling identified the original group-128 gate/up projection as
the dominant stage (about 47% of measured ticks), with the BF16 down projection
next (about 22%). Combining gate/up reduced the complete body from about 7.1 ms
to 6.2 ms. Coarsening the FFN scale granularity then reduced MPP passes: group
256 reached roughly 1.075x whole-encoder BF16, while group 1024 reduced the
combined gate/up to one pass and reached parity. Quantizing operator projections
or the down projection remained slower and materially reduced parity, so both
are rejected.

At group 1024, the decisive silicon variable was output tile width. Randomized
paired `10 x 20` screening produced whole-encoder ratios of 0.99155 for N32,
1.00497 for N64, and 1.05225 for N128. The N32 confirmation run used `40 x 20`
paired trials: the complete fused body measured 5.54923 ms versus 5.65603 ms
BF16, ratio 0.98105 with 95% bootstrap interval 0.97536-0.98484. The complete
encoder measured 5.60821 ms versus 5.67565 ms BF16, ratio 0.98750 with interval
0.98244-0.99330. Output parity was cosine 0.999820, maximum absolute error 0.25,
and mean absolute error 0.012279. The kernel-level speed claim therefore passes
for the exact `B=1,L=64,H=1024` shape on M4 Max.

A follow-up occupancy sweep kept the N32 tile and compared two, four, and eight
SIMD groups while independently screening N16/SG4, N16/SG8, and N32/SG8 down
projections. N16/SG8 remained the down winner. In clean `60 x 20` confirmation,
gate SG4 measured 0.97427x whole BF16 with 95% interval 0.96972-0.97686; SG2
measured 0.98725x with interval 0.98397-0.99008. A same-process `80 x 20` A/B
measured SG4 at 0.98670x SG2 with interval 0.98437-0.98927 and bit-identical
output. SG4 therefore remains the default; the other schedules are retained
only as explicit lab controls.

This is not an accepted model artifact. The full-model group-1024 symmetric RTN
control scored only 0.280366 MRR on the frozen 4,096-pair test against 0.409146
for BF16, a 31.48% relative loss, and is rejected. Retrieval acceptance requires
a task-calibrated payload produced on an actual P100 under CUDA 12.6, PyTorch
2.13.x, and a wheel containing `sm_60`; CUDA 13 and non-P100 calibration devices
remain hard failures. The runtime path is opt-in as
`CODE_EMBEDDING_METAL4_INT4=encoder`, falls back for unsupported shapes, and must
not be advertised as production quality until the held-out retrieval gate passes.
The machine-readable timing receipt is
`benchmarks/metal4-mpp-encoder-g1024-n32-20260801.json`; the rejected RTN quality
receipt is `benchmarks/metal-int4/350M-g1024-full-fakequant-4096.json`.

### Benchmark admission control and convolution-fusion probe

Relative timing is not sufficient when unrelated local work changes the two
paths differently. During a later projection-tile sweep, another checkout's
Rust test build and an active LM Studio Metal workload raised the BF16 body from
the established 5.6 ms range to 16-22 ms. The resulting apparent 10-20% native
advantages are rejected as contaminated. The full-encoder harness now performs
a short BF16 preflight and exits with status 2 when either dense median exceeds
8 ms; it repeats the same guard on the completed paired measurements.

A structural convolution probe remains promising but provisional. The fused
kernel reads the original 3,072-wide projection directly, reproduces the
intermediate BF16 gate-product rounding in registers, and combines preparation
with the centered width-three depthwise convolution. Across the complete encoder
it is bit-exact to the two-dispatch path. Under active contention its randomized
same-process median was 0.97646x the split path, but the 95% interval
0.95458-1.03170 crossed parity. It must be rerun after the BF16 preflight returns
below 8 ms before retention.

### Full-region batch generalization

The single-command-buffer encoder is no longer limited to B=1. Its native
contract is B=1..4,L=64,H=1024. Workspace arrays and MTL tensor views are pooled
by flattened row count, every MPP grid dispatches one 64-row tile per sequence,
and attention, RoPE, masking, centered convolution, SwiGLU, residuals, and final
RMSNorm preserve 64-token sequence boundaries. Unsupported B=5 and non-64-token
shapes continue through the original dense layers.

Functional acceptance used four independently masked token sequences. Pooled
embedding cosine versus dense BF16 was 0.999965 at B=1, 0.999726 at B=2,
0.999726 at B=3, and 0.999741 at B=4. All ten comparisons of a sequence run
alone versus the same sequence inside B=1..4 were bit-exact, proving there is no
cross-sequence contamination. B=5 fallback was also bit-exact to dense. Batch
throughput remains unclaimed: an active unrelated Metal workload caused the
post-trial BF16 envelope to reject the first B=4 timing run. The functional
receipt is `benchmarks/metal4-mpp-encoder-batch-parity-20260801.json`.

The public embedding wrapper now reaches this path in ordinary use. In encoder
mode it limits short-input groups to four, probes their tokenized dynamic length,
and pads to 64 only when every input is already at most 64 tokens. Five short
queries dispatched as native B=4 plus B=1 and returned five 1,024-dimensional
vectors. A longer input with `truncate=256` made no native call and retained the
dense path, so enabling the experiment does not silently impose a 64-token cap.

### Fused embedding output

The full encoder region can now keep its final `[B,64,1024]` BF16 hidden state
inside the MTL4 submission. A final 256-thread Metal kernel performs masked mean
pooling, an FP32 reduction across the 1,024 columns, and L2 normalization, then
returns only `[B,1024]` FP32 embeddings. This removes the hidden-state handoff to
MLX and the separate public-wrapper pooling graph.

Against pooling the same native hidden output through MLX, fused output differed
by at most `1.49e-8` for B=1..4 and every embedding norm was within `5.97e-8` of
one. Each of four sequences was bit-exact when run alone versus in B=4. Public
`encode()` routed five short inputs through fused B=4 plus B=1 calls and made no
hidden-output native call; long inputs still used the dense path. The parity
receipt is `benchmarks/metal4-mpp-encoder-pooled-parity-20260801.json`.

Use `benchmark_metal4_full_encoder.py --pooled-output` for a matched timing run.
The first pooled preflight was rejected while an unrelated Metal workload was
active: `11.914 ms` for the isolated dense body and `14.173 ms` for the whole
dense encoder, both above the `8 ms` admission ceiling. Those values remain
contamination evidence only; a later admitted timing appears below.

### Threadgroup SwiGLU fusion

The dominant group-1024 gate projection used to write a 9,216-wide interleaved
BF16 gate/up tensor to device memory, then launch a second kernel to read it and
write the 4,608-wide SwiGLU result. The retained N32 SG4 kernel now rounds each
MPP result to BF16 in 4 KiB of threadgroup memory, synchronizes the four
simdgroups, applies the same `fast::exp` SwiGLU expression, and writes only the
final activation. This preserves the split path's rounding while removing one
dispatch and the global-memory round trip.

The result was bit-exact at B=1 and B=4. Fused-over-split ratios were `0.98210`
(95% CI `0.97785-0.98738`) at B=1 and `0.99174` (CI
`0.98746-0.99602`) at B=4. A fused N64 variant was bit-exact but `1.01945x`
N32 (CI `1.01659-1.02078`) and remains a negative control. The N32 fusion is
enabled by default; `MLX_METAL4_FUSE_SWIGLU=0` restores the split path.

With fused pooling and SwiGLU, a strict `60 x 20` B=1 run admitted BF16 controls
at `5.559/5.641 ms`. The complete public boundary measured `6.104 ms` versus
`6.407 ms` BF16, ratio `0.95127` (95% CI `0.94700-0.95583`), a verified 4.87%
speedup. A second default-without-environment-override run measured ratio
`0.96451` with CI `0.95413-0.96889`, confirming the default remains below BF16.

A direct INT32 token-ID entry point was also tested. It gathers the BF16
embedding table in the same MTL4 command buffer and is bit-exact to MLX's gather,
but measured `1.00973x` the embedded-input path (CI `1.00809-1.01172`). The
extra native dispatch costs more than the queue handoff it removes, so public
`encode()` retains MLX embedding lookup. The full receipt is
`benchmarks/metal4-mpp-encoder-swiglu-fusion-20260801.json`.

### Shape-aware down projection

The BF16 4,608-by-1,024 down projection has a batch-dependent occupancy
crossover. At B=1, N8 SG4 was bit-exact and `0.99007x` N16 SG8 (95% CI
`0.98737-0.99400`), while N8 SG8 regressed to `1.03433x`. At B=4, N8 SG4
reversed to `1.05153x` N16 SG8 (CI `1.04937-1.05300`). The default therefore
selects N8 SG4 only when flattened rows equal 64 and retains N16 SG8 for B=2..4;
`MLX_METAL4_DOWN_VARIANT` can still force every measured schedule.

With this automatic crossover, the admitted B=1 public boundary improved to
`5.3743 ms` versus `5.6573 ms` BF16, ratio `0.94527` (95% CI
`0.94222-0.94981`), a 5.47% speedup. B=4 independently remained below BF16 at
`13.4210 ms` versus `13.5235 ms`, ratio `0.99204` (CI
`0.98933-0.99288`). Both runs passed their absolute BF16 control ceilings.
