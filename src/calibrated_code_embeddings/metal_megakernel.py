"""Experimental fixed-shape LFM2.5 MXFP4 FFN megakernel for Apple Metal."""

from __future__ import annotations

import math
import os

HIDDEN_SIZE = 1024
INTERMEDIATE_SIZE = 2560
GROUP_SIZE = 32
TOKENS_PER_THREADGROUP = 4
THREADS_PER_THREADGROUP = 256


_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

inline float lfm_mx_value(uint code, uchar scale_byte) {
    constexpr float magnitude[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float value = magnitude[code & 7u];
    if ((code & 8u) != 0u) value = -value;
    return value * metal::fast::exp2(float(int(scale_byte) - 127));
}
"""


_SOURCE = r"""
    constexpr uint TOKENS = 4;
    constexpr uint HIDDEN = 1024;
    constexpr uint FFN = 2560;
    constexpr uint HIDDEN_WORDS = HIDDEN / 8;
    constexpr uint FFN_WORDS = FFN / 8;
    constexpr uint HIDDEN_GROUPS = HIDDEN / 32;
    constexpr uint FFN_GROUPS = FFN / 32;

    uint lane = thread_index_in_threadgroup;
    uint row_base = threadgroup_position_in_grid.y * TOKENS;
    threadgroup half activated[TOKENS * FFN];

    // Phase one: w1 and w3 share each input read and produce SwiGLU directly
    // into threadgroup memory. Packed weights and scale bytes are row-major.
    for (uint feature = lane; feature < FFN; feature += 256) {
        float gate[TOKENS] = {0.0f, 0.0f, 0.0f, 0.0f};
        float up[TOKENS] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint word = 0; word < HIDDEN_WORDS; ++word) {
            uint packed_gate = w1[feature * HIDDEN_WORDS + word];
            uint packed_up = w3[feature * HIDDEN_WORDS + word];
            uint group = word >> 2;
            auto gate_scale = s1[feature * HIDDEN_GROUPS + group];
            auto up_scale = s3[feature * HIDDEN_GROUPS + group];
            #pragma unroll
            for (uint element = 0; element < 8; ++element) {
                uint column = word * 8 + element;
                float gate_weight = lfm_mx_value((packed_gate >> (4 * element)) & 15u,
                                                 gate_scale);
                float up_weight = lfm_mx_value((packed_up >> (4 * element)) & 15u,
                                               up_scale);
                #pragma unroll
                for (uint token = 0; token < TOKENS; ++token) {
                    uint row = row_base + token;
                    if (row < M) {
                        float value = float(x[row * HIDDEN + column]);
                        gate[token] += value * gate_weight;
                        up[token] += value * up_weight;
                    }
                }
            }
        }
        #pragma unroll
        for (uint token = 0; token < TOKENS; ++token) {
            float g = gate[token];
            float silu = g / (1.0f + metal::fast::exp(-g));
            activated[token * FFN + feature] = half(silu * up[token]);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase two: down projection and residual epilogue. No FFN intermediate
    // reaches device memory.
    for (uint output_feature = lane; output_feature < HIDDEN; output_feature += 256) {
        float acc[TOKENS] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint word = 0; word < FFN_WORDS; ++word) {
            uint packed = w2[output_feature * FFN_WORDS + word];
            uint group = word >> 2;
            auto scale = s2[output_feature * FFN_GROUPS + group];
            #pragma unroll
            for (uint element = 0; element < 8; ++element) {
                uint feature = word * 8 + element;
                float weight = lfm_mx_value((packed >> (4 * element)) & 15u, scale);
                #pragma unroll
                for (uint token = 0; token < TOKENS; ++token) {
                    acc[token] += float(activated[token * FFN + feature]) * weight;
                }
            }
        }
        #pragma unroll
        for (uint token = 0; token < TOKENS; ++token) {
            uint row = row_base + token;
            if (row < M) {
                out[row * HIDDEN + output_feature] =
                    T(float(residual[row * HIDDEN + output_feature]) + acc[token]);
            }
        }
    }
"""


def _make_kernel():
    import mlx.core as mx

    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="lfm25_mxfp4_ffn_residual_megakernel",
        input_names=["x", "residual", "w1", "s1", "w2", "s2", "w3", "s3", "M"],
        output_names=["out"],
        source=_SOURCE,
        header=_HEADER,
        compile_options={"math_mode": "fast"},
    )


_KERNEL = None


_GATE_UP_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline half lfm_mx_half(uint code, uchar scale_byte) {
    constexpr float magnitude[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float value = magnitude[code & 7u];
    if ((code & 8u) != 0u) value = -value;
    return half(value * metal::fast::exp2(float(int(scale_byte) - 127)));
}
"""


_GATE_UP_SOURCE = r"""
    constexpr uint TILE_M = 32;
    constexpr uint TILE_N = 64;
    constexpr uint TILE_K = 32;
    constexpr uint HIDDEN = 1024;
    constexpr uint FFN = 2560;
    constexpr uint HIDDEN_WORDS = HIDDEN / 8;
    constexpr uint HIDDEN_GROUPS = HIDDEN / 32;

    uint lane = thread_index_in_simdgroup;
    uint simd = simdgroup_index_in_threadgroup;
    uint linear_thread = simd * 32 + lane;
    uint row_base = threadgroup_position_in_grid.y * TILE_M;
    uint column_base = threadgroup_position_in_grid.x * TILE_N;
    uint simd_row = (simd >> 1) * 16;
    uint simd_column = (simd & 1u) * 32;

    threadgroup half a_tile[TILE_M][TILE_K];
    threadgroup half gate_tile[4][8][8];
    threadgroup half up_tile[4][8][8];

    simdgroup_matrix<half, 8, 8> gate_acc[2][4];
    simdgroup_matrix<half, 8, 8> up_acc[2][4];
    #pragma unroll
    for (uint mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (uint ni = 0; ni < 4; ++ni) {
            gate_acc[mi][ni] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
            up_acc[mi][ni] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
        }
    }

    for (uint k_base = 0; k_base < HIDDEN; k_base += TILE_K) {
        #pragma unroll
        for (uint item = 0; item < 8; ++item) {
            uint flat = linear_thread + item * 128;
            uint local_row = flat / TILE_K;
            uint local_k = flat % TILE_K;
            uint row = row_base + local_row;
            a_tile[local_row][local_k] =
                row < M ? half(x[row * HIDDEN + k_base + local_k]) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 4; ++kk) {
            simdgroup_matrix<half, 8, 8> a_frag[2];
            simdgroup_load(a_frag[0], &a_tile[simd_row][kk * 8], TILE_K);
            simdgroup_load(a_frag[1], &a_tile[simd_row + 8][kk * 8], TILE_K);

            #pragma unroll
            for (uint ni = 0; ni < 4; ++ni) {
                uint feature_base = column_base + simd_column + ni * 8;
                if (lane < 8) {
                    uint feature = feature_base + lane;
                    half gate_values[8];
                    half up_values[8];
                    if (feature < FFN) {
                        uint word = (k_base + kk * 8) / 8;
                        uint group = (k_base + kk * 8) / 32;
                        uint gate_packed = w1[feature * HIDDEN_WORDS + word];
                        uint up_packed = w3[feature * HIDDEN_WORDS + word];
                        auto gate_scale = s1[feature * HIDDEN_GROUPS + group];
                        auto up_scale = s3[feature * HIDDEN_GROUPS + group];
                        #pragma unroll
                        for (uint r = 0; r < 8; ++r) {
                            gate_values[r] = lfm_mx_half((gate_packed >> (4 * r)) & 15u,
                                                        gate_scale);
                            up_values[r] = lfm_mx_half((up_packed >> (4 * r)) & 15u,
                                                      up_scale);
                        }
                    } else {
                        #pragma unroll
                        for (uint r = 0; r < 8; ++r) {
                            gate_values[r] = half(0.0h);
                            up_values[r] = half(0.0h);
                        }
                    }
                    #pragma unroll
                    for (uint r = 0; r < 8; ++r) {
                        gate_tile[simd][r][lane] = gate_values[r];
                        up_tile[simd][r][lane] = up_values[r];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_matrix<half, 8, 8> gate_frag;
                simdgroup_matrix<half, 8, 8> up_frag;
                simdgroup_load(gate_frag, &gate_tile[simd][0][0], 8);
                simdgroup_load(up_frag, &up_tile[simd][0][0], 8);
                #pragma unroll
                for (uint mi = 0; mi < 2; ++mi) {
                    simdgroup_multiply_accumulate(
                        gate_acc[mi][ni], a_frag[mi], gate_frag, gate_acc[mi][ni]);
                    simdgroup_multiply_accumulate(
                        up_acc[mi][ni], a_frag[mi], up_frag, up_acc[mi][ni]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint mi = 0; mi < 2; ++mi) {
        uint output_row = row_base + simd_row + mi * 8;
        #pragma unroll
        for (uint ni = 0; ni < 4; ++ni) {
            uint output_column = column_base + simd_column + ni * 8;
            simdgroup_store(gate_acc[mi][ni], &gate_tile[simd][0][0], 8);
            simdgroup_store(up_acc[mi][ni], &up_tile[simd][0][0], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint element = lane; element < 64; element += 32) {
                uint r = element / 8;
                uint c = element % 8;
                uint row = output_row + r;
                uint column = output_column + c;
                if (row < M && column < FFN) {
                    float gate = float(gate_tile[simd][r][c]);
                    float up = float(up_tile[simd][r][c]);
                    float silu = gate / (1.0f + metal::fast::exp(-gate));
                    out[row * FFN + column] = T(silu * up);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"""


_GATE_UP_KERNEL = None


def _kernel():
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = _make_kernel()
    if _KERNEL is None:
        raise RuntimeError("the LFM Metal megakernel requires Apple Metal")
    return _KERNEL


def _gate_up_kernel():
    global _GATE_UP_KERNEL
    if _GATE_UP_KERNEL is None:
        import mlx.core as mx

        if not mx.metal.is_available():
            raise RuntimeError("the LFM Metal fusion requires Apple Metal")
        _GATE_UP_KERNEL = mx.fast.metal_kernel(
            name="lfm25_mxfp4_gate_up_swiglu",
            input_names=["x", "w1", "s1", "w3", "s3", "M"],
            output_names=["out"],
            source=_GATE_UP_SOURCE,
            header=_GATE_UP_HEADER,
            compile_options={"math_mode": "fast"},
        )
    return _GATE_UP_KERNEL


class Mxfp4FfnMegakernel:
    """Drop-in residual FFN using one fixed-shape Metal dispatch."""

    def __init__(self, feed_forward) -> None:
        for name in ("w1", "w2", "w3"):
            layer = getattr(feed_forward, name)
            if (
                layer.mode != "mxfp4"
                or layer.bits != 4
                or layer.group_size != GROUP_SIZE
            ):
                raise ValueError(f"{name} is not native group-32 MXFP4")
        if feed_forward.w1.weight.shape != (INTERMEDIATE_SIZE, HIDDEN_SIZE // 8):
            raise ValueError("unsupported w1 shape")
        if feed_forward.w2.weight.shape != (HIDDEN_SIZE, INTERMEDIATE_SIZE // 8):
            raise ValueError("unsupported w2 shape")
        if feed_forward.w3.weight.shape != (INTERMEDIATE_SIZE, HIDDEN_SIZE // 8):
            raise ValueError("unsupported w3 shape")
        self.w1 = feed_forward.w1
        self.w2 = feed_forward.w2
        self.w3 = feed_forward.w3

    def with_residual(self, values, residual):
        import mlx.core as mx

        if values.shape != residual.shape or values.shape[-1] != HIDDEN_SIZE:
            raise ValueError("megakernel requires matching [..., 1024] tensors")
        rows = math.prod(values.shape[:-1])
        flat_values = values.reshape(rows, HIDDEN_SIZE)
        flat_residual = residual.reshape(rows, HIDDEN_SIZE)
        output = _kernel()(
            inputs=[
                flat_values,
                flat_residual,
                self.w1.weight,
                self.w1.scales,
                self.w2.weight,
                self.w2.scales,
                self.w3.weight,
                self.w3.scales,
                mx.array(rows, dtype=mx.uint32),
            ],
            template=[("T", values.dtype)],
            grid=(THREADS_PER_THREADGROUP, math.ceil(rows / TOKENS_PER_THREADGROUP), 1),
            threadgroup=(THREADS_PER_THREADGROUP, 1, 1),
            output_shapes=[(rows, HIDDEN_SIZE)],
            output_dtypes=[values.dtype],
            stream=mx.gpu,
        )[0]
        return output.reshape(values.shape)


class Mxfp4FusedFfn(Mxfp4FfnMegakernel):
    """Tiled gate/up/SwiGLU fusion followed by MLX's native MXFP4 down projection."""

    def with_residual(self, values, residual):
        import mlx.core as mx

        if values.shape != residual.shape or values.shape[-1] != HIDDEN_SIZE:
            raise ValueError("fused FFN requires matching [..., 1024] tensors")
        rows = math.prod(values.shape[:-1])
        flat_values = values.reshape(rows, HIDDEN_SIZE)
        activated = _gate_up_kernel()(
            inputs=[
                flat_values,
                self.w1.weight,
                self.w1.scales,
                self.w3.weight,
                self.w3.scales,
                mx.array(rows, dtype=mx.uint32),
            ],
            template=[("T", values.dtype)],
            grid=(128 * math.ceil(INTERMEDIATE_SIZE / 64), math.ceil(rows / 32), 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(rows, INTERMEDIATE_SIZE)],
            output_dtypes=[values.dtype],
            stream=mx.gpu,
        )[0]
        output = residual.reshape(rows, HIDDEN_SIZE) + self.w2(activated)
        return output.reshape(values.shape)


class MxfpStackedFfn:
    """One native MLX QMM for compatible gate/up projections, then native down."""

    def __init__(self, feed_forward) -> None:
        import mlx.core as mx

        w1 = feed_forward.w1
        w3 = feed_forward.w3

        def signature(layer):
            return (layer.mode, layer.bits, layer.group_size)

        if signature(w1) != signature(w3) or w1.mode not in {"mxfp4", "mxfp8"}:
            raise ValueError("stacked gate/up requires matching native MX quantization")
        if w1.weight.shape != w3.weight.shape:
            raise ValueError("stacked gate/up requires matching projection shapes")
        self.mode = w1.mode
        self.bits = w1.bits
        self.group_size = w1.group_size
        self.weight = mx.concatenate((w1.weight, w3.weight), axis=0)
        self.scales = mx.concatenate((w1.scales, w3.scales), axis=0)
        self.w2 = feed_forward.w2

    def with_residual(self, values, residual):
        import mlx.core as mx
        import mlx.nn as nn

        projected = mx.quantized_matmul(
            values,
            self.weight,
            self.scales,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )
        gate, up = mx.split(projected, 2, axis=-1)
        return residual + self.w2(nn.silu(gate) * up)


class MxfpNativeDualFfn:
    """Native M4 simdgroup gate/up QMM with an in-register SwiGLU epilogue."""

    def __init__(self, feed_forward) -> None:
        w1 = feed_forward.w1
        w3 = feed_forward.w3
        for name, layer in (("w1", w1), ("w3", w3)):
            if layer.mode not in {"mxfp4", "mxfp8"} or layer.group_size != GROUP_SIZE:
                raise ValueError(f"{name} is not native group-32 MX quantization")
            expected_bits = 4 if layer.mode == "mxfp4" else 8
            if layer.bits != expected_bits:
                raise ValueError(f"{name} has inconsistent {layer.mode} bit width")
        if w1.weight.shape[0] != w3.weight.shape[0]:
            raise ValueError("dual gate/up requires matching output widths")
        input_width_1 = w1.weight.shape[1] * 32 // w1.bits
        input_width_3 = w3.weight.shape[1] * 32 // w3.bits
        if input_width_1 != HIDDEN_SIZE or input_width_3 != HIDDEN_SIZE:
            raise ValueError("dual gate/up requires the LFM2.5 1024-wide input")
        self.w1 = w1
        self.w2 = feed_forward.w2
        self.w3 = w3

    def with_residual(self, values, residual):
        import mlx.core as mx

        if not hasattr(mx.fast, "dual_quantized_swiglu"):
            raise RuntimeError("the native dual-QMM operation is absent from this MLX build")
        activated = mx.fast.dual_quantized_swiglu(
            values,
            self.w1.weight,
            self.w1.scales,
            self.w3.weight,
            self.w3.scales,
            self.w1.group_size,
            self.w1.bits,
            self.w1.mode,
            self.w3.group_size,
            self.w3.bits,
            self.w3.mode,
            stream=mx.gpu,
        )
        return residual + self.w2(activated)


class MxfpNativeResidualFfn:
    """Native quantized down projection with an in-register residual epilogue."""

    def __init__(self, feed_forward) -> None:
        import mlx.core as mx
        import mlx.nn as nn

        w2 = feed_forward.w2
        if w2.mode not in {"mxfp4", "mxfp8"} or w2.group_size != GROUP_SIZE:
            raise ValueError("w2 is not native group-32 MX quantization")
        expected_bits = 4 if w2.mode == "mxfp4" else 8
        if w2.bits != expected_bits:
            raise ValueError(f"w2 has inconsistent {w2.mode} bit width")
        self.w1 = feed_forward.w1
        self.w2 = w2
        self.w3 = feed_forward.w3
        self.minimum_rows = int(os.environ.get("CODE_EMBEDDING_RESIDUAL_MIN_ROWS", "1024"))
        self._fused_down = mx.fast.quantized_matmul_residual
        self._gpu = mx.gpu
        self._silu = nn.silu

    def with_residual(self, values, residual):
        activated = self._silu(self.w1(values)) * self.w3(values)
        rows = values.size // values.shape[-1]
        if rows < self.minimum_rows:
            return residual + self.w2(activated)
        return self._fused_down(
            activated,
            self.w2.weight,
            self.w2.scales,
            residual,
            self.w2.group_size,
            self.w2.bits,
            self.w2.mode,
            stream=self._gpu,
        )


def install_lfm2_mxfp4_megakernels(model, *, full: bool = False) -> int:
    """Replace every compatible LFM FFN and return the number installed."""
    installed = 0
    implementation = Mxfp4FfnMegakernel if full else Mxfp4FusedFfn
    for layer in model.layers:
        try:
            layer.feed_forward = implementation(layer.feed_forward)
        except (AttributeError, ValueError):
            continue
        installed += 1
    return installed


def install_lfm2_stacked_mx_ffns(model) -> int:
    """Stack compatible gate/up weights into one native MLX quantized dispatch."""
    installed = 0
    for layer in model.layers:
        try:
            layer.feed_forward = MxfpStackedFfn(layer.feed_forward)
        except (AttributeError, ValueError):
            continue
        installed += 1
    return installed


def install_lfm2_native_dual_mx_ffns(model) -> int:
    """Install the native M4 dual-projection primitive when the MLX build exposes it."""
    import mlx.core as mx

    if not hasattr(mx.fast, "dual_quantized_swiglu"):
        return 0
    installed = 0
    for layer in model.layers:
        try:
            layer.feed_forward = MxfpNativeDualFfn(layer.feed_forward)
        except (AttributeError, ValueError):
            continue
        installed += 1
    return installed


def install_lfm2_native_residual_mx_ffns(model) -> int:
    """Install the native quantized down-plus-residual primitive when available."""
    import mlx.core as mx

    if not hasattr(mx.fast, "quantized_matmul_residual"):
        return 0
    installed = 0
    for layer in model.layers:
        try:
            layer.feed_forward = MxfpNativeResidualFfn(layer.feed_forward)
        except (AttributeError, ValueError):
            continue
        installed += 1
    return installed
