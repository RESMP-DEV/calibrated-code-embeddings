#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

#ifndef MPP_TILE_M
#define MPP_TILE_M 64
#endif
#ifndef MPP_TILE_N
#define MPP_TILE_N 64
#endif
#ifndef MPP_SIMDGROUPS
#define MPP_SIMDGROUPS 4
#endif

kernel void mpp_half_int4_probe(
    tensor<device half, dextents<int32_t, 2>> A,
    tensor<device int4b_format, dextents<int32_t, 2>> B,
    tensor<device float, dextents<int32_t, 2>> C,
    uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr auto descriptor = matmul2d_descriptor(16, 16, 32);
  matmul2d<descriptor, execution_simdgroups<1>> op;
  auto a = A.slice(0, tgid.y * 16);
  auto b = B.slice(tgid.x * 16, 0);
  auto c = C.slice(tgid.x * 16, tgid.y * 16);
  op.run(a, b, c);
}

kernel void mpp_half_half_matmul(
    uint2 tgid [[threadgroup_position_in_grid]],
    tensor<device half, dextents<int32_t, 2>> A,
    tensor<device half, dextents<int32_t, 2>> B,
    tensor<device half, dextents<int32_t, 2>> C) {
  constexpr int tileM = MPP_TILE_M;
  constexpr int tileN = MPP_TILE_N;
  auto a = A.slice<dynamic_extent, tileM>(0, tgid.y * tileM);
  auto b = B.slice<tileN, dynamic_extent>(tgid.x * tileN, 0);
  auto c = C.slice<tileN, tileM>(tgid.x * tileN, tgid.y * tileM);
  constexpr auto descriptor =
      matmul2d_descriptor(tileM, tileN, dynamic_length_v<int>);
  matmul2d<descriptor, execution_simdgroups<MPP_SIMDGROUPS>> op;
  auto result = op.get_destination_cooperative_tensor<decltype(a), decltype(b), half>();
  op.run(a, b, result);
  result.store(c);
}

kernel void mpp_half_int4_matmul(
    uint2 tgid [[threadgroup_position_in_grid]],
    tensor<device half, dextents<int32_t, 2>> A,
    tensor<device int4b_format, dextents<int32_t, 2>> B,
    tensor<device half, dextents<int32_t, 2>> C) {
  constexpr int tileM = MPP_TILE_M;
  constexpr int tileN = MPP_TILE_N;
  auto a = A.slice<dynamic_extent, tileM>(0, tgid.y * tileM);
  auto b = B.slice<tileN, dynamic_extent>(tgid.x * tileN, 0);
  auto c = C.slice<tileN, tileM>(tgid.x * tileN, tgid.y * tileM);
  constexpr auto descriptor =
      matmul2d_descriptor(tileM, tileN, dynamic_length_v<int>);
  matmul2d<descriptor, execution_simdgroups<MPP_SIMDGROUPS>> op;
  auto result = op.get_destination_cooperative_tensor<decltype(a), decltype(b), half>();
  op.run(a, b, result);
  result.store(c);
}

kernel void mpp_int8_int4_matmul(
    uint2 tgid [[threadgroup_position_in_grid]],
    tensor<device int8_t, dextents<int32_t, 2>> A,
    tensor<device int4b_format, dextents<int32_t, 2>> B,
    tensor<device int32_t, dextents<int32_t, 2>> C) {
  constexpr int tileM = MPP_TILE_M;
  constexpr int tileN = MPP_TILE_N;
  auto a = A.slice<dynamic_extent, tileM>(0, tgid.y * tileM);
  auto b = B.slice<tileN, dynamic_extent>(tgid.x * tileN, 0);
  auto c = C.slice<tileN, tileM>(tgid.x * tileN, tgid.y * tileM);
  constexpr auto descriptor =
      matmul2d_descriptor(tileM, tileN, dynamic_length_v<int>);
  matmul2d<descriptor, execution_simdgroups<MPP_SIMDGROUPS>> op;
  auto result = op.get_destination_cooperative_tensor<decltype(a), decltype(b), int32_t>();
  op.run(a, b, result);
  result.store(c);
}
