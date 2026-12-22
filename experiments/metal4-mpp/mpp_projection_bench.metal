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
#ifndef MPP_GROUP_SIZE
#define MPP_GROUP_SIZE 32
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

template <typename T>
inline T swiglu_value(T gate, T up) {
  return (gate / (T(1) + fast::exp(-gate))) * up;
}

kernel void mpp_half_half_swiglu(
    uint2 tgid [[threadgroup_position_in_grid]],
    tensor<device half, dextents<int32_t, 2>> A,
    tensor<device half, dextents<int32_t, 2>> Gate,
    tensor<device half, dextents<int32_t, 2>> Up,
    tensor<device half, dextents<int32_t, 2>> C) {
  constexpr int tileM = MPP_TILE_M;
  constexpr int tileN = MPP_TILE_N;
  auto a = A.slice<dynamic_extent, tileM>(0, tgid.y * tileM);
  auto gateWeight = Gate.slice<tileN, dynamic_extent>(tgid.x * tileN, 0);
  auto upWeight = Up.slice<tileN, dynamic_extent>(tgid.x * tileN, 0);
  auto c = C.slice<tileN, tileM>(tgid.x * tileN, tgid.y * tileM);
  constexpr auto descriptor =
      matmul2d_descriptor(tileM, tileN, dynamic_length_v<int>);
  matmul2d<descriptor, execution_simdgroups<MPP_SIMDGROUPS>> op;
  auto gate =
      op.get_destination_cooperative_tensor<decltype(a), decltype(gateWeight), half>();
  auto up =
      op.get_destination_cooperative_tensor<decltype(a), decltype(upWeight), half>();
  op.run(a, gateWeight, gate);
  op.run(a, upWeight, up);
  for (int i = 0; i < gate.get_capacity(); ++i) {
    gate[i] = swiglu_value(gate[i], up[i]);
  }
  gate.store(c);
}

kernel void mpp_half_int4_swiglu(
    uint2 tgid [[threadgroup_position_in_grid]],
    tensor<device half, dextents<int32_t, 2>> A,
    tensor<device int4b_format, dextents<int32_t, 2>> Gate,
    tensor<device int4b_format, dextents<int32_t, 2>> Up,
    tensor<device half, dextents<int32_t, 2>> C) {
  constexpr int tileM = MPP_TILE_M;
  constexpr int tileN = MPP_TILE_N;
  auto a = A.slice<dynamic_extent, tileM>(0, tgid.y * tileM);
  auto gateWeight = Gate.slice<tileN, dynamic_extent>(tgid.x * tileN, 0);
  auto upWeight = Up.slice<tileN, dynamic_extent>(tgid.x * tileN, 0);
  auto c = C.slice<tileN, tileM>(tgid.x * tileN, tgid.y * tileM);
  constexpr auto descriptor =
      matmul2d_descriptor(tileM, tileN, dynamic_length_v<int>);
  matmul2d<descriptor, execution_simdgroups<MPP_SIMDGROUPS>> op;
  auto gate =
      op.get_destination_cooperative_tensor<decltype(a), decltype(gateWeight), half>();
  auto up =
      op.get_destination_cooperative_tensor<decltype(a), decltype(upWeight), half>();
  op.run(a, gateWeight, gate);
  op.run(a, upWeight, up);
  for (int i = 0; i < gate.get_capacity(); ++i) {
    gate[i] = swiglu_value(gate[i], up[i]);
  }
  gate.store(c);
}

kernel void mpp_half_int4_grouped_swiglu(
    uint2 tgid [[threadgroup_position_in_grid]],
    tensor<device half, dextents<int32_t, 2>> A,
    tensor<device int4b_format, dextents<int32_t, 2>> Gate,
    tensor<device int4b_format, dextents<int32_t, 2>> Up,
    tensor<device half, dextents<int32_t, 2>> C,
    device const half* GateScales,
    device const half* UpScales) {
  constexpr int tileM = MPP_TILE_M;
  constexpr int tileN = MPP_TILE_N;
  constexpr int groupSize = MPP_GROUP_SIZE;
  constexpr auto descriptor = matmul2d_descriptor(tileM, tileN, groupSize);
  matmul2d<descriptor, execution_simdgroups<MPP_SIMDGROUPS>> op;

  auto initialA = A.slice<groupSize, tileM>(0, tgid.y * tileM);
  auto initialGate = Gate.slice<tileN, groupSize>(tgid.x * tileN, 0);
  auto gate = op.get_destination_cooperative_tensor<
      decltype(initialA), decltype(initialGate), float>();
  auto up = op.get_destination_cooperative_tensor<
      decltype(initialA), decltype(initialGate), float>();
  for (int i = 0; i < gate.get_capacity(); ++i) {
    if (gate.is_valid_element(i)) {
      gate.set(i, 0.0f);
      up.set(i, 0.0f);
    }
  }

  int groupCount = A.get_extent(0) / groupSize;
  int outputWidth = Gate.get_extent(0);
  for (int group = 0; group < groupCount; ++group) {
    int k = group * groupSize;
    auto a = A.slice<groupSize, tileM>(k, tgid.y * tileM);
    auto gateWeight = Gate.slice<tileN, groupSize>(tgid.x * tileN, k);
    auto upWeight = Up.slice<tileN, groupSize>(tgid.x * tileN, k);
    auto gatePartial = op.get_destination_cooperative_tensor<
        decltype(a), decltype(gateWeight), float>();
    auto upPartial = op.get_destination_cooperative_tensor<
        decltype(a), decltype(upWeight), float>();
    op.run(a, gateWeight, gatePartial);
    op.run(a, upWeight, upPartial);
    for (int i = 0; i < gate.get_capacity(); ++i) {
      if (gate.is_valid_element(i)) {
        auto coord = gate.get_multidimensional_index(i);
        int column = int(tgid.x) * tileN + int(coord[0]);
        int scaleIndex = group * outputWidth + column;
        gate.set(
            i,
            gate.get(i) + gatePartial.get(i) * float(GateScales[scaleIndex]));
        up.set(i, up.get(i) + upPartial.get(i) * float(UpScales[scaleIndex]));
      }
    }
  }

  auto result = op.get_destination_cooperative_tensor<
      decltype(initialA), decltype(initialGate), half>();
  for (int i = 0; i < gate.get_capacity(); ++i) {
    if (gate.is_valid_element(i)) {
      result.set(i, half(swiglu_value(gate.get(i), up.get(i))));
    }
  }
  auto c = C.slice<tileN, tileM>(tgid.x * tileN, tgid.y * tileM);
  result.store(c);
}

// Compile-time integration probe for the real BF16 encoder boundary. Keeping
// activation and output storage in BF16 avoids conversion dispatches around a
// native MPP layer when it is embedded in MLX.
kernel void mpp_bfloat_int4_grouped_swiglu(
    uint2 tgid [[threadgroup_position_in_grid]],
    tensor<device bfloat, dextents<int32_t, 2>> A,
    tensor<device int4b_format, dextents<int32_t, 2>> Gate,
    tensor<device int4b_format, dextents<int32_t, 2>> Up,
    tensor<device bfloat, dextents<int32_t, 2>> C,
    device const half* GateScales,
    device const half* UpScales) {
  constexpr int tileM = MPP_TILE_M;
  constexpr int tileN = MPP_TILE_N;
  constexpr int groupSize = MPP_GROUP_SIZE;
  constexpr auto descriptor = matmul2d_descriptor(tileM, tileN, groupSize);
  matmul2d<descriptor, execution_simdgroups<MPP_SIMDGROUPS>> op;

  auto initialA = A.slice<groupSize, tileM>(0, tgid.y * tileM);
  auto initialGate = Gate.slice<tileN, groupSize>(tgid.x * tileN, 0);
  auto gate = op.get_destination_cooperative_tensor<
      decltype(initialA), decltype(initialGate), float>();
  auto up = op.get_destination_cooperative_tensor<
      decltype(initialA), decltype(initialGate), float>();
  for (int i = 0; i < gate.get_capacity(); ++i) {
    if (gate.is_valid_element(i)) {
      gate.set(i, 0.0f);
      up.set(i, 0.0f);
    }
  }

  int groupCount = A.get_extent(0) / groupSize;
  int outputWidth = Gate.get_extent(0);
  for (int group = 0; group < groupCount; ++group) {
    int k = group * groupSize;
    auto a = A.slice<groupSize, tileM>(k, tgid.y * tileM);
    auto gateWeight = Gate.slice<tileN, groupSize>(tgid.x * tileN, k);
    auto upWeight = Up.slice<tileN, groupSize>(tgid.x * tileN, k);
    auto gatePartial = op.get_destination_cooperative_tensor<
        decltype(a), decltype(gateWeight), float>();
    auto upPartial = op.get_destination_cooperative_tensor<
        decltype(a), decltype(upWeight), float>();
    op.run(a, gateWeight, gatePartial);
    op.run(a, upWeight, upPartial);
    for (int i = 0; i < gate.get_capacity(); ++i) {
      if (gate.is_valid_element(i)) {
        auto coord = gate.get_multidimensional_index(i);
        int column = int(tgid.x) * tileN + int(coord[0]);
        int scaleIndex = group * outputWidth + column;
        gate.set(
            i,
            gate.get(i) + gatePartial.get(i) * float(GateScales[scaleIndex]));
        up.set(i, up.get(i) + upPartial.get(i) * float(UpScales[scaleIndex]));
      }
    }
  }

  auto result = op.get_destination_cooperative_tensor<
      decltype(initialA), decltype(initialGate), bfloat>();
  for (int i = 0; i < gate.get_capacity(); ++i) {
    if (gate.is_valid_element(i)) {
      result.set(i, bfloat(swiglu_value(gate.get(i), up.get(i))));
    }
  }
  auto c = C.slice<tileN, tileM>(tgid.x * tileN, tgid.y * tileM);
  result.store(c);
}
