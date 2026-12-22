#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <mach/mach_time.h>
#include <math.h>

static MTLTensorExtents *e2(NSInteger x, NSInteger y) {
  NSInteger v[] = {x, y};
  return [[MTLTensorExtents alloc] initWithRank:2 values:v];
}

static id<MTLTensor> tensor(id<MTLDevice> d, MTLTensorDataType type,
                            NSInteger width, NSInteger height) {
  MTLTensorDescriptor *desc = [MTLTensorDescriptor new];
  desc.dataType = type;
  desc.dimensions = e2(width, height);
  desc.usage = MTLTensorUsageCompute;
  NSError *error = nil;
  id<MTLTensor> t = [d newTensorWithDescriptor:desc error:&error];
  if (!t) { NSLog(@"tensor %@x%@ type %ld: %@", @(width), @(height),
                  (long)type, error); exit(2); }
  return t;
}

static id<MTLTensor> bufferTensor(id<MTLDevice> d, MTLTensorDataType type,
                                  NSInteger width, NSInteger height,
                                  id<MTLBuffer> __strong *backing) {
  MTLTensorDescriptor *desc = [MTLTensorDescriptor new];
  desc.dataType = type;
  desc.dimensions = e2(width, height);
  desc.strides = e2(1, width);
  desc.usage = MTLTensorUsageCompute;
  MTLSizeAndAlign sizeAndAlign = [d tensorSizeAndAlignWithDescriptor:desc];
  *backing = [d newBufferWithLength:sizeAndAlign.size
                            options:MTLResourceStorageModeShared];
  NSError *error = nil;
  id<MTLTensor> t = [*backing newTensorWithDescriptor:desc offset:0 error:&error];
  if (!t) {
    NSLog(@"buffer tensor %@x%@ type %ld size %@ align %@: %@", @(width),
          @(height), (long)type, @(sizeAndAlign.size), @(sizeAndAlign.align),
          error);
    exit(2);
  }
  return t;
}

static id<MTLComputePipelineState> pipeline(id<MTLDevice> d, id<MTLLibrary> l,
                                            NSString *name) {
  NSError *error = nil;
  id<MTLComputePipelineState> p =
      [d newComputePipelineStateWithFunction:[l newFunctionWithName:name]
                                       error:&error];
  if (!p) { NSLog(@"pipeline %@: %@", name, error); exit(2); }
  return p;
}

static id<MTL4ArgumentTable> table(id<MTLDevice> d, id<MTLTensor> a,
                                   id<MTLTensor> b, id<MTLTensor> c) {
  MTL4ArgumentTableDescriptor *desc = [MTL4ArgumentTableDescriptor new];
  desc.maxBufferBindCount = 3;
  NSError *error = nil;
  id<MTL4ArgumentTable> t = [d newArgumentTableWithDescriptor:desc error:&error];
  if (!t) { NSLog(@"table: %@", error); exit(2); }
  [t setResource:a.gpuResourceID atBufferIndex:0];
  [t setResource:b.gpuResourceID atBufferIndex:1];
  [t setResource:c.gpuResourceID atBufferIndex:2];
  return t;
}

static id<MTL4ArgumentTable> table4(id<MTLDevice> d, id<MTLTensor> a,
                                    id<MTLTensor> b, id<MTLTensor> c,
                                    id<MTLTensor> output) {
  MTL4ArgumentTableDescriptor *desc = [MTL4ArgumentTableDescriptor new];
  desc.maxBufferBindCount = 4;
  NSError *error = nil;
  id<MTL4ArgumentTable> t = [d newArgumentTableWithDescriptor:desc error:&error];
  if (!t) { NSLog(@"table4: %@", error); exit(2); }
  [t setResource:a.gpuResourceID atBufferIndex:0];
  [t setResource:b.gpuResourceID atBufferIndex:1];
  [t setResource:c.gpuResourceID atBufferIndex:2];
  [t setResource:output.gpuResourceID atBufferIndex:3];
  return t;
}

static id<MTL4ArgumentTable> table6(id<MTLDevice> d, id<MTLTensor> a,
                                    id<MTLTensor> gate, id<MTLTensor> up,
                                    id<MTLTensor> output, id<MTLBuffer> gateScales,
                                    id<MTLBuffer> upScales) {
  MTL4ArgumentTableDescriptor *desc = [MTL4ArgumentTableDescriptor new];
  desc.maxBufferBindCount = 6;
  NSError *error = nil;
  id<MTL4ArgumentTable> t = [d newArgumentTableWithDescriptor:desc error:&error];
  if (!t) { NSLog(@"table6: %@", error); exit(2); }
  [t setResource:a.gpuResourceID atBufferIndex:0];
  [t setResource:gate.gpuResourceID atBufferIndex:1];
  [t setResource:up.gpuResourceID atBufferIndex:2];
  [t setResource:output.gpuResourceID atBufferIndex:3];
  [t setAddress:gateScales.gpuAddress atIndex:4];
  [t setAddress:upScales.gpuAddress atIndex:5];
  return t;
}

static double seconds(uint64_t ticks) {
  static mach_timebase_info_data_t info;
  static dispatch_once_t once;
  dispatch_once(&once, ^{ mach_timebase_info(&info); });
  return (double)ticks * (double)info.numer / (double)info.denom / 1e9;
}

static uint16_t floatToBFloat(float value) {
  uint32_t bits;
  memcpy(&bits, &value, sizeof(bits));
  uint32_t roundingBias = 0x7fff + ((bits >> 16) & 1);
  return (uint16_t)((bits + roundingBias) >> 16);
}

static float bfloatToFloat(uint16_t value) {
  uint32_t bits = (uint32_t)value << 16;
  float result;
  memcpy(&result, &bits, sizeof(result));
  return result;
}

static double runBatch(id<MTLDevice> d, id<MTL4CommandQueue> q,
                       id<MTL4CommandAllocator> allocator,
                       id<MTLResidencySet> residency, id<MTLSharedEvent> event,
                       uint64_t value, id<MTLComputePipelineState> p,
                       id<MTL4ArgumentTable> t, MTLSize groups,
                       NSInteger simdgroups, int repeats) {
  id<MTL4CommandBuffer> cb = [d newCommandBuffer];
  [cb beginCommandBufferWithAllocator:allocator];
  if (!getenv("MPP_SKIP_RESIDENCY")) [cb useResidencySet:residency];
  id<MTL4ComputeCommandEncoder> encoder = [cb computeCommandEncoder];
  [encoder setComputePipelineState:p];
  [encoder setArgumentTable:t];
  MTLSize threads = MTLSizeMake(p.threadExecutionWidth * simdgroups, 1, 1);
  for (int i = 0; i < repeats; ++i) {
    [encoder dispatchThreadgroups:groups threadsPerThreadgroup:threads];
  }
  [encoder endEncoding];
  [cb endCommandBuffer];
  uint64_t start = mach_continuous_time();
  [q commit:&cb count:1];
  [q signalEvent:event value:value];
  if (![event waitUntilSignaledValue:value timeoutMS:30000]) exit(3);
  uint64_t end = mach_continuous_time();
  [allocator reset];
  return seconds(end - start) / repeats;
}

// Measures the exact integration tax imposed by MLX's current legacy Metal
// command queue: legacy producer -> GPU event -> Metal 4 MPP -> GPU event ->
// legacy consumer. There is deliberately no CPU synchronization between the
// three submissions.
static double runLegacyBridge(
    id<MTLDevice> d, id<MTLCommandQueue> legacyQ, id<MTL4CommandQueue> q,
    id<MTL4CommandAllocator> allocator, id<MTLResidencySet> residency,
    id<MTLSharedEvent> event, uint64_t firstValue,
    id<MTLComputePipelineState> p, id<MTL4ArgumentTable> t, MTLSize groups,
    NSInteger simdgroups, NSArray<id<MTLAllocation>> *allocations) {
  uint64_t start = mach_continuous_time();
  id<MTLResidencySet> activeResidency = residency;
  if (getenv("MPP_TRANSIENT_RESIDENCY")) {
    MTLResidencySetDescriptor *descriptor = [MTLResidencySetDescriptor new];
    descriptor.initialCapacity = allocations.count;
    NSError *error = nil;
    activeResidency =
        [d newResidencySetWithDescriptor:descriptor error:&error];
    if (!activeResidency) {
      NSLog(@"transient residency: %@", error);
      exit(2);
    }
    for (id<MTLAllocation> allocation in allocations) {
      [activeResidency addAllocation:allocation];
    }
    [activeResidency commit];
  }
  id<MTLCommandBuffer> producer = [legacyQ commandBuffer];
  [producer encodeSignalEvent:event value:firstValue];

  [q waitForEvent:event value:firstValue];
  id<MTL4CommandBuffer> mpp = [d newCommandBuffer];
  [mpp beginCommandBufferWithAllocator:allocator];
  if (!getenv("MPP_SKIP_RESIDENCY")) [mpp useResidencySet:activeResidency];
  id<MTL4ComputeCommandEncoder> encoder = [mpp computeCommandEncoder];
  [encoder setComputePipelineState:p];
  [encoder setArgumentTable:t];
  MTLSize threads = MTLSizeMake(p.threadExecutionWidth * simdgroups, 1, 1);
  [encoder dispatchThreadgroups:groups threadsPerThreadgroup:threads];
  [encoder endEncoding];
  [mpp endCommandBuffer];
  uint64_t secondValue = firstValue + 1;

  id<MTLCommandBuffer> consumer = [legacyQ commandBuffer];
  [consumer encodeWaitForEvent:event value:secondValue];
  [producer commit];
  [q commit:&mpp count:1];
  [q signalEvent:event value:secondValue];
  [consumer commit];
  [consumer waitUntilCompleted];
  uint64_t end = mach_continuous_time();
  [allocator reset];
  return seconds(end - start);
}

static double runSingleLegacyBufferBridge(
    id<MTLDevice> d, id<MTLCommandQueue> legacyQ, id<MTL4CommandQueue> q,
    id<MTL4CommandAllocator> allocator, id<MTLResidencySet> residency,
    id<MTLSharedEvent> event, uint64_t firstValue,
    id<MTLComputePipelineState> p, id<MTL4ArgumentTable> t, MTLSize groups,
    NSInteger simdgroups, NSArray<id<MTLAllocation>> *allocations) {
  uint64_t start = mach_continuous_time();
  id<MTLResidencySet> activeResidency = residency;
  if (getenv("MPP_TRANSIENT_RESIDENCY")) {
    MTLResidencySetDescriptor *descriptor = [MTLResidencySetDescriptor new];
    descriptor.initialCapacity = allocations.count;
    NSError *error = nil;
    activeResidency =
        [d newResidencySetWithDescriptor:descriptor error:&error];
    if (!activeResidency) {
      NSLog(@"single-buffer transient residency: %@", error);
      exit(2);
    }
    for (id<MTLAllocation> allocation in allocations) {
      [activeResidency addAllocation:allocation];
    }
    [activeResidency commit];
  }

  uint64_t secondValue = firstValue + 1;
  id<MTLCommandBuffer> legacy = [legacyQ commandBuffer];
  [legacy encodeSignalEvent:event value:firstValue];
  [legacy encodeWaitForEvent:event value:secondValue];

  [q waitForEvent:event value:firstValue];
  id<MTL4CommandBuffer> mpp = [d newCommandBuffer];
  [mpp beginCommandBufferWithAllocator:allocator];
  [mpp useResidencySet:activeResidency];
  id<MTL4ComputeCommandEncoder> encoder = [mpp computeCommandEncoder];
  [encoder setComputePipelineState:p];
  [encoder setArgumentTable:t];
  MTLSize threads = MTLSizeMake(p.threadExecutionWidth * simdgroups, 1, 1);
  [encoder dispatchThreadgroups:groups threadsPerThreadgroup:threads];
  [encoder endEncoding];
  [mpp endCommandBuffer];

  [q commit:&mpp count:1];
  [q signalEvent:event value:secondValue];
  [legacy commit];
  [legacy waitUntilCompleted];
  uint64_t end = mach_continuous_time();
  [allocator reset];
  return seconds(end - start);
}

static int compareDouble(const void *x, const void *y) {
  double a = *(const double *)x, b = *(const double *)y;
  return (a > b) - (a < b);
}

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    NSInteger M = argc > 1 ? strtol(argv[1], 0, 10) : 384;
    NSInteger K = argc > 2 ? strtol(argv[2], 0, 10) : 1024;
    NSInteger N = argc > 3 ? strtol(argv[3], 0, 10) : 2560;
    NSInteger tileM = argc > 4 ? strtol(argv[4], 0, 10) : 64;
    NSInteger tileN = argc > 5 ? strtol(argv[5], 0, 10) : 64;
    NSInteger simdgroups = argc > 6 ? strtol(argv[6], 0, 10) : 4;
    NSInteger groupSize = argc > 7 ? strtol(argv[7], 0, 10) : 32;
    if (M % tileM || N % tileN || K % groupSize || groupSize % 32) {
      fprintf(stderr, "M,N must divide their tiles and K be a multiple of 32\n");
      return 2;
    }
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    NSError *error = nil;
    id<MTLLibrary> l = [d newLibraryWithURL:
        [NSURL fileURLWithPath:@"/tmp/mpp_tensor_probe.metallib"] error:&error];
    if (!l) { NSLog(@"library: %@", error); return 2; }
    id<MTLComputePipelineState> p16 = pipeline(d, l, @"mpp_half_half_matmul");
    id<MTLComputePipelineState> p4 = pipeline(d, l, @"mpp_half_int4_matmul");
    id<MTLComputePipelineState> p84 = pipeline(d, l, @"mpp_int8_int4_matmul");
    id<MTLComputePipelineState> pf16 = pipeline(d, l, @"mpp_half_half_swiglu");
    id<MTLComputePipelineState> pf4 = pipeline(d, l, @"mpp_half_int4_swiglu");
    id<MTLComputePipelineState> pfg4 =
        pipeline(d, l, @"mpp_half_int4_grouped_swiglu");
    id<MTLComputePipelineState> pbf4 =
        pipeline(d, l, @"mpp_bfloat_int4_grouped_swiglu");
    id<MTLTensor> a = tensor(d, MTLTensorDataTypeFloat16, K, M);
    id<MTLTensor> abf = tensor(d, MTLTensorDataTypeBFloat16, K, M);
    id<MTLTensor> a8 = tensor(d, MTLTensorDataTypeInt8, K, M);
    id<MTLTensor> b16 = tensor(d, MTLTensorDataTypeFloat16, N, K);
    id<MTLTensor> b4 = tensor(d, MTLTensorDataTypeInt4, N, K);
    id<MTLTensor> b16Up = tensor(d, MTLTensorDataTypeFloat16, N, K);
    id<MTLTensor> b4Up = tensor(d, MTLTensorDataTypeInt4, N, K);
    id<MTLTensor> c16 = tensor(d, MTLTensorDataTypeFloat16, N, M);
    id<MTLTensor> c4 = tensor(d, MTLTensorDataTypeFloat16, N, M);
    id<MTLTensor> c84 = tensor(d, MTLTensorDataTypeInt32, N, M);
    id<MTLTensor> cf16 = tensor(d, MTLTensorDataTypeFloat16, N, M);
    id<MTLTensor> cf4 = tensor(d, MTLTensorDataTypeFloat16, N, M);
    id<MTLTensor> cfg4 = tensor(d, MTLTensorDataTypeFloat16, N, M);
    id<MTLTensor> cbf4 = tensor(d, MTLTensorDataTypeBFloat16, N, M);
    id<MTLBuffer> abfBacking = nil, b4Backing = nil, b4UpBacking = nil,
                  cbf4Backing = nil;
    id<MTLTensor> abfBuffer = bufferTensor(
        d, MTLTensorDataTypeBFloat16, K, M, &abfBacking);
    id<MTLTensor> b4Buffer = bufferTensor(
        d, MTLTensorDataTypeInt4, N, K, &b4Backing);
    id<MTLTensor> b4UpBuffer = bufferTensor(
        d, MTLTensorDataTypeInt4, N, K, &b4UpBacking);
    id<MTLTensor> cbf4Buffer = bufferTensor(
        d, MTLTensorDataTypeBFloat16, N, M, &cbf4Backing);
    MTLTensorExtents *zero = e2(0, 0);
    _Float16 *aBytes = calloc(M * K, sizeof(_Float16));
    uint16_t *abfBytes = calloc(M * K, sizeof(uint16_t));
    uint16_t *b16Bytes = calloc(K * N, sizeof(uint16_t));
    uint8_t *b4Bytes = calloc(K * N / 2, sizeof(uint8_t));
    int8_t *a8Bytes = calloc(M * K, sizeof(int8_t));
    for (NSInteger i = 0; i < M * K; ++i) {
      aBytes[i] = (_Float16)(1.0 / K);
      abfBytes[i] = floatToBFloat((float)(1.0 / K));
    }
    for (NSInteger i = 0; i < K * N; ++i) b16Bytes[i] = 0x3c00;
    memset(b4Bytes, 0x11, K * N / 2);
    memset(a8Bytes, 1, M * K);
    NSInteger scaleCount = (K / groupSize) * N;
    _Float16 *scaleBytes = calloc(scaleCount, sizeof(_Float16));
    for (NSInteger i = 0; i < scaleCount; ++i) scaleBytes[i] = 1.0;
    id<MTLBuffer> gateScales = [d newBufferWithBytes:scaleBytes
                                             length:scaleCount * sizeof(_Float16)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> upScales = [d newBufferWithBytes:scaleBytes
                                           length:scaleCount * sizeof(_Float16)
                                          options:MTLResourceStorageModeShared];
    free(scaleBytes);
    [a replaceSliceOrigin:zero sliceDimensions:e2(K, M)
                withBytes:aBytes strides:e2(1, K)];
    [abf replaceSliceOrigin:zero sliceDimensions:e2(K, M)
                  withBytes:abfBytes strides:e2(1, K)];
    [b16 replaceSliceOrigin:zero sliceDimensions:e2(N, K)
                  withBytes:b16Bytes strides:e2(1, N)];
    [b4 replaceSliceOrigin:zero sliceDimensions:e2(N, K)
                 withBytes:b4Bytes strides:e2(1, N)];
    [b16Up replaceSliceOrigin:zero sliceDimensions:e2(N, K)
                    withBytes:b16Bytes strides:e2(1, N)];
    [b4Up replaceSliceOrigin:zero sliceDimensions:e2(N, K)
                   withBytes:b4Bytes strides:e2(1, N)];
    [abfBuffer replaceSliceOrigin:zero sliceDimensions:e2(K, M)
                        withBytes:abfBytes strides:e2(1, K)];
    [b4Buffer replaceSliceOrigin:zero sliceDimensions:e2(N, K)
                       withBytes:b4Bytes strides:e2(1, N)];
    [b4UpBuffer replaceSliceOrigin:zero sliceDimensions:e2(N, K)
                         withBytes:b4Bytes strides:e2(1, N)];
    [a8 replaceSliceOrigin:zero sliceDimensions:e2(K, M)
                 withBytes:a8Bytes strides:e2(1, K)];
    free(aBytes); free(abfBytes); free(b16Bytes); free(b4Bytes); free(a8Bytes);
    id<MTL4ArgumentTable> t16 = table(d, a, b16, c16);
    id<MTL4ArgumentTable> t4 = table(d, a, b4, c4);
    id<MTL4ArgumentTable> t84 = table(d, a8, b4, c84);
    id<MTL4ArgumentTable> tf16 = table4(d, a, b16, b16Up, cf16);
    id<MTL4ArgumentTable> tf4 = table4(d, a, b4, b4Up, cf4);
    id<MTL4ArgumentTable> tfg4 =
        table6(d, a, b4, b4Up, cfg4, gateScales, upScales);
    id<MTL4ArgumentTable> tbf4 =
        table6(d, abf, b4, b4Up, cbf4, gateScales, upScales);
    id<MTL4ArgumentTable> tbf4Buffer = table6(
        d, abfBuffer, b4Buffer, b4UpBuffer, cbf4Buffer, gateScales, upScales);
    MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
    rd.initialCapacity = 24;
    id<MTLResidencySet> residency = [d newResidencySetWithDescriptor:rd error:&error];
    for (id<MTLAllocation> x in @[
           a, abf, a8, b16, b4, b16Up, b4Up, c16, c4, c84, cf16, cf4, cfg4,
           cbf4,
           abfBuffer, b4Buffer, b4UpBuffer, cbf4Buffer,
           abfBacking, b4Backing, b4UpBacking, cbf4Backing,
           gateScales, upScales
         ]) [residency addAllocation:x];
    [residency commit];
    MTLResidencySetDescriptor *brd = [MTLResidencySetDescriptor new];
    brd.initialCapacity = 6;
    id<MTLResidencySet> bufferResidency =
        [d newResidencySetWithDescriptor:brd error:&error];
    for (id<MTLAllocation> x in @[
           abfBacking, b4Backing, b4UpBacking, cbf4Backing, gateScales,
           upScales
         ]) [bufferResidency addAllocation:x];
    [bufferResidency commit];
    NSArray<id<MTLAllocation>> *bufferAllocations = @[
      abfBacking, b4Backing, b4UpBacking, cbf4Backing, gateScales, upScales
    ];
    id<MTL4CommandQueue> q = [d newMTL4CommandQueue];
    id<MTLCommandQueue> legacyQ = [d newCommandQueue];
    id<MTL4CommandAllocator> allocator = [d newCommandAllocator];
    id<MTLSharedEvent> event = [d newSharedEvent];
    MTLSize groups = MTLSizeMake(N / tileN, M / tileM, 1);
    uint64_t value = 0;
    const int repeats = M >= 1024 ? 3 : 10;
    for (int i = 0; i < 4; ++i) {
      runBatch(d, q, allocator, residency, event, ++value, p16, t16, groups, simdgroups, repeats);
      runBatch(d, q, allocator, residency, event, ++value, p4, t4, groups, simdgroups, repeats);
      runBatch(d, q, allocator, residency, event, ++value, p84, t84, groups, simdgroups, repeats);
      runBatch(d, q, allocator, residency, event, ++value, pf16, tf16, groups, simdgroups, repeats);
      runBatch(d, q, allocator, residency, event, ++value, pf4, tf4, groups, simdgroups, repeats);
      runBatch(d, q, allocator, residency, event, ++value, pfg4, tfg4, groups, simdgroups, repeats);
      runBatch(d, q, allocator, residency, event, ++value, pbf4, tbf4, groups, simdgroups, repeats);
      runBatch(d, q, allocator, residency, event, ++value, pbf4, tbf4Buffer, groups, simdgroups, repeats);
    }
    enum { count = 15 };
    double s16[count], s4[count], s84[count], sf16[count], sf4[count],
        sfg4[count], sbf4[count], sbf4Buffer[count], sbridge[count],
        ssingleBridge[count];
    for (int i = 0; i < count; ++i) {
      if (i & 1) {
        s4[i] = runBatch(d, q, allocator, residency, event, ++value, p4, t4, groups, simdgroups, repeats);
        s84[i] = runBatch(d, q, allocator, residency, event, ++value, p84, t84, groups, simdgroups, repeats);
        s16[i] = runBatch(d, q, allocator, residency, event, ++value, p16, t16, groups, simdgroups, repeats);
        sf4[i] = runBatch(d, q, allocator, residency, event, ++value, pf4, tf4, groups, simdgroups, repeats);
        sf16[i] = runBatch(d, q, allocator, residency, event, ++value, pf16, tf16, groups, simdgroups, repeats);
        sfg4[i] = runBatch(d, q, allocator, residency, event, ++value, pfg4, tfg4, groups, simdgroups, repeats);
        sbf4[i] = runBatch(d, q, allocator, residency, event, ++value, pbf4, tbf4, groups, simdgroups, repeats);
        sbf4Buffer[i] = runBatch(d, q, allocator, residency, event, ++value, pbf4, tbf4Buffer, groups, simdgroups, repeats);
        sbridge[i] = runLegacyBridge(
            d, legacyQ, q, allocator, bufferResidency, event, value + 1, pbf4,
            tbf4Buffer, groups, simdgroups, bufferAllocations);
        value += 2;
        ssingleBridge[i] = runSingleLegacyBufferBridge(
            d, legacyQ, q, allocator, bufferResidency, event, value + 1, pbf4,
            tbf4Buffer, groups, simdgroups, bufferAllocations);
        value += 2;
      } else {
        s16[i] = runBatch(d, q, allocator, residency, event, ++value, p16, t16, groups, simdgroups, repeats);
        s84[i] = runBatch(d, q, allocator, residency, event, ++value, p84, t84, groups, simdgroups, repeats);
        s4[i] = runBatch(d, q, allocator, residency, event, ++value, p4, t4, groups, simdgroups, repeats);
        sf16[i] = runBatch(d, q, allocator, residency, event, ++value, pf16, tf16, groups, simdgroups, repeats);
        sf4[i] = runBatch(d, q, allocator, residency, event, ++value, pf4, tf4, groups, simdgroups, repeats);
        sfg4[i] = runBatch(d, q, allocator, residency, event, ++value, pfg4, tfg4, groups, simdgroups, repeats);
        sbf4[i] = runBatch(d, q, allocator, residency, event, ++value, pbf4, tbf4, groups, simdgroups, repeats);
        sbf4Buffer[i] = runBatch(d, q, allocator, residency, event, ++value, pbf4, tbf4Buffer, groups, simdgroups, repeats);
        sbridge[i] = runLegacyBridge(
            d, legacyQ, q, allocator, bufferResidency, event, value + 1, pbf4,
            tbf4Buffer, groups, simdgroups, bufferAllocations);
        value += 2;
        ssingleBridge[i] = runSingleLegacyBufferBridge(
            d, legacyQ, q, allocator, bufferResidency, event, value + 1, pbf4,
            tbf4Buffer, groups, simdgroups, bufferAllocations);
        value += 2;
      }
    }
    qsort(s16, count, sizeof(double), compareDouble);
    qsort(s4, count, sizeof(double), compareDouble);
    qsort(s84, count, sizeof(double), compareDouble);
    qsort(sf16, count, sizeof(double), compareDouble);
    qsort(sf4, count, sizeof(double), compareDouble);
    qsort(sfg4, count, sizeof(double), compareDouble);
    qsort(sbf4, count, sizeof(double), compareDouble);
    qsort(sbf4Buffer, count, sizeof(double), compareDouble);
    qsort(sbridge, count, sizeof(double), compareDouble);
    qsort(ssingleBridge, count, sizeof(double), compareDouble);
    _Float16 check16 = 0, check4 = 0, checkf16 = 0, checkf4 = 0, checkfg4 = 0;
    int32_t check84 = 0;
    uint16_t checkbf4Bits = 0;
    MTLTensorExtents *one = e2(1, 1);
    [c16 getBytes:&check16 strides:one fromSliceOrigin:zero sliceDimensions:one];
    [c4 getBytes:&check4 strides:one fromSliceOrigin:zero sliceDimensions:one];
    [c84 getBytes:&check84 strides:one fromSliceOrigin:zero sliceDimensions:one];
    [cf16 getBytes:&checkf16 strides:one fromSliceOrigin:zero sliceDimensions:one];
    [cf4 getBytes:&checkf4 strides:one fromSliceOrigin:zero sliceDimensions:one];
    [cfg4 getBytes:&checkfg4 strides:one fromSliceOrigin:zero sliceDimensions:one];
    [cbf4 getBytes:&checkbf4Bits strides:one fromSliceOrigin:zero sliceDimensions:one];
    float checkbf4 = bfloatToFloat(checkbf4Bits);
    uint16_t checkbf4BufferBits = 0;
    [cbf4Buffer getBytes:&checkbf4BufferBits strides:one
         fromSliceOrigin:zero sliceDimensions:one];
    float checkbf4Buffer = bfloatToFloat(checkbf4BufferBits);
    float expectedProjection = K * (float)((_Float16)(1.0 / K));
    float expectedFused = expectedProjection * expectedProjection /
                          (1.0f + expf(-expectedProjection));
    if (fabsf((float)check16 - expectedProjection) > 0.02f ||
        fabsf((float)check4 - expectedProjection) > 0.02f || check84 != K ||
        fabsf((float)checkf16 - expectedFused) > 0.02f ||
        fabsf((float)checkf4 - expectedFused) > 0.02f ||
        fabsf((float)checkfg4 - expectedFused) > 0.02f ||
        fabsf(checkbf4 - expectedFused) > 0.02f ||
        fabsf(checkbf4Buffer - expectedFused) > 0.02f) {
      fprintf(stderr,
              "parity failure fp16=%g int4=%g int8_int4=%d fused_fp16=%g "
              "fused_int4=%g grouped_int4=%g grouped_bfloat_int4=%g "
              "buffer_bfloat_int4=%g "
              "expected=%g/%g\n",
              (double)check16, (double)check4, check84, (double)checkf16,
              (double)checkf4, (double)checkfg4, (double)checkbf4,
              (double)checkbf4Buffer,
              (double)expectedProjection,
              (double)expectedFused);
      return 4;
    }
    printf("device=%s M=%ld K=%ld N=%ld tile=%ldx%ld/%ld group=%ld "
           "fp16_ms=%.6f half_int4_ms=%.6f half_int4_ratio=%.6f "
           "int8_int4_ms=%.6f int8_int4_ratio=%.6f fused_fp16_ms=%.6f "
           "fused_int4_ms=%.6f fused_ratio=%.6f grouped_int4_ms=%.6f "
           "grouped_vs_fp16=%.6f grouped_bfloat_int4_ms=%.6f "
           "bfloat_vs_half_grouped=%.6f buffer_bfloat_int4_ms=%.6f "
           "buffer_vs_native_tensor=%.6f legacy_bridge_ms=%.6f "
           "bridge_overhead_ms=%.6f single_legacy_buffer_bridge_ms=%.6f "
           "single_bridge_overhead_ms=%.6f\n",
           d.name.UTF8String, (long)M, (long)K, (long)N,
           (long)tileM, (long)tileN, (long)simdgroups,
           (long)groupSize,
           s16[count/2] * 1e3, s4[count/2] * 1e3,
           s4[count/2] / s16[count/2], s84[count/2] * 1e3,
           s84[count/2] / s16[count/2], sf16[count/2] * 1e3,
           sf4[count/2] * 1e3, sf4[count/2] / sf16[count/2],
           sfg4[count/2] * 1e3, sfg4[count/2] / sf16[count/2],
           sbf4[count/2] * 1e3, sbf4[count/2] / sfg4[count/2],
           sbf4Buffer[count/2] * 1e3, sbf4Buffer[count/2] / sbf4[count/2],
           sbridge[count/2] * 1e3,
           (sbridge[count/2] - sbf4Buffer[count/2]) * 1e3,
           ssingleBridge[count/2] * 1e3,
           (ssingleBridge[count/2] - sbf4Buffer[count/2]) * 1e3);
    return 0;
  }
}
