#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <mach/mach_time.h>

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

static double seconds(uint64_t ticks) {
  static mach_timebase_info_data_t info;
  static dispatch_once_t once;
  dispatch_once(&once, ^{ mach_timebase_info(&info); });
  return (double)ticks * (double)info.numer / (double)info.denom / 1e9;
}

static double runBatch(id<MTLDevice> d, id<MTL4CommandQueue> q,
                       id<MTL4CommandAllocator> allocator,
                       id<MTLResidencySet> residency, id<MTLSharedEvent> event,
                       uint64_t value, id<MTLComputePipelineState> p,
                       id<MTL4ArgumentTable> t, MTLSize groups,
                       NSInteger simdgroups, int repeats) {
  id<MTL4CommandBuffer> cb = [d newCommandBuffer];
  [cb beginCommandBufferWithAllocator:allocator];
  [cb useResidencySet:residency];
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
    if (M % tileM || N % tileN || K % 32) {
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
    id<MTLTensor> a = tensor(d, MTLTensorDataTypeFloat16, K, M);
    id<MTLTensor> a8 = tensor(d, MTLTensorDataTypeInt8, K, M);
    id<MTLTensor> b16 = tensor(d, MTLTensorDataTypeFloat16, N, K);
    id<MTLTensor> b4 = tensor(d, MTLTensorDataTypeInt4, N, K);
    id<MTLTensor> c16 = tensor(d, MTLTensorDataTypeFloat16, N, M);
    id<MTLTensor> c4 = tensor(d, MTLTensorDataTypeFloat16, N, M);
    id<MTLTensor> c84 = tensor(d, MTLTensorDataTypeInt32, N, M);
    MTLTensorExtents *zero = e2(0, 0);
    uint16_t *aBytes = calloc(M * K, sizeof(uint16_t));
    uint16_t *b16Bytes = calloc(K * N, sizeof(uint16_t));
    uint8_t *b4Bytes = calloc(K * N / 2, sizeof(uint8_t));
    int8_t *a8Bytes = calloc(M * K, sizeof(int8_t));
    for (NSInteger i = 0; i < M * K; ++i) aBytes[i] = 0x3c00;
    for (NSInteger i = 0; i < K * N; ++i) b16Bytes[i] = 0x3c00;
    memset(b4Bytes, 0x11, K * N / 2);
    memset(a8Bytes, 1, M * K);
    [a replaceSliceOrigin:zero sliceDimensions:e2(K, M)
                withBytes:aBytes strides:e2(1, K)];
    [b16 replaceSliceOrigin:zero sliceDimensions:e2(N, K)
                  withBytes:b16Bytes strides:e2(1, N)];
    [b4 replaceSliceOrigin:zero sliceDimensions:e2(N, K)
                 withBytes:b4Bytes strides:e2(1, N)];
    [a8 replaceSliceOrigin:zero sliceDimensions:e2(K, M)
                 withBytes:a8Bytes strides:e2(1, K)];
    free(aBytes); free(b16Bytes); free(b4Bytes); free(a8Bytes);
    id<MTL4ArgumentTable> t16 = table(d, a, b16, c16);
    id<MTL4ArgumentTable> t4 = table(d, a, b4, c4);
    id<MTL4ArgumentTable> t84 = table(d, a8, b4, c84);
    MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
    rd.initialCapacity = 7;
    id<MTLResidencySet> residency = [d newResidencySetWithDescriptor:rd error:&error];
    for (id<MTLAllocation> x in @[a, a8, b16, b4, c16, c4, c84]) [residency addAllocation:x];
    [residency commit];
    id<MTL4CommandQueue> q = [d newMTL4CommandQueue];
    id<MTL4CommandAllocator> allocator = [d newCommandAllocator];
    id<MTLSharedEvent> event = [d newSharedEvent];
    MTLSize groups = MTLSizeMake(N / tileN, M / tileM, 1);
    uint64_t value = 0;
    const int repeats = M >= 1024 ? 3 : 10;
    for (int i = 0; i < 4; ++i) {
      runBatch(d, q, allocator, residency, event, ++value, p16, t16, groups, simdgroups, repeats);
      runBatch(d, q, allocator, residency, event, ++value, p4, t4, groups, simdgroups, repeats);
      runBatch(d, q, allocator, residency, event, ++value, p84, t84, groups, simdgroups, repeats);
    }
    enum { count = 15 };
    double s16[count], s4[count], s84[count];
    for (int i = 0; i < count; ++i) {
      if (i & 1) {
        s4[i] = runBatch(d, q, allocator, residency, event, ++value, p4, t4, groups, simdgroups, repeats);
        s84[i] = runBatch(d, q, allocator, residency, event, ++value, p84, t84, groups, simdgroups, repeats);
        s16[i] = runBatch(d, q, allocator, residency, event, ++value, p16, t16, groups, simdgroups, repeats);
      } else {
        s16[i] = runBatch(d, q, allocator, residency, event, ++value, p16, t16, groups, simdgroups, repeats);
        s84[i] = runBatch(d, q, allocator, residency, event, ++value, p84, t84, groups, simdgroups, repeats);
        s4[i] = runBatch(d, q, allocator, residency, event, ++value, p4, t4, groups, simdgroups, repeats);
      }
    }
    qsort(s16, count, sizeof(double), compareDouble);
    qsort(s4, count, sizeof(double), compareDouble);
    qsort(s84, count, sizeof(double), compareDouble);
    _Float16 check16 = 0, check4 = 0;
    int32_t check84 = 0;
    MTLTensorExtents *one = e2(1, 1);
    [c16 getBytes:&check16 strides:one fromSliceOrigin:zero sliceDimensions:one];
    [c4 getBytes:&check4 strides:one fromSliceOrigin:zero sliceDimensions:one];
    [c84 getBytes:&check84 strides:one fromSliceOrigin:zero sliceDimensions:one];
    if ((float)check16 != (float)K || (float)check4 != (float)K || check84 != K) {
      fprintf(stderr, "parity failure fp16=%g half_int4=%g int8_int4=%d expected=%ld\n",
              (double)check16, (double)check4, check84, (long)K);
      return 4;
    }
    printf("device=%s M=%ld K=%ld N=%ld tile=%ldx%ld/%ld fp16_ms=%.6f half_int4_ms=%.6f half_int4_ratio=%.6f int8_int4_ms=%.6f int8_int4_ratio=%.6f\n",
           d.name.UTF8String, (long)M, (long)K, (long)N,
           (long)tileM, (long)tileN, (long)simdgroups,
           s16[count/2] * 1e3, s4[count/2] * 1e3,
           s4[count/2] / s16[count/2], s84[count/2] * 1e3,
           s84[count/2] / s16[count/2]);
    return 0;
  }
}
