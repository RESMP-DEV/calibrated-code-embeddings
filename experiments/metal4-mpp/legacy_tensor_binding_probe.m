#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <math.h>

static MTLTensorExtents *e2(NSInteger x, NSInteger y) {
  NSInteger values[] = {x, y};
  return [[MTLTensorExtents alloc] initWithRank:2 values:values];
}

static id<MTLTensor> bufferTensor(id<MTLDevice> device,
                                  MTLTensorDataType type, NSInteger width,
                                  NSInteger height,
                                  id<MTLBuffer> __strong *backing) {
  MTLTensorDescriptor *descriptor = [MTLTensorDescriptor new];
  descriptor.dataType = type;
  descriptor.dimensions = e2(width, height);
  descriptor.strides = e2(1, width);
  descriptor.usage = MTLTensorUsageCompute;
  MTLSizeAndAlign size = [device tensorSizeAndAlignWithDescriptor:descriptor];
  *backing = [device newBufferWithLength:size.size
                                 options:MTLResourceStorageModeShared];
  NSError *error = nil;
  id<MTLTensor> tensor =
      [*backing newTensorWithDescriptor:descriptor offset:0 error:&error];
  if (!tensor) {
    NSLog(@"newTensor: %@", error);
    exit(2);
  }
  return tensor;
}

static uint16_t floatToBFloat(float value) {
  uint32_t bits;
  memcpy(&bits, &value, sizeof(bits));
  uint32_t bias = 0x7fff + ((bits >> 16) & 1);
  return (uint16_t)((bits + bias) >> 16);
}

static float bfloatToFloat(uint16_t value) {
  uint32_t bits = (uint32_t)value << 16;
  float result;
  memcpy(&result, &bits, sizeof(result));
  return result;
}

int main(void) {
  @autoreleasepool {
    const NSInteger M = 64, K = 1024, N = 4608, groupSize = 128;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:
        @"/tmp/mpp_tensor_probe.metallib"] error:&error];
    id<MTLFunction> function =
        [library newFunctionWithName:@"mpp_bfloat_int4_grouped_swiglu"];
    id<MTLComputePipelineState> pipeline =
        [device newComputePipelineStateWithFunction:function error:&error];
    if (!pipeline) {
      NSLog(@"pipeline: %@", error);
      return 2;
    }

    id<MTLBuffer> aBuffer, gateBuffer, upBuffer, outputBuffer;
    id<MTLTensor> a = bufferTensor(
        device, MTLTensorDataTypeBFloat16, K, M, &aBuffer);
    id<MTLTensor> gate = bufferTensor(
        device, MTLTensorDataTypeInt4, N, K, &gateBuffer);
    id<MTLTensor> up = bufferTensor(
        device, MTLTensorDataTypeInt4, N, K, &upBuffer);
    id<MTLTensor> output = bufferTensor(
        device, MTLTensorDataTypeBFloat16, N, M, &outputBuffer);
    uint16_t *aValues = aBuffer.contents;
    for (NSInteger i = 0; i < M * K; ++i) {
      aValues[i] = floatToBFloat(1.0f / K);
    }
    memset(gateBuffer.contents, 0x11, gateBuffer.length);
    memset(upBuffer.contents, 0x11, upBuffer.length);
    NSInteger scaleCount = (K / groupSize) * N;
    id<MTLBuffer> gateScales = [device newBufferWithLength:
        scaleCount * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> upScales = [device newBufferWithLength:
        scaleCount * sizeof(_Float16) options:MTLResourceStorageModeShared];
    _Float16 *gateScaleValues = gateScales.contents;
    _Float16 *upScaleValues = upScales.contents;
    for (NSInteger i = 0; i < scaleCount; ++i) {
      gateScaleValues[i] = 1.0;
      upScaleValues[i] = 1.0;
    }

    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder =
        [commandBuffer computeCommandEncoder];
    if (getenv("MPP_DUMP_TENSOR_SELECTORS")) {
      for (Class cls = object_getClass(encoder); cls; cls = class_getSuperclass(cls)) {
        unsigned int count = 0;
        Method *methods = class_copyMethodList(cls, &count);
        for (unsigned int i = 0; i < count; ++i) {
          const char *name = sel_getName(method_getName(methods[i]));
          if (strcasestr(name, "tensor") || strcasestr(name, "resource") ||
              strcasestr(name, "address")) {
            printf("selector=%s\n", name);
          }
        }
        free(methods);
      }
    }
    [encoder setComputePipelineState:pipeline];
    MTLResourceID resourceIDs[] = {
      a.gpuResourceID, gate.gpuResourceID, up.gpuResourceID,
      output.gpuResourceID
    };
    NSArray<id<MTLBuffer>> *tensorBuffers =
        @[ aBuffer, gateBuffer, upBuffer, outputBuffer ];
    for (NSUInteger i = 0; i < 4; ++i) {
      if (getenv("MPP_LEGACY_BACKING_BUFFERS")) {
        [encoder setBuffer:tensorBuffers[i] offset:0 atIndex:i];
      } else {
        [encoder setBytes:&resourceIDs[i]
                   length:sizeof(resourceIDs[i])
                  atIndex:i];
      }
    }
    [encoder setBuffer:gateScales offset:0 atIndex:4];
    [encoder setBuffer:upScales offset:0 atIndex:5];
    for (id<MTLResource> resource in @[
           aBuffer, gateBuffer, upBuffer, outputBuffer, gateScales, upScales
         ]) {
      [encoder useResource:resource usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    }
    [encoder dispatchThreadgroups:MTLSizeMake(N / 64, 1, 1)
            threadsPerThreadgroup:
                MTLSizeMake(pipeline.threadExecutionWidth * 4, 1, 1)];
    [encoder endEncoding];
    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];
    if (commandBuffer.status == MTLCommandBufferStatusError) {
      NSLog(@"legacy tensor dispatch: %@", commandBuffer.error);
      return 3;
    }
    float actual = bfloatToFloat(((uint16_t *)outputBuffer.contents)[0]);
    float projection = K * (1.0f / K);
    float expected = projection * projection / (1.0f + expf(-projection));
    printf("legacy_tensor_resource_id actual=%g expected=%g\n", actual,
           expected);
    return fabsf(actual - expected) <= 0.02f ? 0 : 4;
  }
}
