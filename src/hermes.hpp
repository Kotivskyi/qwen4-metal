#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

// This loader accepts only the pinned Qwen4 35B Hermes adapter. It does not
// interpret arbitrary PEFT code or accept partially supported adapters.
struct Hermes {
    static constexpr int rank = 32;
    static constexpr int projections = 40;
    static constexpr int maxRows = 2048;
    enum Projection { Q, K, V, O };

    struct Pair {
        id<MTLBuffer> a = nil, b = nil;
        int in = 0, out = 0;
    };
    Pair weights[projections];
    id<MTLBuffer> base = nil, intermediate = nil;
    id<MTLComputePipelineState> down = nil, up = nil;

    [[noreturn]] static void fail(const char *reason) {
        std::fprintf(stderr, "Hermes LoRA: %s\n", reason);
        std::exit(2);
    }

    static NSData *checked(NSString *dir, NSString *name, const char *sha, NSUInteger size) {
        NSData *bytes = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:name]
                                              options:NSDataReadingMappedIfSafe error:nil];
        if (!bytes || bytes.length != size) fail("Missing file or wrong size. Run tools/hermes.py.");
        unsigned char digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(bytes.bytes, (CC_LONG)size, digest);
        char hex[65];
        for (int i = 0; i < 32; ++i) std::snprintf(hex + 2*i, 3, "%02x", digest[i]);
        if (std::strcmp(hex,sha)) fail("Unexpected adapter digest. Use the pinned revision.");
        return bytes;
    }

    static uint16_t bf16(float x) {
        uint32_t bits;
        std::memcpy(&bits, &x, sizeof(x));
        return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
    }

    // One simdgroup per A row. Accumulate in FP32, then store a BF16
    // rank vector. Add B times that vector to the unrounded base output.
    static constexpr const char *source = R"HERMES(
#include <metal_stdlib>
using namespace metal;
kernel void hermes_down(device const bfloat4 *x [[buffer(0)]],
                        device const bfloat4 *a [[buffer(1)]],
                        device bfloat *t [[buffer(2)]],
                        constant uint &width [[buffer(3)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    uint r = group.x * 4 + sg;
    uint stride = width / 4;
    float sum = 0.0f;
    for (uint j = lane; j < stride; j += 32)
        sum += dot(float4(x[group.y * stride + j]), float4(a[r * stride + j]));
    sum = simd_sum(sum);
    if (!lane) t[group.y * 32 + r] = bfloat(sum);
}
kernel void hermes_up(device const bfloat4 *t [[buffer(0)]],
                      device const bfloat4 *b [[buffer(1)]],
                      device const float *base [[buffer(2)]],
                      device bfloat *output [[buffer(3)]],
                      constant uint &width [[buffer(4)]],
                      uint2 i [[thread_position_in_grid]]) {
    float sum = 0.0f;
    for (uint j = 0; j < 8; ++j)
        sum += dot(float4(t[i.y * 8 + j]), float4(b[i.x * 8 + j]));
    uint offset = i.y * width + i.x;
    output[offset] = bfloat(base[offset] + 2.0f * sum);
}
)HERMES";

    void load(id<MTLDevice> device, const std::string &path) {
        @autoreleasepool {
            NSString *dir = [NSString stringWithUTF8String:path.c_str()];
            checked(dir, @"adapter_config.json",
                    "3e189e648261bbbc10beaf49ab8ebd7929da41f4af405554015d9e9be43ae388", 1149);
            NSData *file = checked(dir, @"adapter_model.safetensors",
                    "d84015372ade6942268be528ddaaeaece42958905de8b94c9bd34e41fdad3588", 27537056);
            uint64_t length;
            std::memcpy(&length, file.bytes, sizeof(length));
            if (length > file.length - 8) fail("Invalid tensor header");
            NSData *header = [file subdataWithRange:NSMakeRange(8, length)];
            NSDictionary *desc = [NSJSONSerialization JSONObjectWithData:header options:0 error:nil];
            if (desc.count != 80 + (desc[@"__metadata__"] != nil)) fail("Expected 80 tensors");
            auto allocate = [&](NSUInteger size) {
                id<MTLBuffer> buf = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
                if (!buf) fail("Metal allocation failed");
                return buf;
            };
            auto matrix = [&](NSString *key, int rows, int cols) {
                NSDictionary *info = desc[key];
                NSArray *shape = info[@"shape"], *range = info[@"data_offsets"];
                if (![info[@"dtype"] isEqualToString:@"F32"] || shape.count != 2 || range.count != 2 ||
                    [shape[0] intValue] != rows || [shape[1] intValue] != cols) fail("Invalid tensor or shape");
                NSUInteger off = [range[0] unsignedIntegerValue], end = [range[1] unsignedIntegerValue];
                if (end > file.length - 8 - length || off > end || end-off != rows*cols*sizeof(float))
                    fail("Invalid tensor offsets");
                auto data = (const float *)((const uint8_t *)file.bytes + 8 + length + off);
                id<MTLBuffer> buf = allocate(rows * cols * sizeof(uint16_t));
                auto out = (uint16_t *)buf.contents;
                for (int i = 0; i < rows * cols; ++i) out[i] = bf16(data[i]);
                return buf;
            };
            const char *names[] = {"q", "k", "v", "o"};
            const int outputs[] = {8192, 512, 512, 2048};
            for (int i = 0; i < projections; ++i) {
                int p = i % 4;
                auto &w = weights[i];
                w.in = (p == O ? 4096 : 2048);
                w.out = outputs[p];
                NSString *prefix = [NSString stringWithFormat:
                    @"base_model.model.model.language_model.layers.%d.self_attn.%s_proj.lora_",
                    4*(i/4)+3, names[p]];
                w.a = matrix([prefix stringByAppendingString:@"A.weight"], rank, w.in);
                w.b = matrix([prefix stringByAppendingString:@"B.weight"], w.out, rank);
            }
            base = allocate(maxRows * 8192 * sizeof(float));
            intermediate = allocate(maxRows * rank * sizeof(uint16_t));
            NSError *error = nil;
            MTLCompileOptions *opts = [MTLCompileOptions new];
            opts.languageVersion = MTLLanguageVersion3_1;
            id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                      options:opts error:&error];
            if (!lib) fail(error.localizedDescription.UTF8String);
            down = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hermes_down"] error:&error];
            if (!down) fail(error.localizedDescription.UTF8String);
            up = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hermes_up"] error:&error];
            if (!up) fail(error.localizedDescription.UTF8String);
            std::fprintf(stderr, "Hermes LoRA active: 40 projections, rank 32, alpha 64, scale 2\n");
        }
    }

    void add(id<MTLComputeCommandEncoder> enc, int layer, Projection p, int rows,
             id<MTLBuffer> x, id<MTLBuffer> y) const {
        if (layer < 3 || layer > 39 || layer % 4 != 3 || rows < 1 || rows > maxRows)
            fail("Invalid projection dispatch");
        const auto &w = weights[4*(layer/4)+p];
        [enc setComputePipelineState:down];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:w.a offset:0 atIndex:1];
        [enc setBuffer:intermediate offset:0 atIndex:2];
        [enc setBytes:&w.in length:sizeof(w.in) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(8,rows,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc setComputePipelineState:up];
        [enc setBuffer:intermediate offset:0 atIndex:0];
        [enc setBuffer:w.b offset:0 atIndex:1];
        [enc setBuffer:base offset:0 atIndex:2];
        [enc setBuffer:y offset:0 atIndex:3];
        [enc setBytes:&w.out length:sizeof(w.out) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(w.out/128,rows,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
};
