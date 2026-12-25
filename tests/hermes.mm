#include "hermes.hpp"

// Emit the output matrices as BF16. The independent Python reference reads
// the original safetensors, without using the loader's offsets or BF16 code.
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 2) return 2;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        Hermes h;
        h.load(device,argv[1]);
        id<MTLCommandQueue> queue = [device newCommandQueue];
        for (int rows : {1, 8, 33}) {
            for (int i = 0; i < 40; ++i) {
                @autoreleasepool {
                    auto &w = h.weights[i];
                    auto x = [device newBufferWithLength:rows*w.in*2 options:MTLResourceStorageModeShared];
                    auto out = [device newBufferWithLength:rows*w.out*2 options:MTLResourceStorageModeShared];
                    auto input = (uint16_t *)x.contents;
                    auto base = (float *)h.base.contents;
                    for (int j = 0; j < rows*w.in; ++j)
                        input[j] = Hermes::bf16(float((j*71+13)%101-50)/64.0f);
                    for (int j = 0; j < rows*w.out; ++j)
                        base[j] = float(j%13-6)/128.0f;
                    auto cb = [queue commandBuffer];
                    auto enc = [cb computeCommandEncoder];
                    h.add(enc,4*(i/4)+3,Hermes::Projection(i%4),rows,x,out);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) return 3;
                    if (std::fwrite(out.contents, 2, rows*w.out, stdout) != rows*w.out) return 4;
                }
            }
        }
        return 0;
    }
}
