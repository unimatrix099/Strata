// bw.cpp DEV: raw VRAM read bandwidth of the card - kernels that only read a 2 GB buffer (no arithmetic to speak of).
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
struct u4 { unsigned x, y, z, w; };
// one wave reads consecutive 16-byte words: lane l of block b reads word (b * BS + i * 32 + l) ...
template <int W> __global__ void k_rd16(const u4* p, unsigned* out, long nwords, int per_lane) {
    long base = ((long)blockIdx.x * blockDim.x + threadIdx.x);
    unsigned s = 0;
    long stride = (long)gridDim.x * blockDim.x;
    for (int i = 0; i < per_lane; ++i) { long j = base + (long)i * stride; if (j < nwords) { u4 v = p[j]; s += v.x ^ v.y ^ v.z ^ v.w; } }
    if (s == 0x12345678u) out[0] = s;
}
// block-contiguous: each block owns a contiguous chunk, lanes interleave inside it (like a GEMV row block)
__global__ void k_rd16_chunk(const u4* p, unsigned* out, long nwords, int per_lane) {
    long base = (long)blockIdx.x * blockDim.x * per_lane + threadIdx.x;
    unsigned s = 0;
    for (int i = 0; i < per_lane; ++i) { long j = base + (long)i * blockDim.x; if (j < nwords) { u4 v = p[j]; s += v.x ^ v.y ^ v.z ^ v.w; } }
    if (s == 0x12345678u) out[0] = s;
}
__global__ void k_rd4_chunk(const unsigned* p, unsigned* out, long nwords, int per_lane) {
    long base = (long)blockIdx.x * blockDim.x * per_lane + threadIdx.x;
    unsigned s = 0;
    for (int i = 0; i < per_lane; ++i) { long j = base + (long)i * blockDim.x; if (j < nwords) s += p[j]; }
    if (s == 0x12345678u) out[0] = s;
}
static double now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
    hipSetDevice(atoi(argv[1]));
    const long bytes = 2000L << 20; void* p; unsigned* o; hipMalloc(&p, bytes); hipMalloc(&o, 64); hipMemset(p, 1, bytes);
    hipDeviceSynchronize();
    auto bench = [&](const char* name, auto launch) {
        for (int i = 0; i < 3; ++i) launch(); hipDeviceSynchronize();
        double t0 = now(); const int it = 20; for (int i = 0; i < it; ++i) launch(); hipDeviceSynchronize();
        double us = (now() - t0) / it; printf("%-44s %8.1f us  %5.0f GB/s\n", name, us, bytes / 1e3 / us);
    };
    const long n16 = bytes / 16, n4 = bytes / 4;
    for (int bs : {128, 256}) for (int pl : {4, 16, 64}) {
        char nm[80]; long blocks = n16 / ((long)bs * pl);
        snprintf(nm, 80, "16-byte loads, block %d, %d loads/lane", bs, pl);
        bench(nm, [&] { k_rd16_chunk<<<blocks, bs>>>((const u4*)p, o, n16, pl); });
    }
    for (int pl : {16, 64}) { char nm[80]; long blocks = n4 / (256L * pl); snprintf(nm, 80, "4-byte loads, block 256, %d loads/lane", pl);
        bench(nm, [&] { k_rd4_chunk<<<blocks, 256>>>((const unsigned*)p, o, n4, pl); }); }
    for (int g : {4096, 65536}) { char nm[80]; int pl = (int)(n16 / ((long)g * 256)) + 1; snprintf(nm, 80, "16-byte grid-stride, %d blocks", g);
        bench(nm, [&] { k_rd16<0><<<g, 256>>>((const u4*)p, o, n16, pl); }); }
    return 0;
}
