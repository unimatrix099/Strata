// empty-kernel cost inside a captured hipGraph: chains of K empty kernels (1 block x 64 threads), and of K tiny kernels that read/write 4 KB, launched as one graph
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
__global__ void k_empty() {}
__global__ void k_tiny(float* p) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < 1024) p[i] = p[i] * 1.0001f + 1.0f; }
int main(int argc, char** argv) {
    int dev = argc > 1 ? atoi(argv[1]) : 1;
    hipSetDevice(dev);
    hipStream_t s; hipStreamCreate(&s);
    float* p; hipMalloc(&p, 4096 * 4);
    for (int kind = 0; kind < 2; ++kind)
    for (int K : {100, 500, 1000, 2000}) {
        hipGraph_t g; hipGraphExec_t ge;
        hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal);
        for (int k = 0; k < K; ++k) { if (kind == 0) k_empty<<<1, 64, 0, s>>>(); else k_tiny<<<16, 64, 0, s>>>(p); }
        hipStreamEndCapture(s, &g);
        hipGraphInstantiate(&ge, g, nullptr, nullptr, 0);
        for (int w = 0; w < 5; ++w) hipGraphLaunch(ge, s);
        hipStreamSynchronize(s);
        const int R = 50;
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < R; ++r) hipGraphLaunch(ge, s);
        hipStreamSynchronize(s);
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / R;
        printf("%s K=%d: %.0f us per graph, %.2f us per kernel\n", kind ? "tiny " : "empty", K, us, us / K);
        hipGraphExecDestroy(ge); hipGraphDestroy(g);
    }
    return 0;
}
