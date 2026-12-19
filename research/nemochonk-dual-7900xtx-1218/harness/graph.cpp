// graph.cpp DEV N: a chain of N tiny kernels on one stream, launched eagerly vs as one captured hipGraph.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
__global__ void k_tiny(float* p, int n, float a) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) p[i] = p[i] * 0.999f + a; }
static double now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
    int dev = atoi(argv[1]), N = atoi(argv[2]); hipSetDevice(dev);
    hipStream_t st; hipStreamCreate(&st);
    float* p; hipMalloc(&p, 3072 * 4); hipMemset(p, 0, 3072 * 4);
    const int iters = 2000;
    for (int w = 0; w < 200; ++w) { for (int i = 0; i < N; ++i) k_tiny<<<12, 256, 0, st>>>(p, 3072, 1.0f); hipStreamSynchronize(st); }
    double t0 = now();
    for (int it = 0; it < iters; ++it) { for (int i = 0; i < N; ++i) k_tiny<<<12, 256, 0, st>>>(p, 3072, 1.0f); hipStreamSynchronize(st); }
    double eager = (now() - t0) / iters;
    hipGraph_t g; hipGraphExec_t ex;
    hipError_t e = hipStreamBeginCapture(st, hipStreamCaptureModeGlobal);
    if (e != hipSuccess) { printf("begin capture failed: %s\n", hipGetErrorString(e)); return 1; }
    for (int i = 0; i < N; ++i) k_tiny<<<12, 256, 0, st>>>(p, 3072, 1.0f);
    e = hipStreamEndCapture(st, &g);
    if (e != hipSuccess) { printf("end capture failed: %s\n", hipGetErrorString(e)); return 1; }
    e = hipGraphInstantiate(&ex, g, nullptr, nullptr, 0);
    if (e != hipSuccess) { printf("instantiate failed: %s\n", hipGetErrorString(e)); return 1; }
    for (int w = 0; w < 200; ++w) { hipGraphLaunch(ex, st); hipStreamSynchronize(st); }
    t0 = now();
    for (int it = 0; it < iters; ++it) { e = hipGraphLaunch(ex, st); hipStreamSynchronize(st); }
    double graph = (now() - t0) / iters;
    float h[4]; hipMemcpy(h, p, 16, hipMemcpyDeviceToHost);
    printf("N=%d: eager %.1f us (%.2f us/kernel) | graph %.1f us (%.2f us/kernel) | launch err %s | p[0]=%.3f\n", N, eager, eager / N, graph, graph / N, hipGetErrorString(e), h[0]);
    return 0;
}
