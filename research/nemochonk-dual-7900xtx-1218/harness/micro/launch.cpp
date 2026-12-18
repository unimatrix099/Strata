#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
__global__ void k_tiny(float* p, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) p[i] += 1.0f; }
__global__ void k_mid(float* p, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { float s = p[i]; for (int k = 0; k < 64; ++k) s = s * 1.0001f + 0.5f; p[i] = s; } }
int main() {
  hipSetDevice(1); float* d; hipMalloc(&d, 1 << 22); hipMemset(d, 0, 1 << 22);
  hipStream_t st; hipStreamCreate(&st);
  for (int sz : {256, 3072, 65536}) for (int rep = 0; rep < 2; ++rep) {
    int N = 20000; auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < N; ++i) hipLaunchKernelGGL(k_tiny, dim3((sz + 255) / 256), dim3(256), 0, st, d, sz);
    auto t1 = std::chrono::steady_clock::now(); hipStreamSynchronize(st); auto t2 = std::chrono::steady_clock::now();
    printf("tiny n=%6d: submit %.2f us/launch, total %.2f us/launch\n", sz, std::chrono::duration<double, std::micro>(t1 - t0).count() / N, std::chrono::duration<double, std::micro>(t2 - t0).count() / N);
  }
  return 0;
}
