// warm.cpp DEV MB SLEEP_US SECONDS: keeps a card's memory busy (a streaming sum over MB megabytes, then SLEEP_US pause).
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
__global__ void k_sum(const float* p, float* out, long n) {
    float s = 0; for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) s += p[i];
    if (threadIdx.x == 0) out[blockIdx.x] = s;
}
int main(int argc, char** argv) {
    int dev = atoi(argv[1]); long mb = atol(argv[2]); int us = atoi(argv[3]); int secs = atoi(argv[4]);
    hipSetDevice(dev); float *p, *o; long n = mb * 1024 * 1024 / 4;
    hipMalloc(&p, n * 4); hipMalloc(&o, 4096 * 4); hipMemset(p, 0, n * 4);
    auto t0 = std::chrono::steady_clock::now(); long it = 0;
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < secs) {
        k_sum<<<2048, 256>>>(p, o, n); hipDeviceSynchronize(); ++it;
        if (us > 0) std::this_thread::sleep_for(std::chrono::microseconds(us));
    }
    printf("%ld iterations\n", it); return 0;
}
