// cost of one round trip to the other card, as an expert split would need once per layer:
// send the layer input (hc x D = 4 x 2048 floats) from card A to card B, run one small kernel there, bring 2048 floats back.
//   hipcc -O2 roundtrip.hip -o roundtrip && ./roundtrip [A=1] [B=0]
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
__global__ void k_small(const float* in, float* out) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < 2048) out[i] = in[i] + in[i + 2048] + in[i + 4096] + in[i + 6144]; }
static double now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
    const int A = argc > 1 ? atoi(argv[1]) : 1, B = argc > 2 ? atoi(argv[2]) : 0, R = 2000;
    const size_t NI = 8192 * 4, NO = 2048 * 4;
    float *a_in, *a_out, *b_in, *b_out, *h;
    hipStream_t sa, sb;
    hipSetDevice(A); hipMalloc(&a_in, NI); hipMalloc(&a_out, NO); hipMemset(a_in, 0, NI); hipStreamCreate(&sa);
    hipSetDevice(B); hipMalloc(&b_in, NI); hipMalloc(&b_out, NO); hipStreamCreate(&sb);
    hipHostMalloc(&h, NI);
    double t;
    // 0: the same work on card A alone (kernel + wait), the cost of any sync point
    hipSetDevice(A);
    for (int r = 0; r < R + 100; ++r) { if (r == 100) t = now(); k_small<<<32, 64, 0, sa>>>(a_in, a_out); hipStreamSynchronize(sa); }
    std::printf("card %d alone, kernel + wait:            %7.1f us\n", A, (now() - t) / R);
    // 1: through pinned host memory
    for (int r = 0; r < R + 100; ++r) {
        if (r == 100) t = now();
        hipSetDevice(A); hipMemcpyAsync(h, a_in, NI, hipMemcpyDeviceToHost, sa); hipStreamSynchronize(sa);
        hipSetDevice(B); hipMemcpyAsync(b_in, h, NI, hipMemcpyHostToDevice, sb); k_small<<<32, 64, 0, sb>>>(b_in, b_out); hipMemcpyAsync(h, b_out, NO, hipMemcpyDeviceToHost, sb); hipStreamSynchronize(sb);
        hipSetDevice(A); hipMemcpyAsync(a_out, h, NO, hipMemcpyHostToDevice, sa); hipStreamSynchronize(sa);
    }
    std::printf("round trip %d -> %d -> %d via pinned host:  %7.1f us\n", A, B, A, (now() - t) / R);
    // 2: direct card-to-card copies
    hipSetDevice(A);
    int ok = hipMemcpyPeer(b_in, B, a_in, A, NI) == hipSuccess;
    for (int r = 0; ok && r < R + 100; ++r) {
        if (r == 100) t = now();
        hipMemcpyPeer(b_in, B, a_in, A, NI);
        hipSetDevice(B); k_small<<<32, 64, 0, sb>>>(b_in, b_out); hipStreamSynchronize(sb);
        hipMemcpyPeer(a_out, A, b_out, B, NO);
        hipSetDevice(A);
    }
    if (ok) std::printf("round trip %d -> %d -> %d via peer copy:    %7.1f us\n", A, B, A, (now() - t) / R); else std::printf("peer copy not available\n");
    return 0;
}
