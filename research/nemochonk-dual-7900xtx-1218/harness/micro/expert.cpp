// Micro-benchmark: MXFP4 expert W1/W2 decode kernels on gfx1100. Variant 0 = engine code (HIP path), others = candidates.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>
#include <cstdint>
typedef uint16_t bf16_t;
struct u4 { uint32_t x, y, z, w; };
__device__ __forceinline__ float e8m0(uint8_t e) { if (e == 0) return 0.0f; return __uint_as_float((uint32_t)e << 23); }
__device__ __forceinline__ float e2m1_2x_reg(uint32_t nib) {
    uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    float v = (float)mag;
    uint32_t bits = __float_as_uint(v) | ((nib & 8u) << 28);
    return __uint_as_float(bits);
}
__device__ __forceinline__ float lo16(uint32_t p) { return __uint_as_float((p & 0xFFFFu) << 16); }
__device__ __forceinline__ float hi16(uint32_t p) { return __uint_as_float(p & 0xFFFF0000u); }
// --- variant 0: engine
__device__ __forceinline__ float dot8_v0(uint32_t packed, u4 xv) {
    float s = e2m1_2x_reg(packed) * lo16(xv.x);
    s = fmaf(e2m1_2x_reg(packed >> 4),  hi16(xv.x), s);
    s = fmaf(e2m1_2x_reg(packed >> 8),  lo16(xv.y), s);
    s = fmaf(e2m1_2x_reg(packed >> 12), hi16(xv.y), s);
    s = fmaf(e2m1_2x_reg(packed >> 16), lo16(xv.z), s);
    s = fmaf(e2m1_2x_reg(packed >> 20), hi16(xv.z), s);
    s = fmaf(e2m1_2x_reg(packed >> 24), lo16(xv.w), s);
    s = fmaf(e2m1_2x_reg(packed >> 28), hi16(xv.w), s);
    return s;
}
// --- variant 1: 16-entry float table (same values, same order)
static const __device__ float kTbl[16] = {0, 1, 2, 3, 4, 6, 8, 12, -0.0f, -1, -2, -3, -4, -6, -8, -12};
__device__ __forceinline__ float dot8_v1(uint32_t packed, u4 xv) {
    float s = kTbl[packed & 15u] * lo16(xv.x);
    s = fmaf(kTbl[(packed >> 4) & 15u],  hi16(xv.x), s);
    s = fmaf(kTbl[(packed >> 8) & 15u],  lo16(xv.y), s);
    s = fmaf(kTbl[(packed >> 12) & 15u], hi16(xv.y), s);
    s = fmaf(kTbl[(packed >> 16) & 15u], lo16(xv.z), s);
    s = fmaf(kTbl[(packed >> 20) & 15u], hi16(xv.z), s);
    s = fmaf(kTbl[(packed >> 24) & 15u], lo16(xv.w), s);
    s = fmaf(kTbl[packed >> 28],         hi16(xv.w), s);
    return s;
}
// --- variant 2: magnitudes through v_perm_b32 (4 nibbles at a time), sign by xor of the float sign bit
__device__ __forceinline__ uint32_t mag4(uint32_t n16) {   // 4 nibbles -> 4 bytes of 2x magnitude
    uint32_t sel = (n16 & 0x7u) | ((n16 & 0x70u) << 4) | ((n16 & 0x700u) << 8) | ((n16 & 0x7000u) << 12);
    return __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, sel);   // bytes 0-3 from 2nd operand, 4-7 from 1st
}
__device__ __forceinline__ float sgnf(uint32_t magbyte, uint32_t packed, int sh) {
    return __uint_as_float(__float_as_uint((float)magbyte) | (((packed >> sh) & 8u) << 28));
}
__device__ __forceinline__ float dot8_v2(uint32_t packed, u4 xv) {
    const uint32_t m0 = mag4(packed & 0xFFFFu), m1 = mag4(packed >> 16);
    float s = sgnf(m0 & 255u, packed, 0) * lo16(xv.x);
    s = fmaf(sgnf((m0 >> 8) & 255u, packed, 4),  hi16(xv.x), s);
    s = fmaf(sgnf((m0 >> 16) & 255u, packed, 8), lo16(xv.y), s);
    s = fmaf(sgnf(m0 >> 24, packed, 12),         hi16(xv.y), s);
    s = fmaf(sgnf(m1 & 255u, packed, 16),        lo16(xv.z), s);
    s = fmaf(sgnf((m1 >> 8) & 255u, packed, 20), hi16(xv.z), s);
    s = fmaf(sgnf((m1 >> 16) & 255u, packed, 24),lo16(xv.w), s);
    s = fmaf(sgnf(m1 >> 24, packed, 28),         hi16(xv.w), s);
    return s;
}
template <int V> __device__ __forceinline__ float dot8(uint32_t p, u4 x) {
    if (V == 0) return dot8_v0(p, x); if (V == 1) return dot8_v1(p, x); return dot8_v2(p, x);
}
template <int V> __device__ __forceinline__ float dot32(u4 wv, float sc_half, const u4* x) {
    float b = dot8<V>(wv.x, x[0]) + dot8<V>(wv.y, x[1]) + dot8<V>(wv.z, x[2]) + dot8<V>(wv.w, x[3]);
    return b * sc_half;
}
__device__ __forceinline__ bf16_t f2bf(float f) { uint32_t u = __float_as_uint(f); u += 0x7FFFu + ((u >> 16) & 1u); return (bf16_t)(u >> 16); }
__device__ __forceinline__ float relu2(float x, float cs, float ic) { float y = fminf(fmaxf(x, 0.0f), cs); return y * y * ic; }

template <int V> __global__ void __launch_bounds__(128, 4) k_w1(const bf16_t* latent_in, const uint8_t* const* w1p, const uint8_t* const* s1p,
    const int32_t* tok_idx, bf16_t* inter_out, int inter_dim, int latent_dim, float cs, float ic) {
    const int task_i = blockIdx.y, sub_wid = threadIdx.x >> 3, sub_lane = threadIdx.x & 7, row = blockIdx.x * 16 + sub_wid;
    if (row >= inter_dim) return;
    const int tok = tok_idx[task_i]; const int nb = latent_dim >> 5;
    const u4* wp = (const u4*)(w1p[task_i] + (int64_t)row * (latent_dim >> 1));
    const uint8_t* sp = s1p[task_i] + (int64_t)row * nb;
    const u4* xp = (const u4*)(latent_in + (int64_t)tok * latent_dim);
    float acc = 0.0f;
    for (int blk = sub_lane; blk < nb; blk += 8) { u4 wv = wp[blk]; float sch = 0.5f * e8m0(sp[blk]); acc += dot32<V>(wv, sch, xp + (blk << 2)); }
    acc += __shfl_xor(acc, 4); acc += __shfl_xor(acc, 2); acc += __shfl_xor(acc, 1);
    if (sub_lane == 0) inter_out[(int64_t)task_i * inter_dim + row] = f2bf(relu2(acc, cs, ic));
}
template <int V> __global__ void __launch_bounds__(128, 4) k_w2(const bf16_t* inter_in, const uint8_t* const* w2p, const uint8_t* const* s2p,
    const int32_t* tok_idx, const float* weights, float* latent_accum, int latent_dim, int inter_dim) {
    const int task_i = blockIdx.y, wid = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 4 + wid;
    if (row >= latent_dim) return;
    const int nb = inter_dim >> 5;
    const u4* wp = (const u4*)(w2p[task_i] + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = s2p[task_i] + (int64_t)row * nb;
    const u4* xp = (const u4*)(inter_in + (int64_t)task_i * inter_dim);
    float acc = 0.0f;
    for (int blk = lane; blk < nb; blk += 32) { u4 wv = wp[blk]; float sch = 0.5f * e8m0(sp[blk]); acc += dot32<V>(wv, sch, xp + (blk << 2)); }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
    if (lane == 0) atomicAdd(&latent_accum[(int64_t)tok_idx[task_i] * latent_dim + row], acc * weights[task_i]);
}
template <int V> void run(const bf16_t* lat, const uint8_t* const* w1p, const uint8_t* const* s1p, const uint8_t* const* w2p, const uint8_t* const* s2p,
    const int32_t* tok, const float* wts, bf16_t* inter, float* accum, int nt, int L, int I, hipStream_t st) {
    hipLaunchKernelGGL(k_w1<V>, dim3((I + 15) / 16, nt), dim3(128), 0, st, lat, w1p, s1p, tok, inter, I, L, 16.0f, 1.0f / 16.0f);
    hipLaunchKernelGGL(k_w2<V>, dim3((L + 3) / 4, nt), dim3(128), 0, st, inter, w2p, s2p, tok, wts, accum, L, I);
}
int main(int argc, char** argv) {
    const int L = 768, I = 4096, NE = 64; int nt = argc > 1 ? atoi(argv[1]) : 5;
    hipSetDevice(1); hipStream_t st; hipStreamCreate(&st);
    std::mt19937 rng(7); size_t w1b = (size_t)I * L / 2, s1b = (size_t)I * L / 32, w2b = (size_t)L * I / 2, s2b = (size_t)L * I / 32;
    std::vector<uint8_t> h((w1b + s1b + w2b + s2b) * NE); for (auto& b : h) b = rng() & 255;
    // scales near 2^-3..2^0
    uint8_t* dW; hipMalloc(&dW, h.size());
    for (int e = 0; e < NE; ++e) { size_t base = (size_t)e * (w1b + s1b + w2b + s2b); for (size_t i = 0; i < s1b; ++i) h[base + w1b + i] = 122 + (rng() % 5); for (size_t i = 0; i < s2b; ++i) h[base + w1b + s1b + w2b + i] = 120 + (rng() % 5); }
    hipMemcpy(dW, h.data(), h.size(), hipMemcpyHostToDevice);
    std::vector<bf16_t> hl(L); std::uniform_real_distribution<float> d(-1, 1);
    for (auto& v : hl) { float f = d(rng); uint32_t u; memcpy(&u, &f, 4); v = (bf16_t)(u >> 16); }
    bf16_t* dl; hipMalloc(&dl, L * 2); hipMemcpy(dl, hl.data(), L * 2, hipMemcpyHostToDevice);
    bf16_t* dinter; hipMalloc(&dinter, (size_t)nt * I * 2); float* dacc; hipMalloc(&dacc, L * 4);
    const uint8_t **d1, **ds1, **d2, **ds2; hipMalloc(&d1, nt * 8); hipMalloc(&ds1, nt * 8); hipMalloc(&d2, nt * 8); hipMalloc(&ds2, nt * 8);
    int32_t* dtok; hipMalloc(&dtok, nt * 4); float* dw; hipMalloc(&dw, nt * 4);
    std::vector<int32_t> htok(nt, 0); std::vector<float> hw(nt, 0.1f); hipMemcpy(dtok, htok.data(), nt * 4, hipMemcpyHostToDevice); hipMemcpy(dw, hw.data(), nt * 4, hipMemcpyHostToDevice);
    std::vector<std::vector<float>> res(3);
    // 16 rotations of expert pointer tables, prebuilt on the device
    const int NR = 16; const uint8_t **r1, **rs1, **r2, **rs2; hipMalloc(&r1, NR * nt * 8); hipMalloc(&rs1, NR * nt * 8); hipMalloc(&r2, NR * nt * 8); hipMalloc(&rs2, NR * nt * 8);
    { std::vector<const uint8_t*> p1(NR * nt), q1(NR * nt), p2(NR * nt), q2(NR * nt);
      for (int i = 0; i < NR * nt; ++i) { size_t base = (size_t)(i % NE) * (w1b + s1b + w2b + s2b); p1[i] = dW + base; q1[i] = dW + base + w1b; p2[i] = dW + base + w1b + s1b; q2[i] = dW + base + w1b + s1b + w2b; }
      hipMemcpy(r1, p1.data(), NR * nt * 8, hipMemcpyHostToDevice); hipMemcpy(rs1, q1.data(), NR * nt * 8, hipMemcpyHostToDevice); hipMemcpy(r2, p2.data(), NR * nt * 8, hipMemcpyHostToDevice); hipMemcpy(rs2, q2.data(), NR * nt * 8, hipMemcpyHostToDevice); }
    for (int v = 0; v < 3; ++v) {
        double best = 1e9;
        for (int rep = 0; rep < 3; ++rep) {
            const int N = 4000; hipMemset(dacc, 0, L * 4); hipDeviceSynchronize();
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < N; ++i) {
                const int o = (i % NR) * nt;
                if (v == 0) run<0>(dl, r1 + o, rs1 + o, r2 + o, rs2 + o, dtok, dw, dinter, dacc, nt, L, I, st);
                else if (v == 1) run<1>(dl, r1 + o, rs1 + o, r2 + o, rs2 + o, dtok, dw, dinter, dacc, nt, L, I, st);
                else run<2>(dl, r1 + o, rs1 + o, r2 + o, rs2 + o, dtok, dw, dinter, dacc, nt, L, I, st);
            }
            hipStreamSynchronize(st);
            double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N; if (us < best) best = us;
        }
        // deterministic result check: single task, fixed experts, no atomics race (1 task)
        hipMemset(dacc, 0, L * 4);
        { std::vector<const uint8_t*> p1(nt), q1(nt), p2(nt), q2(nt); for (int t = 0; t < nt; ++t) { size_t base = (size_t)t * (w1b + s1b + w2b + s2b); p1[t] = dW + base; q1[t] = dW + base + w1b; p2[t] = dW + base + w1b + s1b; q2[t] = dW + base + w1b + s1b + w2b; }
          hipMemcpy(d1, p1.data(), nt * 8, hipMemcpyHostToDevice); hipMemcpy(ds1, q1.data(), nt * 8, hipMemcpyHostToDevice); hipMemcpy(d2, p2.data(), nt * 8, hipMemcpyHostToDevice); hipMemcpy(ds2, q2.data(), nt * 8, hipMemcpyHostToDevice);
          if (v == 0) run<0>(dl, d1, ds1, d2, ds2, dtok, dw, dinter, dacc, 1, L, I, st); else if (v == 1) run<1>(dl, d1, ds1, d2, ds2, dtok, dw, dinter, dacc, 1, L, I, st); else run<2>(dl, d1, ds1, d2, ds2, dtok, dw, dinter, dacc, 1, L, I, st);
          hipStreamSynchronize(st); res[v].resize(L); hipMemcpy(res[v].data(), dacc, L * 4, hipMemcpyDeviceToHost); }
        printf("variant %d: %.1f us per w1+w2 (back to back), nt=%d | bit-identical to v0: %s\n", v, best, nt, memcmp(res[v].data(), res[0].data(), L * 4) == 0 ? "yes" : "NO");
    }
    return 0;
}
