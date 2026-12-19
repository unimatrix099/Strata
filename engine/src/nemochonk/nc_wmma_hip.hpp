// engine/src/nemochonk/nc_wmma_hip.hpp - HIP stand-in for the part of CUDA's <mma.h> the NemoChonk kernels use:
// nvcuda::wmma 16x16x16 BF16 operands with an FP32 accumulator, on RDNA3's v_wmma_f32_16x16x16_bf16 (gfx11, wave32).
// Register layout (gfx11): an A lane l holds row l & 15 with all 16 k (lanes l and l + 16 carry the same row), a B lane l
// holds column l & 15 with all 16 k, an accumulator lane l holds column l & 15 and rows 2 * i + (l >> 4) for i = 0..7.
// NC_WMMA_BF16 is 1 where the kernels may use this (the device pass of a gfx11 build); nc_unit_test checks it on the card.
#pragma once
#include <hip/hip_runtime.h>

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define NC_WMMA_GFX11 1
#else
#define NC_WMMA_GFX11 0
#endif

namespace nvcuda {
namespace wmma {

struct row_major {};
struct col_major {};
struct matrix_a {};
struct matrix_b {};
struct accumulator {};
enum layout_t { mem_row_major, mem_col_major };

typedef __bf16 nc_b16 __attribute__((ext_vector_type(16)));
typedef float nc_f8 __attribute__((ext_vector_type(8)));

template <typename Use, int M, int N, int K, typename T, typename Layout = void> struct fragment;
template <> struct fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> { nc_b16 v; };
template <> struct fragment<matrix_b, 16, 16, 16, __nv_bfloat16, col_major> { nc_b16 v; };
template <> struct fragment<accumulator, 16, 16, 16, float, void> { nc_f8 v; };

__device__ __forceinline__ nc_b16 nc_ld16(const __nv_bfloat16* p) {   // 16 consecutive BF16
    nc_b16 v;
    __builtin_memcpy(&v, p, 32);
    return v;
}
// A (M x K) row_major: ptr[m * ldm + k]
__device__ __forceinline__ void load_matrix_sync(fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major>& f,
                                                 const __nv_bfloat16* p, unsigned ldm) {
    f.v = nc_ld16(p + (size_t)(threadIdx.x & 15) * ldm);
}
// B (K x N) col_major: ptr[n * ldm + k]
__device__ __forceinline__ void load_matrix_sync(fragment<matrix_b, 16, 16, 16, __nv_bfloat16, col_major>& f,
                                                 const __nv_bfloat16* p, unsigned ldm) {
    f.v = nc_ld16(p + (size_t)(threadIdx.x & 15) * ldm);
}
__device__ __forceinline__ void fill_fragment(fragment<accumulator, 16, 16, 16, float>& f, float x) {
#pragma unroll
    for (int i = 0; i < 8; ++i) f.v[i] = x;
}
__device__ __forceinline__ void mma_sync(fragment<accumulator, 16, 16, 16, float>& d,
                                         const fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major>& a,
                                         const fragment<matrix_b, 16, 16, 16, __nv_bfloat16, col_major>& b,
                                         const fragment<accumulator, 16, 16, 16, float>& c) {
#if NC_WMMA_GFX11
    d.v = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.v, b.v, c.v);
#else
    (void)a; (void)b; d.v = c.v;   // host pass / not a gfx11 device pass: never launched
#endif
}
__device__ __forceinline__ void store_matrix_sync(float* p, const fragment<accumulator, 16, 16, 16, float>& f,
                                                  unsigned ldm, layout_t layout) {
    const int l = threadIdx.x & 31, n = l & 15, hi = l >> 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = 2 * i + hi;
        if (layout == mem_row_major) p[(size_t)r * ldm + n] = f.v[i];
        else p[(size_t)n * ldm + r] = f.v[i];
    }
}

}  // namespace wmma
}  // namespace nvcuda
