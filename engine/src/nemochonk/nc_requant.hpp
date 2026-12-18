// engine/src/nemochonk/nc_requant.hpp - load-time re-quantization of BF16 dense linear weights (--dense-bits).
// Decode on a bandwidth-bound card costs the bytes it reads: the same weights in fewer bytes are that much faster.
// The encoders are plain round-to-nearest against the block's largest element (no error search): Q8_0 as ggml writes
// it, Q6_K in ggml's layout (16 sub-blocks of 16, int8 sub-scales, 6-bit values).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace strata::nemochonk::requant {

inline uint16_t f32_to_f16_bits(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        m |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - e);
        uint32_t h = m >> shift;
        if ((m >> (shift - 1)) & 1u) h++;
        return (uint16_t)(sign | h);
    }
    uint32_t h = ((uint32_t)e << 10) | (m >> 13);
    if (m & 0x1000u) h++;
    return (uint16_t)(sign | h);
}

inline float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    int32_t e = (h >> 10) & 0x1F;
    uint32_t m = h & 0x3FFu;
    uint32_t x;
    if (e == 0) {
        if (m == 0) { x = sign; }
        else { e = 1; while (!(m & 0x400u)) { m <<= 1; e--; } m &= 0x3FFu; x = sign | ((uint32_t)(e + 112) << 23) | (m << 13); }
    } else if (e == 31) { x = sign | 0x7F800000u | (m << 13); }
    else { x = sign | ((uint32_t)(e + 112) << 23) | (m << 13); }
    float f; std::memcpy(&f, &x, 4); return f;
}

inline float bf16_bits_to_f32(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }

template <class Fn>
inline void parallel_blocks(size_t nblk, Fn&& work) {
    const unsigned hw = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    const int nth = (int)std::max<size_t>(1, std::min<size_t>(hw, nblk / 1024 + 1));
    std::vector<std::thread> th;
    for (int t = 1; t < nth; ++t) th.emplace_back(work, (int64_t)nblk * t / nth, (int64_t)nblk * (t + 1) / nth);
    work((int64_t)0, (int64_t)nblk / nth);
    for (auto& x : th) x.join();
}

// BF16 -> Q8_0: 32 elements = f16 scale + 32 int8, scale = max|x| / 127.
inline void bf16_to_q8_0(const uint8_t* bf16_bytes, size_t elems, std::vector<uint8_t>& out) {
    const size_t nblk = elems / 32;
    out.resize(nblk * 34);
    const uint16_t* src = reinterpret_cast<const uint16_t*>(bf16_bytes);
    parallel_blocks(nblk, [&](int64_t b0, int64_t b1) {
        for (int64_t b = b0; b < b1; ++b) {
            float v[32]; float amax = 0.0f;
            for (int i = 0; i < 32; ++i) { v[i] = bf16_bits_to_f32(src[(size_t)b * 32 + i]); amax = std::max(amax, std::fabs(v[i])); }
            const uint16_t dh = f32_to_f16_bits(amax / 127.0f);   // quantize against the scale the kernels read back
            const float d = f16_bits_to_f32(dh);
            const float id = d > 0.0f ? 1.0f / d : 0.0f;
            uint8_t* o = out.data() + (size_t)b * 34;
            std::memcpy(o, &dh, 2);
            for (int i = 0; i < 32; ++i) {
                int q = (int)std::lrintf(v[i] * id);
                q = q < -127 ? -127 : (q > 127 ? 127 : q);
                o[2 + i] = (uint8_t)(int8_t)q;
            }
        }
    });
}

// BF16 -> Q6_K: 256 elements = ql[128] (low 4 bits) + qh[64] (high 2 bits) + int8 scales[16] + f16 d  (210 bytes).
// x ~= d * scales[sub] * (q - 32), q in 0..63.
inline void bf16_to_q6_k(const uint8_t* bf16_bytes, size_t elems, std::vector<uint8_t>& out) {
    const size_t nblk = elems / 256;
    out.assign(nblk * 210, 0);
    const uint16_t* src = reinterpret_cast<const uint16_t*>(bf16_bytes);
    parallel_blocks(nblk, [&](int64_t b0, int64_t b1) {
        for (int64_t b = b0; b < b1; ++b) {
            float v[256]; float sf[16]; float max_scale = 0.0f, max_abs = 0.0f;
            for (int i = 0; i < 256; ++i) v[i] = bf16_bits_to_f32(src[(size_t)b * 256 + i]);
            for (int s = 0; s < 16; ++s) {
                float amax = 0.0f, mx = 0.0f;
                for (int i = 0; i < 16; ++i) { const float a = std::fabs(v[s * 16 + i]); if (a > amax) { amax = a; mx = v[s * 16 + i]; } }
                sf[s] = mx / -32.0f;              // the largest element lands on q = -32 exactly
                if (std::fabs(sf[s]) > max_abs) { max_abs = std::fabs(sf[s]); max_scale = sf[s]; }
            }
            uint8_t* o = out.data() + (size_t)b * 210;
            uint8_t* ql = o; uint8_t* qh = o + 128; int8_t* sc = reinterpret_cast<int8_t*>(o + 192);
            if (max_abs < 1e-30f) {
                // all zero: d = 0, q = 32 everywhere
                uint8_t L0 = 32;
                for (int j = 0; j < 256; j += 128) for (int l = 0; l < 32; ++l) {
                    ql[j / 2 + l] = (L0 & 0xF) | ((L0 & 0xF) << 4); ql[j / 2 + l + 32] = (L0 & 0xF) | ((L0 & 0xF) << 4);
                    qh[j / 4 + l] = (uint8_t)((L0 >> 4) | ((L0 >> 4) << 2) | ((L0 >> 4) << 4) | ((L0 >> 4) << 6));
                }
                continue;
            }
            const float iscale = -128.0f / max_scale;
            const uint16_t dh = f32_to_f16_bits(1.0f / iscale);
            const float d = f16_bits_to_f32(dh);
            std::memcpy(o + 208, &dh, 2);
            uint8_t L[256];
            for (int s = 0; s < 16; ++s) {
                int si = (int)std::lrintf(iscale * sf[s]);
                si = si > 127 ? 127 : (si < -128 ? -128 : si);
                sc[s] = (int8_t)si;
                const float dq = d * (float)si;
                for (int i = 0; i < 16; ++i) {
                    int q = (dq != 0.0f) ? (int)std::lrintf(v[s * 16 + i] / dq) : 0;
                    q = q < -32 ? -32 : (q > 31 ? 31 : q);
                    L[s * 16 + i] = (uint8_t)(q + 32);
                }
            }
            for (int j = 0; j < 256; j += 128) {
                for (int l = 0; l < 32; ++l) {
                    const uint8_t q1 = L[j + l + 0] & 0xF, q2 = L[j + l + 32] & 0xF, q3 = L[j + l + 64] & 0xF, q4 = L[j + l + 96] & 0xF;
                    ql[j / 2 + l]      = q1 | (q3 << 4);
                    ql[j / 2 + l + 32] = q2 | (q4 << 4);
                    qh[j / 4 + l] = (uint8_t)((L[j + l] >> 4) | ((L[j + l + 32] >> 4) << 2) | ((L[j + l + 64] >> 4) << 4) | ((L[j + l + 96] >> 4) << 6));
                }
            }
        }
    });
}

}  // namespace strata::nemochonk::requant
