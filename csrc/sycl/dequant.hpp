// dequant.hpp — unified quantization-dequantization module for the SYCL engine.
//
// CPU references are direct ports of llama.cpp ggml-quants.c dequantize_row_X (canonical).
// SYCL device kernels mirror them exactly. Both are validated bit-exact against real model
// bytes by test_dequant.cpp. Block struct field order matches llama.cpp ggml-common.h so the
// packed GGUF bytes reinterpret correctly.
//
// Formats here: Q4_K, Q8_0, Q5_K, Q6_K, BF16 (the dense/attention/norm/shared-expert weights).
// IQ grid formats (IQ3_S/IQ2_S/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ1_M — the MoE expert bulk) and IQ4_XS
// land in a follow-up (they need the grid tables; see ggml_iq_tables_host.hpp).

#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>
#include <cstddef>
#include <cstring>
// ggml_iq_tables_host.hpp references NGRID_IQ1S but doesn't define it (generated artifact; the
// CUDA ggml_iq_tables.cuh defines it = 2048). Define it in q4iq before including the host tables.
namespace q4iq { constexpr int NGRID_IQ1S = 2048; }
#include "../ggml_iq_tables_host.hpp"  // h_iq3s_grid (uint32_t[512]), h_kmask_iq2xs — canonical, == llama.cpp

namespace sycl_dequant {
using namespace q4iq;  // h_iq3s_grid, h_kmask_iq2xs

// ---------------- conversions (exact; identical on host and device) ----------------
static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    int32_t  exp  = (int32_t)((h >> 10) & 0x1F);
    uint32_t man  = h & 0x3FF;
    uint32_t ret;
    if (exp == 0) {
        if (man == 0) { ret = sign; }
        else {
            exp = 127 - 15 + 1;
            uint32_t m = man;
            while (!(m & 0x400)) { m <<= 1; exp--; }
            m &= 0x3FF;
            ret = sign | ((uint32_t)exp << 23) | (m << 13);
        }
    } else if (exp == 31) {
        ret = sign | 0x7F800000u | (man << 13);
    } else {
        ret = sign | ((uint32_t)(exp - 15 + 127) << 23) | (man << 13);
    }
    float f; std::memcpy(&f, &ret, 4); return f;
}

static inline float bf16_to_fp32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f; std::memcpy(&f, &u, 4); return f;
}

// K-quant 6-bit scale/min unpacker (llama.cpp get_scale_min_k4).
static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4); }
}

// ---------------- block layouts (field order == llama.cpp ggml-common.h) ----------------
struct block_q8_0 { uint16_t d; int8_t qs[32]; };                                          // 34 B / 32 w
struct block_q4_K  { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; };              // 144 B / 256 w
struct block_q5_K  { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };  // 176 B / 256 w
struct block_q6_K  { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };      // 210 B / 256 w

static_assert(sizeof(block_q8_0) == 34,  "block_q8_0 size");
static_assert(sizeof(block_q4_K) == 144, "block_q4_K size");
static_assert(sizeof(block_q5_K) == 176, "block_q5_K size");
static_assert(sizeof(block_q6_K) == 210, "block_q6_K size");

// ---------------- CPU reference dequant ----------------
inline void q8_0_cpu(const uint8_t* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++) {
        const block_q8_0* b = (const block_q8_0*)(x + i * 34);
        const float d = fp16_to_fp32(b->d);
        for (int j = 0; j < 32; j++) y[i * 32 + j] = (float)b->qs[j] * d;
    }
}

inline void q4_K_cpu(const uint8_t* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++) {
        const block_q4_K* b = (const block_q4_K*)(x + i * 144);
        const uint8_t* scales = b->scales;
        const uint8_t* q = b->qs;
        const float d = fp16_to_fp32(b->d), minv = fp16_to_fp32(b->dmin);
        int is = 0;
        for (int64_t j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, scales, &sc, &m);
            const float d1 = d * sc, m1 = minv * m;
            get_scale_min_k4(is + 1, scales, &sc, &m);
            const float d2 = d * sc, m2 = minv * m;
            for (int l = 0; l < 32; l++) y[i * 256 + j + l]      = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; l++) y[i * 256 + j + 32 + l] = d2 * (q[l] >> 4) - m2;
            q += 32; is += 2;
        }
    }
}

inline void q5_K_cpu(const uint8_t* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++) {
        const block_q5_K* b = (const block_q5_K*)(x + i * 176);
        const uint8_t* ql = b->qs;
        const uint8_t* qh = b->qh;
        const float d = fp16_to_fp32(b->d), minv = fp16_to_fp32(b->dmin);
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int64_t j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, b->scales, &sc, &m);
            const float d1 = d * sc, m1 = minv * m;
            get_scale_min_k4(is + 1, b->scales, &sc, &m);
            const float d2 = d * sc, m2 = minv * m;
            for (int l = 0; l < 32; l++) y[i * 256 + j + l]      = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; l++) y[i * 256 + j + 32 + l] = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
}

inline void q6_K_cpu(const uint8_t* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++) {
        const block_q6_K* b = (const block_q6_K*)(x + i * 210);
        const float d = fp16_to_fp32(b->d);
        const uint8_t* ql = b->ql;
        const uint8_t* qh = b->qh;
        const int8_t*  sc = b->scales;
        float* out = y + i * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; l++) {
                const int is = l / 16;
                const int8_t q1 = (int8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                out[l]      = d * sc[is + 0] * q1;
                out[l + 32] = d * sc[is + 2] * q2;
                out[l + 64] = d * sc[is + 4] * q3;
                out[l + 96] = d * sc[is + 6] * q4;
            }
            ql += 64; qh += 32; sc += 8;
        }
    }
}

inline void bf16_cpu(const uint8_t* x, float* y, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        uint16_t h; std::memcpy(&h, x + i * 2, 2);
        y[i] = bf16_to_fp32(h);
    }
}

// ---------------- SYCL device kernels (mirror the CPU references) ----------------
template <typename Fn>
static inline void launch_blocks(sycl::queue& q, int64_t nb, Fn fn) {
    const int64_t groups = (nb + 255) / 256;
    q.parallel_for(sycl::nd_range<1>(groups * 256, 256), [=](sycl::nd_item<1> it) {
        const int64_t i = it.get_global_id(0);
        if (i < nb) fn(i);
    }).wait();
}

inline void q8_0_gpu(sycl::queue& q, const uint8_t* src, float* dst, int64_t nb) {
    launch_blocks(q, nb, [=](int64_t i) {
        const block_q8_0* b = (const block_q8_0*)(src + i * 34);
        const float d = fp16_to_fp32(b->d);
        for (int j = 0; j < 32; j++) dst[i * 32 + j] = (float)b->qs[j] * d;
    });
}

inline void q4_K_gpu(sycl::queue& q, const uint8_t* src, float* dst, int64_t nb) {
    launch_blocks(q, nb, [=](int64_t i) {
        const block_q4_K* b = (const block_q4_K*)(src + i * 144);
        const uint8_t* scales = b->scales;
        const uint8_t* qq = b->qs;
        const float d = fp16_to_fp32(b->d), minv = fp16_to_fp32(b->dmin);
        int is = 0;
        for (int64_t j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, scales, &sc, &m);
            const float d1 = d * sc, m1 = minv * m;
            get_scale_min_k4(is + 1, scales, &sc, &m);
            const float d2 = d * sc, m2 = minv * m;
            for (int l = 0; l < 32; l++) dst[i * 256 + j + l]      = d1 * (qq[l] & 0xF) - m1;
            for (int l = 0; l < 32; l++) dst[i * 256 + j + 32 + l] = d2 * (qq[l] >> 4) - m2;
            qq += 32; is += 2;
        }
    });
}

inline void q5_K_gpu(sycl::queue& q, const uint8_t* src, float* dst, int64_t nb) {
    launch_blocks(q, nb, [=](int64_t i) {
        const block_q5_K* b = (const block_q5_K*)(src + i * 176);
        const uint8_t* ql = b->qs;
        const uint8_t* qh = b->qh;
        const float d = fp16_to_fp32(b->d), minv = fp16_to_fp32(b->dmin);
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int64_t j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, b->scales, &sc, &m);
            const float d1 = d * sc, m1 = minv * m;
            get_scale_min_k4(is + 1, b->scales, &sc, &m);
            const float d2 = d * sc, m2 = minv * m;
            for (int l = 0; l < 32; l++) dst[i * 256 + j + l]      = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; l++) dst[i * 256 + j + 32 + l] = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    });
}

inline void q6_K_gpu(sycl::queue& q, const uint8_t* src, float* dst, int64_t nb) {
    launch_blocks(q, nb, [=](int64_t i) {
        const block_q6_K* b = (const block_q6_K*)(src + i * 210);
        const float d = fp16_to_fp32(b->d);
        const uint8_t* ql = b->ql;
        const uint8_t* qh = b->qh;
        const int8_t*  sc = b->scales;
        float* out = dst + i * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; l++) {
                const int is = l / 16;
                const int8_t q1 = (int8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                out[l]      = d * sc[is + 0] * q1;
                out[l + 32] = d * sc[is + 2] * q2;
                out[l + 64] = d * sc[is + 4] * q3;
                out[l + 96] = d * sc[is + 6] * q4;
            }
            ql += 64; qh += 32; sc += 8;
        }
    });
}

inline void bf16_gpu(sycl::queue& q, const uint8_t* src, float* dst, int64_t n) {
    launch_blocks(q, (n + 255) / 256, [=](int64_t g) {
        // one work-item per 256-element chunk is overkill; convert a strided slice
        for (int64_t k = 0; k < 256; k++) {
            int64_t i = g * 256 + k;
            if (i >= n) break;
            uint16_t h; std::memcpy(&h, src + i * 2, 2);
            dst[i] = bf16_to_fp32(h);
        }
    });
}

// ---------------- IQ3_S (3.4375 bpw, grid-based; the MoE expert bulk — 18/40 layers) ----------------
// block_iq3_s = 110 B / 256 w: d(fp16) qs[64] qh[8] signs[32] scales[4].
// Grid table iq3s_grid is uint32_t[512] (4 packed int8 grid values per entry) — identical in
// llama.cpp (GGML_TABLE_BEGIN(uint32_t, iq3s_grid, 512)) and the repo. grid1[j] = byte j of the
// uint32 at the 9-bit index (qs value | high bit from qh). Signs via kmask_iq2xs.
static constexpr int64_t IQ3S_BLOCK = 110;

inline void iq3_S_cpu(const uint8_t* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t* blk = x + i * IQ3S_BLOCK;
        const float d = fp16_to_fp32((uint16_t)(blk[0] | (blk[1] << 8)));
        const uint8_t* qs    = blk + 2;
        const uint8_t* qh    = blk + 66;
        const uint8_t* signs = blk + 74;
        const uint8_t* scales = blk + 106;
        float* out = y + i * 256;
        for (int it = 0; it < 4; it++) {  // 4 pairs of sub-blocks (each pair = 64 weights)
            const float db1 = d * (1 + 2 * (scales[it] & 0xf));
            const float db2 = d * (1 + 2 * (scales[it] >> 4));
            // db1 sub-block: qh bit-pair 2*it, qs[16*it .. +7], signs[8*it .. +3]
            for (int l = 0; l < 4; l++) {
                const uint32_t g1 = h_iq3s_grid[qs[16*it + 2*l + 0] | ((qh[2*it + 0] << (8 - 2*l)) & 256)];
                const uint32_t g2 = h_iq3s_grid[qs[16*it + 2*l + 1] | ((qh[2*it + 0] << (7 - 2*l)) & 256)];
                float* o = out + it * 64 + l * 8;
                for (int j = 0; j < 4; j++) {
                    o[j + 0] = db1 * (float)((g1 >> (8 * j)) & 0xFF) * (signs[8*it + l]     & h_kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    o[j + 4] = db1 * (float)((g2 >> (8 * j)) & 0xFF) * (signs[8*it + l]     & h_kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
            }
            // db2 sub-block: qh bit-pair 2*it+1, qs[16*it+8 .. +15], signs[8*it+4 .. +7]
            for (int l = 0; l < 4; l++) {
                const uint32_t g1 = h_iq3s_grid[qs[16*it + 8 + 2*l + 0] | ((qh[2*it + 1] << (8 - 2*l)) & 256)];
                const uint32_t g2 = h_iq3s_grid[qs[16*it + 8 + 2*l + 1] | ((qh[2*it + 1] << (7 - 2*l)) & 256)];
                float* o = out + it * 64 + 32 + l * 8;
                for (int j = 0; j < 4; j++) {
                    o[j + 0] = db2 * (float)((g1 >> (8 * j)) & 0xFF) * (signs[8*it + 4 + l] & h_kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    o[j + 4] = db2 * (float)((g2 >> (8 * j)) & 0xFF) * (signs[8*it + 4 + l] & h_kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
            }
        }
    }
}

inline void iq3_S_gpu(sycl::queue& q, const uint8_t* src, float* dst, int64_t nb) {
    launch_blocks(q, nb, [=](int64_t i) {
        const uint8_t* blk = src + i * IQ3S_BLOCK;
        const float d = fp16_to_fp32((uint16_t)(blk[0] | (blk[1] << 8)));
        const uint8_t* qs    = blk + 2;
        const uint8_t* qh    = blk + 66;
        const uint8_t* signs = blk + 74;
        const uint8_t* scales = blk + 106;
        float* out = dst + i * 256;
        for (int it = 0; it < 4; it++) {
            const float db1 = d * (1 + 2 * (scales[it] & 0xf));
            const float db2 = d * (1 + 2 * (scales[it] >> 4));
            for (int l = 0; l < 4; l++) {
                const uint32_t g1 = h_iq3s_grid[qs[16*it + 2*l + 0] | ((qh[2*it + 0] << (8 - 2*l)) & 256)];
                const uint32_t g2 = h_iq3s_grid[qs[16*it + 2*l + 1] | ((qh[2*it + 0] << (7 - 2*l)) & 256)];
                float* o = out + it * 64 + l * 8;
                for (int j = 0; j < 4; j++) {
                    o[j + 0] = db1 * (float)((g1 >> (8 * j)) & 0xFF) * (signs[8*it + l]     & h_kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    o[j + 4] = db1 * (float)((g2 >> (8 * j)) & 0xFF) * (signs[8*it + l]     & h_kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
            }
            for (int l = 0; l < 4; l++) {
                const uint32_t g1 = h_iq3s_grid[qs[16*it + 8 + 2*l + 0] | ((qh[2*it + 1] << (8 - 2*l)) & 256)];
                const uint32_t g2 = h_iq3s_grid[qs[16*it + 8 + 2*l + 1] | ((qh[2*it + 1] << (7 - 2*l)) & 256)];
                float* o = out + it * 64 + 32 + l * 8;
                for (int j = 0; j < 4; j++) {
                    o[j + 0] = db2 * (float)((g1 >> (8 * j)) & 0xFF) * (signs[8*it + 4 + l] & h_kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    o[j + 4] = db2 * (float)((g2 >> (8 * j)) & 0xFF) * (signs[8*it + 4 + l] & h_kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
            }
        }
    });
}

// ---------------- IQ3_XXS (3.0625 bpw, grid-based) ----------------
// block_iq3_xxs = 98 B / 256 w: d(fp16) qs[64] scales_and_signs[32] (= 8 x uint32, one per 32-w
// sub-block). Grid iq3xxs_grid is uint32_t[256] (4 packed grid values per entry). Per sub-block,
// aux32 packs: top 4 bits = scale (db = d*(0.5+(aux32>>28))*0.5), next 28 bits = 4 x 7-bit
// ksigns_iq2xs indices. Signs via ksigns_iq2xs + kmask_iq2xs. Mirrors llama.cpp dequantize_row_iq3_xxs.
static constexpr int64_t IQ3_XXS_BLOCK = 98;

inline void iq3_XXS_cpu(const uint8_t* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t* blk = x + i * IQ3_XXS_BLOCK;
        const float d = fp16_to_fp32((uint16_t)(blk[0] | (blk[1] << 8)));
        const uint8_t* qs = blk + 2;
        const uint8_t* ss = blk + 66;   // scales_and_signs: 8 uint32 (little-endian)
        float* out = y + i * 256;
        for (int ib32 = 0; ib32 < 8; ib32++) {
            const uint32_t aux32 = (uint32_t)ss[4*ib32] | ((uint32_t)ss[4*ib32+1] << 8)
                                 | ((uint32_t)ss[4*ib32+2] << 16) | ((uint32_t)ss[4*ib32+3] << 24);
            const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; l++) {
                const uint8_t signs = h_ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                const uint32_t g1 = h_iq3xxs_grid[qs[8*ib32 + 2*l + 0]];
                const uint32_t g2 = h_iq3xxs_grid[qs[8*ib32 + 2*l + 1]];
                float* o = out + ib32 * 32 + l * 8;
                for (int j = 0; j < 4; j++) {
                    o[j + 0] = db * (float)((g1 >> (8 * j)) & 0xFF) * (signs & h_kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    o[j + 4] = db * (float)((g2 >> (8 * j)) & 0xFF) * (signs & h_kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
            }
        }
    }
}

inline void iq3_XXS_gpu(sycl::queue& q, const uint8_t* src, float* dst, int64_t nb) {
    launch_blocks(q, nb, [=](int64_t i) {
        const uint8_t* blk = src + i * IQ3_XXS_BLOCK;
        const float d = fp16_to_fp32((uint16_t)(blk[0] | (blk[1] << 8)));
        const uint8_t* qs = blk + 2;
        const uint8_t* ss = blk + 66;
        float* out = dst + i * 256;
        for (int ib32 = 0; ib32 < 8; ib32++) {
            const uint32_t aux32 = (uint32_t)ss[4*ib32] | ((uint32_t)ss[4*ib32+1] << 8)
                                 | ((uint32_t)ss[4*ib32+2] << 16) | ((uint32_t)ss[4*ib32+3] << 24);
            const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; l++) {
                const uint8_t signs = h_ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                const uint32_t g1 = h_iq3xxs_grid[qs[8*ib32 + 2*l + 0]];
                const uint32_t g2 = h_iq3xxs_grid[qs[8*ib32 + 2*l + 1]];
                float* o = out + ib32 * 32 + l * 8;
                for (int j = 0; j < 4; j++) {
                    o[j + 0] = db * (float)((g1 >> (8 * j)) & 0xFF) * (signs & h_kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    o[j + 4] = db * (float)((g2 >> (8 * j)) & 0xFF) * (signs & h_kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
            }
        }
    });
}
}  // namespace sycl_dequant