#pragma once
// SYCL MMV kernels — FP32 matrix-vector product over dequantized weights.
//   y[N] = W[N,K] (fp32, dequantized) * x[K] (fp32 activation)
// M1 form: one work-item per output row, sequential K accumulation. This is the
// correctness reference (matches a sequential CPU sum up to FMA rounding). The
// parallel work-group-reduction / fused-dequant form is an M3 performance step.
#include <sycl/sycl.hpp>
#include <cstdint>
#include <cstring>
#ifdef __SYCL_DEVICE_ONLY__
#include <sycl/ext/oneapi/dot_product.hpp>  // sycl::ext::oneapi::dot_acc (Xe2 int8 dot product)
#endif

namespace sycl_mmv {

inline void mmv_f32(sycl::queue& q, const float* W, const float* x, float* y,
                    int64_t N, int64_t K) {
    q.parallel_for(sycl::range<1>((size_t)N), [=](sycl::id<1> id) {
        const int64_t n = id[0];
        const float* wrow = W + n * K;
        float acc = 0.0f;
        for (int64_t k = 0; k < K; k++)
            acc += wrow[k] * x[k];
        y[n] = acc;
    }).wait();
}

// ---------------- int8-DP4A path (arcangel kernel design) ----------------
// Repacked Q8_0R (repack.hpp): value plane = rows*cols int8 row-major, scale plane = rows*(cols/32)
// fp16. The activation is quantized to int8 per 32-value block; the MMV then consumes 4-way signed
// int8 dot products (dp4a) instead of fp32 FMA — the decode fast path on Xe2.

// 4-way signed int8 dot product accumulated into c. Operands are packed int32 (4 signed bytes each).
// Device: SYCL integer dot-product accumulator. Host: scalar reference (identical integer result).
inline int32_t dp4a(int32_t a, int32_t b, int32_t c) {
#ifdef __SYCL_DEVICE_ONLY__
    return sycl::ext::oneapi::dot_acc(a, b, c);
#else
    int32_t r = c;
    for (int i = 0; i < 4; i++)
        r += (int32_t)(int8_t)((uint32_t)a >> (8 * i)) * (int32_t)(int8_t)((uint32_t)b >> (8 * i));
    return r;
#endif
}

// Pack 4 consecutive int8 into one int32 (little-endian); dp4a reads them as 4 signed bytes.
inline int32_t pack4_i8(const int8_t* p) {
    return (int32_t)((uint32_t)(uint8_t)p[0] | ((uint32_t)(uint8_t)p[1] << 8) |
                     ((uint32_t)(uint8_t)p[2] << 16) | ((uint32_t)(uint8_t)p[3] << 24));
}

// fp16 -> fp32 (exact; identical on host and device). Mirrors sycl_dequant::fp16_to_fp32.
inline float fp16_to_fp32(uint16_t h) {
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

// Quantize activation x[cols] (cols % 32 == 0) to int8 per 32-value block:
//   xd[b] = amax_b / 127,  xq[c] = round(x[c] / xd[b])   (|xq| <= 127 by construction).
// Host-side; the device kernel and the CPU reference consume the same xq/xd, so validating the MMV
// isolates the dp4a dot product from quantization error.
inline void quantize_act_i8(const float* x, int8_t* xq, float* xd, int64_t cols) {
    const int64_t nb = cols / 32;
    for (int64_t b = 0; b < nb; b++) {
        float amax = 0.0f;
        for (int64_t j = 0; j < 32; j++) { float v = x[b * 32 + j]; if (v < 0.0f) v = -v; if (v > amax) amax = v; }
        const float s = (amax > 0.0f) ? amax / 127.0f : 1.0f;
        xd[b] = s;
        for (int64_t j = 0; j < 32; j++) {
            const float q = x[b * 32 + j] / s;
            xq[b * 32 + j] = (int8_t)(q >= 0.0f ? (int)(q + 0.5f) : (int)(q - 0.5f));
        }
    }
}

// Q8_0R int8-DP4A MMV: y[r] = sum_b fp16(scale[r,b]) * xd[b] * dot32_int8(vals_row_b, xq_b).
// One work-item per output row, sequential over the cols/32 blocks — the correctness-reference form
// (mirrors mmv_f32); the sub-group-per-row fused form is the M3 performance step.
inline void mmv_q8_0r_dp4a(sycl::queue& q, const int8_t* vals, const uint16_t* scales,
                           const int8_t* xq, const float* xd, float* y, int64_t rows, int64_t cols) {
    const int64_t nb = cols / 32;
    q.parallel_for(sycl::range<1>((size_t)rows), [=](sycl::id<1> id) {
        const int64_t r = id[0];
        const int8_t* vrow = vals + r * cols;
        const uint16_t* srow = scales + r * nb;
        float acc = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            const int8_t* vb = vrow + b * 32;
            const int8_t* xb = xq + b * 32;
            int32_t isum = 0;
            for (int64_t j = 0; j < 32; j += 4)
                isum = dp4a(pack4_i8(vb + j), pack4_i8(xb + j), isum);
            acc += fp16_to_fp32(srow[b]) * xd[b] * (float)isum;
        }
        y[r] = acc;
    }).wait();
}

// CPU reference for the Q8_0R int8-DP4A MMV (scalar dp4a). Same inputs; validates the device kernel.
inline void mmv_q8_0r_dp4a_cpu(const int8_t* vals, const uint16_t* scales,
                               const int8_t* xq, const float* xd, float* y, int64_t rows, int64_t cols) {
    const int64_t nb = cols / 32;
    for (int64_t r = 0; r < rows; r++) {
        const int8_t* vrow = vals + r * cols;
        const uint16_t* srow = scales + r * nb;
        float acc = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            const int8_t* vb = vrow + b * 32;
            const int8_t* xb = xq + b * 32;
            int32_t isum = 0;
            for (int64_t j = 0; j < 32; j += 4)
                isum = dp4a(pack4_i8(vb + j), pack4_i8(xb + j), isum);
            acc += fp16_to_fp32(srow[b]) * xd[b] * (float)isum;
        }
        y[r] = acc;
    }
}

} // namespace sycl_mmv