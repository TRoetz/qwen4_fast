#pragma once
// repack.hpp — host-side weight repacking for the SYCL engine, mirroring arcangel's kernel-side
// layouts: the quantized values of every row are gathered into one contiguous int8 plane and the
// per-block scales into a second plane, so the decode MMV kernels read int8 values with unit stride
// (dp4a-friendly) and touch scales out-of-band. The transform is lossless: repacked bytes decode to
// exactly the same floats as the packed-file layout.
//
// This file lands Q8_0 -> Q8_0R first (the shared-expert / ahc / mhc weights). Q4_K / Q6_K / IQ
// grid repacks follow the same planes() pattern as they get DP4A MMV kernels.

#include <cstdint>
#include <cstddef>
#include <cstring>

namespace sycl_repack {

// Q8_0 packed block: 2-byte fp16 scale d, then 32 int8 values (34 B / 32 weights).
//
// Q8_0R for a [rows, cols] tensor (cols % 32 == 0), identical to arcangel model.cpp:
//   value plane : rows*cols int8, row r block b value j at  vals[r*cols + b*32 + j]
//   scale plane : rows*nb fp16,   row r block b scale  at  scl[(r*nb + b)*2 .. +1], nb = cols/32
// Writes rows*cols + rows*nb*2 bytes into dst. Returns the byte count.
inline size_t q8_0_to_q8_0r(const uint8_t* src, int64_t rows, int64_t cols, uint8_t* dst) {
    const int64_t nb = cols / 32;
    const int64_t row_bytes = nb * 34;
    uint8_t* vals = dst;
    uint8_t* scl = dst + (size_t)rows * cols;
    for (int64_t r = 0; r < rows; r++) {
        const uint8_t* srow = src + (size_t)r * row_bytes;
        uint8_t* vrow = vals + (size_t)r * cols;
        uint8_t* krow = scl + (size_t)r * nb * 2;
        for (int64_t b = 0; b < nb; b++) {
            krow[2 * b + 0] = srow[b * 34 + 0];
            krow[2 * b + 1] = srow[b * 34 + 1];
            std::memcpy(vrow + b * 32, srow + b * 34 + 2, 32);
        }
    }
    return (size_t)rows * cols + (size_t)rows * nb * 2;
}

inline size_t q8_0r_bytes(int64_t rows, int64_t cols) {
    return (size_t)rows * cols + (size_t)rows * (cols / 32) * 2;
}

}  // namespace sycl_repack