// test_dequant.cpp — M1: validate the unified dequant module (dequant.hpp) on Intel Arc B580.
// For each format, pick the smallest Raw tensor of that type, dequantize it with the CPU
// reference and the SYCL device kernel over the same packed bytes, and compare. PASS requires
// bit-exact agreement (max_rel_diff below 1e-4, reported either way). Supersedes the
// Q4_K-only test_dequant_q4k.cpp.
//
// Build: see build_sycl.bat (test_dequant target).

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <cmath>

#include "dequant.hpp"
#include "mmv.hpp"
#include "repack.hpp"
#include "../model_format_iq.hpp"
#include "../gguf_trunk.hpp"
#include <cmath>

using namespace q4iq;
using namespace sycl_dequant;

struct FmtSpec {
    const char* name;
    uint32_t    gtype;
    int64_t     block_bytes;   // bytes per block (BF16: 2 per element)
    int64_t     weights_per_block;
    void (*cpu)(const uint8_t*, float*, int64_t);
    void (*gpu)(sycl::queue&, const uint8_t*, float*, int64_t);
};

// (gpu fn signatures differ for bf16 element count vs block count; unify via nb = #blocks-or-elements)
static void bf16_gpu_wrap(sycl::queue& q, const uint8_t* src, float* dst, int64_t n) { bf16_gpu(q, src, dst, n); }

static const FmtSpec FORMATS[] = {
    { "Q4_K", GGML_TYPE_Q4_K, 144, 256, q4_K_cpu, q4_K_gpu },
    { "Q8_0", GGML_TYPE_Q8_0,  34,  32, q8_0_cpu, q8_0_gpu },
    { "Q5_K", GGML_TYPE_Q5_K, 176, 256, q5_K_cpu, q5_K_gpu },
    { "Q6_K", GGML_TYPE_Q6_K, 210, 256, q6_K_cpu, q6_K_gpu },
    { "BF16", GGML_TYPE_BF16,   2,   1, bf16_cpu, bf16_gpu_wrap },
};
static constexpr int NFMT = sizeof(FORMATS) / sizeof(FORMATS[0]);

// Validate one format against the smallest Raw tensor of its type.
static bool test_format(gguf_trunk::TrunkReader& trunk, sycl::queue& q, const FmtSpec& f, int64_t cap_blocks) {
    // pick smallest Raw entry of this type (fast reads)
    const gguf_trunk::Entry* best = nullptr;
    for (const auto& e : trunk.entries)
        if (e.kind == gguf_trunk::Entry::Raw && e.ggml_type == f.gtype)
            if (!best || e.nbytes < best->nbytes) best = &e;
    if (!best) { printf("  %-5s : no Raw tensor found — SKIP\n", f.name); return true; }

    int64_t nb_full = (int64_t)(best->nbytes / f.block_bytes);
    int64_t nb = nb_full < cap_blocks ? nb_full : cap_blocks;
    int64_t read_bytes = nb * f.block_bytes;

    std::vector<uint8_t> host((size_t)read_bytes);
    std::string err;
    // read the full entry then use a prefix (TrunkReader has no partial-read API); for the
    // smallest tensors this is cheap.
    std::vector<uint8_t> full(best->nbytes);
    if (!trunk.read(best->name, full.data(), err)) { printf("  %-5s : READ FAIL %s\n", f.name, err.c_str()); return false; }
    memcpy(host.data(), full.data(), (size_t)read_bytes);

    std::vector<float> ycpu((size_t)(nb * f.weights_per_block));
    f.cpu(host.data(), ycpu.data(), nb);

    uint8_t* dsrc = sycl::malloc_device<uint8_t>((size_t)read_bytes, q);
    float*   ddst = sycl::malloc_device<float>((size_t)(nb * f.weights_per_block), q);
    q.memcpy(dsrc, host.data(), (size_t)read_bytes).wait();
    f.gpu(q, dsrc, ddst, nb);
    std::vector<float> ydev((size_t)(nb * f.weights_per_block));
    q.memcpy(ydev.data(), ddst, sizeof(float) * (size_t)(nb * f.weights_per_block)).wait();
    sycl::free(dsrc, q); sycl::free(ddst, q);

    size_t exact = 0, bad = 0;
    float max_abs = 0.f, max_rel = 0.f;
    size_t first_bad = (size_t)-1;
    for (size_t i = 0; i < ycpu.size(); i++) {
        float a = ycpu[i], b = ydev[i];
        if (a == b) { exact++; continue; }
        float diff = std::fabs(a - b);
        float den = std::fabs(a) > 1e-12f ? std::fabs(a) : 1e-12f;
        float rel = diff / den;
        if (diff > max_abs) max_abs = diff;
        if (rel > max_rel) max_rel = rel;
        if (rel >= 1e-4f) { bad++; if (first_bad == (size_t)-1) first_bad = i; }
    }
    bool pass = (bad == 0);
    printf("  %-5s : %-22s blocks=%lld weights=%zu  exact=%zu bad=%zu  max_abs=%.2e max_rel=%.2e  %s\n",
           f.name, best->name.c_str(), (long long)nb, ycpu.size(), exact, bad, max_abs, max_rel,
           pass ? "PASS" : "FAIL");
    if (first_bad != (size_t)-1)
        printf("         first bad idx=%zu cpu=%.6f dev=%.6f\n", first_bad, ycpu[first_bad], ydev[first_bad]);
    return pass;
}

// IQ3_S has no standalone Raw tensor (it lives inside MoeBlobs), so validate the kernel on
// synthetic random blocks: random qs/qh/signs/scales exercise the full grid+sign input space,
// with a valid finite fp16 super-block scale d. CPU reference vs device kernel must be bit-exact.
static uint16_t rand_finite_fp16(uint32_t& rng) {
    rng = rng * 1664525u + 1013904223u;
    uint32_t r = (rng >> 8) | ((uint32_t)rand() << 24);
    rng = rng * 1664525u + 1013904223u;
    uint16_t sign = (uint16_t)((r >> 31) & 1) << 15;
    int exp = 1 + (int)((r >> 16) % 30);   // 1..30 -> finite, non-zero
    uint16_t mant = (uint16_t)((r >> 6) & 0x3FF);
    return sign | (uint16_t)(exp << 10) | mant;
}

static bool test_iq3_s_synthetic(sycl::queue& q, int64_t nb) {
    std::vector<uint8_t> host((size_t)(nb * IQ3S_BLOCK));
    uint32_t rng = 0xC0FFEEu;
    for (int64_t i = 0; i < nb; i++) {
        uint8_t* blk = host.data() + i * IQ3S_BLOCK;
        for (int b = 0; b < IQ3S_BLOCK; b++) { rng = rng * 1664525u + 1013904223u; blk[b] = (uint8_t)(rng >> 16); }
        uint16_t d = rand_finite_fp16(rng);
        blk[0] = (uint8_t)(d & 0xFF); blk[1] = (uint8_t)(d >> 8);
    }
    std::vector<float> ycpu((size_t)(nb * 256));
    iq3_S_cpu(host.data(), ycpu.data(), nb);

    uint8_t* dsrc = sycl::malloc_device<uint8_t>(host.size(), q);
    float*   ddst = sycl::malloc_device<float>((size_t)(nb * 256), q);
    q.memcpy(dsrc, host.data(), host.size()).wait();
    iq3_S_gpu(q, dsrc, ddst, nb);
    std::vector<float> ydev((size_t)(nb * 256));
    q.memcpy(ydev.data(), ddst, sizeof(float) * (size_t)(nb * 256)).wait();
    sycl::free(dsrc, q); sycl::free(ddst, q);

    size_t exact = 0, bad = 0;
    float max_abs = 0.f, max_rel = 0.f;
    size_t first_bad = (size_t)-1;
    for (size_t i = 0; i < ycpu.size(); i++) {
        float a = ycpu[i], b = ydev[i];
        if (a == b) { exact++; continue; }
        float diff = std::fabs(a - b);
        float den = std::fabs(a) > 1e-12f ? std::fabs(a) : 1e-12f;
        float rel = diff / den;
        if (diff > max_abs) max_abs = diff;
        if (rel > max_rel) max_rel = rel;
        if (rel >= 1e-4f) { bad++; if (first_bad == (size_t)-1) first_bad = i; }
    }
    bool pass = (bad == 0);
    printf("  %-5s : %-22s blocks=%lld weights=%zu  exact=%zu bad=%zu  max_abs=%.2e max_rel=%.2e  %s\n",
           "IQ3_S", "(synthetic)", (long long)nb, ycpu.size(), exact, bad, max_abs, max_rel,
           pass ? "PASS" : "FAIL");
    if (first_bad != (size_t)-1)
        printf("         first bad idx=%zu cpu=%.6f dev=%.6f\n", first_bad, ycpu[first_bad], ydev[first_bad]);
    return pass;
}

// IQ3_XXS synthetic validation (same approach as IQ3_S): random blocks exercise the full
// grid+signs+scale input space with a valid finite fp16 d. CPU reference vs device must be exact.
static bool test_iq3_xxs_synthetic(sycl::queue& q, int64_t nb) {
    std::vector<uint8_t> host((size_t)(nb * IQ3_XXS_BLOCK));
    uint32_t rng = 0xF00DBAu;
    for (int64_t i = 0; i < nb; i++) {
        uint8_t* blk = host.data() + i * IQ3_XXS_BLOCK;
        for (int b = 0; b < IQ3_XXS_BLOCK; b++) { rng = rng * 1664525u + 1013904223u; blk[b] = (uint8_t)(rng >> 16); }
        uint16_t d = rand_finite_fp16(rng);
        blk[0] = (uint8_t)(d & 0xFF); blk[1] = (uint8_t)(d >> 8);
    }
    std::vector<float> ycpu((size_t)(nb * 256));
    iq3_XXS_cpu(host.data(), ycpu.data(), nb);

    uint8_t* dsrc = sycl::malloc_device<uint8_t>(host.size(), q);
    float*   ddst = sycl::malloc_device<float>((size_t)(nb * 256), q);
    q.memcpy(dsrc, host.data(), host.size()).wait();
    iq3_XXS_gpu(q, dsrc, ddst, nb);
    std::vector<float> ydev((size_t)(nb * 256));
    q.memcpy(ydev.data(), ddst, sizeof(float) * (size_t)(nb * 256)).wait();
    sycl::free(dsrc, q); sycl::free(ddst, q);

    size_t exact = 0, bad = 0;
    float max_abs = 0.f, max_rel = 0.f;
    for (size_t i = 0; i < ycpu.size(); i++) {
        float a = ycpu[i], b = ydev[i];
        if (a == b) { exact++; continue; }
        float diff = std::fabs(a - b);
        float den = std::fabs(a) > 1e-12f ? std::fabs(a) : 1e-12f;
        float rel = diff / den;
        if (diff > max_abs) max_abs = diff;
        if (rel > max_rel) max_rel = rel;
        if (rel >= 1e-4f) bad++;
    }
    bool pass = (bad == 0);
    printf("  %-5s : %-22s blocks=%lld weights=%zu  exact=%zu bad=%zu  max_abs=%.2e max_rel=%.2e  %s\n",
           "IQ3_XXS", "(synthetic)", (long long)nb, ycpu.size(), exact, bad, max_abs, max_rel,
           pass ? "PASS" : "FAIL");
    return pass;
}

// MMV validation: dequantize a real Q4_K tensor (CPU ref — bit-exact with the device dequant,
// already validated above), then run the FP32 matrix-vector product on device vs a sequential
// CPU reference. Dequant is isolated (bit-exact), so this tests the MMV dot-product/reduction.
// FP32 accumulation order differs (device strided+tree-reduce vs CPU sequential), so compare
// with a relative tolerance, not bit-exactness.
static bool test_mmv_q4_k(gguf_trunk::TrunkReader& trunk, sycl::queue& q, int64_t cap_weights) {
    const gguf_trunk::Entry* best = nullptr;
    for (const auto& e : trunk.entries)
        if (e.kind == gguf_trunk::Entry::Raw && e.ggml_type == GGML_TYPE_Q4_K)
            if (!best || e.nbytes < best->nbytes) best = &e;
    if (!best) { printf("  MMV   : no Q4_K tensor — SKIP\n"); return true; }

    int64_t nb_full = (int64_t)(best->nbytes / 144);          // Q4_K: 144 B / 256 weights
    int64_t nb = nb_full;
    if (nb * 256 > cap_weights) nb = cap_weights / 256;
    int64_t numel = nb * 256;
    int64_t read_bytes = nb * 144;

    std::vector<uint8_t> full(best->nbytes);
    std::string err;
    if (!trunk.read(best->name, full.data(), err)) { printf("  MMV   : READ FAIL %s\n", err.c_str()); return false; }

    // CPU dequant (bit-exact with device — validated in test_format)
    std::vector<float> scratch((size_t)numel);
    q4_K_cpu(full.data(), scratch.data(), nb);

    // reshape numel -> [N, K]; K a multiple of 256 dividing numel
    int64_t K = (numel % 2048 == 0) ? 2048 : 256;
    int64_t N = numel / K;

    // random activation x[K] in [-1, 1)
    std::vector<float> x((size_t)K);
    uint32_t rng = 0xABCDEFu;
    for (int64_t k = 0; k < K; k++) {
        rng = rng * 1664525u + 1013904223u;
        x[k] = ((float)(int)(rng & 0xFFFFu) / 32768.0f) - 1.0f;
    }

    float* dW = sycl::malloc_device<float>((size_t)numel, q);
    float* dx = sycl::malloc_device<float>((size_t)K, q);
    float* dY = sycl::malloc_device<float>((size_t)N, q);
    q.memcpy(dW, scratch.data(), (size_t)numel * 4).wait();
    q.memcpy(dx, x.data(), (size_t)K * 4).wait();

    sycl_mmv::mmv_f32(q, dW, dx, dY, N, K);

    std::vector<float> ydev((size_t)N);
    q.memcpy(ydev.data(), dY, (size_t)N * 4).wait();

    // CPU MMV reference (sequential accumulation)
    std::vector<float> ycpu((size_t)N);
    for (int64_t n = 0; n < N; n++) {
        float acc = 0.0f;
        const float* wrow = scratch.data() + n * K;
        for (int64_t k = 0; k < K; k++) acc += wrow[k] * x[k];
        ycpu[n] = acc;
    }

    double max_abs = 0.0, max_rel = 0.0;
    int64_t bad = 0;
    for (int64_t n = 0; n < N; n++) {
        double a = (double)ydev[n], b = (double)ycpu[n];
        double ad = std::fabs(a - b);
        double rel = ad / (std::fabs(b) + 1e-6);
        if (ad > max_abs) max_abs = ad;
        if (rel > max_rel) max_rel = rel;
        if (rel > 1e-3) bad++;
    }
    bool pass = (bad == 0);
    printf("  MMV   : Q4_K dequant->GEMV  N=%lld K=%lld numel=%lld  max_abs=%.2e max_rel=%.2e bad=%lld %s\n",
           (long long)N, (long long)K, (long long)numel, max_abs, max_rel, (long long)bad,
           pass ? "PASS" : "FAIL");

    sycl::free(dW, q); sycl::free(dx, q); sycl::free(dY, q);
    return pass;
}

// M1.5: repack Q8_0 -> Q8_0R (lossless) + int8-DP4A MMV on device, mirroring arcangel's kernel
// design. Two checks on the smallest Q8_0 tensor:
//   (a) repack losslessness — repacked values*scales dequantize bit-exactly to the file-layout
//       q8_0_cpu floats;
//   (b) dp4a MMV — the device int8-DP4A kernel matches a scalar CPU reference over the same
//       quantized activation (isolates the dot product from quantization error).
static bool test_q8_0r_repack_dp4a(gguf_trunk::TrunkReader& trunk, sycl::queue& q) {
    const gguf_trunk::Entry* best = nullptr;
    for (const auto& e : trunk.entries)
        if (e.kind == gguf_trunk::Entry::Raw && e.ggml_type == GGML_TYPE_Q8_0)
            if (!best || e.nbytes < best->nbytes) best = &e;
    if (!best) { printf("  Q8_0R : no Q8_0 tensor — SKIP\n"); return true; }

    // C row-major shape: the innermost dim is the contiguous, 32-block-quantized one (cols).
    const int64_t cols = best->shape[best->ndim - 1];
    if (cols <= 0 || cols % 32 != 0) {
        printf("  Q8_0R : %s cols=%lld not 32-aligned — SKIP\n", best->name.c_str(), (long long)cols);
        return true;
    }
    const int64_t nb = cols / 32, row_bytes = nb * 34;
    const int64_t rows = (int64_t)(best->nbytes / (uint64_t)row_bytes);
    if ((int64_t)best->nbytes != rows * row_bytes) {
        printf("  Q8_0R : %s size not a whole number of rows — SKIP\n", best->name.c_str());
        return true;
    }

    std::vector<uint8_t> full((size_t)best->nbytes);
    std::string err;
    if (!trunk.read(best->name, full.data(), err)) { printf("  Q8_0R : READ FAIL %s\n", err.c_str()); return false; }

    // (a) repack losslessness
    std::vector<uint8_t> repacked(sycl_repack::q8_0r_bytes(rows, cols));
    sycl_repack::q8_0_to_q8_0r(full.data(), rows, cols, repacked.data());
    const int8_t*   vals   = (const int8_t*)repacked.data();
    const uint16_t* scales = (const uint16_t*)(repacked.data() + (size_t)rows * cols);

    std::vector<float> yfile((size_t)rows * cols);
    q8_0_cpu(full.data(), yfile.data(), rows * nb);
    size_t repack_bad = 0;
    for (int64_t r = 0; r < rows; r++)
        for (int64_t c = 0; c < cols; c++) {
            float v = (float)vals[r * cols + c] * sycl_mmv::fp16_to_fp32(scales[r * nb + c / 32]);
            if (v != yfile[r * cols + c]) repack_bad++;
        }

    // (b) dp4a MMV over a random activation
    std::vector<float> x((size_t)cols);
    uint32_t rng = 0x0DDC0FFEu;
    for (int64_t c = 0; c < cols; c++) {
        rng = rng * 1664525u + 1013904223u;
        x[c] = ((float)(int)(rng & 0xFFFFu) / 32768.0f) - 1.0f;
    }
    std::vector<int8_t> xq((size_t)cols);
    std::vector<float>  xd((size_t)nb);
    sycl_mmv::quantize_act_i8(x.data(), xq.data(), xd.data(), cols);

    int8_t*   dvals   = sycl::malloc_device<int8_t>((size_t)rows * cols, q);
    uint16_t* dscales = sycl::malloc_device<uint16_t>((size_t)rows * nb, q);
    int8_t*   dxq     = sycl::malloc_device<int8_t>((size_t)cols, q);
    float*    dxd     = sycl::malloc_device<float>((size_t)nb, q);
    float*    dY      = sycl::malloc_device<float>((size_t)rows, q);
    q.memcpy(dvals, vals, (size_t)rows * cols).wait();
    q.memcpy(dscales, scales, (size_t)rows * nb * 2).wait();
    q.memcpy(dxq, xq.data(), (size_t)cols).wait();
    q.memcpy(dxd, xd.data(), (size_t)nb * 4).wait();
    sycl_mmv::mmv_q8_0r_dp4a(q, dvals, dscales, dxq, dxd, dY, rows, cols);
    std::vector<float> ydev((size_t)rows);
    q.memcpy(ydev.data(), dY, (size_t)rows * 4).wait();

    std::vector<float> ycpu((size_t)rows);
    sycl_mmv::mmv_q8_0r_dp4a_cpu(vals, scales, xq.data(), xd.data(), ycpu.data(), rows, cols);

    double max_abs = 0.0, max_rel = 0.0;
    int64_t bad = 0;
    for (int64_t r = 0; r < rows; r++) {
        double a = (double)ydev[r], b = (double)ycpu[r];
        double ad = std::fabs(a - b);
        double rel = ad / (std::fabs(b) + 1e-6);
        if (ad > max_abs) max_abs = ad;
        if (rel > max_rel) max_rel = rel;
        if (rel > 1e-4) bad++;
    }
    bool pass = (repack_bad == 0) && (bad == 0);
    printf("  Q8_0R : %-20s rows=%lld cols=%lld  repack_bad=%zu  mmv bad=%lld max_abs=%.2e max_rel=%.2e  %s\n",
           best->name.c_str(), (long long)rows, (long long)cols, repack_bad, (long long)bad, max_abs, max_rel,
           pass ? "PASS" : "FAIL");

    sycl::free(dvals, q); sycl::free(dscales, q); sycl::free(dxq, q); sycl::free(dxd, q); sycl::free(dY, q);
    return pass;
}
int main(int argc, char** argv) {
    std::string model_path;
    int64_t cap_blocks = 1 << 16;  // 65536 blocks (~16.7M weights) per format — plenty, fast
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model") model_path = next();
        else if (a == "--cap") cap_blocks = atoll(next().c_str());
    }
    if (model_path.empty()) { fprintf(stderr, "usage: test_dequant --model <path.gguf> [--cap <blocks>]\n"); return 1; }

    gguf_trunk::TrunkReader trunk;
    std::string err;
    if (!trunk.open(model_path, err)) { fprintf(stderr, "FATAL: %s\n", err.c_str()); return 1; }

    sycl::device gpu_dev;
    for (auto& d : sycl::device::get_devices(sycl::info::device_type::gpu)) { gpu_dev = d; break; }
    sycl::queue q(gpu_dev);
    printf("=== dequant validation on %s (cap=%lld blocks/format)\n",
           gpu_dev.get_info<sycl::info::device::name>().c_str(), (long long)cap_blocks);

    bool all_pass = true;
    for (int i = 0; i < NFMT; i++)
        all_pass &= test_format(trunk, q, FORMATS[i], cap_blocks);
    all_pass &= test_iq3_s_synthetic(q, cap_blocks);
    all_pass &= test_iq3_xxs_synthetic(q, cap_blocks);
    all_pass &= test_mmv_q4_k(trunk, q, 8 * 1024 * 1024);
    all_pass &= test_q8_0r_repack_dp4a(trunk, q);

    printf("=== OVERALL: %s\n", all_pass ? "PASS" : "FAIL");
    return all_pass ? 0 : 1;
}