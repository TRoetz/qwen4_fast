// engine_sycl.cpp — native SYCL port of the qwen4_fast IQ engine for Intel Arc B580 (Xe2).
//
// M0 skeleton (this file): prove the three load-bearing pieces work on B580 before any
// kernel porting:
//   1. GGUF-trunk / .q4iq model load reusing model_format_iq.hpp + gguf_trunk.hpp (host C++).
//   2. SYCL device init + explicit GPU (B580) selection.
//   3. Host -> device copy of a real quantized weight tensor + a device kernel (checksum).
//
// Later milestones: M1 IQ3_XXS dequant+MMV kernel, M2 full 40-layer greedy decode + Gate A
// parity vs engine_iq --mode nospec, M3 XMX/DPAS prefill + MoE + speculative dflash2 + PLE.
//
// Build: build_sycl.bat  (icx -fsycl, oneAPI + MSVC env).

#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>

#include "../model_format_iq.hpp"
#include "../gguf_trunk.hpp"

using namespace q4iq;

static const char* ggml_type_name(uint32_t t) {
    switch (t) {
        case GGML_TYPE_F32: return "F32";
        case GGML_TYPE_F16: return "F16";
        case GGML_TYPE_Q4_0: return "Q4_0";
        case GGML_TYPE_Q4_1: return "Q4_1";
        case GGML_TYPE_Q5_0: return "Q5_0";
        case GGML_TYPE_Q5_1: return "Q5_1";
        case GGML_TYPE_Q8_0: return "Q8_0";
        case GGML_TYPE_Q8_1: return "Q8_1";
        case GGML_TYPE_Q2_K: return "Q2_K";
        case GGML_TYPE_Q3_K: return "Q3_K";
        case GGML_TYPE_Q4_K: return "Q4_K";
        case GGML_TYPE_Q5_K: return "Q5_K";
        case GGML_TYPE_Q6_K: return "Q6_K";
        case GGML_TYPE_Q8_K: return "Q8_K";
        case GGML_TYPE_IQ2_XXS: return "IQ2_XXS";
        case GGML_TYPE_IQ2_XS: return "IQ2_XS";
        case GGML_TYPE_IQ3_XXS: return "IQ3_XXS";
        case GGML_TYPE_IQ1_S: return "IQ1_S";
        case GGML_TYPE_IQ4_NL: return "IQ4_NL";
        case GGML_TYPE_IQ3_S: return "IQ3_S";
        case GGML_TYPE_IQ2_S: return "IQ2_S";
        case GGML_TYPE_IQ4_XS: return "IQ4_XS";
        case GGML_TYPE_I64: return "I64";
        case GGML_TYPE_IQ1_M: return "IQ1_M";
        case GGML_TYPE_BF16: return "BF16";
        default: return "?";
    }
}

static const char* entry_kind_name(gguf_trunk::Entry::Kind k) {
    switch (k) {
        case gguf_trunk::Entry::Raw: return "Raw";
        case gguf_trunk::Entry::ToF32: return "ToF32";
        case gguf_trunk::Entry::ToBF16: return "ToBF16";
        case gguf_trunk::Entry::ConcatBF16: return "ConcatBF16";
        case gguf_trunk::Entry::PleArray: return "PleArray";
        case gguf_trunk::Entry::MoeMeta: return "MoeMeta";
        case gguf_trunk::Entry::MoeBlobs: return "MoeBlobs";
        default: return "?";
    }
}

int main(int argc, char** argv) {
    std::string model_path;
    bool serve_stdin = false;  // placeholder — request loop lands in M2
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model") model_path = next();
        else if (a == "--serve-stdin") serve_stdin = true;
        else { fprintf(stderr, "M0: ignoring arg '%s'\n", a.c_str()); }
    }
    if (model_path.empty()) {
        fprintf(stderr, "usage: qwen4_fast_sycl --model <path.gguf|.q4iq> [--serve-stdin]\n");
        return 1;
    }

    // ---- 1. model load (GGUF trunk w/ split-sibling discovery, or .q4iq) ----
    gguf_trunk::TrunkReader trunk;
    std::string err;
    if (!trunk.open(model_path, err)) {
        fprintf(stderr, "FATAL: trunk open failed: %s\n", err.c_str());
        return 1;
    }
    printf("=== model: %s\n", model_path.c_str());
    printf("=== packed entries: %zu\n", trunk.entries.size());

    // type histogram + first entries
    uint64_t type_bytes[64] = {0};
    uint64_t total = 0;
    for (const auto& e : trunk.entries) {
        if (e.ggml_type < 64) type_bytes[e.ggml_type] += e.nbytes;
        total += e.nbytes;
    }
    printf("=== total packed bytes: %.2f GiB\n", total / 1073741824.0);
    for (uint32_t t = 0; t < 64; t++)
        if (type_bytes[t]) printf("    %-8s %8.2f GiB\n", ggml_type_name(t), type_bytes[t] / 1073741824.0);
    // Full manifest dump (the key to M1/M2 tensor mapping). Dump ALL entries.
    printf("=== ALL %zu entries:\n", trunk.entries.size());
    for (size_t i = 0; i < trunk.entries.size(); i++) {
        const auto& e = trunk.entries[i];
        char shape[64] = "";
        for (uint32_t d = 0; d < e.ndim && d < 4; d++) {
            char tmp[24]; snprintf(tmp, sizeof(tmp), "%s%lld", d ? "x" : "", (long long)e.shape[d]);
            strncat(shape, tmp, sizeof(shape) - strlen(shape) - 1);
        }
        printf("    [%4zu] %-34s %-8s %-11s %-22s bytes=%llu\n",
               i, e.name.c_str(), ggml_type_name(e.ggml_type), entry_kind_name(e.kind),
               shape, (unsigned long long)e.nbytes);
    }

    // ---- 2. SYCL device init (explicit GPU pick) ----
    sycl::device gpu_dev;
    bool have_gpu = false;
    for (auto& d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        printf("=== candidate GPU: %s\n", d.get_info<sycl::info::device::name>().c_str());
        if (!have_gpu) { gpu_dev = d; have_gpu = true; }
    }
    if (!have_gpu) { fprintf(stderr, "FATAL: no GPU device\n"); return 1; }
    sycl::queue q(gpu_dev);
    auto props = gpu_dev.get_info<sycl::info::device::name>();
    unsigned cu = gpu_dev.get_info<sycl::info::device::max_compute_units>();
    double mem = gpu_dev.get_info<sycl::info::device::global_mem_size>() / 1073741824.0;
    printf("=== selected: %s  CU=%u  mem=%.2f GiB\n", props.c_str(), cu, mem);

    // ---- 3. host -> device copy of a real IQ3_XXS weight + device checksum kernel ----
    const gguf_trunk::Entry* pick = nullptr;
    for (const auto& e : trunk.entries)
        if (e.kind == gguf_trunk::Entry::Raw && e.ggml_type == GGML_TYPE_IQ3_XXS) { pick = &e; break; }
    if (!pick)
        for (const auto& e : trunk.entries)
            if (e.kind == gguf_trunk::Entry::Raw) { pick = &e; break; }
    if (pick) {
        std::vector<uint8_t> host(pick->nbytes);
        if (!trunk.read(pick->name, host.data(), err)) {
            fprintf(stderr, "FATAL: read '%s' failed: %s\n", pick->name.c_str(), err.c_str());
            return 1;
        }
        // host checksum
        uint64_t hsum = 0;
        for (size_t i = 0; i < host.size(); i++) hsum = hsum * 131 + host[i] + 1;

        uint8_t* dptr = sycl::malloc_device<uint8_t>(pick->nbytes, q);
        q.memcpy(dptr, host.data(), pick->nbytes).wait();

        // device checksum (serial single_task — enough to prove the data path for M0)
        const size_t nb = pick->nbytes;  // capture size by value (pick is a host pointer)
        uint64_t* dsum = sycl::malloc_device<uint64_t>(1, q);
        q.parallel_for(sycl::range<1>(1), [=](sycl::id<1>) {
            uint64_t s = 0;
            for (size_t i = 0; i < nb; i++) s = s * 131 + dptr[i] + 1;
            *dsum = s;
        }).wait();
        uint64_t dval = 0;
        q.memcpy(&dval, dsum, sizeof(dval)).wait();

        printf("=== tensor '%s' (%s, %llu bytes) host->device OK\n",
               pick->name.c_str(), ggml_type_name(pick->ggml_type), (unsigned long long)pick->nbytes);
        printf("=== checksum host=%llu device=%llu  %s\n",
               (unsigned long long)hsum, (unsigned long long)dval, hsum == dval ? "MATCH" : "MISMATCH");

        sycl::free(dptr, q);
        sycl::free(dsum, q);
    } else {
        printf("=== no Raw entry found to copy (manifest layout unexpected)\n");
    }

    if (serve_stdin) printf("=== --serve-stdin requested; request loop lands in M2 (decode parity)\n");
    printf("=== M0 skeleton complete\n");
    return 0;
}