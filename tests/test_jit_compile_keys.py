"""Native PPU host-codegen regression; requires the source checkout and PPU SDK.

Run on an idle PPU: python tests/test_jit_compile_keys.py -v
Host checks exercise codegen and keys. The coexistence check compiles generated
GEMMs in one translation unit without launching them.
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import torch
from torch.utils.cpp_extension import load_inline


# Keep the native checks with their Python runner; no production test bindings.
CPP_SOURCE = r'''
// Exercise the actual host code generators, without compiling or launching GEMMs.
#include "jit_kernels/impls/ppu0010/bf16_gemm.hpp"
#include "jit_kernels/impls/ppu0010/bf16xfp32_gemm.hpp"
#include "jit_kernels/impls/ppu0015/bf16_gemm_swiglu.hpp"
#include "jit_kernels/impls/ppu0015/fp4_gemm.hpp"
#include "jit_kernels/impls/ppu0015/fp8_gemm.hpp"
#include "jit_kernels/impls/ppu0015/fp8_gemm_bias.hpp"
#include "jit_kernels/impls/ppu0015/fp8_gemm_segmented.hpp"
#include "jit_kernels/impls/ppu0015/fp8_dense_cute_free_runtime.hpp"

#include <stdexcept>
#include <vector>

namespace {
using namespace deep_gemm;

template <typename Runtime, typename Change>
int check_change(const typename Runtime::Args& base, Change change,
                 const char* field, bool changes_source = true) {
    auto other = base;
    change(other);
    const bool same_source = Runtime::generate_impl(base) == Runtime::generate_impl(other);
    const bool same_key = Runtime::compile_key(base) == Runtime::compile_key(other);
    if (same_source == changes_source || same_key == changes_source)
        throw std::runtime_error(std::string(field) + ": expected " +
                                 (changes_source ? "distinct source and keys" : "the same source and key"));
    return 1;
}

template <typename Runtime>
typename Runtime::Args dense_args() {
    typename Runtime::Args args{};
    auto& info = args.launch_info;
    info.block_m = 128; info.block_n = 128; info.block_k = 64;
    info.warp_m = 32; info.warp_n = 64; info.num_stages = 4;
    info.gemm_type = "Normal"; info.kernel_name = "test_gemm";
    args.kernel_params.problem_shape = cute::make_tuple(64, 512, 512, 1);
    return args;
}

// Shared fields still exercise each runtime's own compile_key and generate_impl.
template <typename Runtime>
int tile_checks(const typename Runtime::Args& args) {
    int count = 0;
#define CHECK_TILE(field, value) \
    count += check_change<Runtime>(args, [](auto& a) { a.launch_info.field = value; }, #field)
    CHECK_TILE(block_m, 64);
    CHECK_TILE(block_n, 256);
    CHECK_TILE(block_k, 128);
    CHECK_TILE(warp_m, 64);
    CHECK_TILE(warp_n, 32);
    CHECK_TILE(num_stages, 3);
    CHECK_TILE(kernel_name, "another_entry");
#undef CHECK_TILE
    return count;
}

template <typename Runtime>
int dynamic_checks(const typename Runtime::Args& args) {
    int count = 0;
    count += check_change<Runtime>(args, [](auto& a) {
        a.launch_args.grid_dim = dim3(19, 2, 1);
        a.launch_args.block_dim = dim3(256, 1, 1);
    }, "launch dimensions", false);
    count += check_change<Runtime>(args, [](auto& a) {
        cute::get<0>(a.kernel_params.problem_shape) = 96;
        a.kernel_params.hw_info.cu_count = 19;
        auto& ptr_a = a.kernel_params.collective_mainloop_params.ptr_A;
        ptr_a = reinterpret_cast<std::remove_reference_t<decltype(ptr_a)>>(uintptr_t(0x1000));
        auto& ptr_d = a.kernel_params.collective_epilogue_params.ptr_D;
        ptr_d = reinterpret_cast<std::remove_reference_t<decltype(ptr_d)>>(uintptr_t(0x2000));
        a.kernel_params.workspace = reinterpret_cast<void*>(uintptr_t(0x1000));
    }, "runtime M/CU/workspace", false);
    return count;
}

template <typename Output, Bf16GemmVariant Variant = Bf16GemmVariant::kDefault>
int bf16_checks() {
    using Runtime = PPU0015_DenseBF16GemmCuteFreeRuntimeT<Output, Variant>;
    constexpr bool kWithC = Variant == Bf16GemmVariant::kWithC;
    constexpr bool kRowBias = Variant == Bf16GemmVariant::kRowBias;
    constexpr bool kPartial = Variant == Bf16GemmVariant::kSplitKPartial;
    auto args = dense_args<Runtime>();
    args.launch_info.warp_k = 64;
    int count = tile_checks<Runtime>(args) + dynamic_checks<Runtime>(args);
#define CHECK_BF16(field, value) \
    count += check_change<Runtime>(args, [](auto& a) { a.launch_info.field = value; }, #field)
    CHECK_BF16(warp_k, 32);
    CHECK_BF16(dense_s2_opt, true);
    CHECK_BF16(overlap_prologue, true);
    CHECK_BF16(b_cache_policy, 3);
    CHECK_BF16(nonpersistent, true);
    CHECK_BF16(layout.a_m_major, true);
    CHECK_BF16(layout.b_n_major, true);
    CHECK_BF16(gemm_type, "MGroupedContiguous");
#undef CHECK_BF16
    count += check_change<Runtime>(args, [](auto& a) {
        cute::get<1>(a.kernel_params.problem_shape) = 514;
    }, "N alignment");
    count += check_change<Runtime>(args, [](auto& a) {
        cute::get<1>(a.kernel_params.problem_shape) = 768;
        cute::get<2>(a.kernel_params.problem_shape) = 1024;
    }, "aligned N and runtime K", false);
    auto unaligned_n = args;
    cute::get<1>(unaligned_n.kernel_params.problem_shape) = 514;
    count += check_change<Runtime>(unaligned_n, [](auto& a) {
        cute::get<1>(a.kernel_params.problem_shape) = 515;
    }, "odd N changes packed-store eligibility");
    count += check_change<Runtime>(args, [](auto& a) {
        auto& ptr_d = a.kernel_params.collective_epilogue_params.ptr_D;
        using Element = std::remove_pointer_t<std::remove_reference_t<decltype(ptr_d)>>;
        ptr_d = reinterpret_cast<std::remove_reference_t<decltype(ptr_d)>>(uintptr_t(sizeof(Element)));
    }, "output pointer alignment changes packed-store eligibility");
    count += check_change<Runtime>(args, [](auto& a) {
        a.launch_info.prefetch_c_in_prologue = true;
    }, "prefetch_c_in_prologue", kWithC);
    for (bool prefetch : {false, true}) {
        args.launch_info.prefetch_c_in_prologue = prefetch;
        const std::string output = std::is_same_v<Output, float> ? "float" : "cutlass::bfloat16_t";
        const std::string tail = "GemmTypeTag, " + output + ", 1, false" +
            (kWithC ? (prefetch ? ", true, true" : ", true") : "") + ">;";
        const auto code = Runtime::generate_impl(args);
        if (code.find(tail) == std::string::npos)
            throw std::runtime_error("Unexpected dense BF16 output/with-C/prefetch template arguments");
        if ((code.find("ElementOutput* bias") != std::string::npos) != kRowBias ||
            (code.find("kernel(params, smem, bias)") != std::string::npos) != kRowBias)
            throw std::runtime_error("Unexpected BF16 row-bias kernel signature or invocation");
        if ((code.find("params.ptr_A += blockIdx.z") != std::string::npos) != kPartial ||
            (code.find("params.ptr_B += blockIdx.z") != std::string::npos) != kPartial ||
            (code.find("params.ptr_D += int64_t(blockIdx.z)") != std::string::npos) != kPartial)
            throw std::runtime_error("Unexpected BF16 split-K pointer offsets");
        count += 3;
    }
    return count;
}

int swiglu_checks() {
    using Runtime = dense_fused::SwiGLURuntime;
    using namespace dense_fused::swiglu_config;
    Runtime::Args args{};
    args.tile = {128, 128, 64, 64, 32, 2, kAnyN};
    args.store = Store::kBuffered;
    args.prefetch = Prefetch::kNone;
    int count = check_change<Runtime>(args, [](auto& a) { a.store = Store::kWriteThrough; }, "SwiGLU store");
    count += check_change<Runtime>(args, [](auto& a) { a.prefetch = Prefetch::kNextTile; }, "SwiGLU prefetch");
    count += check_change<Runtime>(args, [](auto& a) { a.cache_coordinates = true; }, "SwiGLU coordinates");
    return count;
}

template <typename Output>
int dual_b_checks() {
    using Runtime = PPU0015_DenseBf16xFp32GemmCuteFreeRuntimeT<Output>;
    typename Runtime::Args args{};
    auto& i = args.launch_info;
    i.block_m = 128; i.block_n = 128; i.block_k = 64;
    i.warp_m = 32; i.warp_n = 64; i.warp_k = 64; i.num_stages = 4;
    i.gemm_type = "Normal"; i.kernel_name = "test_dual_b";
    i.decode_split_k = 1;
    i.packed_store = true;
    args.kernel_params.M = 256; args.kernel_params.N = 384; args.kernel_params.K = 7168;
    int count = tile_checks<Runtime>(args);
#define CHECK_DUAL(field, value) \
    count += check_change<Runtime>(args, [](auto& a) { a.launch_info.field = value; }, #field)
    CHECK_DUAL(warp_k, 32);
    CHECK_DUAL(gemm_type, "MGroupedContiguous");
    CHECK_DUAL(early_g2s, true);
    CHECK_DUAL(mma_s2r_overlap, true);
    CHECK_DUAL(overlap_prologue, true);
    CHECK_DUAL(valid_epilogue, true);
    CHECK_DUAL(packed_dual_n, true);
    CHECK_DUAL(static_router, true);
    CHECK_DUAL(static_stages, true);
    CHECK_DUAL(decode_split_k, 2);
    CHECK_DUAL(packed_store, false);
    CHECK_DUAL(cta_k, true);
    CHECK_DUAL(one_tile, true);
    CHECK_DUAL(k_order, 6);
#undef CHECK_DUAL
    count += check_change<Runtime>(args, [](auto& a) { a.kernel_params.N = 386; }, "N alignment");
    count += check_change<Runtime>(args, [](auto& a) {
        a.kernel_params.M = 512; a.kernel_params.N = 512; a.kernel_params.K = 8192;
        a.kernel_params.low_scale = 0.5f; a.kernel_params.lda = 8192;
        a.kernel_params.ptr_A = reinterpret_cast<const cutlass::bfloat16_t*>(uintptr_t(0x1000));
        a.kernel_params.ptr_D = reinterpret_cast<Output*>(uintptr_t(0x2000));
        a.launch_args.grid_dim = dim3(20); a.launch_args.smem_size = 65536;
    }, "dynamic dimensions, scale, strides, addresses and launch", false);
    args.launch_info.static_router = true;
    count += check_change<Runtime>(args, [](auto& a) { a.kernel_params.M += 1; }, "static M");
    count += check_change<Runtime>(args, [](auto& a) { a.kernel_params.N += 128; }, "static N");
    count += check_change<Runtime>(args, [](auto& a) { a.kernel_params.K += 64; }, "static K");
    const auto source = Runtime::generate_impl(args);
    for (const char* fixed : {
        "using Pipeline = dual_b::PipelinePolicy<0, 0, 0, 0>;",
        "using Policy = dual_b::KernelPolicy<Pipeline, 0, 0, 0, 256, 384, 7168, 1, 1, 0, 0>;",
        ", Policy>;", "host/device Params ABI mismatch", "host/device shared storage mismatch",
        "__launch_bounds__(deep_gemm::Kernel::MaxThreadsPerBlock, 1)",
        "BF16xFp32GemmCuteFreeKernel<128, 128, 64, 32, 64, 64, 4, true, true,"}) {
        if (source.find(fixed) == std::string::npos)
            throw std::runtime_error("fixed dual-B codegen default mismatch");
        ++count;
    }
    for (const char* prefix : {"DG_DUAL_B_", "DG_BFOUT_"}) {
        if (source.find(prefix) != std::string::npos)
            throw std::runtime_error("dual-B codegen leaked a configuration macro");
        ++count;
    }
    return count;
}

int dual_b_lut_checks(std::vector<std::string>* sources = nullptr) {
    using namespace dual_b;
    int count = 0;
    struct Expected {
        int m, n, k;
        at::ScalarType dtype;
        int bm, bn, bk, wm, wn, wk, stages, fixed_grid, grid, smem;
        unsigned pipeline;
        int split_k, k_order;
    };
    const Expected cases[] = {
        {8,384,7168,at::kBFloat16,16,16,128,16,16,128,4,48,48,65536,PackedStore|StaticShape|PackedN,2,0},
        {16,384,7168,at::kBFloat16,16,16,128,16,16,128,4,48,48,65536,PackedStore|StaticShape|PackedN,2,0},
        {128,384,7168,at::kBFloat16,48,32,128,16,16,128,5,36,36,143360,PackedStore|StaticShape|OneTile,1,0},
        {256,384,7168,at::kBFloat16,96,32,128,48,16,64,6,36,36,245760,PackedStore|StaticShape|OneTile|CtaK,1,0},
        {512,384,7168,at::kBFloat16,96,64,64,48,16,64,5,36,36,143360,PackedStore|StaticShape|OneTile|MmaS2ROverlap,1,0},
        {1024,384,7168,at::kBFloat16,192,64,64,48,32,64,4,36,36,163840,PackedStore|StaticShape|OneTile|MmaS2ROverlap,1,0},
        {2048,384,7168,at::kBFloat16,256,96,64,32,48,64,4,32,32,229376,PackedStore|StaticShape|OverlapPrologue,1,0},
        {4096,384,7168,at::kBFloat16,320,128,64,80,32,64,3,39,39,221184,PackedStore,1,0},
        {8192,384,7168,at::kBFloat16,320,128,64,80,32,64,3,39,39,221184,PackedStore|StaticShape|OverlapPrologue|ValidEpilogue,1,1},
        {16384,384,7168,at::kBFloat16,256,128,64,64,32,64,4,39,39,262144,PackedStore|StaticShape|OverlapPrologue|ValidEpilogue|StaticStages,1,6},
        {32768,384,7168,at::kBFloat16,256,128,64,64,16,64,4,0,39,262144,0,1,0},
        {8,384,7168,at::kFloat,16,16,128,16,16,128,4,0,48,65536,StaticShape|PackedN,2,0},
        {16,384,7168,at::kFloat,16,16,128,16,16,128,4,0,48,65536,StaticShape|PackedN,2,0},
        {128,384,7168,at::kFloat,64,32,128,16,16,128,4,0,24,131072,StaticShape|EarlyG2S,1,0},
        {256,384,7168,at::kFloat,96,32,64,32,16,64,7,0,36,143360,StaticShape|EarlyG2S,1,0},
        {512,384,7168,at::kFloat,128,64,64,32,16,64,4,0,24,131072,StaticShape,1,0},
        {1024,384,7168,at::kFloat,192,64,64,32,16,64,4,0,36,163840,0,1,0},
        {2048,384,7168,at::kFloat,128,192,64,32,32,64,4,0,32,262144,0,1,0},
        {4096,384,7168,at::kFloat,320,128,64,80,32,64,2,0,39,147456,StaticShape|ValidEpilogue,1,0},
        {8192,384,7168,at::kFloat,320,128,64,80,32,64,3,0,39,221184,0,1,0},
        {16384,384,7168,at::kFloat,256,128,64,64,32,64,4,0,39,262144,StaticShape|OverlapPrologue|ValidEpilogue,1,0},
        {32768,384,7168,at::kFloat,256,128,64,64,16,64,4,0,39,262144,0,1,0},
        {512,2048,4096,at::kBFloat16,128,256,64,64,32,64,3,0,32,245760,0,1,0},
        {512,2048,4096,at::kFloat,128,256,64,64,32,64,3,0,32,245760,0,1,0},
    };
    for (const auto& e : cases) {
        const ExactKey key{e.m,e.n,e.k,e.dtype,AC_PPU0015,39};
        const auto* cfg = exact_config(key,false,false);
        if (!cfg || !(cfg->key == key))
            throw std::runtime_error("exact LUT key mismatch");
        const auto geometry = std::make_tuple(cfg->bm,cfg->bn,cfg->bk,cfg->wm,cfg->wn,cfg->wk,cfg->stages);
        const auto wanted = std::make_tuple(e.bm,e.bn,e.bk,e.wm,e.wn,e.wk,e.stages);
        if (geometry != wanted || cfg->grid != e.fixed_grid || cfg->pipeline != e.pipeline
            || cfg->decode_split_k != e.split_k || cfg->k_order != e.k_order)
            throw std::runtime_error("LUT geometry or pipeline mismatch");
        const int smem = shared_storage_bytes(cfg->bm,cfg->bn,cfg->bk,cfg->wm,cfg->wn,cfg->wk,
            cfg->stages,cfg->has(PackedN),cfg->decode_split_k,cfg->has(CtaK));
        if (smem != e.smem || smem > 256 * 1024)
            throw std::runtime_error("LUT shared storage mismatch");
        const int output_tiles = ceil_div(key.m,cfg->bm) * ceil_div(key.n,cfg->has(PackedN) ? cfg->bn/2 : cfg->bn);
        const int grid = cfg->grid > 0 ? cfg->grid : std::min((256 * 1024 / smem) * key.num_sms,output_tiles);
        if (grid != e.grid || grid > output_tiles || (cfg->has(OneTile) && grid != output_tiles))
            throw std::runtime_error("LUT launch grid mismatch");
        ++count;
        const ExactKey misses[] = {
            {key.m+1,key.n,key.k,key.output_dtype,key.soc,key.num_sms},
            {key.m,key.n+2,key.k,key.output_dtype,key.soc,key.num_sms},
            {key.m,key.n,key.k+64,key.output_dtype,key.soc,key.num_sms},
            {key.m,key.n,key.k,at::kHalf,key.soc,key.num_sms},
            {key.m,key.n,key.k,key.output_dtype,AC_PPU0010,key.num_sms},
            {key.m,key.n,key.k,key.output_dtype,AC_PPU_MAX_ARCH,key.num_sms},
            {key.m,key.n,key.k,key.output_dtype,key.soc,20},
            {key.m,key.n,key.k,key.output_dtype,key.soc,38},
            {key.m,key.n,key.k,key.output_dtype,key.soc,40},
            {key.m,key.n,key.k,key.output_dtype,key.soc,64},
        };
        for (const auto& other : misses) {
            if (key == other || other == key || exact_config(other,false,false) || exact_config(other,false,true))
                throw std::runtime_error("non-exact LUT key hit");
            ++count;
        }
        auto other_dtype = key;
        other_dtype.output_dtype = key.output_dtype == at::kFloat ? at::kBFloat16 : at::kFloat;
        const auto* other_cfg = exact_config(other_dtype,false,false);
        bool other_expected = false;
        for (const auto& candidate : cases)
            other_expected |= candidate.m == key.m && candidate.n == key.n && candidate.k == key.k
                && candidate.dtype == other_dtype.output_dtype;
        if (key == other_dtype || other_dtype == key || bool(other_cfg) != other_expected
            || (other_cfg && (other_cfg == cfg || !(other_cfg->key == other_dtype))))
            throw std::runtime_error("LUT output dtype mismatch");
        ++count;
        if (exact_config(key,true,false) || exact_config(key,true,true))
            throw std::runtime_error("explicit config priority bypassed");
        const auto* rtc_cfg = exact_config(key,false,true);
        if (rtc_cfg != (cfg->has(PackedStore) ? nullptr : cfg))
            throw std::runtime_error("LUT backend eligibility mismatch");
        ++count;
        auto check_codegen = [&](auto output) {
            using Runtime = PPU0015_DenseBf16xFp32GemmCuteFreeRuntimeT<decltype(output)>;
            typename Runtime::Args args{};
            args.launch_info = {cfg->bm,cfg->bn,cfg->bk,cfg->wm,cfg->wn,cfg->wk,cfg->stages,
                "Normal","test_dual_b_lut",cfg->has(EarlyG2S),cfg->has(MmaS2ROverlap),
                cfg->has(OverlapPrologue),cfg->has(ValidEpilogue),cfg->has(PackedN),cfg->has(StaticShape),
                cfg->has(StaticStages),cfg->decode_split_k,cfg->has(PackedStore),cfg->has(CtaK),
                cfg->has(OneTile),cfg->k_order};
            args.kernel_params.M = key.m; args.kernel_params.N = key.n; args.kernel_params.K = key.k;
            if (sources) args.launch_info.kernel_name += std::to_string(sources->size());
            const auto source = Runtime::generate_impl(args);
            const auto pipeline = fmt::format("dual_b::PipelinePolicy<{}, {}, {}, {}>",
                int(cfg->has(EarlyG2S)), int(cfg->has(MmaS2ROverlap)),
                int(cfg->has(StaticStages)), cfg->has(PackedStore) ? cfg->k_order : 0);
            const auto policy = fmt::format("dual_b::KernelPolicy<Pipeline, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>",
                int(cfg->has(OverlapPrologue)), int(cfg->has(ValidEpilogue)), int(cfg->has(PackedN)),
                cfg->has(StaticShape) ? key.m : 0, cfg->has(StaticShape) ? key.n : 0,
                cfg->has(StaticShape) ? key.k : 0, cfg->decode_split_k, int(cfg->has(PackedStore)),
                int(cfg->has(PackedStore) && cfg->has(CtaK)), int(cfg->has(PackedStore) && cfg->has(OneTile)));
            if (source.find(pipeline) == std::string::npos || source.find(policy) == std::string::npos
                || source.find("DG_DUAL_B_") != std::string::npos || source.find("DG_BFOUT_") != std::string::npos
                || source.find(fmt::format("Kernel::SharedStorageSize == {}",e.smem)) == std::string::npos)
                throw std::runtime_error("LUT template policy or storage mismatch");
            if (sources) sources->push_back(source);
            ++count;
        };
        if (key.output_dtype == at::kFloat) check_codegen(float{});
        else check_codegen(cutlass::bfloat16_t{});
    }
    return count;
}

int int8_checks() {
    using Runtime = PPU0015_DenseINT8GemmCutlass3Runtime;
    auto args = dense_args<Runtime>();
    args.type_info = "int8_t"; args.launch_info.warp_k = 64;
    int count = tile_checks<Runtime>(args) + dynamic_checks<Runtime>(args);
    count += check_change<Runtime>(args, [](auto& a) {
        a.type_info = "cutlass::float_e4m3_t";
    }, "INT8/FP8 channel element type");
    count += check_change<Runtime>(args, [](auto& a) { a.launch_info.warp_k = 32; }, "warp_k");
    count += check_change<Runtime>(args, [](auto& a) { a.launch_info.dense_s2_opt = true; }, "dense_s2_opt");
    count += check_change<Runtime>(args, [](auto& a) {
        cute::get<1>(a.kernel_params.problem_shape) = 514;
    }, "N alignment");
    count += check_change<Runtime>(args, [](auto& a) {
        cute::get<1>(a.kernel_params.problem_shape) = 768;
        cute::get<2>(a.kernel_params.problem_shape) = 1024;
    }, "aligned N and runtime K", false);
    auto narrow_k = [](int m, int n, int k) {
        int wk = 0;
        const auto tile = deep_gemm_int8::fp8_dense_narrow_k(m, n, k, 39, wk);
        const auto expected = n <= 16 * 39
            ? deep_gemm_int8::DenseTile{n / 16, 16, 16, 1024, 16, 16, 3, {98304, 128, 0}}
            : deep_gemm_int8::DenseTile{n / 32, 16, 32, 1024, 16, 16, 5, {245760, 128, 0}};
        if (tile && (wk != 256 || *tile != expected))
            throw std::runtime_error("FP8 narrow K split mismatch");
        return bool(tile);
    };
    const bool auto_split = !std::getenv("DG_INT8_ADAPTIVE");
    if (narrow_k(1, 160, 5120) != auto_split || narrow_k(16, 608, 6144) != auto_split ||
        narrow_k(1, 640, 6144) != auto_split || narrow_k(16, 1248, 7168) != auto_split ||
        narrow_k(16, 128, 6144) || narrow_k(16, 624, 6144) || narrow_k(17, 512, 7168) ||
        narrow_k(16, 512, 4096) || narrow_k(16, 512, 5632) ||
        narrow_k(17, 768, 7168) || narrow_k(16, 1280, 7168) ||
        narrow_k(16, 656, 7168) || narrow_k(16, 768, 5120) || narrow_k(16, 768, 6656))
        throw std::runtime_error("FP8 narrow K split boundary mismatch");
    ++count;
    // For equal wave counts, narrowing BN saves 1/16 or more, but less
    // than the 10% needed for a shorter K loop. Keep the two-resident
    // 128-square baseline when its occupancy outweighs the padded work.
    using deep_gemm_int8::fp8_dense_compute_tile;
    const auto long_k = fp8_dense_compute_tile(197, 8192, 3072, 39, 256, 256);
    if (!long_k || std::get<2>(*long_k) != 224 ||
        fp8_dense_compute_tile(197, 8192, 2048, 39, 256, 256) ||
        fp8_dense_compute_tile(197, 2560, 3072, 39, 128, 128))
        throw std::runtime_error("FP8 dense wave or occupancy guard changed");
    ++count;
    // Three M tiles and 13 N tiles exactly fill the 39 CUs. The next
    // N tile needs another wave, so keep the residency-oriented baseline.
    const deep_gemm_int8::DenseTile narrow{39, 192, 64, 128, 48, 32, 2, {65536, 128, 0}};
    int warp_k = 0;
    auto fit = [&](int n, int k) { return deep_gemm_int8::fp8_dense_wave_fit(385, n, k, narrow, warp_k); };
    const deep_gemm_int8::DenseTile wide{39, 64, 256, 128, 32, 64, 3, {122880, 128, 0}};
    const auto one_wave = fit(832, 4096);
    const auto square = deep_gemm_int8::fp8_dense_wave_fit(380, 1536, 4096, wide, warp_k);
    if (std::getenv("DG_INT8_ADAPTIVE") ? (one_wave || square) :
        (!one_wave || std::get<6>(*one_wave) != 5 || std::get<0>(std::get<7>(*one_wave)) != 163840 ||
         !square || *square != deep_gemm_int8::DenseTile{39, 128, 128, 128, 32, 64, 5, {163840, 128, 0}} ||
         fit(848, 4096) || fit(832, 1408) ||
         deep_gemm_int8::fp8_dense_wave_fit(167, 2560, 4096, wide, warp_k) || warp_k != 0))
        throw std::runtime_error("FP8 dense single-wave pipeline guard changed");
    ++count;
    const deep_gemm_int8::DenseTile decode_base{39, 128, 128, 128, 32, 64, 4, {131072, 128, 0}};
    auto short_decode = [&](int m, int n, int k) {
        return deep_gemm_int8::fp8_dense_wave_fit(m, n, k, decode_base, warp_k);
    };
    const auto compact_decode = short_decode(96, 7168, 768);
    const auto full_decode = short_decode(128, 7168, 1536);
    if (std::getenv("DG_INT8_ADAPTIVE") ? (compact_decode || full_decode) :
        (!compact_decode || std::get<1>(*compact_decode) != 96 || std::get<2>(*compact_decode) != 192 ||
         !full_decode || std::get<3>(*full_decode) != 256 || short_decode(97, 7168, 768) ||
         short_decode(64, 7168, 1536) || short_decode(129, 7168, 1536) || short_decode(96, 4992, 1536) ||
         short_decode(96, 7504, 1536) || short_decode(96, 7168, 1152) || short_decode(96, 7168, 2048) ||
         short_decode(80, 5504, 1536) || short_decode(80, 6656, 1536) ||
         short_decode(128, 7168, 1280) || !short_decode(112, 7168, 1024) || warp_k != 0))
        throw std::runtime_error("Short FP8 decode wave guard mismatch");
    ++count;
    int split_k = 0;
    const auto split = deep_gemm_int8::fp8_dense_wave_fit(102, 5120, 8192, decode_base, split_k);
    if (std::getenv("DG_INT8_ADAPTIVE") ? (split || split_k) :
        (!split || *split != deep_gemm_int8::DenseTile{36, 112, 144, 256, 112, 16, 4, {262144, 128, 0}} ||
         split_k != 128 || short_decode(102, 5120, 5632) || short_decode(102, 5120, 6272) ||
         warp_k != 0))
        throw std::runtime_error("FP8 single-wave K partition mismatch");
    ++count;
    auto trim = [&](int m, int bm, int k = 4096) {
        deep_gemm_int8::DenseTile base{39, bm, 256, 128, bm / 4, 64, 4, {0, 128, 0}};
        return deep_gemm_int8::fp8_dense_wave_fit(m, 9216, k, base, warp_k);
    };
    const auto small = trim(224, 256), large = trim(288, 192), extra_row = trim(289, 192);
    if (std::getenv("DG_INT8_ADAPTIVE") ? (small || large || extra_row) :
        (!small || *small != deep_gemm_int8::DenseTile{39, 224, 256, 128, 112, 32, 4, {245760, 128, 0}} ||
         !large || *large != deep_gemm_int8::DenseTile{39, 288, 256, 128, 144, 32, 3, {208896, 128, 0}} ||
         !extra_row || std::get<1>(*extra_row) != 320 || trim(224, 256, 2048)))
        throw std::runtime_error("FP8 dense M padding guard changed");
    using Bias = Fp8ChannelwiseRuntime<Fp8ChannelwiseBias>;
    args.type_info = "cutlass::float_e4m3_t";
    count += check_change<Runtime>(args, [](auto& a) { a.prefetch_next = true; }, "dense FP8 next tile");
    auto prefetched = args;
    prefetched.prefetch_next = true;
    count += check_change<Runtime>(prefetched, [](auto& a) { a.vector_store = true; }, "dense FP8 BF16x4 store");
    auto vectorized = prefetched;
    vectorized.vector_store = true;
    count += check_change<Runtime>(vectorized, [](auto& a) { a.group_m_tiles = 1; }, "dense FP8 N traversal");
    const auto plain = Runtime::generate_impl(args);
    auto biased = args;
    biased.kernel_params.collective_epilogue_params.ptr_C = reinterpret_cast<cutlass::bfloat16_t*>(uintptr_t(0x1000));
    const auto bias = Bias::generate_impl(biased);
    if (plain.find("ppu0015_fp8_gemm.cuh") != std::string::npos ||
        plain.find("fp8_bias_epilogue.cuh") != std::string::npos ||
        plain.find("Fp8RowBiasEpilogue") != std::string::npos ||
        bias.find("fp8_bias_epilogue.cuh") == std::string::npos ||
        bias.find("Fp8RowBiasEpilogue<CollectiveEpilogue, true>") == std::string::npos)
        throw std::runtime_error("FP8 channelwise row bias leaked into the dense generator or lost its epilogue");
    ++count;
    count += check_change<Bias>(biased, [](auto& a) {
        a.kernel_params.collective_epilogue_params.ptr_C = reinterpret_cast<cutlass::bfloat16_t*>(uintptr_t(0x2000));
    }, "runtime FP8 row bias address", false);
    using Segmented = Fp8ChannelwiseRuntime<dense_fused::Fp8ChannelwiseSegmented>;
    count += check_change<Segmented>(args, [](auto& a) {
        using namespace dense_fused::segmented_fp8_config;
        const auto& shape = a.kernel_params.problem_shape;
        const auto pitch = cute::get<2>(shape) / kSegmentK * kSegmentStrideBytes;
        auto& stride = a.kernel_params.collective_mainloop_params.stride_A;
        cute::get<0>(stride) = pitch;
        cute::get<2>(stride) = cute::get<0>(shape) * pitch;
    }, "runtime FP8 segmented A stride", false);
    const auto segmented = Segmented::generate_impl(args);
    for (const auto* source : {&plain, &bias}) {
        if (source->find("fp8_gemm_nt_segmented_k.cuh") != std::string::npos ||
            source->find("SegmentedFp8Mainloop") != std::string::npos)
            throw std::runtime_error("FP8 segmented mainloop leaked into a contiguous kernel");
    }
    if (segmented.find("SegmentedFp8Mainloop<CollectiveMainloop>") == std::string::npos ||
        segmented.find("Fp8RowBiasEpilogue") != std::string::npos)
        throw std::runtime_error("FP8 segmented kernel selected the wrong mainloop or epilogue");
    ++count;

    count += check_change<Runtime>(args, [](auto& a) {
        cute::get<2>(a.kernel_params.problem_shape) = 7168;
    }, "FP8 long-K promotion");
    cute::get<2>(args.kernel_params.problem_shape) = 7168;
    // The fourth group of eight warps caps a promoted warp at 128 registers.
    deep_gemm_int8::DenseTile wide_grid{39, 128, 448, 128, 64, 32, 3, {0, 128, 0}};
    auto smaller = wide_grid;
    std::get<2>(smaller) = 384;
    if (!std::getenv("DG_INT8_ADAPTIVE") &&
        (constrain_fp8_promotion_config(wide_grid, 7168, 120, 17472, 39) == wide_grid ||
         constrain_fp8_promotion_config(wide_grid, 7168, 120, 17472) != wide_grid ||
         constrain_fp8_promotion_config(wide_grid, 4096, 120, 17472, 39) != wide_grid ||
         constrain_fp8_promotion_config(smaller, 7168, 120, 14976, 39) != smaller))
        throw std::runtime_error("FP8 dense promotion register budget mismatch");
    deep_gemm_int8::DenseTile shallow{39, 128, 320, 256, 64, 32, 2, {0, 128, 0}};
    if (!std::getenv("DG_INT8_ADAPTIVE") &&
        (constrain_fp8_promotion_config(shallow, 7168, 120, 39 * 320 - 16, 39) != shallow ||
         constrain_fp8_promotion_config(shallow, 7168, 120, 78 * 320, 39) != shallow ||
         constrain_fp8_promotion_config(shallow, 7168, 120, 78 * 320 - 16, 39) == shallow ||
         constrain_fp8_promotion_config(shallow, 7168, 120, 78 * 320 - 16) != shallow ||
         constrain_fp8_promotion_config(shallow, 4096, 120, 78 * 320 - 16, 39) != shallow))
        throw std::runtime_error("FP8 promotion wave guard mismatch");
    if (!prefer_tall_fp8_tile(256, 49152, 7168, 39) ||
        !prefer_tall_fp8_tile(1024, 8192, 8192, 39) ||
        prefer_tall_fp8_tile(1024, 8208, 8192, 39) ||
        prefer_tall_fp8_tile(513, 7168, 6144, 39) ||
        prefer_tall_fp8_tile(256, 2048, 7168, 39) ||
        prefer_tall_fp8_tile(1024, 7168, 6272, 39) ||
        prefer_tall_fp8_tile(1024, 7168, 4096, 39))
        throw std::runtime_error("Dense FP8 tall tile guard mismatch");
    for (int k : {4224, 4352, 4480}) {
        if (!prefer_tall_fp8_tile(141, 7168, k, 39) || !prefer_tall_fp8_tile(511, 7168, k, 39) ||
            prefer_tall_fp8_tile(128, 7168, k, 39) || prefer_tall_fp8_tile(512, 7168, k, 39) ||
            prefer_tall_fp8_tile(193, 2048, k, 39) || prefer_tall_fp8_tile(273, 7168 + 8, k, 39) ||
            prefer_tall_fp8_tile(273, 7168, k, 0) || prefer_tall_fp8_tile(273, 16384, k, 39) ||
            compact_fp8_block_m(141, 7168, k, 39, 256, 128) ||
            compact_fp8_block_m(273, 7168, k, 39, 128, 256) ||
            compact_fp8_block_m(273, 7168, k, 39, 256, 128) != 160)
            throw std::runtime_error("Dense FP8 partial promotion wave guard mismatch");
    }
    if (prefer_tall_fp8_tile(141, 7168, 4608, 39) || prefer_tall_fp8_tile(197, 7168, 4288, 39) ||
        compact_fp8_block_m(273, 7168, 4288, 39, 256, 128))
        throw std::runtime_error("Dense FP8 partial promotion alignment mismatch");
    // Equal waves require fewer M tiles. A rotated grid must shed a wave.
    if (compact_fp8_block_m(320, 12288, 7168, 39, 128, 256) != 160 ||
        compact_fp8_block_m(321, 12288, 7168, 39, 128, 256) != 192 ||
        compact_fp8_block_m(176, 6240, 7168, 39, 256, 128) != 192 ||
        compact_fp8_block_m(176, 6256, 7168, 39, 256, 128) ||
        compact_fp8_block_m(376, 49408, 7168, 39, 128, 256) ||
        compact_fp8_block_m(385, 6144, 7168, 39, 128, 256) ||
        compact_fp8_block_m(288, 12480, 7168, 39, 128, 256) != 96 ||
        compact_fp8_block_m(289, 12480, 7168, 39, 128, 256) != 160 ||
        compact_fp8_block_m(288, 12496, 7168, 39, 128, 256) != 160 ||
        compact_fp8_block_m(288, 12480, 7680, 39, 128, 256) != 160 ||
        compact_fp8_block_m(160, 6144, 4224, 39, 128, 256))
        throw std::runtime_error("Dense FP8 compact tile wave guard mismatch");
    if (!prefer_fp8_three_rows(384, 10000, 8704, 39, 128, 256) ||
        prefer_fp8_three_rows(385, 10000, 8704, 39, 128, 256) ||
        prefer_fp8_three_rows(384, 9984, 8704, 39, 128, 256) ||
        prefer_fp8_three_rows(384, 10000, 9216, 39, 128, 256) ||
        prefer_fp8_three_rows(384, 12288, 7168, 40, 128, 256))
        throw std::runtime_error("Dense FP8 three-row grouping guard mismatch");
    if (!prefer_fp8_unroll(512, 6144, 4608, 39, 96, 256) ||
        prefer_fp8_unroll(512, 6144, 4608, 48, 96, 256) || prefer_fp8_unroll(513, 6144, 4608, 39, 120, 256) ||
        prefer_fp8_unroll(512, 6144, 4096, 39, 96, 256) || prefer_fp8_unroll(512, 6152, 4608, 39, 100, 256))
        throw std::runtime_error("Dense FP8 tile unroll guard mismatch");
    if (prefer_fp8_unroll(128, 19968, 5120, 39, 156, 128) ||
        !prefer_fp8_unroll(128, 19984, 5120, 39, 157, 128) ||
        prefer_fp8_unroll(128, 20224, 5120, 39, 79, 256) ||
        prefer_fp8_unroll(160, 9984, 6144, 39, 156, 128) ||
        !prefer_fp8_unroll(160, 10000, 6144, 39, 158, 128) ||
        prefer_fp8_unroll(160, 10000, 4224, 39, 158, 128))
        throw std::runtime_error("Dense FP8 square tile residency mismatch");
    const auto trim_tall = [](int m, int n) { return trim_tall_fp8_tile(m, n, 39); };
    if (trim_tall(192, 39 * 192) != std::pair{192, 192} || trim_tall(384, 19 * 192) != std::pair{192, 192} ||
        trim_tall(224, 78 * 96) != std::pair{224, 96} || trim_tall(225, 78 * 96) != std::pair{256, 96} ||
        trim_tall(449, 39 * 96) != std::pair{256, 96} || trim_tall(449, 39 * 96 + 16).first ||
        trim_tall(192, 39 * 192 + 16) != std::pair{192, 128} || trim_tall(193, 39 * 192 + 16).first ||
        trim_tall(384, 7168) != std::pair{192, 128} || trim_tall(385, 7168).first ||
        trim_tall(512, 3072).first || trim_tall_fp8_tile(192, 7168, 0).first)
        throw std::runtime_error("Dense FP8 tall tile wave guard mismatch");
    for (int bn : {128, 160}) {
        if (prefer_two_row_fp8_square(384, 39 * bn, 39, 192, bn) ||
            !prefer_two_row_fp8_square(384, 39 * bn + 16, 39, 192, bn) ||
            !prefer_two_row_fp8_square(384, 39 * 192, 39, 192, bn) ||
            prefer_two_row_fp8_square(384, 39 * 192 + 16, 39, 192, bn) != (bn == 128) ||
            !prefer_two_row_fp8_square(384, 78 * bn + 16, 39, 192, bn) ||
            prefer_two_row_fp8_square(192, 7168, 39, 192, bn) ||
            prefer_two_row_fp8_square(385, 7168, 39, 192, bn) ||
            prefer_two_row_fp8_square(384, 7168, 39, 256, bn) ||
            prefer_two_row_fp8_square(384, 7168, 0, 192, bn))
            throw std::runtime_error("Dense FP8 square wave guard mismatch");
    }
    if (!prefer_fp8_two_row_fit(385, 5120, 8192, 39, 256, 128) ||
        !prefer_fp8_two_row_fit(480, 18432, 7168, 39, 128, 256) ||
        prefer_fp8_two_row_fit(384, 5120, 8192, 39, 256, 128) ||
        prefer_fp8_two_row_fit(481, 18432, 7168, 39, 128, 256) ||
        prefer_fp8_two_row_fit(448, 49408, 7168, 39, 128, 256) ||
        prefer_fp8_two_row_fit(448, 6144, 7168, 39, 256, 128) ||
        prefer_fp8_two_row_fit(448, 5120, 4096, 39, 256, 128) ||
        prefer_fp8_two_row_fit(448, 5120, 6272, 39, 256, 128) ||
        prefer_fp8_two_row_fit(448, 5128, 8192, 39, 256, 128) ||
        prefer_fp8_two_row_fit(448, 5120, 8192, 39, 192, 128) ||
        prefer_fp8_two_row_fit(448, 5120, 8192, 0, 256, 128))
        throw std::runtime_error("Dense FP8 two-row fit guard mismatch");
    if (prefer_fp8_three_panels(6143, 7168, 6144, 39) ||
        !prefer_fp8_three_panels(6144, 7168, 6144, 39) ||
        prefer_fp8_three_panels(6144, 7168, 6272, 39) ||
        prefer_fp8_three_panels(6144, 256, 6144, 39) ||
        !prefer_fp8_three_panels(6144, 2112, 7168, 39) ||
        prefer_fp8_three_panels(8192, 4992, 6144, 39) ||
        prefer_fp8_three_panels(8192, 9984, 6144, 39) ||
        prefer_fp8_three_panels(12288, 1152, 5120, 39) ||
        !prefer_fp8_three_panels(12288, 1280, 5120, 39) ||
        prefer_fp8_three_panels(6144, 7168, 6144, 38) ||
        prefer_fp8_three_panels(6144, 7168, 6144, 0))
        throw std::runtime_error("Dense FP8 three-panel wave guard mismatch");
    if (prefer_fp8_streamed_groups(6656, 39) ||
        !prefer_fp8_streamed_groups(7168, 39) ||
        prefer_fp8_streamed_groups(8192, 38) ||
        prefer_fp8_streamed_groups(8192, 48) ||
        prefer_fp8_streamed_groups(8192, 0))
        throw std::runtime_error("Dense FP8 streamed group guard mismatch");
    if (prefer_fp8_compact_three_rows(384, 12288, 7168, 39) ||
        !prefer_fp8_compact_three_rows(385, 12288, 7168, 39) ||
        !prefer_fp8_compact_three_rows(480, 12288, 11264, 39) ||
        prefer_fp8_compact_three_rows(481, 12288, 7168, 39) ||
        prefer_fp8_compact_three_rows(448, 12288, 11776, 39) ||
        prefer_fp8_compact_three_rows(448, 12288, 7296, 39) ||
        prefer_fp8_compact_three_rows(448, 9984, 7168, 39) ||
        prefer_fp8_compact_three_rows(448, 12288, 7168, 38))
        throw std::runtime_error("Dense FP8 four-to-three guard mismatch");
    if (prefer_fp8_s2_prefetch(76 * 832, 1536, 832, 96, 64) ||
        !prefer_fp8_s2_prefetch(76 * 832 - 16, 1536, 832, 96, 64) ||
        !prefer_fp8_s2_prefetch(76 * 624, 1024, 624, 96, 48) ||
        !prefer_fp8_s2_prefetch(114 * 576, 2048, 576, 112, 48) ||
        prefer_fp8_s2_prefetch(76 * 624, 896, 624, 96, 48) ||
        prefer_fp8_s2_prefetch(76 * 624, 2176, 624, 96, 48))
        throw std::runtime_error("Dense FP8 two-stage prefetch guard mismatch");
    if (!prefer_fp8_s3_prefetch(74 * 448, 1024, 39, 112, 448, 32) ||
        !prefer_fp8_s3_prefetch(78 * 416, 2048, 39, 128, 416, 32) ||
        prefer_fp8_s3_prefetch(58 * 448, 1536, 39, 112, 448, 32) ||
        prefer_fp8_s3_prefetch(79 * 448, 1536, 39, 112, 448, 32) ||
        prefer_fp8_s3_prefetch(74 * 192, 1536, 39, 128, 192, 32) ||
        prefer_fp8_s3_prefetch(74 * 448, 2176, 39, 128, 448, 32))
        throw std::runtime_error("Dense FP8 three-stage prefetch guard mismatch");
    if (!prefer_fp8_s2_two_rows(114 * 576 - 16, 1024, 39, 576, 112, 48) ||
        !prefer_fp8_s2_two_rows(116 * 576 + 16, 2048, 39, 576, 112, 48) ||
        prefer_fp8_s2_two_rows(116 * 576, 2048, 39, 576, 112, 48) ||
        prefer_fp8_s2_two_rows(78 * 576 - 16, 1536, 39, 576, 112, 48) ||
        prefer_fp8_s2_two_rows(117 * 576 + 16, 1536, 39, 576, 112, 48) ||
        prefer_fp8_s2_two_rows(114 * 576 - 16, 2176, 39, 576, 112, 48) ||
        prefer_fp8_s2_two_rows(114 * 576 - 16, 1536, 39, 576, 96, 48))
        throw std::runtime_error("Dense FP8 two-stage warp rows guard mismatch");
    if (fp8_has_prefetch_waves(468, 4, 39) ||
        !fp8_has_prefetch_waves(471, 4, 39) ||
        !fp8_has_prefetch_waves(468, 4, 36))
        throw std::runtime_error("Dense FP8 prefetch wave guard mismatch");
    count += check_change<Runtime>(args, [](auto& a) { a.grouped_promotion = true; }, "grouped FP8 promotion");
    count += check_change<Runtime>(args, [](auto& a) { a.group_m_tiles = 16; }, "dense FP8 M grouping");
    if (!prefer_fp8_b_reuse(2048, 8208, 8192) || prefer_fp8_b_reuse(2047, 8208, 8192) ||
        !prefer_fp8_b_reuse(2048, 8192, 8192) || prefer_fp8_b_reuse(2048, 32768, 4096) ||
        prefer_fp8_b_reuse(2048, 32768, 4224) || prefer_fp8_b_reuse(2048, 8209, 8192))
        throw std::runtime_error("Dense FP8 M grouping guard mismatch");
    if (prefer_fp8_panel_prefetch(2047, 7168, 39, 768, 4) ||
        !prefer_fp8_panel_prefetch(2048, 6144, 39, 192, 4) ||
        !prefer_fp8_panel_prefetch(2048, 7168, 39, 192, 4) ||
        !prefer_fp8_panel_prefetch(2048, 13312, 39, 192, 4) ||
        prefer_fp8_panel_prefetch(3328, 13824, 39, 468, 4) ||
        !prefer_fp8_panel_prefetch(3328, 13824, 39, 494, 4) ||
        prefer_fp8_panel_prefetch(6143, 13824, 39, 384, 4) ||
        !prefer_fp8_panel_prefetch(6144, 13824, 39, 384, 4) ||
        !prefer_fp8_panel_prefetch(6144, 32768, 39, 960, 4) ||
        prefer_fp8_panel_prefetch(6144, 13824, 38, 960, 4) ||
        prefer_fp8_panel_prefetch(6144, 13824, 48, 960, 4) ||
        prefer_fp8_panel_prefetch(6144, 7168, 0, 960, 4))
        throw std::runtime_error("Dense FP8 panel prefetch guard mismatch");
    if (!prefer_fp8_single_m_group(513, 24576, 7168, 39, 480, 4) ||
        !prefer_fp8_single_m_group(2047, 8192, 11264, 39, 512, 4) ||
        prefer_fp8_single_m_group(2047, 8192, 12288, 39, 512, 4) ||
        prefer_fp8_single_m_group(512, 32768, 7168, 39, 512, 4) ||
        prefer_fp8_single_m_group(2048, 8192, 7168, 39, 512, 4) ||
        prefer_fp8_single_m_group(1024, 12288, 7168, 39, 384, 4) ||
        prefer_fp8_single_m_group(1024, 16384, 7296, 39, 512, 4) ||
        prefer_fp8_single_m_group(1024, 16383, 7168, 39, 512, 4))
        throw std::runtime_error("Dense FP8 single M group guard mismatch");
    auto grouped = args;
    grouped.group_m_tiles = 16;
    grouped.launch_info.block_n = 256;
    grouped.launch_info.block_k = grouped.launch_info.warp_k = 128;
    grouped.kernel_params.problem_shape = cute::make_tuple(6144, 12288, 7168, 1);
    count += check_change<Runtime>(grouped, [](auto& a) { a.prefetch_next = true; }, "grouped FP8 next tile");
    auto prefetched_g16 = grouped;
    prefetched_g16.prefetch_next = true;
    count += check_change<Runtime>(prefetched_g16, [](auto& a) { a.grouped_promotion = true; }, "prefetched FP8 promotion unroll");
    prefetched_g16.grouped_promotion = true;
    count += check_change<Runtime>(prefetched_g16, [](auto& a) { a.group_m_tiles = 13; }, "prefetched FP8 group width");
    grouped.grouped_promotion = true;
    count += check_change<Runtime>(grouped, [](auto& a) { a.group_m_tiles = 13; }, "dense FP8 scheduler group width");
    grouped.group_m_tiles = 13;
    count += check_change<Runtime>(grouped, [](auto& a) { a.prefetch_next = true; }, "three-panel FP8 next tile");
    grouped.group_m_tiles = 0;
    grouped.launch_info.block_m = 160;
    grouped.launch_info.block_n = 192;
    grouped.kernel_params.problem_shape = cute::make_tuple(448, 33792, 7168, 1);
    count += check_change<Runtime>(grouped, [](auto& a) { a.prefetch_next = true; }, "compact FP8 next tile");
    const auto promoted = Runtime::generate_impl(args);
    if (promoted.find("Fp8ChannelwiseMainloop") == std::string::npos ||
        promoted.find("gemm_comm") != std::string::npos)
        throw std::runtime_error("Dense FP8 promotion must be independent of communication");
    return count;
}

template <bool kIsBatched>
int fp8_cute_free_checks() {
    using Runtime = DenseFP8CuteFreeRuntimeT<kIsBatched>;
    typename Runtime::Args args{};
    auto& info = args.launch_info;
    info.block_m = 128; info.block_n = 128; info.block_k = 64;
    info.warp_m = 32; info.warp_n = 64;
    info.num_stages = 4; info.b_cache_policy = 3;
    info.nonpersistent = true; info.is_aligned_n = true; info.min_occ = 1;
    args.launch_args = {dim3(144), dim3(128), 32768};
    args.kernel_params.M = 32; args.kernel_params.N = 4608; args.kernel_params.K = 5120;
    args.kernel_params.G = kIsBatched ? 8 : 1;

    int count = tile_checks<Runtime>(args);
#define CHECK_FP8_CF(field, value) \
    count += check_change<Runtime>(args, [](auto& a) { a.launch_info.field = value; }, #field)
    CHECK_FP8_CF(b_cache_policy, 1);
    CHECK_FP8_CF(nonpersistent, false);
    CHECK_FP8_CF(is_aligned_n, false);
    CHECK_FP8_CF(min_occ, 4);
#undef CHECK_FP8_CF
    count += check_change<Runtime>(args, [](auto& a) {
        a.launch_info.grid_x = 30; a.launch_info.smem_bytes = 65536;
        a.launch_args = {dim3(30), dim3(256), 65536};
        a.kernel_params.M = 24; a.kernel_params.N = 4609; a.kernel_params.K = 6144; a.kernel_params.G = 16;
        a.kernel_params.stride_d_m = 4609; a.kernel_params.stride_d_g = 4609;
        a.kernel_params.ptr_A = reinterpret_cast<const void*>(uintptr_t(0x1000));
        a.kernel_params.ptr_B = reinterpret_cast<const void*>(uintptr_t(0x2000));
        a.kernel_params.ptr_D = reinterpret_cast<void*>(uintptr_t(0x3002));
    }, "runtime dims, strides, addresses and launch args", false);
    const auto src = Runtime::generate_impl(args);
    count += check_change<Runtime>(args, [](auto& a) { a.kernel_params.K = 4096; },
                                   "FP8 CuteFree promotion threshold", !kIsBatched);
    if (src.find(kIsBatched ? "true, true, false>;" : "true, false, true>;") == std::string::npos)
        throw std::runtime_error("unexpected kIsBatched template instantiation in FP8 CuteFree codegen");
    if (src.find(kIsBatched ? "void ppu0015_batch_fp8_dense_gemm_cute_free(" : "void ppu0015_fp8_dense_gemm_cute_free(") == std::string::npos)
        throw std::runtime_error("FP8 CuteFree kernel name must preserve gemm naming convention");
    ++count;

    // Verify policy host-side boundaries, clamped-stage 1-wave budgeting, tail-safe odd-N fallback,
    // and restricted-SM persistent fallback.
    if (deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(0, 4608, 5120, 39, 39) ||
        deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(32, 4608, 5120, 39, 0) ||
        deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(32, 4608, 192, 39, 39) ||
        deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(256, 4608, 5120, 39, 39) ||
        deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(32, 32768, 1280, 39, 39) ||
        deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(96, 8192, 4096, 39, 39) ||
        deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(97, 4080, 1152, 39, 39) ||
        deep_gemm_fp8_cf::select_fp8_batched_cute_free_config(256, 1024, 4096, 8, 39, 39) ||
        deep_gemm_fp8_cf::select_fp8_batched_cute_free_config(32, 1 << 24, 128, 1 << 16, 39, 39))
        throw std::runtime_error("FP8 CuteFree policy accepted out-of-scope shape");
    if (!deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(97, 4097, 1280, 39, 39) ||
        !deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(97, 4096, 1280, 39, 39, true) ||
        !deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(32, 32769, 1280, 39, 39) ||
        !deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(96, 5120, 2304, 39, 39) ||
        !deep_gemm_fp8_cf::select_fp8_batched_cute_free_config(150, 129, 256, 8, 39, 39) ||
        !deep_gemm_fp8_cf::select_fp8_batched_cute_free_config(193, 257, 4096, 8, 39, 39))
        throw std::runtime_error("FP8 CuteFree tail-safe/in-scope policy rejected valid shape");
    auto narrow = deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(32, 1792, 5120, 39, 39);
    if (!narrow || narrow->block_n != 48 || narrow->block_k != 512 || narrow->num_stages != 5 || !narrow->nonpersistent)
        throw std::runtime_error("FP8 CuteFree narrow-N long-K dispatch mismatch");
    auto single_wave = [](int m, int n, int k, bool safe = false) {
        return deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(m, n, k, 39, 39, safe);
    };
    for (int k : {192, 320}) {
        auto odd = single_wave(16, 39 * 32, k);
        if (std::getenv("DG_INT8_ADAPTIVE") ? bool(odd) :
            (!odd || odd->block_n != 32 || odd->block_k != 64 || odd->num_stages != k / 64 ||
             odd->warp_n != 16 || !odd->nonpersistent || odd->grid_x != 39))
            throw std::runtime_error("FP8 CuteFree short odd BK64 mismatch");
        if (single_wave(17, 2 * 39 * 64, k) || single_wave(16, 6144, k, true) || single_wave(16, 6146, k) ||
            single_wave(16, 39 * 32 - 16, k) || single_wave(16, 39 * 32 * 28 + 16, k) ||
            deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(16, 6144, k, 38, 39))
            throw std::runtime_error("FP8 CuteFree short odd BK64 fallback mismatch");
    }
    if (!std::getenv("DG_INT8_ADAPTIVE") &&
        (single_wave(16, 39 * 32 * 8, 320).value().num_stages != 5 ||
         single_wave(16, 39 * 32 * 8 + 16, 320).value().num_stages != 3 ||
         single_wave(16, 39 * 32 * 28, 320).value().num_stages != 3))
        throw std::runtime_error("FP8 CuteFree BK64 residency mismatch");
    const auto partial = single_wave(33, 39 * 64, 4 * 64 + 16);
    if (!std::getenv("DG_INT8_ADAPTIVE") &&
        (!partial || partial->block_k != 128 || partial->num_stages != 3 ||
         single_wave(97, 3 * 39 * 64, 336).value().smem_bytes != 72 * 1024 ||
         single_wave(97, 3 * 39 * 64 + 16, 336).value().block_k != 64 ||
         single_wave(33, 39 * 64, 240).value().block_k != 64 ||
         single_wave(97, 4 * 39 * 64 + 16, 288) || single_wave(16, 4096, 288, true) ||
         single_wave(33, 39 * 64, 6 * 64 + 16)))
        throw std::runtime_error("FP8 CuteFree partial K tile mismatch");
    if (single_wave(16, 6144, 280) || single_wave(16, 4096, 448))
        throw std::runtime_error("FP8 CuteFree accepted unsupported BK64 tail");
    const auto odd_tall = single_wave(97, 4 * 39 * 64, 576);
    const auto odd_short = single_wave(33, 2 * 39 * 64 + 16, 192);
    if (!std::getenv("DG_INT8_ADAPTIVE") &&
        (!odd_tall || odd_tall->block_m != 128 || odd_tall->block_n != 64 || odd_tall->num_stages != 5 ||
         !odd_short || odd_short->block_m != 48 || odd_short->block_n != 32 || odd_short->num_stages != 3 ||
         single_wave(97, 4 * 39 * 64 + 16, 576) || single_wave(97, 6144, 704)))
        throw std::runtime_error("FP8 CuteFree BK64 panel mismatch");
    constexpr int dense_tail = 39 * 32 * (6 * 8 + 6);
    const auto narrow_tail = single_wave(16, dense_tail, 7168);
    if (!std::getenv("DG_INT8_ADAPTIVE") &&
        (!narrow_tail || narrow_tail->block_n != 32 || narrow_tail->warp_n != 16 ||
         narrow_tail->num_stages != 5 || narrow_tail->grid_x != dense_tail / 32 ||
         single_wave(16, dense_tail - 16, 7168).value().num_stages != 2 ||
         single_wave(16, dense_tail, 8192).value().num_stages != 2))
        throw std::runtime_error("FP8 CuteFree multi-wave tail mismatch");
    const auto seven = single_wave(49, 39 * 7 * 32, 1280);
    if (!std::getenv("DG_INT8_ADAPTIVE") &&
        (!seven || seven->block_n != 32 || seven->num_stages != 3 || seven->smem_bytes != 36 * 1024 ||
         single_wave(49, 39 * 6 * 32, 1280).value().block_n != 64 ||
         single_wave(49, 39 * 7 * 32 + 16, 1280).value().block_n != 64))
        throw std::runtime_error("FP8 CuteFree seven-CTA decode mismatch");
    const auto short_rows = single_wave(32, 39 * 7 * 64, 1536);
    if (std::getenv("DG_INT8_ADAPTIVE") ? bool(short_rows) :
        (!short_rows || short_rows->block_n != 64 || short_rows->warp_n != 32 ||
         short_rows->num_stages != 3 || short_rows->grid_x != 39 * 7 ||
         short_rows->smem_bytes != 36 * 1024))
        throw std::runtime_error("FP8 CuteFree resident BN64 dispatch mismatch");
    const auto wide32 = single_wave(32, 39 * 672, 6144);
    const auto split48 = single_wave(48, 39 * 640 + 16, 6144);
    if (!std::getenv("DG_INT8_ADAPTIVE") &&
        (!wide32 || wide32->block_n != 672 || wide32->num_stages != 2 || wide32->grid_x != 39 ||
         !split48 || split48->block_n != 336 || split48->num_stages != 3 || split48->grid_x != 75))
        throw std::runtime_error("FP8 CuteFree two-panel widening mismatch");
    const auto panel_s4 = single_wave(32, 39 * 480, 1536);
    if (std::getenv("DG_INT8_ADAPTIVE") ? bool(panel_s4) :
        (!panel_s4 || panel_s4->block_n != 480 || panel_s4->block_k != 128 ||
         panel_s4->num_stages != 4 || panel_s4->grid_x != 39 || panel_s4->smem_bytes != 256 * 1024))
        throw std::runtime_error("FP8 CuteFree four-stage panel mismatch");
    if (single_wave(32, 39 * 480 + 16, 1536) || single_wave(32, 39 * 480, 1152) ||
        single_wave(33, 39 * 480 + 16, 1536))
        throw std::runtime_error("FP8 CuteFree four-stage fallback mismatch");
    const auto all_k = single_wave(64, 39 * 64, 2048);
    if (!std::getenv("DG_INT8_ADAPTIVE") &&
        (!all_k || all_k->block_n != 64 || all_k->warp_m != 16 || all_k->block_k != 512 ||
         all_k->num_stages != 4 || all_k->grid_x != 39 || all_k->smem_bytes != 256 * 1024))
        throw std::runtime_error("FP8 CuteFree full K preload mismatch");
    if (single_wave(64, 39 * 48, 2048).value().block_k == 512 ||
        single_wave(64, 39 * 64 + 16, 2048).value().block_k == 512 ||
        single_wave(64, 39 * 64, 2560).value().block_k == 512)
        throw std::runtime_error("FP8 CuteFree full K preload fallback mismatch");
    const auto tall_panel = single_wave(64, 39 * 480, 1536);
    if (!std::getenv("DG_INT8_ADAPTIVE") &&
        (!tall_panel || tall_panel->warp_m != 64 || tall_panel->block_n != 480 || tall_panel->block_k != 128 ||
         tall_panel->num_stages != 3 || tall_panel->grid_x != 39 ||
         single_wave(48, 16384, 1280).value().num_stages != 4))
        throw std::runtime_error("FP8 CuteFree tall warp panel mismatch");
    const auto deep96 = single_wave(65, 39 * 64, 5120);
    if (std::getenv("DG_INT8_ADAPTIVE") ? bool(deep96) :
        (!deep96 || deep96->block_m != 96 || deep96->block_n != 64 || deep96->block_k != 512 ||
         deep96->num_stages != 3 || deep96->grid_x != 39 || deep96->smem_bytes != 240 * 1024))
        throw std::runtime_error("FP8 CuteFree long BM96 mismatch");
    if (single_wave(65, 39 * 48, 5120) || single_wave(97, 39 * 64, 5120) || single_wave(96, 39 * 64, 4608) ||
        single_wave(96, 38 * 64 + 16, 6144))
        throw std::runtime_error("FP8 CuteFree long BM96 fallback mismatch");
    const auto two96 = single_wave(65, 39 * 64 + 16, 1024);
    const auto two128 = single_wave(97, 4096, 1536), tail128 = single_wave(97, 4080, 1280);
    if (!std::getenv("DG_INT8_ADAPTIVE") &&
        (!two96 || two96->block_k != 256 || two96->num_stages != 3 || two96->smem_bytes != 120 * 1024 ||
         !two128 || two128->block_k != 256 || two128->num_stages != 2 || two128->smem_bytes != 96 * 1024 ||
         !tail128 || tail128->block_k != 256 || tail128->grid_x != 64 ||
         single_wave(97, 39 * 64, 1024) || single_wave(97, 39 * 64 + 16, 896)))
        throw std::runtime_error("FP8 CuteFree two-CTA fallback mismatch");
    const auto four128 = single_wave(97, 156 * 64, 1920);
    if (std::getenv("DG_INT8_ADAPTIVE") ? bool(four128) :
        (!four128 || four128->block_m != 128 || four128->block_n != 64 || four128->num_stages != 2 ||
         four128->grid_x != 156 || four128->smem_bytes != 48 * 1024 ||
         single_wave(96, 118 * 64, 1024).value().block_n != 128 ||
         single_wave(97, 156 * 64, 2048) || single_wave(97, 157 * 64, 1280)))
        throw std::runtime_error("FP8 CuteFree four-CTA dispatch mismatch");
    const auto deep_panel = single_wave(97, 80 * 39, 7168);
    if (std::getenv("DG_INT8_ADAPTIVE") ? bool(deep_panel) :
        (!deep_panel || deep_panel->block_n != 96 || deep_panel->block_k != 256 ||
         deep_panel->num_stages != 4 || deep_panel->grid_x != 33 ||
         single_wave(96, 96 * 39, 7168) || single_wave(97, 128 * 39 + 16, 7168)))
        throw std::runtime_error("FP8 CuteFree deep panel mismatch");
    const auto three_ctas = single_wave(16, 3 * 48 * 39, 4096).value();
    if (std::getenv("DG_INT8_ADAPTIVE") ? three_ctas.block_k != 128 :
        (three_ctas.block_n != 48 || three_ctas.block_k != 256 || three_ctas.num_stages != 5 ||
         single_wave(16, 4 * 32 * 39, 4096).value().block_n != 32 ||
         single_wave(16, 3 * 48 * 39 + 16, 4096).value().block_n != 32))
        throw std::runtime_error("FP8 CuteFree three-CTA decode panel mismatch");
    const auto short96 = single_wave(96, 3 * 39 * 64, 768), short128 = single_wave(97, 4096, 1280);
    if (std::getenv("DG_INT8_ADAPTIVE") ? (short96 || short128) :
        (!short96 || short96->block_m != 96 || short96->block_n != 64 || short96->num_stages != 4 ||
         short96->grid_x != 117 || !short96->nonpersistent || !short128 || short128->block_m != 128 ||
         short128->block_n != 64 || short128->num_stages != 3))
        throw std::runtime_error("FP8 CuteFree short-K tile mismatch");
    const auto next96 = single_wave(65, 3 * 39 * 64 + 16, 512), end96 = single_wave(96, 2 * 39 * 128, 3072);
    if (std::getenv("DG_INT8_ADAPTIVE") ? (next96 || end96) :
        (!next96 || next96->block_m != 96 || next96->block_n != 128 || next96->num_stages != 4 ||
         next96->warp_m != 32 || next96->warp_n != 32 || !end96 || end96->grid_x != 78 ||
         end96->smem_bytes != 114688 || !end96->nonpersistent))
        throw std::runtime_error("FP8 CuteFree two-CTA tile mismatch");
    if (single_wave(97, 3 * 39 * 64 + 16, 768) || single_wave(97, 4096, 256) ||
        single_wave(96, 2 * 39 * 128 + 16, 1536) || single_wave(96, 2 * 39 * 128, 384) ||
        single_wave(96, 2 * 39 * 128, 3200) || single_wave(96, 2 * 39 * 128, 768, true).value().block_n != 64 ||
        deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(96, 2 * 39 * 128, 768, 6, 39) ||
        deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(96, 4096, 768, 6, 39))
        throw std::runtime_error("FP8 CuteFree short-K fallback mismatch");
    const auto short_wide = single_wave(16, 39 * 640, 512);
    if (std::getenv("DG_INT8_ADAPTIVE") ? bool(short_wide) :
        (!short_wide || short_wide->block_n != 640 || short_wide->block_k != 128 ||
         short_wide->num_stages != 3 || short_wide->grid_x != 39 || !short_wide->nonpersistent))
        throw std::runtime_error("FP8 CuteFree single-wave short-K dispatch mismatch");
    auto wide_s2 = single_wave(1, 16384, 1024), wide_s3 = single_wave(16, 39 * 640, 1536);
    auto wide_end = single_wave(16, 32768, 2048), wide_two = single_wave(16, 65536, 1280);
    if (std::getenv("DG_INT8_ADAPTIVE") ? (wide_s2 || wide_s3 || wide_end || wide_two) :
        (!wide_s2 || wide_s2->block_n != 432 || wide_s2->block_k != 256 || wide_s2->warp_n != 16 ||
         wide_s2->grid_x != 38 || wide_s2->num_stages != 2 || !wide_s2->nonpersistent ||
         !wide_s3 || wide_s3->block_n != 640 || wide_s3->block_k != 128 || wide_s3->num_stages != 3 ||
         !wide_end || wide_end->block_n != 864 || wide_end->warp_n != 32 || wide_end->grid_x != 38 ||
         !wide_two || wide_two->block_n != 864 || wide_two->warp_n != 32 || wide_two->block_k != 128 ||
         wide_two->num_stages != 2 || wide_two->grid_x != 76 || !wide_two->nonpersistent))
        throw std::runtime_error("FP8 CuteFree wide BM16 tile mismatch");
    if (single_wave(16, 16384, 384) || single_wave(17, 16384, 512) || single_wave(16, 65536, 512) ||
        single_wave(17, 16384, 1024) || single_wave(16, 16384, 896) || single_wave(16, 16384, 1152) ||
        single_wave(16, 16384 + 2, 1280) || single_wave(16, 39 * 992 + 16, 1280) ||
        single_wave(17, 65536, 1280) || single_wave(16, 81920, 1280) ||
        single_wave(16, 16384, 1280, true).value().nonpersistent ||
        deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(16, 16384, 1280, 6, 39).value().nonpersistent)
        throw std::runtime_error("FP8 CuteFree wide BM16 fallback mismatch");
    auto one = single_wave(32, 39 * 32, 4096), wide_m = single_wave(64, 39 * 32, 4096);
    if (!one || one->block_k != 512 || one->num_stages != 5 || one->smem_bytes != 163840 ||
        !wide_m || wide_m->block_k != 512 || wide_m->num_stages != 4 || wide_m->smem_bytes != 196608 ||
        single_wave(16, 39 * 32 + 16, 4096).value().block_k != 256 ||
        single_wave(16, 39 * 48, 6144).value().block_n != 48 ||
        single_wave(32, 39 * 48 + 16, 6144).value().block_n != 64 ||
        single_wave(64, 39 * 64, 7168).value().smem_bytes != 262144 ||
        single_wave(32, 39 * 64 + 16, 6144).value().block_k != 256 ||
        single_wave(16, 39 * 32, 4352).value().block_k != 256 ||
        single_wave(16, 39 * 32, 4096, true).value().block_k != 256)
        throw std::runtime_error("FP8 CuteFree single-wave K depth mismatch");
    if (single_wave(49, 39 * 32 + 16, 5120).value().warp_m != 16 ||
        single_wave(64, 39 * 48, 6144).value().warp_m != 16 ||
        single_wave(64, 39 * 32, 5120).value().warp_m != 16 ||
        single_wave(49, 39 * 32 - 16, 5120).value().warp_m != 16 ||
        single_wave(64, 39 * 32, 4352).value().warp_m != 32 ||
        single_wave(64, 39 * 32, 5120, true).value().warp_m != 32 ||
        single_wave(64, 39 * 48 + 16, 6144).value().warp_m != 32 ||
        single_wave(64, 39 * 48, 4608).value().warp_m != 32 ||
        single_wave(64, 39 * 48, 6144, true).value().warp_m != 32)
        throw std::runtime_error("FP8 CuteFree single-wave warp height mismatch");
    auto five = single_wave(16, 39 * 80, 6144), six = single_wave(1, 39 * 96, 5120);
    if (!five || five->block_n != 80 || five->block_k != 256 || five->num_stages != 6 ||
        !six || six->block_n != 96 || six->block_k != 256 || six->num_stages != 6 ||
        single_wave(16, 39 * 64 + 16, 5120).value().block_n != 32 ||
        single_wave(16, 39 * 96 + 16, 7168).value().block_n != 32 ||
        single_wave(16, 39 * 80, 6144, true).value().block_n != 32)
        throw std::runtime_error("FP8 CuteFree BM16 single-CTA column mismatch");
    const auto panel80 = single_wave(17, 38 * 80 + 16, 6144), tall = single_wave(64, 39 * 80, 7168);
    const auto three_rows = single_wave(48, 39 * 80 + 16, 5120);
    if (!panel80 || !tall || !three_rows ||
        (std::getenv("DG_INT8_ADAPTIVE") ?
            (panel80->block_n == 80 || tall->block_n == 80 || three_rows->block_n == 96) :
            (panel80->block_n != 80 || panel80->grid_x != 39 || panel80->num_stages != 6 || panel80->warp_m != 16 ||
             tall->block_n != 80 || tall->warp_m != 32 || tall->smem_bytes != 221184 ||
             three_rows->block_n != 96 || three_rows->warp_m != 16 || three_rows->num_stages != 6)))
        throw std::runtime_error("FP8 CuteFree long-K N panel mismatch");
    if (single_wave(32, 38 * 80, 6144).value().block_n == 80 ||
        single_wave(32, 39 * 80, 5632).value().block_n == 80 ||
        single_wave(48, 39 * 80, 7168, true).value().block_n == 80 ||
        single_wave(48, 39 * 96, 4096).value().block_n == 96 ||
        single_wave(49, 39 * 96, 6144).value().block_n == 96)
        throw std::runtime_error("FP8 CuteFree long-K N panel fallback mismatch");
    // BM16 keeps the same column coverage with twice as many resident CTAs.
    const int wave = 39 * 5 * 64;
    const auto first_wide = single_wave(1, wave + 16, 2176), last_wide = single_wave(16, 2 * wave, 3072);
    if (!first_wide || !last_wide || (std::getenv("DG_INT8_ADAPTIVE") ?
        (first_wide->block_n != 64 || last_wide->block_n != 64) :
        (first_wide->block_n != 336 || first_wide->warp_n != 16 || first_wide->num_stages != 4 ||
         last_wide->block_n != 640 || last_wide->warp_n != 32 || last_wide->num_stages != 3 ||
         first_wide->grid_x != 38 || last_wide->grid_x != 39)))
        throw std::runtime_error("FP8 CuteFree BM16 two-wave replacement mismatch");
    if (single_wave(16, wave, 2176).value().block_n != 64 ||
        single_wave(16, 2 * wave + 16, 3072).value().block_n != 64 ||
        single_wave(17, 2 * wave, 3072).value().block_n != 64 ||
        single_wave(16, wave + 16, 2048).value().block_n != 64 ||
        single_wave(16, 2 * wave, 3200).value().block_n != 64 ||
        single_wave(16, 2 * wave, 3072, true).value().block_n != 64 ||
        deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(16, 2 * wave, 3072, 6, 39).value().nonpersistent)
        throw std::runtime_error("FP8 CuteFree BM16 two-wave fallback mismatch");
    auto narrow_warp = single_wave(16, 2 * wave, 7168);
    if (!narrow_warp || narrow_warp->block_n != 32 || narrow_warp->warp_n != 16 ||
        narrow_warp->num_stages != 4 || narrow_warp->smem_bytes != 24576 ||
        single_wave(16, wave, 7168).value().block_n != 64 ||
        single_wave(16, 2 * wave, 3968).value().block_n != 64 ||
        single_wave(16, 2 * wave, 7168, true).value().block_n != 64 ||
        single_wave(17, 2 * 39 * 4 * 64, 7168).value().block_n != 64)
        throw std::runtime_error("FP8 CuteFree multi-wave BM16 dispatch mismatch");
    // A promoted 64x32 warp tile spills at the fourth group of eight warps.
    const int wide_limit = 39 * 24 * 32;
    auto bounded = single_wave(64, wide_limit + 16, 7168);
    if (!bounded || bounded->block_n != 128 || bounded->warp_m != 32 ||
        bounded->num_stages != 5 || bounded->smem_bytes != 122880 ||
        single_wave(64, 39 * 20 * 32, 7168).value().block_n != 320 ||
        single_wave(48, 39 * 640, 6144).value().num_stages != 5 ||
        single_wave(64, 39 * 640, 5120).value().block_n != 640 ||
        single_wave(48, wide_limit + 16, 7168).value().block_n != 800 ||
        single_wave(64, wide_limit + 16, 4096).value().num_stages != 3 ||
        single_wave(64, wide_limit + 16, 7168, true).value().num_stages != 3)
        throw std::runtime_error("FP8 CuteFree promoted wide warp budget mismatch");
    // A 32x64 CTA has four residents per CU. Keep full waves and
    // rebalance the first partial wave without changing K accumulation.
    const int capacity_n = 39 * 4 * 64;
    auto full = deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(32, capacity_n, 5120, 39, 39);
    auto tail = deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(32, capacity_n + 16, 5120, 39, 39);
    auto safe = deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(32, capacity_n + 16, 5120, 39, 39, true);
    if (!full || full->block_n != 64 || !tail || tail->grid_x > 39 || tail->block_k != 128 ||
        tail->block_n % tail->warp_n || !safe || safe->block_n != full->block_n)
        throw std::runtime_error("FP8 CuteFree wide-N wave balancing mismatch");
    if (single_wave(17, 4 * capacity_n, 7168).value().warp_m != 32 ||
        single_wave(32, 3 * capacity_n, 7168).value().warp_m != 16 ||
        single_wave(32, 4 * capacity_n, 4096).value().warp_m != 16 ||
        single_wave(32, 4 * capacity_n, 7168, true).value().warp_m != 16)
        throw std::runtime_error("FP8 CuteFree multi-wave BM32 dispatch mismatch");
    constexpr int four_waves = 4 * 39 * 2 * 128;
    auto compact = single_wave(80, four_waves, 5120);
    auto medium = single_wave(81, four_waves, 7168);
    if (!compact || compact->block_m != 80 || compact->warp_n != 64 || compact->num_stages != 4 ||
        !medium || medium->block_m != 96 || medium->warp_n != 32 || medium->num_stages != 4 ||
        single_wave(80, four_waves - 16, 5120) || single_wave(97, four_waves, 5120) ||
        single_wave(80, four_waves, 4608) || single_wave(80, four_waves + 2, 7168) ||
        deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(80, four_waves, 7168, 6, 39) ||
        single_wave(80, four_waves, 7168, true).value().block_n != 64)
        throw std::runtime_error("FP8 CuteFree medium-M wave guard mismatch");
    constexpr int panel = 39 * 320;
    if (single_wave(80, panel, 6144).value().block_n != 320 ||
        single_wave(81, 2 * panel, 7168).value().num_stages != 4 ||
        single_wave(81, 2 * panel + 16, 7168) || single_wave(80, 3 * panel, 7168) ||
        single_wave(97, four_waves, 7168).value().block_n != 256 ||
        single_wave(128, four_waves, 8192).value().num_stages != 5 ||
        single_wave(97, four_waves + 16, 7168) ||
        single_wave(97, four_waves, 7168, true).value().block_n != 64)
        throw std::runtime_error("FP8 CuteFree wide column fill mismatch");
    constexpr int five_waves = 5 * 39 * 256;
    auto split = single_wave(97, five_waves - 128, 7680).value();
    if (split.block_n != 128 || split.num_stages != 4 || split.grid_x != 5 * 39 * 2 - 1 ||
        single_wave(128, five_waves - 112, 7168).value().block_n != 256 ||
        single_wave(128, five_waves - 128, 8192).value().block_n != 256)
        throw std::runtime_error("FP8 CuteFree wide-N half-panel mismatch");
    auto bm64_full = single_wave(49, panel - 240, 6144).value();
    auto bm64_wide = single_wave(64, panel + 16, 7168).value();
    if (std::getenv("DG_INT8_ADAPTIVE") ? (bm64_full.block_n != 128 || bm64_wide.block_n != 128) :
        (bm64_full.block_n != 320 || bm64_full.warp_n != 32 || bm64_full.num_stages != 5 ||
         bm64_full.grid_x != 39 || bm64_wide.block_n != 336 || bm64_wide.warp_n != 48 ||
         bm64_wide.num_stages != 5 || bm64_wide.grid_x > 39 || single_wave(64, 39 * 336, 7168).value().grid_x != 39))
        throw std::runtime_error("FP8 CuteFree BM64 panel dispatch mismatch");
    if (single_wave(49, panel - 256, 6144).value().block_n != 128 ||
        single_wave(64, 39 * 336 + 16, 7168).value().block_n != 128 ||
        single_wave(64, panel, 5632).value().block_n != 128 ||
        single_wave(64, panel, 7168, true).value().block_n != 128)
        throw std::runtime_error("FP8 CuteFree BM64 panel fallback mismatch");
    auto wide80 = single_wave(65, panel + 16, 6144);
    auto wide96 = single_wave(96, 39 * 336, 7168);
    if (std::getenv("DG_INT8_ADAPTIVE") ? (wide80 || wide96) :
        (!wide80 || wide80->block_m != 80 || wide80->block_n != 336 || wide80->warp_m != 80 ||
         wide80->warp_n != 16 || wide80->num_stages != 4 || wide80->grid_x != 38 ||
         !wide96 || wide96->block_m != 96 || wide96->warp_m != 32 || wide96->warp_n != 48 ||
         wide96->block_n != 336 || wide96->num_stages != 4 || wide96->grid_x != 39))
        throw std::runtime_error("FP8 CuteFree medium-M short tail mismatch");
    if (single_wave(80, 39 * 336 + 16, 7168) || single_wave(81, panel + 16, 5632) ||
        single_wave(96, panel + 16, 7168, true).value().block_n != 64)
        throw std::runtime_error("FP8 CuteFree medium-M short tail fallback mismatch");
    auto filled = single_wave(97, panel - 240, 6144);
    auto widened = single_wave(128, panel + 16, 7168);
    if (std::getenv("DG_INT8_ADAPTIVE") ? (filled || widened) :
        (!filled || filled->block_m != 128 || filled->block_n != 320 || filled->block_k != 128 ||
        filled->warp_m != 32 || filled->warp_n != 80 || filled->num_stages != 4 || filled->grid_x != 39 ||
        !widened || widened->block_n != 336 || widened->warp_n != 48 || widened->grid_x > 39 ||
        single_wave(128, 39 * 336, 7168).value().grid_x != 39 ||
        single_wave(128, 2 * panel, 7168).value().grid_x != 78 ||
        single_wave(128, 3 * panel, 8192).value().grid_x != 117))
        throw std::runtime_error("FP8 CuteFree promoted panel dispatch mismatch");
    if (single_wave(128, 4 * panel, 8192).value().block_n != 256 ||
        single_wave(97, panel - 256, 6144) || single_wave(128, 39 * 336 + 16, 7168) ||
        single_wave(128, panel, 5632) || single_wave(128, panel, 6272) ||
        single_wave(128, panel - 2, 7168) || single_wave(128, panel, 7168, true).value().block_n != 64 ||
        deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(128, panel, 7168, 12, 39))
        throw std::runtime_error("FP8 CuteFree promoted panel fallback mismatch");
    for (int m : {1, 17, 33, 49, 65, 81, 97, 128}) {
        const auto c = single_wave(m, 4097, 128).value();
        if (!c.nonpersistent || c.block_m < m || c.grid_x != 1 + 4096 / c.block_n)
            throw std::runtime_error("FP8 CuteFree dense N grid mismatch");
    }
    auto clamped = deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(32, 8192, 512, 39, 39);
    if (!clamped || clamped->block_n != 32 || clamped->num_stages != 4 || !clamped->nonpersistent)
        throw std::runtime_error("FP8 CuteFree try_1wave failed to budget clamped stages");
    auto restricted = deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(32, 4608, 5120, 6, 39);
    auto restricted_wide = deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(32, 32768, 1280, 6, 39);
    auto full_sm = deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(32, 4608, 5120, 39, 39);
    if (!restricted || restricted->nonpersistent || restricted->b_cache_policy != 3 ||
        !restricted_wide || restricted_wide->nonpersistent ||
        !full_sm || !full_sm->nonpersistent || full_sm->b_cache_policy != 3)
        throw std::runtime_error("FP8 CuteFree restricted/full-SM dispatch mismatch");
    return count + 1;
}

int fp8_checks() {
    using Runtime = PPU0015_FP8GemmRuntime;
    auto args = dense_args<Runtime>();
    args.launch_info.num_groups = 1;
    args.launch_info.kernel_strategy = "Default";
    int count = tile_checks<Runtime>(args) + dynamic_checks<Runtime>(args);
#define CHECK_FP8(field, value) \
    count += check_change<Runtime>(args, [](auto& a) { a.launch_info.field = value; }, #field)
    CHECK_FP8(num_groups, 2);
    CHECK_FP8(gemm_type, "MGroupedContiguous");
    CHECK_FP8(kernel_strategy, "OtherStrategy");
    CHECK_FP8(enable_sbo_overlap, true);
#undef CHECK_FP8
    const auto dense = Runtime::generate_impl(args);
    const auto bias = Fp8BiasRuntime<Runtime, false>::generate_impl(args);
    if (dense.find("BiasPipeline") != std::string::npos || dense.find("Fp8RowBiasEpilogue") != std::string::npos ||
        bias.find("BiasPipeline") == std::string::npos || bias.find("Fp8RowBiasEpilogue") == std::string::npos ||
        bias == Fp8BiasRuntime<Runtime, true>::generate_impl(args))
        throw std::runtime_error("FP8 dense and row-bias code generation are not isolated");
    using namespace dense_fused::segmented_blockwise;
    using Segmented = SegmentedRuntime<Runtime>;
    Segmented::Args segmented{args, InputLayout::kSegmented, false};
    if (dense.find("Segmented") != std::string::npos || bias.find("Segmented") != std::string::npos)
        throw std::runtime_error("Unexpected segmented path in dense FP8 code");
    count += check_change<Segmented>(segmented, [](auto& a) { a.layout = InputLayout::kLinear; }, "linear input");
    count += check_change<Segmented>(segmented, [](auto& a) { a.layout = InputLayout::kColumnPipeline; }, "N pipeline");
    count += check_change<Segmented>(segmented, [](auto& a) { a.group_columns = true; }, "column grouping");

    auto slab = args;
    slab.launch_info.block_k = 512;
    const auto scaled = Runtime::generate_impl(slab);
    if (scaled.find("RebindFp8SlabMma") == std::string::npos || scaled.find("gemm_comm") != std::string::npos)
        throw std::runtime_error("Dense FP8 BK512 scale layout must be independent of communication");
    count += check_change<Runtime>(args, [](auto& a) {
        cute::get<1>(a.kernel_params.problem_shape) = 768;
    }, "literal N");
    count += check_change<Runtime>(args, [](auto& a) {
        cute::get<2>(a.kernel_params.problem_shape) = 1024;
    }, "literal K");
    return count;
}

int fp4_checks() {
    using Runtime = PPU0015_FP4GemmRuntime;
    Runtime::Args args{};
    auto& info = args.launch_info;
    info.block_m = 128; info.block_n = 128; info.block_k = 64;
    info.warp_m = 32; info.warp_n = 64; info.num_stages = 4;
    info.num_groups = 1; info.n = 512; info.k = 512; info.n_expand = 1;
    info.gemm_type = "Normal"; info.kernel_name = "test_fp4";
    info.kernel_strategy = "Default";
    args.launch_args.smem_size = 32768;
    int count = tile_checks<Runtime>(args);
#define CHECK_FP4(field, value) \
    count += check_change<Runtime>(args, [](auto& a) { a.launch_info.field = value; }, #field)
    CHECK_FP4(n, 514);
    CHECK_FP4(k, 1024);
    CHECK_FP4(num_groups, 2);
    CHECK_FP4(gemm_type, "MGroupedContiguous");
    CHECK_FP4(kernel_strategy, "OverlapPrologue");
    CHECK_FP4(enable_sbo_overlap, true);
    CHECK_FP4(hasBias, true);
    CHECK_FP4(n_expand, 2);
    CHECK_FP4(epilogue_type, "SiluAndMulPostQuantFp4");
    CHECK_FP4(apply_swiglu_limit, true);
    CHECK_FP4(swizzle_b, true);
#undef CHECK_FP4
    count += check_change<Runtime>(args, [](auto& a) { a.launch_args.smem_size += 1024; }, "smem static_assert");
    count += check_change<Runtime>(args, [](auto& a) {
        a.launch_args.grid_dim = dim3(19, 1, 1);
        a.launch_args.block_dim = dim3(256, 1, 1);
    }, "launch dimensions", false);
    return count;
}

int gemv_checks() {
    using Runtime = PPU0010_DenseGemvRuntime;
    int count = 0;
    for (int m : {1, 2}) {
        Runtime::Args args{};
        args.launch_info = {32, 4, 8, m, 1, "test_gemv", false};
#define CHECK_GEMV(field, value) \
        count += check_change<Runtime>(args, [](auto& a) { a.launch_info.field = value; }, #field)
        CHECK_GEMV(block_x, 64);
        CHECK_GEMV(block_y, 8);
        CHECK_GEMV(k_per_thread, 16);
        CHECK_GEMV(kernel_name, "another_entry");
        CHECK_GEMV(output_fp32, true);
        CHECK_GEMV(staticK, true);
        CHECK_GEMV(pairLoad, true);
        CHECK_GEMV(persistent, true);
        if (m == 2) { CHECK_GEMV(npt, 2); }
#undef CHECK_GEMV
        using Bias = bf16_bias::GemvRuntime<Runtime>;
        const float bias = 0.0f;
        Bias::Args biased{args, &bias, false};
        if (Runtime::generate_impl(args).find("const void* bias") != std::string::npos ||
            Bias::generate_impl(biased).find("blockIndex, bias)") == std::string::npos)
            throw std::runtime_error("Unexpected BF16 GEMV parameter list");
        ++count;
        count += check_change<Bias>(biased, [](auto& a) {
            a.bias = reinterpret_cast<const void*>(uintptr_t(0x1000));
        }, "runtime GEMV bias address", false);
        if (m == 1) {
            count += check_change<Bias>(biased, [](auto& a) {
                a.scalar_bias = true;
            }, "GEMV broadcast bias for N=1");
        }
        count += check_change<Runtime>(args, [m](auto& a) { a.launch_info.m = 3 - m; }, "M1/M2 entry");
        count += check_change<Runtime>(args, [](auto& a) {
            a.kernel_params.N = 514; a.kernel_params.K = 1024;
            a.kernel_params.stride_wn = 2048;
            a.kernel_params.x_ptr = reinterpret_cast<void*>(uintptr_t(0x1000));
            a.kernel_params.w_ptr = reinterpret_cast<void*>(uintptr_t(0x2000));
            a.kernel_params.y_ptr = reinterpret_cast<void*>(uintptr_t(0x3000));
            a.launch_args.grid_dim = dim3(5, 1, 1);
        }, "GEMV runtime dimensions, strides and addresses", false);
        args.launch_info.staticK = true;
        args.kernel_params.K = 64;
        count += check_change<Runtime>(args, [](auto& a) {
            a.kernel_params.K = 96;
        }, "GEMV static K and row stride");
    }
    return count;
}

// The 810E runtimes use generated source as their JIT cache key.
void bf16_notsm_810e_checks() {
    using Element = cutlass::bfloat16_t;
    using Standard = PPU0010_BF16GemmCutlass3RuntimeT<Element>;
    using Custom = BF16GemmTsmRuntime810ET<Element, false>;
    using SplitK = BF16GemmTsmRuntime810ET<float, true>;
    using Direct = BF16GemmDirectRuntime810ET<Element>;

    const auto expect_epilogue = [](const std::string& source, const std::string& type) {
        if (source.find("using CollectiveEpilogue = " + type + ";") == std::string::npos)
            throw std::runtime_error("Expected epilogue: " + type);
    };
    const auto notsm = [](bool packed_m_tail, bool full_m, bool full_n, bool aligned) {
        return fmt::format("BF16GemmNoTsmEpilogue810E<CollectiveEpilogue_withTsm, {}, {}, {}, {}>",
                           packed_m_tail, full_m, full_n, aligned);
    };

    const auto make_args = [](auto* storage) {
        using Runtime = PPU0010_BF16GemmCutlass3RuntimeT<std::remove_pointer_t<decltype(storage)>>;
        typename Runtime::Args args{.kernel_params = {.with_tsm = {}}};
        args.launch_info = {64, 128, 32, 32, 32, 1, 2, "Normal", "Default", "test_notsm_810e", false};
        auto& params = args.kernel_params.with_tsm;
        params.problem_shape = {64, 512, 128, 1};
        params.hw_info.cu_count = get_tensor_cu_count_810e();
        params.collective_epilogue_params.ptr_D = storage;
        params.collective_epilogue_params.stride_D = {512, cute::Int<1>{}, 32768};
        return args;
    };
    alignas(16) Element storage[4];
    auto args = make_args(storage);
    auto& output = args.kernel_params.with_tsm.collective_epilogue_params;
    const auto standard = Standard::generate_impl(args);
    expect_epilogue(standard, notsm(false, true, true, true));
    output.ptr_D = storage + 2;
    if (standard != Standard::generate_impl(args))
        throw std::runtime_error("Aligned output addresses must share a JIT key");
    output.ptr_D = storage + 1;
    expect_epilogue(Standard::generate_impl(args), notsm(false, true, true, false));
    output.ptr_D = storage;
    for (auto* stride : {&cute::get<0>(output.stride_D), &cute::get<2>(output.stride_D)}) {
        ++*stride;
        expect_epilogue(Standard::generate_impl(args), notsm(false, true, true, false));
        --*stride;
    }

    // The custom scheduler normalizes N/K. Only a change in specialization should change its key.
    Custom::Args custom{args};
    const auto custom_source = [&](int m, int n, int k) {
        auto& params = custom.kernel_params.with_tsm;
        params.problem_shape = {m, n, k, 1};
        params.collective_epilogue_params.stride_D = {n, cute::Int<1>{}, int64_t(m) * n};
        custom.launch_args.grid_dim = dim3(ceil_div(n, 128), ceil_div(m, 64));
        return Custom::generate_impl(custom);
    };
    if (custom_source(64, 512, 128) != custom_source(64, 640, 256))
        throw std::runtime_error("Equivalent custom N/K must share a JIT key");
    expect_epilogue(custom_source(127, 520, 128), notsm(false, false, false, true));
    expect_epilogue(custom_source(127, 512, 128), notsm(false, false, true, true));
    const int many_rows = 64 * get_tensor_cu_count_810e() - 1;
    expect_epilogue(custom_source(many_rows, 512, 128), notsm(true, false, true, true));

    alignas(16) float partials[2];
    SplitK::Args split{make_args(partials)};
    // Eight BK32 tiles split three ways give the shortest partition two tiles (K=64).
    split.kernel_params.with_tsm.problem_shape = {64, 512, 256, 3};
    expect_epilogue(SplitK::generate_impl(split), notsm(false, false, true, true));
    cute::get<2>(split.kernel_params.with_tsm.problem_shape) = 288;
    expect_epilogue(SplitK::generate_impl(split), notsm(false, true, true, true));

    expect_epilogue(Direct::generate_impl(args), "CollectiveEpilogue_withTsm");
    args.launch_info.gemm_type = "MGroupedContiguous";
    expect_epilogue(Standard::generate_impl(args), "CollectiveEpilogue_withTsm");
    args.launch_info.gemm_type = "Normal";
    args.launch_info.with_c = true;
    args.kernel_params = {.no_tsm = {}};
    args.kernel_params.no_tsm.problem_shape = {64, 512, 128, 1};
    expect_epilogue(Standard::generate_impl(args),
                    "GroupedBf16AddCEpilogueNoTsm<CollectiveEpilogue_noTsm, GroupedCStage, SHAPE_N>");
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    using deep_gemm::Bf16GemmVariant;
    m.def("bf16_cute_free", [] { return bf16_checks<cutlass::bfloat16_t>() + bf16_checks<float>(); });
    m.def("bf16_cute_free_with_c", [] {
        return bf16_checks<cutlass::bfloat16_t, Bf16GemmVariant::kWithC>() +
               bf16_checks<float, Bf16GemmVariant::kWithC>();
    });
    m.def("bf16_cute_free_bias", [] {
        return bf16_checks<cutlass::bfloat16_t, Bf16GemmVariant::kRowBias>() +
               bf16_checks<float, Bf16GemmVariant::kRowBias>() +
               bf16_checks<float, Bf16GemmVariant::kSplitKPartial>();
    });
    m.def("bf16_with_c_null_source", [](bool fp32) {
        const torch::Tensor empty;
        if (fp32)
            deep_gemm::bf16_gemm_impl<float, Bf16GemmVariant::kWithC>(empty, empty, empty, 64, 64, 64);
        else
            deep_gemm::bf16_gemm_impl<cutlass::bfloat16_t, Bf16GemmVariant::kWithC>(empty, empty, empty, 64, 64, 64);
    });
    m.def("swiglu", swiglu_checks);
    m.def("dual_b", [] { return dual_b_checks<cutlass::bfloat16_t>() + dual_b_checks<float>() + dual_b_lut_checks(); });
    m.def("dual_b_sources", [] {
        std::vector<std::string> sources;
        dual_b_lut_checks(&sources);
        return sources;
    });
    m.def("int8_and_fp8_channel", int8_checks);
    m.def("fp8_cute_free", [] { return fp8_cute_free_checks<false>() + fp8_cute_free_checks<true>(); });
    m.def("fp8_block", fp8_checks);
    m.def("fp4", fp4_checks);
    m.def("gemv", gemv_checks);
    m.def("bf16_notsm_810e", bf16_notsm_810e_checks);
}
'''


class CompileKeyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("requires a PPU-enabled PyTorch environment")
        root = Path(__file__).resolve().parents[1]
        sdk = Path(os.environ.get('PPU_SDK') or os.environ.get('PPU_HOME') or '/usr/local/PPU_SDK')
        if not (sdk / 'bin/hgcc').is_file() and shutil.which('hgcc'):
            sdk = Path(shutil.which('hgcc')).resolve().parents[1]
        if not (sdk / 'bin/hgcc').is_file():
            raise unittest.SkipTest("requires the native PPU SDK")
        actlize = root / 'third-party/actlize_v1.0.0'
        includes = [sdk / 'targets/x86_64-linux/include', sdk / 'targets/aarch64-linux/include',
                    sdk / 'include', sdk / 'include/cccl', root / 'csrc', root / 'deep_gemm/include',
                    actlize, actlize / 'include', actlize / 'tools', root / 'third-party/fmt/include']
        cls.sdk = sdk
        cls.device_includes = [root / 'deep_gemm/include', actlize / 'include', actlize / 'tools/util/include']
        library_dirs = [sdk / part for part in ('lib', 'lib64', 'lib64/stubs')]
        cls.native = load_inline(
            name='deep_gemm_compile_key_tests',
            cpp_sources=CPP_SOURCE,
            extra_include_paths=[str(path) for path in includes if path.is_dir()],
            extra_cflags=['-O0', '-std=c++17', '-DUSE_HGGC'],
            extra_ldflags=[f'-L{path}' for path in library_dirs if path.is_dir()]
                          + ['-lhggc', '-lhggcrt1', '-lhgrtc', '-lacblasLt', '-lc10_cuda', '-ltorch_cuda'],
            with_cuda=False)

    def test_bf16_cute_free_both_output_types(self):
        self.assertGreater(self.native.bf16_cute_free(), 0)

    def test_bf16_cute_free_with_c_both_output_types(self):
        self.assertGreater(self.native.bf16_cute_free_with_c(), 0)

    def test_bf16_row_bias_and_split_k_partials(self):
        self.assertGreater(self.native.bf16_cute_free_bias(), 0)

    def test_bf16_with_c_rejects_null_source(self):
        for fp32 in (False, True):
            with self.subTest(fp32=fp32), self.assertRaisesRegex(RuntimeError, 'non-null C pointer'):
                self.native.bf16_with_c_null_source(fp32)

    def test_bf16_rejects_nonpositive_configs(self):
        import deep_gemm
        from deep_gemm.utils import SMEM_CONFIG_UNUSED
        if torch.cuda.get_device_capability() != (8, 9):
            self.skipTest('explicit dense config validation requires PPU1.5')
        a = torch.zeros((16, 64), device='cuda', dtype=torch.bfloat16)
        b = torch.zeros_like(a)
        config = [deep_gemm.get_num_sms(), 64, 64, 64, 64, 64, 4]
        for dtype in (torch.bfloat16, torch.float32):
            d = torch.full((16, 16), 7., device='cuda', dtype=dtype)
            independent_c = torch.full_like(d, 3.)
            for mode, c in (('none', None), ('separate', independent_c), ('alias', d)):
                for field in range(len(config)):
                    for value in (0, -1):
                        invalid = config.copy()
                        invalid[field] = value
                        with self.subTest(dtype=dtype, mode=mode, field=field, value=value):
                            version = d._version
                            with self.assertRaisesRegex(RuntimeError, 'explicit configs must be positive'):
                                deep_gemm.bf16_gemm_nt(a, b, d, c=c,
                                    configs=tuple(invalid) + (SMEM_CONFIG_UNUSED,))
                            self.assertEqual(d._version, version)
                            self.assertTrue(torch.equal(d, torch.full_like(d, 7.)))
                            self.assertTrue(torch.equal(independent_c, torch.full_like(independent_c, 3.)))

    def test_swiglu_codegen_keys(self):
        self.assertGreater(self.native.swiglu(), 0)

    def test_dual_b_lut_and_codegen_keys(self):
        self.assertGreater(self.native.dual_b(), 0)

    def test_dual_b_template_coexistence(self):
        if torch.cuda.get_device_capability() != (8, 9):
            self.skipTest('dual-B device kernels require PPU1.5')
        sources = self.native.dual_b_sources()
        self.assertEqual(len(sources), 24)
        units = []
        for index, source in enumerate(sources):
            source = source.replace('namespace deep_gemm {', f'namespace deep_gemm {{ namespace config_{index} {{')
            source = source.replace('} // namespace deep_gemm', '}} // namespace deep_gemm')
            source = source.replace('deep_gemm::Kernel', f'deep_gemm::config_{index}::Kernel')
            units.append(source)
        units.append(r'''
using Tag = std::integral_constant<deep_gemm::GemmType, deep_gemm::GemmType::Normal>;
using DefaultKernel = deep_gemm::BF16xFp32GemmCuteFreeKernel<128, 128, 64, 32, 64, 64, 4, true, true, Tag>;
using ExplicitDefault = deep_gemm::BF16xFp32GemmCuteFreeKernel<128, 128, 64, 32, 64, 64, 4, true, true, Tag,
    cutlass::bfloat16_t, deep_gemm::dual_b::KernelPolicy<>>;
static_assert(std::is_same_v<DefaultKernel, ExplicitDefault>);
static_assert(DefaultKernel::SharedStorageSize == 196608);
static_assert(!std::is_same_v<deep_gemm::config_0::Kernel, deep_gemm::config_1::Kernel>);
static_assert(!std::is_same_v<deep_gemm::config_0::Kernel, deep_gemm::config_11::Kernel>);
''')
        with tempfile.TemporaryDirectory(prefix='dual_b_templates_') as directory:
            source = Path(directory) / 'coexist.cu'
            source.write_text('\n'.join(units))
            command = [str(self.sdk / 'bin/hgcc'), '-std=c++17', '-O3', '-arch=ppu_15', '-dopt', '3',
                       '-ftemplate-depth=8192', '--expt-relaxed-constexpr', '--expt-extended-lambda',
                       '-x', 'hg', '-hgbin', str(source), '-o', str(Path(directory) / 'coexist.hgbin')]
            command.extend(f'-I{path}' for path in self.device_includes)
            result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertEqual(result.returncode, 0, result.stdout)

    def test_int8_and_fp8_channel(self):
        self.assertGreater(self.native.int8_and_fp8_channel(), 0)

    def test_fp8_cute_free_dense_and_batched(self):
        self.assertGreater(self.native.fp8_cute_free(), 0)

    def test_fp8_block(self):
        self.assertGreater(self.native.fp8_block(), 0)

    def test_fp4(self):
        self.assertGreater(self.native.fp4(), 0)

    def test_gemv_both_m_and_output_types(self):
        self.assertGreater(self.native.gemv(), 0)

    def test_bf16_notsm_810e_specializations(self):
        if 'ZW810E' not in torch.cuda.get_device_name():
            self.skipTest('requires an 810E device')
        self.native.bf16_notsm_810e()


if __name__ == '__main__':
    unittest.main()
