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
#include "jit_kernels/impls/bf16_gemm.hpp"
#include "jit_kernels/impls/bf16xfp32_gemm.hpp"
#include "jit_kernels/impls/fp4_gemm.hpp"
#include "jit_kernels/impls/fp8_gemm.hpp"
#include "jit_kernels/impls/fp8_dense_cute_free_runtime.hpp"
#include "jit_kernels/impls/v41f_qkv_lora.hpp"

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

template <typename Output, bool WithC = false>
int bf16_checks() {
    using Runtime = DenseBF16GemmCuteFreeRuntimeT<Output, WithC>;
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
    }, "prefetch_c_in_prologue", WithC);
    for (bool prefetch : {false, true}) {
        args.launch_info.prefetch_c_in_prologue = prefetch;
        const std::string output = std::is_same_v<Output, float> ? "float" : "cutlass::bfloat16_t";
        const std::string tail = "GemmTypeTag, " + output + ", 1, false" +
            (WithC ? (prefetch ? ", true, true" : ", true") : "") + ">;";
        if (Runtime::generate_impl(args).find(tail) == std::string::npos)
            throw std::runtime_error("Unexpected dense BF16 output/with-C/prefetch template arguments");
        ++count;
    }
    return count;
}

template <typename Output>
int dual_b_checks() {
    using Runtime = DenseBf16xFp32GemmCuteFreeRuntimeT<Output>;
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
            using Runtime = DenseBf16xFp32GemmCuteFreeRuntimeT<decltype(output)>;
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

template <bool kIsBatched>
int check_dense_int8_runtime() {
    using Runtime = DenseINT8GemmCutlass3RuntimeT<kIsBatched>;
    auto args = dense_args<Runtime>();
    args.type_info = kIsBatched ? "cutlass::float_e4m3_t" : "int8_t";
    args.launch_info.warp_k = 64;
    if constexpr (kIsBatched) {
        args.launch_info.gemm_type = "Batched";
        args.kernel_params.problem_shape = cute::make_tuple(512, 1024, 4096, 8);
        args.kernel_params.scheduler.num_groups = 8;
    }
    int count = tile_checks<Runtime>(args) + dynamic_checks<Runtime>(args);
    count += check_change<Runtime>(args, [](auto& a) {
        a.type_info = kIsBatched ? "int8_t" : "cutlass::float_e4m3_t";
    }, "element type");
    count += check_change<Runtime>(args, [](auto& a) { a.launch_info.warp_k = 32; }, "warp_k");
    count += check_change<Runtime>(args, [](auto& a) { a.launch_info.dense_s2_opt = true; }, "dense_s2_opt");
    count += check_change<Runtime>(args, [](auto& a) { a.launch_info.overlap_prologue = true; }, "overlap_prologue");
    count += check_change<Runtime>(args, [](auto& a) { a.launch_info.scalar_epilogue = true; }, "scalar_epilogue");
    auto overlap_args = args;
    overlap_args.launch_info.overlap_prologue = true;
    count += check_change<Runtime>(overlap_args, [](auto& a) { a.launch_info.stream_k = true; }, "stream_k");
    count += check_change<Runtime>(args, [](auto& a) {
        cute::get<1>(a.kernel_params.problem_shape) = kIsBatched ? 1032 : 514;
    }, "N alignment");
    count += check_change<Runtime>(args, [](auto& a) {
        cute::get<1>(a.kernel_params.problem_shape) = kIsBatched ? 1280 : 768;
        cute::get<2>(a.kernel_params.problem_shape) = kIsBatched ? 2048 : 1024;
        if constexpr (kIsBatched) {
            cute::get<3>(a.kernel_params.problem_shape) = 16;
            a.kernel_params.scheduler.num_groups = 16;
        }
    }, "aligned N, runtime K and num_groups", false);
    const auto src = Runtime::generate_impl(overlap_args);
    auto scalar_args = overlap_args;
    scalar_args.launch_info.scalar_epilogue = true;
    const auto scalar_src = Runtime::generate_impl(scalar_args);
    const std::string expected_sched = kIsBatched
        ? "DenseGemmScheduler<BLOCK_M, BLOCK_N, 2, 0, true>"
        : "DenseGemmScheduler<BLOCK_M, BLOCK_N, 2, 0, false>";
    if (src.find(expected_sched) == std::string::npos ||
        src.find("static_assert(sizeof(GemmKernel::Params) ==") == std::string::npos ||
        src.find("Bf16ScalarEpilogueNoTsm") != std::string::npos ||
        scalar_src.find("Bf16ScalarEpilogueNoTsm") == std::string::npos)
        throw std::runtime_error("Unexpected DenseINT8GemmCutlass3RuntimeT generated source");
    return count + 1;
}

int int8_checks() {
    static_assert(sizeof(DenseGemmTileSchedulerArguments) == 24,
                  "DenseGemmTileSchedulerArguments ABI size mismatch");
    int count = check_dense_int8_runtime<false>() + check_dense_int8_runtime<true>();

    // StreamKFixupRuntime
    {
        using Runtime = StreamKFixupRuntime;
        Runtime::Args args{};
        args.block_m = 256; args.block_n = 256; args.is_batched = false; args.grid_stride = false;
        args.m = 512; args.n = 5120; args.num_groups = 1; args.num_ctas = 39; args.split_k = 8;
        args.stride_d_m = 5120; args.stride_sa_m = 1; args.stride_sb_n = 1;
        count += check_change<Runtime>(args, [](auto& a) { a.block_m = 192; }, "fixup block_m");
        count += check_change<Runtime>(args, [](auto& a) { a.block_n = 192; }, "fixup block_n");
        count += check_change<Runtime>(args, [](auto& a) { a.is_batched = true; }, "fixup is_batched");
        count += check_change<Runtime>(args, [](auto& a) { a.grid_stride = true; }, "fixup grid_stride");
        count += check_change<Runtime>(args, [](auto& a) {
            a.launch_args.grid_dim = dim3(64, 1, 1);
            a.partials = reinterpret_cast<const float*>(uintptr_t(0x1000));
            a.scale_a = reinterpret_cast<const float*>(uintptr_t(0x2000));
            a.scale_b = reinterpret_cast<const float*>(uintptr_t(0x3000));
            a.out_d = reinterpret_cast<cutlass::bfloat16_t*>(uintptr_t(0x4000));
            a.m = 1024; a.n = 5128; a.num_groups = 8; a.num_ctas = 33; a.split_k = 4;
            a.stride_d_m = 5128; a.stride_d_b = 1024 * 5128;
            a.stride_sa_m = 8; a.stride_sa_b = 1;
            a.stride_sb_n = 1; a.stride_sb_b = 5128;
        }, "fixup runtime dims, split_k, pointers and strides", false);
        const auto fix_src = Runtime::generate_impl(args);
        auto gs_args = args;
        gs_args.grid_stride = true;
        const auto gs_src = Runtime::generate_impl(gs_args);
        if (fix_src.find("void fp8_dense_streamk_fixup(") == std::string::npos ||
            fix_src.find("streamk_fixup_device<256, 256, false, false, 2u>") == std::string::npos ||
            gs_src.find("streamk_fixup_device<256, 256, false, true, 2u>") == std::string::npos)
            throw std::runtime_error("Unexpected StreamKFixupRuntime generated source");
        ++count;
    }

    // 4. FP8-only M>=192 LUT isolation & tail_splitk_factor invariants
    for (const auto& [key, tile] : deep_gemm_int8_lut::get_fp8_dense_ext_lut_1v5()) {
        (void)tile;
        if (std::get<0>(key) < 192)
            throw std::runtime_error("FP8 extended LUT must not include M <= 128");
        ++count;
    }
    if (deep_gemm_int8_lut::get_best_fp8_dense_ext_from_lut(128, 4608, 5120).has_value() ||
        deep_gemm_int8_lut::get_best_fp8_dense_ext_from_lut(64, 5120, 8192).has_value() ||
        deep_gemm_int8_lut::get_best_fp8_dense_ext_from_lut(177, 5120, 8192).has_value() ||
        deep_gemm_int8_lut::get_best_fp8_dense_ext_from_lut(191, 5120, 8192).has_value())
        throw std::runtime_error("FP8 extended LUT must reject M < 192");
    if (deep_gemm::is_ppu1v5_device() &&
        !deep_gemm_int8_lut::get_best_fp8_dense_ext_from_lut(192, 5120, 8192).has_value())
        throw std::runtime_error("FP8 extended LUT must match M == 192 entry");
    if (tail_splitk_factor(0u, 39u, 64u, 4u) != 1u ||
        tail_splitk_factor(39u, 39u, 64u, 4u) != 1u ||
        tail_splitk_factor(1u, 39u, 64u, 4u) != 8u ||
        tail_splitk_factor(5u, 39u, 64u, 4u) != 7u ||
        tail_splitk_factor(17u, 39u, 128u, 4u) != 2u ||
        tail_splitk_factor(20u, 39u, 64u, 4u) != 1u ||
        tail_splitk_factor(1u, 39u, 6u, 4u) != 1u)
        throw std::runtime_error("tail_splitk_factor invariant failed");
    count += 7;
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
        a.kernel_params.M = 24; a.kernel_params.N = 4609; a.kernel_params.K = 2304; a.kernel_params.G = 16;
        a.kernel_params.stride_d_m = 4609; a.kernel_params.stride_d_g = 4609;
        a.kernel_params.ptr_A = reinterpret_cast<const void*>(uintptr_t(0x1000));
        a.kernel_params.ptr_B = reinterpret_cast<const void*>(uintptr_t(0x2000));
        a.kernel_params.ptr_D = reinterpret_cast<void*>(uintptr_t(0x3002));
    }, "runtime dims, strides, addresses and launch args", false);
    const auto src = Runtime::generate_impl(args);
    if (src.find(kIsBatched ? "true, true>;" : "true, false>;") == std::string::npos)
        throw std::runtime_error("unexpected kIsBatched template instantiation in FP8 CuteFree codegen");
    if (src.find(kIsBatched ? "void batch_fp8_dense_gemm_cute_free(" : "void fp8_dense_gemm_cute_free(") == std::string::npos)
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
        deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(97, 4096, 1280, 39, 39) ||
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
    if (!narrow || narrow->block_n != 32 || narrow->block_k != 256 || narrow->num_stages != 5 || !narrow->nonpersistent)
        throw std::runtime_error("FP8 CuteFree narrow-N long-K dispatch mismatch");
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
    using Runtime = FP8GemmRuntime;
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
    count += check_change<Runtime>(args, [](auto& a) {
        cute::get<1>(a.kernel_params.problem_shape) = 768;
    }, "literal N");
    count += check_change<Runtime>(args, [](auto& a) {
        cute::get<2>(a.kernel_params.problem_shape) = 1024;
    }, "literal K");
    return count;
}

int fp4_checks() {
    using Runtime = FP4GemmRuntime;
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
    using Runtime = DenseGemvRuntime;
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
    using Standard = BF16GemmCutlass3RuntimeT<Element>;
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
        using Runtime = BF16GemmCutlass3RuntimeT<std::remove_pointer_t<decltype(storage)>>;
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
    expect_epilogue(Standard::generate_impl(args), "Bf16AddCEpilogueNoTsm<CollectiveEpilogue_noTsm>");
}

template <bool Cooperative>
int check_v41f_policy_runtime(const deep_gemm::experimental::V41fProjectionPlan& plan,
                              int n, int k, bool use_fp32_rows) {
    using Runtime = deep_gemm::experimental::V41fProjectionRuntime<Cooperative>;
    const auto& tile = plan.tile;
    const int threads = (tile.m / tile.warp_m) * (tile.n / tile.warp_n) * 32;
    auto make_args = [&](int m) {
        deep_gemm::experimental::V41fProjectionArgs proj{};
        proj.m = m;
        deep_gemm::experimental::V41fQkvRowsArgs rows{};
        rows.m = m;
        return typename Runtime::Args{
            {dim3(plan.num_sms), dim3(threads), plan.smem},
            proj, rows, plan, n, k, use_fp32_rows};
    };

    const auto a_m1 = make_args(1);
    const auto a_bm = make_args(tile.m);
    const auto a_bm1 = make_args(tile.m + 1);
    const auto a_bm2 = make_args(tile.m + 2);
    const auto a_m0 = make_args(0);

    const auto k_m1 = Runtime::compile_key(a_m1);
    const auto k_bm = Runtime::compile_key(a_bm);
    const auto k_bm1 = Runtime::compile_key(a_bm1);
    const auto k_bm2 = Runtime::compile_key(a_bm2);
    const auto k_m0 = Runtime::compile_key(a_m0);

    const auto s_m1 = Runtime::generate_impl(a_m1);
    const auto s_bm = Runtime::generate_impl(a_bm);
    const auto s_bm1 = Runtime::generate_impl(a_bm1);
    const auto s_bm2 = Runtime::generate_impl(a_bm2);
    const auto s_m0 = Runtime::generate_impl(a_m0);

    if (std::get<13>(k_bm) != 3 || std::get<13>(k_bm1) != 1 || std::get<13>(k_m0) != 1)
        throw std::runtime_error("v41f b_cache_policy tuple entry mismatch");
    if (k_bm == k_bm1 || s_bm == s_bm1)
        throw std::runtime_error("v41f M=bm and M=bm+1 must produce distinct keys and sources");
    if (k_m1 != k_bm || s_m1 != s_bm)
        throw std::runtime_error("v41f changes within policy 3 must preserve key and source");
    if (k_bm1 != k_bm2 || s_bm1 != s_bm2 || k_bm1 != k_m0 || s_bm1 != s_m0)
        throw std::runtime_error("v41f changes within policy 1 must preserve key and source");
    if (s_bm.find(", 3>;") == std::string::npos || s_bm1.find(", 1>;") == std::string::npos)
        throw std::runtime_error("v41f generated V41fProjection policy template argument missing");
    return 5;
}

int v41f_qkv_lora_checks() {
    using namespace deep_gemm::experimental;
    constexpr int kWAWidth = kV41QRank + kV41KVRank;
    int count = 0;

    // Exercise standalone and cooperative runtimes on fixed plans across M=0, 1, bm, bm+1, bm+2.
    const auto fixed_standalone = select_v41f_qkv_plan(32, 32768, 39, true, true);
    count += check_v41f_policy_runtime<false>(fixed_standalone.projection, kWAWidth, kV41Hidden, false);
    count += check_v41f_policy_runtime<false>(fixed_standalone.q_b, 32768, kV41QRank, false);
    const auto fixed_coop = select_v41f_qkv_plan(256, 32768, 39, true, true);
    count += check_v41f_policy_runtime<true>(fixed_coop.projection, kWAWidth, kV41Hidden, true);

    // Verify independent w_a and w_b plan selection across single-M and split-M regimes.
    auto policy_of = [](const V41fProjectionPlan& plan, int m, int n, int k, bool coop) {
        const auto& tile = plan.tile;
        const int threads = (tile.m / tile.warp_m) * (tile.n / tile.warp_n) * 32;
        V41fProjectionArgs proj{};
        proj.m = m;
        V41fQkvRowsArgs rows{};
        rows.m = m;
        if (coop) {
            using R = V41fProjectionRuntime<true>;
            typename R::Args a{{dim3(plan.num_sms), dim3(threads), plan.smem}, proj, rows, plan, n, k, m > 128};
            return std::get<13>(R::compile_key(a));
        }
        using R = V41fProjectionRuntime<false>;
        typename R::Args a{{dim3(plan.num_sms), dim3(threads), plan.smem}, proj, rows, plan, n, k, false};
        return std::get<13>(R::compile_key(a));
    };

    const auto p32 = select_v41f_qkv_plan(32, 32768, 39, true, true);
    const auto p64 = select_v41f_qkv_plan(64, 32768, 39, true, true);
    const auto p256_39 = select_v41f_qkv_plan(256, 32768, 39, true, true);
    const auto p256_38 = select_v41f_qkv_plan(256, 32768, 38, true, true);
    if (policy_of(p32.projection, 32, kWAWidth, kV41Hidden, p32.cooperative_rows) != 3 ||
        policy_of(p32.q_b, 32, 32768, kV41QRank, false) != 3)
        throw std::runtime_error("v41f M=32 expected policy 3/3 for w_a/w_b");
    if (policy_of(p64.projection, 64, kWAWidth, kV41Hidden, p64.cooperative_rows) != 1 ||
        policy_of(p64.q_b, 64, 32768, kV41QRank, false) != 3)
        throw std::runtime_error("v41f M=64 expected policy 1/3 for w_a/w_b");
    if (!p256_39.cooperative_rows ||
        policy_of(p256_39.projection, 256, kWAWidth, kV41Hidden, p256_39.cooperative_rows) != 1 ||
        policy_of(p256_39.q_b, 256, 32768, kV41QRank, false) != 1)
        throw std::runtime_error("v41f M=256 (39 CU) expected cooperative policy 1/1");
    if (p256_38.cooperative_rows ||
        policy_of(p256_38.projection, 256, kWAWidth, kV41Hidden, p256_38.cooperative_rows) != 1 ||
        policy_of(p256_38.q_b, 256, 32768, kV41QRank, false) != 3)
        throw std::runtime_error("v41f M=256 (38 CU) expected standalone policy 1/3");
    return count + 4;
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bf16_cute_free", [] { return bf16_checks<cutlass::bfloat16_t>() + bf16_checks<float>(); });
    m.def("bf16_cute_free_with_c", [] {
        return bf16_checks<cutlass::bfloat16_t, true>() + bf16_checks<float, true>();
    });
    m.def("bf16_with_c_null_source", [](bool fp32) {
        const torch::Tensor empty;
        if (fp32)
            deep_gemm::bf16_gemm_impl<float, true>(empty, empty, empty, 64, 64, 64);
        else
            deep_gemm::bf16_gemm_impl<cutlass::bfloat16_t, true>(empty, empty, empty, 64, 64, 64);
    });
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
    m.def("v41f_qkv_lora", v41f_qkv_lora_checks);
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

    def test_v41f_qkv_lora(self):
        self.assertGreater(self.native.v41f_qkv_lora(), 0)


if __name__ == '__main__':
    unittest.main()
