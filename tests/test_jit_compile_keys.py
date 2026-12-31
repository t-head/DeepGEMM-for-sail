"""Native PPU host-codegen regression; requires the source checkout and PPU SDK.

Run on an idle PPU: python tests/test_jit_compile_keys.py -v
Host checks exercise codegen and keys. The coexistence check compiles generated
GEMMs in one translation unit without launching them.
"""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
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
#include <string>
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
    using Bias = Fp8ChannelwiseRuntime<Fp8ChannelwiseBias>;
    args.type_info = "cutlass::float_e4m3_t";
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

    const bool promote = get_env<std::string>("DG_FP8_CHANNELWISE_PROMOTION") == "1";
    count += check_change<Runtime>(args, [](auto& a) {
        cute::get<2>(a.kernel_params.problem_shape) = 7168;
    }, "FP8 long-K promotion", promote);
    cute::get<2>(args.kernel_params.problem_shape) = 7168;
    const auto long_k = Runtime::generate_impl(args);
    if ((long_k.find("Fp8ChannelwiseMainloop") != std::string::npos) != promote ||
        long_k.find("gemm_comm") != std::string::npos)
        throw std::runtime_error("Unexpected long-K FP8 mainloop or communication code");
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
        a.kernel_params.M = 24; a.kernel_params.N = 4609; a.kernel_params.G = 16;
        a.kernel_params.stride_d_m = 4609; a.kernel_params.stride_d_g = 4609;
        a.kernel_params.ptr_A = reinterpret_cast<const void*>(uintptr_t(0x1000));
        a.kernel_params.ptr_B = reinterpret_cast<const void*>(uintptr_t(0x2000));
        a.kernel_params.ptr_D = reinterpret_cast<void*>(uintptr_t(0x3002));
    }, "runtime dims, strides, addresses and launch args", false);
    const bool promote = get_env<std::string>("DG_FP8_CHANNELWISE_PROMOTION") == "1";
    count += check_change<Runtime>(args, [](auto& a) { a.kernel_params.K = 4096; },
                                   "FP8 CuteFree promotion threshold", !kIsBatched && promote);
    const auto src = Runtime::generate_impl(args);
    const auto flags = kIsBatched ? "true, false>;" : (promote ? "false, true>;" : "false, false>;");
    if (src.find(flags) == std::string::npos)
        throw std::runtime_error("unexpected batch or promotion flag in FP8 CuteFree codegen");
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

    {
        // The measured shape gate auto-selects the stable-win region and keeps Cutlass3
        // for the fallback region; selection is fully heuristic-managed.
        const auto auto_tile = [](int m, int n, int k, int num_sms, int physical_sms,
                                  int bm, int bn, int wn, bool nonpersistent = true) {
            auto cfg = deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(
                m, n, k, num_sms, physical_sms);
            if (!cfg || cfg->block_m != bm || cfg->block_n != bn || cfg->warp_n != wn ||
                cfg->nonpersistent != nonpersistent)
                throw std::runtime_error("FP8 CuteFree default auto tile mismatch");
        };
        // Stable-win auto-hits, including the M=96/97 boundary and M > 128.
        auto_tile(97, 4096, 1280, 39, 39, 128, 128, 32);
        auto_tile(96, 4608, 5120, 39, 39, 96, 128, 32);
        auto_tile(97, 4608, 5120, 39, 39, 128, 128, 32);
        // BN=144 high-occupancy single waves (36/39 CTAs) across the M=96/97 boundary.
        auto_tile(96, 5184, 5120, 39, 39, 96, 144, 48);
        auto_tile(97, 5184, 5120, 39, 39, 128, 144, 48);
        // BN=160 ladder across the M=96/97 boundary.
        auto_tile(96, 5120, 5120, 39, 39, 96, 160, 32);
        auto_tile(97, 5120, 5120, 39, 39, 128, 160, 32);
        // SM utilization floor/ceiling acceptance.
        auto_tile(128, 2560, 5120, 39, 39, 128, 128, 32);
        auto_tile(128, 4992, 5120, 39, 39, 128, 128, 32);
        auto_tile(128, 2560, 4096, 39, 39, 128, 128, 32);
        auto_tile(129, 2560, 4096, 39, 39, 128, 160, 32);
        auto_tile(192, 2560, 4096, 39, 39, 128, 160, 32);
        auto_tile(320, 1024, 4096, 39, 39, 128, 128, 32);
        auto_tile(384, 1280, 4096, 39, 39, 128, 128, 32);
        auto_tile(512, 1024, 4096, 39, 39, 128, 128, 32);
        // Four-M-tile wins: m%64!=0 or BM64 tiling does not single-wave-fit.
        auto_tile(449, 640, 4096, 39, 39, 128, 128, 32);
        auto_tile(408, 640, 2560, 39, 39, 128, 128, 32);
        auto_tile(449, 768, 7168, 39, 39, 128, 128, 32);
        auto_tile(448, 768, 4096, 39, 39, 128, 128, 32);
        auto_tile(512, 640, 4096, 39, 39, 128, 128, 32);
        // Fallback region stays on Cutlass3 by default (shallow K, narrow-N two-tile M,
        // underfilled M extent, and wide-BN four-tile M).
        if (deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(97, 2560, 1536, 39, 39) ||
            deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(96, 5184, 512, 39, 39) ||
            deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(72, 5184, 1024, 39, 39) ||
            deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(129, 1280, 4096, 39, 39) ||
            deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(256, 2048, 4096, 39, 39) ||
            deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(320, 1280, 4096, 39, 39) ||
            deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(512, 1280, 5120, 39, 39) ||
            deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(512, 1024, 1024, 39, 39) ||
            // BN144 low-occupancy single waves (20/39 CTAs) keep Cutlass3.
            deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(73, 2880, 2048, 39, 39) ||
            deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(102, 2880, 2048, 39, 39) ||
            deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(120, 2880, 2048, 39, 39) ||
            deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(102, 2880, 4096, 39, 39) ||
            deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(120, 2880, 4096, 39, 39) ||
            // Four-M-tile m%64==0 with BM64/BN128 single-wave fit keeps 64x128x256.
            deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(448, 640, 4096, 39, 39) ||
            // SM utilization floor/ceiling: underutilized or oversized waves keep Cutlass3.
            deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(128, 1280, 5120, 39, 39) ||
            deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(128, 6400, 5120, 39, 39))
            throw std::runtime_error("FP8 CuteFree default auto accepted fallback-region shape");
        // Restricted SM keeps persistent scheduling across BN=128/144/160.
        auto_tile(97, 4608, 5120, 6, 39, 128, 128, 32, false);
        auto_tile(97, 5184, 5120, 6, 39, 128, 144, 48, false);
        auto_tile(97, 5120, 5120, 6, 39, 128, 160, 32, false);
    }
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
    CHECK_FP4(b_cache_policy, 3);
#undef CHECK_FP4
    auto make_dense_args = [&](int m, int bm, int bk, int stages, bool has_bias = false) {
        auto a = args;
        a.launch_info = make_fp4_dense_launch_info(m, 4608, 5120, bm, 128, bk, 32, 32, 1, stages, has_bias, 1);
        return a;
    };
    const auto dense_m1 = make_dense_args(1, 64, 128, 8);
    const auto dense_m63 = make_dense_args(63, 64, 128, 8);
    const auto dense_m64_s4 = make_dense_args(64, 64, 128, 4);
    const auto dense_m64_s3 = make_dense_args(64, 64, 128, 3);
    const auto dense_m64_s2 = make_dense_args(64, 64, 128, 2);
    const auto dense_m64_bias = make_dense_args(64, 64, 128, 8, true);
    const auto dense_m65 = make_dense_args(65, 64, 128, 8);
    const auto dense_bm16_m16 = make_dense_args(16, 16, 128, 8);
    const auto dense_bm16_m17 = make_dense_args(17, 16, 128, 8);
    const auto dense_bm128_m65 = make_dense_args(65, 128, 128, 7);
    const auto dense_bm128_m128 = make_dense_args(128, 128, 128, 7);
    const auto dense_bm128_m129 = make_dense_args(129, 128, 128, 7);
    const auto dense_bk64 = make_dense_args(64, 64, 64, 8);
    const auto dense_bk256 = make_dense_args(64, 64, 256, 8);
    const auto dense_m0 = make_dense_args(0, 64, 128, 8);
    if (dense_m1.launch_info.b_cache_policy != 3 ||
        dense_m63.launch_info.b_cache_policy != 3 ||
        dense_m64_s4.launch_info.b_cache_policy != 3 ||
        dense_m64_s3.launch_info.b_cache_policy != 1 ||
        dense_m64_s2.launch_info.b_cache_policy != 1 ||
        dense_m64_bias.launch_info.b_cache_policy != 3 ||
        dense_m65.launch_info.b_cache_policy != 1 ||
        dense_bm16_m16.launch_info.b_cache_policy != 3 ||
        dense_bm16_m17.launch_info.b_cache_policy != 1 ||
        dense_bm128_m65.launch_info.b_cache_policy != 3 ||
        dense_bm128_m128.launch_info.b_cache_policy != 3 ||
        dense_bm128_m129.launch_info.b_cache_policy != 1 ||
        dense_bk64.launch_info.b_cache_policy != 1 ||
        dense_bk256.launch_info.b_cache_policy != 1 ||
        dense_m0.launch_info.b_cache_policy != 1)
        throw std::runtime_error("make_fp4_dense_launch_info policy boundary mismatch");
    if (Runtime::compile_key(dense_m1) != Runtime::compile_key(dense_m63) ||
        Runtime::compile_key(dense_m63) == Runtime::compile_key(dense_m65) ||
        Runtime::compile_key(dense_bm16_m16) == Runtime::compile_key(dense_bm16_m17) ||
        Runtime::compile_key(dense_bm128_m65) != Runtime::compile_key(dense_bm128_m128) ||
        Runtime::compile_key(dense_bm128_m128) == Runtime::compile_key(dense_bm128_m129))
        throw std::runtime_error("fp4 dense streaming compile_key separation mismatch");
    const auto default_src = Runtime::generate_impl(dense_m65);
    const auto rt_src = Runtime::generate_impl(dense_m63);
    const std::string copy_b_alias =
        "using GmemTiledCopyB = typename deep_gemm::detail::WithAiuCachePolicy<\n"
        "    typename GemmOperandB::GmemTiledCopy, kBCachePolicy>::type;";
    const std::string copy_sfb_alias =
        "using GmemTiledCopySFB = typename deep_gemm::detail::WithAiuCachePolicy<\n"
        "    typename GemmOperandSFB::GmemTiledCopy, kBCachePolicy>::type;";
    auto count_substr = [](const std::string& hay, const std::string& needle) {
        size_t n = 0, pos = 0;
        while ((pos = hay.find(needle, pos)) != std::string::npos) {
            ++n;
            pos += needle.size();
        }
        return n;
    };
    if (default_src.find("constexpr int kBCachePolicy = 1;") == std::string::npos ||
        rt_src.find("constexpr int kBCachePolicy = 3;") == std::string::npos)
        throw std::runtime_error("fp4 generated kBCachePolicy constant mismatch");
    for (const auto* src : {&default_src, &rt_src}) {
        if (src->find(copy_b_alias) == std::string::npos ||
            src->find(copy_sfb_alias) == std::string::npos ||
            src->find("typename GemmOperandA::GmemTiledCopy, typename GemmOperandA::SmemLayoutAtom") == std::string::npos ||
            src->find("typename GemmOperandSFA::GmemTiledCopy, typename GemmOperandSFA::SmemLayoutAtom") == std::string::npos ||
            src->find("GmemTiledCopyB, typename GemmOperandB::SmemLayoutAtom") == std::string::npos ||
            src->find("GmemTiledCopySFB, typename GemmOperandSFB::SmemLayoutAtom") == std::string::npos ||
            count_substr(*src, "WithAiuCachePolicy<") != 2)
            throw std::runtime_error("fp4 generated GmemTiledCopy policy wiring mismatch");
    }
    count += 5;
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

    def test_fp4_b_cache_policy_isa(self):
        if torch.cuda.get_device_capability() != (8, 9):
            self.skipTest('FP4 dense AIU cache policy requires PPU1.5')
        hgobjdump = self.sdk / 'bin/hgobjdump'
        self.assertTrue(hgobjdump.is_file(), f'expected hgobjdump in native PPU SDK at {hgobjdump}')
        import deep_gemm
        expected_pkg = str(Path(deep_gemm.__file__).resolve())
        expected_ext = str(Path(deep_gemm._C.__file__).resolve())
        pkg_root = str(Path(expected_pkg).parents[1])
        # (m, n, k, with_bias, explicit_tile_or_None, expect_kp3)
        # Explicit tiles isolate boundary checks from CU-count heuristics; default cases cover check-in shapes.
        cases = (
            (64, 4608, 5120, False, None, True),
            (64, 512, 512, False, None, False),
            (64, 512, 512, True, None, False),
            (16, 4608, 5120, True, (16, 64, 128, 16, 16, 4), True),
            (17, 4608, 5120, False, (16, 64, 128, 16, 16, 4), False),
            (64, 4608, 5120, False, (64, 128, 128, 32, 32, 3), False),
        )
        driver = (
            'from pathlib import Path\n'
            'import sys, torch\n'
            'm, n, k, bias = map(int, sys.argv[1:5])\n'
            'tile_s, pkg_root, exp_pkg, exp_ext = sys.argv[5:9]\n'
            'if pkg_root not in sys.path:\n'
            '    sys.path.insert(0, pkg_root)\n'
            'import deep_gemm\n'
            'assert str(Path(deep_gemm.__file__).resolve()) == exp_pkg, deep_gemm.__file__\n'
            'assert str(Path(deep_gemm._C.__file__).resolve()) == exp_ext, deep_gemm._C.__file__\n'
            'pk, sk = k // 2, (k + 31) // 32\n'
            'x = (torch.zeros((m, pk), device="cuda", dtype=torch.uint8), '
            'torch.zeros((m, sk), device="cuda", dtype=torch.uint8))\n'
            'y = (torch.zeros((n, pk), device="cuda", dtype=torch.uint8), '
            'torch.zeros((n, sk), device="cuda", dtype=torch.uint8))\n'
            'b = torch.zeros((1, n), device="cuda", dtype=torch.float32) if bias else None\n'
            'out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)\n'
            'cfg = (deep_gemm.get_num_sms(), *map(int, tile_s.split(",")), (0, 0, 0)) if tile_s else None\n'
            'deep_gemm.gemm_fp4_fp4_bf16_nt(x, y, b, out, configs=cfg)\n'
        )

        def compile_and_check(case):
            m, n, k, with_bias, tile, _ = case
            tile_s = ','.join(map(str, tile)) if tile is not None else ''
            with tempfile.TemporaryDirectory(prefix='fp4_cache_policy_') as cache_dir:
                env = dict(os.environ)
                env.pop('SAIL_DEEPGEMM_LUT_PATH', None)
                env.pop('SAIL_DEEPGEMM_TUNER_CUSTOM_CONFIG_DIR', None)
                env['DG_JIT_CACHE_DIR'] = cache_dir
                env['HGGC_WARM_UP'] = '1'
                cmd = [sys.executable]
                if sys.version_info >= (3, 11):
                    cmd.append('-P')
                cmd.extend(['-c', driver, str(m), str(n), str(k), str(int(with_bias)),
                            tile_s, pkg_root, expected_pkg, expected_ext])
                res = subprocess.run(
                    cmd,
                    cwd=cache_dir, env=env, timeout=180,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                )
                if res.returncode != 0:
                    raise AssertionError(f'{case}: subprocess failed ({res.returncode}):\n{res.stdout}')
                bins = sorted(Path(cache_dir).glob('cache/kernel.ppu0015_fp4_deep_gemm.*/kernel.hgbin'))
                if len(bins) != 1:
                    raise AssertionError(f'{case}: expected 1 dense fp4 kernel.hgbin, got {len(bins)}')
                isa = subprocess.check_output(
                    [str(hgobjdump), '--dump-isa', str(bins[0])], text=True, stderr=subprocess.STDOUT, timeout=60,
                )
                kp1_b8 = len(re.findall(r'vmem\.aiu\.ld\.tsm\.[^\n]*\.b8\.kp1', isa))
                kp1_b16 = len(re.findall(r'vmem\.aiu\.ld\.tsm\.[^\n]*\.b16\.kp1', isa))
                kp3 = len(re.findall(r'vmem\.aiu\.ld\.tsm\.[^\n]*\.kp3', isa))
                kp3_b8 = len(re.findall(r'vmem\.aiu\.ld\.tsm\.[^\n]*\.b8\.kp3', isa))
                kp3_b16 = len(re.findall(r'vmem\.aiu\.ld\.tsm\.[^\n]*\.b16\.kp3', isa))
                return case, kp1_b8, kp1_b16, kp3, kp3_b8, kp3_b16

        with ThreadPoolExecutor(max_workers=len(cases)) as pool:
            for case, kp1_b8, kp1_b16, kp3, kp3_b8, kp3_b16 in pool.map(compile_and_check, cases):
                with self.subTest(case=case):
                    self.assertGreater(kp1_b8, 0)
                    self.assertGreater(kp1_b16, 0)
                    if case[5]:
                        self.assertGreater(kp3_b8, 0)
                        self.assertGreater(kp3_b16, 0)
                    else:
                        self.assertEqual(kp3, 0)

    def test_gemv_both_m_and_output_types(self):
        self.assertGreater(self.native.gemv(), 0)

    def test_bf16_notsm_810e_specializations(self):
        if 'ZW810E' not in torch.cuda.get_device_name():
            self.skipTest('requires an 810E device')
        self.native.bf16_notsm_810e()


if __name__ == '__main__':
    unittest.main()
