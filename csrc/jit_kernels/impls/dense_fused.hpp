#pragma once
#include <torch/extension.h>
#include "../../utils/utils.hpp"
#include "../../utils/layout.hpp"
#include "bf16_gemm.hpp"
#include <numeric>
#include "fp8_gemm.hpp"
#include "int8_gemm.hpp"
#include "../../jit/compiler.hpp"
#include "../../jit/kernel_runtime.hpp"
#include <deep_gemm/impls/dense_fused_args.hpp>

namespace deep_gemm::dense_fused {
template <class Params>
struct DenseRuntime : LaunchRuntime<DenseRuntime<Params>> {
    struct Args {
        LaunchArgs launch_args;
        const char* name;
        std::string function;
        Params params;
    };
    static std::string generate_impl(const Args& args) {
        const char* type = std::is_same_v<Params, RowArgs> ? "RowArgs" :
                           std::is_same_v<Params, PrepareArgs> ? "PrepareArgs" :
                           std::is_same_v<Params, K32ScalesArgs> ? "K32ScalesArgs" :
                           std::is_same_v<Params, ReblockOperandArgs> ? "ReblockOperandArgs" :
                           std::is_same_v<Params, ReblockPairArgs> ? "ReblockPairArgs" :
                           std::is_same_v<Params, SegmentedSplitArgs> ? "SegmentedSplitArgs" :
                           std::is_same_v<Params, RepairQueueArgs> ? "RepairQueueArgs" :
                           std::is_same_v<Params, RepackArgs> ? "RepackArgs" : "BlockArgs";
        const char* bounds=std::is_same_v<Params,RepairQueueArgs> &&
            args.function=="repair_segmented_queue" ? "__launch_bounds__(128,6)" : "";
        const char* header = "deep_gemm/experimental/fp8_gemm_nt_segmented_k256.cuh";
        if constexpr (std::is_same_v<Params, RowArgs>)
            header = args.function == "swiglu" || args.function == "vector_swiglu"
                         ? "deep_gemm/experimental/bf16_gemm_nt_with_swiglu_n5632_k1024.cuh" : "deep_gemm/experimental/bf16_gemm_nt_with_add_norm_n1024_k2816.cuh";
        return fmt::format(R"(
#include <{}>
using namespace deep_gemm::dense_fused;
static_assert(sizeof({}) == {});
extern "C" __global__ {} void {}({} p) {{ deep_gemm::dense_fused::{}(p); }}
)", header, type, sizeof(Params), bounds, args.name, type, args.function);
    }
    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.params));
    }
    static auto compile_key(const Args& args) { return args.function; }
    static void run(const Args& args) {
        if (get_env<int>("show_log"))
            printf("%s: %s grid=(%u,%u) threads=%u\n", args.name, args.function.c_str(),
                   args.launch_args.grid_dim.x, args.launch_args.grid_dim.y, args.launch_args.block_dim.x);
        DenseRuntime::launch(compiler->build_cached<DenseRuntime>(args.name, args), args);
    }
};

using Tensor = torch::Tensor;
using Pair = std::pair<Tensor, Tensor>;
using Addend = std::optional<Tensor>;
using Recipe = std::tuple<int,int,int>;
using OperandRecipe = std::pair<int,int>;

static void check_board(const Tensor& a) {
    int device;
    DG_HGGC_RUNTIME_CHECK(hggcGetDevice(&device));
    TORCH_CHECK(a.is_cuda() && a.get_device() == device && is_ppu1v5_device(),
                "This operator requires the current Zhenwu M890P device (PPU 1.5)");
}

// Bounding spans also cover distinct tensor/storage objects backed by the same memory.
static bool overlaps(const Tensor& a, const Tensor& b) {
    if (!a.numel() || !b.numel()) return false;
    auto span = [](const Tensor& t) {
        uint64_t extent = 1;
        for (int i = 0; i < t.dim(); ++i) extent += (t.size(i)-1) * t.stride(i);
        const auto first = reinterpret_cast<uintptr_t>(t.data_ptr());
        return std::make_pair(first, first + extent * t.element_size());
    };
    const auto x = span(a), y = span(b);
    return x.first < y.second && y.first < x.second;
}

static Scales check_scales(const Tensor& sf, int rows, int k, OperandRecipe recipe, bool segmented) {
    const auto [gr,gk] = recipe;
    const bool packed = sf.scalar_type() == torch::kInt;
    TORCH_CHECK(gr > 0 && (gk == 32 || gk == 128), "Expected positive row granularity and K granularity 32 or 128");
    TORCH_CHECK(packed || (!segmented && sf.scalar_type() == torch::kFloat), "Invalid scale dtype");
    const int width = (packed ? 4 : 1)*gk;
    TORCH_CHECK(sf.dim() == 2 && sf.size(0) == ceil_div(int64_t(rows),int64_t(gr)) &&
                sf.size(1) == ceil_div(int64_t(k),int64_t(width)), "Invalid scale shape");
    if (packed && sf.numel()) {
        TORCH_CHECK((sf.size(0) == 1 || sf.stride(0) == 1) &&
                    sf.stride(1) >= sf.size(0) && sf.stride(1)%4 == 0, "Expected MN-major aligned packed UE8M0");
    }
    return {sf.data_ptr(), sf.stride(0), sf.stride(1), gr, gk, packed};
}

// Prepare input once per matrix instead of promoting every K32 partial dot
// once per output. No hidden tensor cache: all scratch lives on this stream.
static void prepared_product(const Tensor& x, const Tensor& w, const Tensor& d,
                             const Addend& c, BlockArgs args, bool segmented, bool a4, bool b4,
                             bool general_scales) {
    auto row_flags = torch::empty({int64_t(args.m)+args.n},
                                  x.options().dtype(torch::kUInt8));
    args.unsafe_a = row_flags.data_ptr<uint8_t>();
    args.unsafe_b = args.unsafe_a + args.m;
    const auto bf16_options = x.options().dtype(torch::kBFloat16);
    auto lhs = torch::empty({args.m,args.k},bf16_options);
    auto rhs = torch::empty({args.n,args.k},bf16_options);
    constexpr int rows_per_block = 4;
    const int blocks_a = ceil_div(args.m,rows_per_block);
    auto flags = row_flags.data_ptr<uint8_t>();
    PrepareArgs prep{
        {args.a,args.sa,lhs.data_ptr(),flags,args.pitch_a,args.m,args.k},
        {args.b,args.sb,rhs.data_ptr(),flags+args.m,
         args.pitch_b,args.n,args.k},blocks_a};
    const auto prepare = fmt::format("prepare_operands<{}, {}, {}, {}>",a4,b4,segmented,general_scales);
    DenseRuntime<PrepareArgs>::run({{dim3(blocks_a+ceil_div(args.n,rows_per_block)),dim3(128),0},
                                    "prepare_scaled_operands",prepare,prep});
    // Long dependent native FP4 accumulations can drift when later K32
    // slices are tiny. BF16 input preparation is exact in the checked
    // range and keeps the full dot and bias on the FP32 accumulation path.
    const auto bias = c ? Addend{c->expand_as(d)} : std::nullopt;
    bf16_gemm(lhs,rhs,d,args.m,args.n,args.k,std::nullopt,bias);
    const auto output = d.scalar_type() == torch::kFloat ? "float" : "BF16";
    const auto fn = fmt::format("repair_scaled_tiles<{}, {}, {}, {}, {}>",segmented,a4,b4,output,general_scales);
    // Divide the available M tiles among the device's 128-thread CTA slots.
    // Capping each strip at eight tiles bounds the serial work on flagged rows.
    constexpr int threads = 128;
    const int m_tiles = ceil_div(args.m,64), n_tiles = args.n / 64;
    const auto prop = device_runtime->get_prop();
    const int64_t slots = int64_t(device_runtime->get_num_simt_sms()) *
                          (prop->maxThreadsPerMultiProcessor / threads);
    const int tiles_per_strip = int(std::clamp<int64_t>(
        ceil_div(int64_t(m_tiles)*n_tiles,std::max<int64_t>(1,slots)),1,8));
    DenseRuntime<BlockArgs>::run({{dim3(n_tiles,ceil_div(m_tiles,tiles_per_strip)),dim3(threads),0},
                                   "repair_scaled_tiles",fn,args});
}

static Tensor k_major_operand(const Tensor& t, bool fp4) {
    if (t.stride(-1)==1) return t;
    TORCH_CHECK(t.dim()==2 && t.t().is_contiguous(), "Expected a K-major or dense MN-major operand");
    TORCH_CHECK(!fp4 || t.size(1)%2==0, "MN-major E2M1 needs even K");
    const int elements_per_byte = fp4 ? 2 : 1;
    TORCH_CHECK(t.size(0)<=(INT_MAX-64)/elements_per_byte && t.size(1)<=INT_MAX-64,
                "MN-major dimensions too large");
    const int rows=int(elements_per_byte*t.size(0)), k=int(t.size(1));
    const int elements_per_word = 4*elements_per_byte;
    const bool words = rows%elements_per_word==0 && k%elements_per_word==0 &&
                       reinterpret_cast<uintptr_t>(t.data_ptr())%4==0;
    if (!fp4 && !words) return t.contiguous();
    auto packed=torch::empty({rows,k/elements_per_byte},t.options());
    if (packed.numel()) {
        RepackArgs args{static_cast<const uint8_t*>(t.data_ptr()),static_cast<uint8_t*>(packed.data_ptr()),rows,k};
        const auto fn = words ? (fp4 ? "transpose_mn_words<true>" : "transpose_mn_words<false>") : "repack_mn_e2m1";
        DenseRuntime<RepackArgs>::run({{dim3(ceil_div(k,64),std::min(65535,ceil_div(rows,64))),dim3(256),0},
                                       fp4 ? "repack_mn_e2m1" : "transpose_mn_e4m3",fn,args});
    }
    return packed;
}

static bool native_scale_reuse_admission(int64_t m,int64_t n,int64_t k,
                                       const std::optional<ConfigTuple>& config) {
    if (get_num_sms()!=39 || k<2*3*128) return false;
    const auto [cus,bm,bn,bk,wm,wn,stages,padding]=
        config.value_or(ConfigTuple{39,32,64,128,16,32,3,{0,0,0}});
    if (cus<=0 || bm<=0 || bn<=0 || bk<=0 || wm<=0 || wn<=0 || stages<=0 ||
        bm%wm || bn%wn || bk%32) return false;
    const int64_t threads=int64_t(bm/wm)*(bn/wn)*32;
    const int64_t operands=int64_t(stages)*(bm+bn)*bk;
    const int64_t scales_a=int64_t(stages)*bm*(bk/32)*4;
    const int64_t scales_b=int64_t(stages)*bn*(bk/32)*4;
    const int64_t tsm=(ceil_div(operands,int64_t(128))+ceil_div(scales_a,int64_t(128))+
                       ceil_div(scales_b,int64_t(128)))*128;
    const int64_t residency=std::max(int64_t(1),std::min(262144/tsm,2048/threads));
    const int64_t blocks=ceil_div(m,int64_t(bm))*ceil_div(n,int64_t(bn));
    const int64_t waves=ceil_div(blocks,int64_t(cus)*residency);
    const int64_t fragment=int64_t(bm)*bn/threads;
    // Amortize one metadata K2048 span of an eight-value MMA fragment.
    // This preserves long-K single-wave candidates while excluding short,
    // narrow fragments with too little promotion work to repay the scan.
    if (waves*k*fragment < 2048*8) return false;
    const double input=double(m+n)*k,output=2.0*m*n;
    const double padded_f=2.0*ceil_div(m,int64_t(32))*32*
                          ceil_div(n,int64_t(64))*64*k;
    const bool promotion_bound=padded_f/207.6672e6>(1.125*input+output)/3276e3;
    const double working=input+5.0*(ceil_div(m,int64_t(4))*4+n)*(k/32)+output;
    const bool cache_resident=working<=32.0*1024*1024 && k>=2048;
    return promotion_bound || cache_resident;
}

// Decode only metadata. FP8 operands keep their original storage and lifetime.
static void native_segmented_k32_product(const Tensor& x,const Tensor& w,const Tensor& d,
                                   BlockArgs args,std::optional<ConfigTuple> config) {
    const int aligned_m=(args.m+3)/4*4;
    const bool reuse=native_scale_reuse_admission(args.m,args.n,args.k,config);
    // Append one safety flag per metadata CTA; each call/graph replay rewrites it.
    const int64_t scale_count=int64_t(args.k/32)*aligned_m;
    const int64_t flag_count=reuse ? (int64_t(ceil_div(args.m,32))+ceil_div(args.n,32))*ceil_div(args.k,2048) : 0;
    auto sa_storage=torch::empty({scale_count+flag_count},x.options().dtype(torch::kFloat));
    auto sa=sa_storage.narrow(0,0,scale_count).view({args.k/32,aligned_m})
        .transpose(0,1).narrow(0,0,args.m);
    auto sb=torch::empty({args.n,args.k/32},x.options().dtype(torch::kFloat));
    K32ScalesArgs prep{args.sa,args.sb,sa.data_ptr<float>(),sb.data_ptr<float>(),
                       args.m,args.n,args.k,aligned_m};
    DenseRuntime<K32ScalesArgs>::run({{dim3(ceil_div(args.m,32)+ceil_div(args.n,32),ceil_div(args.k,2048)),dim3(128),0},
                                      "prepare_segmented_k32_scales",reuse ? "prepare_segmented_k32_scales<true>" :
                                      "prepare_segmented_k32_scales<false>",prep});
    fp8_segmented_k32(x,sa,w,sb,d,args.m,args.n,args.k,config,reuse);
}

// Use the repository's explicit wave/resource arithmetic without consulting
// either its runtime timing table or its compiled shape lookup table.
static ConfigTuple segmented_reblock_config(int m,int n,int k) {
    const int sms=get_num_sms();
    const ConfigTuple baseline=[&]() {
        if (const auto selected=deep_gemm_fp8_common::get_dense_wave_config(m,n,k,sms)) {
            const auto& c=*selected;
            return ConfigTuple{c.num_sms,c.block_m,c.block_n,c.block_k,
                               c.warp_m,c.warp_n,c.stages,{0,0,0}};
        }
        return deep_gemm_fp8_common::get_best_configs_dense(m,n,k,1,sms);
    }();
    const auto [active_cus,bm,bn,bk,wm,wn,stages,padding]=baseline;
    const auto prop=device_runtime->get_prop();
    // BM96 is useful where it removes M padding without splitting the N
    // panel: splitting N rereads A and is not priced by this geometry score.
    // Keep the current algorithm-family decision and other devices intact.
    if (sms!=39 || bn!=128 || bk!=128 || prop->l2CacheSize<=0) return baseline;
    const int64_t metadata=4*(int64_t(ceil_div(m,4)*4)*ceil_div(k,128)+
                             int64_t(ceil_div(n,128))*ceil_div(k,128));
    const int64_t working_set=(int64_t(m)+n)*k+2*int64_t(m)*n+metadata;
    if (working_set>prop->l2CacheSize) return baseline;
    const int base_smem=std::get<0>(deep_gemm_fp8_common::get_smem_config(stages,k,bm,bn,bk));
    if (base_smem<=prop->sharedMemPerMultiprocessor/2) return baseline;
    const auto score=[&](int tile_m,int tile_n,int cus) {
        const int64_t blocks=int64_t(ceil_div(m,tile_m))*ceil_div(n,tile_n);
        return ceil_div(blocks,int64_t(cus))*(int64_t(tile_m)*tile_n+64*(tile_m+tile_n));
    };
    const int64_t blocks96=int64_t(ceil_div(m,96))*ceil_div(n,128);
    const int64_t base_score=score(bm,bn,active_cus),score96=score(96,128,sms);
    // The existing dense heuristic uses the same public weight 64 and 4%
    // margin. Retain the baseline if the alternate M128 geometry scores
    // better: only the independently validated BM96 domain is admitted.
    if (blocks96<sms || score96>base_score-ceil_div(base_score,int64_t(25)) ||
        score96>score(128,128,sms)) return baseline;
    return ConfigTuple{sms,96,128,128,48,32,3,{0,0,0}};
}

static int segmented_reblock_b_rows(int n,int k) {
    constexpr int threads=128;
    const int sms=get_num_sms();
    const int64_t tiles=int64_t(n/128)*(k/128);
    const int64_t slots=int64_t(sms)*(device_runtime->get_prop()->maxThreadsPerMultiProcessor/threads);
    if (tiles>=2*slots) return 128;
    if (tiles>=slots) return 64;
    if (tiles<sms) return 16;
    return 32;
}

static bool prefer_segmented_split(int n,int k) {
    if (get_num_sms()!=39 || k<2048 || heuristics_runtime->get_deterministic_algorithms())
        return false;
    const auto prop=device_runtime->get_prop();
    constexpr int chunk=1024,threads=128;
    const int64_t slots=int64_t(get_num_sms())*(prop->maxThreadsPerMultiProcessor/threads);
    const int64_t q=n/16,parts=ceil_div(k,chunk);
    const int64_t before=ceil_div(q,slots),after=ceil_div(q*parts,slots);
    const int64_t input_bytes=(int64_t(n)+1)*(k+k/32);
    // The reducer uses warp votes and a warp-local exceptional fallback.
    // Revalidate the equality boundary after changes to that reduction;
    // the older CTA vote consumed its margin. No N/K lists are consulted.
    return prop->l2CacheSize>0 && input_bytes>prop->l2CacheSize && 2*before*parts>=3*after;
}

static void split_segmented_single_row(const Tensor& x,BlockArgs args) {
    constexpr int chunk=1024;
    const int parts=ceil_div(args.k,chunk);
    auto partials=torch::empty({parts,args.n},x.options().dtype(torch::kFloat));
    auto unsafe=torch::empty({parts,args.n},x.options().dtype(torch::kUInt8));
    SegmentedSplitArgs p{args,partials.data_ptr<float>(),unsafe.data_ptr<uint8_t>(),chunk,parts};
    DenseRuntime<SegmentedSplitArgs>::run({{dim3(args.n/16,1,parts),dim3(128),0},
        "segmented_split_partial","segmented_split_partial",p});
    DenseRuntime<SegmentedSplitArgs>::run({{dim3(args.n/16),dim3(128),0},
        "segmented_split_reduce","segmented_split_reduce",p});
}

// Scheme 3: normalize the source K32 groups into K128 FP8 operands, then use
// native FP8 MMA. Every scratch tensor is invocation-local and graph-replay
// observes current input values. Exceptional scale rows use the original K32
// arithmetic after GEMM; a B exception flags its complete shared N128 block.
// The existing vector/queue resource rule and exceptional arithmetic are
// shared by both prepared FP8 variants; neither may use stale row flags.
static void repair_reblocked_product(const Tensor& x,BlockArgs args) {
    constexpr int threads=128;
    const int mt=ceil_div(args.m,64),nt=args.n/64;
    const auto prop=device_runtime->get_prop();
    const int sms=device_runtime->get_num_simt_sms();
    const int64_t thread_slots=int64_t(sms)*(prop->maxThreadsPerMultiProcessor/threads);
    const int old_strip=int(std::clamp<int64_t>(ceil_div(int64_t(mt)*nt,std::max<int64_t>(1,thread_slots)),1,8));
    const int old_y=ceil_div(mt,old_strip);
    bool vector=false;
    // Keep the original grid and exceptional-work parallelism. Only replace
    // scalar A-byte iterations when at least two iterations per thread and
    // one full register-limited CTA wave justify the vector scan.
    if(sms==39 && prop->regsPerMultiprocessor==131072 &&
       prop->maxThreadsPerMultiProcessor==2048) {
        constexpr int resident=6;
        vector=ceil_div(mt,old_y)*64>=256 && int64_t(old_y)*nt>=int64_t(sms)*resident;
    }
    const int64_t tiles=int64_t(mt)*nt;
    if(sms==39 && prop->regsPerMultiprocessor==131072 &&
       prop->maxThreadsPerMultiProcessor==2048 &&
       tiles<=INT_MAX-128*(2*39*6)) {
        // The consumer has six resident CTAs/CU. Round DOWN to a coprime
        // partition count so that a single B column spreads across queues
        // without exceeding two complete resident waves (468 CTAs).
        int partitions=int(std::min<int64_t>(tiles,2*39*6));
        while(partitions>1 && std::gcd(partitions,nt)!=1)--partitions;
        // Two-fold fewer repair CTAs, plus at least two scalar flag iterations,
        // is an explicit independently validated margin for
        // the collector launch and flag scan, not a claimed cycle predictor.
        if(vector && partitions>=39*6 && int64_t(old_y)*nt>=2*int64_t(partitions)) {
            const int capacity=int(ceil_div(tiles,int64_t(partitions)));
            auto tasks=torch::empty({partitions,capacity+1},x.options().dtype(torch::kInt));
            RepairQueueArgs q{args,tasks.data_ptr<int32_t>(),capacity};
            DenseRuntime<RepairQueueArgs>::run({{dim3(partitions),dim3(128),0},
                "collect_segmented_repairs","collect_segmented_repairs",q});
            DenseRuntime<RepairQueueArgs>::run({{dim3(partitions),dim3(128),0},
                "repair_segmented_queue","repair_segmented_queue",q});
            return;
        }
    }
    DenseRuntime<BlockArgs>::run({{dim3(nt,old_y),dim3(threads),0},
        "repair_segmented_reblock",vector ? "repair_segmented_vector_flags" :
        "repair_scaled_tiles<true,false,false,BF16,false>",args});
}

static void whole_k_segmented_product(const Tensor& x,const Tensor& w,const Tensor& d,BlockArgs args) {
    auto lhs=torch::empty({args.m,args.k},x.options());
    auto rhs=torch::empty({args.n,args.k},w.options());
    auto sa=torch::empty({args.m,1},x.options().dtype(torch::kFloat));
    auto sb=torch::empty({args.n,1},w.options().dtype(torch::kFloat));
    auto flags=torch::empty({int64_t(args.m)+args.n},x.options().dtype(torch::kUInt8));
    args.unsafe_a=flags.data_ptr<uint8_t>();args.unsafe_b=args.unsafe_a+args.m;
    ReblockOperandArgs pa{args.a,static_cast<const int32_t*>(args.sa.data),
        static_cast<uint8_t*>(lhs.data_ptr()),sa.data_ptr<float>(),flags.data_ptr<uint8_t>(),
        args.m,args.k,int(args.sa.k_stride),1};
    ReblockOperandArgs pb{args.b,static_cast<const int32_t*>(args.sb.data),
        static_cast<uint8_t*>(rhs.data_ptr()),sb.data_ptr<float>(),flags.data_ptr<uint8_t>()+args.m,
        args.n,args.k,int(args.sb.k_stride),1};
    ReblockPairArgs pair{pa,pb};
    DenseRuntime<ReblockPairArgs>::run({{dim3(ceil_div(args.m,128)+ceil_div(args.n,128)),dim3(128),0},
        "prepare_whole_k_metadata","prepare_whole_k_metadata",pair});
    const int rows=segmented_reblock_b_rows(args.n,args.k);
    DenseRuntime<ReblockPairArgs>::run({{dim3(args.k/128,ceil_div(args.m,16)+args.n/rows),dim3(128),0},
        "convert_whole_k_operands",fmt::format("convert_whole_k_operands<{}>",rows),pair});
    const ConfigTuple tile = segmented_reblock_config(args.m,args.n,args.k);
    gemm_a8w8_per_channel_nt(lhs,sa,rhs,sb,d,args.m,args.n,args.k,tile);
    repair_reblocked_product(x,args);
}

static void reblocked_segmented_product(const Tensor& x,const Tensor& w,const Tensor& d,BlockArgs args) {
    const int rows = segmented_reblock_b_rows(args.n,args.k);
    if (int64_t(ceil_div(args.m,16)) + args.n/rows <= 65535) {
        whole_k_segmented_product(x,w,d,args);
        return;
    }

    // The PPU FP8 entry consumes dense MN-major scales (stride K = M).
    // Generating that layout directly avoids a copy for M not divisible by 4.
    const int scale_m=args.m;
    auto lhs=torch::empty({args.m,args.k},x.options());
    auto rhs=torch::empty({args.n,args.k},w.options());
    auto sa=torch::empty({args.k/128,scale_m},x.options().dtype(torch::kFloat))
                .transpose(0,1).narrow(0,0,args.m);
    auto sb=torch::empty({args.n/128,args.k/128},w.options().dtype(torch::kFloat));
    auto flags=torch::empty({int64_t(args.m)+args.n},x.options().dtype(torch::kUInt8));
    args.unsafe_a=flags.data_ptr<uint8_t>();
    args.unsafe_b=args.unsafe_a+args.m;
    ReblockOperandArgs pa{args.a,static_cast<const int32_t*>(args.sa.data),
        static_cast<uint8_t*>(lhs.data_ptr()),sa.data_ptr<float>(),flags.data_ptr<uint8_t>(),
        args.m,args.k,int(args.sa.k_stride),scale_m};
    ReblockOperandArgs pb{args.b,static_cast<const int32_t*>(args.sb.data),
        static_cast<uint8_t*>(rhs.data_ptr()),sb.data_ptr<float>(),flags.data_ptr<uint8_t>()+args.m,
        args.n,args.k,int(args.sb.k_stride),args.k/128};
    DenseRuntime<ReblockOperandArgs>::run({
        {dim3(args.k/128,ceil_div(args.m,16)),dim3(128),0},
        "prepare_segmented_reblock_a","prepare_segmented_reblock_a",pa});
    const int b_rows=segmented_reblock_b_rows(args.n,args.k);
    DenseRuntime<ReblockOperandArgs>::run({
        {dim3(args.k/128,args.n/128,128/b_rows),dim3(128),0},
        "prepare_segmented_reblock_b",fmt::format("prepare_segmented_reblock_b<{}>",b_rows),pb});
    fp8_gemm(lhs,sa,rhs,sb,d,args.m,args.n,args.k,
             segmented_reblock_config(args.m,args.n,args.k));
    repair_reblocked_product(x,args);
}

static ConfigTuple native_segmented_original_resource_config(int64_t m, int64_t n, int64_t k) {
    const int sms=get_num_sms();
    const ConfigTuple baseline{sms,32,64,128,16,32,3,{0,0,0}};
    if (sms!=39 || k<2*3*128 || n%128) return baseline;
    const auto prop=device_runtime->get_prop();
    const auto resident=[&](int bm,int bn,int threads) {
        const size_t bytes=3*(bm+bn)*(128+4*sizeof(float));
        return int(std::min<size_t>(prop->sharedMemPerMultiprocessor/bytes,
                                   prop->maxThreadsPerMultiProcessor/threads));
    };
    if (resident(32,64,128)!=6 || resident(64,128,256)!=3 ||
        resident(32,32,128)!=9 || resident(48,128,384)!=3) return baseline;
    const int64_t base_tiles=ceil_div(m,int64_t(32))*ceil_div(n,int64_t(64));
    const int64_t base_waves=ceil_div(base_tiles,int64_t(sms)*6);
    const int64_t base_work=base_waves*6*32*64;
    if (ceil_div(m,int64_t(64))*64==ceil_div(m,int64_t(32))*32) {
        const int64_t reuse_tiles=ceil_div(m,int64_t(64))*ceil_div(n,int64_t(128));
        const int64_t reuse_waves=ceil_div(reuse_tiles,int64_t(sms)*3);
        // A larger CTA doubles per-thread accumulators. Limit both the full
        // resident-wave work and per-CU tail inflation to one old tile.
        if (2*reuse_waves<=base_waves &&
            ceil_div(reuse_tiles,int64_t(sms))*64*128<=
                ceil_div(base_tiles,int64_t(sms))*32*64+32*64)
            return ConfigTuple{sms,64,128,128,32,32,3,{0,0,0}};
    }
    ConfigTuple selected=baseline;
    int64_t best=base_work;
    const int64_t margin=ceil_div(base_work,int64_t(25));
    const int64_t working=(m+n)*k+5*(ceil_div(m,int64_t(4))*4+n)*(k/32)+2*m*n;
    const int64_t narrow_tiles=ceil_div(m,int64_t(32))*ceil_div(n,int64_t(32));
    const int64_t narrow_work=ceil_div(narrow_tiles,int64_t(sms)*9)*9*32*32;
    if (working<=32LL*1024*1024 && narrow_work<=base_work-margin) {
        best=narrow_work;
        selected=ConfigTuple{sms,32,32,128,16,16,3,{0,0,0}};
    }
    // M48 has twelve warps. Its benefit requires less padded M work and a
    // lower full-wave score; non-power-of-two tiles are not globally enabled.
    const int64_t partial_tiles=ceil_div(m,int64_t(48))*ceil_div(n,int64_t(128));
    const int64_t partial_work=ceil_div(partial_tiles,int64_t(sms)*3)*3*48*128;
    if (ceil_div(m,int64_t(48))*48<ceil_div(m,int64_t(32))*32 &&
        partial_work<=base_work-margin && partial_work<best)
        selected=ConfigTuple{sms,48,128,128,16,32,3,{0,0,0}};
    return selected;
}


static ConfigTuple native_segmented_resource_config(int64_t m,int64_t n,int64_t k) {
    const ConfigTuple original=native_segmented_original_resource_config(m,n,k);
    const auto prop=device_runtime->get_prop();
    if (get_num_sms()!=39 || prop->sharedMemPerMultiprocessor!=262144 ||
        prop->maxThreadsPerMultiProcessor!=2048 || prop->regsPerMultiprocessor!=131072 ||
        prop->l2CacheSize!=32*1024*1024) return original;
    const auto [cus,bm,bn,bk,wm,wn,stages,padding]=original;
    const int resident=bm==64 || bm==48 ? 3 : bn==32 ? 9 : 6;
    const native_admission::Tile base{bm,bn,wm,wn,stages,resident};
    const auto selected=native_admission::choose(m,n,k,base);
    const auto tile = native_admission::choose_b_panel(m,n,k,selected);
    return ConfigTuple{cus,tile.m,tile.n,bk,tile.wm,tile.wn,tile.stages,padding};
}


static bool prefer_native_segmented_k32(int64_t m, int64_t n, int64_t k) {
    // A single M16 direct tile avoids both metadata and BF16 preparation.
    // Keep other CU configurations on the independently validated default.
    if (m <= 16 || get_num_sms() != 39) return false;
    constexpr double bandwidth = 3276e3;
    constexpr double promotion_flops = 207.6672e6;
    constexpr double bf16_flops = 415.3344e6;
    const double f = 2.0 * double(m) * double(n) * double(k);
    const double input = (double(m) + double(n)) * double(k);
    const double output = 2.0 * double(m) * double(n);
    // Tensor instructions compute complete M32/N64 tiles. The family boundary
    // must charge their padded work even when only some rows are stored.
    const double native_f=2.0*double(ceil_div(m,int64_t(32))*32)*
                          double(ceil_div(n,int64_t(64))*64)*double(k);
    const double native = (5.0 * input / 32.0) / bandwidth +
        std::max(native_f / promotion_flops, (1.125 * input + output) / bandwidth);
    const double prepared = (3.0 * input) / bandwidth +
        std::max(f / bf16_flops, (2.0 * input + output) / bandwidth);
    return native < prepared;
}

static std::optional<ConfigTuple> joint_segmented_family_config(int64_t m,int64_t n,int64_t k) {
    const auto prop=device_runtime->get_prop();
    if(get_num_sms()!=39 || prop->sharedMemPerMultiprocessor!=262144 ||
       prop->maxThreadsPerMultiProcessor!=2048 || prop->regsPerMultiprocessor!=131072 ||
       prop->l2CacheSize!=32*1024*1024) return std::nullopt;
    const auto candidate=native_admission::choose_joint_family(m,n,k);
    if(!candidate) return std::nullopt;
    const auto t = native_admission::choose_b_panel(m,n,k,*candidate);
    return ConfigTuple{39,t.m,t.n,128,t.wm,t.wn,t.stages,{0,0,0}};
}

static void raw_gemm(const Pair& a, const Pair& b, const Tensor& d, const Addend& c,
                     const std::optional<Recipe>& recipe,
                     const std::optional<OperandRecipe>& ra, const std::optional<OperandRecipe>& rb,
                     bool segmented) {
    check_board(a.first);
    TORCH_CHECK(a.first.dim() == (segmented ? 3 : 2) && b.first.dim() == 2 && d.dim() == 2, "Invalid GEMM tensor ranks");
    const bool a4 = a.first.scalar_type() == torch::kInt8, b4 = b.first.scalar_type() == torch::kInt8;
    for (const auto& t : {b.first, a.second, b.second, d})
        TORCH_CHECK(t.device() == a.first.device(), "GEMM operands must share a device");
    TORCH_CHECK((a4 || a.first.scalar_type() == torch::kFloat8_e4m3fn) &&
                (b4 || b.first.scalar_type() == torch::kFloat8_e4m3fn), "Expected E4M3FN or packed E2M1 int8");
    TORCH_CHECK(!overlaps(d,a.first) && !overlaps(d,b.first), "Output overlaps an input");
    const auto x = segmented ? a.first : k_major_operand(a.first,a4);
    const auto w = segmented ? b.first : k_major_operand(b.first,b4);
    const auto m = x.size(0), n = w.size(0), k = w.size(1) * (b4 ? 2 : 1);
    TORCH_CHECK(m <= int64_t(65535) * 16 && n <= INT_MAX-64 && k <= INT_MAX-32 && k % 32 == 0,
                "Unsupported GEMM dimensions for the 2D launch grid");
    TORCH_CHECK(d.sizes() == at::IntArrayRef({m,n}) && d.stride(1) == 1 &&
                (m <= 1 || d.stride(0) >= n) &&
                (d.scalar_type() == torch::kBFloat16 || d.scalar_type() == torch::kFloat), "Invalid GEMM output");
    TORCH_CHECK(x.stride(-1) == 1 && w.stride(1) == 1, "Raw quantized data must be K-major");
    if (segmented) {
        TORCH_CHECK(!a4 && !b4 && k > 0 && x.size(1)*256 == k && x.size(2) == 256 && x.stride(1) == 384 &&
                    x.stride(0) == x.size(1)*384 && d.scalar_type() == torch::kBFloat16, "Invalid segmented layout or dtype");
    } else {
        TORCH_CHECK(x.size(1)*(a4 ? 2 : 1) == k, "Logical K mismatch");
    }
    TORCH_CHECK(ra.has_value() == rb.has_value() && !(recipe && ra), "Use a shared recipe or both operand recipes");
    const auto shared = recipe.value_or(Recipe{1,b.second.scalar_type() == torch::kFloat ? 128 : 1,128});
    const auto sa = check_scales(a.second,m,k,ra.value_or(OperandRecipe{std::get<0>(shared),std::get<2>(shared)}),segmented);
    const auto sb = check_scales(b.second,n,k,rb.value_or(OperandRecipe{std::get<1>(shared),std::get<2>(shared)}),segmented);
    for (const auto& t : {a.second, b.second}) TORCH_CHECK(!overlaps(d,t), "Output overlaps an input");
    int64_t c_stride = 0;
    if (c) {
        TORCH_CHECK(c->device() == d.device() && c->scalar_type() == d.scalar_type() && c->dim() == 2 &&
                    c->size(1) == n && c->stride(1) == 1, "Invalid C dtype, device or columns");
        const bool alias = c->data_ptr() == d.data_ptr() && c->sizes() == d.sizes() && c->strides() == d.strides();
        const bool row = c->size(0) == 1 && !alias;
        TORCH_CHECK((row && c->is_contiguous()) || (!row && c->sizes() == d.sizes()), "Invalid GEMM addend shape");
        TORCH_CHECK(alias || !overlaps(*c,d), "C and D overlap");
        c_stride = row ? 0 : c->stride(0);
    }
    if (!m || !n) return;
    const bool row_bias = c && c->size(0) == 1 && c->data_ptr() != d.data_ptr();
    const char* kind = segmented ? "segmented_k256" : "raw_scaled_gemm";
    DgProfParam prof;
    if (profiling_enabled()) {
        prof.set_dense_fused_params(kind,m,n,k,current_stream());
        if (!segmented) {
            prof.add_params("a4",int(a4)).add_params("b4",int(b4)).add_params("with_c",int(c.has_value()))
                .add_params("fp32_out",int(d.scalar_type() == torch::kFloat));
            if (!sa.packed || !sb.packed || sa.gran_rows != 1 || sb.gran_rows != 1 ||
                sa.gran_k != 32 || sb.gran_k != 32 || (c && !row_bias) ||
                !a.first.is_contiguous() || !b.first.is_contiguous() || !d.is_contiguous())
                prof.add_params("replayable",0);
        }
    }
    auto guard = show_gemm_ut(prof);
    BlockArgs args{static_cast<const uint8_t*>(x.data_ptr()),static_cast<const uint8_t*>(w.data_ptr()),sa,sb,
                   c ? c->data_ptr() : nullptr,d.data_ptr(),x.stride(0),w.stride(0),c_stride,d.stride(0),
                   int(m),int(n),int(k)};
    const auto output = d.scalar_type() == torch::kFloat ? "float" : "BF16";
    auto aligned = [](const Tensor& t, int alignment) {
        return reinterpret_cast<uintptr_t>(t.data_ptr()) % alignment == 0 && t.stride(0) % alignment == 0;
    };
    const bool packed = k > 0 && k%128 == 0 && n%16 == 0 && sa.packed && sb.packed &&
                        sa.gran_rows == 1 && sb.gran_rows == 1 && sa.gran_k == 32 && sb.gran_k == 32 &&
                        aligned(x,a4 ? 2 : 4) && aligned(w,b4 ? 2 : 4);
    const bool small_grid_split = packed && m > 1 && m < 64 && k >= 4 * 128 &&
        ((m + 15) / 16) * ((n + 63) / 64) < get_num_sms();
    const bool native_layout=segmented && !a4 && !b4 && packed && n%128==0 && !c &&
                    w.is_contiguous() && d.is_contiguous() && aligned(x,16) && aligned(w,16) &&
                    reinterpret_cast<uintptr_t>(d.data_ptr())%16==0 &&
                    sa.row_stride==1 && sb.row_stride==1 && sa.k_stride<=INT_MAX && sb.k_stride<=INT_MAX;
    // The K loop is shorter than the three-stage K128 pipeline, and the
    // complete M16/N64 grid fits one CTA per CU. Reuse the existing exact
    // FP8 AIU kernel to avoid a separate metadata-preparation launch.
    // Explicit native-K32 requests and deterministic mode keep their path.
    if (native_layout && m>16 &&
        get_num_sms()==39 && k<3*128 &&
        ceil_div(m,int64_t(16))*(n/64)<=get_num_sms() &&
        !heuristics_runtime->get_deterministic_algorithms()) {
        DenseRuntime<BlockArgs>::run({{dim3(n/64,ceil_div(m,int64_t(16))),dim3(128),0},
            kind,"aiu_narrow_gemm<true,false,false,BF16,1,false>",args});
        return;
    }
    if (native_layout && m>16 && !small_grid_split && get_num_sms()==39 &&
        !heuristics_runtime->get_deterministic_algorithms()) {
        const auto joint = joint_segmented_family_config(m,n,k);
        if (prefer_native_segmented_k32(m,n,k) || joint) {
            const auto config = joint ? *joint : native_segmented_resource_config(m,n,k);
            native_segmented_k32_product(x,w,d,args,config);
        } else {
            reblocked_segmented_product(x,w,d,args);
        }
        return;
    }
    // A K128-striped warp needs only one K128 group, unlike the older
    // four-way K-partition GEMV. Host-proven alignment also removes the
    // fallback branch and its register footprint from this specialization.
    if (segmented && packed && m==1 && aligned(x,8) && aligned(w,8)) {
        if (prefer_segmented_split(n,k)) {
            split_segmented_single_row(x,args);
            return;
        }
        DenseRuntime<BlockArgs>::run({{dim3(n/16),dim3(128),0},kind,
                                      "striped_gemv<true,BF16>",args});
        return;
    }
    const bool split = packed && m == 1 && k >= 512 && (!(a4 && b4) || (aligned(x,4) && aligned(w,4)));
    // One CTA normally covers 16 rows and 64 columns. Split its four warps
    // across K only when the ordinary grid would leave entire CUs idle.
    // Four independent K128 slices are needed to use all four warps.
    if (small_grid_split) {
        const auto fn = fmt::format("packed_gemm<{}, {}, {}, {}, true, {}>",segmented,a4,b4,output,row_bias);
        DenseRuntime<BlockArgs>::run({{dim3(n/16,(m+15)/16),dim3(128),0},kind,fn,args});
        return;
    }
    const bool native_fp4_aiu = packed && !segmented && a4 && b4 &&
        m>=2 && m<=96 && n>=2560 && n%64==0 && k>=2048 && k%128==0 &&
        x.stride(0)<=INT_MAX && w.stride(0)<=INT_MAX &&
        aligned(x,16) && aligned(w,16);
    if (native_fp4_aiu) {
        const int row_tiles=(int(m)+15)/16;
        const int reuse=m>64 && n>=7168 ? 3 : 1;
        // Below one complete M16 tile, most lanes have no output. Loading
        // bias in those lanes costs more than the duplicate epilogue reads.
        const auto fn=fmt::format("aiu_native_fp4_gemm<{}, {}, {}>",output,reuse,row_bias && m>=16);
        DenseRuntime<BlockArgs>::run({{dim3(n/64,ceil_div(row_tiles,reuse)),dim3(128),0},kind,fn,args});
        return;
    }
    const bool mid_m_preparation = m>32 && m<=48 && k>=5120 &&
        ((segmented && n>=25600 && k>=6144) ||
         (!segmented && a4==b4 && n>=7168));
    // Three 16-row tiles can share one B panel without starving the device
    // when the resulting N grid supplies at least 1.5 CTAs per CU. Below that
    // point, the reduced CTA count costs more than the saved panel reads.
    const bool three_tile_fp8_reuse = packed && !segmented && !a4 && !b4 &&
        m>32 && m<=48 && k>=3584 && n%64==0 &&
        2*(n/64)>=3*get_num_sms() && x.stride(0)<=INT_MAX && w.stride(0)<=INT_MAX &&
        aligned(x,16) && aligned(w,16);
    if (three_tile_fp8_reuse) {
        const auto fn=fmt::format("aiu_narrow_gemm<false, false, false, {}, 3, false>",output);
        DenseRuntime<BlockArgs>::run({{dim3(n/64,1),dim3(128),0},kind,fn,args});
        return;
    }
    // One dense FP8 M16 tile can load a contiguous K256 panel in one AIU
    // request per operand, halving K-stage barriers versus the K128 path.
    // A complete N-grid wave keeps the CUs occupied while each CTA holds
    // the larger double-buffered panel.
    const bool dense_k256_panel = packed && !segmented && !a4 && !b4 &&
        m>1 && m<=16 && n%64==0 && n/64>=get_num_sms() && k%256==0 &&
        x.stride(0)<=INT_MAX && w.stride(0)<=INT_MAX &&
        aligned(x,16) && aligned(w,16);
    if (dense_k256_panel) {
        const auto fn=fmt::format("aiu_k256_segmented_gemm<{}, 1, false>",output);
        DenseRuntime<BlockArgs>::run({{dim3(n/64,1),dim3(128),0},kind,fn,args});
        return;
    }
    const bool segmented_k256_panel = packed && segmented && !a4 && !b4 &&
        m>1 && m<=48 && n>=5120 && n%64==0 && k%256==0 &&
        (m<=16 || (n>=25600 && k>=6144)) &&
        x.stride(0)<=INT_MAX && w.stride(0)<=INT_MAX &&
        aligned(x,16) && aligned(w,16);
    if (segmented_k256_panel) {
        const int reuse = m<=32 ? 1 : 3;
        const int row_tiles = (int(m)+15)/16;
        const auto fn=fmt::format("aiu_k256_segmented_gemm<{}, {}, true>",output,reuse);
        DenseRuntime<BlockArgs>::run({{dim3(n/64,ceil_div(row_tiles,reuse)),dim3(128),0},kind,fn,args});
        return;
    }
    if (packed && ((m>48 && m<64 && n>=5120 && k>=4096) || mid_m_preparation) && n%64==0 &&
        aligned(x,a4 ? 8 : 16) && aligned(w,b4 ? 8 : 16) && d.is_contiguous() &&
        reinterpret_cast<uintptr_t>(d.data_ptr())%16==0 &&
        (!c || (reinterpret_cast<uintptr_t>(c->data_ptr())%16==0 && c->size(0)==1 &&
                c->data_ptr()!=d.data_ptr()))) {
        prepared_product(x,w,d,c,args,segmented,a4,b4,false);
        return;
    }
    if (packed && m>1 && m<64 && n%64==0 && x.stride(0)<=INT_MAX && w.stride(0)<=INT_MAX &&
        aligned(x,16) && aligned(w,16)) {
        const int row_tiles = (m + 15) / 16;
        // Segmented A leaves a 128-byte hole between K256 chunks. Sharing
        // each B panel across output-row tiles avoids loading it again.
        // Limit reuse by the row CTA count needed to fill one device wave.
        const int cta_rows = std::max(1, int(ceil_div(int64_t(get_num_sms()), n / 64)));
        const int reuse = segmented ? std::max(1, row_tiles / cta_rows) : 1;
        const bool post_mma_copy = m <= 16 && !segmented && !a4 &&
                                   n / 64 >= get_num_sms();
        const auto fn = fmt::format("aiu_narrow_gemm<{}, {}, {}, {}, {}, {}>",
                                    segmented,a4,b4,output,reuse,post_mma_copy);
        DenseRuntime<BlockArgs>::run({{dim3(n/64,ceil_div(row_tiles,reuse)),dim3(128),0},kind,fn,args});
        return;
    }
    if (m>=64 && k>0 && n%64==0 && aligned(x,a4 ? 8 : 16) && aligned(w,b4 ? 8 : 16)) {
        // A separate output is necessary for replay of exceptional scale tiles.
        if (d.is_contiguous() &&
            reinterpret_cast<uintptr_t>(d.data_ptr())%16==0 && (!c || reinterpret_cast<uintptr_t>(c->data_ptr())%16==0) && (!c || (c->size(0)==1 && c->data_ptr()!=d.data_ptr()))) {
            prepared_product(x,w,d,c,args,segmented,a4,b4,!packed);
            return;
        }
    }
    if (packed && m>=64 && n%64==0 && aligned(x,a4 ? 8 : 16) && aligned(w,b4 ? 8 : 16)) {
        const auto fn = fmt::format("tiled_gemm<{}, {}, {}, {}>",segmented,a4,b4,output);
        DenseRuntime<BlockArgs>::run({{dim3(n/64,(m+63)/64),dim3(128),0},kind,fn,args});
        return;
    }
    const bool general_split = !packed && m==1 && k>=512 && k%128==0 && n%16==0 &&
                               aligned(x,a4 ? 2 : 4) && aligned(w,b4 ? 2 : 4);
    const int cols = (split || general_split) ? 16 : 64;
    auto function = general_split ? fmt::format("single_row_gemm<{}, {}, {}, {}, true>",segmented,a4,b4,output)
                  : packed ? (split ? fmt::format("single_row_gemm<{}, {}, {}, {}>",segmented,a4,b4,output)
                                    : fmt::format("packed_gemm<{}, {}, {}, {}, false, {}>",segmented,a4,b4,output,row_bias))
                           : fmt::format("block_gemm<{}, {}, {}, {}>",segmented,a4,b4,output);
    DenseRuntime<BlockArgs>::run({{dim3((n+cols-1)/cols,(m+15)/16),dim3(128),0},kind,function,args});
}

}  // namespace deep_gemm::dense_fused
