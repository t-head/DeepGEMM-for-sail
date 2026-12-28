#pragma once

#include <atomic>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdio>
#include <cstdlib>
#include <tuple>
#include <deep_gemm/common/profiling_interface.cuh>
#include <torch/extension.h>
#include <deep_gemm/impls/mqa_moba_logits_types.cuh>

#include "../../../jit/compiler.hpp"
#include "../../../jit/device_runtime.hpp"

namespace deep_gemm::paged_mqa_moba_logits {

using fp8::KPanel;
using fp8::QPanel;

// Each generated translation unit takes the address of exactly one specialization.
// Geometry, tensor addresses and the stream are per-call launch arguments.
struct PagedMqaMobaLogitsRuntime final : LaunchRuntime<PagedMqaMobaLogitsRuntime> {
    template <typename... Params> struct Args {
        LaunchArgs launch_args;
        std::string entry;
        std::tuple<Params...> params;
    };

    template <class T> static std::string compile_key(const T& args) { return args.entry; }

    template <class T> static std::string generate_impl(const T& args) {
        const char* header = "ppu0015_fp8_fp4_paged_mqa_moba_logits";
        if (args.entry.rfind("decode_fused::", 0) == 0) header = "ppu0015_mqa_moba_decode";
        if (args.entry.rfind("dynamic::", 0) == 0) header = "ppu0015_mqa_moba_dynamic";
        if (args.entry.rfind("split::", 0) == 0) header = "ppu0015_fp8_split_mqa_moba";
        return fmt::format(R"(
#include <deep_gemm/impls/{}.cuh>
namespace deep_gemm::paged_mqa_moba_logits {{
static void __instantiate_kernel() {{
    auto ptr = &{};
    (void)ptr;
}}
}}
)",
                           header, args.entry);
    }

    template <class T>
    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, const T& args) {
        std::apply([&](auto... params) { DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, params...)); },
                   args.params);
    }
};

template <bool Scheduled> static HGCCCompiler& offline_compiler() {
    static HGCCCompiler instance = [] {
        HGCCCompiler cc;
        if constexpr (Scheduled) cc.flags += " -DDG_MOBA_SCHEDULE";
        return cc;
    }();
    return instance;
}

struct ScheduleUnavailable {};

static HGCCCompiler& row_compiler() {
    static HGCCCompiler instance;
    // Configure the offline assembler only for a selected row specialization.
    // Do not hold a C++ static initialization lock across calls into Python.
    static bool ready = false;
    if (!ready) {
        auto configure = pybind11::module_::import("deep_gemm.utils.paged_mqa_moba_logits").attr("configure");
        const auto options =
            configure(instance.get_compiler_path().string(), instance.cache_dir_path.string()).cast<std::string>();
        if (options.empty()) throw ScheduleUnavailable{};
        if (!ready) {
            instance.flags += options;
            ready = true;
        }
    }
    return instance;
}

template <bool Scheduled> struct PagedMqaMobaDispatch {
    template <typename... Params> static void run(const std::string& entry, dim3 grid, dim3 block, Params... params) {
        using Runtime = PagedMqaMobaLogitsRuntime;
        typename Runtime::Args<Params...> args{{grid, block, 0}, entry, {params...}};
        const auto& jit = offline_compiler<Scheduled>();
        auto kernel = jit.template build_cached<Runtime>("ppu0015_fp8_fp4_paged_mqa_moba_logits", args);
        Runtime::launch(kernel, args);
    }

    template <typename... Params>
    static void run_scheduled(const std::string& entry, dim3 grid, dim3 block, Params... params) {
        using Runtime = PagedMqaMobaLogitsRuntime;
        typename Runtime::Args<Params...> args{{grid, block, 0}, entry, {params...}};
        std::shared_ptr<KernelRuntime> kernel;
        auto& jit = row_compiler();
        try {
            kernel = jit.build_cached<Runtime>("ppu0015_mqa_moba_row", args);
        } catch (const DGException&) {
            throw ScheduleUnavailable{};
        }
        Runtime::launch(kernel, args);
    }

    static void clear(void* ptr, int value, size_t bytes, hggcStream_t stream) {
        if (!is_compile_only()) DG_HGGC_RUNTIME_CHECK(hggcMemsetAsync(ptr, value, bytes, stream));
    }

    static void launch_prepare_bf16(const void* q, void* q8, const void* cache, const int* pages, void* keys,
                                    int* positions, int rows, int start, int width, int64_t pitch,
                                    hggcStream_t stream) {
        run("pool<>", rows, 256, q, (unsigned*)q8, positions, start, rows <= 4);
        if (rows > 4) run("pack_keys<>", width / 16, 256, cache, pages, (unsigned*)keys, (start + rows - 1) / 4, pitch);
    }

    static void launch_score_bf16(const void* q8, const void* cache, const int* pages, const void* keys, float* scores,
                                  float* maxima, int rows, int start, int width, int64_t pitch, bool single,
                                  bool grouped, hggcStream_t stream) {
        if (single) {
            // Short contexts need more resident warps. For long rows reuse Q
            // over 2 pages and amortize the query loads and reduction barrier.
            if (width <= 32768)
                run("decode_score<2, 1>", dim3(width / 32, rows), 256, (const unsigned*)q8, cache, pages, scores,
                    maxima, start, width, pitch, grouped);
            else
                run("decode_score<2, 2>", dim3(width / 32, rows), 128, (const unsigned*)q8, cache, pages, scores,
                    maxima, start, width, pitch, grouped);
            return;
        }
        // One warp computes 64 x 64. Adjacent warps share the Q tile.
        dim3 grid((rows + 63) / 64, (width + 511) / 512);
        if (grouped)
            run("score_mma<4, 4, true>", grid, 256, q8, keys, scores, maxima, rows, start, width);
        else
            run("score_mma<4, 4, false>", grid, 256, q8, keys, scores, maxima, rows, start, width);
    }

    static void launch_fp8_prepare(const void* q, void* q8, const void* cache, const int* pages, void* keys,
                                   int* positions, int rows, int start, int width, int64_t pitch, bool force_group,
                                   hggcStream_t stream) {
        // The flag follows the packed panels. Clear it on every graph replay.
        auto slow = reinterpret_cast<unsigned*>((KPanel<false>*)keys + width / 16);
        clear(slow, force_group ? 1 : 0, sizeof(unsigned), stream);
        run("fp8::pool8<false>", rows, 256, q, (QPanel<false>*)q8, positions, start, slow, force_group);
        run("fp8::pack4<false>", width / 16, 256, cache, pages, (KPanel<false>*)keys, (start + rows - 1) / 4, pitch,
            slow);
    }

    static void launch_fp8_score(const void* q8, const void* cache, const int* pages, const void* keys, float* scores,
                                 float* maxima, int rows, int start, int width, int64_t pitch, bool single,
                                 bool grouped, hggcStream_t stream) {
        if (width <= 65536) {
            dim3 small((rows + 127) / 128, width / 64);
            if (grouped)
                run("fp8::score8<1, true, false>", small, 256, (const QPanel<false>*)q8, (const KPanel<false>*)keys,
                    scores, maxima, rows, start, width);
            else
                run("fp8::score8<1, false, false>", small, 256, (const QPanel<false>*)q8, (const KPanel<false>*)keys,
                    scores, maxima, rows, start, width);
            return;
        }
        dim3 grid((rows + 255) / 256, width / 64);
        if (grouped)
            run("fp8::score8<2, true, false>", grid, 256, (const QPanel<false>*)q8, (const KPanel<false>*)keys, scores,
                maxima, rows, start, width);
        else
            run("fp8::score8<2, false, false>", grid, 256, (const QPanel<false>*)q8, (const KPanel<false>*)keys, scores,
                maxima, rows, start, width);
    }

    static void launch_prepare_single(const void* q, void* q8, const void* cache, const int* pages, void* keys,
                                      int* positions, int rows, int start, int width, int64_t pitch, bool force_group,
                                      hggcStream_t stream) {
        // Reuse the same scale-window guard without a residual Q plane.
        auto slow = reinterpret_cast<unsigned*>((KPanel<true>*)keys + width / 16);
        clear(slow, force_group ? 1 : 0, sizeof(unsigned), stream);
        run("fp8::pool8<true>", rows, 256, q, (QPanel<true>*)q8, positions, start, slow, force_group);
        run("fp8::pack4<true>", width / 16, 256, cache, pages, (KPanel<true>*)keys, (start + rows - 1) / 4, pitch,
            slow);
    }

    static void launch_score_single(const void* q8, const void* cache, const int* pages, const void* keys,
                                    float* scores, float* maxima, int rows, int start, int width, int64_t pitch,
                                    bool separate, bool grouped, hggcStream_t stream) {
        dim3 grid((rows + 255) / 256, width / 64);
        if (separate) {
            if (grouped)
                run("fp8::score8<2, true, true, true>", grid, 256, (const QPanel<true>*)q8, (const KPanel<true>*)keys,
                    scores, maxima, rows, start, width);
            else
                run("fp8::score8<2, false, true, true>", grid, 256, (const QPanel<true>*)q8, (const KPanel<true>*)keys,
                    scores, maxima, rows, start, width);
            return;
        }
        if (grouped)
            run("fp8::score8<2, true, true>", grid, 256, (const QPanel<true>*)q8, (const KPanel<true>*)keys, scores,
                maxima, rows, start, width);
        else
            run("fp8::score8<2, false, true>", grid, 256, (const QPanel<true>*)q8, (const KPanel<true>*)keys, scores,
                maxima, rows, start, width);
    }

    template <bool Row>
    static void pipe_prepare(const void* q, void* q8, const void* cache, const int* pages, void* keys, int* positions,
                             int rows, int start, int width, int64_t pitch, bool force_group, hggcStream_t stream) {
        // Both layouts have the same capacity and share the explicit-scale guard.
        auto slow = reinterpret_cast<unsigned*>((KPanel<true>*)keys + width / 16);
        clear(slow, force_group ? 1 : 0, sizeof(unsigned), stream);
        if (!force_group && (uintptr_t(q) & 7u) == 0)
            run(fmt::format("fp8::pool_vec<{}>", Row), Row ? rows : (rows + 3) / 4, Row ? 64 : 256, q,
                (QPanel<true>*)q8, positions, start, slow, rows);
        else
            run("fp8::pool8<true>", rows, 256, q, (QPanel<true>*)q8, positions, start, slow, force_group);
        if constexpr (Row) {
            if (((uintptr_t(cache) | uintptr_t(pitch)) & 15u) == 0) {
                run(fmt::format("fp8::gather_mx_page<{}>", Row), width / 16, 32, cache, pages, (KPanel<true>*)keys,
                    (start + rows - 1) / 4, pitch, slow);
                return;
            }
        }
        run(fmt::format("fp8::pack4<true, {}>", Row), width / 16, 256, cache, pages, (KPanel<true>*)keys,
            (start + rows - 1) / 4, pitch, slow);
    }

    static void launch_prepare_pipeline(const void* q, void* q8, const void* cache, const int* pages, void* keys,
                                        int* positions, int rows, int start, int width, int64_t pitch, bool force_group,
                                        hggcStream_t stream) {
        pipe_prepare<false>(q, q8, cache, pages, keys, positions, rows, start, width, pitch, force_group, stream);
    }

    static void launch_prepare_row(const void* q, void* q8, const void* cache, const int* pages, void* keys,
                                   int* positions, int rows, int start, int width, int64_t pitch, bool force_group,
                                   hggcStream_t stream) {
        if (force_group || (uintptr_t(q) & 7u) || ((uintptr_t(cache) | uintptr_t(pitch)) & 15u)) {
            pipe_prepare<true>(q, q8, cache, pages, keys, positions, rows, start, width, pitch, force_group, stream);
            return;
        }
        auto k = static_cast<KPanel<true>*>(keys);
        clear(k + width / 16, 0, sizeof(unsigned), stream);
        if (width >= 131072)
            run("fp8::prepare_joint<true>", (rows + 1) / 2 + width / 64, 128, q, (QPanel<true>*)q8, positions, cache,
                pages, k, rows, width, pitch, start);
        else
            run("fp8::prepare_joint<false>", rows + width / 32, 64, q, (QPanel<true>*)q8, positions, cache, pages, k,
                rows, width, pitch, start);
    }

    static void launch_score_pipeline(const void* q8, const void* cache, const int* pages, const void* keys,
                                      float* scores, float* maxima, int rows, int start, int width, int64_t pitch,
                                      bool separate, bool grouped, hggcStream_t stream) {
        if (rows < 128 || separate) {
            launch_score_single(q8, cache, pages, keys, scores, maxima, rows, start, width, pitch, separate, grouped,
                                stream);
            return;
        }
        auto q = static_cast<const QPanel<true>*>(q8);
        auto k = static_cast<const KPanel<true>*>(keys);
        int stripes = (rows + 255) / 256;
        dim3 hot(width / 64, stripes), cold(stripes, std::min(width / 64, (256 + stripes - 1) / stripes));
        if (grouped) {
            run("fp8::score_pipe<true>", hot, 256, q, k, scores, maxima, rows, start, width);
            run("fp8::score8<2, true, true, false, true>", cold, 256, q, k, scores, maxima, rows, start, width);
        } else {
            run("fp8::score_pipe<false>", hot, 256, q, k, scores, maxima, rows, start, width);
            run("fp8::score8<2, false, true, false, true>", cold, 256, q, k, scores, maxima, rows, start, width);
        }
    }

    static void launch_topk(const float* scores, const float* peaks, int* ids, int rows, int start, int width,
                            bool grouped, hggcStream_t stream, void* work) {
        if (width <= 1024) {
            run("short_select<256, 4>", rows, 256, scores, ids, start, width);
        } else if (width <= 2048) {
            run("short_select<512, 4>", rows, 512, scores, ids, start, width);
        } else if (width <= 4096) {
            run("short_select<512, 8>", rows, 512, scores, ids, start, width);
        } else if (width <= 8192) {
            run("short_select<512, 16>", rows, 512, scores, ids, start, width);
        } else if (width <= 16384 && rows > 8) {
            run("short_select<1024, 16>", rows, 1024, scores, ids, start, width);
        } else if (grouped && rows >= 128 && width <= 32768) {
            run("local_top<512>", rows, 512, scores, peaks, ids, width, start);
        } else if (grouped && start >= 511 * 64) {
            Buffer* b = (Buffer*)work;
            // Extra atomics to split the last bin only pay off for long
            // decode. Keep short queries and the prefill gather unchanged.
            auto collect = [&](auto extend) {
                constexpr bool Extend = decltype(extend)::value;
                if (rows >= 128) {
                    run("row_bound<>", rows, 256, peaks, b, width, start);
                } else {
                    clear(b, 0, rows * sizeof(Buffer), stream);
                    int parts = rows < 32 ? (width + 8191) / 8192 : (width + 32767) / 32768;
                    run(fmt::format("histogram<{}>", Extend), dim3(parts, rows), 256, peaks, b, width, start);
                    run(fmt::format("bound<{}>", Extend), rows, 256, b);
                }
                if (rows > 32)
                    run("gather_rows<>", dim3((width + 32767) / 32768, rows), 256, scores, peaks, b, width, start);
                else
                    run(fmt::format("gather<{}>", Extend), dim3((width + 1023) / 1024, rows), 256, scores, peaks, b,
                        width, start);
            };
            if (rows <= 4 && width > 65536)
                collect(std::true_type{});
            else
                collect(std::false_type{});
            run("finalize<>", rows, 256, scores, b, ids, width, start);
        } else {
            run("select_blocks<>", rows, 256, scores, ids, width, start);
        }
    }

    static void launch_fused_topk(const float* scores, const float* peaks, int* ids, int rows, int start, int width,
                                  bool grouped, hggcStream_t stream, void* work) {
        if (rows >= 128 && width > 4096 && width <= 16384 && start >= 4096) {
            if (width <= 8192)
                run("medium_select<512, 16>", rows, 512, scores, ids, start, width);
            else
                run("medium_select<1024, 16>", rows, 1024, scores, ids, start, width);
        } else if (grouped && rows >= 128 && width > 16384 && start >= 511 * 64) {
            Buffer* b = static_cast<Buffer*>(work);
            run("peak_bound<>", rows, (width > 131072 ? 512 : 256), peaks, b, width, start);
            if (width <= 65536)
                run("collect_candidates<768, 512>", dim3((width + 12287) / 12288, rows), 256, scores, peaks, b, width,
                    start);
            else
                run("collect_candidates<2048, 512>", dim3((width + 32767) / 32768, rows), 256, scores, peaks, b, width,
                    start);
            run("finalize<>", rows, 256, scores, b, ids, width, start);
        } else {
            launch_topk(scores, peaks, ids, rows, start, width, grouped, stream, work);
        }
    }

    static void compact_score(const void* q8, const void* keys, void* code, float* peaks, int rows, int start,
                              int width, hggcStream_t stream) {
        auto* q = static_cast<const QPanel<true>*>(q8);
        auto* k = static_cast<const KPanel<true>*>(keys);
        auto* dst = static_cast<float*>(code);
        int stripes = (rows + 255) / 256;
        dim3 hot(width / 64, stripes), cold(stripes, std::min(width / 64, (256 + stripes - 1) / stripes));
        if (width > 16384 && start >= 511 * 64) {
            run("fp8::score_pipe<true, true, true>", hot, 256, q, k, dst, peaks, rows, start, width);
            run("fp8::score8<2, true, true, false, true, true, true>", cold, 256, q, k, dst, peaks, rows, start, width);
        } else {
            run("fp8::score_pipe<false, true, true>", hot, 256, q, k, dst, peaks, rows, start, width);
            run("fp8::score8<2, false, true, false, true, true, true>", cold, 256, q, k, dst, peaks, rows, start,
                width);
        }
    }

    // Launch only complete query tiles and always-visible K panels here.
    // Keep the causal fringe, unaligned shapes and the graph-safe scale
    // fallback on separate launches.
    static void interleaved_score(const void* q8, const void* keys, void* code, float* peaks, int rows, int start,
                                  int width, hggcStream_t stream) {
        auto* q = static_cast<const QPanel<true>*>(q8);
        auto* k = static_cast<const KPanel<true>*>(keys);
        auto* dst = static_cast<float*>(code);
        int stripes = (rows + 255) / 256;
        constexpr int H = 4;
        int panels = start / 256; // 64 cache entries per panel, 4 tokens per entry
        if (rows % 512 == 0 && width > 131072)
            run("fp8::score_interleaved<1, false, 32>", dim3(panels, rows / 512), 32, q, k, dst, peaks, rows, width);
        else if (rows % 1024 == 0)
            run("fp8::score_interleaved<2, false, 32>", dim3(panels, rows / 1024), 64, q, k, dst, peaks, rows, width);
        else if (rows % 512 == 0)
            run("fp8::score_interleaved<2, false, 16>", dim3(panels, rows / 512), 64, q, k, dst, peaks, rows, width);
        else {
            dim3 grid(panels, (rows + 767) / 768);
            run("fp8::score_interleaved<2, true, 16>", grid, 64, q, k, dst, peaks, rows, width);
        }
        if (width / 64 > panels)
            run(fmt::format("fp8::score_pipe<true, true, true, true, {}>", H), dim3(width / 64 - panels, stripes), 256,
                q, k, dst, peaks, rows, start, width);
        dim3 cold(stripes, std::min(width / 64, (256 + stripes - 1) / stripes));
        run(fmt::format("fp8::score8<2, true, true, false, true, true, true, {}>", H), cold, 256, q, k, dst, peaks,
            rows, start, width);
    }

    static bool use_interleaved(int rows, int start, int width) {
        return rows >= 512 && rows % 16 == 0 && start >= 65536 && width > 16384;
    }

    static constexpr int PeakRows = 4;
    using Detail = const PagedMqaMobaLogitsArguments*;

    template <int H = 0>
    static void compact_top(const void* q8, const void* keys, const void* code, const float* peaks, int* ids,
                            void* work, int rows, int start, int width, hggcStream_t stream, Detail detail) {
        auto* q = static_cast<const QPanel<true>*>(q8);
        auto* k = static_cast<const KPanel<true>*>(keys);
        auto* x = static_cast<const uint16_t*>(code);
        auto* b = static_cast<Buffer*>(work);
        if (width > 16384 && start >= 511 * 64) {
            if constexpr (H > 0) {
                // All peaks contribute to the initial cutoff. Keep 256 threads
                // per row so the same warp can compact more than one group.
                if (width <= 32768)
                    run(fmt::format("compact::select_groups<8, 256, {}, true>", H), rows, 256, x, peaks, b, ids, width,
                        start);
                else if (width <= 65536)
                    run(fmt::format("compact::select_groups<16, 256, {}, true>", H), rows, 256, x, peaks, b, ids, width,
                        start);
                else if (width <= 131072)
                    run(fmt::format("compact::select_groups<32, 256, {}, true>", H), rows, 256, x, peaks, b, ids, width,
                        start);
                else
                    run(fmt::format("compact::select_groups<64, 256, {}, true>", H), rows, 256, x, peaks, b, ids, width,
                        start);
            } else if (width <= 32768)
                run(fmt::format("compact::select_groups<8, 256, {}>", H), rows, 256, x, peaks, b, ids, width, start);
            else if (width <= 65536)
                run(fmt::format("compact::select_groups<8, 512, {}>", H), rows, 512, x, peaks, b, ids, width, start);
            else if (width <= 131072)
                run(fmt::format("compact::select_groups<16, 512, {}>", H), rows, 512, x, peaks, b, ids, width, start);
            else
                run(fmt::format("compact::select_groups<16, 1024, {}>", H), rows, 1024, x, peaks, b, ids, width, start);
            run("compact::partition<true>", rows, 256, x, b, ids, width, start);
        } else if (width <= 1024) {
            run("compact::medium<4, 256>", rows, 256, q, k, x, b, ids, width, start);
        } else if (width <= 2048) {
            run("compact::medium<8, 256>", rows, 256, q, k, x, b, ids, width, start);
        } else if (width <= 4096) {
            run("compact::medium<8, 512>", rows, 512, q, k, x, b, ids, width, start);
        } else if (width <= 8192) {
            run("compact::medium<16, 512>", rows, 512, q, k, x, b, ids, width, start);
        } else if (width <= 16384) {
            run("compact::medium<16, 1024>", rows, 1024, q, k, x, b, ids, width, start);
        } else {
            run("compact::partition<false>", rows, 256, x, b, ids, width, start);
        }
        if (width <= 2048) return;
        if (detail) return refine_cut(detail, q, k, b, ids, rows, start, width);
        if (width <= 4096)
            run("compact::resolve<>", rows, 32, q, k, b, ids, width);
        else
            run("compact::resolve<>", rows, 64, q, k, b, ids, width);
        run(fmt::format("compact::overflow<{}>", (H > 0)), std::min(rows, 128), 256, q, k, x, b, ids, rows, width,
            start);
    }

    static void launch_rotated_score(const void* q8, const void* keys, void* code, float* peaks, int rows, int start,
                                     int width, hggcStream_t stream) {
        if (use_interleaved(rows, start, width))
            interleaved_score(q8, keys, code, peaks, rows, start, width, stream);
        else
            compact_score(q8, keys, code, peaks, rows, start, width, stream);
    }

    static void launch_rotated_topk(const void* q8, const void* keys, const void* code, const float* peaks, int* ids,
                                    void* work, int rows, int start, int width, hggcStream_t stream, Detail detail) {
        if (use_interleaved(rows, start, width))
            compact_top<PeakRows>(q8, keys, code, peaks, ids, work, rows, start, width, stream, detail);
        else
            compact_top<>(q8, keys, code, peaks, ids, work, rows, start, width, stream, detail);
    }

    // In this range the 16-bit row allocation already exists. For these
    // aligned widths the detail read and replay cost outweigh page pruning.
    static constexpr int RowKeyLimit = 12288;

    static bool compact_append(int rows, int start, int width) {
        return Scheduled && rows == 4096 && width > RowKeyLimit && width <= 15360 && width % 1024 == 0 &&
               start == 4 * width - rows;
    }

    // A full shard and an aligned append share the same rectangular score grid.
    static bool aligned_row_grid(int rows, int start, int width) {
        return Scheduled && rows == 4096 && width % 1024 == 0 &&
               (start == 4 * width - rows || start == 4 * width);
    }

    // Above 64K, scan the page summaries for a short aligned append.
    // A warp can reuse one 64-key stripe over all complete Q panels.
    // Larger tiles keep the split-warp schedule.
    static bool single_stripe_append(int rows, int start, int width) {
        return width > 16384 && rows >= 32 && rows < 512 && rows % 16 == 0 && start + rows == 4 * width;
    }

    template <bool RowMajor, bool Dynamic = false>
    static void launch_vector_pipe(const void* q8, const void* keys, void* out, float* peaks, int rows, int start,
                                   int width, hggcStream_t stream) {
        auto q = static_cast<const QPanel<true>*>(q8);
        auto k = static_cast<const KPanel<true>*>(keys);
        auto dst = static_cast<float*>(out);
        int panels = start / 256, stripes = (rows + 255) / 256;
        auto interior = [&](auto reuse) {
            constexpr int N = decltype(reuse)::value;
            dim3 grid(panels, (rows + N * 16 - 1) / (N * 16));
            run(fmt::format("compact::vector_interior<{}, 208, {}>", N, RowMajor ? 4 : 0), grid, 32, q, k, dst, peaks,
                rows, start, width);
        };
        // A rectangular producer may include keys after the valid prefix.
        // select_vector masks these before resolving any candidate.
        if (RowMajor && !Dynamic && single_stripe_append(rows, start, width)) {
            // Reuse=0 rotates the first Q panel across K stripes, even
            // for odd panel counts, without a new JIT entry per length.
            // The 208-register limit causes spills in the rotating loop.
            // Keep the smaller allocation on short grids. Wider grids have
            // enough independent stripes to amortize the larger allocation.
            run(width <= 65536 ? "compact::vector_interior<0, 216, 4, 1, 1>"
                               : "compact::vector_interior<0, 232, 4, 1, 1>",
                width / 64, 32, q, k, dst, peaks, rows, start, width);
        } else if (RowMajor && rows % 512 == 0 && width >= 16384) {
            // The embedded K32-scale loop covers up to 16384 pages of 16
            // keys. Only a full, aligned tile can use its fixed Q geometry.
            const bool aligned = !Dynamic && aligned_row_grid(rows, start, width);
            const int units = aligned ? width / 1024 : 0;
            const bool fill_wave = units >= 20 && units <= 22;
            const bool compact_tail = units >= 27 && units <= 29;
            auto score_rows = [&](auto reuse) {
                constexpr int N = decltype(reuse)::value;
                int tiles = (width / 64) * (rows / (16 * N));
                constexpr int warps = (Scheduled ? N == 256 : N >= 128) ? 16 : 8;
                // M890P can keep 39 * 16 independent warps resident. Give
                // a partial last wave shorter intervals. Width is a multiple
                // of 128, so tiles is even and each split adds two slots.
                constexpr int wave = 39 * 16;
                int split = tiles % wave;
                // If three parts would enter a third wave, leave the tile
                // whole to avoid expanding K twice more. Long loops amortize
                // that cost for longer on grids covering several waves.
                int limit = (N == 256 && tiles >= 2 * wave) ? 5 * wave / 6 : 2 * wave / 3;
                if (split > limit) split = 0;
                // Splitting one tile three ways adds two independent warps.
                if (fill_wave) split = (wave - tiles % wave) / 2;
                if (compact_tail) split = 0;
                // At 64K and 128K each request can leave 512 full K tiles.
                // Split just the tail so the heavy warps finish together.
                if (Scheduled && !Dynamic && tiles == 512 && (width == 16384 || width == 32768))
                    split = 200;
                if (Scheduled && !Dynamic && rows == 512 && tiles >= 256 && tiles <= 384)
                    split = tiles <= 312 ? (312 - tiles) / 2 : tiles - 312;
                // Round the total up or down to a full CTA. This can require
                // splitting a few tiles even when the preferred split is 0.
                split -= (tiles + 2 * split) % warps / 2;
                if (split < 0) split += warps / 2;
                // Preserve the split count and all panel boundaries. On an
                // aligned N=256 grid distribute the same warps over twice
                // as many CTAs to shorten the last wave.
                int launch_warps = Scheduled && N == 256 && aligned ? 8 : warps;
                int blocks = (tiles + 2 * split) / launch_warps;
                // The schedule decodes the optional XOR mask before the
                // compiler's split arithmetic. All other shapes retain their
                // original panel order. The split count never exceeds 624.
                if constexpr (Scheduled && (N == 64 || N == 128 || N == 256)) {
                    int mask = N - 1;
                    if (units) {
                        if (N == 64 || (N == 256 && units <= 39))
                            mask = 31;
                        else if (N == 128 && units <= 19)
                            mask = 7;
                        else
                            mask = 63;
                    }
                    if (!Dynamic && tiles == 512 && (width == 16384 || width == 32768))
                        mask = N == 64 ? 7 : 31;
                    // The explicit-scale flag at bit 24 sits above the XOR mask.
                    split |= (mask << 16) | (aligned ? (1 << 24) : 0);
                }
                if constexpr (Scheduled)
                    run_scheduled(fmt::format("compact::vector_interior<{}, 232, 4, 3, 1>", N), blocks,
                                  launch_warps * 32, q, k, dst, peaks, rows, split, width);
                else
                    run(fmt::format("compact::vector_interior<{}, 208, 4, 3, 2>", N), blocks, warps * 32, q, k, dst,
                        peaks, rows, split, width);
            };
            // Above 256K there are enough K tiles to reuse across the entire
            // subbatch. On shorter sequences keep more tasks in flight.
            if (Scheduled && !Dynamic && rows == 1024 && width == 16384)
                score_rows(std::integral_constant<int, 32>{});
            else if (Scheduled && !Dynamic && rows == 4096 && width == 16384)
                score_rows(std::integral_constant<int, 128>{});
            else if (fill_wave || compact_tail)
                score_rows(std::integral_constant<int, 64>{});
            else if ((units >= 33 && units <= 39) || (units >= 46 && units <= 52) || units >= 59)
                score_rows(std::integral_constant<int, 256>{});
            else if (width > 65536 && rows == 3584)
                score_rows(std::integral_constant<int, 224>{});
            else if (width > 65536 && rows == 3072)
                score_rows(std::integral_constant<int, 192>{});
            else if (width > 65536 && rows == 2560)
                score_rows(std::integral_constant<int, 160>{});
            else if (width > 65536 && rows == 1536)
                score_rows(std::integral_constant<int, 96>{});
            else if (rows % 1024)
                score_rows(std::integral_constant<int, 32>{});
            else if (rows % 2048 || width <= 16384)
                score_rows(std::integral_constant<int, 64>{});
            else if (rows == 2048 || width <= 65536)
                score_rows(std::integral_constant<int, 128>{});
            else
                score_rows(std::integral_constant<int, 256>{});
            if (Dynamic || aligned) return;
        } else {
            if (rows % 512)
                run(fmt::format("compact::vector_interior<0, 224, {}>", RowMajor ? 4 : 0),
                    dim3(panels, (rows + 511) / 512), 32, q, k, dst, peaks, rows, start, width);
            else if (width <= 32768 || rows % 1024)
                interior(std::integral_constant<int, 32>{});
            else
                interior(std::integral_constant<int, 64>{});
            if (width / 64 > panels)
                run(fmt::format("compact::vector_writers<{}>", RowMajor ? 4 : 0),
                    dim3(width / 64 - panels, (rows + 127) / 128), 64, q, k, dst, peaks, rows, start, width);
        }
        // Explicit scales are handled by the complementary full-grid kernel.
        dim3 cold(stripes, std::min(width / 64, (256 + stripes - 1) / stripes));
        run(fmt::format("fp8::score8<2, true, true, false, true, true, true, {}>",
                        RowMajor ? -fp8::RowWindow : -fp8::StripedWindow),
            cold, 256, q, k, dst, peaks, rows, start, width);
    }

    // Only the fixed, single-slab selector has untagged, request-local
    // IDs here. The original page table stays valid until the plan returns.
    static void refine_cut(Detail detail, const void* q, const void* k, void* work, int* ids,
                           int rows, int start, int width) {
        // Small grids need more warps per row to overlap sparse K reads.
        // With many independent queries, reuse each loaded Q across more keys.
        int threads = rows <= 128 ? 256 : rows <= 512 && width >= 2048 ? 128 : 64;
        if (rows >= 2048 && width <= 65536) threads = 32;
        run(threads >= 128 ? "compact::precise_finish<4>" : "compact::precise_finish<>", rows, threads,
            static_cast<const QPanel<true>*>(q), static_cast<const KPanel<true>*>(k),
            static_cast<Buffer*>(work), ids, width, start,
            static_cast<const uint8_t*>(detail->fused_kv_cache), detail->block_table, detail->pitch);
    }

    template <bool Fast = false>
    static void launch_vector_top(const void* q8, const void* keys, const void* out, const float* peaks, int* ids,
                                  void* work, int rows, int start, int width, hggcStream_t stream, Detail detail = nullptr) {
        auto q = static_cast<const QPanel<true>*>(q8);
        auto k = static_cast<const KPanel<true>*>(keys);
        auto* x = static_cast<const uint16_t*>(out);
        auto* b = static_cast<Buffer*>(work);
        // Specialize the last partial 1024-page group as well as full widths.
        // Fall back to a bounds-checked selector for early tiles in long appends.
        int groups = (width + 16383) / 16384;
        if (start / 4 >= (groups - 1) * 16384) {
            // The scheduled selector amortizes peak staging at six groups.
            constexpr int pair_limit = Scheduled && Fast ? 5 : 8;
            const int fan = groups <= 4 ? 1 : groups <= pair_limit ? 2 : 4;
            const int threads = Fast ? 128 : 256;
            if (Scheduled && Fast && groups == 16)
                run("compact::select_vector<64, 4, 4, true, true, false, false, false, false, int, true>",
                    rows, 256, x, peaks, b, ids, width, start);
            else
                run(fmt::format("compact::select_vector<{}, {}, 4, true, {}>", 4 * groups, fan, Fast),
                    rows, threads, x, peaks, b, ids, width, start);
        } else {
            const int items = groups > 8 ? 64 : groups > 4 ? 32 : groups > 2 ? 16 : 8;
            run(fmt::format("compact::select_vector<{}, {}, 4>", items, std::max(1, items / 16)), rows, 256, x,
                peaks, b, ids, width, start);
        }
        if (detail) return refine_cut(detail, q, k, b, ids, rows, start, width);
        finish_vector<Fast>(q, k, b, ids, rows, start, width);
    }

    template <bool Fast>
    static void finish_vector(const QPanel<true>* q, const KPanel<true>* k, Buffer* b, int* ids, int rows, int start,
                              int width) {
        const bool full = start == 4 * width;
        if constexpr (Fast) {
            if (width >= 16384 && aligned_row_grid(rows, start, width)) {
                // The last group has at least 1024 keys. Every row ran a
                // compact, aligned selector and has a valid overflow marker.
                if (width <= 65536) {
                    run("compact::paired_finish<>", rows, 32, q, k, b, ids, width, start);
                } else {
                    // One warp resolves normal boundaries. Preserve four
                    // warps per row for large or clipped candidate lists.
                    run("compact::paired_finish<true>", rows, 32, q, k, b, ids, width, start);
                    run(full ? "compact::wide_stream<2, true>" : "compact::wide_stream<2>", rows / 2, 128,
                        q, k, b, ids, width, start);
                }
                return;
            }
            // Keep four warps for long rows that may require a streaming merge.
            run(full ? "compact::window_fallback<true, true>" : "compact::window_fallback<true>", rows,
                width <= 65536 ? 32 : 128, q, k, b, ids, width, start);
            return;
        }
        run("compact::window_fallback<>", rows, 256, q, k, b, ids, width, start);
        run("compact::resolve<>", rows, 64, q, k, b, ids, width);
    }

    // The rolling workspace and the key tiles are identical to vector_pipe.
    // The compact vector loop can mask its final 1024-page group. A tile
    // spanning more padding than that uses the original bounded reader.
    static bool row_peaks(int start, int width) { return width >= 16384 && start / 4 >= ((width - 1) / 16384) * 16384; }

    static void launch_row_short_score(const void* q8, const void* keys, void* code, float* peaks, int rows, int start,
                                       int width, hggcStream_t stream) {
        const bool aligned = rows == 4096 && width % 1024 == 0 && start == 4 * width - rows;
        if (rows % 512 || (width > 8192 && !(aligned && width <= 15360))) {
            launch_rotated_score(q8, keys, code, peaks, rows, start, width, stream);
            return;
        }
        auto q = static_cast<const QPanel<true>*>(q8);
        auto k = static_cast<const KPanel<true>*>(keys);
        auto dst = static_cast<unsigned short*>(code);
        if (Scheduled && aligned && width >= 1024 && width <= 15360) {
            // The final four-bit XOR is confined to a 64-key causal step.
            // Four-panel groups serve shared or packed-page loops. The
            // private two-panel loop balances shorter intervals more closely.
            struct Tile {
                int warps, parts, shift, mask;
            };

            constexpr Tile plans[] = {{4, 32, 0, 0}, {8, 22, 0, 0}, {8, 14, 1, 3}, {8, 10, 1, 7}, {8, 8, 1, 3},
                                      {4, 6, 1, 3},  {8, 5, 0, 3},  {8, 5, 0, 3},  {8, 4, 1, 7},  {8, 4, 1, 15},
                                      {8, 7, 1, 15}, {8, 3, 1, 7},  {8, 3, 1, 15}, {8, 5, 1, 15}, {8, 5, 1, 15}};
            const auto t = plans[width / 1024 - 1];
            const int step = (width == 6144 || width > RowKeyLimit) ? 4 : 2;
            const int groups = (width == 1024 ? 128 : 256) / step;
            const int span = (groups / t.parts) * step + (groups % t.parts) * 4096 + (t.shift << 20);
            const int offset = (256 - width / 4) * 65536;
            if (width == 6144) {
                const int layout = offset + t.parts * 256 + t.mask;
                run_scheduled("compact::shared_rows<>", dim3(width / 64, (t.parts + 3) / 4), 128, q, k, dst, span,
                              layout, width);
            } else {
                const int layout = offset + t.warps * 256 + t.mask;
                const dim3 grid(width / (64 * t.warps), t.parts);
                if (compact_append(rows, start, width)) {
                    // The negative offset distinguishes this row grid from
                    // a normal N=32 launch, whose split count is nonnegative.
                    run_scheduled("compact::vector_interior<32, 232, 4, 3, 1>", grid, 32 * t.warps, q, k,
                                  static_cast<float*>(code), peaks, span, layout, width);
                } else {
                    run_scheduled("compact::raw_rows<0, 232, 1, true>", grid, 32 * t.warps, q, k, dst, span, layout,
                                  width);
                }
            }
            return;
        }
        // Keep a complete block even for partially filled / unaligned calls.
        if (aligned && width == 3072)
            run("compact::raw_rows<8, 232, 1, true, 8>", dim3(width / 512, rows / 128), 256, q, k, dst, rows, start,
                width);
        else if (aligned && (width == 5120 || width == 15360))
            run("compact::raw_rows<32, 232, 1, true, 4>", dim3(width / 256, rows / 512), 128, q, k, dst, rows, start,
                width);
        else if (aligned && (width == 6144 || width == 7168 || width == 11264))
            run("compact::raw_rows<16, 232, 1, true, 16>", dim3(width / 1024, rows / 256), 512, q, k, dst, rows, start,
                width);
        else if (aligned && (width == 9216 || width == 13312 || width == 14336))
            run("compact::raw_rows<32, 232, 1, true, 16>", dim3(width / 1024, rows / 512), 512, q, k, dst, rows, start,
                width);
        else if (aligned && width == 10240)
            run("compact::raw_rows<64, 232, 1, true, 8>", dim3(width / 512, rows / 1024), 256, q, k, dst, rows, start,
                width);
        else if (aligned && width == 12288)
            run("compact::raw_rows<16, 232, 1, true, 8>", dim3(width / 512, rows / 256), 256, q, k, dst, rows, start,
                width);
        else if (width == 1024)
            run("compact::raw_rows<4, 232, 8, false, 4, true>", dim3(width / 256, rows / 64), 128, q, k, dst, rows,
                start, width);
        else if (rows <= 2048 && start + rows == 4 * width && width % 1024 == 0 &&
                 (width == 2048 || width >= 4096) && width * rows <= (8 << 20)) {
            // Short rectangular appends otherwise leave as few as two CTAs.
            // Reuse each K stripe over 4, 8 or 16 Q panels to keep roughly
            // 32-64 CTAs in the grid. The same cold pass handles explicit scales.
            const int panels = width * rows <= (2 << 20) ? 4 : width * rows <= (4 << 20) ? 8 : 16;
            run(fmt::format("compact::raw_rows<{}, 232, 1, true, 8>", panels),
                dim3(width / 512, rows / (16 * panels)), 256, q, k, dst, rows, start, width);
        } else if (width == 2048)
            run("compact::raw_rows<16, 232, 1, true, 16>", dim3(width / 1024, rows / 256), 512, q, k, dst, rows, start,
                width);
        else if (width == 4096)
            run("compact::raw_rows<32, 232, 1, true, 16>", dim3(width / 1024, rows / 512), 512, q, k, dst, rows, start,
                width);
        else if (width == 8192 && rows % 1024 == 0)
            run("compact::raw_rows<64, 232, 1, true, 16>", dim3(width / 1024, rows / 1024), 512, q, k, dst, rows, start,
                width);
        else if (width <= 2048)
            run("compact::raw_rows<4, 232, 8, false>", dim3(width / 64, rows / 64), 32, q, k, dst, rows, start, width);
        else if (width <= 4096)
            run("compact::raw_rows<8, 240, 1, true>", dim3(width / 64, rows / 128), 32, q, k, dst, rows, start, width);
        else
            run("compact::raw_rows<32, 240, 1, true>", dim3(width / 64, rows / 512), 32, q, k, dst, rows, start, width);
        int stripes = rows / 256;
        dim3 cold(stripes, std::min(width / 64, (256 + stripes - 1) / stripes));
        run("fp8::score8<2, false, true, false, true, true, true>", cold, 256, q, k, static_cast<float*>(code), peaks,
            rows, start, width);
    }

    static void launch_row_score(const void* q8, const void* keys, void* out, float* peaks, int rows, int start,
                                 int width, hggcStream_t stream) {
        if (row_peaks(start, width))
            launch_vector_pipe<true>(q8, keys, out, peaks, rows, start, width, stream);
        else
            launch_vector_pipe<false>(q8, keys, out, peaks, rows, start, width, stream);
    }

    static void launch_row_topk(const void* q8, const void* keys, const void* out, const float* peaks, int* ids,
                                void* work, int rows, int start, int width, hggcStream_t stream, Detail detail = nullptr) {
        if (row_peaks(start, width))
            launch_vector_top<true>(q8, keys, out, peaks, ids, work, rows, start, width, stream, detail);
        else
            launch_vector_top<false>(q8, keys, out, peaks, ids, work, rows, start, width, stream, detail);
    }

    static void launch_row_short_topk(const void* q8, const void* keys, const void* code, const float* peaks, int* ids,
                                      void* work, int rows, int start, int width, hggcStream_t stream, Detail detail = nullptr) {
        if (compact_append(rows, start, width)) {
            // Keep the short pilot and detail loads private to 52K-60K.
            // At 64K the same four-item selector uses read-only loads.
            auto b = static_cast<Buffer*>(work);
            run("compact::select_vector<4, 1, 4, true, true, true>", rows, 128, static_cast<const uint16_t*>(code),
                peaks, b, ids, width, start);
            if (detail) return refine_cut(detail, q8, keys, work, ids, rows, start, width);
            run("compact::paired_finish<>", rows, 32, static_cast<const QPanel<true>*>(q8),
                static_cast<const KPanel<true>*>(keys), b, ids, width, start);
            return;
        }
        const bool aligned = Scheduled && rows == 4096 && width % 1024 == 0 && start == 4 * width - rows;
        auto q = static_cast<const QPanel<true>*>(q8);
        auto k = static_cast<const KPanel<true>*>(keys);
        auto x = static_cast<const uint16_t*>(code);
        auto b = static_cast<Buffer*>(work);
        if (aligned && width <= RowKeyLimit) {
            if (width == 1024) {
                if (detail) {
                    run("compact::medium<16, 64, true, true, false, true>", 2048, 64, q, k, x, b, ids, width, start);
                    return refine_cut(detail, q, k, b, ids, rows, start, width);
                }
                // The two selector warps also resolve the cutoff bin.
                run("compact::medium<16, 64, true, true>", 2048, 64, q, k, x, b, ids, width, start);
                return;
            }
            // One mask per lane. Retain the 28-item specialization at 28K.
            const int items = width == 7168 ? 28 : 32;
            const int threads = width / items;
            run_scheduled(fmt::format("compact::medium<{}, {}, true, true>", items, threads), rows, threads, q, k, x,
                          b, ids, width, start);
            if (detail) return refine_cut(detail, q8, keys, work, ids, rows, start, width);
            run("compact::paired_finish<>", rows, 32, q, k, b, ids, width, start);
            return;
        }
        // A causal tile of up to 4096 rows has at most 1024 unseen keys inside
        // its rounded *local* span. Keep the allocation pitch for reads
        // and exact replay, but specialize the histogram and reservations
        // to that span. The unswizzled score producer writes adjacent pairs.
        const int span = (start + rows) / 4;
        if (Scheduled && rows >= 128 && rows <= 4096 && rows % 16 == 0 && ((start + rows) & 4095) == 0 &&
            span <= width && width <= 16384 && (span > 1024 || start == 0 || start >= 2048)) {
            if (span == 1024) {
                if (detail) {
                    run("compact::medium<16, 64, true, true, true, true>", start ? rows : 2048,
                        64, q, k, x, b, ids, width, start);
                    return refine_cut(detail, q, k, b, ids, rows, start, width);
                }
                run("compact::medium<16, 64, true, true, true>", start ? rows : 2048, 64, q, k, x, b, ids,
                    width, start);
                return;
            }
            const int threads = span / 32;
            run(fmt::format("compact::medium<32, {}, true, true, true>", threads), rows, threads, q, k, x, b,
                ids, width, start);
            if (detail) return refine_cut(detail, q, k, b, ids, rows, start, width);
            run(rows == 4096 ? "compact::paired_finish<>" : "compact::paired_finish<false, true>",
                rows, 32, q, k, b, ids, width, start);
            return;
        }
        if (width > 8192) {
            launch_rotated_topk(q8, keys, code, peaks, ids, work, rows, start, width, stream, detail);
            return;
        }
        if (detail && width <= 2048) {
            // An irregular append can miss the flat schedule above.
            // Pass its cutoff IDs to the same K32 resolver to break
            // exact ties by logical ID instead of atomic arrival order.
            run(width <= 1024 ? "compact::medium<4, 256, true, false, false, true>" :
                                 "compact::medium<8, 256, true, false, false, true>",
                rows, 256, q, k, x, b, ids, width, start);
            return refine_cut(detail, q, k, b, ids, rows, start, width);
        }
        if (width <= 1024)
            run("compact::medium<4, 256, true>", rows, 256, q, k, x, b, ids, width, start);
        else if (width <= 2048)
            run("compact::medium<8, 256, true>", rows, 256, q, k, x, b, ids, width, start);
        else if (width <= 3072)
            run("compact::medium<12, 256, true>", rows, 256, q, k, x, b, ids, width, start);
        else if (width <= 4096)
            run("compact::medium<16, 256, true>", rows, 256, q, k, x, b, ids, width, start);
        else if (width <= 5120)
            run("compact::medium<20, 256, true>", rows, 256, q, k, x, b, ids, width, start);
        else if (width <= 6144)
            run("compact::medium<24, 256, true>", rows, 256, q, k, x, b, ids, width, start);
        else if (width <= 7168)
            run("compact::medium<28, 256, true>", rows, 256, q, k, x, b, ids, width, start);
        else
            run("compact::medium<32, 256, true>", rows, 256, q, k, x, b, ids, width, start);
        if (width <= 2048) return;
        if (detail) return refine_cut(detail, q, k, b, ids, rows, start, width);
        run("compact::resolve<>", rows, width <= 4096 ? 32 : 64, q, k, b, ids, width);
        run("compact::overflow<>", std::min(rows, 128), 256, q, k, x, b, ids, rows, width, start);
    }

    static void dispatch(const PagedMqaMobaLogitsArguments& args, hggcStream_t stream, bool refine) {
        const auto& [q, cache, table, positions, indices, packed, keys, logits, maxima, scratch, pitch, rows, start,
                     width, tile, q_stride, record_words, peak_words, stage, indexer, windowed, retained, fuse] = args;
        const bool fp8 = rows > 4 && indexer != BF16;
        const bool one = fp8 && indexer >= Single;
        const bool compact = fp8 && indexer == Row;
        const bool score = stage != 2;
        const bool select = stage != 1;
        if (score && fp8) {
            auto prepare = launch_fp8_prepare;
            if (compact)
                prepare = launch_prepare_row;
            else if (indexer == Pipeline)
                prepare = launch_prepare_pipeline;
            else if (one)
                prepare = launch_prepare_single;
            prepare(q, packed, cache, table, keys, positions, rows, start, width, pitch, indexer == FP8_K32, stream);
        } else if (score) {
            launch_prepare_bf16(q, packed, cache, table, keys, positions, rows, start, width, pitch, stream);
        }

        // A small aligned append can use the compressed score layout
        // within the existing allocation. Leave retained and split stages
        // on their advertised layout, including custom rolling tiles.
        const bool small_append = compact && refine && !retained && stage == 0 && tile >= rows &&
                                  single_stripe_append(rows, start, width);
        const bool vector = windowed || small_append;
        const auto row_score = vector ? launch_row_score : launch_row_short_score;
        const auto row_select = vector ? launch_row_topk : launch_row_short_topk;
        auto dense_score = fp8 ? launch_fp8_score : launch_score_bf16;
        if (one) dense_score = indexer == Pipeline ? launch_score_pipeline : launch_score_single;
        const auto dense_select = indexer >= Fused && fuse ? launch_fused_topk : launch_topk;

        // Use the request size here. A partial prefill tile still consumes
        // the prefill score layout. Wide single-row decode uses page peaks.
        const bool decode = indexer == Row && fuse && rows <= 4;
        const bool direct = decode && width <= 24576;
        const bool paged = decode && rows == 1 && !direct;

        for (int i = 0; i < rows; i += tile) {
            const int n = std::min(rows - i, tile);
            const int64_t base = retained ? i : 0;
            auto* queries = packed + i * q_stride;
            auto* ids = select ? indices + i * 511 : nullptr;
            auto* peaks = fuse ? maxima + base * peak_words : nullptr;
            if (compact) {
                auto* codes = static_cast<int16_t*>(logits) + base * record_words;
                if (score) row_score(queries, keys, codes, peaks, n, start + i, width, stream);
                if (select)
                    row_select(queries, keys, codes, peaks, ids, scratch, n, start + i, width, stream,
                               refine ? &args : nullptr);
                continue;
            }
            auto* scores = static_cast<float*>(logits) + base * width;
            const bool grouped =
                paged || (!direct && fuse && width > (n > 8 ? 16384 : 8192) && start + i >= 511 * 64);
            if (score)
                dense_score(queries, cache, table, keys, scores, peaks, n, start + i, width, pitch,
                            one ? indexer == SingleFP32 : rows <= 4, grouped, stream);
            if (!select) continue;
            if (direct || paged) {
                const int threads = width <= 1024 ? 256 : width <= 2048 ? 512 : 1024;
                const int items = paged ? 12 : (width + 4 * threads - 1) / (4 * threads) * 4;
                // Four peak values cover 64 keys per thread. Three
                // four-score loads per thread hold up to 768 pages.
                const int groups = paged ? (width + 65535) / 65536 * 4 : 0;
                run(fmt::format("decode_select<{}, {}, {}>", threads, items, groups), n, threads, scores, peaks, ids,
                    start + i, width);
            } else {
                dense_select(scores, peaks, ids, n, start + i, width, grouped, stream, scratch);
            }
        }
    }
};

static void dispatch_moba(PagedMqaMobaLogitsArguments args, bool refine = false) {
    static const bool requested = get_env<int>("DG_MOBA_ROW_ISA", 1) != 0;
    static std::atomic<bool> failed{false};
    auto stream = current_stream();
    if (requested && args.indexer == Row && args.rows > 4) {
        if (!failed.load()) {
            try {
                return PagedMqaMobaDispatch<true>::dispatch(args, stream, refine);
            } catch (const ScheduleUnavailable&) {
                failed.store(true);
                TORCH_WARN_ONCE("MoBA row schedule unavailable, using the compiler schedule");
            }
        }
        // A retained stage-1 buffer may still have the scheduled layout,
        // even if another request triggered the fallback. Rebuild it first.
        if (args.stage == 2) args.stage = 0;
    }
    PagedMqaMobaDispatch<false>::dispatch(args, stream, refine);
}

// K shards are bounded by the 16-bit page layout and the selector's
// 64-item limit. Caller-visible positions and block IDs are never rebased.
constexpr int ShardTokens = 1 << 20;
constexpr int MaxContext = 10 * ShardTokens;
constexpr int MaxKeys = ShardTokens / 4;

// Use the same physical record layout for the entire request, including
// the last partial tile. All host-side size calculations use 64-bit words.
struct WorkspaceLayout {
    int64_t rows, width, tile, q_stride, key_words, record_words, peak_words;
    bool compact, windowed;
    Indexer indexer;

    WorkspaceLayout(int64_t rows, int64_t start, int64_t tile_size, int64_t mode, bool retain = false) : rows(rows) {
        TORCH_CHECK(rows > 0 and rows <= ShardTokens and start >= 0 and start <= ShardTokens - rows,
                    "invalid MoBA query span");
        TORCH_CHECK((mode >= BF16 and mode <= Pipeline) or mode == Row, "invalid MoBA indexer");
        indexer = static_cast<Indexer>(mode);
        width = std::max<int64_t>(128, ((start + rows - 1) / 4 + 127) / 128 * 128);
        const bool fp8 = rows > 4 and indexer != BF16;
        const bool single = fp8 and indexer >= Single;
        compact = fp8 and indexer == Row;
        windowed = compact and start >= 61440 and width >= 16384 and rows >= 512 and rows % 16 == 0;
        record_words = windowed ? width / 2 : width;
        peak_words = record_words / 16;
        // Count 16-bit words, including the trailing uint32 scale flag.
        q_stride = single ? 144 : fp8 ? 272 : 256;
        key_words = fp8 ? width * (single ? 68 : 100) + 2 : (rows > 4 ? width * 256 : 8);
        tile = tile_size;
        if (tile == 0) {
            // Both rolling buffers are capped at 256 MiB. Retained scores
            // use the full row span for separate score and TopK timings.
            if (retain and (compact or indexer == Pipeline)) {
                tile = 4096;
            } else if (compact) {
                const int64_t multiple = windowed ? 512 : 64;
                tile = std::min<int64_t>(4096, (128LL << 20) / record_words / multiple * multiple);
            } else {
                tile = std::min<int64_t>(1024, (64LL << 20) / width / 64 * 64);
            }
        }
        TORCH_CHECK(tile >= 64 and tile <= 4096 and tile % 64 == 0, "invalid MoBA tile size");
    }

    std::vector<torch::Tensor> allocate(const torch::TensorOptions& opts, bool retain, bool select = true) const {
        const auto capacity = retain ? rows : std::min(rows, tile);
        const auto ints = opts.dtype(torch::kInt32);
        const auto bf16 = opts.dtype(torch::kBFloat16);
        return {torch::empty({rows}, ints),
                torch::empty({select ? rows : 0, 511}, ints),
                torch::empty({(rows + 63) / 64 * 64, q_stride}, bf16),
                torch::empty({key_words}, bf16),
                torch::empty({capacity, record_words}, opts.dtype(compact ? torch::kInt16 : torch::kFloat32)),
                torch::empty({select ? capacity : 0, peak_words}, opts.dtype(torch::kFloat32)),
                torch::empty({select ? std::min(rows, tile) : 0, 4608}, ints)};
    }
};

// Dump only public operations. Phase timings on a retained workspace do
// not describe a replayable call. No device page-table readback is needed.
static HgtxRangeGuard profile_moba(const WorkspaceLayout& plan, int64_t start, int64_t pitch) {
    if (const auto* log = std::getenv("show_log"); log and *log == '1') {
        const char* path = plan.rows <= 4 ? "decode" : plan.compact ? "compact" : "dense";
        std::printf("PagedMqaMobaLogits path=%s rows=%lld width=%lld tile=%lld record_words=%lld windowed=%d\n", path,
                    (long long)plan.rows, (long long)plan.width, (long long)plan.tile, (long long)plan.record_words,
                    int(plan.windowed));
    }
    if (not profiling_enabled()) return HgtxRangeGuard();
    DgProfParam params("PagedMqaMobaLogits", "fp4");
    params.add_params("seq_len_q", plan.rows)
        .add_params("start_pos", start)
        .add_params("page_stride", pitch)
        .add_params("topk", int(plan.indexer == Row))
        .add_params("tile_size", plan.tile);
    return show_gemm_ut(params);
}

// Ragged metadata already lives on the host. Format it only when tracing.
static HgtxRangeGuard profile_spans(int64_t rows, int64_t start, int64_t pitch, int64_t tile, bool topk,
                                    bool sorted, const std::vector<int64_t>* offsets = nullptr,
                                    const std::vector<int64_t>* starts = nullptr) {
    if (!profiling_enabled()) return HgtxRangeGuard();
    DgProfParam params("PagedMqaMobaLogits", "fp4");
    params.add_params("seq_len_q", rows)
        .add_params("start_pos", start)
        .add_params("page_stride", pitch)
        .add_params("topk", int(topk))
        .add_params("tile_size", tile)
        .add_params("sorted", int(sorted));
    if (offsets && starts) {
        auto render = [](const std::vector<int64_t>& values) {
            std::string out = "[";
            for (size_t i = 0; i < values.size(); ++i) {
                if (i) out += ',';
                out += std::to_string(values[i]);
            }
            return out + "]";
        };
        params.add_params("cu_seqlens_q", render(*offsets)).add_params("start_positions", render(*starts));
    }
    return show_gemm_ut(params);
}

static void launch_paged_mqa_moba_logits(const torch::Tensor& q, const torch::Tensor& fused_kv_cache,
                                         const torch::Tensor& block_table, const std::vector<torch::Tensor>& work,
                                         const WorkspaceLayout& layout, int64_t start, int64_t stage, bool fuse) {
    const auto& [rows, width, tile, q_stride, key_words, record_words, peak_words, compact, windowed, indexer] = layout;
    TORCH_CHECK(stage >= 0 and stage <= 2 and work.size() == 7, "invalid MoBA stage or workspace");
    TORCH_CHECK(not compact or fuse, "compact routing requires fuse=True");
    const bool retained = work[4].numel() >= rows * record_words;
    TORCH_CHECK(not stage or retained, "stage timing requires a retained workspace");
    const auto cap = retained ? rows : std::min(rows, tile);
    const auto check = [&](int i, torch::ScalarType dtype, int64_t count, int alignment = 16) {
        const auto& x = work[i];
        TORCH_CHECK(x.device() == q.device() and x.scalar_type() == dtype and x.is_contiguous() and
                        x.numel() >= count and uintptr_t(x.data_ptr()) % alignment == 0,
                    "invalid MoBA workspace ", i, " (device, type, capacity, contiguity, alignment)");
    };
    check(0, torch::kInt32, rows, 4);
    const bool select = stage != 1;
    check(1, torch::kInt32, select ? rows * 511 : 0, 4);
    check(2, torch::kBFloat16, ((rows + 63) / 64) * 64 * q_stride);
    check(3, torch::kBFloat16, key_words);
    check(4, compact ? torch::kInt16 : torch::kFloat32, cap * record_words);
    check(5, torch::kFloat32, fuse ? cap * peak_words : 0);
    check(6, torch::kInt32, select ? std::min(rows, tile) * 4608 : 0);

    dispatch_moba({q.data_ptr(),
                   fused_kv_cache.data_ptr(),
                   block_table.data_ptr<int>(),
                   work[0].data_ptr<int>(),
                   work[1].data_ptr<int>(),
                   static_cast<uint16_t*>(work[2].data_ptr()),
                   work[3].data_ptr(),
                   work[4].data_ptr(),
                   work[5].data_ptr<float>(),
                   work[6].data_ptr(),
                   fused_kv_cache.stride(0),
                   int(rows),
                   int(start),
                   int(width),
                   int(tile),
                   int(q_stride),
                   int(record_words),
                   int(peak_words),
                   int(stage),
                   indexer,
                   windowed,
                   retained,
                   fuse});
}

struct RaggedMobaPlan {
    struct Request {
        int64_t offset;
        int rows, start, batch;
        bool decode;
    };
    std::vector<Request> requests;
    std::vector<DecodeBatch::Row> decode;
    int64_t total, batch_size, max_pages, tile;
    torch::Tensor positions, indices, packed, keys, records, peaks, scratch, local, running;
    bool logits;
    int fused_q=0, fused_start=0, fused_capacity=0;
    bool resident=false, force_resident=false;

    int shard_tile() const { return tile ? int(tile) : 1024; }

    static bool aligned_cache(const void* cache, int64_t pitch) {
        return ((uintptr_t(cache) | uintptr_t(pitch)) & 15) == 0;
    }

    static int64_t validate_spans(const std::vector<int64_t>& offsets, const std::vector<int64_t>& starts) {
        TORCH_CHECK(!starts.empty() && offsets.size() == starts.size() + 1 && offsets.front() == 0,
                    "expected cumulative query offsets starting at zero");
        int64_t pages = 0;
        for (size_t b = 0; b < starts.size(); ++b) {
            auto off = offsets[b], next = offsets[b + 1], start = starts[b];
            TORCH_CHECK(off >= 0 && next >= off && start >= 0 && start <= MaxContext &&
                            next - off <= MaxContext - start, "invalid MoBA request span");
            if (next > off) pages = std::max(pages, (start + (next - off) + 63) / 64);
        }
        TORCH_CHECK(pages > 0, "empty MoBA batch");
        return pages;
    }

    RaggedMobaPlan(const std::vector<int64_t>& offsets, const std::vector<int64_t>& starts,
                   const torch::Device& device, int64_t tile_size, bool dense = false, int fusion = 0)
        : batch_size(starts.size()), tile(tile_size), logits(dense) {
        TORCH_CHECK(device.is_cuda(), "expected CUDA device");
        max_pages = validate_spans(offsets, starts);
        TORCH_CHECK(!tile || (tile >= 64 && tile <= 4096 && tile % 64 == 0), "invalid MoBA tile size");
        total = offsets.back();
        TORCH_CHECK(fusion >= 0 && fusion <= 2, "invalid decode fusion option");
        if (fusion && !dense) {
            int64_t q = offsets[1];
            bool same = q >= 1 && q <= 8 && batch_size <= 65535 &&
                        starts[0] >= 2048 && starts[0]+q <= 1048576;
            for (int b=1; b<batch_size && same; ++b)
                same = offsets[b+1]-offsets[b] == q && starts[b] == starts[0];
            TORCH_CHECK(fusion != 2 || (same && starts[0]+q <= 32768),
                        "resident decode needs equal q=1..8 batches up to 32K");
            if (same) {
                force_resident = fusion == 2;
                fused_q = int(q);
                fused_start = int(starts[0]);
                int n = fused_start + fused_q;
                resident = fusion == 2 || n <= 8192 ||
                    (n <= 16384 && (q == 1 || (q <= 4 && batch_size >= 32 && batch_size <= 78)));
                fused_capacity = resident ? 0 : std::min(n / 8, FusedDecodeArgs::MaxCandidates);
                auto ints = torch::TensorOptions().device(device).dtype(torch::kInt32);
                positions = torch::empty({total}, ints);
                indices = torch::empty({total, 511}, ints);
                packed = torch::empty({total, FusedDecodeArgs::Words}, ints);
                records = torch::empty({total, fused_capacity, 2}, ints);
                return;
            }
        }
        int64_t q_words = 0, k_words = 0, bytes = 0, peak_count = 0, scratch_rows = 0, merge_rows = 0;
        for (int b = 0; b < batch_size; ++b) {
            auto off = offsets[b], next = offsets[b + 1], start = starts[b];
            const int len = int(next - off);
            if (!len) continue;
            if (!dense && len <= 4 && (batch_size > 1 || start + len > ShardTokens)) {
                for (int j = 0; j < len; ++j) decode.push_back({off + j, b, int(start + j)});
                continue;
            }
            requests.push_back({off, len, int(start), b, len <= 4});
            if (start + len <= ShardTokens && !dense) {
                WorkspaceLayout p(len, start, tile, Row);
                int64_t cap = std::min(p.tile, p.rows);
                q_words = std::max(q_words, (p.rows + 63) / 64 * 64 * p.q_stride);
                k_words = std::max(k_words, p.key_words);
                bytes = std::max(bytes, cap * p.record_words * (p.compact ? 2 : 4));
                peak_count = std::max(peak_count, cap * p.peak_words);
                scratch_rows = std::max(scratch_rows, cap);
                continue;
            }
            int64_t n = len;
            int64_t cap = std::min<int64_t>(n, shard_tile());
            int64_t compact_rows = dense ? 0 : cap / 512 * 512;
            int64_t dense_rows = std::min<int64_t>(128, cap);
            q_words = std::max(q_words, (n + 63) / 64 * 64 * (len <= 4 ? 256 : 144));
            if (len > 4) k_words = std::max<int64_t>(k_words, MaxKeys * 68 + 4);
            auto row_bytes = std::max(compact_rows, dense_rows * 4);
            bytes = std::max(bytes, row_bytes * MaxKeys);
            peak_count = std::max(peak_count, row_bytes * MaxKeys / 16);
            scratch_rows = std::max(scratch_rows, cap);
            merge_rows = std::max(merge_rows, cap);
        }
        if (!decode.empty()) {
            std::sort(decode.begin(), decode.end(), [](auto a, auto b) { return a.position > b.position; });
            int64_t rows = std::min<size_t>(decode.size(), DecodeBatch::Capacity);
            int64_t width = std::clamp((decode.front().position / 4 + 127) / 128 * 128, 128, MaxKeys);
            q_words = std::max(q_words, rows * DecodeBatch::Words * 2);
            bytes = std::max(bytes, rows * width * 4);
            peak_count = std::max(peak_count, rows * width / 16);
            if (decode.front().position / 4 > MaxKeys) merge_rows = std::max(merge_rows, rows);
        }
        auto opts = torch::TensorOptions().device(device);
        auto ints = opts.dtype(torch::kInt32);
        auto bf = opts.dtype(torch::kBFloat16);
        positions = torch::empty({total}, ints);
        indices = torch::empty({dense ? 0 : total, 511}, ints);
        packed = torch::empty({q_words}, bf);
        keys = torch::empty({k_words}, bf);
        records = torch::empty({bytes}, opts.dtype(torch::kUInt8));
        peaks = torch::empty({dense ? 0 : peak_count}, opts.dtype(torch::kFloat32));
        scratch = torch::empty({dense ? 0 : scratch_rows, 4608}, ints);
        local = torch::empty({dense ? 0 : merge_rows, 511}, ints);
        running = torch::empty_like(local);
    }

    int64_t workspace_bytes() const {
        if (fused_q) return packed.nbytes() + records.nbytes();
        return packed.nbytes() + keys.nbytes() + records.nbytes() + peaks.nbytes() + scratch.nbytes() +
               local.nbytes() + running.nbytes();
    }

    void run_fused_decode(const torch::Tensor& q, const torch::Tensor& cache, const torch::Tensor& table) const {
        using D = PagedMqaMobaDispatch<false>;
        TORCH_CHECK(aligned_cache(cache.data_ptr(), cache.stride(0)), "fused decode expects 16-byte aligned pages");
        const int columns = (fused_start + fused_q - 1) / 4;
        // A single 2D AIU transfer requires 128-byte alignment on every page.
        const bool bulk = ((uintptr_t(cache.data_ptr()) | uintptr_t(cache.stride(0))) & 127) == 0;
        // A wide map stores physical pages separately from the logical
        // slots. Large single-query batches can also use its producers.
        const bool wide_single = fused_q == 1 &&
                                 ((batch_size >= 224 && columns >= 131071) ||
                                  (batch_size >= 192 && columns >= 196607));
        const bool vector = bulk && !resident && fused_q == 1 && !wide_single &&
                            (batch_size >= 8 || columns < 16384 || columns >= 131072);
        // Reuse the output allocation for a maximum of 2048 byte bins.
        // Larger rows can borrow the candidate workspace, with no separate
        // allocation. Preserve the explicit single-CTA mode.
        const bool small_grid = batch_size >= 32 && batch_size < 64 && columns <= 2048 &&
                                (fused_q == 1 || (fused_q == 2 && columns <= 1024));
        // The paired walk stores no extra scores in global memory.
        // The CTA-local map packs a 22-bit physical page and a logical slot.
        const bool single = vector && ((batch_size >= 32 && columns >= 6143) ||
                                       (batch_size >= 8 && columns >= 40959));
        const bool dual = bulk && fused_q == 2 && batch_size >= 32 && columns > 32768 &&
                          (batch_size < 384 || columns < 57343);
        const bool paired = (single || dual) && columns <= 65535 && cache.size(0) <= (1 << 22);
        // At high occupancy the queued producer pays for itself near 32K
        // keys. Below that point, keep the one-byte selector.
        const bool queued = bulk && !resident && !force_resident && fused_q >= 3 && batch_size >= 24 &&
                            (columns > 32768 || (batch_size >= 224 && fused_q >= 5 && columns >= 31744)) &&
                            columns <= 65535 && cache.size(0) <= (1 << 22);
        const bool bins = !queued && !paired && bulk && !force_resident && !small_grid &&
                          (columns <= 2048 || (!resident && columns <= 32768)) &&
                          (fused_q > 1 || (batch_size >= 32 && columns <= 8192));
        // When the candidate arena no longer holds one byte per key,
        // scan all pages with a cutoff estimated during Q preparation.
        const bool pipeline = queued ||
                              (bulk && !resident && !bins && (fused_q > 1 || wide_single) && columns > 32768);
        // Warp-local maps keep seven slot bits. Narrow CTA maps need
        // ten. Wide multi-query CTAs keep the slot in a separate array
        // and can consume the full physical page number.
        const bool sortable = cache.size(0) <= (1 << 25) && columns >= 65535;
        const bool sorted_pages = pipeline && sortable && batch_size >= 128;
        const bool sorted_vector = vector && sortable &&
                                   (batch_size >= 128 || (batch_size >= 32 && columns >= 262143));
        const bool grouped = batch_size >= 32 && columns >= 65535 && cache.size(0) <= (1 << 22);
        // Between 144K and 256K only large grids amortize the CTA map.
        // Keep shorter per-warp walks when the grid cannot fill a wave.
        // A ten-stage unsorted grid can already fill the device on
        // small batches. Avoid paying for the map on a full final wave.
        constexpr int wave_ctas = 4 * 39;
        constexpr int tile_keys = 10 * 7 * 4 * 16;
        int64_t flat_ctas = int64_t(batch_size) * ((columns + tile_keys - 1) / tile_keys);
        int64_t flat_slots = (flat_ctas + wave_ctas - 1) / wave_ctas * wave_ctas;
        bool filled = batch_size < 96 && int64_t(batch_size) * columns * 20 >= flat_slots * tile_keys * 19;
        const bool mid_group = !filled && batch_size >= 64 && columns >= 36863 && columns < 65535 &&
                               cache.size(0) <= (1 << 22);
        const bool grouped_pipeline = pipeline && batch_size >= 32 &&
                                      (mid_group || columns >= 262143 ||
                                       (batch_size >= 39 && (grouped || columns >= 131071)));
        const bool estimated_gemv = paired || (vector && grouped);
        const bool estimate = pipeline || estimated_gemv;
        // The cutoff controls work only. Insufficient candidates and
        // overflow are handled by the same device-side recovery as before.
        constexpr float quantile[] = {0.468f, 0.757f, 1.214f, 1.589f, 1.910f, 2.197f, 2.456f};
        float z = quantile[0];
        for (int i = 1; i < 7 && columns + 1 >= (4096 << i); ++i) z = quantile[i];
        if (estimate) z += 0.15f;
        // Target roughly 800 hits per queued row. The merge still checks
        // the discard bound and can use the entire candidate allocation.
        if (pipeline && columns < 65536)
            z = (queued ? 1.99f : 1.91f) + (columns - 32767) * (.25f / 32768.f);
        if (paired && fused_q == 1) {
            // Raise the floor earlier as a mixed history fills the top bin.
            // The capacity and the exact replay guards do not depend on it.
            float keys = float(columns + 1);
            z = keys <= 8192.f  ? .95f + (keys - 4096.f) * (.30f / 4096.f)
              : keys <= 16384.f ? 1.25f + (keys - 8192.f) * (.28f / 8192.f)
              : keys <= 24576.f ? 1.53f + (keys - 16384.f) * (.27f / 8192.f)
              : keys <= 32768.f ? 1.80f + (keys - 24576.f) * (.08f / 8192.f)
                                : std::max(1.88f, 1.82f + (keys - 32768.f) * (.24f / 32768.f));
        }
        FusedDecodeArgs a{q.data_ptr(), cache.data_ptr<uint8_t>(), table.data_ptr<int>(), positions.data_ptr<int>(),
                          indices.data_ptr<int>(), reinterpret_cast<unsigned*>(packed.data_ptr()),
                          reinterpret_cast<uint2*>(records.data_ptr()), cache.stride(0), table.stride(0),
                          int(cache.size(0)), fused_q, fused_start, fused_capacity, z};
        // At most 2048 bytes fit in the resident output and one metadata
        // word. Pack two bins per byte through 16K, then use the existing
        // candidate arena. Explicit single-CTA plans retain their contract.
        if (bulk && !force_resident && fused_q == 1 && batch_size <= 8 &&
            columns <= 16384) {
            const bool half = columns > 2048 && columns <= 4096;
            const bool norm = columns > 2048;
            // Recompute pooled Q per CTA only while the grid is small.
            const bool pool = batch_size <= 2 || columns <= 2048;
            const int pages = pool || half ? 1 : columns <= 8192 ? 4 : 8;
            // Limit replication of the pooled Q and its norm sample. A
            // warp fetches one 16-key page. Group the pages into about
            // two CTAs per CU for a single intermediate-length request.
            const bool share = batch_size == 1 && columns > 8192;
            const int warps = share ? (columns <= 12288 ? 10 : columns <= 14336 ? 12 : 16) : pool ? 4 : 1;
            const int width = warps * 16 * pages;
            if (!pool) D::run("decode_fused::prepare_pair<true>", total, 128, a);
            D::run(fmt::format("decode_fused::write_bins<{}, {}, {}, {}, {}>", pages, norm, half, pool, warps),
                   dim3((columns + width - 1) / width, batch_size), warps * 32, a);
            const int steps = (columns + 2047) / 2048;
            const bool wide = steps % 4 == 0 && columns >= steps * 2048 - 4 && fused_capacity % 2 == 0;
            D::run(fmt::format("decode_fused::select_bins<512, {}, {}, true, {}>", steps, wide, share), total, 512, a);
            return;
        }
        // Reuse the discard bound as a norm hint while writing byte keys.
        const bool normalize = bins && !resident && fused_q > 1 &&
                               (columns >= 8191 || (columns >= 4095 && batch_size >= 8));
        const bool local_pool = resident && bulk && !force_resident && columns > 2048 &&
                                columns <= 4096 && fused_q <= 4;
        if (bins || !resident || (fused_q > 1 && !local_pool)) {
            if (estimate)
                D::run("decode_fused::prepare_pair<false, true>", total, 128, a);
            else if (normalize)
                D::run(batch_size >= 8 ? "decode_fused::prepare_pair<true, false, true>" :
                                        "decode_fused::prepare_pair<true>", total, 128, a);
            else if (total >= 128 || (bins && batch_size < 32))
                D::run("decode_fused::prepare_pair<>", total, 128, a);
            else
                D::run("decode_fused::prepare<>", total, 256, a);
        }
        if (bins) {
            // Shorten the scan per warp when the batch cannot fill the device.
            int pages = batch_size < 8  ? (columns <= 8192 ? 1 : 2)
                      : batch_size < 32 ? (columns <= 4096 ? 2 : columns <= 16384 ? 4 : 8)
                                        : (columns <= 8192 ? 8 : 16);
            // Refill a single tile once Q is reused across several pages.
            // Doubling the walk too early leaves a sparse final wave at 32K.
            const bool refill = fused_q > 1 && batch_size >= 8 && columns >= 4095;
            // Budget 32 single-warp CTAs per CU. Round up the page
            // count per walk so a few extra CTAs do not start a new wave.
            const int count = (columns + 15) / 16;
            const int64_t requests = int64_t(batch_size) * count;
            const bool pair_pages = refill && requests >= 384 * 1024 && cache.size(0) <= (1 << 22);
            const bool prefetch = refill && normalize &&
                                  requests >= (pair_pages ? 640 : 384) * 1024;
            if (pair_pages) {
                pages = 32;
            } else if (refill && batch_size < 192) {
                constexpr int wave = 32 * 39;
                int target = batch_size < 32 ? 8 : 16;
                int waves = (requests + target * wave - 1) / (target * wave);
                int walks = wave * waves / batch_size;
                pages = (count + walks - 1) / walks;
                // Keep the number of JIT variants bounded.
                if (pages > 8) pages = (pages + 1) & ~1;
            } else if (refill) {
                pages = columns <= 4096 && batch_size < 384 ? 8 : 16;
            }
            // Balance the number of walks across the 39 CUs. A small
            // grid benefits from a single wave, whereas large single-warp
            // grids can amortize the Q setup over a longer walk.
            if (refill && !pair_pages && fused_q >= 3) {
                constexpr int wave = 32 * 39;
                if (batch_size < 16) {
                    int walks = wave / batch_size;
                    if (columns > 16384) pages = std::min(16, (count + walks - 1) / walks);
                } else if (columns > 6144 && requests <= 81920 && (batch_size >= 48 || columns > 12288)) {
                    int target = requests <= 49152 ? 10 : 22;
                    int waves = (requests + target * wave - 1) / (target * wave);
                    int walks = waves * wave / batch_size;
                    pages = (count + walks - 1) / walks;
                    if (pages > 11) pages = std::min(22, (pages + 1) & ~1);
                } else if (requests >= 229376 && requests < 286720) {
                    pages = 30;
                } else if (requests >= 131072 && requests <= 163840) {
                    pages = 15;
                }
            }
            int warps = pair_pages ? 2 : 1;
            const auto kernel = refill
                ? fmt::format("decode_fused::write_bins<{}, {}, false, false, {}, true, {}>",
                              pages, normalize, warps, prefetch)
                : fmt::format("decode_fused::write_bins<{}, {}>", pages, normalize);
            int width = pages * warps * 16;
            D::run(kernel, dim3((columns + width - 1) / width, batch_size), warps * 32, a);
            // A small grid can resolve the rare overflow in the selector
            // itself. Multi-query scans always use full bytes, including
            // the two-step case that uses nibbles in the Q1 specialization.
            if (total <= 32 && fused_q > 1) {
                const int steps = columns <= 2048 ? 1 : columns <= 4096 ? 2 : columns <= 8192 ? 4
                                                      : columns <= 16384 ? 8 : 16;
                const bool wide = normalize && steps >= 4 && fused_start / 4 >= steps * 2048 - 4 &&
                                  fused_capacity % 2 == 0;
                D::run(fmt::format("decode_fused::select_bins<512, {}, {}, true, false, false>", steps, wide),
                       total, 512, a);
                return;
            }
            int threads = columns <= 1024 && batch_size >= 32 ? 128 : 256;
            int steps = columns <= 1024 && threads == 256 ? 1 : columns <= 2048 ? 2 :
                        columns <= 4096 ? 4 : columns <= 8192 ? 8 :
                        columns <= 16384 ? 16 : 32;
            // Narrow CTAs run more rows concurrently. A complete tile needs
            // only the final word masked. Otherwise use the general tail path.
            int packed_threads = batch_size < 8 ? 512 : batch_size < 32 ? (columns <= 8192 ? 256 : 512)
                                                                         : (columns <= 16384 ? 128 : 256);
            // Four words per lane also cover odd multiples of 4K keys.
            // Use striped loads for a partial final vector tile. Even
            // capacity keeps every row aligned to 16 bytes.
            int chunk = packed_threads * 16;
            int padded = (columns + chunk - 1) / chunk * chunk;
            if (normalize && fused_capacity % 2 == 0 && padded <= fused_capacity * 8 &&
                fused_start / 4 >= padded - chunk) {
                int rounds = padded / (packed_threads * 4);
                const char* tail = fused_start / 4 >= padded - 4 ? "" : ", false, false, false, true";
                D::run(fmt::format("decode_fused::select_bins<{}, {}, true{}>", packed_threads, rounds, tail),
                       total, packed_threads, a);
            } else {
                D::run(fmt::format("decode_fused::select_bins<{}, {}>", threads, steps), total, threads, a);
            }
        } else if (resident) {
            int g = fused_q <= 1 ? 1 : fused_q <= 2 ? 2 : fused_q <= 4 ? 4 : 8;
            if (local_pool) {
                // Match the histogram groups to the live queries. In Q1
                // a shorter CTA can remove a whole wave at a batch boundary.
                constexpr int Units = 39;
                int nt;
                g = fused_q;
                if (g == 1) {
                    // At 128 registers per lane a CU holds 32 warps.
                    // Account for pooling and selection as six page steps.
                    int pages = (columns + 15) / 16;
                    auto cost = [&](int warps) {
                        int width = Units * (32 / warps);
                        int waves = (batch_size + width - 1) / width;
                        return waves * (6 + (pages + warps - 1) / warps);
                    };
                    int best = 24;
                    for (int warps : {16, 10, 8, 6, 5, 4})
                        if (cost(warps) < cost(best)) best = warps;
                    nt = best * 32;
                } else if (g == 3) {
                    nt = batch_size <= Units ? 960 : 480;
                } else {
                    nt = batch_size <= Units ? 1024 : 512;
                }
                D::run(fmt::format("decode_fused::resident<{}, {}, 4096, decode_fused::Scan>", nt, g),
                       batch_size, nt, a);
            } else {
                D::run(fmt::format("decode_fused::resident<512, {}, 8192>", g), batch_size, 512, a);
            }
        } else {
            if (paired) {
                int64_t requests = int64_t(batch_size) * ((columns + 15) / 16);
                // Limit the map size when only a few warps cover the
                // request. At intermediate grid sizes the 16-page walk
                // also keeps the merge supplied without a sparse tail.
                int steps = requests <= (1 << 19) ? 32 : 64;
                if (fused_q == 2)
                    steps = batch_size < 48 ? 16 : 32;
                else if (batch_size >= 32 && batch_size < 96) {
                    if ((batch_size < 48 && columns <= 8192) ||
                        (batch_size >= 48 && columns > 8192 && columns < 16383) ||
                        (columns > 16384 && columns <= 49152))
                        steps = 16;
                } else if (batch_size >= 96 && batch_size < 384) {
                    if (columns <= (batch_size < 192 ? 20480 : 8192)) steps = 16;
                }
                bool prefetch = requests >= (fused_q == 2 ? 512 : 1024) * 1024;
                int width = steps * 2 * 16;
                bool reg_map = fused_q == 1 && requests >= 1536 * 1024;
                D::run(fmt::format("decode_fused::sorted_gemv<{}, 2, {}, {}, {}>", steps, fused_q, prefetch, reg_map),
                       dim3(batch_size, (columns + width - 1) / width), 64, a);
            } else if (estimated_gemv) {
                // A small grid needs more independent page walks. Once
                // the working set spans two million pages, three warps
                // amortize the page map and share the candidate cutoff.
                int64_t requests = int64_t(batch_size) * ((columns + 15) / 16);
                bool wide = (batch_size >= 128 && columns >= 262143) ||
                            (columns < 131071 && requests >= (1 << 21));
                int warps = wide ? 3 : 2;
                int steps = wide ? 96 : requests <= (1 << 18) ? 32 : 64;
                const int width = warps * steps * 16;
                D::run(fmt::format("decode_fused::sorted_gemv<{}, {}>", steps, warps),
                       dim3(batch_size, (columns + width - 1) / width), warps * 32, a);
            } else if (sorted_vector) {
                constexpr int steps = 96, width = steps * 16;
                D::run(fmt::format("decode_fused::sorted_gemv<{}>", steps),
                       dim3((columns + width - 1) / width, batch_size), 32, a);
            } else if (vector) {
                // Smaller batches need extra warps. Bound the expected hit rate
                // separately for each tile width to avoid filling the list at 1M.
                int steps = 32;
                if (batch_size < 16 && columns < 16384) {
                    // Use more warps for short rows with very few requests.
                    steps = (batch_size < 8 || columns < 8192) ? 4 : 8;
                    a.z = std::min(a.z, columns < 8192 ? 0.68f : 1.02f);
                } else if (batch_size < 8 || columns < 65535 || (batch_size == 8 && columns < 131072)) {
                    steps = 16;
                    a.z = std::min(a.z, columns >= 131072 ? 2.24f : 1.93f);
                }
                int width = steps * 16;
                D::run(fmt::format("decode_fused::gemv<{}>", steps),
                       dim3((columns + width - 1) / width, batch_size), 32, a);
            } else if (queued) {
                // Each stage covers seven producers, four pages per producer
                // and sixteen keys per page. Choose the number of stages per
                // CTA to balance the last wave against physical page locality.
                constexpr int width = 7 * 4 * 16;
                int tiles = (columns + width - 1) / width;
                int stages;
                if (batch_size < 32) {
                    // Four CTAs fit on each of 39 CUs. Target one wave
                    // through batch 26 and two waves through batch 31.
                    const int slots = 4 * 39 * (batch_size <= 26 ? 1 : 2);
                    stages = (tiles * batch_size + slots - 1) / slots;
                } else if (batch_size < 96) {
                    // Larger batches need shorter walks to limit the
                    // tail when one request needs per-group Q scales.
                    int walks = batch_size < 48 ? (tiles <= 92 ? 19 : 15) : 13;
                    stages = (tiles + walks - 1) / walks;
                } else if (batch_size < 192) {
                    stages = (tiles * 2 + 12) / 13;
                } else if (batch_size < 384) {
                    stages = (tiles * 5 + 15) / 16;
                } else {
                    stages = columns <= 36864 ? 40 : columns <= 57344 ? 42 : 46;
                }
                // Pack the logical slot into the low eleven bits when the
                // physical pool fits. Larger pools keep the separate slot map.
                const bool compact = stages * 28 > 1024 && cache.size(0) <= (1 << 21);
                D::run(fmt::format("decode_fused::pipeline<{}, true, 6, 7, true, {}>", stages, compact),
                       dim3(batch_size, (tiles + stages - 1) / stages), 256, a);
            } else if (grouped_pipeline) {
                // A producer walks four pages per stage. Use more producers
                // once each request can keep 15 independent page runs busy.
                const bool wide = columns >= 131071;
                const bool large = batch_size >= 256;
                const int producers = wide ? 15 : 7;
                int stages, bits;
                if (wide) {
                    // Longer walks cover more physical ranges without
                    // reducing the number of active CTAs on large grids.
                    if (batch_size < 128)
                        stages = 23;
                    else if (large && columns >= 229375)
                        stages = 67;
                    else if (batch_size >= 192 || columns >= 196607)
                        stages = 64;
                    else
                        stages = 44;
                    bits = stages >= 64 ? 7 : 6;
                } else if (mid_group || columns == 65535) {
                    // Smaller grids need more independent page maps.
                    // A stage covers 28 pages from seven producers.
                    if (batch_size < 96)
                        stages = columns <= 40960 ? 12 : columns <= 49152 ? 16 : columns <= 57344 ? 19 : 12;
                    else if (batch_size < 192)
                        stages = columns <= 36864 ? 12 : columns <= 40960 ? 16 : columns <= 49152 ? 19 : 23;
                    else if (batch_size < 384)
                        stages = columns <= 36864 ? 19 : columns <= 40960 ? 28 : columns <= 49152 ? 32 : 44;
                    else
                        stages = columns <= 40960 ? 28 : columns <= 49152 ? 36 : 44;
                    bits = 6;
                } else {
                    stages = large ? 47 : batch_size >= 128 ? 23 : batch_size >= 78 ? 19 : 12;
                    bits = large ? 6 : 5;
                }
                // At 896K..1M tokens each request has four 70-stage CTAs.
                // Partition large pools (>= 7.5M pages) by physical range.
                if (batch_size >= 256 && columns >= 229375 && cache.size(0) >= (15 << 19)) {
                    stages = 70;
                    bits = 9;
                }
                const int width = producers * 4 * 16 * stages;
                D::run(fmt::format("decode_fused::pipeline<{}, true, {}, {}>", stages, bits, producers),
                       dim3(batch_size, (columns + width - 1) / width), (producers + 1) * 32, a);
            } else if (pipeline) {
                // One stage covers 448 keys. Keep enough independent CTAs
                // for small batches, then amortize setup over longer scans.
                int stages;
                if (sorted_pages)
                    stages = 32;  // amortize sorting over the full 128-page run
                else if (batch_size <= 16 && columns < 65536) {
                    // Four CTAs per CU on the 39-CU target. Let a short
                    // single-stage tail drain instead of halving the grid.
                    // For longer walks aim for at least ten CTAs per request.
                    constexpr int wave = 4 * 39;
                    const int tiles = (columns + 447) / 448;
                    const int waves = wave / batch_size >= 10 ? 1 : 2;
                    const int ctas = waves * wave / batch_size;
                    stages = tiles * batch_size <= wave + wave / 4 ? 1 : (tiles + ctas - 1) / ctas;
                } else if (batch_size < 8)
                    stages = columns < 131072 ? 2 : 4;
                else if (batch_size < 32)
                    stages = columns < 131072 ? 8 : 15;
                else if (columns < 131071)
                    stages = 10;
                else
                    stages = 15;
                int width = 7 * 4 * 16 * stages;
                D::run(fmt::format("decode_fused::pipeline<{}, {}>", stages, sorted_pages),
                       dim3((columns + width - 1) / width, batch_size), 256, a);
            } else {
                const bool small = batch_size <= 8 && columns <= 32768;
                int width = small ? 512 : 2048;
                D::run(small ? "decode_fused::grouped<256, 4>" : "decode_fused::grouped<512, 8>",
                       dim3((columns + width - 1) / width, batch_size), small ? 256 : 512, a);
            }
            if (total <= 96) {
                // A small queued grid also consumes the explicit page IDs.
                const char* kernel = queued ? "decode_fused::merge<true, true, false, true>"
                                   : estimate ? "decode_fused::merge<true, true>"
                                              : "decode_fused::merge<false, true>";
                D::run(kernel, total, 512, a);
                return;
            }
            if (queued)
                D::run("decode_fused::merge<true, false, true, true>", total, 256, a);
            else if (estimate && columns <= 65536)
                D::run("decode_fused::merge<true, false, true>", total, 256, a);
            else
                D::run(estimate ? "decode_fused::merge<true>" : "decode_fused::merge<>", total, 256, a);
        }
        D::run("decode_fused::repair<>", (total + 15) / 16, 512, a, int(total));
    }

    // Short decode rows from distinct requests can share the same grid.
    // Longest first keeps the live set a prefix on every subsequent slab.
    void run_decode(const torch::Tensor& q, const torch::Tensor& cache, const torch::Tensor& table) const {
        using D = PagedMqaMobaDispatch<false>;
        auto* scores = static_cast<float*>(records.data_ptr());
        auto* maxima = peaks.data_ptr<float>();
        auto* ids = local.data_ptr<int>();
        auto* out = indices.data_ptr<int>();
        for (size_t i = 0; i < decode.size(); i += DecodeBatch::Capacity) {
            DecodeBatch batch{};
            int active = std::min<size_t>(decode.size() - i, DecodeBatch::Capacity);
            std::copy_n(decode.begin() + i, active, batch.rows);
            batch.table_stride = table.stride(0);
            batch.local = ids;
            D::run("pool<DecodeBatch>", active, 256, q.data_ptr(), packed.data_ptr(), positions.data_ptr(),
                   batch, true);
            int limit = batch.rows[0].position / 4;
            int merge = active;
            while (merge && batch.rows[merge - 1].position / 4 <= MaxKeys) --merge;
            for (int base = 0; base < std::max(1, limit); base += MaxKeys) {
                if (base) {
                    while (active && batch.rows[active - 1].position / 4 <= base) --active;
                    merge = active;
                }
                int width = std::max(128, std::min(MaxKeys, (limit - base + 127) / 128 * 128));
                bool grouped = width > 24576;
                bool repeat = width > 32768;
                batch.base = base;
                batch.merge = merge;
                D::run(repeat ? "decode_score<2, 2, DecodeBatch>" : "decode_score<2, 1, DecodeBatch>",
                       dim3(width / 32, active),
                       repeat ? 128 : 256, packed.data_ptr(), cache.data_ptr(), table.data_ptr(), scores, maxima,
                       batch, width, cache.stride(0), grouped);
                int threads = width <= 1024 ? 256 : width <= 2048 ? 512 : 1024;
                int items = grouped ? 12 : (width + threads * 4 - 1) / (threads * 4) * 4;
                int groups = grouped ? (width + 65535) / 65536 * 4 : 0;
                if (merge && grouped) {
                    DecodeShard shard{batch, static_cast<unsigned*>(running.data_ptr())};
                    D::run(fmt::format("decode_select<1024, 12, {}, DecodeShard>", groups), active, threads,
                           scores, maxima, out, shard, width);
                    continue;
                }
                D::run(fmt::format("decode_select<{}, {}, {}, DecodeBatch>", threads, items, groups), active, threads,
                       scores, maxima, out, batch, width);
                if (merge)
                    D::run("merge_decode_batch<>", merge, 256, scores, ids, running.data_ptr(), out, batch, base, width);
            }
        }
    }

    // A complete prefix is independent of the causal mask. Leave at least
    // half a slab for the tail so both passes use the same key geometry.
    struct Shard {
        int offset, span, width, start, visible;
        bool full;
    };

    static Shard shard_at(int offset, int start, int end) {
        int left = end - offset;
        bool full = left > ShardTokens;
        int span = full && left < ShardTokens + ShardTokens / 2 ? ShardTokens / 2 : std::min(left, ShardTokens);
        int width = std::max(128, ((span - 1) / 4 + 127) / 128 * 128);
        return {offset, span, width, full ? span : start - offset, full ? width : (span - 1) / 4, full};
    }

    // Consumers of a completed selector read the saved IDs and K panel,
    // never its scores or page peaks. Retire them beside the next producer.
    template <bool Scheduled>
    void run_compact(const QPanel<true>* q, const void* cache, const int* table, int64_t pitch,
                     int* output, int rows, int start, unsigned* slow, hggcStream_t stream,
                     bool first_ready) const {
        using D = PagedMqaMobaDispatch<Scheduled>;
        using K = KPanel<true>;
        auto* keys0 = static_cast<K*>(keys.data_ptr());
        auto* scores = static_cast<float*>(records.data_ptr());
        auto* maxima = peaks.data_ptr<float>();
        auto* work = static_cast<Buffer*>(scratch.data_ptr());
        auto* ids = local.data_ptr<int>();
        auto* rank = static_cast<unsigned*>(running.data_ptr());
        const int end = start + rows;
        const bool aligned = aligned_cache(cache, pitch);
        // Row-major peaks occupy two bytes of each four-byte reservation.
        // An aligned end keeps even the last slab in that layout. The spare
        // half fits a second K panel plus its scale flag from 1536 rows on.
        constexpr int64_t panel_bytes = MaxKeys / 16 * sizeof(K) + sizeof(unsigned);
        int64_t used = int64_t(rows) * MaxKeys / 16 * sizeof(uint16_t);
        bool pipeline = Scheduled && aligned && end % 4096 == 0 && peaks.nbytes() >= used + panel_bytes;
        K* current = keys0;
        K* alternate = pipeline ? reinterpret_cast<K*>(maxima + used / sizeof(float)) : keys0;

        auto prepare = [&](const Shard& x, K* panel) {
            auto pages = table + x.offset / 64;
            if (aligned) {
                D::run("fp8::gather_shard<1>", x.width / 16, 32, cache, pages, panel, x.visible, pitch, slow);
            } else {
                auto flag = reinterpret_cast<unsigned*>(panel + x.width / 16);
                if (!is_compile_only())
                    DG_HGGC_RUNTIME_CHECK(hggcMemcpyAsync(flag, slow, sizeof(unsigned),
                                                         hggcMemcpyDeviceToDevice, stream));
                D::run("fp8::pack4<true, true>", x.width / 16, 256, cache, pages, panel, x.visible, pitch, flag);
            }
        };
        auto finish = [&](const Shard& x, K* panel) {
            bool tagged = D::row_peaks(x.start, x.width);
            const bool grouped = Scheduled && tagged && rows >= 1024;
            if (tagged) {
                if (grouped && rows == 4096 && x.offset >= 2 * ShardTokens)
                    D::run(x.full ? "compact::finish_pruned<4, true>" : "compact::finish_pruned<4, false>",
                           rows / 4, 32, q, panel, work, ids, x.width, x.start);
                else
                    D::template finish_vector<true>(q, panel, work, ids, rows, x.start, x.width);
                if (x.full) {
                    D::run("merge_bins<>", rows, 256, ids, rank, output, x.offset / 4, work, slow);
                } else {
                    D::run("merge_bins<true>", rows, 256, ids, rank, output, x.offset / 4, work, slow);
                    D::run("merge_ties<>", rows, 64, q, panel, work, output, cache, table, pitch);
                }
            }
            D::run(grouped ? "merge_shard<true, 8>" : "merge_shard<true>", grouped ? rows / 8 : rows, 256,
                   q, panel, scores, ids, rank, output, x.offset / 4, x.width, work,
                   tagged, !x.full, cache, table, pitch);
        };

        const auto parent = at::cuda::getCurrentCUDAStream();
        bool overlap = pipeline && !is_compile_only();
        auto side = overlap ? at::cuda::getStreamFromPool() : parent;
        if (overlap && side == parent) side = at::cuda::getStreamFromPool();
        at::cuda::CUDAEvent ready, retired, prepared;
        Shard previous{}, x = shard_at(0, start, end);
        if (!first_ready) prepare(x, current);
        for (;;) {
            if (overlap) {
                ready.record(parent);
                ready.block(side);
            }
            D::launch_row_score(q, current, scores, maxima, rows, x.start, x.width, stream);
            Shard next{};
            if (x.full) next = shard_at(x.offset + x.span, start, end);
            if (pipeline) {
                const c10::cuda::CUDAStreamGuard guard(side);
                if (x.offset) finish(previous, alternate);
                // The selector needs the previous cutoff and scratch, but
                // may run while the freed panel is refilled for the next K.
                if (overlap) retired.record(side);
                if (x.full) prepare(next, alternate);
                if (overlap && x.full) prepared.record(side);
            }
            if (overlap) retired.block(parent);
            if (D::row_peaks(x.start, x.width)) {
                const bool prune = Scheduled && x.offset >= 2 * ShardTokens;
                D::run(fmt::format("compact::select_vector<{}, 4, 4, true, true, false, {}, true{}>",
                                   4 * ((x.width + 16383) / 16384), x.full, prune ? ", true" : ""),
                       rows, 128, scores, maxima, work, ids, x.width, x.start);
            } else {
                D::launch_row_topk(q, current, scores, maxima, ids, work, rows, x.start, x.width, stream);
            }
            if (!pipeline || !x.full) finish(x, current);
            if (!x.full) break;
            if (!pipeline) prepare(next, current);
            if (overlap) prepared.block(parent);
            std::swap(current, alternate);
            previous = x;
            x = next;
        }
    }

    template <bool Scheduled>
    void run_long(const Request& r, const void* q, const void* cache, const int* table, int64_t pitch,
                  float* dense, int64_t stride, hggcStream_t stream) const {
        using D = PagedMqaMobaDispatch<Scheduled>;
        auto* pos = positions.data_ptr<int>() + r.offset;
        auto* out = logits ? nullptr : indices.data_ptr<int>() + r.offset * 511;
        auto* q8 = static_cast<QPanel<true>*>(packed.data_ptr());
        auto* k = static_cast<KPanel<true>*>(keys.data_ptr());
        auto* scores = static_cast<float*>(records.data_ptr());
        auto* maxima = peaks.data_ptr<float>();
        auto* ids = local.data_ptr<int>();
        auto* rank = static_cast<unsigned*>(running.data_ptr());
        const int cols = (r.start + r.rows - 1) / 4;
        // Pool once and apply the same scale policy across all K shards.
        bool first_ready = false;
        unsigned* slow = nullptr;
        if (r.decode) {
            D::launch_prepare_bf16(q, q8, cache, table, k, pos, r.rows, r.start, 0, pitch, stream);
        } else {
            slow = reinterpret_cast<unsigned*>(k + MaxKeys / 16) + 1;
            D::clear(slow, 0, sizeof(unsigned), stream);
            // All three producers can only set the common scale flag.
            // The first score must observe outliers anywhere in the request.
            auto parent = at::cuda::getCurrentCUDAStream();
            bool overlap = Scheduled && r.rows >= 1536 && !is_compile_only();
            auto side = overlap ? at::cuda::getStreamFromPool() : parent;
            if (overlap && side == parent) side = at::cuda::getStreamFromPool();
            at::cuda::CUDAEvent ready, done;
            if (overlap) {
                ready.record(parent);
                ready.block(side);
            }
            if ((uintptr_t(q) & 7) == 0)
                D::run("fp8::pool_vec<true>", r.rows, 64, q, q8, pos, r.start, slow, r.rows);
            else
                D::run("fp8::pool8<true>", r.rows, 256, q, q8, pos, r.start, slow, false);
            // For a full first slab, check its scales during the actual
            // gather. Scan the remaining pages concurrently on the side
            // stream. A shorter leading slab uses the ordinary preparation.
            first_ready = Scheduled && !logits && r.rows >= 1536 && shard_tile() >= 512 &&
                          r.start >= ShardTokens + ShardTokens / 2 && aligned_cache(cache, pitch);
            if (first_ready)
                D::run("fp8::gather_mx_page<true>", MaxKeys / 16, 32, cache, table, k, MaxKeys, pitch, slow);
            const int skip = first_ready ? MaxKeys : 0;
            const c10::cuda::CUDAStreamGuard guard(side);
            D::run("check_page_scales<>", (cols - skip + 127) / 128, 128, cache, table + skip / 16, cols - skip, pitch,
                   slow);
            if (overlap) {
                done.record(side);
                done.block(parent);
            }
            // The panel flag is reusable. Keep the request flag separate
            // for later Q tiles that may overwrite this panel.
            if (first_ready && !is_compile_only())
                DG_HGGC_RUNTIME_CHECK(hggcMemcpyAsync(k + MaxKeys / 16, slow, sizeof(unsigned),
                                                      hggcMemcpyDeviceToDevice, stream));
        }
        for (int i = 0; i < r.rows;) {
            int n = std::min(shard_tile(), r.rows - i);
            // Do not pay for a second selection on rows before the first
            // boundary. All tiles still share the same request scale flag.
            int prefix = ShardTokens - r.start - i;
            if (!logits && prefix >= 512 && prefix < n) n = prefix / 512 * 512;
            // Only the windowed layout supports the compressed page selector.
            bool compact = !logits && n >= 512 && r.start + i >= 65536;
            n = compact ? n / 512 * 512 : std::min(n, 128);
            int start = r.start + i, end = start + n;
            auto* queries = q8 + i / 16;
            auto* dst = !logits && end <= ShardTokens ? out + i * 511 : ids;
            if (compact && end > ShardTokens) {
                run_compact<Scheduled>(queries, cache, table, pitch, out + i * 511, n, start, slow, stream,
                                       first_ready && i == 0);
                i += n;
                continue;
            }
            for (int offset = 0; offset < end;) {
                auto [base, span, width, local_start, visible, full] = shard_at(offset, start, end);
                auto* pages = table + offset / 64;
                if (!r.decode) {
                    auto flag = reinterpret_cast<unsigned*>(k + width / 16);
                    if (!is_compile_only())
                        DG_HGGC_RUNTIME_CHECK(hggcMemcpyAsync(flag, slow, sizeof(unsigned),
                                                             hggcMemcpyDeviceToDevice, stream));
                    if (compact && aligned_cache(cache, pitch))
                        D::run("fp8::gather_mx_page<true>", width / 16, 32, cache, pages, k, visible, pitch, flag);
                    else
                        D::run(compact ? "fp8::pack4<true, true>" : "fp8::pack4<true>", width / 16, 256,
                               cache, pages, k, visible, pitch, flag);
                }
                if (compact) {
                    D::launch_row_score(queries, k, scores, maxima, n, local_start, width, stream);
                    D::launch_row_topk(queries, k, scores, maxima, dst, scratch.data_ptr(), n, local_start, width,
                                       stream);
                } else {
                    auto score = r.decode ? D::launch_score_bf16 : D::launch_score_pipeline;
                    bool grouped = !logits && width > 16384;
                    score(queries, cache, pages, k, scores, maxima, n, local_start, width, pitch, r.decode, grouped,
                          stream);
                    if (grouped)
                        D::run(full ? "decode_select<1024, 12, 16, int, true>" : "decode_select<1024, 12, 16>",
                               n, 1024, scores, maxima, dst, local_start, width);
                    else if (!logits)
                        D::launch_topk(scores, maxima, dst, n, local_start, width, false, stream, scratch.data_ptr());
                }
                if (logits) {
                    if (!is_compile_only())
                        DG_HGGC_RUNTIME_CHECK(hggcMemcpy2DAsync(dense + i * stride + offset / 4, stride * sizeof(float),
                                                               scores, width * sizeof(float), visible * sizeof(float),
                                                               n, hggcMemcpyDeviceToDevice, stream));
                } else if (end > ShardTokens) {
                    D::run("merge_shard<false>", n, 256, queries, k, scores, ids, rank, out + i * 511, base / 4,
                           width, scratch.data_ptr(), false, !full, cache, table, pitch);
                }
                offset += span;
            }
            i += n;
        }
    }

    // All auxiliary work rejoins the caller stream before scratch reuse.
    // Capture after warm-up with fixed input addresses and request metadata.
    void launch(const torch::Tensor& q, const torch::Tensor& cache, const torch::Tensor& table,
                float* dense = nullptr, int64_t stride = 0, bool refine = false) const {
        auto stream = current_stream();
        if (fused_q) return run_fused_decode(q,cache,table);
        if (!decode.empty()) run_decode(q, cache, table);
        const bool want_isa = get_env<int>("DG_MOBA_ROW_ISA", 1) != 0;
        for (auto r : requests) {
            auto* src = static_cast<const uint16_t*>(q.data_ptr()) + r.offset * 32 * 256;
            auto* pages = table.data_ptr<int>() + (table.dim() == 1 ? 0 : r.batch * table.stride(0));
            if (!logits && r.start + r.rows <= ShardTokens) {
                WorkspaceLayout p(r.rows, r.start, tile, Row);
                dispatch_moba({src, cache.data_ptr(), pages, positions.data_ptr<int>() + r.offset,
                               indices.data_ptr<int>() + r.offset * 511, static_cast<uint16_t*>(packed.data_ptr()),
                               keys.data_ptr(), records.data_ptr(), peaks.data_ptr<float>(), scratch.data_ptr(),
                               cache.stride(0), r.rows, r.start, int(p.width), int(p.tile), int(p.q_stride),
                               int(p.record_words), int(p.peak_words), 0, Row, p.windowed, false, true}, refine);
            } else {
                if (want_isa && !r.decode && !logits) {
                    try {
                        run_long<true>(r, src, cache.data_ptr(), pages, cache.stride(0), dense, stride, stream);
                        continue;
                    } catch (const ScheduleUnavailable&) {
                        TORCH_WARN_ONCE("MoBA shard schedule unavailable, using the compiler schedule");
                    }
                }
                run_long<false>(r, src, cache.data_ptr(), pages, cache.stride(0), dense, stride, stream);
            }
        }
    }
};

// Fixed-capacity graph with device-side request metadata. Per-request K
// panels and score tiles are reused serially. Short queries share a grid.
struct DynamicMobaPlan {
    int64_t rows, batch, limit, max_q, tile, width;
    torch::Tensor positions, indices, requests, packed, keys, scores, peaks, local, carry;

    DynamicMobaPlan(int64_t rows, int64_t batch, int64_t limit, int64_t max_q,
                    int64_t tile_size, const torch::Device& device)
        : rows(rows), batch(batch), limit(limit), max_q(max_q) {
        TORCH_CHECK(device.is_cuda() && rows > 0 && rows <= MaxContext && batch > 0 && batch <= MaxContext,
                    "invalid dynamic MoBA capacity");
        TORCH_CHECK(limit > 0 && limit <= MaxContext && max_q > 0 && max_q <= rows && max_q <= limit,
                    "invalid dynamic MoBA span");
        TORCH_CHECK(!tile_size || (tile_size >= 64 && tile_size <= 4096 && tile_size % 64 == 0),
                    "invalid dynamic MoBA tile size");
        bool flat = max_q <= 4;
        tile = std::min<int64_t>(flat ? rows : max_q, tile_size ? tile_size : 1024);
        width = std::clamp<int64_t>(((limit - 1) / 4 + 127) / 128 * 128, 128, MaxKeys);
        auto ints = torch::TensorOptions().device(device).dtype(torch::kInt32);
        positions = torch::empty({rows}, ints);
        indices = torch::empty({rows, 511}, ints);
        static_assert(sizeof(DynamicRequest) == 4 * sizeof(int));
        requests = torch::empty({flat ? rows : batch, 4}, ints);
        // An interleaved warp can prime K with any Q panel of a 256-row
        // stripe. Pad from the last tile origin even for 64/192-row tiles.
        int64_t padded_q = (max_q - 1) / tile * tile + (tile + 255) / 256 * 256;
        int64_t words = flat ? tile * DecodeBatch::Words : padded_q * sizeof(QPanel<true>) / (16 * sizeof(int));
        packed = torch::empty({words}, ints);
        keys = torch::empty({flat ? 0 : width / 16 * int64_t(sizeof(KPanel<true>) / sizeof(int)) + 1}, ints);
        // A mixed request uses either the compressed prefill grid or up
        // to four direct decode rows. Reuse the larger of the two slabs.
        int64_t padded = (tile + 63) / 64 * 64;
        int64_t direct = flat ? tile : 4;
        int64_t peak_words = !flat && width >= 16384 ? padded / 2 : 0;
        int64_t slots = flat ? 511 : sizeof(RankedCandidates) / sizeof(int);
        int64_t words_per_row = width >= 16384 ? width / 4 : width * 3 / 4;
        scores = torch::empty({flat ? direct * width : std::max(direct * width, padded * words_per_row)}, ints);
        peaks = torch::empty({std::max(direct, peak_words) * (width / 16)}, ints);
        local = torch::empty({!flat && width < 16384 ? std::max<int64_t>(tile, 4 * 511) : tile * slots}, ints);
        carry = torch::empty({(limit - 1) / 4 > MaxKeys ? tile : 0, flat ? 511 : RankedCandidates::Limit}, ints);
    }

    int64_t workspace_bytes() const {
        return requests.nbytes() + packed.nbytes() + keys.nbytes() + scores.nbytes() + peaks.nbytes() +
               local.nbytes() + carry.nbytes();
    }

    const int* metadata(const torch::Tensor& x, int extra = 0) const {
        TORCH_CHECK(x.device() == positions.device() && x.scalar_type() == torch::kInt32 && x.is_contiguous() &&
                        x.dim() == 1 && x.size(0) == batch + extra, "invalid dynamic MoBA metadata");
        return x.data_ptr<int>();
    }

    int64_t check_history(const torch::Tensor& history, bool mapped) const {
        TORCH_CHECK(history.device() == positions.device() && history.scalar_type() == torch::kInt32 &&
                        history.is_contiguous() && history.dim() == 2 && history.size(1) == 512 &&
                        history.size(0) > 0 && history.size(0) <= INT_MAX / 512 &&
                        (mapped || history.size(0) >= batch), "expected int32 MoBA history [slots, 512]");
        return history.size(0);
    }

    std::tuple<torch::Tensor, torch::Tensor> reuse_anchors(const torch::Tensor& offsets, const torch::Tensor& starts,
                                                         const std::optional<torch::Tensor>& slots,
                                                         const torch::Tensor& history) const {
        const c10::DeviceGuard guard(positions.device());
        int capacity = int(check_history(history, slots.has_value()));
        PagedMqaMobaDispatch<false>::run("dynamic::prepare<true, true>", rows, 256, metadata(offsets, 1),
                                        metadata(starts), slots ? metadata(*slots) : nullptr, (const int*)nullptr,
                                        (const int*)nullptr, history.data_ptr<int>(), (DynamicRequest*)nullptr,
                                        indices.data_ptr<int>(), positions.data_ptr<int>(), int(batch), int(rows),
                                        int(max_q), int(limit), capacity);
        return {indices, positions};
    }

    // Plan for the captured capacities. The selector reads the actual
    // causal boundary on device, including partial and empty K shards.
    template <bool Scheduled>
    static void prefill(const QPanel<true>* q, const KPanel<true>* k, float* codes, float* peaks,
                        RankedCandidates* candidates, unsigned* prior, int* out, DynamicTile span, int width,
                        const void* cache, const int* pages, int64_t pitch, hggcStream_t stream) {
        using D = PagedMqaMobaDispatch<Scheduled>;
        q += span.first / 16;
        const int rows = (span.rows + 63) / 64 * 64;
        const auto* keys = reinterpret_cast<const uint16_t*>(codes);
        if (width >= 16384) {
            if (rows % 512 == 0) {
                // Keep the balanced producer for dense tiles. A skipped
                // span sets the same guard as the explicit-scale path.
                D::template launch_vector_pipe<true, true>(q, k, codes, peaks, rows, width * 4, width, stream);
            } else {
                D::run("dynamic::partial<>", dim3(width / 64, (rows + 255) / 256), 32, q, k, codes, peaks, span, width);
            }
            int stripes = (rows + 255) / 256;
            D::run("dynamic::score_explicit<true>", dim3(stripes, std::min(width / 64, (256 + stripes - 1) / stripes)),
                   256, q, k, codes, peaks, span, width);
            int groups = (width + 16383) / 16384;
            int fan = groups <= 4 ? 1 : groups <= 5 ? 2 : 4;
            D::run(fmt::format("compact::select_vector<{}, {}, 4, true, true, false, false, false, false, DynamicTile>",
                               4 * groups, fan),
                   span.rows, 128, keys, peaks, candidates, static_cast<int*>(nullptr), width, span);
        } else {
            D::run("fp8::score_interleaved<1, false, 16, DynamicTile>", dim3(width / 64, (rows + 255) / 256), 32, q, k,
                   codes, peaks, span, width);
            int stripes = (rows + 255) / 256;
            D::run("dynamic::score_explicit<false>", dim3(stripes, std::min(width / 64, (256 + stripes - 1) / stripes)),
                   256, q, k, codes, peaks, span, width);
            int items = width <= 1024 ? 4 : width <= 2048 ? 8 : width <= 4096 ? 16 : width <= 8192 ? 32 : 64;
            D::run(fmt::format("dynamic::shortlist<{}>", items), span.rows, 256, keys, candidates, span, width, q, k,
                   out);
        }
        if (prior) D::run("dynamic::fold<>", span.rows, 256, candidates, prior, span, width);
        if (width >= 16384) {
            D::run(span.base ? "dynamic::evaluate<true>" : "dynamic::evaluate<false>", dim3(prior ? 2 : 8, span.rows),
                   128, q, k, candidates, codes, span, width, cache, pages, pitch);
            D::run(span.base ? "dynamic::finish<true>" : "dynamic::finish<false>", span.rows, 512, q, k, candidates,
                   prior, out, span, width, codes);
        }
        // With very few live pages the pilot can be underfilled for every
        // row. Avoid serializing their replay within a single CTA.
        const bool small = span.rows < 512 && width >= 16384;
        D::run(small ? "dynamic::recover<1>" : "dynamic::recover<>", small ? span.rows : (span.rows + 31) / 32,
               512, q, k, candidates, prior, out, span, width, cache, pages, pitch);
    }

    void launch(const torch::Tensor& q, const torch::Tensor& cache, const torch::Tensor& table,
                const int* offsets, const int* starts, const int* slots, const int* anchors,
                const int* reuse, int* history) const {
        using D = PagedMqaMobaDispatch<false>;
        auto stream = current_stream();
        auto* spans = reinterpret_cast<DynamicRequest*>(requests.data_ptr());
        auto* pos = positions.data_ptr<int>();
        auto* out = indices.data_ptr<int>();
        // The existing row producers take untyped four-byte words via
        // float*. Only the up-to-four-row decode branch writes FP32 logits.
        auto* x = static_cast<float*>(scores.data_ptr());
        auto* high = static_cast<float*>(peaks.data_ptr());
        auto* ids = local.data_ptr<int>();
        auto* pages = table.data_ptr<int>();
        auto* panel = static_cast<KPanel<true>*>(keys.data_ptr());
        auto* buf = packed.data_ptr();
        const int capacity = int(table.size(0));
        const auto pitch = cache.stride(0);
        const bool flat = max_q <= 4;
        const int columns = (limit - 1) / 4;
        const int threads = width <= 1024 ? 256 : width <= 2048 ? 512 : 1024;
        const bool grouped = width > 24576;
        const int groups = grouped ? (width + 65535) / 65536 * 4 : 0;
        const int items = grouped ? 12 : (width + threads * 4 - 1) / (threads * 4) * 4;
        const auto select = fmt::format("decode_select<{}, {}, {}, DynamicTile>", threads, items, groups);
        if (!flat) {
            D::clear(pos, -1, positions.nbytes(), stream);
            D::clear(out, -1, indices.nbytes(), stream);
        }
        D::run(flat ? "dynamic::prepare<true>" : "dynamic::prepare<false>", flat ? rows : batch, 256, offsets,
               starts, slots, anchors, reuse, history, spans, out, pos, int(batch), int(rows), int(max_q),
               int(limit), capacity);
        for (int b = 0; b < (flat ? 1 : batch); ++b) {
            DynamicTile span{spans + b, table.stride(0), flat ? -1 : 0, 0, 0};
            if (!flat) {
                auto* slow = reinterpret_cast<unsigned*>(panel + width / 16);
                D::clear(slow, 0, sizeof(unsigned), stream);
                D::run("fp8::pool8<true, DynamicTile>", max_q, 256, q.data_ptr(), buf, pos, span, slow, false);
                if (columns > width)
                    D::run("check_page_scales<DynamicTile>", (columns + 127) / 128, 128, cache.data_ptr(), pages, span,
                           pitch, slow);
            }
            int count = flat ? rows : max_q;
            for (int first = 0; first < count; first += tile) {
                int n = std::min(int(tile), count - first);
                span = {flat ? spans + first : spans + b, table.stride(0), flat ? -1 : first, 0, n};
                if (flat || !first) D::run("pool<DynamicTile>", flat ? n : 4, 256, q.data_ptr(), buf, pos, span, true);
                for (int base = 0; base < std::max(1, columns); base += width) {
                    span.base = base;
                    if (!flat) {
                        auto* slow = reinterpret_cast<unsigned*>(panel + width / 16);
                        // Keep shard origins fixed. A short final shard needs
                        // only one padded page group plus its scale flag.
                        int slab = base ? std::clamp((columns - base + 1023) / 1024 * 1024, 16384, int(width)) : width;
                        bool aligned = RaggedMobaPlan::aligned_cache(cache.data_ptr(), pitch);
                        if (aligned && n < 512 && slab >= 16384)
                            D::run("dynamic::gather<4>", slab / 64, 128, cache.data_ptr(), pages, panel, span, pitch, slow);
                        else
                            D::run(aligned ? "dynamic::gather<>" : "fp8::pack4<true, true, DynamicTile>", slab / 16,
                                   aligned ? 32 : 256, cache.data_ptr(), pages, panel, span, pitch, slow);
                        if (slab != width && !is_compile_only())
                            DG_HGGC_RUNTIME_CHECK(hggcMemcpyAsync(panel + slab / 16, slow, sizeof(unsigned),
                                                                  hggcMemcpyDeviceToDevice, stream));
                        auto* candidates = static_cast<RankedCandidates*>(local.data_ptr());
                        auto* prior = carry.numel() ? static_cast<unsigned*>(carry.data_ptr()) : nullptr;
                        auto* query = static_cast<const QPanel<true>*>(buf);
                        static const bool isa = get_env<int>("DG_MOBA_ROW_ISA", 1) != 0;
                        bool scheduled = isa && width >= 16384 && n % 512 == 0;
                        if (scheduled) {
                            try {
                                prefill<true>(query, panel, x, high, candidates, prior, out, span, slab,
                                              cache.data_ptr(), pages, pitch, stream);
                            } catch (const ScheduleUnavailable&) {
                                TORCH_WARN_ONCE("MoBA ordered schedule unavailable, using the compiler schedule");
                                scheduled = false;
                            }
                        }
                        if (!scheduled)
                            prefill<false>(query, panel, x, high, candidates, prior, out, span, slab, cache.data_ptr(),
                                           pages, pitch, stream);
                    }
                    if (!flat && first) continue;
                    int direct = flat ? n : 4;
                    // In a mixed graph these CTAs also launch on prefill
                    // requests and on empty shards. Cover four pages per
                    // CTA so inactive rows need fewer metadata probes.
                    bool repeat = width > 32768;
                    bool wide = !flat && repeat;
                    const char* score = wide ? "decode_score<4, 4, DynamicTile>" :
                                        repeat ? "decode_score<2, 2, DynamicTile>" : "decode_score<2, 1, DynamicTile>";
                    D::run(score, dim3(width / (wide ? 64 : 32), direct), repeat ? 128 : 256, buf, cache.data_ptr(),
                           pages, x, high, span, int(width), pitch, grouped);
                    D::run(select, direct, threads, x, high, ids, span, int(width));
                    D::run(base ? "dynamic::rank<true>" : "dynamic::rank<false>", direct, 512, x, ids,
                           carry.numel() ? carry.data_ptr() : nullptr, out, span, int(width));
                }
            }
        }
        if (anchors)
            D::run("dynamic::save_anchors<>", batch, 256, offsets, slots, anchors, history, out, pos, int(rows),
                   capacity);
    }
};

} // namespace deep_gemm::paged_mqa_moba_logits
