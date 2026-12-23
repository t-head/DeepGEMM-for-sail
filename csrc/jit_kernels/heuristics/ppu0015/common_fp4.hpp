#pragma once
#include <algorithm>
#include <cassert>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include <torch/torch.h>
#include "../../../utils/math.hpp"
#include "../../../utils/layout.hpp"
#include "../../../utils/system.hpp"
#include "../../../utils/utils.hpp"
#include "../ppu0010/runtime_lut.hpp"
#include "../ppu0010/common_preprocess.hpp"
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/epilogue/epilogue_traits.cuh>
using namespace deep_gemm;
namespace deep_gemm_fp4_common {

// ============================================================================
// MXFP4 Scales Layout Check & Preprocess Utilities
// ============================================================================

/// Check whether the MXFP4 scale tensor has the correct layout (uint16, M/N-major)
// NOTE: Only the canonical packed layouts are accepted: an M/N-major scale as produced by
// `preprocess_mxfp4_scales`, or its degenerate form when a dim has extent 1. Tensors
// whose strides carry padding (for example a row slice of a larger buffer) are
// rejected on purpose, even though they may be M/N-major.
inline bool check_mxfp4_scales_layout(const torch::Tensor& scale) {
    if (scale.dtype() != torch::kUInt16) return false;

    // The canonical layout is always M/N-major: stride_MN == 1, stride_K == MN, stride_G == MN * K.
    int64_t target_stride[3] = {};
    if (scale.dim() == 2) {
        const auto mn = scale.size(0);
        target_stride[0] = 1;
        target_stride[1] = mn;
    } else if (scale.dim() == 3) {
        const auto mn = scale.size(1);
        const auto k = scale.size(2);
        target_stride[0] = mn * k;
        target_stride[1] = 1;
        target_stride[2] = mn;
    } else {
        return false;
    }

    // The stride of an extent-1 dim never participates in the address computation, so it is
    // **unobservable** and must NOT be compared: for example a (G, 1, K) scale is byte-identical
    // whether its MN stride is K or 1, which means that its stride might be (K, 1, 1) or (K, K, 1).
    for (int64_t i = 0; i < scale.dim(); ++i) {
        if (scale.size(i) > 1 && scale.stride(i) != target_stride[i]) return false;
    }
    return true;
}

// Compatibility entry point; scale layout conversion is owned by the unified preprocessor.
using deep_gemm_preprocess_common::preprocess_mxfp4_scales;

/// Post-preprocess for forward compatibility (grouped tensor already uint16 but not transposed)
inline torch::Tensor post_preprocess_mxfp4_scales(const torch::Tensor& scale) {
    if (scale.dtype() == torch::kUInt16 && scale.is_contiguous() && scale.dim() == 3) {
        return scale.permute({0, 2, 1}).contiguous().permute({0, 2, 1});
    }
    return scale;
}

// ============================================================================

using TileConfig = std::map<std::tuple<int, int, int>, std::tuple<int, int, int>>;

inline const TileConfig& get_tile_config_normal() {
    static const TileConfig config = {
        {{16, 64, 128}, {16, 32, 3}},
        {{16, 64, 256}, {16, 16, 4}},
        {{32, 128, 128}, {32, 64, 2}},
        {{32, 64, 128}, {32, 32, 2}},
        {{64, 64, 128}, {32, 64, 3}},
        {{64, 128, 128}, {32, 64, 2}},
        {{128, 128, 128}, {32, 64, 2}},
        {{128, 256, 64}, {64, 64, 3}},
    };
    return config;
}

inline const TileConfig& get_tile_config_smallK() {
    static const TileConfig config = {
        {{16, 64, 128}, {16, 16, 2}},
        {{32, 64, 128}, {16, 32, 2}},
        {{32, 128, 128}, {16, 64, 2}},
        {{64, 128, 128}, {32, 64, 2}},
        {{64, 256, 128}, {32, 64, 2}},
    };
    return config;
}

// uint16 scale storage, including the AIU bank-conflict padding. cosize omits
// the unused tail of the last stage, so callers subtract the second result once.
inline constexpr std::pair<int, int> get_sf_per_stage_size(int block_mn, int block_k) {
    const int bytes = block_mn * ((block_k + 31) / 32) * 2;
    return block_mn <= 64 ? std::pair{bytes, 0}
                         : std::pair{bytes + 32 * ((block_mn + 63) / 64), 32};
}

std::tuple<int, int, int> get_smem_config_fp4(int num_stages, int block_m, int block_n, int warp_m, int warp_n,
                                              int block_k, int shape_n, bool has_bias,
                                              bool enable_act_and_quant_fusing, int bpp = 1) {
    // Try swizzle first, as it does not waste shared memory
    int swizzle_mode = 128;
    int block_n_padding = 0;
    int warp_on_m = block_m / warp_m;

    int smem_a_per_stage = block_m * block_k;
    int smem_b_per_stage = block_n * block_k;

    auto [smem_sfa_per_stage, invalid_sfa_element_size] = get_sf_per_stage_size(block_m, block_k);
    auto [smem_sfb_per_stage, invalid_sfb_element_size] = get_sf_per_stage_size(block_n, block_k);

    int smem_size_d = 0;  // default: using CollectiveEpilogueNoTsm
    int smem_size_a = num_stages * smem_a_per_stage * bpp;
    int smem_size_b = num_stages * smem_b_per_stage * bpp;
    int smem_size_sfa = num_stages * smem_sfa_per_stage * bpp - invalid_sfa_element_size;
    int smem_size_sfb = num_stages * smem_sfb_per_stage * bpp - invalid_sfb_element_size;

    // re-calculate epilogue smem size to fit into different epilogue type
    if (shape_n % 2 != 0 || has_bias) {
        // using CollectiveEpilogueWithTsm
        smem_size_d = warp_on_m * 16 * block_n * static_cast<int>(sizeof(float));
    } else if (enable_act_and_quant_fusing) {
        // using CollectiveEpilogueSiluAndMulPostQuant
        smem_size_d = (block_m * ((block_n / 2) + 4)) * static_cast<int>(sizeof(float)); // 4 means padding
    }

    int smem_size = std::max(smem_size_d, smem_size_a + smem_size_b + smem_size_sfa + smem_size_sfb);

    // Swizzle and padding are not compatible
    DG_HOST_ASSERT((swizzle_mode > 0) + (block_n_padding > 0) <= 1);
    return std::make_tuple(smem_size, swizzle_mode, block_n_padding);
}

int get_fused_smem_size_fp4(int num_stages, int block_m, int block_n, int block_k,
                            bool enable_act_quant_fusing) {
    const auto round_up_128 = [](int value) { return ceil_div(value, 128) * 128; };
    const auto [sfa_per_stage, invalid_sfa_size] = get_sf_per_stage_size(block_m, block_k);
    const auto [sfb_per_stage, invalid_sfb_size] = get_sf_per_stage_size(block_n, block_k);
    // fp4 is stored as uint8, so the element size of A/B is 1 byte
    const int smem_a_size = round_up_128(num_stages * block_m * block_k);
    const int smem_b_size = num_stages * block_n * block_k;
    const int smem_sfa_size = num_stages * sfa_per_stage - invalid_sfa_size;
    const int smem_sfb_size = num_stages * sfb_per_stage - invalid_sfb_size;
    // `Fp4FusedMoeEpilogue::kSmemSize`, which is 0 for the default (bf16) epilogue
    const int epilogue_smem_size = enable_act_quant_fusing
        ? round_up_128(block_m * (block_n / 2 + 4) * static_cast<int>(sizeof(float)))
        : 0;
    return std::max(smem_a_size + smem_b_size, epilogue_smem_size) + smem_sfa_size + smem_sfb_size;
}

// Shared memory a single CU exposes; the occupancy model below divides by it.
inline constexpr int kPpuSmemCapacity = 262144;

int get_smem_occ(int block_m, int block_n, int block_k, int num_stages, int warp_m, int warp_n, int shape_n, bool has_bias, bool enable_act_and_quant_fusing) {
    if (block_m == 0) {
        return 0;
    }

    // use static suppose.
    int smem_size = std::get<0>(get_smem_config_fp4(num_stages, block_m, block_n, warp_m, warp_n, block_k, shape_n, has_bias, enable_act_and_quant_fusing));
    return kPpuSmemCapacity / smem_size;
}

using ConfigResult = std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>;

// Launch shapes that use the overlap-prologue prefetch; anything else keeps the base kernel.
// Key = the six kernel-identity fields of ConfigResult (num_sms is launch geometry, the smem config
// is derived), so the host is the only authority here: the device predicate just asserts the structural
// contract and adding a row needs no device change. The dynamic-tile kernel does not consult this
// table; it gates per builder on the device.
// Rows were A/B'd on case 1 (G=4, m/group=8192, N=6144, packed K=3584), 3 paired kineto reps; the
// comments give the delta, vreg and CTAs/CU.
// Measured slower -- do not add (warp = warp_m x warp_n):
//   256x128x128/s3 warp 64x64 (+8.3%, spills)   128x256x128/s4 warp 64x64 (+8.2%, spills)
//   32x256x128/s3  warp 32x64 (+6.7%)           64x256x128/s3  warp 32x64 (+1.3%)
//   256x128x128/s3 warp 64x32 (+1.1%)           128x64x128/s3  warp 64x32 (+0.6%)
//   128x128x64/s4  warp 64x64 (+0.4%)           and every shape at or below 4096 outputs (worst +1.2%)
inline constexpr std::tuple<int, int, int, int, int, int> kOverlapPrologueMeasured[] = {
    {256, 256, 128, 64, 64, 3},  // case 1: -4.22%, 232 regs / 0 stack, 1 CTA/CU
    {256, 256, 128, 64, 64, 2},  // case 1: -2.01%, 232/0, 1 CTA/CU
    {256, 256,  64, 64, 64, 3},  // case 1: -1.80%, 200/0, 1 CTA/CU
    {128, 256, 128, 64, 64, 3},  // case 1: -2.01%, 256/0, 1 CTA/CU
    {128, 256, 128, 64, 32, 3},  // case 1: -3.65%, 184/0, 1 CTA/CU
    {128, 256,  64, 64, 64, 3},  // case 1: -2.00%, 200/0, 2 CTA/CU
    {128, 128, 128, 32, 64, 2},  // case 1: -3.38%, 152/0, 3 CTA/CU
    {128, 128,  64, 64, 64, 3},  // case 1: -1.40%, 200/0, 3 CTA/CU
};

inline bool overlap_prologue_measured(const ConfigResult& config) {
    const auto& [num_sms, block_m, block_n, block_k, warp_m, warp_n, num_stages, smem] = config;
    (void)num_sms;
    (void)smem;
    for (const auto& row : kOverlapPrologueMeasured) {
        const auto& [rbm, rbn, rbk, rwm, rwn, rnst] = row;
        if (block_m == rbm && block_n == rbn && block_k == rbk && warp_m == rwm &&
            warp_n == rwn && num_stages == rnst) {
            return true;
        }
    }
    return false;
}

// Host mirror of the overlap kernel's contract; the device side (CollectiveMmaScaleFp4OverlapPrologue::
// use_overlap_prologue plus the kernel's static_asserts) stays the authority for what the kernel code
// needs and this must remain a subset of it, otherwise the JIT fails to compile. `k` and `block_k` are
// both packed, `smem_size` is the shared memory the launch will request for this configuration.
inline bool use_overlap_prologue(const ConfigResult& config, GemmType gemm_type, int num_groups,
                                 int expected_m, int m, int n, int k, int n_expand,
                                 bool has_bias, bool enable_sbo_overlap,
                                 bool enable_act_and_quant_fusing) {
    const auto& [num_sms, block_m, block_n, block_k, warp_m, warp_n, num_stages, smem_cfg] = config;
    const int smem_size = std::get<0>(smem_cfg);
    // The epilogue must not need shared memory: the overlap-prologue prefetch fills the mainloop's stage
    // slots. bias / odd N select the TSM epilogue, fused act+quant reuses the mainloop storage.
    const bool smem_free_epilogue = !has_bias && n % 2 == 0 && !enable_act_and_quant_fusing;
    // Only the N_EXPAND=1, sbo=false kernel is instantiated, and the tail must be able to issue a
    // full set of successor K-blocks.
    const bool kernel_contract = n_expand == 1 && !enable_sbo_overlap &&
                                 ceil_div(k, block_k) > num_stages;
    // Only the launch shapes measured faster with the prefetch.
    const bool measured_config = overlap_prologue_measured(config);
    // A single wave has no successor tile, so the prefetch would only cost.
    // NoPad: m is the exact total valid rows and per-group rounding only adds tiles, so this is a lower
    // bound -- it may skip a profitable shape but never enables a single-wave launch.
    // Masked: m is the per-expert capacity and valid rows are on the device, so no bound exists; use the
    // selector's expected_m * num_groups estimate. It can misjudge both ways, but a CTA with no successor
    // still runs the base mainloop, leaving only the kernel-level cost (+4-7% on a 16-tile launch).
    // `ctas` uses smem-only occupancy, an upper bound, so the wave count comes out low.
    const int tiles = gemm_type == GemmType::MGroupedMasked
                          ? num_groups * ceil_div(expected_m, block_m) * ceil_div(n, block_n)
                          : ceil_div(m, block_m) * ceil_div(n, block_n);
    const int ctas = num_sms * std::max(1, kPpuSmemCapacity / smem_size);
    const bool enough_waves = ceil_div(tiles, ctas) > 1;
    return smem_free_epilogue && kernel_contract && measured_config && enough_waves;
}


ConfigResult get_best_configs_dense_ppu1v5(int m, int n, int k, int num_groups, int num_sms, bool has_bias, bool enable_act_and_quant_fusing) {
    std::vector<int> block_ms = {256, 128, 64, 32, 16};
    std::vector<int> block_ns = {256, 128, 64, 32, 16};

    auto fix_wave_saturate = [num_sms](int x) -> int { return x == 0 ? num_sms : x; };

    auto get_num_waves = [m, n, num_groups, num_sms](int bm, int bn) -> int {
        if (bm == 0)
            return 0;
        return ceil_div(ceil_div(m, bm) * ceil_div(n, bn) * num_groups, num_sms);
    };

    auto get_last_wave_util = [m, n, num_groups, num_sms, fix_wave_saturate](int bm, int bn) -> int {
        return fix_wave_saturate((ceil_div(m, bm) * ceil_div(n, bn) * num_groups) % num_sms);
    };

    auto get_block_utils = [](int dim, int bm) -> double {
        if (bm == 0)
            return 0.0;
        if (dim % bm != 0) {
            return ((dim / double(bm)) / ((dim + bm - 1) / bm));
        } else {
            return 1.0;
        }
    };

    auto get_block_ai = [](int block_m, int block_n) -> double {
        return double(block_m * block_n) / (block_m + block_n);
    };

    auto get_warp_mn_dense = [n, k](int block_m_, int block_n_) -> std::tuple<int, int, int, int> {
        if (block_m_ == 0 || block_n_ == 0) {
            return {0, 0, 0, 0};
        }

        int warp_m_ = block_m_ / 2;
        int warp_n_ = block_n_ / 2;

        if (block_m_ >= 128 && block_n_ == 256) {
            warp_m_ = block_m_ / 4;
            warp_n_ = block_n_ / 4;
        } else if (block_m_ == 32 && block_n_ >= 64) {
            warp_m_ = 32;
            warp_n_ = block_n_ / 4;
        } else if (block_n_ == 32 && n <= 128 && block_m_ >= 64) {
            warp_m_ = block_m_ / 4;
            warp_n_ = 32;
        } else if (block_m_ == 128 || block_m_ == 256 || (block_m_ == 192 && block_n_ >= 32)) {
            warp_m_ = block_m_ / 4;
            warp_n_ = (block_n_ != 32) ? block_n_ / 2 : block_n_;
        } else if (block_m_ == 16) {
            warp_m_ = 16;
            block_n_ = (n < 512) ? 64 : block_n_;
            warp_n_ = 16;
        } else if (block_n_ == 128 || block_n_ == 256) {
            warp_m_ = (block_m_ != 32) ? block_m_ / 2 : block_m_;
            warp_n_ = block_n_ / 4;
        } else if (block_n_ == 16) {
            warp_n_ = 16;
        }

        return {block_m_, block_n_, warp_m_, warp_n_};
    };

    int best_block_m = 0, best_block_n = 0;
    for (int block_m : block_ms) {
        std::vector<int> block_ns_after_filter;
        bool use_loose_filter = (m >= 128 && k >= 2048) || m >= 256;
        for (int bn : block_ns) {
            if (use_loose_filter) {
                if (bn != n && n >= 1) {
                    block_ns_after_filter.push_back(bn);
                }
            } else {
                if ((block_m <= 128 || bn <= 128) && (bn != n && n >= 1) && !(block_m == 16 && bn == 32)) {
                    block_ns_after_filter.push_back(bn);
                }
            }
        }

        for (int block_n : block_ns_after_filter) {
            bool success = false;
            int num_waves = get_num_waves(block_m, block_n);
            int best_num_waves = get_num_waves(best_block_m, best_block_n);
            double num_utils = get_block_utils(m, block_m) * get_block_utils(n, block_n);
            double best_num_utils = get_block_utils(m, best_block_m) * get_block_utils(n, best_block_n);

            auto [tmp_block_m, tmp_block_n, tmp_warp_m, tmp_warp_n] = get_warp_mn_dense(block_m, block_n);
            auto [tmp_best_block_m, tmp_best_block_n, tmp_best_warp_m, tmp_best_warp_n] = get_warp_mn_dense(best_block_m, best_block_n);
            int num_occ = get_smem_occ(tmp_block_m, tmp_block_n, 128, 2, tmp_warp_m, tmp_warp_n, n, has_bias, enable_act_and_quant_fusing);
            int best_num_occ = get_smem_occ(tmp_best_block_m, tmp_best_block_n, 128, 2, tmp_best_warp_m, tmp_best_warp_n, n, has_bias, enable_act_and_quant_fusing);

            if (best_block_m == 0 || best_block_n == 0) {
                success = true;
            } else if (m <= 256 || n < 512) {
                double occ_wave = double(num_waves) / num_occ;
                double best_occ_wave = double(best_num_waves) / best_num_occ;
                double ai_util = get_block_ai(block_m, block_n);
                double best_ai_util = get_block_ai(best_block_m, best_block_n);

                bool valid_occ = (double(num_occ) / best_num_occ) >= 1.0;
                bool valid_wave = (occ_wave / best_occ_wave) <= 1.0;
                bool valid_util = (num_utils / best_num_utils) >= 1.0;
                bool valid_ai = (ai_util / best_ai_util) >= 1.0;

                int score = (valid_wave ? 1 : 0) + (valid_util ? 1 : 0) + (valid_occ ? 1 : 0) + (valid_ai ? 1 : 0);
                success = score >= 3;
            } else if (num_waves < best_num_waves) {
                success = true;
            } else if (num_waves == best_num_waves) {
                int util = get_last_wave_util(block_m, block_n);
                int best_util = get_last_wave_util(best_block_m, best_block_n);
                success = util > best_util;
                if (util == best_util) {
                    success |= (block_m == best_block_m && block_n < best_block_n);
                    success |= (block_n == best_block_n && block_m < best_block_m);
                    success |= (block_m != best_block_m && block_n > best_block_n);
                }
            }

            if (success) {
                best_block_m = block_m;
                best_block_n = block_n;
            }
        }
    }

    // small m hbm bound or latency bound, wave is not useful, for better occ for 810e hbm bound, use smallest blockN for m16
    if (m < 20 && n < 512) {
        best_block_m = 16;
        best_block_n = 64;
    }

    DG_HOST_ASSERT(best_block_m != 0 && best_block_n != 0);

    // Always pick the longest one
    int block_k = 128;
    if (k <= 256) {
        block_k = 64;
    }
    if (k >= 4096 && ((best_block_m <= 32 && best_block_n <= 64) || (best_block_m == 64 && best_block_n == 128))) {
        block_k = 256;
    }

    int num_waves = get_num_waves(best_block_m, best_block_n);
    int num_min_sms = num_sms;
    DG_HOST_ASSERT(num_min_sms <= num_sms);

    auto [bm_out, bn_out, warp_m, warp_n] = get_warp_mn_dense(best_block_m, best_block_n);

    std::vector<int> stage_candidates;
    for (int s : {8, 7, 6, 5, 4, 3, 2}) {
        if (s <= k / block_k) {
            stage_candidates.push_back(s);
        }
    }
    if (stage_candidates.empty()) {
        stage_candidates = {2};
    }

    int best_num_stages = 0;
    std::tuple<int, int, int> best_smem_config;
    const int ppu_capacity = 262144;

    for (int num_stages : stage_candidates) {
        best_smem_config = get_smem_config_fp4(num_stages, bm_out, bn_out, warp_m, warp_n, block_k, n, has_bias, enable_act_and_quant_fusing);
        if (std::get<0>(best_smem_config) <= ppu_capacity) {
            best_num_stages = num_stages;
            break;
        }
    }

    DG_HOST_ASSERT(std::get<0>(best_smem_config) != 0);
    DG_HOST_ASSERT(best_num_stages != 0);

    return std::make_tuple(std::min(num_min_sms, num_sms), bm_out, bn_out, block_k, warp_m, warp_n, best_num_stages,
                           best_smem_config);
}

// BM is selected jointly with BN. Carry the companion dimensions through
// the small-M and model-specific rules so callers need not repeat the search.
struct GroupedFP4Shape {
    int block_m, block_n, block_k, warp_m, warp_n, fixed_stages;
};

inline GroupedFP4Shape select_fp4_block_m(int m, int n, int k, int num_groups, int num_sms,
                                         bool has_bias, bool enable_act_and_quant_fusing,
                                         int max_block_n, int min_block_n) {
    std::vector<int> block_ms = (k > 768) ? std::vector<int>{256, 128, 64, 32, 16} : std::vector<int>{128, 64, 32, 16};

    DG_HOST_ASSERT(max_block_n > 0 && (max_block_n & (max_block_n - 1)) == 0);
    DG_HOST_ASSERT(min_block_n > 0 && (min_block_n & (min_block_n - 1)) == 0);
    // SiluAndMulPostQuant fusing only supports block_n >= 64
    min_block_n = (enable_act_and_quant_fusing && min_block_n < 64) ? 64 : min_block_n;
    int bit_length = 32 - __builtin_clz(static_cast<unsigned>(max_block_n));
    int bit_length_min = 32 - __builtin_clz(static_cast<unsigned>(min_block_n)) - 1; // exponent of min_block_n
    // Include min_block_n in the descending power-of-two candidates.
    std::vector<int> block_ns;
    if (k >= 384) {
        for (int exp = bit_length - 1; exp > (bit_length_min - 1); --exp) {
            block_ns.push_back(1 << exp);
        }
    } else {
        for (int exp = bit_length - 2; exp > (bit_length_min - 1); --exp) {
            block_ns.push_back(1 << exp);
        }
    }

    auto fix_wave_saturate = [num_sms](int x) -> int { return x == 0 ? num_sms : x; };

    auto get_num_waves = [m, n, num_groups, num_sms](int bm, int bn) -> int {
        if (bm == 0)
            return 0;
        return ceil_div(ceil_div(m, bm) * ceil_div(n, bn) * num_groups, num_sms);
    };

    auto get_last_wave_util = [m, n, num_groups, num_sms, fix_wave_saturate](int bm, int bn) -> int {
        return fix_wave_saturate((ceil_div(m, bm) * ceil_div(n, bn) * num_groups) % num_sms);
    };

    auto get_block_utils = [](int dim, int bm) -> double {
        if (bm == 0)
            return 0.0;
        if (dim % bm != 0) {
            return ((dim / double(bm)) / ((dim + bm - 1) / bm));
        } else {
            return 1.0;
        }
    };

    auto get_block_ai = [](int block_m, int block_n) -> double {
        return double(block_m * block_n) / (block_m + block_n);
    };

    auto get_warp_mn_grouped = [n, k](int block_m_, int block_n_) -> std::tuple<int, int, int, int> {
        if (block_m_ == 0 || block_n_ == 0) {
            return {0, 0, 0, 0};
        }

        int warp_m_ = block_m_ / 2;
        int warp_n_ = block_n_ / 2;

        if (block_m_ > 128 && block_n_ == 256) {
            warp_m_ = block_m_ / 4;
            warp_n_ = block_n_ / 4;
        } else if (block_m_ == 64 && block_n_ >= 128) {
            warp_m_ = (k < 256) ? 64 : 32;
            warp_n_ = 64;
        } else if (block_m_ == 32 && block_n_ >= 64) {
            warp_m_ = 32;
            warp_n_ = (block_n_ <= 128) ? block_n_ / 2 : block_n_ / 4;
        } else if (block_n_ == 32 && n <= 128 && block_m_ >= 64) {
            warp_m_ = block_m_ / 4;
            warp_n_ = 32;
        } else if (block_m_ == 128 || (block_m_ == 256 && block_n_ >= 32)) {
            warp_m_ = 64;
            warp_n_ = (block_n_ <= 128) ? block_n_ / 2 : block_n_ / 4;
        } else if (block_m_ == 16) {
            warp_m_ = 16;
            block_n_ = (n < 512) ? 64 : block_n_;
            warp_n_ = 16;
        } else if (block_n_ == 128 || block_n_ == 256) {
            warp_m_ = (block_m_ != 32) ? block_m_ / 2 : block_m_;
            warp_n_ = 64;
        } else if (block_n_ == 16) {
            warp_n_ = 16;
        }

        return {block_m_, block_n_, warp_m_, warp_n_};
    };

    int best_block_m = 0, best_block_n = 0;
    for (int block_m : block_ms) {
        std::vector<int> block_ns_after_filter;
        bool use_loose_filter = (m >= 96 && k > 1024) || (m >= 256 && k >= 512);
        for (int bn : block_ns) {
            if (use_loose_filter) {
                if ((bn != n && n >= 32) && !(block_m == 16 && bn <= 32)) {
                    block_ns_after_filter.push_back(bn);
                }
            } else {
                if ((block_m <= 128 || bn <= 128) && (bn != n && n >= 32) && !(block_m == 16 && bn <= 32)) {
                    block_ns_after_filter.push_back(bn);
                }
            }
        }

        for (int block_n : block_ns_after_filter) {
            bool success = false;
            int num_waves = get_num_waves(block_m, block_n);
            int best_num_waves = get_num_waves(best_block_m, best_block_n);
            double num_utils = get_block_utils(m, block_m) * get_block_utils(n, block_n);
            double best_num_utils = get_block_utils(m, best_block_m) * get_block_utils(n, best_block_n);

            auto [tmp_block_m, tmp_block_n, tmp_warp_m, tmp_warp_n] = get_warp_mn_grouped(block_m, block_n);
            auto [tmp_best_block_m, tmp_best_block_n, tmp_best_warp_m, tmp_best_warp_n] = get_warp_mn_grouped(best_block_m, best_block_n);
            int num_occ = get_smem_occ(tmp_block_m, tmp_block_n, 128, 2, tmp_warp_m, tmp_warp_n, n, has_bias, enable_act_and_quant_fusing);
            int best_num_occ = get_smem_occ(tmp_best_block_m, tmp_best_block_n, 128, 2, tmp_best_warp_m, tmp_best_warp_n, n, has_bias, enable_act_and_quant_fusing);

            if (best_block_m == 0 || best_block_n == 0) {
                success = true;
            } else if (m < 512 || n < 512) {
                double occ_wave = num_waves;
                double best_occ_wave = best_num_waves;
                double ai_util = get_block_ai(block_m, block_n);
                double best_ai_util = get_block_ai(best_block_m, best_block_n);

                bool valid_occ = (double(num_occ) / best_num_occ) >= 1.0;
                bool valid_wave = (occ_wave / best_occ_wave) <= 1.0;
                bool valid_util = (num_utils / best_num_utils) >= 1.0;
                bool valid_ai = (ai_util / best_ai_util) >= 1.0;

                int score = (valid_wave ? 1 : 0) + (valid_util ? 1 : 0) + (valid_ai ? 1 : 0);
                success = score >= 2;
            } else if (num_waves < best_num_waves) {
                success = true;
            } else if (num_waves == best_num_waves) {
                int util = get_last_wave_util(block_m, block_n);
                int best_util = get_last_wave_util(best_block_m, best_block_n);
                success = util > best_util;
                if (util == best_util) {
                    success |= (block_m == best_block_m && block_n < best_block_n);
                    success |= (block_n == best_block_n && block_m < best_block_m);
                    success |= (block_m != best_block_m && block_n > best_block_n);
                }
            }

            if (success) {
                best_block_m = block_m;
                best_block_n = block_n;
            }
        }
    }

    if ((best_block_m - 10 <= m && m <= best_block_m) && best_block_m == 16) {
        best_block_m = best_block_m * 2;
    }

    // qwen3-next & deepseek gemm2 need to fix some issues
    if ((best_block_m - 10 <= m && m <= best_block_m) && (best_block_m == 32 || best_block_m == 64) && k >= 192) {
        best_block_m = best_block_m * 2;
    }

    DG_HOST_ASSERT(best_block_m != 0 && best_block_n != 0);

    // Always pick the longest one
    int block_k = 64;
    if (best_block_m <= 32 && best_block_n <= 128) {
        if (best_block_n <= 64 || k <= 128) {
            block_k = 128;
        }
    }
    if (best_block_m == 256 && best_block_n == 256) {
        block_k = 128;
    }
    if (k <= 256) {
        block_k = 128;
        // for deepseek-pro tp8 gemm2
        if (k == 192 && best_block_m == 128 && best_block_n == 128) {
            block_k = 64;
        }
    }

    if (m < 6 && n >= 512) {
        if (m < 2) {
            best_block_m = 16;
        } else {
            best_block_m = 32;
        }
        best_block_n = 64;
        block_k = 128;
    }
    // for deepseek-v4 pro tp16 gemm1 smallN
    if (m < 2 && n < 512) {
        best_block_m = 16;
        best_block_n = 64;
        block_k = 256;
    }
    // for DeepSeek-V4 Pro EP
    if ((n == 6144 && k == 3584) || (n == 7168 && k == 1536)) {
        if (m < 6) {
            if (best_block_m == 32 && best_block_n == 64) {
                best_block_m = 64;
                best_block_n = 64;
                block_k = 128;
                if (k == 1536) {
                    best_block_n = 128;
                }
            }
        } else if ((best_block_m == 32 || best_block_m == 64) && best_block_n == 256) {
            best_block_m = 128;
            best_block_n = 256;
            block_k = 64;
        }
    }

    // Specialized epilogues must retain their N bound after small-M recipes.
    best_block_n = std::max(best_block_n, min_block_n);
    const TileConfig& tile_config =
        (k < 128 && !(best_block_n >= 128 && best_block_m >= 128)) ? get_tile_config_smallK() : get_tile_config_normal();

    auto it = tile_config.find({best_block_m, best_block_n, block_k});
    if (it != tile_config.end()) {
        auto [warp_m, warp_n, num_stages] = it->second;
        return {best_block_m, best_block_n, block_k, warp_m, warp_n, num_stages};
    }

    // todo: opt this logic
    if (m >= 520 && k <= 768) {
        if (best_block_m == 128 && best_block_n == 256) {
            std::swap(best_block_m, best_block_n);
        }
    }

    const auto [bm, bn, wm, wn] = get_warp_mn_grouped(best_block_m, best_block_n);
    return {bm, bn, block_k, wm, wn, 0};
}

inline ConfigResult finish_grouped_fp4_config(const GroupedFP4Shape& shape, int n, int k, int num_sms,
                                              bool has_bias, bool enable_act_and_quant_fusing) {
    const auto [bm_out, bn_out, block_k, warp_m, warp_n, fixed_stages] = shape;
    if (fixed_stages) {
        auto smem = get_smem_config_fp4(fixed_stages, bm_out, bn_out, warp_m, warp_n, block_k,
                                        n, has_bias, enable_act_and_quant_fusing);
        return {num_sms, bm_out, bn_out, block_k, warp_m, warp_n, fixed_stages, smem};
    }

    std::vector<int> stage_candidates;
    if (bm_out <= 32) {
        stage_candidates = {3, 2};
    } else {
        stage_candidates = {3};
    }
    if (bm_out >= 128 && bn_out >= 128) {
        stage_candidates = {3, 4};
    }
    if (bm_out == 128 && bn_out == 256) {
        if (k >= 768) {
            stage_candidates = {4};
        } else {
            stage_candidates = {3};
        }
    }

    int best_num_stages = 0;
    std::tuple<int, int, int> best_smem_config;
    const int ppu_capacity = 262144;

    for (int num_stages : stage_candidates) {
        best_smem_config = get_smem_config_fp4(num_stages, bm_out, bn_out, warp_m, warp_n, block_k, n, has_bias, enable_act_and_quant_fusing);
        if (std::get<0>(best_smem_config) <= ppu_capacity) {
            best_num_stages = num_stages;
            break;
        }
    }

    DG_HOST_ASSERT(std::get<0>(best_smem_config) != 0);
    DG_HOST_ASSERT(best_num_stages != 0);

    return std::make_tuple(num_sms, bm_out, bn_out, block_k, warp_m, warp_n, best_num_stages,
                           best_smem_config);
}

ConfigResult get_best_configs(int total_m, int m, int n, int k, int num_groups, int num_sms,
                              bool has_bias,
                              bool enable_act_and_quant_fusing,
                              GemmType gemm_type = GemmType::Normal,
                              int max_block_n = 256, int min_block_n = 32) {
    // C++ layer does not perform device checking; is_ppu1v5_device() assert skipped
    (void)total_m;

    if (auto tile = deep_gemm_lut::get_runtime_config(
            m, n, k * 2, num_groups, gemm_type, deep_gemm_lut::RuntimeLutKind::FP4)) {
        // The FP4 input is packed two elements per byte; LUT keys use logical K.
        auto [bm, bn, bk, wm, wn, stages] = *tile;
        // The fused epilogue requires block_n to be a positive multiple of 64.
        if (!enable_act_and_quant_fusing || (bn >= 64 && bn % 64 == 0)) {
            return {num_sms, bm, bn, bk, wm, wn, stages,
                    get_smem_config_fp4(stages, bm, bn, wm, wn, bk, n,
                                        has_bias, enable_act_and_quant_fusing)};
        }
    }
    if (gemm_type == GemmType::Normal) {
        return get_best_configs_dense_ppu1v5(m, n, k, num_groups, num_sms, has_bias, enable_act_and_quant_fusing);
    }

    const auto shape = select_fp4_block_m(m, n, k, num_groups, num_sms, has_bias,
                                          enable_act_and_quant_fusing, max_block_n, min_block_n);
    return finish_grouped_fp4_config(shape, n, k, num_sms, has_bias, enable_act_and_quant_fusing);
}

/// Decide whether to enable the MoE dynamic-tile kernel and which variant to use.
/// Returns (enable_moe_dynamic_tile, dynamic_tile_id), where dynamic_tile_id is the
/// FP4DynamicTileId enumerator name -- "LargeEM", "LargeK", "LargeK_G2", "SmallEM", or
/// "Disabled" when not enabled.
///
/// NOTE: the shape lists compare against `k * 2` because `k` here counts fp4 elements while the
/// model shapes are quoted in bf16 elements.
inline std::pair<bool, std::string> select_moe_dynamic_tile(int n, int k, int expected_m, bool has_bias) {
    const auto extra_info = get_extra_info();
    const bool env_use_moe_dynamic_tile = extra_info.at("use_moe_dynamic_tile") != 0;
    if (has_bias || !env_use_moe_dynamic_tile) {
        return {false, "Disabled"};
    }

    // qwen3.8
    static const std::vector<std::pair<int, int>> model_gemm1_shape_list = {{4096, 8192}};
    static const std::vector<std::pair<int, int>> model_gemm2_shape_list = {{8192, 2048}};
    const std::pair<int, int> shape{n, k * 2};
    const auto in_list = [&shape](const std::vector<std::pair<int, int>>& list) {
        return std::find(list.begin(), list.end(), shape) != list.end();
    };

    if (in_list(model_gemm1_shape_list)) {
        // TODO: fix the stack issue for the large-EM case
        if (expected_m < 6 || expected_m > 76) {
            return {false, "Disabled"};
        }
    } else if (in_list(model_gemm2_shape_list)) {
        if (expected_m < 6 || expected_m > 51) {
            return {false, "Disabled"};
        }
    } else {
        if (expected_m < 23) {
            return {false, "Disabled"};
        }
    }

    // select dynamic-tile variant: LargeEM, LargeK, LargeK_G2, SmallEM
    std::string dynamic_tile_id;
    if (k > 2048) {
        dynamic_tile_id = (expected_m > 32) ? "LargeEM" : "LargeK";
    } else if (expected_m > 117) {
        dynamic_tile_id = "LargeEM";
    } else {
        dynamic_tile_id = (k <= 1024) ? "SmallEM" : "LargeK_G2";
    }
    return {true, dynamic_tile_id};
}

/// Device-side launch constants of Fp4DeepGemmDynamicTile that the host cannot derive: the kernel
/// picks its tile shape from a table indexed by kDynamicTileId, so neither the shared-storage size
/// nor the block thread count follow from get_smem_config_fp4() or the usual
/// (block_m/warp_m)*(block_n/warp_n)*32 formula. Values were read back from hgcc by instantiating
/// each variant; the generated kernel pins shared_storage_size with a static_assert so a device-side
/// change fails to compile rather than corrupting memory / launching with the wrong block shape.
struct DynamicTileLaunchConst {
    int shared_storage_size;  // == Fp4DeepGemmDynamicTile::SharedStorageSize
    int block_threads;        // == Fp4DeepGemmDynamicTile::MaxThreadsPerBlock (get_block_shape().x)
};

inline DynamicTileLaunchConst dynamic_tile_launch_const(const std::string& dynamic_tile_id) {
    if (dynamic_tile_id == "LargeEM")   return {209600, 512};
    if (dynamic_tile_id == "LargeK")    return {130976, 256};
    if (dynamic_tile_id == "LargeK_G2") return {130912, 256};
    if (dynamic_tile_id == "SmallEM")   return { 87264, 128};
    DG_HOST_ASSERT(false && "unknown FP4DynamicTileId");
    return {0, 0};
}

// fused epilogue variant
inline EpilogueType get_epilogue_type(const std::string& activation_type) {
    static const std::map<std::string, EpilogueType> kActivationTypes = {
        {"silu_and_mul",      EpilogueType::SiluAndMulPostQuantFp4},
        {"silu_and_mul_step", EpilogueType::SiluAndMulStepPostQuantFp4},
    };
    const auto it = kActivationTypes.find(activation_type);
    if (it == kActivationTypes.end()) {
        // Build the "supported" list from the table itself so it never drifts out of sync.
        std::string supported;
        for (const auto& kv : kActivationTypes)
            supported += (supported.empty() ? "" : ", ") + kv.first;
        DG_HOST_UNREACHABLE("unsupported activation_type: " + activation_type +
                            "; supported: " + supported);
    }
    return it->second;
}

} // namespace deep_gemm_fp4_common
