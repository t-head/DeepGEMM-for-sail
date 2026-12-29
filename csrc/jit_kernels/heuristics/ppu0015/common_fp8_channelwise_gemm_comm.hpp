#pragma once

#include "../ppu0010/common_int8.hpp"
#include "../common_gemm_comm.hpp"

#include <cstdlib>

namespace deep_gemm::gemm_comm {

// Account for the same live FP32 fragments in AG and RS as in Dense.
struct Fp8AccumulatorBudget {
    int fragments;

    int registers(int wm, int wn) const { return fragments * (wm * wn / 32); }
    int extra_registers(int wm, int wn) const { return (fragments - 1) * (wm * wn / 32); }

    bool needs_row_split(int wm, int wn) const { return fragments > 1 && wm * wn > kFp8PromotionMaxWarpArea; }
};

inline Fp8AccumulatorBudget fp8_accumulator_budget(int k) {
    return {use_dense_fp8_promotion(k) ? 2 : 1};
}

// Share sender admission between input-stage planning and runtime selection.
inline bool can_pipeline_channelwise_gemm_rs(const GemmCommTileConfig& config, int m, int world) {
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    return world > 1 && m >= bm && (m > bm || (m / world) % 16 == 0) &&
           m / world >= 16 && stages >= 3;
}

inline Fp8GemmRSConfig get_channelwise_gemm_rs_config(int m, int n, int k, int world,
                                                      std::optional<GemmCommTileConfig> configs) {
    const auto tile = get_gemm_comm_tile(configs);
    const int sm_budget = configs ? std::get<0>(*configs) : get_num_sms();
    validate_gemm_rs_shape(m, n, k, world, false);
    TORCH_CHECK(is_ppu1v5_device(), "channelwise FP8 GEMM/RS requires PPU0015");
    const int local_m = m / world, packet_rows = get_gemm_rs_packet_rows(local_m);
    const bool owner_tail = local_m >= 3 && local_m % packet_rows != 0;
    const bool partial_r16_owner = world > 2 && owner_tail && local_m >= 16 && local_m < 2 * packet_rows;
    GemmCommTileConfig config;
    bool from_runtime_lut = false;
    if (tile) {
        const auto [bm, bn, bk, wm, wn, stages] = *tile;
        config = {sm_budget, bm, bn, bk, wm, wn, stages, {}};
    } else {
        config = deep_gemm_int8::get_best_configs(m, n, k, 1, sm_budget, GemmType::Normal, 256,
                                                deep_gemm_lut::RuntimeLutKind::FP8Channelwise, &from_runtime_lut);
        const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
        // The native selector also serves standalone GEMM tiles without a packet epilogue.
        const bool unsupported = gemm_rs_tile_error({bm, bn, bk, wm, wn, stages}, true) ||
                                 std::get<0>(smem) > gemm_comm_smem_capacity();
        // A partial R16 owner can pay both padded M work and packet-boundary
        // work. Prefer a warp grid that can cover M exactly with deeper input staging.
        const bool padded_shallow = partial_r16_owner &&
                                    m < bm && bk > 128 && stages == 2;
        if (unsupported || padded_shallow) {
            const auto fallback = deep_gemm_int8::get_best_configs_dense_ppu1v5(m, n, k, 1, sm_budget);
            if (unsupported || (m % std::get<4>(fallback) == 0 && std::get<6>(fallback) > stages))
                config = fallback;
        }
    }
    auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    const auto* properties = at::cuda::getCurrentDeviceProperties();
    const GemmRSSmemBudget memory;
    const auto capacity = memory.capacity;
    const int64_t weight_bytes = int64_t(n) * k;
    const bool cached_weights = weight_bytes <= properties->l2CacheSize;
    validate_gemm_rs_tile({bm, bn, bk, wm, wn, stages}, true);
    smem = deep_gemm_int8::get_smem_config(stages, k, bm, bn, bk, 1);
    const auto finish = [&] {
        TORCH_CHECK(std::get<0>(smem) <= capacity, "channelwise GEMM exceeds shared-memory capacity");
        return config;
    };
    if (configs || world == 1)
        return finish();

    // Narrow N to use idle CUs and reuse the native input footprint unless
    // the column grid changes.
    if ((bm / wm) * (bn / wn) <= 8) {
        const int native_bn = bn;
        const int smem_blocks = std::max(1, int(properties->sharedMemPerMultiprocessor / std::get<0>(smem)));
        const int packet_parallelism = std::min({smem_blocks, std::max(4, local_m) / local_m, wn / 16});
        adapt_gemm_rs_n_grid(config, m, n, sm_budget * packet_parallelism, true);
        if (bn != native_bn) {
            validate_gemm_rs_tile({bm, bn, bk, wm, wn, stages}, true);
            smem = deep_gemm_int8::get_smem_config(stages, k, bm, bn, bk, 1);
        }
    }

    const auto estimate = [&](const GemmCommTile& candidate) {
        const auto& [rows, columns, input_k, warp_m, warp_n, depth] = candidate;
        return GemmRSTileResources{candidate,
            deep_gemm_int8::get_smem_config(depth, k, rows, columns, input_k, 1)};
    };
    const auto current = [&] { return gemm_rs_tile_resources(config); };
    const auto column_rounds = [&](int columns, int blocks, int cus) {
        return gemm_rs_column_rounds(n, columns, cus * std::max(1, blocks));
    };
    const auto use_tile = [&](const GemmRSTileResources& candidate) {
        config = candidate.config(sm_budget);
    };
    const auto use_resident_tile = [&](const GemmRSTileResources& candidate, int blocks,
                                       int resident_blocks_for_spill = 0) {
        const int warps = candidate.warps();
        if (blocks <= 0 || warps < 2 || warps * 32 > properties->maxThreadsPerBlock ||
                !candidate.fits(memory, blocks, warps * resident_blocks_for_spill))
            return false;
        use_tile(candidate);
        return true;
    };
    // Two-source reduction retains raw packets. Preserve its native M grid
    // when growing a tile; shrinking an existing tile does not change readiness.
    if (owner_tail &&
            (world > 2 || m <= bm) &&
            (m >= bm || cached_weights)) {
        adapt_gemm_rs_m_tile(config, m, n, k, world, sm_budget, 2,
            [&](int rows, int columns, int input_stages) {
                return deep_gemm_int8::get_smem_config(input_stages, k, rows, columns, bk, 1);
            });
        validate_gemm_rs_tile({bm, bn, bk, wm, wn, stages}, true);
    }
    const auto streaming_column_work = [&](const GemmRSTileResources& candidate, int cus) {
        const int blocks = candidate.resident_blocks(), columns = candidate.tile.bn;
        return blocks > 0 ? int64_t(column_rounds(columns, blocks, cus)) * (columns + 2 * candidate.tile.bm)
                          : std::numeric_limits<int64_t>::max();
    };
    // A compact partial owner can trim padded M rows by switching from
    // two-row-atom warps to fewer, three-row-atom warps.
    if (world > 2 && owner_tail && packet_rows == 16 && m <= bm && wm == 2 * 16 && wn == 16 &&
            bm / wm > 3) {
        constexpr int row_warp = 3 * 16;
        const int rows = ceil_div(m, row_warp) * row_warp;
        const int blocks = gemm_rs_column_rounds(n, bn, sm_budget);
        if (rows < bm) {
            use_resident_tile(estimate({rows, bn, bk, row_warp, wn, stages}), blocks);
        } else if (world >= 8 && m < bm && blocks <= 2 && bn % (2 * wn) == 0) {
            // Keep the complete M tile and reduce N warp count.
            use_resident_tile(estimate({bm, bn, bk, wm, 2 * wn, stages}), blocks);
        }
    }
    // With one M tile and a deep BK64 pipeline, merge pairs of input
    // stages to reduce K-loop overhead without increasing input storage.
    if (m <= bm && bk == 64 && stages >= 8 && stages % 2 == 0 && k % (2 * bk) == 0) {
        bk *= 2;
        stages /= 2;
        smem = deep_gemm_int8::get_smem_config(stages, k, bm, bn, bk, 1);
    }
    const auto shared_size = [&](int input_stages) {
        return deep_gemm_int8::get_smem_config(input_stages, k, bm, bn, bk, 1);
    };
    // Compare input and column widths for a partial streaming owner.
    if (owner_tail && m <= bm && !cached_weights) {
        const bool short_streaming_owner = world == 2 || (world == 4 && packet_rows <= 8);
        if (short_streaming_owner && bm > wm && bk > 128 && stages >= 4) {
            constexpr int columns = 64, warp_n = 32, input_k = 128, depth = 2;
            const int rows = ceil_div(m, 16) * 16;
            const auto narrow = estimate({rows, columns, input_k, rows, warp_n, depth});
            const int blocks = narrow.resident_blocks();
            const int rounds = column_rounds(columns, blocks, sm_budget);
            if (blocks > 0 && column_rounds(bn, current().resident_blocks(), sm_budget) > (bk / input_k + 1) * rounds) {
                const auto wide = estimate({rows, 2 * columns, input_k, rows, 2 * warp_n, depth});
                const int wide_blocks = wide.resident_blocks();
                if (wide_blocks > 0 && column_rounds(2 * columns, wide_blocks, sm_budget) < rounds) {
                    use_resident_tile(wide, wide_blocks);
                } else {
                    const auto half_k = estimate({bm, columns, input_k / 2, wm, warp_n, 2 * depth});
                    const int slots = half_k.resident_blocks() * sm_budget;
                    if (world == 4 && m > wm && bm == 2 * wm && wm == warp_n && rounds > 1 && slots > 0 &&
                            ceil_div(n, columns) <= rounds * slots - slots / (2 * depth))
                        use_resident_tile(half_k, slots / sm_budget);
                    else
                        use_resident_tile(narrow, blocks);
                }
            }
        }
        // A balanced warp can also widen a compacted tile when the larger K
        // slice avoids too much repeated input work.
        if (world == 2 && bm == wm && wm == 3 * 16 && wn == 2 * 16 && bn == 2 * wn &&
                bk == 128 && stages == 2 && k >= 2 * bk * stages * 16) {
            const auto wide = estimate({bm, 2 * wm, 2 * bk, wm, wm, stages});
            const int old_blocks = current().resident_blocks(), blocks = wide.resident_blocks();
            if (old_blocks > 0 && blocks > 0) {
                const int rounds = column_rounds(bn, old_blocks, sm_budget);
                if (rounds > 1 && 2 * column_rounds(wide.tile.bn, blocks, sm_budget) <= 3 * rounds)
                    use_resident_tile(wide, blocks);
            }
        }
    }
    // Fit a single-M-warp N grid in one compute round.
    if (m <= bm && bm == wm) {
        // A short packet can spend less TSM on each K stage while
        // preserving the number of active columns.
        const bool compact = is_single_owner_packet(world, local_m, bn);
        const int initial_columns = ceil_div(n, bn);
        const int column_blocks = ceil_div(initial_columns, sms);
        if (compact && stages > 4 && std::get<0>(shared_size(2)) > capacity / column_blocks) {
            const int four_stage_blocks = std::max(1, int(capacity / std::get<0>(shared_size(4))));
            adapt_gemm_rs_stages(config, 4, four_stage_blocks, 0, shared_size);
        } else {
            const int output_bytes = compact && local_m * bn == 64 ? bm * bn * 2 : 0;
            adapt_gemm_rs_stages(config, compact ? 2 : 3, column_blocks, output_bytes, shared_size);
            // A one-word owner packet benefits from a shallower resident input pipeline.
            if (output_bytes && stages == 4) {
                --stages;
                smem = shared_size(stages);
            }
        }
        if (compact && stages == 2 && bk == 128 && k % bk == 0 && k >= 4 * bk &&
                std::get<0>(smem) <= capacity / (column_blocks + 1)) {
            bk /= 2;
            stages *= 2;
            smem = shared_size(stages);
        }
        // A two-word packet can retain its resident column grid with
        // three input stages and reserve distinct output storage.
        if (compact && local_m == 2 && local_m * bn == 2 * 64 && stages > 3 &&
                std::get<0>(shared_size(3)) + bm * bn * 2 <= capacity / column_blocks) {
            stages = 3;
            smem = shared_size(stages);
        }
        // A short raw owner needs more memory requests in flight than
        // a wide, deep CTA can issue. Select the deepest half-width
        // pipeline that keeps its producer rounds.
        if (world == 4 && local_m < 4 && !compact && bm == 16 && bk == 128 &&
                wn == 32 && bn == 4 * wn && stages >= 3 &&
                !cached_weights && initial_columns > 2 * sms) {
            const int next_bn = bn / 2;
            const auto deep = estimate({bm, next_bn, bk, wm, wn, 3});
            const auto shallow = estimate({bm, next_bn, bk, wm, wn, 2});
            const auto rounds = [&](const GemmRSTileResources& tile) {
                return gemm_rs_column_rounds(n, next_bn, sm_budget * tile.resident_blocks());
            };
            use_resident_tile(rounds(deep) > rounds(shallow) ? shallow : deep, 1);
        }
        // Spend a spare input stage on long, two-source single-row-warp
        // tiles, including owners that cross one native packet boundary.
        const int l2_bytes = properties->l2CacheSize;
        const bool extra_input_stage = weight_bytes >= l2_bytes ||
            (local_m < 16 && weight_bytes > l2_bytes / 2) ||
            initial_columns <= sms + sms / (bn / wn);
        if (world == 2 && local_m <= 16 && extra_input_stage &&
                stages == 3 && ceil_div(k, bk) >= 4 * stages && n % bn == 0) {
            const auto deeper = shared_size(stages + 1);
            if (std::get<0>(deeper) <= capacity / column_blocks) {
                ++stages;
                smem = deeper;
            }
        }
        if (world == 2 && local_m <= 16 && bk == 128 && wn == 32 && bn >= 4 * wn &&
                stages >= 3 && weight_bytes > l2_bytes && initial_columns > 2 * sms) {
            // Use two stages only when a full three-stage column wave
            // cannot sustain the short producer's input pipeline.
            const int narrow_columns = 2 * wn, wide_columns = 3 * wn;
            const bool short_input = bm > 16 && ceil_div(k, bk) > 8 * deep_gemm_adaptive::WE_PER_CU &&
                (streaming_column_work(estimate({bm, narrow_columns, bk, wm, wn, 2}), sm_budget) == narrow_columns + 2 * bm ||
                 streaming_column_work(estimate({bm, wide_columns, bk, wm, wn, 3}), sm_budget) > 2 * (wide_columns + 2 * bm));
            auto best = estimate({bm, bn, bk, wm, wn, stages});
            const int64_t native_work = streaming_column_work(best, sms);
            int64_t best_work = native_work;
            for (const int width : {2 * wn, wide_columns, bn}) {
                const int min_stages = width == 2 * wn && short_input ? 2 : 3;
                for (int depth = std::min(stages, 4); depth >= min_stages; --depth) {
                    const auto candidate = estimate({bm, width, bk, wm, wn, depth});
                    const auto work = streaming_column_work(candidate, sm_budget);
                    if (work < best_work) {
                        best_work = work;
                        best = candidate;
                    }
                }
            }
            // Keep shallow tiles unless a narrower input can retire a stage.
            if (best_work < native_work && (stages > 3 || best.tile.stages < stages))
                use_resident_tile(best, 1);
        }
        // One additional resident column group can trade input depth
        // for publication of a full resident column grid.
        if (compact && local_m < 3 && wn == 32 && bn == 4 * wn && column_blocks > 1 &&
                bk == 128 && stages >= 4 && k % bk == 0 && ceil_div(k, bk) <= 4 * stages &&
                std::get<0>(shared_size(2)) > capacity / column_blocks) {
            const auto narrow_smem = deep_gemm_int8::get_smem_config(3, k, bm, bn, bk / 2, 1);
            if (std::get<0>(narrow_smem) + bm * bn * 2 <= capacity / column_blocks &&
                    deep_gemm_adaptive::tile_spill_ok(wm, wn, (bn / wn) * column_blocks)) {
                config = {sms, bm, bn, bk / 2, wm, wn, 3, narrow_smem};
            }
        }
        // A long K loop benefits from wider warp accumulators when its
        // complete column grid still fits the two-stage input budget.
        if (compact && local_m < 3 && wn == 32 && bn == 4 * wn && bk <= 128 && column_blocks > 1 &&
                bm == 16 && bk * stages == 2 * 128 && k % 128 == 0 && k > 8 * stages * bk) {
            const auto wider = deep_gemm_int8::get_smem_config(2, k, bm, bn, 128, 1);
            if (std::get<0>(wider) <= capacity / column_blocks &&
                    deep_gemm_adaptive::tile_spill_ok(wm, 2 * wn, (bn / (2 * wn)) * column_blocks)) {
                config = {sms, bm, bn, 128, wm, wn * 2, 2, wider};
            }
        }
        if (compact && local_m == 1 && bn == 2 * 64 && bn == 4 * wn && stages == 4 && bk == 64) {
            const auto wide = estimate({bm, bn + bn / 2, bk, wm, wn, stages});
            const int blocks = gemm_rs_column_rounds(n, wide.tile.bn, sms);
            const auto peak_columns = [&](int columns) {
                const int round = sms * columns;
                return ((n - 1) / round) * columns + std::min(columns, (n - 1) % round + 1);
            };
            const int tail = n % (sms * wide.tile.bn);
            const int peak = peak_columns(wide.tile.bn), native_peak = peak_columns(bn);
            if ((peak < native_peak || (peak == native_peak && tail > 0 && tail < wide.tile.bn)) &&
                    wide.shared_bytes() + bm * wide.tile.bn * 2 <= capacity / blocks &&
                    deep_gemm_adaptive::tile_spill_ok(wm, wn, wide.warps() * blocks))
                config = wide.config(sms);
        }
    }
    // A full short owner word replaces narrower partial packets
    // when all of its column producers can stay resident.
    if (world >= 8 && local_m == 3 && m <= bm && bm == 2 * 16 && bn < 64 &&
            k % 128 == 0 && k >= 4 * 128) {
        constexpr int packet_bn = 64, packet_bk = 128, packet_wn = 16, packet_stages = 4;
        const int blocks = gemm_rs_column_rounds(n, packet_bn, sm_budget);
        use_resident_tile(estimate({bm, packet_bn, packet_bk, bm, packet_wn, packet_stages}), blocks);
    }
    // Streaming weights need enough CTAs to cover the busiest column.
    // Charge both B and the repeatedly loaded A tiles to each wave.
    if (world >= 8 && local_m == 4 && m <= bm && bm == wm && wn == 32 &&
            bn == 4 * wn && bk == 128 && stages >= 3 && !cached_weights) {
        constexpr int depth = 3;
        int64_t best_work = std::numeric_limits<int64_t>::max();
        auto best = estimate({bm, bn, bk, wm, wn, stages});
        for (const auto [columns, warp_n] : {std::pair{bn / 2, wn / 2},
                                              std::pair{3 * bn / 4, wn},
                                              std::pair{3 * bn / 2, 3 * wn / 2}}) {
            const auto candidate = estimate({bm, columns, bk, wm, warp_n, depth});
            const int64_t work = streaming_column_work(candidate, sm_budget);
            if (work == std::numeric_limits<int64_t>::max())
                continue;
            if (work < best_work || (work == best_work && columns > best.tile.bn)) {
                best = candidate;
                best_work = work;
            }
        }
        use_resident_tile(best, 1);
    }
    // Favor resident short-owner tiles. Keep narrow packet columns
    // unless a wider tile can avoid another compute round.
    const bool short_owner = (world >= 8 && local_m == 3) ||
                             (world == 4 && local_m >= 4 && local_m <= 8);
    if (short_owner && m <= bm && bm == wm && bk == 128 && k % bk == 0 &&
            wn == 32 && bn >= 4 * wn && stages >= 3) {
        const auto resident = [&](int columns, const auto& bytes) {
            return gemm_rs_resident_blocks(wm, wn, columns / wn, std::get<0>(bytes)) * sm_budget;
        };
        const int native_tiles = ceil_div(n, bn), native_slots = resident(bn, smem);
        // Keep two full waves of wide column tiles for aligned owners.
        // Splitting a full grid adds packet work without filling idle columns.
        const bool full_wide_grid = !owner_tail && native_tiles == 2 * native_slots &&
                                    bn / wn > 2 * deep_gemm_adaptive::WE_PER_CU;
        if (native_tiles > native_slots && !full_wide_grid) {
            constexpr int packet_bn = 2 * 32;
            const int wide_bn = 2 * packet_bn;
            const auto packet_smem = deep_gemm_int8::get_smem_config(2, k, bm, packet_bn, bk, 1);
            const auto wide_smem = deep_gemm_int8::get_smem_config(3, k, bm, wide_bn, bk / 2, 1);
            const bool use_wide = ceil_div(n, packet_bn) > resident(packet_bn, packet_smem) &&
                                  ceil_div(n, wide_bn) <= resident(wide_bn, wide_smem);
            if (world == 4 && use_wide) {
                const auto packet_depth = deep_gemm_int8::get_smem_config(3, k, bm, packet_bn, bk, 1);
                if (ceil_div(n, packet_bn) <= 2 * resident(packet_bn, packet_depth))
                    config = {sm_budget, bm, packet_bn, bk, wm, wn, 3, packet_depth};
                else if (k > 8 * stages * bk)
                    config = {sm_budget, bm, wide_bn, bk, wm, wn, 3,
                              deep_gemm_int8::get_smem_config(3, k, bm, wide_bn, bk, 1)};
                else
                    config = {sm_budget, bm, wide_bn, bk / 2, wm, wn, 3, wide_smem};
            } else {
                config = {sm_budget, bm, use_wide ? wide_bn : packet_bn, use_wide ? bk / 2 : bk,
                          wm, wn, use_wide ? 3 : 2, use_wide ? wide_smem : packet_smem};
            }
        }
    }
    // A wide raw owner can keep three input stages and remove repeated
    // A loads when narrower N tiles would exceed two resident waves.
    if (world > 2 && m <= bm && bm == wm && wm == 16 && local_m <= packet_rows &&
            wn == 32 && (bn == 2 * wn || bn == 4 * wn) && bk <= 128 &&
            !is_single_owner_packet(world, local_m, bn) && !cached_weights) {
        constexpr int next_wn = 3 * 16, next_bn = 2 * next_wn, input_k = 128, depth = 3;
        const int narrow_bn = 2 * wn;
        const auto narrow = estimate({bm, narrow_bn, input_k, wm, wn, depth});
        const auto wide = estimate({bm, next_bn, input_k, wm, next_wn, depth});
        const int blocks = wide.resident_blocks();
        if (blocks > 0 && ceil_div(n, narrow_bn) > 2 * narrow.resident_blocks() * sm_budget &&
                ceil_div(n, next_bn) <= 2 * blocks * sm_budget)
            use_resident_tile(wide, blocks);
    }
    if (can_pipeline_channelwise_gemm_rs(config, m, world)) {
        // Balance the sender grid after owner-tail compaction. Two-source
        // reduction retains raw packets and its native wide-warp grid.
        if (world > 2) {
            adapt_gemm_rs_n_grid(config, m, n, sm_budget, true);
            smem = shared_size(stages);
        }
        int native_blocks = int(capacity / std::get<0>(smem));
        const int64_t tiles = int64_t(ceil_div(m, bm)) * ceil_div(n, bn);
        const int packets = get_gemm_rs_preferred_shared_packets(config);
        int threads = (bm / wm) * (bn / wn) * 32;
        if (native_blocks > 0 && tiles > int64_t(sms) * native_blocks && packets > 0) {
            // Retain warp shapes while sharing a whole-M tile between two
            // resident CTAs, including their input and sender storage.
            // Each CTA retains at least two M warps for its input pipeline.
            if (m == bm && native_blocks == 1 && bm % (2 * wm) == 0 && bm >= 4 * wm) {
                const int64_t sender_smem = int64_t(packets) * (threads / 2) * 16;
                const auto minimum_smem = deep_gemm_int8::get_smem_config(3, k, bm / 2, bn, bk, 1);
                if (std::get<0>(minimum_smem) + sender_smem <= capacity / 2) {
                    bm /= 2;
                    threads /= 2;
                    native_blocks = 2;
                }
            }
            adapt_gemm_rs_stages(config, 3, native_blocks, int64_t(packets) * threads * 16, shared_size);
        }
    }
    if (m > bm && bk == 128 && stages == 3 && k >= 2 * bk && k % (bk / 2) == 0) {
        const int64_t tiles = int64_t(ceil_div(m, bm)) * ceil_div(n, bn);
        const int resident_blocks = int(ceil_div(tiles, int64_t(sms)));
        const int64_t resident_smem = capacity / resident_blocks;
        const bool short_pipeline = ceil_div(k, bk) <= 4 * stages;
        const auto narrow_k = deep_gemm_int8::get_smem_config(4, k, bm, bn, bk / 2, 1);
        // Prefer a single compute wave when the smaller K pipeline fits
        // both the shared-memory and register budgets.
        if (!short_pipeline && std::get<0>(smem) > resident_smem && std::get<0>(narrow_k) <= resident_smem &&
                deep_gemm_adaptive::tile_spill_ok(wm, wn, (bm / wm) * (bn / wn) * resident_blocks)) {
            config = {sms, bm, bn, bk / 2, wm, wn, 4, narrow_k};
        } else if (short_pipeline && tiles <= 2 * int64_t(sms) && wm == wn && wn >= 64 && n % bn == 0) {
            // Short K and wide accumulators benefit from a narrower N
            // tile while retaining the same input-buffer footprint.
            const int input_box = (bm + bn) * stages;
            adapt_gemm_rs_n_grid(config, m, n, int(tiles + 1), true);
            stages = input_box / (bm + bn);
            smem = shared_size(stages);
        }
    }
    // Fit an unpadded owner-aligned grid in two resident CTAs per CU.
    // Keeping the M warp count and widening warp N reduces producer warps.
    const int rows = ceil_div(m, bm);
    if (m % bm != 0 && rows > 2 && local_m >= 2 * wm && bk % 128 == 0 && stages >= 3 &&
            n % bn == 0 && bn % (2 * wn) == 0 && m % (rows - 1) == 0) {
        const int next_bm = m / (rows - 1), m_warps = bm / wm;
        const int next_wm = next_bm / m_warps, next_wn = 2 * wn;
        const int next_bk = bk / 2, next_stages = stages + 1;
        const auto next_smem = deep_gemm_int8::get_smem_config(next_stages, k, next_bm, bn, next_bk, 1);
        if (next_bm % (m_warps * 16) == 0 && local_m % next_wm == 0 &&
                k % next_bk == 0 && ceil_div(k, bk) <= 4 * next_stages &&
                ceil_div(m, next_bm) * ceil_div(n, bn) <= 2 * sms &&
                std::get<0>(next_smem) <= capacity / 2 &&
                deep_gemm_adaptive::tile_spill_ok(next_wm, next_wn, 2 * m_warps * (bn / next_wn))) {
            config = {sms, next_bm, bn, next_bk, next_wm, next_wn, next_stages, next_smem};
        }
    }
    // Compare producer rounds with the input traffic of each tile.
    const bool partial_grid = world > 2 && m > bm && m % bm != 0 && local_m >= bm;
    if ((local_m % wm == 0 || partial_grid) && wn % 64 == 0 && bk % 128 == 0 && stages >= 3) {
        const int narrow_bn = bn / 4 * 3, narrow_wn = wn / 4 * 3;
        const int narrow_bk = m <= bm ? bk / 2 : bk;
        const auto narrow_smem = deep_gemm_int8::get_smem_config(stages, k, bm, narrow_bn, narrow_bk, 1);
        const auto half_capacity = capacity / 2;
        const int rows = ceil_div(m, bm);
        const int rounds = ceil_div(rows * ceil_div(n, bn), sms);
        const bool direct_tail = m <= bm && ceil_div(n, narrow_bn) <= sm_budget &&
                                 std::get<0>(narrow_smem) <= half_capacity;
        const int narrow_rounds = ceil_div(rows * ceil_div(n, narrow_bn), sm_budget);
        const bool sender_grid = world > 2 && m > bm && bk == 128 && stages == 3 &&
            ceil_div(k, bk) > 4 * stages && std::get<0>(narrow_smem) <= 2 * half_capacity &&
            ((m % bm == 0 && narrow_rounds <= rounds) ||
             (partial_grid && int64_t(narrow_rounds) * (narrow_bn + bk) <
                                  int64_t(rounds) * (bn + bk))) &&
            deep_gemm_adaptive::tile_spill_ok(wm, narrow_wn, (bm / wm) * (bn / wn));
        if (std::get<0>(smem) > half_capacity && (direct_tail || sender_grid)) {
            config = {sms, bm, narrow_bn, narrow_bk, wm, narrow_wn, stages, narrow_smem};
        }
    }
    // Balance resident columns while the full M extent fits one tile. The last candidate may split M.
    if (world > 2 && m <= bm) {
        // Keep a long-K, whole-M producer in two resident column rounds.
        // Compact padded M rows and keep pairs of active producer warps.
        if (packet_rows == 16 && m >= 2 * wm && wm >= 32 && wn >= 64 &&
                bk == 128 && stages >= 3 && ceil_div(k, bk) >= 4 * stages &&
                !cached_weights) {
            const int native_blocks = std::max(1, current().resident_blocks());
            constexpr int resident = 2, rounds = 2;
            if (ceil_div(n, bn) > rounds * native_blocks * sms) {
                constexpr int warp_n = 3 * 16;
                const int warp_m = wm == 2 * 16 ? 2 * wm : wm;
                const int row_warps = ceil_div(m, warp_m), rows = row_warps * warp_m;
                const int column_group = row_warps % 2 == 0 ? 1 : 2;
                const int columns = ceil_div(n, rounds * resident * sm_budget * warp_n * column_group) *
                                    warp_n * column_group;
                // A wider warp group has more work in its final round.
                // Keep a spare half-wave when the N group must grow.
                const bool wide_tail = columns > 3 * warp_n &&
                    ceil_div(n, columns) > (rounds * resident - resident / 2) * sm_budget;
                if (rows <= bm && row_warps < bm / wm && !wide_tail)
                    use_resident_tile(estimate({rows, columns, bk, warp_m, warp_n, 3}), resident);
            }
        }
        // Expose more resident columns for a complete compact M tile. Keep
        // both the input pipeline depth and the M warp layout.
        if (owner_tail && local_m >= 2 * packet_rows && m >= wm &&
                wn >= 64 && wn % 32 == 0 && std::get<0>(smem) > capacity / 2) {
            const auto try_column_tile = [&](int columns, int warp_n, int blocks) {
                return ceil_div(n, columns) > ceil_div(n, bn) &&
                    use_resident_tile(estimate({bm, columns, bk, wm, warp_n, stages}), blocks, 1);
            };
            const int narrow_wn = wn / 2;
            const int narrow_bn = ceil_div(ceil_div(n, sm_budget), narrow_wn) * narrow_wn;
            // Prefer the narrower two-resident tile, then a single-resident tile.
            if (!try_column_tile(narrow_bn, narrow_wn, 2) && wn % 64 == 0 &&
                    ceil_div(n, bn / 4 * 3) <= sm_budget)
                try_column_tile(bn / 4 * 3, wn / 4 * 3, 1);
        }
        // Free accumulator registers for compact R16 owners while keeping
        // all columns resident. Narrow the CTA only if it can fill more CUs.
        if (partial_r16_owner && m >= wm && wn >= 64 && wn % 32 == 0 && wm * wn / 32 >= 96) {
            const int next_wn = wn / 2;
            const int next_bn = bn % (2 * wn) == 0 && ceil_div(n, bn) < sm_budget ? bn / 2 : bn;
            const int resident = gemm_rs_column_rounds(n, next_bn, sm_budget);
            if (resident <= 2)
                use_resident_tile(estimate({bm, next_bn, bk, wm, next_wn, stages}), resident);
        }
        // A whole-M tile with several row warps can fill unused column
        // slots by splitting M. Spend the released TSM on the input prologue.
        if (m > bm / 2 && local_m >= 8 && local_m <= 16 &&
                bm == 4 * wm && wn == 32 && bn == 2 * wn && stages == 3 && ceil_div(k, bk) <= 3 * stages) {
            const int blocks = ceil_div(2 * ceil_div(n, bn), sm_budget);
            const int next_bm = bm / 2, next_wn = wn / 2, next_stages = stages + 1;
            if (blocks <= 3 && cached_weights)
                use_resident_tile(estimate({next_bm, bn, bk, wm, next_wn, next_stages}), blocks);
        }
    }
    // A short R4 owner can write native packets from one M warp.
    if (world > 2 && owner_tail && packet_rows == 4 && m >= wm && m < bm) {
        const int columns = ceil_div(n, bn), warps = bn / wn;
        const int resident_blocks = ceil_div(columns, sm_budget);
        if (warps >= 4 && columns <= sm_budget + sm_budget / warps)
            use_resident_tile(estimate({bm, bn, bk, bm, wn, stages}), resident_blocks);
    }
    // Pair N tiles when the original producers need a second wave.
    // A 16-warp CTA also budgets staged sender storage when applicable.
    const int wide_bn = 2 * bn, wide_wn = 2 * wn;
    const int warps = (bm / wm) * (bn / wn);
    const int sender_smem = warps >= 16 && can_pipeline_channelwise_gemm_rs(config, m, world)
        ? get_gemm_rs_preferred_shared_packets(config) * warps * 32 * 16 : 0;
    if (m <= bm && local_m >= 16 && !owner_tail && wide_wn <= 64 && n % wide_bn == 0 &&
            std::get<0>(smem) + sender_smem > capacity / 2 &&
            ceil_div(n, bn) > sms && ceil_div(n, wide_bn) <= sms) {
        const int wide_stages = std::min(stages, int(capacity / ((bm + wide_bn) * bk)));
        if (wide_stages >= 3 && deep_gemm_adaptive::tile_spill_ok(wm, wide_wn, warps)) {
            const auto wide_smem = deep_gemm_int8::get_smem_config(wide_stages, k, bm, wide_bn, bk, 1);
            if (std::get<0>(wide_smem) <= capacity) {
                config = {sms, bm, wide_bn, bk, wm, wide_wn, wide_stages, wide_smem};
            }
        }
    }
    // Reduce the warp fragment only when the original column tiles
    // need another resident wave.
    if (world > 2 && m == bm && bm == wm && local_m == packet_rows && wm % 32 == 0 &&
            wn >= 32 && bn % (2 * wn) == 0 && stages >= 3 && ceil_div(n, bn) > sms) {
        const int native_blocks = std::max(1, current().resident_blocks());
        const int narrow_bn = bn / 2;
        const int blocks = gemm_rs_column_rounds(n, narrow_bn, sm_budget);
        const auto minimum_smem = deep_gemm_int8::get_smem_config(3, k, bm, narrow_bn, bk, 1);
        const int native_tiles = ceil_div(n, bn);
        const int free_slots = native_blocks * sms - native_tiles;
        // A nearly full native wave benefits from the wider warp. Keep
        // the same warp if a shallower pipe just admitted one more slot.
        const int deeper_blocks = stages == 3 ?
            gemm_rs_resident_blocks(wm, wn, warps, std::get<0>(shared_size(stages + 1))) : 0;
        const int extra_tiles = native_tiles - deeper_blocks * sms;
        const bool fits_after_shallowing = stages == 3 && free_slots >= 0 &&
            extra_tiles > 0 && 3 * extra_tiles <= sms;
        const bool filled_native = native_tiles > 2 * sms && free_slots >= 0 &&
            (3 * free_slots <= sms || fits_after_shallowing);
        if ((packet_rows == 4 || !filled_native) &&
                std::get<0>(minimum_smem) <= capacity / blocks &&
                deep_gemm_adaptive::tile_spill_ok(wm / 2, wn, warps * blocks)) {
            bn = narrow_bn;
            wm /= 2;
            sms = sm_budget;
            adapt_gemm_rs_stages(config, 3, blocks, 0, shared_size);
        }
    }
    // Use a compact whole-M tile when narrowing warp N or removing
    // a producer round keeps its columns in one wave.
    const bool short_k_tile = world >= 8 && m <= bm && bn == 2 * wn && wn == 32 &&
                              bk == 64 && k % 128 == 0 && wm >= 3 * 16;
    if (world > 2 && owner_tail && packet_rows == 16 && stages >= 3 &&
            ((bn >= 128 && bk == 128) || short_k_tile)) {
        constexpr int m_warps = 4, wide_wn = 3 * 16, wide_bn = 4 * wide_wn;
        // Use more N producers with a narrower warp accumulator when
        // replacing a large native fragment or a shallow K tile.
        const int compact_wm = ceil_div(m, m_warps * 16) * 16;
        const int next_wm = m <= bm && wm >= 3 * 16 ? wm : compact_wm;
        const int next_bm = m <= bm && next_wm == wm ? bm : m_warps * next_wm;
        // Use narrower accumulators to remove a producer wave or fill
        // both dimensions of a whole-M tile.
        constexpr int narrow_wn = 2 * 16;
        const int narrow_bn = ceil_div(ceil_div(n, sm_budget), narrow_wn) * narrow_wn;
        const bool can_fill_more = narrow_bn < wide_bn && int64_t(5) * m >= int64_t(4) * next_bm;
        const bool needs_columns = ceil_div(n, wide_bn) > sm_budget;
        const bool narrower_warps = world >= 8 &&
            ((wn >= 64 && (can_fill_more || needs_columns)) || short_k_tile);
        const int next_wn = narrower_warps ? narrow_wn : wide_wn;
        const int next_bn = narrower_warps ? narrow_bn : wide_bn;
        const int columns = ceil_div(n, next_bn);
        const int current_warps = current().warps();
        const int resident_blocks = std::max(1, std::min(int(capacity / std::get<0>(smem)),
            3 * deep_gemm_adaptive::WE_PER_CU / current_warps));
        const int current_tiles = ceil_div(m, bm) * ceil_div(n, bn);
        const bool removes_wave = current_tiles > sms * resident_blocks;
        const bool narrower_fragments = stages > 3 && wn > next_wn && columns > current_tiles && 2 * columns >= sm_budget;
        const bool whole_tile_n_wave = m <= bm && (removes_wave || narrower_fragments);
        if (columns <= sm_budget && (5 * columns >= 4 * sm_budget || whole_tile_n_wave) &&
                (wn > next_wn || short_k_tile || removes_wave)) {
            use_resident_tile(estimate({next_bm, next_bn, 128, next_wm, next_wn, 3}), 1);
        }
    }
    // Short streaming owners can keep their M warps when a deep input
    // tile still needs too many resident column rounds.
    if (world == 4 && owner_tail && packet_rows <= 8 && m <= bm && bm > wm && bk > 128 && stages >= 4 &&
            !cached_weights) {
        constexpr int columns = 4 * 16, narrow_wn = 16, input_k = 128, depth = 3;
        const int rows = ceil_div(m, wm) * wm;
        const auto narrow = estimate({rows, columns, input_k, wm, narrow_wn, depth});
        const int blocks = narrow.resident_blocks();
        const int rounds = column_rounds(columns, blocks, sm_budget);
        const int native_rounds = column_rounds(bn, current().resident_blocks(), sms);
        if (rows > ceil_div(m, 16) * 16 && rows <= bm && blocks >= 2 && native_rounds >= (bk / input_k) * rounds) {
            // Prefer wider column warps only when they lower the busiest CU's work.
            constexpr int wide_warp_n = 3 * 16, wide_columns = 2 * wide_warp_n;
            const auto wide = estimate({rows, wide_columns, input_k, wm, wide_warp_n, depth});
            const int wide_blocks = wide.resident_blocks();
            if (wide_blocks >= 2 && column_rounds(wide_columns, wide_blocks, sm_budget) * (wide_columns + 2 * rows) <
                                    rounds * (columns + 2 * rows))
                use_resident_tile(wide, wide_blocks);
            else
                use_resident_tile(narrow, blocks);
        }
    }
    // A full second resident column wave can reuse a deeper K window
    // across the row warps without giving up sender occupancy.
    if (world == 2 && m <= bm && m > 2 * wm && bm / wm >= 4 && stages == 3 &&
            ceil_div(k, bk) > 4 * stages) {
        const int columns = ceil_div(n, bn);
        const auto deeper = estimate({bm, bn, bk, wm, wn, stages + 1});
        if (2 * columns >= 3 * sms && columns <= 2 * sms && deeper.resident_blocks() >= 2) {
            ++stages;
            smem = deeper.smem;
        }
    }
    // Short K can trade one input stage for two resident narrow producers.
    // Keep the tiles already narrowed by the main resident-grid rules.
    if (world >= 8 && partial_r16_owner && m <= bm && m >= wm && wn >= 64 && wn % 32 == 0 &&
            wm * wn / 32 >= 96 && bk == 128 && stages > 3 && ceil_div(k, bk) <= 4 * stages &&
            bn % (2 * wn) == 0 && ceil_div(n, bn) < sm_budget &&
            ceil_div(n, bn / 4) <= 4 * sm_budget) {
        use_resident_tile(estimate({bm, bn / 4, bk, wm, wn / 2, stages - 1}), 2);
    }
    // Keep one native R4 owner per narrow column group while increasing
    // producer parallelism for a single row warp.
    if (world == 4 && m == bm && bm == wm && local_m == 4 &&
            bk == 128 && bn >= 4 * 16 && ceil_div(k, bk) >= 4 * 3) {
        constexpr int columns = 2 * 16, warp_columns = 16, depth = 3;
        const auto narrow = estimate({bm, columns, bk, wm, warp_columns, depth});
        if (ceil_div(n, columns) <= narrow.resident_blocks() * sm_budget)
            use_tile(narrow);
    // These short-owner alternatives are mutually exclusive. The coalesced
    // two-row tile keeps its priority over subsequent grid refinements.
    } else if (world >= 8 && m == bm && local_m == packet_rows && packet_rows >= 8 &&
            bk >= 128 && stages >= 3) {
        const int rounds = column_rounds(bn, current().resident_blocks(), sms);
        for (const int width : {bn / 2, bn}) {
            const int input_k = width < bn && packet_rows <= 8 ? std::min(bk, 128) : bk / 2;
            const int depth = input_k == 128 ? 3 : std::max(4, stages);
            const int warp_n = width < bn && packet_rows <= 8 ? 16 : wn;
            if (input_k < 64 || width < 2 * 16 || width % warp_n != 0 || k % input_k != 0)
                continue;
            const auto candidate = estimate({bm, width, input_k, wm, warp_n, depth});
            if (ceil_div(n, width) <= candidate.resident_blocks() * sm_budget && (rounds > 1 || warp_n < wn)) {
                use_tile(candidate);
                break;
            }
        }
    // Finish the full-M tile in one wave with a wider row warp.
    } else if (world >= 8 && m == 2 * bm && local_m == wm && !owner_tail && bk == 64 &&
            wn % 32 == 0 && stages >= 4 && ceil_div(n, bn) <= sm_budget &&
            ceil_div(k, 2 * bk) <= 4 * 3) {
        constexpr int depth = 3;
        const auto bytes = deep_gemm_int8::get_smem_config(depth, k, m, bn, 2 * bk, 1);
        const int output_warps = 2 * (bm / wm) * (bn / wn);
        if (std::get<0>(bytes) <= capacity &&
                deep_gemm_adaptive::tile_spill_ok(2 * wm, wn / 2, output_warps))
            config = {sm_budget, m, bn, 2 * bk, 2 * wm, wn / 2, depth, bytes};
    // Keep a nearly full two-tile ragged M extent in one tile so each
    // column can publish and reduce without waiting for a second producer.
    } else if (world >= 8 && owner_tail && packet_rows == 16 && m > bm && m <= 2 * bm &&
            2 * bm - m <= 2 * packet_rows && local_m < wm && wm - local_m <= packet_rows / 2 &&
            bk == 128 && stages >= 3 && ceil_div(k, bk) <= 4 * 3 &&
            n % (2 * bn) == 0 && ceil_div(n, 2 * bn) <= sm_budget) {
        const int wide_tiles = n / (2 * bn);
        const bool use_wide = 2 * wide_tiles >= sm_budget;
        // Keep the original column grid for short K when widening would leave most CUs idle.
        if (use_wide || (ceil_div(k, bk) <= 2 * stages && 8 * wide_tiles >= 3 * sm_budget))
            use_resident_tile(estimate({2 * bm, use_wide ? 2 * bn : bn, bk, 2 * wm, wn, stages}), 1);
    // Short compact packets can shrink K to keep a third column tile resident.
    } else if (world >= 8 && m == bm && bm == wm && local_m <= 2 &&
            is_single_owner_packet(world, local_m, bn) && bk == 128 && stages == 3 && k % 64 == 0) {
        const int columns = ceil_div(n, bn);
        if (columns > 2 * sms && columns <= 3 * sms) {
            const auto narrow = estimate({bm, bn, 64, wm, wn, 4});
            if (columns <= narrow.resident_blocks() * sm_budget)
                use_tile(narrow);
        }
    }
    // A grid that spills into a second wave can widen N. With idle columns,
    // try one complete owner per M tile instead.
    const int column_tiles = ceil_div(n, bn);
    if (column_tiles > sms && world > 2 && m == bm && bm / wm >= 4 && local_m % 16 == 0 &&
            bk == 128 && stages >= 3 && wn == 2 * 16 && bn == 2 * wn && n % (2 * bn) == 0 &&
            ceil_div(n, 2 * bn) * 4 >= 3 * sm_budget && ceil_div(n, 2 * bn) <= sm_budget &&
            ceil_div(k, bk) <= 8 * 3) {
        constexpr int depth = 3;
        const bool split_rows = world >= 8 && bm % (2 * wm) == 0 && ceil_div(k, bk) < 4 * depth;
        const auto wide = estimate({split_rows ? bm / 2 : bm, 2 * bn, bk, wm, wn, depth});
        if (wide.shared_bytes() <= capacity && deep_gemm_adaptive::tile_spill_ok(wm, wn, wide.warps()))
            use_tile(wide);
    } else if (column_tiles < sms && world >= 8 && local_m % 32 == 0 && 2 * local_m < bm &&
            bk == 128 && stages >= 3 && ceil_div(k, bk) <= 2 * stages) {
        const int warp_n = std::min(32, wn);
        const auto owner = estimate({local_m, bn, bk, 32, warp_n, stages - 1});
        if (bn % warp_n == 0 && owner.waves(world * column_tiles, sm_budget) == 1)
            use_tile(owner);
    }
    // Trade half of a long whole-M tile for wider columns when the native
    // grid already spans two waves. This also shortens the row accumulator.
    if (world > 2 && owner_tail && wm % 32 == 0 && local_m < 2 * wm &&
            (world >= 8 || local_m >= wm) && m <= bm && m > bm / 2 && wn <= 32 && ceil_div(k, bk) >= 4 * stages &&
            column_rounds(bn, current().resident_blocks(), sms) == 2) {
        const int columns = ceil_div(n, 32 * sm_budget) * 32;
        if (columns > bn && columns < 2 * bn)
            use_resident_tile(estimate({bm / 2, columns, bk, wm / 2, columns / 2, stages}), 1);
    }
    // Balance the M/N warp grid for partial owners shorter than two M warps
    // when the smaller fragments fit in the same resident producer rounds.
    const int panel = 4 * wm;
    if (world > 2 && wm == 3 * 16 && owner_tail &&
            local_m >= 2 * packet_rows && local_m < 2 * wm &&
            m > panel && m < 3 * panel && bm >= panel && (bm != panel || bn != panel) &&
            bk == 128 && stages == 3 && (bm / wm) * (bn / wn) >= 2 * deep_gemm_adaptive::WE_PER_CU) {
        const auto balanced = estimate({panel, panel, bk, wm, wm, stages});
        const auto original = current();
        const int current_slots = std::max(1, original.resident_blocks()) * sms;
        if (balanced.waves(balanced.tiles(m, n), sm_budget) <= ceil_div(original.tiles(m, n), current_slots))
            use_tile(balanced);
    }
    // Keep the producer waves for direct send while fitting the packet
    // epilogue within the warp and register budgets.
    const int column_waves = gemm_rs_column_rounds(n, bn, sms);
    if (m <= bm && column_waves <= 2 && !can_pipeline_channelwise_gemm_rs(config, m, world)) {
        constexpr int mma_extent = 16;
        const int columns_per_cta = ceil_div(n, sms * column_waves);
        const auto try_warp_grid = [&](int rows, int warp_m, int warp_n, int depth) {
            const int columns = ceil_div(columns_per_cta, warp_n) * warp_n;
            const auto candidate = estimate({rows, columns, bk, warp_m, warp_n, depth});
            const int threads = candidate.warps() * 32;
            // Each thread's scale fragment must tile the operand exactly.
            if (gemm_rs_tile_error(candidate.tile, true) || !memory.fits(candidate.smem) ||
                    rows % ceil_div(rows, threads) || columns % ceil_div(columns, threads))
                return false;
            config = candidate.config(sms);
            return true;
        };
        if (column_waves == 1 && m < bm && !deep_gemm_adaptive::tile_spill_ok(wm, wn, 0)) {
            for (int warp_n = wn - mma_extent; warp_n >= mma_extent; warp_n -= mma_extent)
                if (deep_gemm_adaptive::tile_spill_ok(wm, warp_n, 0) && try_warp_grid(bm, wm, warp_n, stages))
                    break;
        } else if (column_waves == 1 && world == 4 && partial_r16_owner && m >= wm &&
                   stages <= 3 && !cached_weights) {
            // Fewer column warps give the packet epilogue a larger register
            // allocation. Budget at least one input fragment per warp.
            const bool split_row_warp = wm == bm;
            const int rows = split_row_warp ? ceil_div(bm, 2 * mma_extent) * (2 * mma_extent) : bm;
            const int warp_m = split_row_warp ? rows / 2 : wm;
            const int wide_n = 2 * wn, narrow_n = wide_n - mma_extent;
            const bool less_padding = ceil_div(columns_per_cta, narrow_n) * narrow_n <
                                      ceil_div(columns_per_cta, wide_n) * wide_n;
            const int old_warps = current().warps();
            constexpr int warps_per_engine = deep_gemm_adaptive::WE_PER_CU;
            if (!deep_gemm_adaptive::tile_spill_ok(wm, wn, old_warps)) {
                for (const int warp_n : {less_padding ? narrow_n : wide_n, less_padding ? wide_n : narrow_n}) {
                    const int new_warps = (rows / warp_m) * ceil_div(columns_per_cta, warp_n);
                    if (!split_row_warp &&
                            ceil_div(new_warps, warps_per_engine) >= ceil_div(old_warps, warps_per_engine))
                        continue;
                    if (gemm_rs_tile_spill_ok(warp_m, warp_n, new_warps, 0, 1) &&
                            (try_warp_grid(rows, warp_m, warp_n, stages) ||
                             (stages > 2 && try_warp_grid(rows, warp_m, warp_n, 2))))
                        break;
                }
            }
        } else if (world >= 8 && owner_tail && packet_rows == 4 && local_m > packet_rows && !cached_weights &&
                   wm == bm && m < bm && m > wm / 2 &&
                   (column_waves == 1 || memory.blocks(smem) == 1) &&
                   column_waves * current().warps() > 2 * deep_gemm_adaptive::WE_PER_CU) {
            // Spread the short owners across additional row warps while
            // keeping the same column wave and the MMA tile alignment.
            for (const int row_warps : {2, 3}) {
                if (wm % (row_warps * mma_extent))
                    continue;
                const int warp_m = wm / row_warps, warp_n = row_warps * wn;
                const int columns = ceil_div(columns_per_cta, warp_n) * warp_n;
                const int wider_n = warp_n + mma_extent;
                if (columns % wider_n == 0 &&
                        !deep_gemm_adaptive::tile_spill_ok(warp_m, warp_n, row_warps * (columns / warp_n)) &&
                        deep_gemm_adaptive::tile_spill_ok(warp_m, wider_n, row_warps * (columns / wider_n)) &&
                        try_warp_grid(bm, warp_m, wider_n, stages))
                    break;
                if (try_warp_grid(bm, warp_m, warp_n, stages) || try_warp_grid(bm, warp_m, wider_n, stages))
                    break;
            }
        }
    }
    if (from_runtime_lut)
        return finish();

    constexpr int atom = 16, panel_size = 128;
    constexpr int max_columns = atom * deep_gemm_adaptive::MAX_WARPS_PER_BLOCK;
    const int columns_per_cu = ceil_div(n, sm_budget);
    const bool compact = m <= bm && bm <= 4 * atom;
    const auto short_row_tile = [&](int waves, int depth) {
        const int width = ceil_div(columns_per_cu, waves * 2 * atom) * 2 * atom;
        return estimate({bm, width, panel_size, bm, atom, depth});
    };

    // Merge columns for long dots when one wave leaves room for a second CTA.
    if (compact && k >= 32 * panel_size && columns_per_cu > std::max(bn, panel_size) &&
            columns_per_cu <= max_columns / 2)
        use_tile(short_row_tile(1, 4));

    // Splitting M can increase the warp count. Check the resulting CTA
    // before falling back to narrower columns or a balanced tile.
    const int original_bm = bm;
    config = constrain_fp8_promotion_config(config, k, m, n);
    const int limit = gemm_comm_warp_register_limit(current().warps());
    const bool accumulator_bound = fp8_accumulator_budget(k).registers(wm, wn) >= limit;
    if (compact && accumulator_bound)
        use_tile(short_row_tile(std::max(2, ceil_div(columns_per_cu, max_columns)), 3));
    else if (accumulator_bound || (bm < original_bm && m > bm && bk < panel_size))
        use_tile(estimate({panel_size, panel_size, panel_size, 32, 64, 4}));
    validate_gemm_rs_tile({bm, bn, bk, wm, wn, stages}, true);
    return finish();
}

struct ChannelwiseGemmRSKernelConfig {
    GemmRSLaunchGeometry launch;
    int shared_packets = 0;
    bool whole_owner_tiles = false;
    bool dense_s2_opt = false;
};

inline ChannelwiseGemmRSKernelConfig get_channelwise_gemm_rs_kernel_config(const Fp8GemmRSConfig& config,
                                                                          int m, int n, int k, int world) {
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    const auto resources = gemm_rs_tile_resources(config);
    auto launch = resources.launch_geometry(m, n);
    auto& [tiles, threads, shared_size] = launch;
    const int local_m = m / world;
    const int64_t capacity = gemm_comm_smem_capacity();
    const int output_bytes = bm * bn * 2;
    if (m <= bm && is_single_owner_packet(world, local_m, bn) &&
            shared_size + output_bytes <= capacity / gemm_rs_column_rounds(n, bn, sms))
        shared_size += output_bytes;

    if (can_pipeline_channelwise_gemm_rs(config, m, world)) {
        // Budget packed BF16 output while the warp's FP32 accumulator is live.
        const int packed_output_regs = wm * wn / (32 * 2);
        const int direct_blocks = resources.resident_blocks(0, packed_output_regs);
        const int packet_bytes = threads * 16;
        const int packets = get_gemm_rs_preferred_shared_packets(config, (capacity - shared_size) / packet_bytes);
        // Stage sends only when another compute wave is available and sender
        // storage preserves the estimated producer residency.
        const int slots = sms * direct_blocks;
        if (packets > 0 && slots > 0 && slots < tiles &&
                resources.resident_blocks(packets * packet_bytes, packed_output_regs) == direct_blocks) {
            // For partial owners, keep the extra address path only when a
            // complete input window can be used by the producer grid.
            const int owner_tiles = local_m / bm;
            const bool whole_owner_tiles = world == 2 && owner_tiles >= 2 &&
                (local_m % 16 == 0 || std::max(owner_tiles, ceil_div(tiles, slots)) >= stages);
            shared_size += packets * packet_bytes;
            return {launch, packets, whole_owner_tiles};
        }
    }
    return {launch, 0, false, stages == 2 && deep_gemm_adaptive::int8_adaptive_enabled(m, n, k)};
}

struct ChannelwiseAGResources : Fp8GemmAGResources {
    bool fits_warp(int wm, int wn, int warps) const {
        const auto budget = fp8_accumulator_budget(k);
        // Apply the row split to tall warps. Wide warps still need to fit the full CTA.
        return (wm <= wn || !budget.needs_row_split(wm, wn)) &&
               fits_registers(wm, wn, budget.fragments, warps);
    }

    // A cost estimate, separate from the register limit above. Extra live
    // sums compete with double-buffered inputs on active warp engines.
    bool can_pipeline_inputs(const GemmCommTileConfig& tile, int warp_k = 1) const {
        constexpr int engines = deep_gemm_adaptive::WE_PER_CU;
        const int active = std::min(engines, warps(tile) * warp_k);
        const int wm = std::get<4>(tile), wn = std::get<5>(tile);
        const int extra = fp8_accumulator_budget(k).extra_registers(wm, wn);
        return extra * engines < (wm + wn) / 2 * active;
    }

    // Feed each K partition two K64 atoms per stage on a single wave.
    // With live partial sums we need enough independent warps and, when
    // streaming across panels, shared memory beyond the input stages.
    bool can_deepen_split_k(const GemmCommTileConfig& tile, int warp_k) const {
        const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = tile;
        if (bk != 64 * warp_k || tiles(tile) > cus + world)
            return false;
        if (can_pipeline_inputs(tile, warp_k))
            return true;
        const bool full_grid = warps(tile) * warp_k >= deep_gemm_adaptive::WE_PER_CU;
        const bool single_panel = m <= bm || rows() == bm;
        return full_grid && (single_panel || 2 * std::get<0>(smem) < gemm_comm_smem_capacity());
    }
};

// Packet admission and later CE refinements share the same layout defaults.
// Keep K partitioning at the caller that selected the compute geometry.
inline Fp8GemmAGConfig make_channelwise_gemm_ag_packet(const GemmCommTileConfig& config,
        const Fp8GemmAGResources& resources, int chunk_rows, int warp_k = 1) {
    auto plan = Fp8GemmAGConfig::packet(config, chunk_rows);
    const int bm = std::get<1>(config);
    plan.rank_packet = resources.rows() % bm == 0 && bm % 32 == 0;
    plan.late_wait = resources.world == 2;
    plan.warp_k = warp_k;
    return plan;
}

// Compare native and adaptive compute tiles before reserving producer CUs.
template <class Select, class Decode>
inline GemmCommTileConfig refine_channelwise_ag_tile(const ChannelwiseAGResources& r,
        const GemmCommTileConfig& native, const Select& select, const Decode& decode) {
    const auto& [m, n, k, world, cus] = r;
    auto config = native;
    auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    if (r.rows() % bm == 0) {
        // Fill a single compute wave with wider columns when registers fit.
        const int slots = cus / ceil_div(m, bm), column_warps = bn / wn;
        if (slots) {
            const int width = column_warps * 16 * ceil_div(n, column_warps * 16 * slots);
            const int warp_n = width / column_warps;
            if (width > bn && warp_n <= 2 * wm &&
                    r.fits_warp(wm, warp_n, (bm / wm) * column_warps)) {
                for (int depth = stages; depth >= 2; --depth) {
                    auto candidate = r.tile(select, bm, width, bk, wm, warp_n, depth);
                    if (!candidate) continue;
                    if (r.cost(*candidate) < r.cost(config)) config = *candidate;
                    break;
                }
            }
        }
    }
    // Compare bounded row reuse against the native input box. Partial global
    // rows may use a three-atom tile; complete grids can reuse two row tiles.
    const int native_bm = std::get<1>(native), native_bn = std::get<2>(native);
    const int native_wm = std::get<4>(native), native_wn = std::get<5>(native);
    const int native_stages = std::get<6>(native);
    const bool reuse_rows = !r.can_pipeline_inputs(native);
    if (reuse_rows && m > 128 && k / bk > 2 * native_stages) {
        for (int tm : {3 * native_bm / 2, 2 * native_bm}) {
            const int twm = tm / (native_bm / native_wm), columns = native_bn / native_wn;
            if (tm > 512 || twm % 16 || twm > 128) continue;
            for (int tn : {native_bn / 2, 3 * native_bn / 4, native_bn}) {
                const int twn = tn / columns;
                if (tn % 16 || twn % 16 || !r.fits_warp(twm, twn, (tm / twm) * columns)) continue;
                for (int depth = native_stages; depth >= 2; --depth) {
                    auto candidate = r.tile(select, tm, tn, bk, twm, twn, depth);
                    if (!candidate || std::get<0>(std::get<7>(*candidate)) > std::get<0>(std::get<7>(native))) continue;
                    if (r.cost(*candidate, 2) < r.cost(config, 2) && r.cost(*candidate, 2) < 0.97 * r.cost(native, 2))
                        config = *candidate;
                    break;
                }
            }
        }
    }
    // The shared adaptive selector also balances partial prefill row grids.
    // The same register and padded-work gates apply at every M.
    if (auto candidate = decode(); candidate && r.cost(*candidate) < 0.97 * r.cost(config))
        config = *candidate;
    // Add parallelism to mostly populated, underfilled warp grids. Preserve
    // native tiles that already cover two WE groups or more.
    if (!reuse_rows && (bm / wm) * (bn / wn) < 2 * deep_gemm_adaptive::WE_PER_CU &&
            4 * int64_t(m) >= 3 * int64_t(bm)) {
        constexpr int target_warps = 2 * deep_gemm_adaptive::WE_PER_CU;
        auto best = std::make_tuple(std::abs((bm / wm) * (bn / wn) - target_warps), std::abs(wm - wn), -wm);
        for (int warp_m = 16; warp_m <= std::min(128, bm); warp_m += 16) {
            if (bm % warp_m) continue;
            for (int warp_n = 16; warp_n <= std::min(128, bn); warp_n += 16) {
                if (bn % warp_n) continue;
                const int warps = (bm / warp_m) * (bn / warp_n);
                const auto score = std::make_tuple(std::abs(warps - target_warps), std::abs(warp_m - warp_n), -warp_m);
                if (warps < 4 || warps > target_warps || score >= best ||
                        !r.fits_warp(warp_m, warp_n, warps)) continue;
                if (auto candidate = r.tile(select, bm, bn, bk, warp_m, warp_n, stages)) {
                    config = *candidate;
                    best = score;
                }
            }
        }
    }
    return config;
}

template <class Select>
inline Fp8GemmAGConfig select_channelwise_ag_transport(const ChannelwiseAGResources& r,
        const GemmCommTileConfig& native, const GemmCommTileConfig& config, const Select& select) {
    const auto& [m, n, k, world, cus] = r;
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    const auto& [ns, native_bm, native_bn, native_bk, native_wm, native_wn, native_stages, bytes] = native;
    const bool paired = channelwise_ag_pair_rows(k);
    if (m <= fp8_ag_peer_m_limit(world, k, true)) {
        const auto parts_for = [&](const GemmCommTileConfig& tile) {
            const auto& [cu, tm, tn, tk, twm, twn, depth, bytes] = tile;
            const int warps = (tm / twm) * (tn / twn);
            return gemm_comm_floor_power_of_two(std::max(1, std::min({paired ? 4 : 2,
                (paired ? 16 : 8) / warps, tk / (paired ? 64 : 128)})));
        };
        const auto packet = [&](const GemmCommTileConfig& tile) {
            const bool split = paired && std::get<3>(tile) % 128 == 0 && r.tiles(tile) <= cus && r.warps(tile) <= 8;
            return make_channelwise_gemm_ag_packet(tile, r, r.rows(), split ? 2 : 1);
        };
        const int native_tiles = r.tiles(native);
        const bool native_peer = native_tiles <= cus && r.fits_peer_window();
        // With a single row warp, split a partial panel across more CTAs
        // or widen a full panel to reserve one CU per peer. Either tile
        // must quantize its shard in one round of paired warps.
        if (paired && cus > world && m <= native_bm && native_bm == native_wm && r.fits_peer_window()) {
            const bool split = m < native_bm && native_peer && native_bk == 128 && r.warps(native) == 4;
            const bool widen = m == native_bm && native_tiles > cus && native_bk >= 256;
            const int columns = split ? r.warps(native) / 2 : ceil_div(n, (cus - world) * native_wm);
            if ((split || widen) && r.rows() <= columns && columns <= deep_gemm_adaptive::WE_PER_CU) {
                const int warp_n = split ? native_wn : native_wm;
                const int width = columns * warp_n;
                const int bytes = (native_bm + width) * native_bk;
                const int depth = std::min<int>(native_stages, gemm_comm_smem_capacity() / bytes);
                if (auto tile = r.tile(select, native_bm, width, native_bk,
                                       split ? native_wm : native_wm / 2, warp_n, depth))
                    return Fp8GemmAGConfig::peer(*tile, Fp8GemmAGProducer::Peer, parts_for(*tile));
            }
        }
        // With more peers than producer warps, a single row can fan out
        // directly while the following waves of column tiles run.
        if (paired && r.rows() == 1 && world > r.warps(native) &&
                native_bk >= 256 && r.warps(native) == 4 && native_tiles > 2 * cus)
            return Fp8GemmAGConfig::peer(native, Fp8GemmAGProducer::Peer);
        // Keep the last CUs for math if peer producers would spill a
        // whole-row grid into a second wave. Split row warps instead.
        if (native_peer && paired && m == native_bm && native_wm % 32 == 0 &&
                native_tiles + world > cus && r.warps(native) == deep_gemm_adaptive::WE_PER_CU) {
            if (auto tile = r.tile(select, native_bm, native_bn, native_bk, native_wm / 2,
                                   native_wn, std::min(4, native_stages)))
                return packet(*tile);
        }
        // Keep the two-stage packet when paired quantization overlaps with math.
        if (!native_peer && paired && stages == 2) return packet(config);
        if (native_tiles + world <= cus) {
            if (!native_peer) return packet(config);
            GemmCommTileConfig peer = native;
            int parts = parts_for(peer);
            const int warps = r.warps(native);
            int capacity = warps * parts / (paired ? 2 : 1);
            // Merge input slices only to remove an extra producer row round.
            // One-round producers keep their smaller K tile and avoid reduction.
            if (std::get<3>(peer) == 128 && native_stages >= 4 && warps <= 4 && r.rows() > capacity) {
                // A single row panel with paired producers can use the whole wave for math.
                // Balance N on warp boundaries and prefetch B during the gather.
                const int width = ceil_div(n, cus * 16) * 16;
                if (paired && m <= native_bm && native_bm == native_wm && width < native_bn) {
                    if (auto tile = r.tile(select, native_bm, width, 512, native_wm, 16, 4))
                        return packet(*tile);
                }
                // Merging two K slices need not halve the pipeline depth when
                // the larger operand tiles still fit in shared memory.
                const int depth = std::min<int>(native_stages, gemm_comm_smem_capacity() / ((native_bm + native_bn) * 256));
                if (auto candidate = r.tile(select, native_bm, native_bn, 256, native_wm, native_wn, depth)) {
                    peer = *candidate; parts = parts_for(peer);
                    capacity = warps * parts / (paired ? 2 : 1);
                }
            }
            if (ceil_div(r.rows(), capacity) > std::get<6>(peer)) return packet(peer);
            return Fp8GemmAGConfig::peer(peer, Fp8GemmAGProducer::Peer, parts);
        }
        // Keep a selected compute box that admits its producers. Also compare
        // native column balance with whole-row reuse inside the same wave.
        const int target = std::max(1, (cus - world) / ceil_div(m, native_bm));
        const int width = ceil_div(n, target * native_wn) * native_wn;
        const int column_warps = native_bn / native_wn;
        const int balanced_width = ceil_div(std::max(native_bn, width), 16 * column_warps) * 16 * column_warps;
        const int row_factor = ceil_div(m, native_bm);
        const auto producer_fits = [&](const GemmCommTileConfig& tile) {
            const auto& [cu, tm, tn, tk, twm, twn, depth, bytes] = tile;
            const int parts = parts_for(tile), warps = (tm / twm) * (tn / twn);
            const int capacity = warps * parts / (paired ? 2 : 1);
            // A bounded short dot can repay two producer pipeline rotations
            // while its complete producer/consumer grid remains resident.
            const int window = !paired && tm > native_bm && k / tk <= 2 * depth ? 2 * depth : depth;
            return capacity > 0 && (!paired || (warps * parts % 2 == 0 && warps * parts <= 16)) &&
                ceil_div(r.rows(), capacity) <= window && r.fits_peer_window();
        };
        std::optional<GemmCommTileConfig> best;
        if ((bm / wm) * (bn / wn) <= 8 && r.tiles(config) + world <= cus && producer_fits(config)) best = config;
        const auto score = [&](const GemmCommTileConfig& tile) {
            const auto& [cu, tm, tn, tk, twm, twn, depth, bytes] = tile;
            const int count = r.tiles(tile) + world;
            return std::make_tuple(ceil_div(count, cus) * double(tm) * tn +
                16.0 * count * (tm + tn) / cus, -depth * tk, std::abs(tk - native_bk));
        };
        for (const auto& [box, reuse_rows] : {
                std::pair{std::array{native_bm, native_bn, native_wm, native_wn}, false},
                std::pair{std::array{native_bn, native_bm, native_wn, native_wm}, false},
                std::pair{std::array{native_bm, std::max(native_bn, width), native_wm, native_wn}, false},
                std::pair{std::array{native_bm, balanced_width, native_wm, balanced_width / column_warps}, false},
                std::pair{std::array{row_factor * native_bm, native_bn, row_factor * native_wm, native_wn}, true},
                std::pair{std::array{3 * native_bm / 2, native_bn, 3 * native_wm / 2, native_wn}, true}}) {
            const auto [tm, tn, twm, twn] = box;
            const int warps = (tm / twm) * (tn / twn);
            if (tm > 512 || tn > 512 || twm > 128 || warps > 32 || (reuse_rows && warps > 2 * deep_gemm_adaptive::WE_PER_CU) ||
                    ceil_div(m, tm) * tm > ceil_div(m, native_bm) * native_bm ||
                    ceil_div(m, tm) * ceil_div(n, tn) + world > cus ||
                    !r.fits_warp(twm, twn, warps)) continue;
            for (int tk : {native_bk, std::max(128, native_bk / 2), 2 * native_bk}) {
                if (k % tk || (tk > native_bk && warps > 8)) continue;
                for (int depth = native_stages; depth >= 2; --depth) {
                    auto candidate = r.tile(select, tm, tn, tk, twm, twn, depth);
                    if (!candidate || (reuse_rows && !producer_fits(*candidate))) continue;
                    if (!best || score(*candidate) < score(*best)) best = *candidate;
                    break;
                }
            }
        }
        if (!best) return native_peer && producer_fits(native) ?
            Fp8GemmAGConfig::peer(native, Fp8GemmAGProducer::Peer, parts_for(native)) : packet(config);
        if (!producer_fits(*best)) return packet(*best);
        return Fp8GemmAGConfig::peer(*best, Fp8GemmAGProducer::Peer, parts_for(*best));
    }
    const int count = r.tiles(config), warps = (bm / wm) * (bn / wn);
    // A single, fully resident local panel needs no batching. Keep its
    // packet layout independent of any row split in the native tile.
    const bool whole = world == 2 && r.rows() == bm;
    const bool coarse = bm > native_bm && (!whole || count + world >= cus);
    const bool rank = r.rows() % bm == 0 && bm % 32 == 0 && !(world == 2 && coarse);
    int chunk = coarse && world == 2 ? 2 * bm :
        rank ? ceil_div(std::max(256, bm), bm) * bm : std::max(256, bm);
    // Avoid a full publication block followed by a one-row remainder.
    if (!rank && chunk < r.rows() && r.rows() <= 2 * chunk) chunk = ceil_div(r.rows(), 2);
    auto plan = make_channelwise_gemm_ag_packet(config, r, std::min(r.rows(), chunk));
    plan.rank_packet = rank;
    if (paired && bk % 128 == 0 && count <= cus && warps <= 8) plan.warp_k = 2;
    const int local_tiles = (r.rows() / bm) * ceil_div(n, bn);
    plan.local_wave = rank && (world >= 4 || whole) &&
        count + world >= (whole && bm >= 256 ? cus : 2 * cus) &&
        cus <= 2 * local_tiles + (whole ? world : 0) && 2 * local_tiles <= 4 * cus;
    if (!plan.local_wave && k / bk < stages && stages > 2) {
        if (auto candidate = r.tile(select, bm, bn, bk, wm, wn, std::max(2, k / bk)))
            plan.config = *candidate;
    }
    if (coarse && world - 1 >= stages) plan.chunk_rows = std::min(r.rows(), 2 * bm);
    // A complete K window benefits from fewer copy/publication nodes.
    if (k / bk <= stages) plan.chunk_rows = r.transfer_rows(bm);
    return plan;
}

inline std::optional<GemmCommTileConfig> get_channelwise_gemm_ag_adaptive_config(
        const ChannelwiseAGResources& resources, const GemmCommTileConfig& native) {
    const auto& [m, n, k, world, cus] = resources;
    const auto env = std::getenv("DG_INT8_ADAPTIVE");
    if (env && std::string_view(env) == "0")
        return std::nullopt;
    try {
        const auto adaptive = get_fp8_gemm_ag_native_config(m, n, k, world, true,
            constrain_fp8_promotion_config(
                deep_gemm_int8::get_adaptive_configs_int8(m, n, k, cus), k, m, n));
        const int wm = std::get<4>(adaptive), wn = std::get<5>(adaptive);
        const int warps = (std::get<1>(adaptive) / wm) * (std::get<2>(adaptive) / wn);
        // Adaptive geometry must repay its extra producers and padding.
        if (resources.fits_warp(wm, wn, warps) &&
                resources.cost(adaptive) < 0.97 * resources.cost(native))
            return adaptive;
    } catch (const c10::Error&) {
        // Adaptive GEMM may propose a tile that cannot satisfy the AG layout.
    }
    return std::nullopt;
}

// A paired producer hides its first quantization round during startup.
// Retain paired or partitioned peer producers when the costs tie.
inline bool prefer_channelwise_ag_packet(const Fp8GemmAGResources& r, int rounds, int bk, int stages, int parts) {
    if (rounds <= 1 || r.k / bk <= stages) return false;
    const bool paired = channelwise_ag_pair_rows(r.k);
    const int64_t quantization = int64_t(rounds - int(paired)) * r.k;
    const int64_t startup = int64_t(r.world - 1) * Fp8GemmAGResources::peer_startup_work;
    return quantization > startup || (!paired && parts == 1 && quantization == startup);
}

template <class Select>
inline Fp8GemmAGConfig refine_channelwise_gemm_ag_warps(Fp8GemmAGConfig plan,
        const ChannelwiseAGResources& r, const Select& select) {
    if (channelwise_ag_pair_rows(r.k) || plan.family != Fp8GemmAGFamily::Packet || !plan.config || plan.warp_k != 1)
        return plan;
    const auto original = *plan.config;
    const auto& [cu, bm, bn, bk, wm, wn, stages, smem] = original;
    const int original_warps = (bm / wm) * (bn / wn);
    constexpr int group = deep_gemm_adaptive::WE_PER_CU, target = 2 * group;
    const auto parts_for = [&](int warps) {
        return gemm_comm_floor_power_of_two(std::max(1, std::min({2, group / warps, bk / 128})));
    };
    const int producer_warps = original_warps * parts_for(original_warps);
    // Extra producer warps are useful only when the current row budget exceeds
    // its K pipeline. Keep every producer and consumer in one resident CU wave.
    const bool refine_peer = r.fits_peer_window() &&
        r.tiles(original) + r.world <= r.cus && ceil_div(r.rows(), producer_warps) > stages;
    const bool refine_packet = !((original_warps % group == 0 && r.tiles(original) >= r.cus) ||
                                 original_warps >= 3 * group);
    if (!refine_peer && !refine_packet) return plan;
    const double reference = r.warp_cost(original);
    auto best = std::make_tuple(reference, 0, 0, 0);
    std::optional<GemmCommTileConfig> peer;
    auto peer_key = std::make_tuple(INT_MAX, INT_MAX, INT_MAX);
    int peer_parts = 1;
    const int column_quantum = ceil_div(target, bm / wm) * wn;
    const int wave_quantum = ceil_div(group, bm / wm) * wn;
    const int wave_columns = ceil_div(r.n, r.cus * wave_quantum) * wave_quantum;
    for (int columns : {bn, ceil_div(bn, column_quantum) * column_quantum, wave_columns}) {
        if (ceil_div(r.tiles(original), r.cus) <
                ceil_div(ceil_div(r.m, bm) * ceil_div(r.n, columns), r.cus)) continue;
        for (int warp_m = 16; warp_m <= std::min(128, bm); warp_m += 16) {
            if (bm % warp_m) continue;
            for (int warp_n = 16; warp_n <= std::min(128, columns); warp_n += 16) {
                if (columns % warp_n) continue;
                const int warps = (bm / warp_m) * (columns / warp_n);
                if (warps < 2 || warps > 4 * group || !r.fits_warp(warp_m, warp_n, warps)) continue;
                const int parts = parts_for(warps), rounds = ceil_div(r.rows(), warps * parts);
                const bool producer_fits = refine_peer && columns == bn && rounds <= stages &&
                    !prefer_channelwise_ag_packet(r, rounds, bk, stages, parts);
                const bool packet_fits = refine_packet && columns <= 512 && warps <= target &&
                    !(columns == bn && warps > original_warps) &&
                    4 * warps * ceil_div(r.m, bm) * ceil_div(r.n, columns) >=
                        3 * original_warps * r.tiles(original);
                if (!producer_fits && !packet_fits) continue;
                auto candidate = r.tile(select, bm, columns, bk, warp_m, warp_n, stages);
                if (!candidate) continue;
                const int distance = std::abs(warp_m - wm) + std::abs(warp_n - wn);
                if (producer_fits) {
                    const auto key = std::make_tuple(warps, warp_m + warp_n, distance);
                    if (key < peer_key) { peer_key = key; peer = *candidate; peer_parts = parts; }
                }
                if (packet_fits) {
                    const double score = r.warp_cost(*candidate);
                    const auto key = std::make_tuple(score, distance, std::abs(warp_m - warp_n), -warp_m);
                    if (score < 0.99 * reference && key < best) { best = key; plan.config = *candidate; }
                }
            }
        }
    }
    return peer ? Fp8GemmAGConfig::peer(*peer, Fp8GemmAGProducer::Peer, peer_parts) : plan;
}

// For long dots, size the packet and math tile together. Keep
// schedules with dedicated local waves or split-K warps intact.
template <class Select>
inline Fp8GemmAGConfig refine_channelwise_packet(Fp8GemmAGConfig plan, const ChannelwiseAGResources& r,
                                                const Select& select, bool prequantized) {
    if (!channelwise_ag_pair_rows(r.k) || plan.warp_k != 1 || plan.local_wave)
        return plan;
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = *plan.config;
    const auto waves = [&](int h, int w) {
        return ceil_div<int64_t>(int64_t(ceil_div(r.m, h)) * ceil_div(r.n, w), r.cus);
    };
    const auto current = waves(bm, bn);
    const auto work = current * bm * bn;
    const int rows = r.rows();
    // Narrow projections have few independent columns. Batch pairs of
    // panels only when each rank can sustain a full four-stage pipeline.
    constexpr int panel = 128, packet_rows = 2 * panel, depth = 4;
    const bool can_pipeline = r.can_pipeline_inputs(*plan.config);
    if ((prequantized || can_pipeline) && r.n <= 2 * panel && bk == panel && rows >= depth * packet_rows &&
            r.tiles(*plan.config) >= ceil_div(r.cus, 2)) {
        if (auto tile = r.tile(select, panel, panel, bk, 32, 32, depth)) {
            // Without a row reduction the producer can send a full
            // pipeline of ready panels per publication.
            const int batch = prequantized ? depth * panel : packet_rows;
            const int chunk = batch * ceil_div(rows, batch * r.cus);
            auto narrow = make_channelwise_gemm_ag_packet(*tile, r, chunk);
            // Existing FP8 codes can move in whole panels without a row reduction.
            if (!prequantized) narrow.rank_packet = false;
            return narrow;
        }
    }
    if (!can_pipeline) return plan;
    // A 2:1 tile reuses more weights without padding the M tail. Fit
    // both operands at the current depth and keep a single wave busy.
    if (current == 1 && r.m < r.n) {
        const int width = gemm_comm_floor_power_of_two(gemm_comm_smem_capacity() / (3 * bk * stages));
        const int height = 2 * width;
        const auto count = int64_t(r.m / height) * ceil_div(r.n, width);
        if (width >= 64 && width <= 128 && r.m % height == 0 && (height != bm || width != bn) &&
                count <= r.cus && (count == r.tiles(*plan.config) || 4 * count >= 3 * r.cus)) {
            if (auto tile = r.tile(select, height, width, bk, 64, width / 4, stages))
                return make_channelwise_gemm_ag_packet(*tile, r, r.transfer_rows(height));
        }
    }
    if (plan.rank_packet) return plan;
    // A complete local panel can run before the remote panels arrive.
    // Keep between half and two CU waves of independent local columns.
    if (r.world >= 4 && bm < rows && rows < 2 * bm) {
        const int width = bn / 2;
        const auto columns = int64_t(ceil_div(r.n, width));
        if (2 * columns >= r.cus && columns <= 2 * r.cus && waves(rows, width) * rows * width <= work) {
            if (auto tile = r.tile(select, rows, width, 128, rows / 4, width / 4, 4)) {
                auto aligned = make_channelwise_gemm_ag_packet(*tile, r, rows);
                aligned.local_wave = true;
                return aligned;
            }
        }
    }
    // Balance A and B reuse only if the square tile adds no compute wave.
    if (bm != bn && bm == 4 * wm && bn == 4 * wn &&
            waves(bm, bm) <= current && waves(bm, bm) * bm * bm <= work) {
        if (auto tile = r.tile(select, bm, bm, 128, wm, wm, 4))
            plan.config = *tile;
    }
    return plan;
}

inline Fp8GemmAGConfig select_channelwise_gemm_ag_config(int m, int n, int k, int world,
                                                        bool prequantized = false) {
    const int cus = get_num_sms();
    const ChannelwiseAGResources resources{{m, n, k, world, cus}};
    if (auto required = fp8_ag_required_native_layout(resources)) return *required;
    const bool paired = channelwise_ag_pair_rows(k);
    const auto select = [&](const GemmCommTileConfig& config) {
        const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
        TORCH_CHECK(resources.fits_warp(wm, wn, (bm / wm) * (bn / wn)),
                    "automatic AG refinement exceeds the register budget");
        return get_fp8_gemm_ag_native_config(m, n, k, world, true, config);
    };
    const auto config = get_fp8_gemm_ag_native_config(m, n, k, world, true, std::nullopt);
    const auto decode = [&] { return get_channelwise_gemm_ag_adaptive_config(resources, config); };
    const auto refined = refine_channelwise_ag_tile(resources, config, select, decode);
    auto plan = select_channelwise_ag_transport(resources, config, refined, select);
    // Compare column reuse before tuning split-K. A deeper pipeline for
    // the same warp grid does not reduce the number of useful columns.
    const auto& [ns, native_m, native_n, native_k, nwm, nwn, native_depth, nbytes] = config;
    const bool partial_owner = resources.rows() % 32 && std::get<3>(*plan.config) > native_k &&
                               std::get<2>(*plan.config) < native_n;

    if (paired && plan.warp_k > 1 && resources.can_deepen_split_k(*plan.config, plan.warp_k)) {
        const auto& [cu, bm, bn, bk, wm, wn, stages, smem] = *plan.config;
        if (auto tile = resources.tile(select, bm, bn, 2 * bk, wm, wn, stages))
            plan.config = *tile;
    }
    const auto finish_peer = [&](Fp8GemmAGConfig selected) {
        // Reserving peer producers must repay a shallower, more expensive math
        // box. CE can retain the native pipeline without occupying those CUs.
        const int peer_warps = resources.warps(*selected.config);
        const bool sustained_math = m >= 2 * std::get<1>(*selected.config) &&
            k >= 2 * std::get<3>(config) * std::get<6>(config) &&
            (k / std::get<3>(*selected.config) >= 4 * std::get<6>(*selected.config) ||
             peer_warps >= 4 * deep_gemm_adaptive::WE_PER_CU);
        if (!paired && selected.warp_k == 1 && resources.rows() > 16 && sustained_math &&
                std::get<6>(config) > std::get<6>(*selected.config) &&
                resources.tiles(config) + world > cus &&
                resources.warp_cost(config) < 0.97 * resources.warp_cost(*selected.config))
            selected = make_channelwise_gemm_ag_packet(config, resources, resources.rows());
        return selected;
    };
    if (plan.family == Fp8GemmAGFamily::Peer) {
        const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = *plan.config;
        const int rows_per_round = (bm / wm) * (bn / wn) * plan.warp_k / (paired ? 2 : 1);
        const int rounds = ceil_div(m / world, rows_per_round);
        if (!prefer_channelwise_ag_packet(resources, rounds, bk, stages, plan.warp_k)) {
            // Refine the peer math box before comparing its final input window.
            const int depth = stages;
            if (!paired && plan.warp_k == 1 && bm < m && m <= 2 * bm) {
                constexpr int group = deep_gemm_adaptive::WE_PER_CU;
                const int tm = ceil_div(m, bm) * bm;
                const int quantum = ceil_div(group, tm / wm) * wn;
                const int tn = ceil_div(ceil_div(bm * bn, tm), quantum) * quantum;
                auto candidate = resources.tile(select, tm, tn, bk, wm, wn, depth);
                if (candidate && resources.tiles(*candidate) + world <= cus &&
                        resources.warp_cost(*candidate) < 0.90 * resources.warp_cost(*plan.config))
                    plan.config = *candidate;
            }
            return finish_peer(plan);
        }
        plan = make_channelwise_gemm_ag_packet(*plan.config, resources, resources.rows(), plan.warp_k);
    }
    // A tail shorter than one MMA row atom does not justify shrinking every
    // full owner panel. Retain the native row reuse and predicate the tail.
    const auto& [cs, tile_m, tile_n, tile_k, cwm, cwn, tile_depth, cbytes] = *plan.config;
    const int owner_tail = resources.rows() % native_m;
    const bool compact_tail = plan.warp_k == 1 && resources.rows() >= native_m &&
        owner_tail > 0 && owner_tail < 16 && tile_m < native_m && tile_k == native_k && native_depth >= tile_depth;
    // Short dots cannot amortize a larger K block that halves column reuse.
    const bool short_dot = !paired && k / native_k <= 3 * native_depth && tile_k > native_k && tile_n < native_n;
    const bool whole_panel = m <= native_m && m <= tile_m &&
        (native_k == tile_k || (native_n <= tile_n && native_depth > tile_depth)) &&
        ceil_div(resources.tiles(config), cus) <= ceil_div(resources.tiles(*plan.config), cus) &&
        resources.cost(config) < 0.97 * resources.cost(*plan.config);
    if (compact_tail || short_dot || whole_panel || partial_owner)
        plan = make_channelwise_gemm_ag_packet(config, resources, resources.rows());
    if (plan.warp_k == 1) {
        const auto [cu, bm, bn, bk, wm, wn, depth, bytes] = *plan.config;
        const int min_k = paired ? 256 : 128;
        if (m <= bm && bk >= 2 * min_k && depth == 2 && k / bk >= 2 * depth) {
            // Double the pipeline depth without increasing operand storage.
            if (auto candidate = resources.tile(select, bm, bn, bk / 2, wm, wn, std::min(4, 2 * depth)))
                plan.config = *candidate;
        }
    }
    plan = refine_channelwise_gemm_ag_warps(plan, resources, select);
    if (plan.family != Fp8GemmAGFamily::Packet) return finish_peer(plan);
    // Keep a complete math panel in a partial-owner packet. Wider row warps
    // preserve the input-storage budget when halving the K tile.
    if (plan.late_wait && !plan.rank_packet && plan.warp_k == 1) {
        const auto [cu, bm, bn, bk, wm, wn, depth, bytes] = *plan.config;
        const int rows = m / world;
        if (rows > bm && rows < 2 * bm && plan.chunk_rows < bm && bk > 128 &&
                !paired && 2 * wm <= 128 && bm % (2 * wm) == 0) {
            if (auto candidate = resources.tile(select, bm, bn, bk / 2, 2 * wm, wn, depth)) {
                plan.config = *candidate;
                plan.chunk_rows = bm;
            }
        }
    }
    plan = refine_channelwise_packet(plan, resources, select, prequantized);
    const auto& [sms, block_rows, width, dot, warp_m, warp_n, stages, storage] = *plan.config;
    // Round an odd column count up to warp pairs. Reserve a CU per peer
    // only when all producer rows and all columns fit in the first wave.
    if (!prequantized && paired && cus > world && resources.fits_peer_window() &&
            m <= block_rows && block_rows == warp_m && (width / warp_n) % 2 &&
            ceil_div(n, width) > cus - world) {
        constexpr int atom = 16;
        const int pairs = ceil_div(n, 2 * atom * (cus - world));
        if (resources.rows() <= pairs && pairs <= deep_gemm_adaptive::WE_PER_CU) {
            const int columns = pairs * 2 * atom;
            const int depth = std::min(stages, int(gemm_comm_smem_capacity() / ((block_rows + columns) * dot)));
            if (auto tile = resources.tile(select, block_rows, columns, dot, atom, block_rows, depth))
                return Fp8GemmAGConfig::peer(*tile, Fp8GemmAGProducer::Peer);
        }
    }
    // Prefetch weights when a packet covers all rows or serves several tiles.
    const bool full_owner = prequantized && resources.rows() > block_rows && plan.chunk_rows == resources.rows();
    if (m <= block_rows || (!plan.rank_packet && (partial_owner || full_owner)))
        plan.late_wait = true;
    return plan;
}

} // namespace deep_gemm::gemm_comm
