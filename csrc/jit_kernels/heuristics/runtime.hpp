#pragma once

#include <atomic>
#include <optional>

#include "../../jit/device_runtime.hpp"
#include "../../utils/exception.hpp"
#include "../../utils/lazy_init.hpp"

namespace deep_gemm {

class HeuristicsRuntime {
    static constexpr int kLegacyMKAlignmentForContiguousLayout = 128;

    std::atomic<bool> deterministic_algorithms{false};
    std::atomic<bool> dsv41_dense_pow2{false};
    bool ignore_compile_dims = false;
    int block_m_multiple_of = 1;
    int block_n_multiple_of = 1;
    int mk_alignment_for_contiguous_layout = kLegacyMKAlignmentForContiguousLayout;

public:
    void use_deterministic_algorithms(bool enabled) {
        deterministic_algorithms.store(enabled);
    }

    bool get_deterministic_algorithms() const {
        return deterministic_algorithms.load();
    }

    void set_dsv41_dense_pow2(bool enabled) {
        dsv41_dense_pow2.store(enabled);
    }

    bool get_dsv41_dense_pow2() const {
        return dsv41_dense_pow2.load();
    }

    void set_ignore_compile_dims(const bool& new_value) {
        ignore_compile_dims = new_value;
    }

    bool get_ignore_compile_dims() const {
        return ignore_compile_dims;
    }

    void set_block_size_multiple_of(const int& new_block_m_multiple_of, const int& new_block_n_multiple_of) {
        block_m_multiple_of = new_block_m_multiple_of;
        block_n_multiple_of = new_block_n_multiple_of;
    }

    int get_block_m_multiple_of() const {
        return block_m_multiple_of;
    }

    int get_block_n_multiple_of() const {
        return block_n_multiple_of;
    }

    void set_mk_alignment_for_contiguous_layout(const int& new_value) {
        mk_alignment_for_contiguous_layout = new_value;
    }

    int get_mk_alignment_for_contiguous_layout() const {
        return mk_alignment_for_contiguous_layout;
    }
    int get_theoretical_mk_alignment_for_contiguous_layout(const std::optional<int>& expected_m) const {
        return kLegacyMKAlignmentForContiguousLayout;
    }
};

static auto heuristics_runtime = LazyInit<HeuristicsRuntime>([](){ return std::make_shared<HeuristicsRuntime>(); });

} // namespace deep_gemm
