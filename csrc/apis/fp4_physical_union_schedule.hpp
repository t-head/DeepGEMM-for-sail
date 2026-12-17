#pragma once

#include <cstdint>

namespace deep_gemm::attention {

// One scheduler start record per configured worker, plus the end sentinel.
constexpr bool fp4_physical_union_schedule_matches(std::int64_t rows, int num_sms, int workers_per_cu) {
    return num_sms > 0 && workers_per_cu > 0 &&
           rows == std::int64_t{num_sms} * workers_per_cu + 1;
}

}  // namespace deep_gemm::attention
