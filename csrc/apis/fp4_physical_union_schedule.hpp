#pragma once

#include <cstdint>

namespace deep_gemm::attention {

// The fixed 1024-row H32 P128 producer emits its grouped MXFP4 plan alone.
// A dual plan may append that fallback plan after a seven-worker plan.
// Both plans contain their own sentinel.
constexpr std::int64_t fp4_physical_union_schedule_start(std::int64_t rows, int num_sms, int workers_per_cu) {
    if (num_sms <= 0 || workers_per_cu <= 0)
        return -1;
    const std::int64_t fallback_rows = std::int64_t{num_sms} * workers_per_cu + 1;
    if (rows == fallback_rows)
        return 0;
    if (num_sms == 39) {
        const std::int64_t primary_rows = std::int64_t{num_sms} * 7 + 1;
        if (rows == primary_rows + fallback_rows)
            return primary_rows;
    }
    return -1;
}

}  // namespace deep_gemm::attention
