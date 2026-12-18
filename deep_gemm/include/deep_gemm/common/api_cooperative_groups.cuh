#pragma once

#include <deep_gemm/common/api_builtin.cuh>

#if !DG_PPU_USE_LEGACY_SDK_API
#include <sail/cooperative_groups.h>
#include <sail/cooperative_groups/scan.h>
#else
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>
namespace sail { namespace cooperative_groups = ::cooperative_groups; }
#endif
