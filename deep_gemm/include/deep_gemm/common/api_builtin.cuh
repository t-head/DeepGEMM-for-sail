#pragma once

// SDK 2.3 is the boundary of the BF16 builtin, CUB and cooperative-groups API rename:
// 2.3 and later use the current spellings, older SDKs keep the legacy ones.
#if defined(__HGGCCC_VER_MAJOR__) && defined(__HGGCCC_VER_MINOR__) && \
    (__HGGCCC_VER_MAJOR__ > 2 || \
     (__HGGCCC_VER_MAJOR__ == 2 && __HGGCCC_VER_MINOR__ >= 3))
#define DG_PPU_USE_LEGACY_SDK_API 0
#else
#define DG_PPU_USE_LEGACY_SDK_API 1
#endif

#if !DG_PPU_USE_LEGACY_SDK_API
#define DG_BF162FLOAT(...) __hg_bfloat162float(__VA_ARGS__)
#define DG_BF1622FLOAT2(...) __hg_bfloat1622float2(__VA_ARGS__)
#define DG_FLOATS2BF162_RN(...) __hg_floats2bfloat162_rn(__VA_ARGS__)
#define DG_LOW2BF16(...) __hg_low2bfloat16(__VA_ARGS__)
#define DG_HIGH2BF16(...) __hg_high2bfloat16(__VA_ARGS__)
#define DG_FLOAT2BF16(...) __hg_float2bfloat16(__VA_ARGS__)
#define DG_FLOAT2BF16_RN(...) __hg_float2bfloat16_rn(__VA_ARGS__)
#define DG_FLOAT2BF162_RN(...) __hg_float2bfloat162_rn(__VA_ARGS__)
#define DG_BF16_AS_USHORT(...) __hg_bfloat16_as_ushort(__VA_ARGS__)
#define DG_BF162BF162(...) __hg_bfloat162bfloat162(__VA_ARGS__)
#define DG_USHORT_AS_BF16(...) __hg_ushort_as_bfloat16(__VA_ARGS__)
#define DG_HALVES2BF162(...) __hg_halves2bfloat162(__VA_ARGS__)
#define DG_FLOAT22BF162_RN(...) __hg_float22bfloat162_rn(__VA_ARGS__)
#else
#define DG_BF162FLOAT(...) __bfloat162float(__VA_ARGS__)
#define DG_BF1622FLOAT2(...) __bfloat1622float2(__VA_ARGS__)
#define DG_FLOATS2BF162_RN(...) __floats2bfloat162_rn(__VA_ARGS__)
#define DG_LOW2BF16(...) __low2bfloat16(__VA_ARGS__)
#define DG_HIGH2BF16(...) __high2bfloat16(__VA_ARGS__)
#define DG_FLOAT2BF16(...) __float2bfloat16(__VA_ARGS__)
#define DG_FLOAT2BF16_RN(...) __float2bfloat16_rn(__VA_ARGS__)
#define DG_FLOAT2BF162_RN(...) __float2bfloat162_rn(__VA_ARGS__)
#define DG_BF16_AS_USHORT(...) __bfloat16_as_ushort(__VA_ARGS__)
#define DG_BF162BF162(...) __bfloat162bfloat162(__VA_ARGS__)
#define DG_USHORT_AS_BF16(...) __ushort_as_bfloat16(__VA_ARGS__)
#define DG_HALVES2BF162(...) __halves2bfloat162(__VA_ARGS__)
#define DG_FLOAT22BF162_RN(...) __float22bfloat162_rn(__VA_ARGS__)
#endif
