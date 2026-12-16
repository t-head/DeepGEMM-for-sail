#pragma once

#include <hggc.h>
#include <hggc_runtime.h>
#include <hgrtc.h>
#include <deep_jit/utils/lazy.hpp>

#define DJ_HG(call) do { const auto status_ = (call); \
    DJ_HOST_ASSERT(status_ == HGGC_SUCCESS, "{} returned HG error {}", #call, int(status_)); } while (0)
#define DJ_HGRTC(call) do { const auto status_ = (call); \
    DJ_HOST_ASSERT(status_ == HGRTC_SUCCESS, "{}: {}", #call, hgrtcGetErrorString(status_)); } while (0)

namespace deep_jit::ppu::driver {

DJ_DECL_LAZY_DL_HANDLE(get_driver_handle, "libhggc.so")
DJ_DECL_LAZY_DL_FUNCTION(get_driver_handle, hgGetErrorName)
DJ_DECL_LAZY_DL_FUNCTION(get_driver_handle, hgGetErrorString)
DJ_DECL_LAZY_DL_FUNCTION(get_driver_handle, hgFuncGetAttribute)
DJ_DECL_LAZY_DL_FUNCTION(get_driver_handle, hgFuncSetAttribute)
DJ_DECL_LAZY_DL_FUNCTION(get_driver_handle, hgOccupancyMaxActiveBlocksPerMultiprocessor)
#if HGGC_VERSION >= 12010
DJ_DECL_LAZY_DL_FUNCTION(get_driver_handle, hgTensorMapEncodeTiled)
#endif

}  // namespace deep_jit::ppu::driver
