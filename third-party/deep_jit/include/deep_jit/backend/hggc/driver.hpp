#pragma once

#include <hggc.h>
#include <hggc_runtime.h>
#include <hggc_ad.h>
#include <hgrtc.h>
#include <deep_jit/utils/lazy.hpp>

#define DJ_HG(call) do { const auto status_ = (call); \
    DJ_HOST_ASSERT(status_ == HGGC_SUCCESS, "{} returned HG error {}", #call, int(status_)); } while (0)
#define DJ_HGRTC(call) do { const auto status_ = (call); \
    DJ_HOST_ASSERT(status_ == HGRTC_SUCCESS, "{}: {}", #call, hgrtcGetErrorString(status_)); } while (0)

namespace deep_jit::hggc::driver {

DJ_DECL_LAZY_DL_HANDLE(get_driver_handle, "libhggc.so")
DJ_DECL_LAZY_DL_FUNCTION(get_driver_handle, hgGetErrorName)
DJ_DECL_LAZY_DL_FUNCTION(get_driver_handle, hgGetErrorString)
DJ_DECL_LAZY_DL_FUNCTION(get_driver_handle, hgFuncGetAttribute)
DJ_DECL_LAZY_DL_FUNCTION(get_driver_handle, hgFuncSetAttribute)
DJ_DECL_LAZY_DL_FUNCTION(get_driver_handle, hgOccupancyMaxActiveBlocksPerMultiprocessor)
DJ_DECL_LAZY_DL_FUNCTION(get_driver_handle, hgCtxGetCurrent)
DJ_DECL_LAZY_DL_FUNCTION(get_driver_handle, hgCtxGetId)
DJ_DECL_LAZY_DL_FUNCTION(get_driver_handle, hgDeviceGet)
DJ_DECL_LAZY_DL_FUNCTION(get_driver_handle, hgDeviceGetAttributeAD)
DJ_DECL_LAZY_DL_FUNCTION(get_driver_handle, hgModuleLoad)
DJ_DECL_LAZY_DL_FUNCTION(get_driver_handle, hgModuleGetFunction)
DJ_DECL_LAZY_DL_FUNCTION(get_driver_handle, hgModuleUnload)
DJ_DECL_LAZY_DL_FUNCTION(get_driver_handle, hgLaunchKernelEx)
#if HGGCRT_VERSION >= 12080 && defined(DJ_JIT_USE_RUNTIME_API)
DJ_DECL_LAZY_DL_FUNCTION(get_driver_handle, hgKernelGetFunction)
#endif
#if HGGC_VERSION >= 12010
DJ_DECL_LAZY_DL_FUNCTION(get_driver_handle, hgTensorMapEncodeTiled)
#endif

}  // namespace deep_jit::hggc::driver
