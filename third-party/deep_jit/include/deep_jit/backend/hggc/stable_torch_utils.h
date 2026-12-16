#pragma once

#include <hggc_runtime.h>
#if !DJ_DISABLE_GIL
#include <c10/cuda/CUDAStream.h>
#endif

namespace deep_jit::hggc {

inline hggcStream_t current_stream() {
#if DJ_DISABLE_GIL
    return nullptr;
#else
    return reinterpret_cast<hggcStream_t>(c10::cuda::getCurrentCUDAStream().stream());
#endif
}

}  // namespace deep_jit::hggc
