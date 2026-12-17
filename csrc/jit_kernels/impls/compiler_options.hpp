#pragma once

#include "../../runtime/jit.hpp"

namespace deep_gemm {

// Operators choose the scheduling features they need. Keep the ordering of
// LLVM flags identical for HGCC and HGRTC and independent of the cache tag.
struct CompilerTuning {
    bool offline = false;
    bool interleave = false;
    bool adjust_tsm = true;
    bool reassign = true;
    bool mma_reuse = true;
    bool prefer_mma = false;
    bool offline_mma = false;
    bool force_vregrr = false;
    bool offline_vregrr = false;
    bool sort_copy = false;
    bool disable_simt = false;
    bool offline_reuse = false;
    bool offline_boundary = false;

    Jit::CompilerOptions operator()(const Jit& owner, const std::string& tag) const {
        const bool online = !offline && owner.default_compiler_options.use_hgrtc.value_or(false);
        Jit::CompilerOptions result{.tag = tag, .use_hgrtc = online};
        const auto tune = [&](const char* flag) { result.tuning_flags.emplace_back(flag); };
        if (owner.device.is_v15()) {
            tune("-ppu-patch-fence-ppu=false");
            tune("-wno-loop-miss-transform");
            tune("-ppu-cg-to-kp1=true");
            tune("-ppu-fix-uninit=true");
            if (interleave) tune("-ppu-blksync-nb-schedule-boundary=true");
            tune("-ppu-simt-branch=false");
            if (interleave) {
                if (adjust_tsm) tune("-ppu-adjust-tsm-valu-war=13");
                if (reassign) tune("-ppu-reassign-subregs=true");
                tune("-ppu-pref-fma-reuse=true");
                if (mma_reuse) tune("-ppu-pref-mma-reuse=true");
            } else if (prefer_mma || (!online && offline_mma)) {
                tune("-ppu-pref-mma-reuse=true");
            }
            if (force_vregrr || (!online && offline_vregrr)) tune("-ppu-force-vregrr=true");
            if (sort_copy) tune("-sort-copy-before-coalesce");
        } else if (disable_simt) {
            tune("-ppu-simt-branch=false");
        }
        if (!online && offline_boundary) {
            tune("-ppu-blksync-nb-schedule-boundary=true");
            tune("-ppu-adjust-tsm-valu-war=13");
        }
        if (!online && offline_reuse) {
            tune("-ppu-reassign-subregs=true");
            tune("-ppu-pref-fma-reuse=true");
            tune("-ppu-pref-mma-reuse=true");
        }
        return result;
    }
};

inline Jit::CompilerOptions compiler_options(const std::string& tag, CompilerTuning tuning = {}) {
    return tuning(*jit.get(), tag);
}

}  // namespace deep_gemm
