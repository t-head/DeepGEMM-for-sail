#pragma once

#include <map>
#include <tuple>
#include "../../runtime/jit.hpp"

namespace deep_gemm {

// Keep Sail's operator tuning policy outside the standalone PPU backend.
inline deep_jit::ppu::CompilerOptions compiler_options(const std::string& name, bool force_offline = false) {
    const bool v15 = jit->device.is_v15();
    const bool online = !force_offline && jit->default_compiler_options.rtc && !name.starts_with("ppu_mega_mhc");
    deep_jit::ppu::CompilerOptions result{.tag = name, .use_hgrtc = online};
    const auto tune = [&](const char* flag) { result.tuning_flags.emplace_back(flag); };
    const auto has = [&](const char* text) { return name.find(text) != std::string::npos; };
    if (v15) {
        tune("-ppu-patch-fence-ppu=false");
        tune("-wno-loop-miss-transform");
        tune("-ppu-cg-to-kp1=true");
        tune("-ppu-fix-uninit=true");
        const bool scatter = has("fp8_blockwise_mega_moe_scatter");
        const bool interleaved = scatter || has("fp8_grouped_deep_gemm") || has("fp8_deep_gemm") ||
            name == "fp8_blockwise_gemm_rs" || has("fp8_blockwise_mega_moe_dispatch_gemm1") ||
            (has("mqa_logits") && !has("paged"));
        if (interleaved) tune("-ppu-blksync-nb-schedule-boundary=true");
        tune("-ppu-simt-branch=false");
        if (interleaved) {
            const bool wide_dsa = name == "attention_mqa_logits_fp4_dsa";
            if (!wide_dsa) tune("-ppu-adjust-tsm-valu-war=13");
            if (!scatter) tune("-ppu-reassign-subregs=true");
            tune("-ppu-pref-fma-reuse=true");
            // SDK workaround for the FP4 prefill MMA reuse crash.
            if (!wide_dsa && name != "attention_mqa_logits_fp4") tune("-ppu-pref-mma-reuse=true");
        } else if (name == "bf16_gemm_rs" || (!online && has("bf16_deep_gemm_cute_free"))) {
            tune("-ppu-pref-mma-reuse=true");
        }
        if (name == "attention_mqa_logits_fp4" ||
            (!online && (name == "attention_sparse_mqa_logits_fp4" || name == "attention_paged_mqa_logits_fp4_grouped")))
            tune("-ppu-force-vregrr=true");
        if (has("w4a16") || has("w4a8_nvfp4")) tune("-sort-copy-before-coalesce");
    } else if (name.starts_with("megamoe_int8_") || name == "ppu_bf16_mega_gate") {
        tune("-ppu-simt-branch=false");
    }
    if (!online && name == "v41f_wv_o_proj") {
        tune("-ppu-blksync-nb-schedule-boundary=true");
        tune("-ppu-adjust-tsm-valu-war=13");
    }
    if (!online && (name == "ppu_mega_mhc_single" || name == "v41f_wv_o_proj")) {
        tune("-ppu-reassign-subregs=true");
        tune("-ppu-pref-fma-reuse=true");
        tune("-ppu-pref-mma-reuse=true");
    }
    return result;
}

// On small GEMMs building the full source on every hit costs more than launch.
// Index only proven compile keys. The owning runtime retains all loaded modules.
template <class Op, class Args>
inline CompiledKernel compile_cached(const std::string& tag, const Args& args) {
    const auto owner = jit.get();
    const auto build = [&] {
        return owner->compile(tag, Op::generate(args), compiler_options(tag));
    };
    if (owner->is_precompiling() || owner->env.get<bool>("JIT_DISABLE_SHORTCUT_CACHE", false) ||
        owner->env.get<bool>("JIT_DEBUG", false))
        return build();

    using Key = std::pair<std::string, decltype(Op::compile_key(args))>;
    static thread_local std::weak_ptr<Jit> previous;
    static thread_local std::map<Key, std::weak_ptr<Jit::Kernel>> cache;
    if (previous.lock() != owner) {
        cache.clear();
        previous = owner;
    }
    Key key{tag, Op::compile_key(args)};
    if (const auto it = cache.find(key); it != cache.end())
        if (auto kernel = it->second.lock()) return kernel;
    auto kernel = build();
    cache.insert_or_assign(std::move(key), kernel);
    return kernel;
}

}  // namespace deep_gemm
