#pragma once
#include <algorithm>
#include <cstdint>
#include <tuple>
#include <optional>

namespace deep_gemm::dense_fused::native_admission {

// Residency is measured for these exact templates on the 39-CU device.
// It is a compiler/resource property, never a measured shape latency.
struct Tile { int m,n,wm,wn,stages,resident; };
struct Work { int64_t padded,critical,waves,b_panels; };
inline int64_t div_up(int64_t x,int64_t y) { return (x+y-1)/y; }
inline Work work(int64_t m,int64_t n,const Tile& t) {
    const int64_t blocks=div_up(m,t.m)*div_up(n,t.n),area=int64_t(t.m)*t.n;
    return {blocks*area,div_up(blocks,39)*area,
            div_up(blocks,39*t.resident)*t.resident*area,div_up(m,t.m)};
}

// This helper is only reached inside the existing native family. The caller
// checks the validated CU, TSM, register, thread and LLC resource domain.
// The formulas are deliberately shared with the frozen Python experiment.
inline Tile choose(int64_t m,int64_t n,int64_t k,Tile selected) {
    if (k<768 || n%128) return selected;
    Work old=work(m,n,selected);
    if (selected.m==64 && selected.n==128 && selected.stages==3) {
        const Tile shallow{64,128,32,32,2,4};
        const Work next=work(m,n,shallow);
        if (next.waves<old.waves) { selected=shallow;old=next; }
    }
    constexpr double cache_bytes=32.0*1024*1024;
    const double b_working=9.0*double(n)*double(k)/8.0;
    if (b_working>cache_bytes) {
        bool found=false;
        std::tuple<int64_t,int64_t,int64_t,int64_t> best;
        for (const Tile candidate : {Tile{144,64,48,32,2,4},Tile{160,64,32,32,2,3}}) {
            const Work next=work(m,n,candidate);
            if (next.padded>old.padded || next.b_panels>=old.b_panels ||
                div_up(m,candidate.m)*div_up(n,candidate.n)<39) continue;
            // Discount an LLC-sized part of every avoided B panel. This is
            // a conservative model margin, not a strict cache-miss bound.
            const double saved=double(old.b_panels-next.b_panels)*(b_working-cache_bytes);
            const double extra=double(std::max(int64_t(0),next.waves-old.waves))*39*2*double(k);
            // Preserve the existing promotion work-rate proxy. It is not
            // the hardware's advertised FP32 peak or a fitted timing rate.
            if (saved/3276e3<=extra/207.6672e6) continue;
            const auto key=std::make_tuple(next.b_panels,next.critical,next.waves,next.padded);
            if (!found || key<best) { found=true;best=key;selected=candidate; }
        }
    }

    return selected;
}
// Reopen only the old prepared branch when a real native tile removes
// padded work without increasing critical per-CU work. The work rates are
// the pre-existing provisional family proxy, not fitted shape latencies.
inline std::optional<Tile> choose_joint_family(int64_t m,int64_t n,int64_t k) {
    if (m<=16 || k<768 || n%128) return std::nullopt;
    const Tile base{32,64,16,32,3,6};
    const Work old=work(m,n,base);
    const double input=double(m+n)*k,output=2.0*m*n;
    const double prepared=3.0*input/3276e3+
        std::max(2.0*m*n*k/415.3344e6,(2.0*input+output)/3276e3);
    const auto native_cost=[&](int64_t padded) {
        return 5.0*input/32.0/3276e3+
            std::max(2.0*double(padded)*k/207.6672e6,(1.125*input+output)/3276e3);
    };
    if (native_cost(old.padded)<prepared || 9.0*double(n)*k/8.0<=32.0*1024*1024)
        return std::nullopt;
    std::optional<Tile> selected;
    std::tuple<int64_t,int64_t,int64_t> best;
    for(const Tile candidate:{Tile{144,64,48,32,2,4},Tile{160,64,32,32,2,3}}) {
        const Work current=work(m,n,candidate);
        if(current.padded>=old.padded || current.critical>old.critical ||
           current.b_panels>=old.b_panels ||
           div_up(m,candidate.m)*div_up(n,candidate.n)<39*candidate.resident ||
           native_cost(current.padded)>=prepared) continue;
        const auto key=std::make_tuple(current.padded,current.critical,current.b_panels);
        if(!selected || key<best) { selected=candidate;best=key; }
    }
    return selected;
}
// Frozen v172 independent-validation rule. Register count (128), stack
// size (zero), and residency (5) belong to this exact compiled template.
// BM80/WM16/WN64/stage2 uses 128 registers, 28 stack bytes, 6 CTAs/CU.
// The existing V2 rates and LLC discount are unchanged; no timing is read.
inline Tile choose_b_panel(int64_t m,int64_t n,int64_t k,Tile selected) {
    if(k<768 || n%128) return selected;
    constexpr double cache_bytes=32.0*1024*1024;
    const double b_working=9.0*double(n)*double(k)/8.0;
    if(b_working<=cache_bytes) return selected;
    const Work old=work(m,n,selected);
    // Preserve the cache/panel admission first. Inside its BM96 domain,
    // a second geometry comparison may choose BM80 without adding panel
    // reads, padded work, or critical per-CU work, and with fewer waves.
    for(const Tile candidate:{Tile{96,64,32,32,2,5},Tile{80,64,16,64,2,6}}) {
        const Work next=work(m,n,candidate);
        if(next.padded>old.padded || next.b_panels>=old.b_panels ||
           div_up(m,candidate.m)*div_up(n,candidate.n)<39) continue;
        const double saved=double(old.b_panels-next.b_panels)*(b_working-cache_bytes);
        const double extra=double(std::max(int64_t(0),next.waves-old.waves))*39*2*double(k);
        if(saved/3276e3>extra/207.6672e6) {
            if(candidate.m==96) {
                const Tile narrower{80,64,16,64,2,6};
                const Work narrow=work(m,n,narrower);
                // Independently frozen v207/v209 geometry rule: no times.
                if(narrow.b_panels<=next.b_panels && narrow.padded<=next.padded &&
                   narrow.critical<=next.critical && narrow.waves<next.waves)
                    return narrower;
            }
            return candidate;
        }
    }
    return selected;
}
} // namespace deep_gemm::dense_fused::native_admission
