#pragma once
#include <algorithm>
#include <cstdint>

namespace deep_gemm::segmented_cache {
// Distinct B panels requested by consecutive four-work-item windows. The
// admission below guarantees nt>4, so a window cannot revisit a panel after
// wrapping the N dimension. Count panel transitions instead of scanning N.
inline int64_t panel_requests(int64_t mt,int64_t nt,int group) {
    int64_t aligned=0,offset=0;
    for(int64_t first=0;first<mt;first+=group) {
        const int64_t actual=std::min(int64_t(group),mt-first);
        const int64_t limit=nt-(first+actual==mt);
        for(int residue=0;residue<4;++residue)
            if((offset+residue*actual)%4==0)
                aligned+=(limit+(4-residue)%4)/4;
        offset+=nt*actual;
    }
    return (mt*nt+3)/4+((mt+group-1)/group)*nt-1-aligned;
}

// Frozen v162/v166 rule: four CUs per CE and 512 KiB CE cache on the tested
// 39-CU device. This capacity model is distinct from its 32 MiB LLC. It is
// a scheduling proxy, not a guarantee that logical neighbours share a CE.
inline int m_group(int64_t m,int64_t n,int64_t k,int bm,int bn,int num_cus) {
    if(num_cus!=39 || m<=0 || n<=0 || k<=0 || bm<=0 || bn<=0) return 2;
    const int64_t mt=(m+bm-1)/bm,nt=(n+bn-1)/bn;
    constexpr int64_t ce_bytes=512*1024;
    // 9/8 accounts for FP8 values plus the current FP32 K32 scale stream.
    // Charge all padded A rows plus four B panels, as in the frozen model.
    if(mt*bm+4LL*bn>ce_bytes*8/(9*k) || nt<=4) return 2;
    if(9*n*k/8<=ce_bytes) return 2;
    return panel_requests(mt,nt,4)<panel_requests(mt,nt,2) ? 4 : 2;
}
// LLC stream admission, frozen before an independent public-API sweep.
// Candidate group sizes are the measured 4/8 schedule templates. Requiring
// all M tiles to fit one group eliminates a complete repeated B sweep.
// This working-set proxy does not guarantee cache placement or hit rate.
inline int llc_m_group(int64_t m,int64_t n,int64_t k,int bm,int bn,
                       int wm,int wn,int stages,int num_cus,int64_t llc_bytes,int old) {
    if(num_cus!=39 || llc_bytes!=32LL*1024*1024 || m<=0 || n<=0 || k<=0 ||
       bm!=32 || bn!=64 || wm!=16 || wn!=32 || stages!=3) return old;
    const int64_t mt=(m+bm-1)/bm,nt=(n+bn-1)/bn;
    if(mt<3 || mt>8 || nt<=4 || mt*nt<39*6) return old;
    const int group=mt<=4?4:8;
    if(group<=old || (mt+group-1)/group>=(mt+old-1)/old) return old;
    // B must exceed LLC. Charge the entire padded A plus four B panels
    // against LLC before expanding the M group; 9/8 includes FP32 scales.
    if(double(n)*double(k)*1.125<=double(llc_bytes) ||
       double(mt*bm+4LL*bn)*double(k)*1.125>double(llc_bytes)) return old;
    return group;
}
} // namespace deep_gemm::segmented_cache
