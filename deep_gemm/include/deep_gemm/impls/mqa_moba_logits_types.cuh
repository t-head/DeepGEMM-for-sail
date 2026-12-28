#pragma once

#include <hggc_runtime.h>
#include <stdint.h>

namespace deep_gemm::paged_mqa_moba_logits {

// The diagnostic workspace API retains the original mode IDs.
enum Indexer : int {
    BF16 = 0, FP8 = 1, FP8_K32 = 2, Single = 3, SingleFP32 = 4, Fused = 5, Pipeline = 6, Row = 23,
};

constexpr int CAP = 2048;

// One request occupies queries consecutive rows. No score grid is allocated.
struct FusedDecodeArgs {
    static constexpr int Words = 204;
    static constexpr int MaxCandidates = 4096;
    const void* input;
    const unsigned char* cache;
    const int* pages;
    int* positions;
    int* blocks;
    unsigned* packed;
    uint2* candidates;
    int64_t pitch, stride;
    int physical, queries, start, capacity;
    float z;
};

// Passed by value to avoid device allocations or host reads at launch.
struct DecodeBatch {
    static constexpr int Capacity = 32;
    static constexpr int Words = 512 + 8;  // pool() stores scales at word 512
    struct Row {
        int64_t offset;
        int batch, position;
    } rows[Capacity];
    int64_t table_stride;
    int* local;
    int base, merge;
};

// A wide decode tile feeds its 511 winners back into the next selector.
struct DecodeShard : DecodeBatch {
    unsigned* running;
};

// Device-resident request spans. Short batches expand into one span per
// query. Prefill uses one span per request and reuses the same K panel.
struct DynamicRequest {
    int offset, count, start, slot;
};

struct DynamicTile {
    const DynamicRequest* requests;
    int64_t stride;
    int first, base, rows;  // query offset (-1 for flat decode), block offset, tile size
};

// A page pilot can admit a wider interval than the final Top511.
// Keep the complete boundary bin. A negative count requests streamed replay.
struct RankedCandidates {
    static constexpr int Limit = 1024;
    // bin is the certified running floor, origin belongs to the new
    // shard. held < 0 switches to merging exact results after overflow.
    int bin, count, origin, held;
    unsigned ids[Limit];
};

// Long rows: parallel histograms of group maxima and parallel candidate
// collection. One bounded list per row; a full radix pass handles overflow.
struct Buffer {
    union {
        int hist[256];
        float threshold;
    };

    int bin, count;
    // A typical boundary fits in one or two MMA tiles. Place its IDs
    // next to the count read by the replay warp. Both arrays keep CAP.
    unsigned ids[CAP], values[CAP];
};

static_assert(sizeof(Buffer) <= 4608 * sizeof(int));

namespace fp8 {
constexpr int StripedWindow = 11;
constexpr int RowWindow = 13;

template <bool One> struct alignas(16) QPanel {
    unsigned data[8][32][4];
    float scales[8][16];
};

template <> struct alignas(16) QPanel<false> {
    unsigned data[8][32][4], small[8][32][4];
    float scales[8][16];
};

template <bool One> struct alignas(16) KPanel {
    uint2 data[8][32];
    uint8_t exp[8][16];
};

template <> struct alignas(16) KPanel<false> {
    uint2 data[8][32];
    uint2 lut[8][8][2];
    uint8_t exp[8][16];
};

static_assert(sizeof(QPanel<false>) == 8704 && sizeof(QPanel<true>) == 4608 && sizeof(KPanel<false>) == 3200 &&
              sizeof(KPanel<true>) == 2176);
} // namespace fp8

// All strides except pitch count elements.
struct PagedMqaMobaLogitsArguments {
    const void* q;
    const void* fused_kv_cache;
    const int* block_table;
    int* positions;
    int* indices;
    uint16_t* packed_q;
    void* packed_k;
    void* logits;
    float* peaks;
    void* scratch;
    int64_t pitch;
    int rows, start, width, tile;
    int q_stride, record_words, peak_words;
    int stage;
    Indexer indexer;
    bool windowed, retained, fuse;
};

} // namespace deep_gemm::paged_mqa_moba_logits
