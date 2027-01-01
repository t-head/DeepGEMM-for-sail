#pragma once

#include <cstdint>

#if defined(__HGGC__)
#include <hggc_runtime.h>
#include <cutlass/numeric_conversion.h>
#include <cute/numeric/numeric_types.hpp>
#include <cute/tensor.hpp>
#include <hggc_stdint.h>
#include <type_traits>
#include <cute/arch/copy_ppu.hpp>
#endif

// Shared AllGather epochs and CE readiness; independent of GEMM precision.

namespace deep_gemm::gemm_comm {
enum class Fp8GemmAGTransport { Peer, CopyEngine, RowPacket, TilePacket, ScaleStripes };
enum class Fp8GemmAGProducer { Ready, Peer, Packed };

// JIT emits a derived policy and passes the problem explicitly to device types.
struct Fp8GemmAGPolicy {
    static constexpr bool Enabled = false, Channelwise = false, Prequantized = false;
    static constexpr auto Transport = Fp8GemmAGTransport::Peer;
    static constexpr auto Producer = Fp8GemmAGProducer::Ready;
    static constexpr int CopyCTAs = 0, ChunkRows = 0, SplitK = 0, RowWarps = 0;
    static constexpr int ColumnExpand = 1, NumSms = 1;
    static constexpr int PacketPadding = 0, PacketRows = 0, ScalePanelRows = 0, ScaleStripes = 0;
    static constexpr bool LocalFirst = false, LocalWave = false, NativeMma = false;
    static constexpr bool PacketLateWait = false, ProducerWait = false, OrderedPhases = false;
    static constexpr bool StaticNativeShape = false, PrefetchAllB = false, WeightHint = false;
    static constexpr bool ColumnReuse = false;
};

template <int M_, int N_, int K_, int World_, int Rank_, int BM_, int BN_, int BK_, class Policy = Fp8GemmAGPolicy>
struct Fp8GemmAGProblem : Policy {
    static constexpr int M = M_, N = N_, K = K_, World = World_, Rank = Rank_;
    static constexpr int BM = BM_, BN = BN_, BK = BK_;
    static constexpr int Groups = Policy::Channelwise ? 1 : K / 128;
    static constexpr int ScaleRows = Policy::NativeMma || Policy::Transport == gemm_comm::Fp8GemmAGTransport::CopyEngine
                                         ? ((M + 31) / 32) * 32 : M;
    static constexpr bool InlineProducer = Policy::Producer != Fp8GemmAGProducer::Ready;
    static constexpr bool Dedicated = Policy::Producer == Fp8GemmAGProducer::Peer;
    static constexpr bool CopyEngine = Policy::Transport != Fp8GemmAGTransport::Peer;
    static constexpr bool Packed = Policy::Producer == Fp8GemmAGProducer::Packed || (Dedicated && !Policy::Channelwise);
    static constexpr bool BlockwisePrefetch = Dedicated && !Policy::Channelwise;
    static constexpr bool RowChunks = BlockwisePrefetch && Policy::ChunkRows > 0;
    static constexpr int WarpRows = Policy::RowWarps;
    static constexpr bool SourceFanout = !InlineProducer && Policy::Channelwise && Policy::CopyCTAs > 0 &&
                                         Policy::ChunkRows == 0 && (M / World) % 32 == 0;
    static constexpr bool LateWait = SourceFanout || WarpRows || Policy::PacketLateWait;
    static constexpr bool LocalBypass = SourceFanout;
    static constexpr int ChannelwisePacket = Policy::Channelwise ? Policy::PacketRows : 0;
    static constexpr int BlockwisePacket = Policy::Channelwise ? 0 : Policy::PacketRows;
    static constexpr bool RankTail = BlockwisePacket && (M / World) % BM != 0;
    static constexpr int PacketK =
        Policy::Transport == Fp8GemmAGTransport::RowPacket || Policy::Transport == Fp8GemmAGTransport::ScaleStripes ? K
                                                                                                                    : 0;
    static constexpr bool SingleMTile = Policy::Channelwise && PacketK && Policy::PacketLateWait && M <= BM;
    static constexpr bool ReuseLastChunk =
        ChannelwisePacket && Policy::ChunkRows && K >= 6144 && M >= 512 && (World < 8 || BK >= 128);
};

struct GemmAGNoReadiness {};

// Common ABI for the native-layout FP8 preparation kernel.
struct Fp8GemmAGStageParams {
    const int64_t *state;
    void *input;
    const float *scales;
    const void *bf16;
    int m, k, world, rank, groups;
    int64_t row_stride, group_stride;
};

struct AgEpochParams {
    const int64_t *state;
    int rank;
    int chunks = 0;
};
struct AgPeerWaitParams {
    const int64_t *state;
    int rank, world, chunks;
    bool binary_ready = false;
};

#if defined(__HGGC__)

struct GemmCommBlockSync {
    static __device__ __forceinline__ void sync() { __syncthreads(); }
};
// Wire epochs wrap at32 bits. Compare their distance so the sign bit does
// not turn a previous epoch into an apparently newer completion tag.
__device__ __forceinline__ bool ag_epoch_before(uint32_t value, uint32_t target) {
    return int32_t(value - target) < 0;
}

// One warp polls one cache line. Readiness is published after its CE payload.
template <int Backoff = 0> __device__ __forceinline__ void ag_wait(const int *flag, int epoch) {
    int value = 0;
    do {
        // Poll CE completion before the warp issues its LLC-backed AIU load.
        if (threadIdx.x % 32 == 0)
            asm volatile("ppu.ld.relaxed.sys.u32 %0,[%1];" : "=r"(value) : "l"(flag) : "memory");
        __syncwarp();
        value = __shfl_sync(0xffffffffu, value, 0);
        if constexpr (Backoff > 0)
            if (ag_epoch_before(uint32_t(value), uint32_t(epoch)))
                asm volatile("ppu.nanosleep.u32 %0;" ::"r"(Backoff));
    } while (ag_epoch_before(uint32_t(value), uint32_t(epoch)));
}

template <int World, int NumSms> __device__ void prepare_ag_epoch(AgEpochParams p) {
    const auto peers = reinterpret_cast<const int64_t *>(p.state[1]);
    auto epoch = reinterpret_cast<unsigned long long *>(p.state[2]);
    const int capacity = int(p.state[4]);
    int previous = threadIdx.x == 0 ? int(*epoch) : 0;
    previous = __shfl_sync(0xffffffffu, previous, 0);
    auto flags = reinterpret_cast<const int *>(peers[p.rank]);
    // Each receiver uses a compact array of CTA tags inside its reserved
    // NumSms cache-line region. The previous launch records its actual grid.
    const int readers = max(1, int(uint32_t(epoch[1])));
    const int lane = threadIdx.x % 32;
    for (int source = 0; source < World; ++source) {
        const int *base = flags + (World * capacity + 1 + source * NumSms) * 32;
        for (int first = 0; first < readers; first += 32) {
            unsigned pending;
            do {
                int value = previous;
                if (first + lane < readers)
                    asm volatile("ppu.ld.acquire.sys.u32 %0,[%1];" : "=r"(value)
                                 : "l"(base + first + lane) : "memory");
                pending = __ballot_sync(0xffffffffu, ag_epoch_before(uint32_t(value), uint32_t(previous)));
                if (pending)
                    asm volatile("ppu.nanosleep.u32 %0;" ::"r"(100));
            } while (pending);
        }
    }
    if (threadIdx.x == 0) {
        // The high word communicates the reserved reader stride to math.
        epoch[1] = (uint64_t(NumSms) << 32) | 1ULL;
        *epoch += 1;
    }
    __syncwarp();
    // The epoch is a GPU buffer consumed by independent copy-engine streams.
    __threadfence_system();
}

// Native GEMM consumes the full activation after incoming CE payloads arrive.
__device__ __forceinline__ void wait_ag_peer(AgPeerWaitParams p) {
    const auto peers = reinterpret_cast<const int64_t *>(p.state[1]);
    const auto flags = reinterpret_cast<const int *>(peers[p.rank]);
    const int lane = int(threadIdx.x);
    const int capacity = int(p.state[4]), chunks = p.chunks;
    const auto epoch = p.binary_ready ? uint32_t(1) :
        uint32_t(*reinterpret_cast<const uint64_t *>(p.state[2]));
    for (int peer_step = 1; peer_step < p.world; ++peer_step) {
        const int peer = (p.rank + peer_step) % p.world;
        const int *base = flags + peer * capacity * 32;
        // The number of active streams varies with the shard size.
        for (int first = 0; first < chunks; first += 32) {
            unsigned pending;
            do {
                uint32_t value = epoch;
                if (first + lane < chunks) {
                    asm volatile("ppu.ld.acquire.sys.u32 %0,[%1];" : "=r"(value)
                                 : "l"(base + (first + lane) * 32) : "memory");
                }
                pending = __ballot_sync(0xffffffffu, int32_t(value - epoch) < 0);
                if (pending)
                    asm volatile("ppu.nanosleep.u32 %0;" :: "r"(100));
            } while (pending);
        }
    }
    asm volatile("fence.acquire.sys;" ::: "memory");
}

template <int World, int Sms, bool ChannelwisePacket = false, bool BinaryReady = false>
__device__ __forceinline__ void advance_peer_epoch(AgEpochParams p) {
    static_assert(Sms > 0);
    const auto peers = reinterpret_cast<const int64_t *>(p.state[1]);
    auto epoch = reinterpret_cast<unsigned long long *>(p.state[2]);
    const int lane = threadIdx.x;
    const uint32_t previous = __shfl_sync(0xffffffffu, lane == 0 ? uint32_t(*epoch) : 0, 0);
    const int base = World * int(p.state[4]) + 1;
    const uint32_t granted = previous + uint32_t(BinaryReady);
    if constexpr (BinaryReady) {
        // Clear only the incoming chunks used by this call, before granting
        // writers permission to reuse them. No reader of the old call remains
        // on this stream, and the peer grant below orders every new writer.
        const int capacity = int(p.state[4]);
        const int chunks = p.chunks > 0 ? min(p.chunks, capacity) : capacity;
        auto flags = reinterpret_cast<int *>(peers[p.rank]);
        for (int slot = lane; slot < World * chunks; slot += 32) {
            auto flag = flags + (slot / chunks * capacity + slot % chunks) * 32;
            asm volatile("ppu.st.release.sys.u32 [%0],%1;" :: "l"(flag), "r"(0) : "memory");
        }
        __syncwarp();
        __threadfence_system();
    }

    // Calls on this stream only reach prepare after the prior GEMMs and
    // outgoing CEs complete. Publish that reader grant before waiting for
    // the corresponding grant from the other rank.
    const bool peer_lane = lane < World && lane != p.rank;
    if (ChannelwisePacket ? (peer_lane && (previous || BinaryReady)) : (lane < World)) {
        auto retired = reinterpret_cast<int *>(peers[lane]) + (base + p.rank * Sms) * 32;
        asm volatile("ppu.st.release.sys.u32 [%0],%1;" :: "l"(retired), "r"(granted) : "memory");
    }
    __syncwarp();
    if constexpr (ChannelwisePacket) {
        // The caller already joined the last GEMM and its CE streams. Only
        // these reader grants need to be drained before waiting for peers.
        __ppu_wait_remote_vstcnt(0);
        __ppu_wait_vstcnt(0);
    } else {
        __threadfence_system();
    }

    unsigned pending;
    do {
        uint32_t value = granted;
        const bool poll = ChannelwisePacket ? (peer_lane && (previous || BinaryReady)) : (World == 2 ? lane == 0 : peer_lane);
        if (poll) {
            const int peer = !ChannelwisePacket && World == 2 ? p.rank ^ 1 : lane;
            auto retired = reinterpret_cast<const int *>(peers[p.rank]) + (base + peer * Sms) * 32;
            asm volatile("ppu.ld.acquire.sys.u32 %0,[%1];" : "=r"(value) : "l"(retired) : "memory");
        }
        const bool stale = ag_epoch_before(value, granted);
        pending = __ballot_sync(0xffffffffu, stale);
        if (pending)
            asm volatile("ppu.nanosleep.u32 %0;" :: "r"(100));
    } while (pending);

    if (lane == 0) {
        if constexpr (World != 2)
            epoch[1] = (uint64_t(Sms) << 32) | 1ULL;
        if constexpr (ChannelwisePacket)
            *epoch = uint64_t(previous) + 1;
        else
            *epoch += 1;
    }
    __syncwarp();
    // CE and GEMM are ordered after the packet kernel exits.
    if constexpr (ChannelwisePacket)
        __ppu_wait_vstcnt(0);
    else
        __threadfence_system();
}

template <int World, int NumSms> __device__ void finish_ag_epoch(AgEpochParams p) {
    const auto peers = reinterpret_cast<const int64_t *>(p.state[1]);
    const int capacity = int(p.state[4]);
    const int epoch = int(*reinterpret_cast<const unsigned long long *>(p.state[2]));
    if (threadIdx.x < World) {
        auto flag = reinterpret_cast<int *>(peers[threadIdx.x]) + (World * capacity + 1 + p.rank * NumSms) * 32;
        asm volatile("ppu.st.release.sys.u32 [%0],%1;" ::"l"(flag), "r"(epoch) : "memory");
    }
    __syncwarp();
    __threadfence_system();
}
#endif
} // namespace deep_gemm::gemm_comm

#if defined(__HGGC__)

namespace deep_gemm::fp8_ag {

__device__ inline unsigned warp_max(unsigned value) {
    for (int offset = 16; offset; offset >>= 1)
        value = max(value, __shfl_xor_sync(0xffffffffu, value, offset));
    return value;
}

// Finite BF16 magnitudes have the same ordering as their unsigned bits.
// Keep both halfword maxima packed through the lane's scan.
__device__ inline unsigned update_absmax_pair(unsigned peak, uint2 values) {
    constexpr unsigned Magnitude = 0x7fff7fffu;
    return __vmaxu2(peak, __vmaxu2(values.x & Magnitude, values.y & Magnitude));
}

__device__ inline unsigned reduce_absmax_pair(unsigned peak) {
    return max(peak & 0xffffu, peak >> 16);
}

__device__ inline unsigned absmax(uint2 values) {
    return reduce_absmax_pair(update_absmax_pair(0, values));
}

__device__ inline uint32_t quantize_four(uint2 bits, float multiplier) {
    cutlass::Array<float, 4> values;
    values[0] = __uint_as_float(bits.x << 16) * multiplier;
    values[1] = __uint_as_float(bits.x & 0xffff0000u) * multiplier;
    values[2] = __uint_as_float(bits.y << 16) * multiplier;
    values[3] = __uint_as_float(bits.y & 0xffff0000u) * multiplier;
    using Convert = cutlass::NumericArrayConverter<cutlass::float_e4m3_t, float, 4>;
    const auto packed = Convert::convert(values);
    static_assert(sizeof(packed) == sizeof(uint32_t));
    uint32_t result;
    __builtin_memcpy(&result, &packed, sizeof(result));
    return result;
}

struct QuantizedGroup {
    uint4 bits;
    float scale;
};

// Eight adjacent lanes process one 128-value block.
__device__ inline QuantizedGroup quantize_group_128(const uint16_t *input, int group_lane) {
    const auto *values = reinterpret_cast<const uint4 *>(input + group_lane * 16);
    const uint4 v0 = values[0], v1 = values[1];
    const auto a = make_uint2(v0.x, v0.y), b = make_uint2(v0.z, v0.w);
    const auto c = make_uint2(v1.x, v1.y), d = make_uint2(v1.z, v1.w);
    const unsigned lo = update_absmax_pair(update_absmax_pair(0, a), b);
    const unsigned hi = update_absmax_pair(update_absmax_pair(0, c), d);
    unsigned peak = reduce_absmax_pair(__vmaxu2(lo, hi));
#pragma unroll
    for (int hop = 4; hop > 0; hop /= 2)
        peak = max(peak, __shfl_xor_sync(0xffffffffu, peak, hop, 8));
    const float amax = fmaxf(__uint_as_float(peak << 16), 1e-10f);
    const float multiplier = __fdividef(448.0f, amax);
    return {make_uint4(quantize_four(a, multiplier), quantize_four(b, multiplier), quantize_four(c, multiplier),
                       quantize_four(d, multiplier)),
            amax * (1.0f / 448.0f)};
}

// Both sources supply one 128-value group per eight lanes. Keep the same
// publication layout for FP8 inputs without rounding their scales or codes.
template <bool Prequantized, int K>
__device__ inline QuantizedGroup load_blockwise_group(const void *input, const float *scales,
                                                      int row, int group, int lane,
                                                      int64_t row_stride = K / 128, int64_t group_stride = 1) {
    const int64_t offset = int64_t(row) * K + group * 128;
    if constexpr (Prequantized)
        return {static_cast<const uint4 *>(input)[offset / 16 + lane],
                scales[row * row_stride + group * group_stride]};
    else
        return quantize_group_128(static_cast<const uint16_t *>(input) + offset, lane);
}

template <int K, int Warps, bool Pair = false, bool FourWarps = false, class Store>
__device__ float quantize_channelwise_row(const uint16_t *input, unsigned *maxima, Store store) {
    constexpr int Pack = 512, Packs = (K / Pack + Warps - 1) / Warps;
    const int warp = threadIdx.x / 32 % Warps, lane = threadIdx.x % 32;
    unsigned maximum = 0;
    uint2 values[Packs][4];
#pragma unroll
    for (int i = 0; i < Packs; ++i) {
        const int pack = warp + i * Warps;
        if (pack >= K / Pack)
            continue;
        const auto *source = input + pack * Pack + lane * 4;
#pragma unroll
        for (int word = 0; word < 4; ++word) {
            const auto bits = *reinterpret_cast<const uint2 *>(source + word * 128);
            values[i][word] = bits;
            maximum = update_absmax_pair(maximum, bits);
        }
    }
    maximum = warp_max(reduce_absmax_pair(maximum));
    if (lane == 0)
        maxima[warp] = maximum;
    if constexpr (Pair) {
        static_assert(Warps == 2);
        const unsigned barrier = 1 + threadIdx.x / 64;
        __ppu_barrier_sync(barrier, 64, 0);
        maximum = max(maxima[0], maxima[1]);
        __ppu_barrier_sync(barrier, 64, 0);
    } else if constexpr (FourWarps) {
        static_assert(Warps == 4);
        __syncthreads();
        maximum = max(max(maxima[0], maxima[1]), max(maxima[2], maxima[3]));
        __syncthreads();
    } else {
        __syncthreads();
        if (warp == 0) {
            maximum = warp_max(lane < Warps ? maxima[lane] : 0u);
            if (lane == 0)
                maxima[0] = maximum;
        }
        __syncthreads();
        maximum = maxima[0];
        __syncthreads();
    }
    const float scale = __uint_as_float(maximum << 16) * (1.0f / 448.0f);
    const float multiplier = maximum == 0 ? 0.0f : __fdividef(1.0f, scale);
#pragma unroll
    for (int i = 0; i < Packs; ++i) {
        const int pack = warp + i * Warps;
        if (pack >= K / Pack)
            continue;
        // The bulk x4 store writes four consecutive warp-wide word planes.
        store(pack * Pack,
              make_uint4(quantize_four(values[i][0], multiplier), quantize_four(values[i][1], multiplier),
                         quantize_four(values[i][2], multiplier), quantize_four(values[i][3], multiplier)));
    }
    return scale;
}

template <int K, class Load, class Store> __device__ float quantize_warp_row_with_load(Load load, Store store) {
    uint2 values[K / 128];
    unsigned peak = 0;
#pragma unroll
    for (int i = 0; i < K / 128; ++i) {
        values[i] = load(i);
        peak = update_absmax_pair(peak, values[i]);
    }
    const float scale = __uint_as_float(warp_max(reduce_absmax_pair(peak)) << 16) * (1.0f / 448.0f);
    const float multiplier = scale == 0.0f ? 0.0f : __fdividef(1.0f, scale);
#pragma unroll
    for (int i = 0; i < K / 128; i += 4)
        store(i * 128, make_uint4(quantize_four(values[i], multiplier), quantize_four(values[i + 1], multiplier),
                                  quantize_four(values[i + 2], multiplier), quantize_four(values[i + 3], multiplier)));
    return scale;
}

template <int K, class Store> __device__ float quantize_warp_row(const uint16_t *row, Store store) {
    const int lane = threadIdx.x % 32;
    return quantize_warp_row_with_load<K>(
        [&](int i) { return *reinterpret_cast<const uint2 *>(row + i * 128 + lane * 4); }, store);
}

// A trailer contains whole panels of consecutive rows for one or more
// K groups. Activation rows keep their regular stride across rank boundaries.
template <int K, int Padding, int PanelRows = 0> struct PacketScaleStripes {
    static constexpr int DefaultRows = Padding < 128 ? Padding / sizeof(float) : 32;
    static constexpr int Rows = PanelRows ? PanelRows : DefaultRows;
    static constexpr int GroupsPerTrailer = Padding / (Rows * sizeof(float));
    static constexpr int Stride = (K + Padding) / sizeof(float);
    static_assert(Rows >= 4 && DefaultRows % Rows == 0);
    static_assert(GroupsPerTrailer > 0 && K / 128 <= Rows * GroupsPerTrailer);

    __device__ static int offset(int row, int group) {
        const int trailer = row / Rows * Rows + group / GroupsPerTrailer;
        const int element = group % GroupsPerTrailer * Rows + row % Rows;
        return trailer * Stride + element;
    }
};

template <int Partitions, bool Local, class TiledMma, class Accumulators, class TileShape, class Result>
CUTLASS_DEVICE void finish_packet_split(const int64_t *state, int partition, int tile_m, int tile_n, int m, int n,
                                        TiledMma mma, Accumulators const &accum, TileShape shape, Result *output) {
    const auto coords = mma.get_thread_slice(threadIdx.x).partition_C(cute::make_identity_tensor(shape));
    CUTE_STATIC_ASSERT_V(cute::size(coords) == cute::size(accum));
    const int first_m = tile_m * cute::size<0>(shape), first_n = tile_n * cute::size<1>(shape);
    const int64_t extent = int64_t(m) * n;
    const int64_t base = int64_t(first_m) * n + first_n;
    auto *partials = reinterpret_cast<float *>(state[8]);
    auto *arrivals = reinterpret_cast<unsigned long long *>(state[9]);
    CUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < cute::size(coords); ++index) {
        const auto [row, col] = coords(index);
        if (row < m - first_m && col < n - first_n)
            partials[partition * extent + base + row * n + col] = accum(index);
    }

    // Every lane publishes its FP32 partial before its CTA increments the tile counter.
    __ppu_wait_vstcnt(0);
    if constexpr (Local) {
        // The fused workspace's partials and counters are local to this device.
        asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
    } else {
        asm volatile("fence.acq_rel.sys;" ::: "memory");
    }
    __syncthreads();
    __shared__ int last_partition;
    if (threadIdx.x == 0) {
        const int columns = (n + cute::size<1>(shape) - 1) / cute::size<1>(shape);
        const auto completed = atomicAdd(arrivals + tile_m * columns + tile_n, 1ULL) + 1ULL;
        // Calls that reuse these counters are ordered on one stream.
        last_partition = completed % Partitions == 0;
    }
    __syncthreads();
    if (last_partition) {
        if constexpr (Local) {
            asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
        } else {
            asm volatile("fence.acquire.sys;" ::: "memory");
        }
        CUTLASS_PRAGMA_UNROLL
        for (int index = 0; index < cute::size(coords); ++index) {
            const auto [row, col] = coords(index);
            if (row < m - first_m && col < n - first_n) {
                const auto offset = base + row * n + col;
                float sum = 0.0f;
                CUTLASS_PRAGMA_UNROLL
                for (int slice = 0; slice < Partitions; ++slice)
                    sum += partials[slice * extent + offset];
                output[offset] = Result(sum);
            }
        }
    }
    __syncthreads();
}

__device__ inline uint64_t warp_uniform_u64(uint64_t value) {
    return uint64_t(__ppu_read_firstlane(uint32_t(value))) |
           (uint64_t(__ppu_read_firstlane(uint32_t(value >> 32))) << 32);
}

// Scalar release/acquire tags occupy distinct words in one cache line.
// Pointers and immutable shape fields. Each plan owns its counters and buffers;
// no state is shared across different launch geometries or retained Graphs.
enum Index {
    Peers,
    Flags,
    Tickets,
    Counts,
    PhaseBytes,
    ScaleOffset,
    LocalScaleRowStride,
    LocalScaleGroupStride,
    Words
};
__device__ inline void drain() {
    __ppu_wait_remote_vstcnt(0);
    __ppu_wait_vstcnt(0);
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}
__device__ inline int acquire_epoch(const volatile int *p) {
    int value;
    asm volatile("ppu.ld.acquire.sys.u32 %0,[%1];" : "=r"(value) : "l"(p) : "memory");
    return value;
}
__device__ inline void release_epoch(volatile int *p, int epoch) {
    asm volatile("ppu.st.release.sys.u32 [%0],%1;" ::"l"(p), "r"(epoch) : "memory");
}
template <class AG, int M, int K, int World, int Rank, int Groups> struct Context {
    static constexpr int LM = M / World;
    static constexpr int ChunkRows = AG::ChunkRows ? AG::ChunkRows : LM;
    static constexpr int Chunks = (LM + ChunkRows - 1) / ChunkRows;
    static constexpr int ReadyCount = World * Chunks;
    const int64_t *state;
    const int source_rank;
    uint64_t iteration;
    uint32_t epoch;
    mutable unsigned ready_sources = 0;
    __device__ explicit Context(void *workspace, char *scratch)
        : state(static_cast<const int64_t *>(workspace)),
          source_rank(Rank < 0 ? int(state[LocalScaleGroupStride]) : Rank) {
        auto tmp = reinterpret_cast<volatile uint64_t *>(scratch);
        if (threadIdx.x == 0) {
            auto ticket = reinterpret_cast<uint64_t *>(state[Tickets]) + blockIdx.x;
            const uint64_t value = *ticket + 1;
            *ticket = value;
            *tmp = value;
        }
        __syncthreads();
        iteration = warp_uniform_u64(*tmp);
        epoch = uint32_t(iteration);
        if constexpr (AG::InlineProducer && !AG::OrderedPhases) {
            // This workspace is used on one ordered stream. The next invocation
            // starts after all local readers of the previous phase have retired.
            if (iteration > 1 && blockIdx.x == 0 && threadIdx.x < 32) {
                if (threadIdx.x < World)
                    release_epoch(flags(threadIdx.x) + (ReadyCount + source_rank), epoch - 1u);
                __syncwarp();
                drain();
            }
        }
        if constexpr (!AG::SourceFanout) {
            __syncthreads();
        }
        if constexpr (!AG::InlineProducer) {
            wait_previous_phase();
        }
    }

    __device__ void wait_previous_phase() const {
        constexpr uint32_t Phases = 2;
        if (iteration > Phases && threadIdx.x < 32) {
            const uint32_t retired = epoch - Phases;
            unsigned pending;
            do {
                uint32_t value = retired;
                if (threadIdx.x < World)
                    value = acquire_epoch(flags(source_rank) + (ReadyCount + threadIdx.x));
                pending = __ballot_sync(0xffffffffu, int32_t(value - retired) < 0);
                if (pending)
                    asm volatile("ppu.nanosleep.u32 %0;" ::"r"(100));
            } while (pending);
        }
        if constexpr (AG::SourceFanout) {
            if (threadIdx.x < 32)
                asm volatile("fence.acquire.sys;" ::: "memory");
            __syncthreads();
        } else {
            __syncthreads();
            asm volatile("fence.acquire.sys;" ::: "memory");
        }
    }
    __device__ volatile int *flags(int peer) const {
        return reinterpret_cast<volatile int *>(reinterpret_cast<const int64_t *>(state[Flags])[peer]);
    }
    __device__ char *phase(int peer) const {
        return reinterpret_cast<char *>(reinterpret_cast<const int64_t *>(state[Peers])[peer]) +
               int64_t((epoch - 1u) & 1u) * state[PhaseBytes];
    }
    // These are consumer bases, independent of the lane's tile element.
    // Do not broadcast phase(peer): producer peers can vary across lanes.
    __device__ const uint8_t *data() const {
        auto address = reinterpret_cast<uint64_t>(phase(source_rank));
        if constexpr (AG::NativeMma)
            address = warp_uniform_u64(address);
        return reinterpret_cast<const uint8_t *>(address);
    }
    __device__ const float *scales() const {
        auto address = reinterpret_cast<uint64_t>(phase(source_rank) + state[ScaleOffset]);
        if constexpr (AG::NativeMma)
            address = warp_uniform_u64(address);
        return reinterpret_cast<const float *>(address);
    }
    __device__ void stage(const void *input, const float *sf) const {
        const int count = AG::CopyCTAs ? min(int(gridDim.x), AG::CopyCTAs) : int(gridDim.x);
        const int copy_cta = int(blockIdx.x) - (int(gridDim.x) - count);
        if (copy_cta < 0) {
            return;
        }
        const int lane = threadIdx.x % 32, warp = copy_cta * (blockDim.x / 32) + threadIdx.x / 32;
        const int stride = count * (blockDim.x / 32);
        // Load each local pack once and reuse it across destinations.
        // The existing two-phase publication and reader retirement remain unchanged.
        if constexpr (AG::SourceFanout) {
            const auto src = static_cast<const uint32_t *>(input);
            for (int pack = warp; pack < LM * K / 512; pack += stride) {
                const uint4 value = __ppu_global_load_bulk_volatile_b32x4(src + pack * 128);
#pragma unroll
                for (int step = 0; step < World; ++step) {
                    const int peer = (Rank + step) % World;
                    auto dst = reinterpret_cast<uint32_t *>(phase(peer)) + int64_t(Rank) * LM * K / 4 + pack * 128;
                    if (peer == Rank)
                        __ppu_global_store_bulk_volatile_b32x4(dst, value);
                    else
                        __ppu_remote_store_bulk_volatile_b32x4(dst, value);
                }
            }
            static_assert(LM % 32 == 0);
            if constexpr (AG::Channelwise) {
                for (int pack = warp; pack < LM / 32; pack += stride) {
                    const int row = pack * 32 + lane;
                    const float value = sf[int64_t(row) * state[LocalScaleRowStride]];
#pragma unroll
                    for (int step = 0; step < World; ++step) {
                        const int peer = (Rank + step) % World;
                        auto dst = reinterpret_cast<float *>(phase(peer) + state[ScaleOffset]) + Rank * LM + pack * 32;
                        if (peer == Rank)
                            dst[lane] = value;
                        else
                            __ppu_remote_store_bulk_b32(dst, __float_as_uint(value));
                    }
                }
            } else {
                for (int pack = warp; pack < LM * Groups / 32; pack += stride) {
                    const int row_pack = pack % (LM / 32);
                    const int group = pack / (LM / 32);
                    const int row = row_pack * 32 + lane;
                    const float value =
                        sf[int64_t(row) * state[LocalScaleRowStride] + int64_t(group) * state[LocalScaleGroupStride]];
#pragma unroll
                    for (int step = 0; step < World; ++step) {
                        const int peer = (Rank + step) % World;
                        auto dst = reinterpret_cast<float *>(phase(peer) + state[ScaleOffset]) + group * M + Rank * LM +
                                   row_pack * 32;
                        if (peer == Rank)
                            dst[lane] = value;
                        else
                            __ppu_remote_store_bulk_b32(dst, __float_as_uint(value));
                    }
                }
            }
            drain();
            __syncthreads();
            if (threadIdx.x < 32) {
                int last = 0;
                if (threadIdx.x == 0)
                    last = atomicAdd(reinterpret_cast<unsigned long long *>(state[Counts]), 1ULL) + 1ULL ==
                           iteration * count;
                last = __shfl_sync(0xffffffffu, last, 0);
                if (last) {
                    if (threadIdx.x < World)
                        release_epoch(flags(threadIdx.x) + Rank, epoch);
                    __syncwarp();
                    drain();
                }
            }
            __syncthreads();
            return;
        }

        if constexpr (AG::ChunkRows == 0) {
            // A whole-source broadcast needs only one payload drain, one completion
            // counter and one ready publication. Tiny M has no independent row work
            // that could justify serializing a drain/publication after each peer.
            auto src = static_cast<const uint32_t *>(input);
            for (int step = 0; step < World; ++step) {
                const int peer = (Rank + step) % World;
                auto dst = reinterpret_cast<uint32_t *>(phase(peer)) + Rank * LM * K / 4;
                for (int chunk = warp; chunk < LM * K / 512; chunk += stride) {
                    const int i = chunk * 128 + lane;
                    uint4 v = __ppu_global_ldca_bulk_b32x4(src + chunk * 128);
                    if (peer == Rank)
                        __ppu_global_stwt_bulk_b32x4(dst + chunk * 128, v);
                    else
                        __ppu_remote_store_bulk_b32x4(dst + chunk * 128, v);
                }
                // Prequantized K128/K256 shards need not fill a 512-byte
                // packet. Keep the bulk loop and copy its remaining words.
                constexpr int BulkWords = LM * K / 512 * 128;
                if constexpr (LM * K % 512 != 0)
                    for (int word = copy_cta * blockDim.x + threadIdx.x; word < LM * K / 4 - BulkWords;
                         word += count * blockDim.x)
                        dst[BulkWords + word] = src[BulkWords + word];
                auto ds = reinterpret_cast<float *>(phase(peer) + state[ScaleOffset]);
                if constexpr (LM % 32 == 0) {
                    for (int chunk = warp; chunk < LM * Groups / 32; chunk += stride) {
                        const int i = chunk * 32 + lane, row = i % LM, g = i / LM;
                        const float v =
                            sf[int64_t(row) * state[LocalScaleRowStride] + int64_t(g) * state[LocalScaleGroupStride]];
                        auto target = ds + g * M + Rank * LM + (chunk * 32) % LM;
                        if (peer == Rank)
                            target[lane] = v;
                        else
                            __ppu_remote_store_bulk_b32(target, __float_as_uint(v));
                    }
                } else {
                    for (int i = copy_cta * blockDim.x + threadIdx.x; i < LM * Groups; i += count * blockDim.x) {
                        const int row = i % LM, g = i / LM;
                        ds[g * M + Rank * LM + row] =
                            sf[int64_t(row) * state[LocalScaleRowStride] + int64_t(g) * state[LocalScaleGroupStride]];
                    }
                }
            }
            drain();
            __syncthreads();
            if (threadIdx.x < 32) {
                int last = 0;
                if (threadIdx.x == 0)
                    last =
                        count == 1 || atomicAdd(reinterpret_cast<unsigned long long *>(state[Counts]), 1ULL) + 1ULL ==
                                          iteration * count;
                last = __shfl_sync(0xffffffffu, last, 0);
                if (last) {
                    if (threadIdx.x < World)
                        release_epoch(flags(threadIdx.x) + Rank, epoch);
                    __syncwarp();
                    drain();
                }
            }
            __syncthreads();
            return;
        }
        for (int step = 0; step < World; ++step) {
            const int peer = (Rank - step + World) % World;
            for (int tile = 0; tile < Chunks; ++tile) {
                const int row0 = tile * ChunkRows, rows = min(ChunkRows, LM - row0), words = rows * K / 4;
                auto src = static_cast<const uint32_t *>(input) + row0 * K / 4;
                auto dst = reinterpret_cast<uint32_t *>(phase(peer)) + (Rank * LM + row0) * K / 4;
                for (int chunk = warp; chunk < words / 128; chunk += stride) {
                    const int i = chunk * 128 + lane;
                    uint4 v = __ppu_global_ldca_bulk_b32x4(src + chunk * 128);
                    if (peer == Rank)
                        __ppu_global_stwt_bulk_b32x4(dst + chunk * 128, v);
                    else
                        __ppu_remote_store_bulk_b32x4(dst + chunk * 128, v);
                }
                const int bulk_words = words / 128 * 128;
                if constexpr (K % 512 != 0)
                    for (int word = copy_cta * blockDim.x + threadIdx.x; word < words - bulk_words;
                         word += count * blockDim.x)
                        dst[bulk_words + word] = src[bulk_words + word];
                auto ds = reinterpret_cast<float *>(phase(peer) + state[ScaleOffset]);
                if (rows % 32 == 0 && row0 % 32 == 0) {
                    for (int chunk = warp; chunk < rows * Groups / 32; chunk += stride) {
                        const int i = chunk * 32 + lane, row = row0 + i % rows, g = i / rows;
                        const float v =
                            sf[int64_t(row) * state[LocalScaleRowStride] + int64_t(g) * state[LocalScaleGroupStride]];
                        auto target = ds + g * M + Rank * LM + row0 + (chunk * 32) % rows;
                        if (peer == Rank)
                            target[lane] = v;
                        else
                            __ppu_remote_store_bulk_b32(target, __float_as_uint(v));
                    }
                } else {
                    for (int i = copy_cta * blockDim.x + threadIdx.x; i < rows * Groups; i += count * blockDim.x) {
                        const int row = row0 + i % rows, g = i / rows;
                        ds[g * M + Rank * LM + row] =
                            sf[int64_t(row) * state[LocalScaleRowStride] + int64_t(g) * state[LocalScaleGroupStride]];
                    }
                }
                drain();
                __syncthreads();
                if (threadIdx.x < 32) {
                    int last = 0;
                    if (threadIdx.x == 0)
                        last = count == 1 ||
                               atomicAdd(reinterpret_cast<unsigned long long *>(state[Counts]) + peer * Chunks + tile,
                                         1ULL) +
                                       1ULL ==
                                   iteration * count;
                    last = __shfl_sync(0xffffffffu, last, 0);
                    if (last) {
                        if (threadIdx.x == 0)
                            release_epoch(flags(peer) + (Rank * Chunks + tile), epoch);
                        __syncwarp();
                        drain();
                    }
                }
                __syncthreads();
            }
        }
    }
    // Only warp zero accesses this register cache. Each source publishes once
    // per kernel epoch; the CTA barrier in wait_rows imports that dependency.
    __device__ void wait_producer(int row0, int rows) const {
        // The kernel redirects a complete local tile to the caller's input.
        // Remote payload consumers retain their original publication checks.
        if constexpr (LM % AG::BM == 0)
            if (state[LocalScaleRowStride] == 1 && row0 >= Rank * LM && row0 + rows <= (Rank + 1) * LM)
                return;

        const unsigned needed = ((1u << min(World, (row0 + rows + LM - 1) / LM)) - 1u) & ~((1u << (row0 / LM)) - 1u);
        if ((ready_sources & needed) != needed) {
            do {
                const bool ready =
                    threadIdx.x < World && int32_t(uint32_t(acquire_epoch(flags(Rank) + threadIdx.x)) - epoch) >= 0;
                ready_sources = __ppu_read_firstlane(ready_sources | __ballot_sync(0xffffffffu, ready));
                if ((ready_sources & needed) != needed)
                    asm volatile("ppu.nanosleep.u32 %0;" ::"r"(100));
            } while ((ready_sources & needed) != needed);
            asm volatile("fence.acquire.sys;" ::: "memory");
        }
    }
    __device__ void wait_all_inputs() const {}
    // Called by the first physical warp when each rank publishes one source.
    __device__ void wait_sources(int row0, int rows) const {
        unsigned pending;
        do {
            uint32_t value = epoch;
            const int peer = threadIdx.x;
            if (peer < World && row0 < (peer + 1) * LM && row0 + rows > peer * LM)
                value = acquire_epoch(flags(source_rank) + peer);
            pending = __ballot_sync(0xffffffffu, int32_t(value - epoch) < 0);
            if (pending)
                asm volatile("ppu.nanosleep.u32 %0;" ::"r"(100));
        } while (pending);
    }
    __device__ void wait_rows(int row0, int rows) const {

        if constexpr (AG::SourceFanout) {
            if (threadIdx.x < 32)
                wait_producer(row0, rows);
            __syncthreads();
            return;
        }

        if constexpr (Chunks == 1) {
            if (threadIdx.x < 32)
                wait_sources(row0, rows);
        } else {
            if (threadIdx.x == 0)
                for (int peer = 0; peer < World; ++peer) {
                    const int begin = max(0, row0 - peer * LM), end = min(LM, row0 + rows - peer * LM);
                    if (begin < end)
                        for (int tile = begin / ChunkRows; tile < (end + ChunkRows - 1) / ChunkRows; ++tile)
                            while (int32_t(uint32_t(acquire_epoch(flags(source_rank) + (peer * Chunks + tile))) -
                                           epoch) < 0)
                                __nanosleep(100);
                }
        }
        if constexpr (AG::SourceFanout) {
            if (threadIdx.x < 32)
                asm volatile("fence.acquire.sys;" ::: "memory");
            __syncthreads();
        } else {
            __syncthreads();
            asm volatile("fence.acquire.sys;" ::: "memory");
        }
    }
    __device__ void finish() const {
        drain();
        __syncthreads();
        if (threadIdx.x < 32) {
            int last = 0;
            if (threadIdx.x == 0)
                last = atomicAdd(reinterpret_cast<unsigned long long *>(state[Counts]) + ReadyCount, 1ULL) + 1ULL ==
                       iteration * gridDim.x;
            last = __shfl_sync(0xffffffffu, last, 0);
            if (last) {
                if (threadIdx.x < World)
                    release_epoch(flags(threadIdx.x) + (ReadyCount + Rank), epoch);
                __syncwarp();
                drain();
            }
        }
    }
};

template <int LocalTiles, int Sources, int Columns, class Scheduler>
__device__ void map_local_ce_wave(Scheduler &scheduler, int work, uint32_t &row, uint32_t &col) {
    constexpr int LocalWork = LocalTiles * Columns;
    constexpr int RemoteTiles = LocalTiles * (Sources - 1);
    if (work < LocalWork) {
        scheduler.get_swizzled_block_idx(LocalTiles, work, row, col);
    } else {
        scheduler.get_swizzled_block_idx(RemoteTiles, work - LocalWork, row, col);
        row += LocalTiles;
    }
}

template <int LocalTiles, int Sources, int Columns, class Scheduler>
__device__ bool fetch_local_ce_wave(Scheduler &scheduler, uint32_t &row, uint32_t &col) {
    const int work = (scheduler.current_iter++) * gridDim.x + blockIdx.x;
    if (work >= LocalTiles * Sources * Columns)
        return false;
    map_local_ce_wave<LocalTiles, Sources, Columns>(scheduler, work, row, col);
    return true;
}

// Keep the same weight tile for successive rows. With a wide N, a CTA
// advances to another column only after finishing its current one.
template <int Rows, int Columns, class Scheduler>
__device__ bool fetch_ce_column_tiles(Scheduler &scheduler, uint32_t &row, uint32_t &col) {
    const uint32_t cta = blockIdx.x, grid = gridDim.x;
    const uint32_t step = scheduler.current_iter++;
    if (grid < Columns) {
        col = cta + (step / Rows) * grid;
        row = step % Rows;
        return col < Columns;
    }
    col = cta % Columns;
    const uint32_t shards = 1 + (grid - 1 - col) / Columns;
    row = cta / Columns + step * shards;
    return row < Rows;
}

// CE uses the proven BF16 carrier protocol with FP8 bytes viewed as BF16 pairs.
// One traversal adapter is shared by the channelwise and blockwise consumers.
template <class AG, class Scheduler, class Readiness> struct TileTraversal {
    Scheduler &scheduler;
    Readiness const &readiness;
    int work = int(blockIdx.x), partition = 0, first_k = 0, part_k = AG::K;
    static constexpr int Rows = (AG::M + AG::BM - 1) / AG::BM;
    static constexpr int Columns = (AG::N + AG::BN - 1) / AG::BN;

    __device__ TileTraversal(Scheduler &scheduler_, Readiness const &readiness_)
        : scheduler(scheduler_), readiness(readiness_) {
        if constexpr (AG::Dedicated)
            work = readiness.first_compute_tile();
    }

    __device__ __forceinline__ bool fetch(uint32_t &row, uint32_t &column) {
        if constexpr (AG::SingleMTile) {
            row = 0;
            column = work;
            work += gridDim.x;
            return column < Columns;
        } else if constexpr (AG::SplitK) {
            if (work >= Rows * Columns * AG::SplitK)
                return false;
            const int tile = work / AG::SplitK;
            partition = work % AG::SplitK;
            row = tile / Columns;
            column = tile % Columns;
            constexpr int KTiles = AG::K / AG::BK;
            first_k = partition * KTiles / AG::SplitK * AG::BK;
            part_k = (partition + 1) * KTiles / AG::SplitK * AG::BK - first_k;
            work += gridDim.x;
            return true;
        } else if constexpr (AG::Dedicated) {
            if (work >= Rows * Columns)
                return false;
            row = work / Columns;
            column = work % Columns;
            work += readiness.compute_grid_stride();
            return true;
        } else if constexpr (AG::LocalWave) {
            constexpr int LocalTiles = (AG::M / AG::World + AG::BM - 1) / AG::BM;
            return fetch_local_ce_wave<LocalTiles, AG::World, Columns>(scheduler, row, column);
        } else {
            return scheduler.fetch_next_work(row, column);
        }
    }
};

// CE uses the proven BF16 carrier protocol with FP8 bytes viewed as BF16 pairs.
// State words: data peer addresses, flag peer addresses, GPU epoch address,
// scale peer addresses, flag row capacity, stage geometry, stage tickets, SM count.
template <class AG, int M, int K, int World, int Rank, int Groups> struct CeContext {
    static constexpr bool WaitLocal = false;
    const int64_t *state;
    int epoch;
    static constexpr int LastChunkRows = AG::ReuseLastChunk ? AG::ChunkRows : 1;
    static constexpr bool ReuseLastChunk =
        !WaitLocal && LastChunkRows % AG::BM == 0 && (M / World) % LastChunkRows == 0;
    static constexpr int Columns = (AG::N + AG::BN - 1) / AG::BN;
    mutable int acquired_chunk = -1;
    mutable unsigned acquired_sources = 1u << Rank;
    __device__ CeContext(void *workspace, char *shared_storage) : state(static_cast<const int64_t *>(workspace)) {
        epoch = AG::Channelwise && AG::Transport == gemm_comm::Fp8GemmAGTransport::RowPacket ? 1 :
            *reinterpret_cast<const int *>(state[2]);
    }
    __device__ uint64_t uniform_address(int field) const {
        const uint64_t v = reinterpret_cast<const int64_t *>(state[field])[Rank];
        return uint64_t(__ppu_read_firstlane(uint32_t(v))) | (uint64_t(__ppu_read_firstlane(uint32_t(v >> 32))) << 32);
    }
    __device__ const uint8_t *data() const { return reinterpret_cast<const uint8_t *>(uniform_address(0)); }
    __device__ const float *scales() const { return reinterpret_cast<const float *>(uniform_address(3)); }

    template <int Chunk> __device__ static int chunk_for_row(int row) { return row / Chunk; }

    __device__ void wait_whole_sources(const int *flags, int capacity, int row0, int rows) const {
        constexpr int LM = M / World;
        const int lane = threadIdx.x % 32;
        const bool needed =
            lane < World && (WaitLocal || lane != Rank) && row0 < (lane + 1) * LM && row0 + rows > lane * LM;
        const uint32_t target = uint32_t(epoch);
        unsigned pending;
        do {
            uint32_t wire = target;
            if (needed) {
                const auto *flag = flags + lane * capacity * 32;
                asm volatile("ppu.ld.relaxed.sys.u32 %0,[%1];" : "=r"(wire) : "l"(flag) : "memory");
            }
            pending = __ballot_sync(0xffffffffu, int32_t(wire - target) < 0);
            if (pending)
                asm volatile("ppu.nanosleep.u32 %0;" ::"r"(40));
        } while (pending);
    }

    __device__ void wait_payload(int row0, int rows) const {
        constexpr int LM = M / World, Chunk = AG::ChunkRows > 0 ? AG::ChunkRows : 128;
        const auto flags = reinterpret_cast<const int *>(reinterpret_cast<const int64_t *>(state[1])[Rank]);
        const int capacity = int(state[4]);
        if constexpr (Chunk >= LM) {
            wait_whole_sources(flags, capacity, row0, rows);
        } else {
            // Enumerate intersecting chunks in logical row order. Each warp
            // imports up to 32 independently ordered ready flags in parallel.
            constexpr int Chunks = (LM + Chunk - 1) / Chunk;
            const int last_row = min(row0 + rows, M) - 1;
            const int first_chunk = row0 / LM * Chunks + chunk_for_row<Chunk>(row0 % LM);
            const int last_chunk = last_row / LM * Chunks + chunk_for_row<Chunk>(last_row % LM);
            const int lane = threadIdx.x % 32;
            const uint32_t target = uint32_t(epoch);
            for (int begin = first_chunk; begin <= last_chunk; begin += 32) {
                const int tile = begin + lane;
                const int source = tile / Chunks;
                const bool needed = tile <= last_chunk && (WaitLocal || source != Rank);
                unsigned pending;
                do {
                    uint32_t wire = target;
                    if (needed) {
                        const auto *flag = flags + (source * capacity + tile % Chunks) * 32;
                        asm volatile("ppu.ld.relaxed.sys.u32 %0,[%1];" : "=r"(wire) : "l"(flag) : "memory");
                    }
                    bool available = int32_t(wire - target) >= 0;
                    pending = __ballot_sync(0xffffffffu, !available);
                    if (pending)
                        asm volatile("ppu.nanosleep.u32 %0;" ::"r"(40));
                } while (pending);
            }
        }
    }

    __device__ void stage(const void *, const float *) const {}
    __device__ void wait_rows(int row0, int rows) const {
        constexpr int LM = M / World;
        if constexpr (!WaitLocal) {
            // Without concurrent preparation, the caller orders local tiles.
            if (row0 >= Rank * LM && min(row0 + rows, M) <= (Rank + 1) * LM)
                return;
        }
        // A whole-source grant remains valid until this consumer retires.
        // Every thread tracks the same mask so cached imports skip the CTA barrier.
        unsigned sources = 0;
        if constexpr (AG::ChunkRows >= LM) {
            if (acquired_sources == (1u << World) - 1)
                return;
            const int first = row0 / LM, last = (min(row0 + rows, M) - 1) / LM;
            sources = ((1u << (last + 1)) - 1) & ~((1u << first) - 1);
            if (!(sources & ~acquired_sources))
                return;
        }
        if (threadIdx.x < 32)
            wait_payload(row0, rows);
        __syncthreads();
        asm volatile("fence.acquire.sys;" ::: "memory");
        if constexpr (AG::ChunkRows >= LM)
            acquired_sources |= sources;
    }

    // A and SFA producers import readiness on the first K tile.
    __device__ void wait_k(int row0, int rows, int k0, int) const {
        if (k0)
            return;
        constexpr int LM = M / World;
        if constexpr (!WaitLocal) {
            if (row0 >= Rank * LM && min(row0 + rows, M) <= (Rank + 1) * LM)
                return;
        }
        if constexpr (AG::ReuseLastChunk) {
            // A persistent producer can consume several column tiles from one CE
            // packet. Its previous acquire already covers every row of that packet.
            if constexpr (ReuseLastChunk)
                if (2 * Columns > gridDim.x && acquired_chunk == row0 / LastChunkRows)
                    return;
        }
        wait_payload(row0, rows);
        asm volatile("fence.acquire.sys;" ::: "memory");
        if constexpr (AG::ReuseLastChunk) {
            if constexpr (ReuseLastChunk)
                acquired_chunk = row0 / LastChunkRows;
        }
    }
    __device__ void wait_producer(int row0, int rows) const { wait_k(row0, rows, 0, 0); }
    __device__ void finish() const {} // caller joins CEs and publishes reader completion
};

template <class AG, int M, int K, int World, int Rank, int Threads>
struct InlineProducerContext : Context<AG, M, K, World, Rank, AG::Channelwise ? 1 : K / 128> {
    static constexpr bool Channelwise = AG::Channelwise;
    static constexpr bool Packed = AG::Packed;
    static constexpr bool PeerRowChunks = AG::RowChunks;
    static constexpr int RowWarps = AG::WarpRows;
    static constexpr int Groups = Channelwise ? 1 : K / 128;
    using Base = Context<AG, M, K, World, Rank, Groups>;
    static constexpr int LM = M / World;
    static constexpr int Pack = 512;
    static constexpr int PackedPlanes = 4;
    static constexpr int PackedWidth = PackedPlanes * 128;
    static constexpr int Warps = Threads / 32;
    static constexpr int RowsPerCta = RowWarps ? Warps / RowWarps : 1;

    static_assert(K % 128 == 0);
    static_assert(!Channelwise || K % Pack == 0);
    static_assert(AG::InlineProducer, "inline staging requires a producer");
    static_assert(!RowWarps || (Channelwise && Warps % RowWarps == 0));
    static_assert(PeerRowChunks || Base::Chunks == 1);

    char *scratch;
    mutable int ready_chunk = -1;

    __device__ InlineProducerContext(void *state, char *scratch) : Base(state, scratch), scratch(scratch) {}

    // Publication at the next stream-ordered launch replaces the all-CTA
    // completion counter for this two-phase workspace.
    __device__ void finish() const {}

    __device__ float *scale(int peer) const {
        return reinterpret_cast<float *>(this->phase(peer) + this->state[ScaleOffset]);
    }

    __device__ void store_remote_packet(void *destination, uint4 bits) const {
        __ppu_remote_store_bulk_b32x4(destination, bits);
    }

    __device__ float *staging_scales() const { return reinterpret_cast<float *>(scratch + LM * K); }

    template <bool OneDestination = false, bool SharedStage = false>
    __device__ void quantize_row(const uint16_t *input, int row, int destination = 0) const {
        constexpr int Destinations = !OneDestination ? World : 1;
        const int first_peer = OneDestination ? destination : this->source_rank;
        const int dst_row = this->source_rank * LM + row;
        const auto store = [&](int column, uint4 bits) {
            if constexpr (SharedStage) {
                auto *tile = scratch + row * K + column;
                if constexpr (RowWarps == 2) {
                    // The paired-row loop can leave the address in vector
                    // registers. Use ordinary TSM stores for the four planes.
                    auto *words = reinterpret_cast<uint32_t *>(tile) + threadIdx.x % 32;
                    words[0] = bits.x;
                    words[32] = bits.y;
                    words[64] = bits.z;
                    words[96] = bits.w;
                } else {
                    __ppu_shared_store_bulk_b32x4(tile, bits);
                }
                return;
            }
#pragma unroll
            for (int step = 0; step < Destinations; ++step) {
                const int peer = (first_peer + step) % World;
                auto *target = this->phase(peer) + int64_t(dst_row) * K + column;
                if (OneDestination ? peer == this->source_rank : step == 0)
                    __ppu_global_stwt_bulk_b32x4(target, bits);
                else
                    store_remote_packet(target, bits);
            }
        };
        const auto *source = input + int64_t(row) * K;
        float scale_value;
        if constexpr (RowWarps == 1)
            scale_value = quantize_warp_row<K>(source, store);
        else if constexpr (RowWarps == 2) {
            auto *maxima = SharedStage ? reinterpret_cast<unsigned *>(staging_scales() + LM * Groups)
                                       : reinterpret_cast<unsigned *>(scratch);
            scale_value = quantize_channelwise_row<K, 2, true>(source, maxima + threadIdx.x / 64 * 2, store);
        } else if constexpr (RowWarps == 4) {
            static_assert(Warps == 4 && !SharedStage);
            scale_value =
                quantize_channelwise_row<K, 4, false, true>(source, reinterpret_cast<unsigned *>(scratch), store);
        } else
            scale_value = quantize_channelwise_row<K, Warps>(source, reinterpret_cast<unsigned *>(scratch), store);
        if (threadIdx.x % (RowWarps ? RowWarps * 32 : Threads) == 0) {
            if constexpr (SharedStage) {
                staging_scales()[row] = scale_value;
            } else {
#pragma unroll
                for (int step = 0; step < Destinations; ++step)
                    scale((first_peer + step) % World)[dst_row] = scale_value;
            }
        }
    }

    template <bool OneDestination = false, bool SharedStage = false>
    __device__ void stage_subwarp_groups(const uint16_t *input, int worker, int workers, int destination = 0,
                                            int first_row = 0, const float *scales = nullptr) const {
        constexpr int GroupsPerWarp = 4;
        constexpr int TileRows = PeerRowChunks && OneDestination ? Base::ChunkRows : LM;
        constexpr bool PackRows = LM % GroupsPerWarp == 0 && TileRows % GroupsPerWarp == 0;
        constexpr int Destinations = OneDestination ? 1 : World;
        const int first_peer = OneDestination ? destination : this->source_rank;
        const int lane = threadIdx.x % 32;
        const int group_lane = lane % 8;
        static_assert(!Channelwise && Groups % GroupsPerWarp == 0);
        for (int work = worker; work < TileRows * Groups / GroupsPerWarp; work += workers) {
            const int tile = work * GroupsPerWarp + lane / 8;
            const int row = first_row + (PackRows ? tile % TileRows : tile / Groups);
            if constexpr (PeerRowChunks && OneDestination && LM % TileRows != 0) {
                if (row >= LM)
                    continue;
            }
            const int group = PackRows ? tile / TileRows : tile % Groups;
            const int dst_row = this->source_rank * LM + row;
            const int column = group * 128;
            const auto [bits, value] =
                load_blockwise_group<AG::Prequantized, K>(input, scales, row, group, group_lane);
            if constexpr (SharedStage) {
                *reinterpret_cast<uint4 *>(scratch + row * K + column + group_lane * 16) = bits;
                if (group_lane == 0)
                    staging_scales()[group * LM + row] = value;
                continue;
            }
            float4 values;
            if constexpr (PackRows)
                values = make_float4(__shfl_sync(0xffffffffu, value, 0), __shfl_sync(0xffffffffu, value, 8),
                                     __shfl_sync(0xffffffffu, value, 16), __shfl_sync(0xffffffffu, value, 24));
#pragma unroll
            for (int step = 0; step < Destinations; ++step) {
                const int peer = (first_peer + step) % World;
                auto *target = this->phase(peer) + int64_t(dst_row) * K + column + group_lane * 16;
                *reinterpret_cast<uint4 *>(target) = bits;
                auto *destination = scale(peer) + group * AG::ScaleRows + dst_row;
                if constexpr (PackRows) {
                    if (lane == 0)
                        *reinterpret_cast<float4 *>(destination) = values;
                } else if (group_lane == 0) {
                    *destination = value;
                }
            }
        }
    }

    // A bulk store takes one word per lane from each of the four K128 planes.
    // Transpose subgroup IDs and word indices, then put the lanes in row order.
    __device__ static uint4 transpose_group_words(uint4 words, int lane) {
        constexpr unsigned Mask = 0xffffffffu;
        const bool odd_group = lane & 8;
        const auto pair_low = __shfl_xor_sync(Mask, odd_group ? words.x : words.y, 8);
        const auto pair_high = __shfl_xor_sync(Mask, odd_group ? words.z : words.w, 8);
        if (odd_group) {
            words.x = pair_low;
            words.z = pair_high;
        } else {
            words.y = pair_low;
            words.w = pair_high;
        }
        const bool upper_group = lane & 16;
        const auto group_low = __shfl_xor_sync(Mask, upper_group ? words.x : words.z, 16);
        const auto group_high = __shfl_xor_sync(Mask, upper_group ? words.y : words.w, 16);
        if (upper_group) {
            words.x = group_low;
            words.y = group_high;
        } else {
            words.z = group_low;
            words.w = group_high;
        }
        const int source = (lane % 4) * 8 + lane / 4;
        return make_uint4(__shfl_sync(Mask, words.x, source), __shfl_sync(Mask, words.y, source),
                          __shfl_sync(Mask, words.z, source), __shfl_sync(Mask, words.w, source));
    }

    __device__ void stage_packs(const uint16_t *input, const float *scales, int actor, int count) const {
        const int lane = threadIdx.x % 32;
        const int warp = threadIdx.x / 32;
        constexpr int RowPacks = K / PackedWidth;
        for (int tile = actor * Warps + warp; tile < LM * RowPacks; tile += count * Warps) {
            const int row = tile / RowPacks, col = (tile % RowPacks) * PackedWidth;
            const int dst_row = this->source_rank * LM + row;
            uint4 bits;
            float scale_value = 0.f;
            if constexpr (AG::Prequantized) {
                // Codes are already in plane order. Read one word per lane
                // without the subgroup reduction and its register transpose.
                const auto *src = reinterpret_cast<const uint32_t *>(input) + (row * K + col) / 4 + lane;
                bits = make_uint4(src[0], src[32], src[64], src[96]);
            } else {
                const auto [words, scale] = quantize_group_128(input + row * K + col + (lane / 8) * 128, lane % 8);
                bits = transpose_group_words(words, lane);
                scale_value = __shfl_sync(0xffffffffu, scale, (lane % 4) * 8);
            }
#pragma unroll
            for (int step = 0; step < World; ++step) {
                const int peer = (this->source_rank + step) % World;
                auto *destination = reinterpret_cast<uint32_t *>(this->phase(peer) + dst_row * K + col);
                if (step == 0)
                    __ppu_global_stwt_bulk_b32x4(destination, bits);
                else
                    store_remote_packet(destination, bits);
                if constexpr (!AG::Prequantized) {
                    if (lane < PackedPlanes)
                        scale(peer)[(col / 128 + lane) * AG::ScaleRows + dst_row] = scale_value;
                }
            }
        }
        if constexpr (AG::Prequantized) {
            // The input scales are already available in row order. Assign a warp
            // to one 128-byte line in the destination's M-major scale plane.
            // Only the owning rank may write its part of a shared boundary line.
            const int offset = (this->source_rank * LM) % 32;
            const int lines = (offset + LM + 31) / 32;
            for (int id = actor * Warps + warp; id < lines * Groups; id += count * Warps) {
                const int group = id % Groups;
                const int first = id / Groups * 32 - offset;
                const int row = first + lane;
                const bool valid = row >= 0 && row < LM;
                const float value = valid ? scales[row * Groups + group] : 0.f;
#pragma unroll
                for (int step = 0; step < World; ++step) {
                    const int peer = (this->source_rank + step) % World;
                    auto *line = scale(peer) + group * AG::ScaleRows + this->source_rank * LM + first;
                    if (step && AG::ScaleRows % 32 == 0 && first >= 0 && first + 32 <= LM)
                        __ppu_remote_store_bulk_b32(line, __float_as_uint(value));
                    else if (valid)
                        line[lane] = value;
                }
            }
        }
    }

    __device__ static void drain_quantized_stores() {
        if constexpr (Channelwise && AG::OrderedPhases) {
            // Each issuing warp drains its payload stores before the producer
            // barrier. The ready flag itself is a system-scope release.
            __ppu_wait_remote_vstcnt(0);
            __ppu_wait_vstcnt(0);
        } else {
            drain();
        }
    }

    __device__ void publish_quantized(int count, int chunk = 0) const {
        drain_quantized_stores();
        __syncthreads();
        if (threadIdx.x < 32) {
            int last = 0;
            if (threadIdx.x == 0) {
                auto *completed = reinterpret_cast<unsigned long long *>(this->state[Counts]) + chunk;
                last = count == 1 || atomicAdd(completed, 1ULL) + 1ULL == this->iteration * count;
            }
            last = __shfl_sync(0xffffffffu, last, 0);
            if (last) {
                if (threadIdx.x < World) {
                    const int flag = chunk * World + this->source_rank;
                    release_epoch(this->flags(threadIdx.x) + flag, this->epoch);
                }
                drain_quantized_stores();
            }
        }
        __syncthreads();
    }

    __device__ int actors() const {
        if constexpr (AG::Dedicated) {
            return PeerRowChunks ? World * Base::Chunks : World;
        } else {
            constexpr int Tasks = LM * (Packed ? K / PackedWidth : Groups);
            constexpr int Useful = Channelwise && !Packed ? (LM + RowsPerCta - 1) / RowsPerCta : (Tasks + Warps - 1) / Warps;
            int limit = gridDim.x;
            if constexpr (AG::Dedicated) {
                // The persistent grid does not replace a communication CTA when it
                // exits. Keep at least three quarters of the grid eligible for GEMM.
                limit = max(1, limit / 4);
            }
            if constexpr (AG::CopyCTAs > 0)
                limit = min(limit, AG::CopyCTAs);
            return min(Useful, limit);
        }
    }

    __device__ bool communication_only() const {
        if constexpr (AG::RowChunks) {
            return false;
        } else {
            return AG::Dedicated && int(blockIdx.x) < actors();
        }
    }

    __device__ int first_compute_tile() const {
        if constexpr (AG::RowChunks) {
            // Keep the earliest tiles on the CTAs that enter GEMM directly.
            const int shifted = int(blockIdx.x) - actors();
            return shifted >= 0 ? shifted : shifted + int(gridDim.x);
        } else {
            return int(blockIdx.x) - actors();
        }
    }

    __device__ int compute_grid_stride() const {
        if constexpr (AG::RowChunks) {
            return int(gridDim.x);
        } else {
            return int(gridDim.x) - actors();
        }
    }

    __device__ void begin_tile() const { ready_chunk = -1; }

    // This is called by the A or activation-scale producer warp.
    __device__ void wait_k(int row0, int rows, int k0) const {
        const int chunk = 0;
        if (chunk == ready_chunk)
            return;
        if constexpr (PeerRowChunks) {
            wait_producer(row0, rows);
            ready_chunk = chunk;
            return;
        }
        const int lane = threadIdx.x % 32;
        unsigned pending;
        do {
            uint32_t value = this->epoch;
            if (lane < World && row0 < (lane + 1) * LM && row0 + rows > lane * LM)
                value = acquire_epoch(this->flags(this->source_rank) + chunk * World + lane);
            pending = __ballot_sync(0xffffffffu, int32_t(value - this->epoch) < 0);
            if (pending)
                __nanosleep(100);
        } while (pending);
        ready_chunk = chunk;
        asm volatile("fence.acquire.sys;" ::: "memory");
    }

    __device__ void send_staged(int peer) const {
        const int first_row = this->source_rank * LM;
        auto *target = this->phase(peer) + first_row * K;
        for (int offset = 0; offset < LM * K; offset += Pack) {
            const uint4 bits = __ppu_shared_load_bulk_b32x4(scratch + offset);
            if (peer == this->source_rank)
                __ppu_global_stwt_bulk_b32x4(target + offset, bits);
            else
                store_remote_packet(target + offset, bits);
        }
        auto *scales = scale(peer);
        for (int index = threadIdx.x % 32; index < LM * Groups; index += 32)
            scales[index / LM * AG::ScaleRows + first_row + index % LM] = staging_scales()[index];
    }

    template <bool WarpOnly, bool SharedStage = false, int ProducerWarps = 1>
    __device__ void stage_peer(const uint16_t *input, int peer, int chunk_index = 0, const float *scales = nullptr) const {
        static_assert(ProducerWarps == 1 ||
                      (WarpOnly && !SharedStage && Channelwise && RowWarps > 0 && ProducerWarps % RowWarps == 0));
        const int leader = WarpOnly ? threadIdx.x % (ProducerWarps * 32) : threadIdx.x;
        const auto sync_producers = [&] {
            if constexpr (ProducerWarps > 1) {
                // The two independent row pairs use barriers 2 and 3.
                constexpr int PeerBarrier = ProducerWarps == 4 && RowWarps == 2 ? 4 : 2;
                __ppu_barrier_sync(PeerBarrier, ProducerWarps * 32, 0);
            } else if constexpr (WarpOnly)
                __syncwarp();
            else
                __syncthreads();
        };
        if constexpr (AG::OrderedPhases) {
            // To start epoch e + 2 this rank must have consumed every peer's
            // epoch e + 1 payload. Each peer produced it after completing its
            // epoch e GEMM on the same stream, so the epoch e bank is free.
            static_assert(!PeerRowChunks && !SharedStage);
        } else {
            if (this->iteration > 2 && leader == 0) {
                const auto *retired = this->flags(this->source_rank) + Base::ReadyCount + peer;
                while (int32_t(uint32_t(acquire_epoch(retired)) - (this->epoch - 2u)) < 0)
                    __nanosleep(40);
            }
            sync_producers();
            asm volatile("fence.acquire.sys;" ::: "memory");
        }
        const auto publish = [&](int chunk) {
            drain_quantized_stores();
            sync_producers();
            if (leader == 0) {
                const int flag =
                    PeerRowChunks ? this->source_rank * Base::Chunks + chunk_index : chunk * World + this->source_rank;
                release_epoch(this->flags(peer) + flag, this->epoch);
            }
            if (WarpOnly || threadIdx.x < 32)
                drain_quantized_stores();
        };
        if constexpr (SharedStage) {
            send_staged(peer);
        } else if constexpr (Channelwise) {
            if constexpr (WarpOnly && ProducerWarps > 1 && RowWarps == 2) {
                for (int row = leader / 64; row < LM; row += ProducerWarps / 2)
                    quantize_row<true>(input, row, peer);
            } else {
                const int first_row = PeerRowChunks ? chunk_index * Base::ChunkRows : 0;
                const int end_row = PeerRowChunks ? min(LM, first_row + Base::ChunkRows) : LM;
                for (int row = first_row + (WarpOnly ? leader / 32 : threadIdx.x / (RowWarps * 32)); row < end_row;
                     row += WarpOnly ? ProducerWarps : RowsPerCta)
                    quantize_row<true>(input, row, peer);
            }
        } else {
            const int first_row = PeerRowChunks ? chunk_index * Base::ChunkRows : 0;
            stage_subwarp_groups<true>(input, WarpOnly ? 0 : threadIdx.x / 32, WarpOnly ? 1 : Warps, peer,
                                          first_row, scales);
        }
        publish(0);
    }
    __device__ void stage(const void *input, const float *scales) const {
        const int count = actors();
        const int actor = int(blockIdx.x);
        if (actor >= count)
            return;
        const auto *source = static_cast<const uint16_t *>(input);
        if constexpr (AG::Dedicated) {
            // Independent destination CTAs publish their own stores as soon as
            // they complete. Each consumer only waits on the ranks it needs.

            const int destination = PeerRowChunks ? actor / Base::Chunks : actor;
            const int chunk = PeerRowChunks ? actor % Base::Chunks : 0;
            stage_peer<false>(source, (this->source_rank + destination) % World, chunk, scales);

        } else {
            if constexpr (AG::OrderedPhases) {
                // A full-M invocation has consumed every peer's previous
                // publication before the caller stream starts this one.
                static_assert(Packed);
            } else {
                this->wait_previous_phase();
            }
            if constexpr (RowWarps) {
                for (int row = actor * RowsPerCta + threadIdx.x / (RowWarps * 32); row < LM; row += count * RowsPerCta)
                    quantize_row(source, row);
            } else if constexpr (Channelwise && !Packed) {
                for (int row = actor; row < LM; row += count) {
                    quantize_row(source, row);
                }
            } else if constexpr (Packed) {
                stage_packs(source, scales, actor, count);
            } else {
                static_assert(Channelwise || Packed, "blockwise inline quantization uses packed groups");
            }
            publish_quantized(count);
        }
    }

    __device__ void wait_rows(int row, int rows) const { Base::wait_rows(row, rows); }

    __device__ void wait_producer(int row, int rows) const {
        if constexpr (PeerRowChunks) {
            static_assert(Base::ReadyCount <= (Channelwise ? 16 : 32));
            const int flag = threadIdx.x % 32;
            const int chunk_start = flag % Base::Chunks * Base::ChunkRows;
            const int rank_start = flag / Base::Chunks * LM;
            const bool needed = flag < Base::ReadyCount && row < rank_start + min(LM, chunk_start + Base::ChunkRows) &&
                                row + rows > rank_start + chunk_start;
            unsigned pending;
            do {
                uint32_t ready = this->epoch;
                if (needed)
                    ready = acquire_epoch(this->flags(this->source_rank) + flag);
                pending = __ballot_sync(0xffffffffu, int32_t(ready - this->epoch) < 0);
                if (pending)
                    __nanosleep(40);
            } while (pending);
        } else {
            static_assert(Base::Chunks == 1);
            this->wait_sources(row, rows);
        }
        asm volatile("fence.acquire.sys;" ::: "memory");
    }
};

template <class AG, int Threads>
using ContextFor =
    std::conditional_t<AG::InlineProducer, InlineProducerContext<AG, AG::M, AG::K, AG::World, AG::Rank, Threads>,
                       std::conditional_t<AG::CopyEngine, CeContext<AG, AG::M, AG::K, AG::World, AG::Rank, AG::Groups>,
                                          Context<AG, AG::M, AG::K, AG::World, AG::Rank, AG::Groups>>>;

template <class Stage> __device__ __forceinline__ void stage_native(gemm_comm::Fp8GemmAGStageParams p) {
    constexpr int M = Stage::M, K = Stage::K, W = Stage::World, G = Stage::Groups, LM = M / W;
    constexpr int ScaleRows = ((M + 31) / 32) * 32;
    const int R = p.rank;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto peers = reinterpret_cast<const int64_t *>(p.state[0]);
    constexpr bool DenseScaleBulk = Stage::BulkScales;
    // One ticket per resident CTA. CTA0 grants this invocation after every old
    // reader released the single payload phase, matching the legacy epoch gate.
    auto tickets = reinterpret_cast<unsigned long long *>(p.state[6]);
    auto epoch = reinterpret_cast<unsigned long long *>(p.state[2]);
    if (threadIdx.x == 0)
        tickets[blockIdx.x] += 1;
    __syncthreads();
    int expected = lane == 0 ? int(tickets[blockIdx.x]) : 0;
    expected = __shfl_sync(0xffffffffu, expected, 0);
    constexpr int TicketSlots = Stage::NumSms * (Stage::Quantize || G > 1 ? 8 : 1);
    auto ready_generation = reinterpret_cast<int *>(tickets + TicketSlots);
    const auto fp = reinterpret_cast<const int64_t *>(p.state[1]);
    auto flags = reinterpret_cast<const int *>(fp[R]);
    if (blockIdx.x == 0 && threadIdx.x < 32) {
        int previous = lane == 0 ? int(*epoch) : 0;
        previous = __shfl_sync(0xffffffffu, previous, 0);
        if constexpr (Stage::DeferRetirement) {
            // The caller stream joined every CE stream after the previous GEMM.
            // Publish that invocation's retirement before waiting for our peers.
            // The low 32-bit epoch can also be zero after wrapping. Publish
            // its reader grant before the acquire loop, including our own word.
            if (lane < W) {
                auto *retired = reinterpret_cast<int *>(fp[lane]) + (W * int(p.state[4]) + 1 + R * Stage::NumSms) * 32;
                asm volatile("ppu.st.release.sys.u32 [%0],%1;" ::"l"(retired), "r"(previous) : "memory");
            }
            __syncwarp();
            __threadfence_system();
        }
        unsigned pending;
        do {
            int value = previous;
            if (lane < W) {
                auto q = flags + (W * int(p.state[4]) + 1 + lane * Stage::NumSms) * 32;
                asm volatile("ppu.ld.acquire.sys.u32 %0,[%1];" : "=r"(value) : "l"(q) : "memory");
            }
            pending = __ballot_sync(0xffffffffu, int32_t(uint32_t(value) - uint32_t(previous)) < 0);
            if (pending)
                asm volatile("ppu.nanosleep.u32 %0;" ::"r"(100));
        } while (pending);
        if (lane == 0)
            ++*epoch;
        __syncwarp();
        __threadfence_system();
        if (lane == 0)
            asm volatile("ppu.st.release.sys.u32 [%0],%1;" ::"l"(ready_generation), "r"(expected) : "memory");
    }
    const auto wait_for_epoch = [&] {
        int observed;
        do {
            observed = 0;
            if (lane == 0)
                asm volatile("ppu.ld.acquire.sys.u32 %0,[%1];" : "=r"(observed) : "l"(ready_generation) : "memory");
            observed = __shfl_sync(0xffffffffu, observed, 0);
            if (int32_t(uint32_t(observed) - uint32_t(expected)) < 0)
                asm volatile("ppu.nanosleep.u32 %0;" ::"r"(100));
        } while (int32_t(uint32_t(observed) - uint32_t(expected)) < 0);
    };
    constexpr bool QuantizeBeforeWait = Stage::Quantize && G > 1 && !DenseScaleBulk && LM * G % 4 == 0;
    if constexpr (!QuantizeBeforeWait)
        wait_for_epoch();
    auto local = reinterpret_cast<uint4 *>(peers[R]) + int64_t(R) * LM * K / 16;
    const auto sp = reinterpret_cast<const int64_t *>(p.state[3]);
    if constexpr (!Stage::Quantize && LM % Stage::BM != 0)
        for (int64_t i = tid; i < int64_t(LM) * K / 16; i += stride)
            local[i] = static_cast<const uint4 *>(p.input)[i];
    {
        const auto *source = static_cast<const uint16_t *>(p.bf16);
        auto *output = static_cast<char *>(p.input);
        // Both input formats publish the same M-major scale planes.
        const auto scale_target = [&](int peer, int row, int group) {
            auto *base = reinterpret_cast<float *>(sp[peer]);
            const int64_t offset = int64_t(group) * ScaleRows + R * LM;
            return base + offset + row;
        };
        auto store_scale = [&](int row, int group, float value) {
#pragma unroll
            for (int step = 0; step < W; ++step)
                *scale_target((R + step) % W, row, group) = value;
        };
        if constexpr (Stage::Quantize && G == 1) {
            constexpr int Warps = Stage::PairRows ? 2 : K <= 2048 ? 1 : 4;
            constexpr int Rows = 4 / Warps;
            __shared__ unsigned maxima[4];
            for (int row = blockIdx.x * Rows + warp / Warps; row < LM; row += gridDim.x * Rows) {
                auto store = [&](int column, uint4 bits) {
                    __ppu_global_stwt_bulk_b32x4(output + row * K + column, bits);
                    if constexpr (LM % Stage::BM != 0)
                        __ppu_global_stwt_bulk_b32x4(reinterpret_cast<char *>(local) + row * K + column, bits);
                };
                float value;
                if constexpr (Warps == 1)
                    value = quantize_warp_row<K>(source + row * K, store);
                else if constexpr (Warps == 2)
                    value = quantize_channelwise_row<K, 2, true>(source + row * K, maxima + (warp / 2) * 2, store);
                else
                    value = quantize_channelwise_row<K, 4>(source + row * K, maxima, store);
                if ((threadIdx.x % (Warps * 32)) == 0)
                    store_scale(row, 0, value);
            }
        } else if constexpr (DenseScaleBulk || !Stage::Quantize) {
            // Stage one scale group across 32 rows. Warps then send the
            // complete, aligned FP32 scale line to independent destinations.
            __shared__ float line[32];
            constexpr int LinesPerGroup = LM % 32 ? (LM + 62) / 32 : LM / 32;
            constexpr int ScaleWarps = W >= 4 ? 4 : 1;
            const int group_lane = lane % 8;
            const int sender = __ppu_read_firstlane(warp);
            for (int tile = blockIdx.x; tile < LinesPerGroup * G; tile += gridDim.x) {
                // Neighboring CTAs handle adjacent K groups of the same
                // activation rows before moving on to another 32-row panel.
                const int group = tile % G;
                const int row_offset = LM % 32 ? (R * LM) % 32 : 0;
                const int first_row = (tile / G) * 32 - row_offset;
                if constexpr (LM % 32)
                    if (first_row >= LM)
                        continue;
                if constexpr (!Stage::Quantize) {
                    // Load once per line, independent of fanout and scale strides.
                    const int row = first_row + lane;
                    if (sender == 0)
                        line[lane] = row >= 0 && row < LM
                            ? p.scales[int64_t(row) * p.row_stride + int64_t(group) * p.group_stride] : 0.f;
                } else {
                    const int first_in_line = warp * 4 + lane / 8;
#pragma unroll
                    for (int within = first_in_line; within < 32; within += 16) {
                        const int row = first_row + within;
                        const int source_row = LM % 32 ? min(max(row, 0), LM - 1) : row;
                        const int offset = source_row * K + group * 128;
                        // Every eight-lane reduction participates, including edge
                        // panels. Clamp only the speculative read, then mask stores.
                        const auto [bits, scale_value] = quantize_group_128(source + offset, group_lane);
                        if (LM % 32 == 0 || (row >= 0 && row < LM))
                            *reinterpret_cast<uint4 *>(output + offset + group_lane * 16) = bits;
                        if (group_lane == 0)
                            line[within] = scale_value;
                    }
                }
                __syncthreads();
                if (sender < ScaleWarps) {
                    const float value = line[lane];
#pragma unroll
                    for (int round = 0; round < W / ScaleWarps; ++round) {
                        const int step = round * ScaleWarps + sender;
                        auto *target = scale_target((R + step) % W, first_row, group);
                        if constexpr (LM % 32 == 0) {
                            if (step == 0)
                                target[lane] = value;
                            else
                                __ppu_remote_store_bulk_b32(target, __float_as_uint(value));
                        } else {
                            const bool full_line = first_row >= 0 && first_row + 32 <= LM;
                            if (step != 0 && full_line)
                                __ppu_remote_store_bulk_b32(target, __float_as_uint(value));
                            else if (first_row + lane >= 0 && first_row + lane < LM)
                                target[lane] = value;
                        }
                    }
                }
                if (tile + gridDim.x < LinesPerGroup * G)
                    __syncthreads();
            }
        } else {
            // Each warp quantizes four K128 groups through four independent
            // eight-lane reductions. For a full-M scale buffer, take four rows
            // from the same group so their remote scales form one aligned vector.
            constexpr int WorkRows = LM, first_row = 0;
            constexpr bool PackScaleRows = WorkRows % 4 == 0;
            const int group_lane = lane % 8;
            const int first_tile = blockIdx.x * 16 + warp * 4 + lane / 8;
            for (int tile = first_tile; tile < WorkRows * G; tile += gridDim.x * 16) {
                const int row = first_row + (PackScaleRows ? tile % WorkRows : tile / G);
                const int group = PackScaleRows ? tile / WorkRows : tile % G;
                const int offset = row * K + group * 128;
                const auto [bits, scale_value] = quantize_group_128(source + offset, group_lane);
                if constexpr (QuantizeBeforeWait) {
                    // BF16 belongs to this invocation. Reuse of the shared FP8
                    // buffer still waits for the preceding readers to retire.
                    if (tile == first_tile)
                        wait_for_epoch();
                }
                *reinterpret_cast<uint4 *>(output + offset + group_lane * 16) = bits;
                if constexpr (LM % Stage::BM != 0)
                    *reinterpret_cast<uint4 *>(reinterpret_cast<char *>(local) + offset + group_lane * 16) = bits;
                if constexpr (PackScaleRows) {
                    const float4 pack = make_float4(
                        __shfl_sync(0xffffffffu, scale_value, 0), __shfl_sync(0xffffffffu, scale_value, 8),
                        __shfl_sync(0xffffffffu, scale_value, 16), __shfl_sync(0xffffffffu, scale_value, 24));
                    if (lane == 0) {
#pragma unroll
                        for (int step = 0; step < W; ++step)
                            *reinterpret_cast<float4 *>(scale_target((R + step) % W, row, group)) = pack;
                    }
                } else if (group_lane == 0) {
                    store_scale(row, group, scale_value);
                }
            }
        }
    }
    __ppu_wait_remote_vstcnt(0);
    __ppu_wait_vstcnt(0);
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}

template <class Stage, bool Prequantized>
__device__ __forceinline__ void stage_packet(const void *input, void *packet, int rows, const int64_t *state,
                                             int rank, int ready_chunks, const float *scales, int64_t scale_stride,
                                             int64_t group_stride) {
    constexpr int K = Stage::K;
    constexpr int RowBytes = Stage::PacketRows ? K : K + Stage::Padding;
    constexpr bool Blockwise = !Stage::Channelwise;
    if constexpr (Stage::World > 0) {
        if (blockIdx.x == 0) {
            if (threadIdx.x < 32) {
                constexpr bool StreamOrderedGrants = !Blockwise || Stage::ScaleStripes;
                constexpr bool BinaryReady = Stage::Channelwise && !Stage::PacketRows && !Stage::ScaleStripes;
                gemm_comm::advance_peer_epoch<Stage::World, Stage::NumSms, StreamOrderedGrants, BinaryReady>(
                    {state, rank, ready_chunks});
            }
            return;
        }
    }
    const int work = (int(blockIdx.x) - (Stage::World > 0 ? 1 : 0)) * 4 + threadIdx.x / 32;
    constexpr int Warps = Stage::CtaPerRow ? 4 : Stage::PairPerRow ? 2 : K > 4096 ? 2 : 1;
    constexpr int GroupsPerWarp = 4, PacksPerRow = K / (GroupsPerWarp * 128);
    __shared__ unsigned maxima[4];
    const int lane = threadIdx.x % 32;
    constexpr bool GroupMajor = (Stage::PacketRows && Stage::World == 2) || (Stage::ScaleStripes && Stage::World);
    const int row = [&] {
        if constexpr (!Blockwise)
            return work / Warps;
        else if constexpr (GroupMajor)
            return work / (K / 128) * GroupsPerWarp + lane / 8;
        else
            return work / PacksPerRow;
    }();
    if (row >= rows)
        return;
    auto *base = static_cast<char *>(packet);
    const int packet_row = Stage::PacketRows > 1 ? row % Stage::PacketRows : row;
    const int packed_rows = [&] {
        if constexpr (Stage::PacketRows > 1) {
            const int panel = row / Stage::PacketRows;
            base += int64_t(panel) * Stage::PacketRows * (K + Stage::Padding);
            return Stage::RankTail ? min(Stage::PacketRows, rows - panel * Stage::PacketRows) : Stage::PacketRows;
        } else
            return rows;
    }();
    auto *destination = base + int64_t(packet_row) * RowBytes;
    if constexpr (Blockwise) {
        const int group = GroupMajor ? work % (K / 128) : work % PacksPerRow * GroupsPerWarp + lane / 8;
        const int column = group * 128, group_lane = lane % 8;
        const auto [bits, scale] =
            load_blockwise_group<Prequantized, K>(input, scales, row, group, group_lane, scale_stride, group_stride);
        *reinterpret_cast<uint4 *>(destination + column + group_lane * 16) = bits;
        if (group_lane == 0) {
            if constexpr (Stage::PacketRows) {
                auto *scales = reinterpret_cast<float *>(base + int64_t(packed_rows) * K);
                scales[int64_t(group) * packed_rows + packet_row] = scale;
            } else if constexpr (Stage::ScaleStripes) {
                using Layout = PacketScaleStripes<K, Stage::Padding, Stage::ScalePanelRows>;
                reinterpret_cast<float *>(base + K)[Layout::offset(row, group)] = scale;
            } else
                reinterpret_cast<float *>(destination + K)[group] = scale;
        }
    } else {
        float scale;
        if constexpr (Prequantized) {
            // The caller already provided E4M3 codes. Pack each vector once
            // and keep the caller's FP32 scale, including strided views.
            const auto *src = static_cast<const uint32_t *>(input) + int64_t(row) * (K / 4);
            for (int i = (work % Warps) * 128; i < K / 4; i += Warps * 128) {
                const auto *words = src + i + lane;
                const auto bits = make_uint4(words[0], words[32], words[64], words[96]);
                __ppu_global_stwt_bulk_b32x4(destination + i * 4, bits);
            }
            scale = scales[int64_t(row) * scale_stride];
        } else {
            const auto *source = static_cast<const uint16_t *>(input) + int64_t(row) * K;
            const auto store = [&](int column, uint4 bits) {
                if constexpr (Stage::Padding >= 128 || Stage::PacketRows) {
                    __ppu_global_stwt_bulk_b32x4(destination + column, bits);
                } else {
                    auto *words = reinterpret_cast<uint32_t *>(destination + column) + lane;
                    words[0] = bits.x;
                    words[32] = bits.y;
                    words[64] = bits.z;
                    words[96] = bits.w;
                }
            };
            if constexpr (Warps == 4)
                scale = quantize_channelwise_row<K, 4, false, true>(source, maxima, store);
            else if constexpr (Warps == 2)
                scale = quantize_channelwise_row<K, 2, true>(source, maxima + threadIdx.x / 64 * 2, store);
            else
                scale = quantize_warp_row<K>(source, store);
        }
        if (threadIdx.x % (Warps * 32) == 0) {
            if constexpr (Stage::PacketRows)
                reinterpret_cast<float *>(base + int64_t(packed_rows) * K)[packet_row] = scale;
            else
                *reinterpret_cast<float *>(destination + K) = scale;
        }
    }
}

} // namespace deep_gemm::fp8_ag

#endif
