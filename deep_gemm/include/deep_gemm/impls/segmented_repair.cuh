#pragma once
// Included after the existing exact K32 repair arithmetic is defined.
namespace deep_gemm::dense_fused {
// Flags are invocation-local bytes; A begins at an aligned allocation and
// every scan begins at a multiple of 64 rows. Never read past the last row.
__device__ __forceinline__ unsigned scan_a_flags(const uint8_t* flags,
                                                int first, int end) {
    unsigned bad = 0;
    for (int row = first + int(threadIdx.x) * 16; row < end; row += 128 * 16) {
        if (row + 16 <= end) {
            const uint4 word = *reinterpret_cast<const uint4*>(flags + row);
            bad |= word.x | word.y | word.z | word.w;
        } else {
            for (int tail = row; tail < end; ++tail) bad |= flags[tail];
        }
    }
    return bad;
}

__device__ void repair_segmented_vector_flags(BlockArgs p) {
    const int mt = (p.m + 63) / 64;
    const int rows_per_strip = ((mt + int(gridDim.y) - 1) / int(gridDim.y)) * 64;
    const int first = int(blockIdx.y) * rows_per_strip;
    const int end = min(first + rows_per_strip, p.m);
    const int n0 = int(blockIdx.x) * 64, tid = int(threadIdx.x);
    // B flags may be unaligned after the M-byte A prefix. Preserve the
    // generic per-row B check; no assumption about common metadata is needed.
    const bool unsafe_b = tid < 64 && p.unsafe_b[n0 + tid];
    const unsigned unsafe_a = scan_a_flags(p.unsafe_a, first, end);
    if (!__syncthreads_or(unsafe_b || unsafe_a)) return;
    for (int m0 = first; m0 < end; m0 += 64) {
        const unsigned tile_unsafe = scan_a_flags(p.unsafe_a, m0, min(m0 + 64, end));
        if (__syncthreads_or(unsafe_b || tile_unsafe))
            compute_tile<true, false, false, BF16>(p, m0, n0);
    }
}

// Each queue owns a residue class of logical 64x64 tiles. The host chooses
// a partition count coprime to N/64: successive M tiles in an exceptional
// B column then visit different queues instead of serializing in one CTA.
__device__ void collect_segmented_repairs(RepairQueueArgs q) {
    const BlockArgs p=q.original;int* queues=q.tasks;const int capacity=q.capacity;
    __shared__ int count;
    if(threadIdx.x==0)count=0;
    __syncthreads();
    const int nt=p.n/64,mt=(p.m+63)/64,partitions=int(gridDim.x);
    int* queue=queues+int64_t(blockIdx.x)*(capacity+1);
    for(int tile=int(blockIdx.x)+int(threadIdx.x)*partitions;
        tile<mt*nt;tile+=128*partitions) {
        const int m0=(tile/nt)*64,n0=(tile%nt)*64,end=min(m0+64,p.m);
        unsigned bad=0;
        // A flags begin at an aligned allocation and m0 is a multiple of64.
        // The last partial vector uses scalar bytes, so no OOB read occurs.
        for(int row=m0;row<end;row+=16) {
            if(row+16<=end) {
                const uint4 w=*reinterpret_cast<const uint4*>(p.unsafe_a+row);
                bad|=w.x|w.y|w.z|w.w;
            } else {
                for(int j=row;j<end;++j)bad|=p.unsafe_a[j];
            }
        }
        // Only the reblock producer may call this kernel. It writes the
        // same unsafe flag to all128 rows of a shared B scale block.
        bad|=p.unsafe_b[n0];
        if(bad)queue[atomicAdd(&count,1)]=tile;
    }
    __syncthreads();
    if(threadIdx.x==0)queue[capacity]=count;
}

__device__ void repair_segmented_queue(RepairQueueArgs q) {
    const BlockArgs p=q.original;const int* queues=q.tasks;const int capacity=q.capacity;
    const int* queue=queues+int64_t(blockIdx.x)*(capacity+1);
    const int count=queue[capacity],nt=p.n/64;
    for(int i=0;i<count;++i) {
        const int tile=queue[i];
        compute_tile<true,false,false,BF16>(p,(tile/nt)*64,(tile%nt)*64);
    }
}

} // namespace deep_gemm::dense_fused
