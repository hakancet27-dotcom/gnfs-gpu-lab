#include "gpu_ropt_sieve.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do {                                              \
    cudaError_t const err_ = (x);                                       \
    if (err_ != cudaSuccess) {                                          \
        fprintf(stderr, "gpu_ropt CUDA error %s at %s:%d\n",            \
                cudaGetErrorString(err_), __FILE__, __LINE__);          \
        abort();                                                        \
    }                                                                   \
} while (0)

namespace {

constexpr int BLOCK_THREADS = 256;
constexpr int SLICE_CELLS = 64;
constexpr int TILE_J = BLOCK_THREADS * SLICE_CELLS; /* 16384 int16_t cells */
constexpr int SLICE_STRIDE = SLICE_CELLS + 2;       /* +2 int16_t padding avoids bank conflicts */
constexpr int SMEM_CELLS = BLOCK_THREADS * SLICE_STRIDE; /* 16896 int16_t = 33792 B */
constexpr int MAX_TOPK = 32;

struct ThreadSieveCtx {
    cudaStream_t stream = nullptr;
    GpuSieveStride *d_strides = nullptr;
    int cap_strides = 0;
    GpuTopSlot *d_tile_top = nullptr;
    int cap_tile_top = 0;
    GpuSieveStride *h_pin_strides = nullptr;
    int cap_pin_strides = 0;
    GpuTopSlot *h_pin_top = nullptr;
    int cap_pin_top = 0;

    ~ThreadSieveCtx() {
        if (d_strides) cudaFree(d_strides);
        if (d_tile_top) cudaFree(d_tile_top);
        if (h_pin_strides) cudaFreeHost(h_pin_strides);
        if (h_pin_top) cudaFreeHost(h_pin_top);
        if (stream) cudaStreamDestroy(stream);
    }

    void ensure(int n_strides, int n_top_slots) {
        if (!stream)
            CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        if (n_strides > cap_strides) {
            if (d_strides) CUDA_CHECK(cudaFree(d_strides));
            cap_strides = std::max(n_strides, 8192);
            CUDA_CHECK(cudaMalloc(&d_strides, (size_t)cap_strides * sizeof(GpuSieveStride)));
        }
        if (n_strides > cap_pin_strides) {
            if (h_pin_strides) CUDA_CHECK(cudaFreeHost(h_pin_strides));
            cap_pin_strides = std::max(n_strides, 8192);
            CUDA_CHECK(cudaHostAlloc(&h_pin_strides,
                                     (size_t)cap_pin_strides * sizeof(GpuSieveStride),
                                     cudaHostAllocDefault));
        }
        if (n_top_slots > cap_tile_top) {
            if (d_tile_top) CUDA_CHECK(cudaFree(d_tile_top));
            cap_tile_top = std::max(n_top_slots, 32768);
            CUDA_CHECK(cudaMalloc(&d_tile_top, (size_t)cap_tile_top * sizeof(GpuTopSlot)));
        }
        if (n_top_slots > cap_pin_top) {
            if (h_pin_top) CUDA_CHECK(cudaFreeHost(h_pin_top));
            cap_pin_top = std::max(n_top_slots, 32768);
            CUDA_CHECK(cudaHostAlloc(&h_pin_top,
                                     (size_t)cap_pin_top * sizeof(GpuTopSlot),
                                     cudaHostAllocDefault));
        }
    }
};

__device__ __forceinline__ uint64_t pack_score_j(int32_t score, uint32_t j) {
    /* Unsigned ordering matches signed score ascending, then j ascending. */
    uint32_t const s_ord = static_cast<uint32_t>(score) ^ 0x80000000u;
    return (static_cast<uint64_t>(s_ord) << 32) | static_cast<uint64_t>(j);
}

__global__ void gpu_rootsieve_1d_tile_kernel(
    const GpuSieveStride * __restrict__ strides,
    int n_strides,
    uint32_t len_B,
    int16_t init_val,
    int top_k,
    GpuTopSlot * __restrict__ tile_top_out
) {
    __shared__ int16_t smem[SMEM_CELLS];
    __shared__ GpuSieveStride sh_str[BLOCK_THREADS];
    __shared__ uint64_t sh_red[BLOCK_THREADS];

    uint32_t const tid = threadIdx.x;
    uint32_t const tile_base = blockIdx.x * TILE_J;
    if (tile_base >= len_B) return;

    uint32_t const tile_end_incl = min(len_B - 1, tile_base + TILE_J - 1);
    uint32_t const lo = tile_base + tid * SLICE_CELLS;
    uint32_t const hi = (lo <= tile_end_incl) ? min(tile_end_incl, lo + SLICE_CELLS - 1) : 0;
    bool const active_slice = (lo <= tile_end_incl);
    uint32_t const slice_pad = tid * SLICE_STRIDE;

    /* 1. Initialize disjoint 64-cell slice to init_val */
    if (active_slice) {
        uint32_t const count = hi - lo + 1;
        for (uint32_t k = 0; k < count; ++k)
            smem[slice_pad + k] = init_val;
    }

    /* 2. Apply all strides staged in 256-entry batches (0 atomics!) */
    for (int base = 0; base < n_strides; base += BLOCK_THREADS) {
        int const rem = min(BLOCK_THREADS, n_strides - base);
        if ((int)tid < rem)
            sh_str[tid] = strides[base + tid];
        __syncthreads();

        if (active_slice) {
            for (int s = 0; s < rem; ++s) {
                GpuSieveStride const st = sh_str[s];
                if (lo <= st.j1 && hi >= st.j0) {
                    uint32_t pos = st.j0;
                    if (pos < lo) {
                        uint32_t const diff = lo - pos;
                        uint32_t const q = (diff + st.step - 1) / st.step;
                        pos += q * st.step;
                    }
                    uint32_t idx = slice_pad + (pos - lo);
                    int16_t const sub = st.sub;
                    uint32_t const step = st.step;
                    while (pos <= hi && pos <= st.j1) {
                        smem[idx] = static_cast<int16_t>(smem[idx] - sub);
                        pos += step;
                        idx += step;
                    }
                }
            }
        }
        __syncthreads();
    }

    /* 3. Extract exact Top-K smallest (score, j) in this tile via K min-reductions */
    uint32_t const tile_cells = tile_end_incl - tile_base + 1;
    int const n_extract = min(top_k, (int)tile_cells);
    uint64_t const SENTINEL = UINT64_MAX;

    uint32_t const slice_cnt = active_slice ? (hi - lo + 1) : 0;
    uint64_t local_min = SENTINEL;
    uint32_t local_best_k = 0;

    auto find_slice_min = [&]() {
        uint64_t best = SENTINEL;
        uint32_t bk = 0;
        for (uint32_t k = 0; k < slice_cnt; ++k) {
            int16_t v = smem[slice_pad + k];
            if (v == INT16_MAX) continue;
            uint64_t packed = pack_score_j((int32_t)v, lo + k);
            if (packed < best) {
                best = packed;
                bk = k;
            }
        }
        local_min = best;
        local_best_k = bk;
    };

    find_slice_min();

    GpuTopSlot *out = tile_top_out + (size_t)blockIdx.x * top_k;
    for (int pass = 0; pass < n_extract; ++pass) {
        sh_red[tid] = local_min;
        __syncthreads();

        for (int off = BLOCK_THREADS / 2; off > 0; off >>= 1) {
            if ((int)tid < off) {
                if (sh_red[tid + off] < sh_red[tid])
                    sh_red[tid] = sh_red[tid + off];
            }
            __syncthreads();
        }

        uint64_t const win = sh_red[0];
        if (tid == 0) {
            if (win == SENTINEL) {
                out[pass] = {INT32_MAX, UINT32_MAX};
            } else {
                int32_t const sc = static_cast<int32_t>(static_cast<uint32_t>(win >> 32) ^ 0x80000000u);
                uint32_t const jj = static_cast<uint32_t>(win & 0xffffffffu);
                out[pass] = {sc, jj};
            }
        }
        if (win != SENTINEL && local_min == win) {
            smem[slice_pad + local_best_k] = INT16_MAX;
            find_slice_min();
        }
        __syncthreads();
    }
    if (tid == 0) {
        for (int pass = n_extract; pass < top_k; ++pass)
            out[pass] = {INT32_MAX, UINT32_MAX};
    }
}

} // namespace

int gpu_rootsieve_1d_run(
    const GpuSieveStride *strides,
    int n_strides,
    uint32_t len_B,
    int16_t init_val,
    int top_k,
    GpuTopSlot *top_out
) {
    if (len_B == 0 || top_k <= 0) return 0;
    if (top_k > MAX_TOPK) top_k = MAX_TOPK;

    uint32_t const n_tiles = (len_B + TILE_J - 1) / TILE_J;
    int const total_tile_slots = (int)(n_tiles * (uint32_t)top_k);

    static thread_local ThreadSieveCtx ctx;
    ctx.ensure(std::max(n_strides, 1), total_tile_slots);

    if (n_strides > 0) {
        memcpy(ctx.h_pin_strides, strides, (size_t)n_strides * sizeof(GpuSieveStride));
        CUDA_CHECK(cudaMemcpyAsync(ctx.d_strides, ctx.h_pin_strides,
                                   (size_t)n_strides * sizeof(GpuSieveStride),
                                   cudaMemcpyHostToDevice, ctx.stream));
    }

    gpu_rootsieve_1d_tile_kernel<<<n_tiles, BLOCK_THREADS, 0, ctx.stream>>>(
        ctx.d_strides, n_strides, len_B, init_val, top_k, ctx.d_tile_top);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpyAsync(ctx.h_pin_top, ctx.d_tile_top,
                               (size_t)total_tile_slots * sizeof(GpuTopSlot),
                               cudaMemcpyDeviceToHost, ctx.stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

    int const valid_cap = std::min((int)len_B, top_k);
    if (n_tiles == 1) {
        int cnt = 0;
        for (int k = 0; k < valid_cap; ++k) {
            if (ctx.h_pin_top[k].j == UINT32_MAX) break;
            top_out[cnt++] = ctx.h_pin_top[k];
        }
        return cnt;
    }

    std::partial_sort(
        ctx.h_pin_top, ctx.h_pin_top + valid_cap, ctx.h_pin_top + total_tile_slots,
        [](const GpuTopSlot & a, const GpuTopSlot & b) {
            if (a.score != b.score) return a.score < b.score;
            return a.j < b.j;
        });
    int cnt = 0;
    for (int k = 0; k < valid_cap; ++k) {
        if (ctx.h_pin_top[k].j == UINT32_MAX) break;
        top_out[cnt++] = ctx.h_pin_top[k];
    }
    return cnt;
}
