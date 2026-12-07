#ifndef GPU_ROPT_SIEVE_H
#define GPU_ROPT_SIEVE_H

#include <cstdint>

struct GpuSieveStride {
    uint32_t j0;
    uint32_t j1;   /* inclusive upper bound inside [0, len_B - 1] */
    uint32_t step;
    int16_t sub;
    int16_t pad;
};

struct GpuTopSlot {
    int32_t score;
    uint32_t j;
};

/* Run 1D GPU root-sieve over [0, len_B - 1] for len_A == 1 using the
 * caller thread's dedicated CUDA stream and buffers.
 * Returns top_out populated with up to top_k smallest (score, j) slots
 * across the whole array, ordered by (score asc, j asc).
 * Returns count of valid slots written (<= top_k). */
int gpu_rootsieve_1d_run(
    const GpuSieveStride *strides,
    int n_strides,
    uint32_t len_B,
    int16_t init_val,
    int top_k,
    GpuTopSlot *top_out
);

#endif /* GPU_ROPT_SIEVE_H */
