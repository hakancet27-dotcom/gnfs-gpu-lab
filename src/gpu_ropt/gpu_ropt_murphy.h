#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GPU_ROPT_MAX_DEG       7
#define GPU_ROPT_LIMBS         4
#define GPU_ROPT_ALPHA_PRIMES  303
#define GPU_ROPT_RAM_WORDS     10
#define GPU_ROPT_MURPHY_K      1000

struct GpuMurphyCand {
    int32_t  deg;
    uint8_t  too_wide;
    uint8_t  f_neg[GPU_ROPT_MAX_DEG + 1];
    uint8_t  _pad[3];
    uint64_t f_limbs[GPU_ROPT_MAX_DEG + 1][GPU_ROPT_LIMBS];
    double   f_d[GPU_ROPT_MAX_DEG + 1];
    double   g_d[2];
    double   skew;
};

struct GpuMurphyOut {
    double   alpha_unram;
    uint32_t ram_mask[GPU_ROPT_RAM_WORDS];
};

int gpu_ropt_alpha_batch(
    const GpuMurphyCand *cands,
    int n_cands,
    GpuMurphyOut *outs
);

int gpu_ropt_murphy_batch(
    const GpuMurphyCand *cands,
    const double *alpha_f_arr,
    int n_cands,
    double alpha_g,
    double Bf,
    double Bg,
    double area,
    double *murphy_E_out
);

const uint32_t *gpu_ropt_primes_le_2000(int *count_out);

#ifdef __cplusplus
}
#endif
