#include "gpu_ropt_murphy.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do {                                              \
    cudaError_t const err_ = (x);                                       \
    if (err_ != cudaSuccess) {                                          \
        fprintf(stderr, "gpu_ropt_murphy CUDA error %s at %s:%d\n",     \
                cudaGetErrorString(err_), __FILE__, __LINE__);          \
        abort();                                                        \
    }                                                                   \
} while (0)

namespace {

constexpr int MAX_ALPHA_BATCH = 32;
constexpr int ALPHA_THREADS   = 256;
constexpr int MURPHY_THREADS  = 256;
constexpr double MURPHY_PI    = 3.14159265358979324;

__constant__ uint32_t c_primes[GPU_ROPT_ALPHA_PRIMES];
__constant__ double   c_inv_pm1[GPU_ROPT_ALPHA_PRIMES];
__constant__ double   c_inv_p2m1[GPU_ROPT_ALPHA_PRIMES];
__constant__ double   c_logp[GPU_ROPT_ALPHA_PRIMES];
__constant__ double   c_cos[GPU_ROPT_MURPHY_K];
__constant__ double   c_sin[GPU_ROPT_MURPHY_K];
__constant__ double   c_rho[14][11] = {
    { .59453489206592253066, -.33333334045356381396, .55555549124525324224e-1, -.12345536626584334599e-1, .30864445307049269724e-2, -.82383544119364408582e-3, .22867526556051420719e-3, -.63554707267886054080e-4, .18727717457043009514e-4, -.73223168705152723341e-5, .21206262864513086463e-5 },
    { .13031956190159661490, -.11890697945147816983, .45224027972316855319e-1, -.97335515428611864000e-2, .20773419306178919493e-2, -.45596184871832967815e-3, .10336375145598596368e-3, -.23948090479838959902e-4, .58842414590359757174e-5, -.17744830412711835918e-5, .42395344408760226490e-6 },
    { .16229593252987041396e-1, -.18617080355889960242e-1, .98231465619823138710e-2, -.30890609038683816355e-2, .67860233545741575724e-3, -.13691972815251836202e-3, .27142792736320271161e-4, -.54020882619058856352e-5, .11184852221470961276e-5, -.26822513121459348050e-6, .53524419961799178404e-7 },
    { .13701177421087314589e-2, -.18032881447340571269e-2, .11344648599460666353e-2, -.44785452702335769551e-3, .12312893763747451118e-3, -.26025855424244979420e-4, .49439561514862370128e-5, -.89908455922138763242e-6, .16408096470458054605e-6, -.32859809253342863007e-7, .55954809519625267389e-8 },
    { .86018611204769414547e-4, -.12455615869107014099e-3, .87629281627689306328e-4, -.39688578340310188782e-4, .12884593599298603240e-4, -.31758435723373651519e-5, .63480088103905159169e-6, -.11347189099214240765e-6, .19390866486609035589e-7, -.34493644515794744033e-8, .52005397653635760845e-9 },
    { .42503555236283394611e-5, -.66168162622648216578e-5, .50451140426428793943e-5, -.25056278110193975867e-5, .90780066639285274491e-6, -.25409423435688445924e-6, .56994106166489666850e-7, -.10719440462879689904e-7, .18244728209885020524e-8, -.30691539036795813350e-9, .42848520313019466802e-10 },
    { .17178674964103956208e-6, -.28335703551339176870e-6, .23000575057461623263e-6, -.12233608702949464058e-6, .47877500071532198696e-7, -.14657787264925438894e-7, .36368896326425931590e-8, -.74970784803203153691e-9, .13390834297490308260e-9, -.22532330111335516039e-10, .30448478436493554124e-11 },
    { .58405695885954012372e-8, -.10105102932563601939e-7, .86312378192120507636e-8, -.48483948355429166070e-8, .20129738917787451004e-8, -.65800969013673567377e-9, .17591641970556292848e-9, -.39380340623747158286e-10, .75914903051312238224e-11, -.13345077002021028171e-11, .18138420114766605833e-12 },
    { .17063527516986966493e-9, -.30739839907061929947e-9, .27401311519313991860e-9, -.16103964872970941164e-9, .70152211692303181302e-10, -.24143747383189013980e-10, .68287507297199575436e-11, -.16282751120203734207e-11, .33676191519721199042e-12, -.63207992345353337190e-13, .88821884863349801119e-14 },
    { .43559526824795217852e-11, -.81254892374415436871e-11, .75124702775657186758e-11, -.45879032842537328635e-11, .20810226978994617073e-11, -.74742298793568571039e-12, .22118242218483402875e-12, -.55382747996458896000e-13, .12115887170289387926e-13, -.24203055184086403014e-14, .35552802442946562758e-15 },
    { .98476422850126247236e-13, -.18938924316092442150e-12, .18075811456452207443e-12, -.11411568337724330786e-12, .53590747173713771259e-13, -.19960825800354613327e-13, .61359753086709747219e-14, -.15991438833241030242e-14, .36598455644175594635e-15, -.76985111329665577357e-16, .11768795877242596285e-16 },
    { .19934633853036819003e-14, -.39390567960226078379e-14, .38665626810909948382e-14, -.25132152019284365490e-14, .12165850034414917031e-14, -.46768237317409899068e-15, .14856141016839901209e-15, -.40061895880500065473e-16, .95227478488277343487e-17, -.20899104913735568600e-17, .32985921210508602052e-18 },
    { .36468388101796492224e-16, -.73831973563371575758e-16, .74312671625965740134e-16, -.49570201041373844974e-16, .24648267921024808625e-16, -.97426560588907822003e-17, .31850597161723004412e-17, -.88485037859050841047e-18, .21736499712587315716e-18, -.49450337815428832609e-19, .80095079043879918725e-20 },
    { .60765098932992206115e-18, -.12575305192897762077e-17, .12946447870858888856e-17, -.88393035793877424780e-18, .45020754487871940709e-18, -.18241969586978266280e-18, .61176643040672211241e-19, -.17448851858831783538e-19, .44129951768989290506e-20, -.10359223715080577635e-20, .17147161493537144558e-21 }
};

static uint32_t h_primes[GPU_ROPT_ALPHA_PRIMES];
static std::once_flag g_init_flag;

static void init_murphy_constants() {
    std::vector<uint32_t> ps;
    for (uint32_t n = 2; n <= 2000; ++n) {
        bool ok = true;
        for (uint32_t d = 2; d * d <= n; ++d) {
            if (n % d == 0) { ok = false; break; }
        }
        if (ok) ps.push_back(n);
    }
    if ((int)ps.size() != GPU_ROPT_ALPHA_PRIMES) {
        fprintf(stderr, "Expected %d primes <= 2000, got %zu\n",
                GPU_ROPT_ALPHA_PRIMES, ps.size());
        abort();
    }
    double inv_pm1[GPU_ROPT_ALPHA_PRIMES];
    double inv_p2m1[GPU_ROPT_ALPHA_PRIMES];
    double logp[GPU_ROPT_ALPHA_PRIMES];
    for (int i = 0; i < GPU_ROPT_ALPHA_PRIMES; ++i) {
        h_primes[i] = ps[i];
        double pd = (double)ps[i];
        inv_pm1[i] = 1.0 / (pd - 1.0);
        inv_p2m1[i] = 1.0 / (pd * pd - 1.0);
        logp[i] = log(pd);
    }
    double hcos[GPU_ROPT_MURPHY_K], hsin[GPU_ROPT_MURPHY_K];
    for (int i = 0; i < GPU_ROPT_MURPHY_K; ++i) {
        double const ti = MURPHY_PI / (double)GPU_ROPT_MURPHY_K * ((double)i + 0.5);
        hcos[i] = cos(ti);
        hsin[i] = sin(ti);
    }
    CUDA_CHECK(cudaMemcpyToSymbol(c_primes, h_primes, sizeof(h_primes)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_inv_pm1, inv_pm1, sizeof(inv_pm1)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_inv_p2m1, inv_p2m1, sizeof(inv_p2m1)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_logp, logp, sizeof(logp)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_cos, hcos, sizeof(hcos)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_sin, hsin, sizeof(hsin)));
}

struct ThreadMurphyCtx {
    cudaStream_t stream = nullptr;
    GpuMurphyCand *d_cands = nullptr;
    double        *d_alpha_f = nullptr;
    double        *d_murphy_E = nullptr;
    GpuMurphyCand *h_pin_cands = nullptr;
    double        *h_pin_alpha_f = nullptr;
    double        *h_pin_E = nullptr;
    int cap = 0;

    ~ThreadMurphyCtx() {
        if (d_cands) cudaFree(d_cands);
        if (d_alpha_f) cudaFree(d_alpha_f);
        if (d_murphy_E) cudaFree(d_murphy_E);
        if (h_pin_cands) cudaFreeHost(h_pin_cands);
        if (h_pin_alpha_f) cudaFreeHost(h_pin_alpha_f);
        if (h_pin_E) cudaFreeHost(h_pin_E);
        if (stream) cudaStreamDestroy(stream);
    }

    void ensure(int n) {
        if (!stream)
            CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        if (n <= cap) return;
        if (d_cands) CUDA_CHECK(cudaFree(d_cands));
        if (d_alpha_f) CUDA_CHECK(cudaFree(d_alpha_f));
        if (d_murphy_E) CUDA_CHECK(cudaFree(d_murphy_E));
        if (h_pin_cands) CUDA_CHECK(cudaFreeHost(h_pin_cands));
        if (h_pin_alpha_f) CUDA_CHECK(cudaFreeHost(h_pin_alpha_f));
        if (h_pin_E) CUDA_CHECK(cudaFreeHost(h_pin_E));
        cap = std::max(n, 64);
        CUDA_CHECK(cudaMalloc(&d_cands, (size_t)cap * sizeof(GpuMurphyCand)));
        CUDA_CHECK(cudaMalloc(&d_alpha_f, (size_t)cap * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_murphy_E, (size_t)cap * sizeof(double)));
        CUDA_CHECK(cudaHostAlloc(&h_pin_cands, (size_t)cap * sizeof(GpuMurphyCand), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_pin_alpha_f, (size_t)cap * sizeof(double), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_pin_E, (size_t)cap * sizeof(double), cudaHostAllocDefault));
    }
};

__device__ __forceinline__ uint32_t reduce_256_mod_p(const uint64_t limbs[GPU_ROPT_LIMBS], uint8_t is_neg, uint32_t p) {
    uint64_t rem = 0;
    for (int i = GPU_ROPT_LIMBS - 1; i >= 0; --i) {
        uint64_t w = limbs[i];
        uint32_t hi = (uint32_t)(w >> 32);
        uint32_t lo = (uint32_t)(w & 0xffffffffULL);
        rem = ((rem << 32) | hi) % p;
        rem = ((rem << 32) | lo) % p;
    }
    uint32_t r = (uint32_t)rem;
    if (is_neg && r != 0) r = p - r;
    return r;
}

__device__ __forceinline__ uint32_t pow_mod_u32(uint32_t a, uint32_t e, uint32_t p) {
    uint64_t r = 1;
    uint64_t base = a % p;
    while (e) {
        if (e & 1u) r = (r * base) % p;
        base = (base * base) % p;
        e >>= 1;
    }
    return (uint32_t)r;
}

__device__ int poly_gcd_deg_modp_dev(const uint32_t *f, int d, uint32_t p) {
    uint32_t A[GPU_ROPT_MAX_DEG + 1];
    uint32_t B[GPU_ROPT_MAX_DEG + 1];
    int da = -1, db = -1;
    for (int i = 0; i <= d; ++i) {
        A[i] = f[i];
        if (A[i] != 0) da = i;
    }
    for (int i = 1; i <= d; ++i) {
        B[i - 1] = (uint32_t)(((uint64_t)i * A[i]) % p);
        if (B[i - 1] != 0) db = i - 1;
    }
    while (db >= 0) {
        uint32_t inv_b = pow_mod_u32(B[db], p - 2u, p);
        while (da >= db) {
            uint32_t q = (uint32_t)(((uint64_t)A[da] * inv_b) % p);
            for (int k = 0; k <= db; ++k) {
                uint32_t sub = (uint32_t)(((uint64_t)q * B[k]) % p);
                A[da - db + k] = (A[da - db + k] + p - sub) % p;
            }
            while (da >= 0 && A[da] == 0) --da;
        }
        for (int i = 0; i <= d; ++i) {
            uint32_t t = A[i]; A[i] = B[i]; B[i] = t;
        }
        int td = da; da = db; db = td;
    }
    return da;
}

__global__ void gpu_alpha_batch_kernel(
    const GpuMurphyCand * __restrict__ cands,
    int n_cands,
    double * __restrict__ out_terms,
    uint32_t * __restrict__ out_ram_mask
) {
    __shared__ uint32_t sh_f[MAX_ALPHA_BATCH][GPU_ROPT_MAX_DEG + 1];
    __shared__ int32_t  sh_d[MAX_ALPHA_BATCH];
    __shared__ uint8_t  sh_ram[MAX_ALPHA_BATCH];
    __shared__ uint32_t sh_red[8];

    int const p_idx = blockIdx.x;
    uint32_t const p = c_primes[p_idx];
    uint32_t const tid = threadIdx.x;

    if ((int)tid < n_cands) {
        const GpuMurphyCand & cd = cands[tid];
        int const deg = cd.deg;
        sh_d[tid] = deg;
        if (cd.too_wide || deg < 2 || deg > GPU_ROPT_MAX_DEG) {
            sh_ram[tid] = 1;
        } else {
            for (int k = 0; k <= deg; ++k) {
                sh_f[tid][k] = reduce_256_mod_p(cd.f_limbs[k], cd.f_neg[k], p);
            }
            bool ram = (sh_f[tid][deg] == 0 && sh_f[tid][deg - 1] == 0) ||
                       (poly_gcd_deg_modp_dev(sh_f[tid], deg, p) > 0);
            sh_ram[tid] = ram ? 1 : 0;
        }
    }
    __syncthreads();

    uint32_t local_e[MAX_ALPHA_BATCH];
    for (int c = 0; c < n_cands; ++c) local_e[c] = 0;

    for (uint32_t x = tid; x < p; x += ALPHA_THREADS) {
        for (int c = 0; c < n_cands; ++c) {
            if (sh_ram[c]) continue;
            int const deg = sh_d[c];
            uint64_t val = sh_f[c][deg];
            for (int k = deg - 1; k >= 0; --k) {
                val = val * x + sh_f[c][k];
                if ((deg - k) % 3 == 0 && k > 0) val %= p;
            }
            if ((val % p) == 0) local_e[c]++;
        }
    }

    for (int c = 0; c < n_cands; ++c) {
        uint32_t v = local_e[c];
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, off);
        if ((tid & 31u) == 0) sh_red[tid >> 5] = v;
        __syncthreads();
        if (tid < 8u) {
            uint32_t s = sh_red[tid];
            s += __shfl_down_sync(0xffu, s, 4);
            s += __shfl_down_sync(0xffu, s, 2);
            s += __shfl_down_sync(0xffu, s, 1);
            if (tid == 0) {
                if (sh_ram[c]) {
                    out_terms[c * GPU_ROPT_ALPHA_PRIMES + p_idx] = 0.0;
                    atomicOr(&out_ram_mask[c * GPU_ROPT_RAM_WORDS + (p_idx >> 5)],
                             1u << (p_idx & 31));
                } else {
                    uint32_t e = s;
                    if (sh_f[c][sh_d[c]] == 0) e++;
                    double const pd = (double)p;
                    double const avg_v = (pd * (double)e) * c_inv_p2m1[p_idx];
                    out_terms[c * GPU_ROPT_ALPHA_PRIMES + p_idx] =
                        (c_inv_pm1[p_idx] - avg_v) * c_logp[p_idx];
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ double dickman_rho_dev(double x) {
    if (x < 0.0) return 0.0;
    if (x <= 1.0) return 1.0;
    if (x <= 15.0) {
        int idx = (int)ceil(x) - 2;
        if (idx < 0) idx = 0;
        if (idx > 13) idx = 13;
        double const shift = (double)(2 * idx + 3);
        double const t = 2.0 * x - shift;
        double acc = c_rho[idx][10];
        #pragma unroll
        for (int k = 9; k >= 0; --k)
            acc = acc * t + c_rho[idx][k];
        return acc;
    }
    return 0.0332357434363490 * pow(x, -x);
}

__global__ void gpu_murphy_quad_kernel(
    const GpuMurphyCand * __restrict__ cands,
    const double * __restrict__ alpha_f_arr,
    int n_cands,
    double alpha_g,
    double one_over_logBf,
    double one_over_logBg,
    double area,
    double * __restrict__ murphy_E_out
) {
    __shared__ double sh_fd[GPU_ROPT_MAX_DEG + 1];
    __shared__ double sh_gd[2];
    __shared__ int32_t sh_deg;
    __shared__ double sh_x, sh_y, sh_alpha_f;
    __shared__ double sh_red[8];

    int const c = blockIdx.x;
    if (c >= n_cands) return;
    int const tid = threadIdx.x;

    if (tid == 0) {
        const GpuMurphyCand & cd = cands[c];
        sh_deg = cd.deg;
        for (int k = 0; k <= cd.deg; ++k) sh_fd[k] = cd.f_d[k];
        sh_gd[0] = cd.g_d[0];
        sh_gd[1] = cd.g_d[1];
        sh_x = sqrt(area * cd.skew);
        sh_y = sqrt(area / cd.skew);
        sh_alpha_f = alpha_f_arr[c];
    }
    __syncthreads();

    int const deg = sh_deg;
    double const x = sh_x;
    double const y = sh_y;
    double const alpha_f = sh_alpha_f;

    double sum = 0.0;
    for (int i = tid; i < GPU_ROPT_MURPHY_K; i += MURPHY_THREADS) {
        double const xi = x * c_cos[i];
        double const yi = y * c_sin[i];

        double sf = sh_fd[deg];
        double py = yi;
        for (int k = deg - 1; k >= 0; --k) {
            sf = sf * xi + py * sh_fd[k];
            if (k) py *= yi;
        }
        double const sg = sh_gd[1] * xi + yi * sh_gd[0];

        double const vf = (log(fabs(sf)) + alpha_f) * one_over_logBf;
        double const vg = (log(fabs(sg)) + alpha_g) * one_over_logBg;
        sum += dickman_rho_dev(vf) * dickman_rho_dev(vg);
    }

    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    if ((tid & 31) == 0) sh_red[tid >> 5] = sum;
    __syncthreads();

    if (tid < 8) {
        double s = sh_red[tid];
        s += __shfl_down_sync(0xffu, s, 4);
        s += __shfl_down_sync(0xffu, s, 2);
        s += __shfl_down_sync(0xffu, s, 1);
        if (tid == 0) murphy_E_out[c] = s / (double)GPU_ROPT_MURPHY_K;
    }
}

struct ThreadAlphaScratch {
    double   *d_terms = nullptr;
    uint32_t *d_ram = nullptr;
    double   *h_pin_terms = nullptr;
    uint32_t *h_pin_ram = nullptr;
    int cap = 0;

    ~ThreadAlphaScratch() {
        if (d_terms) cudaFree(d_terms);
        if (d_ram) cudaFree(d_ram);
        if (h_pin_terms) cudaFreeHost(h_pin_terms);
        if (h_pin_ram) cudaFreeHost(h_pin_ram);
    }

    void ensure(int n) {
        if (n <= cap) return;
        if (d_terms) CUDA_CHECK(cudaFree(d_terms));
        if (d_ram) CUDA_CHECK(cudaFree(d_ram));
        if (h_pin_terms) CUDA_CHECK(cudaFreeHost(h_pin_terms));
        if (h_pin_ram) CUDA_CHECK(cudaFreeHost(h_pin_ram));
        cap = std::max(n, MAX_ALPHA_BATCH);
        CUDA_CHECK(cudaMalloc(&d_terms, (size_t)cap * GPU_ROPT_ALPHA_PRIMES * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_ram, (size_t)cap * GPU_ROPT_RAM_WORDS * sizeof(uint32_t)));
        CUDA_CHECK(cudaHostAlloc(&h_pin_terms, (size_t)cap * GPU_ROPT_ALPHA_PRIMES * sizeof(double), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_pin_ram, (size_t)cap * GPU_ROPT_RAM_WORDS * sizeof(uint32_t), cudaHostAllocDefault));
    }
};

} // namespace

const uint32_t *gpu_ropt_primes_le_2000(int *count_out) {
    std::call_once(g_init_flag, init_murphy_constants);
    if (count_out) *count_out = GPU_ROPT_ALPHA_PRIMES;
    return h_primes;
}

int gpu_ropt_alpha_batch(
    const GpuMurphyCand *cands,
    int n_cands,
    GpuMurphyOut *outs
) {
    if (n_cands <= 0) return 0;
    std::call_once(g_init_flag, init_murphy_constants);

    static thread_local ThreadMurphyCtx ctx;
    static thread_local ThreadAlphaScratch scratch;
    ctx.ensure(MAX_ALPHA_BATCH);
    scratch.ensure(MAX_ALPHA_BATCH);

    for (int off = 0; off < n_cands; off += MAX_ALPHA_BATCH) {
        int const cur = std::min(MAX_ALPHA_BATCH, n_cands - off);
        memcpy(ctx.h_pin_cands, cands + off, (size_t)cur * sizeof(GpuMurphyCand));
        CUDA_CHECK(cudaMemcpyAsync(ctx.d_cands, ctx.h_pin_cands,
                                   (size_t)cur * sizeof(GpuMurphyCand),
                                   cudaMemcpyHostToDevice, ctx.stream));
        CUDA_CHECK(cudaMemsetAsync(scratch.d_ram, 0,
                                   (size_t)cur * GPU_ROPT_RAM_WORDS * sizeof(uint32_t),
                                   ctx.stream));

        gpu_alpha_batch_kernel<<<GPU_ROPT_ALPHA_PRIMES, ALPHA_THREADS, 0, ctx.stream>>>(
            ctx.d_cands, cur, scratch.d_terms, scratch.d_ram);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpyAsync(scratch.h_pin_terms, scratch.d_terms,
                                   (size_t)cur * GPU_ROPT_ALPHA_PRIMES * sizeof(double),
                                   cudaMemcpyDeviceToHost, ctx.stream));
        CUDA_CHECK(cudaMemcpyAsync(scratch.h_pin_ram, scratch.d_ram,
                                   (size_t)cur * GPU_ROPT_RAM_WORDS * sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, ctx.stream));
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

        for (int c = 0; c < cur; ++c) {
            double acc = 0.0;
            const double *tp = scratch.h_pin_terms + (size_t)c * GPU_ROPT_ALPHA_PRIMES;
            for (int p_idx = 0; p_idx < GPU_ROPT_ALPHA_PRIMES; ++p_idx)
                acc += tp[p_idx];
            outs[off + c].alpha_unram = acc;
            memcpy(outs[off + c].ram_mask,
                   scratch.h_pin_ram + (size_t)c * GPU_ROPT_RAM_WORDS,
                   GPU_ROPT_RAM_WORDS * sizeof(uint32_t));
        }
    }
    return 0;
}

int gpu_ropt_murphy_batch(
    const GpuMurphyCand *cands,
    const double *alpha_f_arr,
    int n_cands,
    double alpha_g,
    double Bf,
    double Bg,
    double area,
    double *murphy_E_out
) {
    if (n_cands <= 0) return 0;
    std::call_once(g_init_flag, init_murphy_constants);

    static thread_local ThreadMurphyCtx ctx;
    ctx.ensure(n_cands);

    memcpy(ctx.h_pin_cands, cands, (size_t)n_cands * sizeof(GpuMurphyCand));
    memcpy(ctx.h_pin_alpha_f, alpha_f_arr, (size_t)n_cands * sizeof(double));
    CUDA_CHECK(cudaMemcpyAsync(ctx.d_cands, ctx.h_pin_cands,
                               (size_t)n_cands * sizeof(GpuMurphyCand),
                               cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(ctx.d_alpha_f, ctx.h_pin_alpha_f,
                               (size_t)n_cands * sizeof(double),
                               cudaMemcpyHostToDevice, ctx.stream));

    double const one_over_logBf = 1.0 / log(Bf);
    double const one_over_logBg = 1.0 / log(Bg);

    gpu_murphy_quad_kernel<<<n_cands, MURPHY_THREADS, 0, ctx.stream>>>(
        ctx.d_cands, ctx.d_alpha_f, n_cands, alpha_g,
        one_over_logBf, one_over_logBg, area, ctx.d_murphy_E);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpyAsync(ctx.h_pin_E, ctx.d_murphy_E,
                               (size_t)n_cands * sizeof(double),
                               cudaMemcpyDeviceToHost, ctx.stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

    memcpy(murphy_E_out, ctx.h_pin_E, (size_t)n_cands * sizeof(double));
    return 0;
}
