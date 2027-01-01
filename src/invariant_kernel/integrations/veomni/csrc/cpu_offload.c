// Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
// SPDX-License-Identifier: MIT

/* Shared scalar primitives, TLS scratch buffers, and pack_cpu_shards_batch live once below;
 * element-wise kernels (AdamW, stochastic rounding, FP8 quant, copy/add) are cross-backend 0-ULP
 * bit-exact across IK_HAS_AVX512 and portable C99, while *_sum_sq reductions keep per-host
 * determinism (AVX-512 retains FP32 lane accumulation for B200 zero-drift; C99 uses FP64).
 */

#include <math.h>
#include <omp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#define IK_HAS_AVX512 1
#else
#define IK_HAS_AVX512 0
#endif

/* ---- Shared bit-exact scalar primitives & per-thread scratch ---- */

static inline float _bf16_to_f32_scalar(uint16_t x) {
    uint32_t u = ((uint32_t)x) << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t _f32_to_bf16_rn_scalar(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    uint32_t rb = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + rb) >> 16);
}

static inline void _f32_to_bf16_sr_pair_scalar(
    uint16_t* dst_m, float fm,
    uint16_t* dst_v, float fv,
    int64_t idx64, uint32_t seed
) {
    uint32_t idx = (uint32_t)idx64 ^ (uint32_t)((uint64_t)idx64 >> 32);
    uint32_t h = (idx ^ seed) * 0x9E3779B1u;
    h ^= (h >> 15);
    uint32_t um, uv;
    __builtin_memcpy(&um, &fm, 4);
    __builtin_memcpy(&uv, &fv, 4);
    if ((um & 0x7F800000u) != 0x7F800000u) um += (h & 0xFFFFu);
    if ((uv & 0x7F800000u) != 0x7F800000u) uv += (h >> 16);
    *dst_m = (uint16_t)(um >> 16);
    *dst_v = (uint16_t)(uv >> 16);
}

static __thread uint16_t* _tls_fp8_strip = NULL;
static __thread size_t _tls_fp8_strip_cap = 0;

static inline uint16_t* _get_tls_fp8_strip(size_t need_elems) {
    if (_tls_fp8_strip_cap < need_elems) {
        if (_tls_fp8_strip != NULL) {
            free(_tls_fp8_strip);
            _tls_fp8_strip = NULL;
            _tls_fp8_strip_cap = 0;
        }
        if (need_elems > (SIZE_MAX / sizeof(uint16_t))) return NULL;
        void* ptr = NULL;
        if (posix_memalign(&ptr, 64, need_elems * sizeof(uint16_t)) != 0) ptr = NULL;
        _tls_fp8_strip = (uint16_t*)ptr;
        _tls_fp8_strip_cap = (_tls_fp8_strip != NULL) ? need_elems : 0;
    }
    return _tls_fp8_strip;
}

#if IK_HAS_AVX512

static inline __m512 _bf16_to_f32_512(const uint16_t* ptr) {
    __m256i v16 = _mm256_loadu_si256((const __m256i*)ptr);
    __m512i v32 = _mm512_cvtepu16_epi32(v16);
    return _mm512_castsi512_ps(_mm512_slli_epi32(v32, 16));
}

static inline void _f32_to_bf16_sr_pair_vals_512(
    __m512 vm, __m512 vv,
    __m512i idx_vec, __m512i seed_vec,
    __m256i* out_m, __m256i* out_v
) {
    /* Exact 0-ULP match with _f32_to_bf16_sr_pair_512 returning registers for NT streaming stores. */
    __m512i h = _mm512_xor_si512(idx_vec, seed_vec);
    h = _mm512_mullo_epi32(h, _mm512_set1_epi32((int)0x9E3779B1u));
    h = _mm512_xor_si512(h, _mm512_srli_epi32(h, 15));

    __m512i rnd_m = _mm512_and_si512(h, _mm512_set1_epi32(0xFFFF));
    __m512i rnd_v = _mm512_srli_epi32(h, 16);
    __m512i exp_mask = _mm512_set1_epi32(0x7F800000);

    __m512i um = _mm512_castps_si512(vm);
    __mmask16 fin_m = _mm512_cmpneq_epi32_mask(_mm512_and_si512(um, exp_mask), exp_mask);
    __m512i am = _mm512_mask_add_epi32(um, fin_m, um, rnd_m);
    *out_m = _mm512_cvtepi32_epi16(_mm512_srli_epi32(am, 16));

    __m512i uv = _mm512_castps_si512(vv);
    __mmask16 fin_v = _mm512_cmpneq_epi32_mask(_mm512_and_si512(uv, exp_mask), exp_mask);
    __m512i av = _mm512_mask_add_epi32(uv, fin_v, uv, rnd_v);
    *out_v = _mm512_cvtepi32_epi16(_mm512_srli_epi32(av, 16));
}

static inline void _f32_to_bf16_sr_pair_512(
    uint16_t* dst_m, __m512 vm,
    uint16_t* dst_v, __m512 vv,
    __m512i idx_vec, __m512i seed_vec
) {
    __m256i om, ov;
    _f32_to_bf16_sr_pair_vals_512(vm, vv, idx_vec, seed_vec, &om, &ov);
    _mm256_storeu_si256((__m256i*)dst_m, om);
    _mm256_storeu_si256((__m256i*)dst_v, ov);
}

void adamw_f32p_bf16g_f32mv(
    float* __restrict__ p,
    const uint16_t* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    int64_t n,
    float lr, float beta1, float beta2, float wd, float eps,
    float bc1_inv, float bc2_inv_sqrt, float grad_scale, int maximize,
    int num_threads
) {
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;
    const float step_size = lr * bc1_inv;
    const float wd_scale = 1.0f - lr * wd;
    const float eff_gs = maximize ? -grad_scale : grad_scale;
    const int do_gs = (eff_gs != 1.0f);
    const int64_t n_vec = n & ~15LL;

    #pragma omp parallel num_threads(num_threads) if(n >= 16384 && num_threads > 1)
    {
        const __m512 v_b1 = _mm512_set1_ps(beta1);
        const __m512 v_1mb1 = _mm512_set1_ps(one_minus_b1);
        const __m512 v_b2 = _mm512_set1_ps(beta2);
        const __m512 v_1mb2 = _mm512_set1_ps(one_minus_b2);
        const __m512 v_ss = _mm512_set1_ps(step_size);
        const __m512 v_wd = _mm512_set1_ps(wd_scale);
        const __m512 v_bc2s = _mm512_set1_ps(bc2_inv_sqrt);
        const __m512 v_eps = _mm512_set1_ps(eps);
        const __m512 v_gs = _mm512_set1_ps(eff_gs);

        #pragma omp for schedule(static)
        for (int64_t i = 0; i < n_vec; i += 16) {
            __m512 vp = _mm512_loadu_ps(p + i);
            __m512 vg = _bf16_to_f32_512(g + i);
            if (do_gs) vg = _mm512_mul_ps(vg, v_gs);
            __m512 vm = _mm512_loadu_ps(m + i);
            __m512 vv = _mm512_loadu_ps(v + i);

            vp = _mm512_mul_ps(vp, v_wd);
            vm = _mm512_fmadd_ps(v_1mb1, vg, _mm512_mul_ps(v_b1, vm));
            vv = _mm512_fmadd_ps(v_1mb2, _mm512_mul_ps(vg, vg), _mm512_mul_ps(v_b2, vv));
            __m512 denom = _mm512_fmadd_ps(_mm512_sqrt_ps(vv), v_bc2s, v_eps);
            vp = _mm512_fnmadd_ps(v_ss, _mm512_div_ps(vm, denom), vp);

            _mm512_storeu_ps(p + i, vp);
            _mm512_storeu_ps(m + i, vm);
            _mm512_storeu_ps(v + i, vv);
        }
    }
    for (int64_t i = n_vec; i < n; ++i) {
        float gf = _bf16_to_f32_scalar(g[i]);
        if (do_gs) gf *= eff_gs;
        float pf = p[i] * wd_scale;
        float mf = fmaf(one_minus_b1, gf, beta1 * m[i]);
        float vf = fmaf(one_minus_b2, gf * gf, beta2 * v[i]);
        float denom = fmaf(sqrtf(vf), bc2_inv_sqrt, eps);
        p[i] = fmaf(-step_size, mf / denom, pf);
        m[i] = mf;
        v[i] = vf;
    }
}

/* Single-pass AVX-512 FP32 p, BF16/FP32 g, BF16 m/v with deterministic SR (18–20 B/param). */
void adamw_f32p_bf16mv_sr(
    float* __restrict__ p,
    const void* __restrict__ g_raw,
    uint16_t* __restrict__ m,
    uint16_t* __restrict__ v,
    int64_t n,
    int g_is_bf16,
    float lr, float beta1, float beta2, float wd, float eps,
    float bc1_inv, float bc2_inv_sqrt, float grad_scale, int maximize,
    uint32_t seed, int num_threads
) {
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;
    const float step_size = lr * bc1_inv;
    const float wd_scale = 1.0f - lr * wd;
    const float eff_gs = maximize ? -grad_scale : grad_scale;
    const int do_gs = (eff_gs != 1.0f);
    const int64_t n_vec = n & ~15LL;
    const uint16_t* g_bf = (const uint16_t*)g_raw;
    const float* g_f32 = (const float*)g_raw;

    #pragma omp parallel num_threads(num_threads) if(n >= 16384 && num_threads > 1)
    {
        const __m512 v_b1 = _mm512_set1_ps(beta1);
        const __m512 v_1mb1 = _mm512_set1_ps(one_minus_b1);
        const __m512 v_b2 = _mm512_set1_ps(beta2);
        const __m512 v_1mb2 = _mm512_set1_ps(one_minus_b2);
        const __m512 v_ss = _mm512_set1_ps(step_size);
        const __m512 v_wd = _mm512_set1_ps(wd_scale);
        const __m512 v_bc2s = _mm512_set1_ps(bc2_inv_sqrt);
        const __m512 v_eps = _mm512_set1_ps(eps);
        const __m512 v_gs = _mm512_set1_ps(eff_gs);
        const __m512i lane_offs = _mm512_set_epi32(
            15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
        );
        const __m512i seed_vec = _mm512_set1_epi32((int)seed);

        if (g_is_bf16) {
            #pragma omp for schedule(static)
            for (int64_t i = 0; i < n_vec; i += 16) {
                __m512 vp = _mm512_loadu_ps(p + i);
                __m512 vg = _bf16_to_f32_512(g_bf + i);
                if (do_gs) vg = _mm512_mul_ps(vg, v_gs);
                __m512 vm = _bf16_to_f32_512(m + i);
                __m512 vv = _bf16_to_f32_512(v + i);

                vp = _mm512_mul_ps(vp, v_wd);
                vm = _mm512_fmadd_ps(v_1mb1, vg, _mm512_mul_ps(v_b1, vm));
                vv = _mm512_fmadd_ps(v_1mb2, _mm512_mul_ps(vg, vg), _mm512_mul_ps(v_b2, vv));
                __m512 denom = _mm512_fmadd_ps(_mm512_sqrt_ps(vv), v_bc2s, v_eps);
                vp = _mm512_fnmadd_ps(v_ss, _mm512_div_ps(vm, denom), vp);

                _mm512_storeu_ps(p + i, vp);
                uint32_t hi = (uint32_t)((uint64_t)i >> 32);
                __m512i idx = _mm512_xor_si512(
                    _mm512_add_epi32(_mm512_set1_epi32((int)(uint32_t)i), lane_offs),
                    _mm512_set1_epi32((int)hi)
                );
                _f32_to_bf16_sr_pair_512(m + i, vm, v + i, vv, idx, seed_vec);
            }
        } else {
            #pragma omp for schedule(static)
            for (int64_t i = 0; i < n_vec; i += 16) {
                __m512 vp = _mm512_loadu_ps(p + i);
                __m512 vg = _mm512_loadu_ps(g_f32 + i);
                if (do_gs) vg = _mm512_mul_ps(vg, v_gs);
                __m512 vm = _bf16_to_f32_512(m + i);
                __m512 vv = _bf16_to_f32_512(v + i);

                vp = _mm512_mul_ps(vp, v_wd);
                vm = _mm512_fmadd_ps(v_1mb1, vg, _mm512_mul_ps(v_b1, vm));
                vv = _mm512_fmadd_ps(v_1mb2, _mm512_mul_ps(vg, vg), _mm512_mul_ps(v_b2, vv));
                __m512 denom = _mm512_fmadd_ps(_mm512_sqrt_ps(vv), v_bc2s, v_eps);
                vp = _mm512_fnmadd_ps(v_ss, _mm512_div_ps(vm, denom), vp);

                _mm512_storeu_ps(p + i, vp);
                uint32_t hi = (uint32_t)((uint64_t)i >> 32);
                __m512i idx = _mm512_xor_si512(
                    _mm512_add_epi32(_mm512_set1_epi32((int)(uint32_t)i), lane_offs),
                    _mm512_set1_epi32((int)hi)
                );
                _f32_to_bf16_sr_pair_512(m + i, vm, v + i, vv, idx, seed_vec);
            }
        }
    }
    for (int64_t i = n_vec; i < n; ++i) {
        float gf = g_is_bf16 ? _bf16_to_f32_scalar(g_bf[i]) : g_f32[i];
        if (do_gs) gf *= eff_gs;
        float pf = p[i] * wd_scale;
        float mf = fmaf(one_minus_b1, gf, beta1 * _bf16_to_f32_scalar(m[i]));
        float vf = fmaf(one_minus_b2, gf * gf, beta2 * _bf16_to_f32_scalar(v[i]));
        float denom = fmaf(sqrtf(vf), bc2_inv_sqrt, eps);
        p[i] = fmaf(-step_size, mf / denom, pf);
        _f32_to_bf16_sr_pair_scalar(m + i, mf, v + i, vf, i, seed);
    }
}

/* Fast AVX-512 BF16 L2 sum-of-squares with FP64 cross-lane/cross-thread reduction. */
double bf16_sum_sq(const uint16_t* __restrict__ g, int64_t n, int num_threads) {
    double total = 0.0;
    const int64_t n_vec = n & ~15LL;
    #pragma omp parallel num_threads(num_threads) if(n >= 32768 && num_threads > 1) reduction(+:total)
    {
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        #pragma omp for schedule(static)
        for (int64_t i = 0; i < n_vec; i += 32) {
            __m512 v0 = _bf16_to_f32_512(g + i);
            acc0 = _mm512_fmadd_ps(v0, v0, acc0);
            if (i + 16 < n_vec) {
                __m512 v1 = _bf16_to_f32_512(g + i + 16);
                acc1 = _mm512_fmadd_ps(v1, v1, acc1);
            }
        }
        float tmp[16];
        _mm512_storeu_ps(tmp, _mm512_add_ps(acc0, acc1));
        double local_sum = 0.0;
        for (int k = 0; k < 16; ++k) local_sum += (double)tmp[k];
        total += local_sum;
    }
    for (int64_t i = n_vec; i < n; ++i) {
        double v = (double)_bf16_to_f32_scalar(g[i]);
        total += v * v;
    }
    return total;
}

/* Aligned non-temporal AVX-512 streaming BF16 memcpy (avoids RFO on fresh MB1 grads). */
void bf16_copy_nt(uint16_t* __restrict__ dst, const uint16_t* __restrict__ src, int64_t n, int num_threads) {
    if (n <= 0) return;
    int64_t start = 0;
    while (start < n && (((uintptr_t)(dst + start)) & 63u) != 0) {
        dst[start] = src[start];
        ++start;
    }
    int64_t rem = n - start;
    int64_t n_vec = start + (rem & ~31LL);
    if (n_vec > start) {
        #pragma omp parallel num_threads(num_threads) if((n_vec - start) >= 65536 && num_threads > 1)
        {
            #pragma omp for schedule(static) nowait
            for (int64_t i = start; i < n_vec; i += 32) {
                __m512i v = _mm512_loadu_si512((const void*)(src + i));
                _mm512_stream_si512((void*)(dst + i), v);
            }
            _mm_sfence();
        }
    }
    for (int64_t i = n_vec; i < n; ++i) {
        dst[i] = src[i];
    }
}

/* Fused non-temporal BF16 copy + exact L2 sum-of-squares (0 extra DRAM reads). */
double bf16_copy_nt_sum_sq(
    uint16_t* __restrict__ dst,
    const uint16_t* __restrict__ src,
    int64_t n,
    int num_threads
) {
    if (n <= 0) return 0.0;
    double total = 0.0;
    int64_t start = 0;
    while (start < n && (((uintptr_t)(dst + start)) & 63u) != 0) {
        uint16_t b = src[start];
        dst[start] = b;
        double v = (double)_bf16_to_f32_scalar(b);
        total += v * v;
        ++start;
    }
    int64_t rem = n - start;
    int64_t n_vec = start + (rem & ~31LL);
    if (n_vec > start) {
        #pragma omp parallel num_threads(num_threads) if((n_vec - start) >= 65536 && num_threads > 1) reduction(+:total)
        {
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            #pragma omp for schedule(static) nowait
            for (int64_t i = start; i < n_vec; i += 32) {
                __m512i v = _mm512_loadu_si512((const void*)(src + i));
                _mm512_stream_si512((void*)(dst + i), v);
                __m512 f0 = _mm512_castsi512_ps(
                    _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(v)), 16)
                );
                __m512 f1 = _mm512_castsi512_ps(
                    _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(v, 1)), 16)
                );
                acc0 = _mm512_fmadd_ps(f0, f0, acc0);
                acc1 = _mm512_fmadd_ps(f1, f1, acc1);
            }
            _mm_sfence();
            float tmp[16];
            _mm512_storeu_ps(tmp, _mm512_add_ps(acc0, acc1));
            double local_sum = 0.0;
            for (int k = 0; k < 16; ++k) local_sum += (double)tmp[k];
            total += local_sum;
        }
    }
    for (int64_t i = n_vec; i < n; ++i) {
        uint16_t b = src[i];
        dst[i] = b;
        double v = (double)_bf16_to_f32_scalar(b);
        total += v * v;
    }
    return total;
}

/* Single-pass exact 0-ULP MB2 promotion: dst_f32[i] = f32(prev_bf16[i]) + f32(src_bf16[i]). */
void bf16_pair_add_to_f32(
    float* __restrict__ dst,
    const uint16_t* __restrict__ prev,
    const uint16_t* __restrict__ src,
    int64_t n,
    int num_threads
) {
    if (n <= 0) return;
    int64_t start = 0;
    while (start < n && (((uintptr_t)(dst + start)) & 63u) != 0) {
        dst[start] = _bf16_to_f32_scalar(prev[start]) + _bf16_to_f32_scalar(src[start]);
        ++start;
    }
    int64_t rem = n - start;
    int64_t n_vec = start + (rem & ~15LL);
    if (n_vec > start) {
        #pragma omp parallel num_threads(num_threads) if((n_vec - start) >= 32768 && num_threads > 1)
        {
            #pragma omp for schedule(static) nowait
            for (int64_t i = start; i < n_vec; i += 16) {
                __m512 s = _mm512_add_ps(_bf16_to_f32_512(prev + i), _bf16_to_f32_512(src + i));
                _mm512_stream_ps(dst + i, s);
            }
            _mm_sfence();
        }
    }
    for (int64_t i = n_vec; i < n; ++i) {
        dst[i] = _bf16_to_f32_scalar(prev[i]) + _bf16_to_f32_scalar(src[i]);
    }
}

/* Fused exact 0-ULP MB2 promotion + L2 sum-of-squares (0 extra DRAM reads). */
double bf16_pair_add_to_f32_sum_sq(
    float* __restrict__ dst,
    const uint16_t* __restrict__ prev,
    const uint16_t* __restrict__ src,
    int64_t n,
    int num_threads
) {
    if (n <= 0) return 0.0;
    double total = 0.0;
    int64_t start = 0;
    while (start < n && (((uintptr_t)(dst + start)) & 63u) != 0) {
        float s = _bf16_to_f32_scalar(prev[start]) + _bf16_to_f32_scalar(src[start]);
        dst[start] = s;
        total += (double)s * (double)s;
        ++start;
    }
    int64_t rem = n - start;
    int64_t n_vec = start + (rem & ~15LL);
    if (n_vec > start) {
        #pragma omp parallel num_threads(num_threads) if((n_vec - start) >= 32768 && num_threads > 1) reduction(+:total)
        {
            __m512 acc = _mm512_setzero_ps();
            #pragma omp for schedule(static) nowait
            for (int64_t i = start; i < n_vec; i += 16) {
                __m512 s = _mm512_add_ps(_bf16_to_f32_512(prev + i), _bf16_to_f32_512(src + i));
                _mm512_stream_ps(dst + i, s);
                acc = _mm512_fmadd_ps(s, s, acc);
            }
            _mm_sfence();
            float tmp[16];
            _mm512_storeu_ps(tmp, acc);
            double local_sum = 0.0;
            for (int k = 0; k < 16; ++k) local_sum += (double)tmp[k];
            total += local_sum;
        }
    }
    for (int64_t i = n_vec; i < n; ++i) {
        float s = _bf16_to_f32_scalar(prev[i]) + _bf16_to_f32_scalar(src[i]);
        dst[i] = s;
        total += (double)s * (double)s;
    }
    return total;
}

/* Single-pass exact 0-ULP MB3+ accumulation: dst_f32[i] += f32(src_bf16[i]). */
void f32_add_bf16_inplace(
    float* __restrict__ dst,
    const uint16_t* __restrict__ src,
    int64_t n,
    int num_threads
) {
    if (n <= 0) return;
    const int64_t n_vec = n & ~15LL;
    #pragma omp parallel for num_threads(num_threads) if(n_vec >= 32768 && num_threads > 1) schedule(static)
    for (int64_t i = 0; i < n_vec; i += 16) {
        __m512 vd = _mm512_loadu_ps(dst + i);
        __m512 vs = _bf16_to_f32_512(src + i);
        _mm512_storeu_ps(dst + i, _mm512_add_ps(vd, vs));
    }
    for (int64_t i = n_vec; i < n; ++i) {
        dst[i] += _bf16_to_f32_scalar(src[i]);
    }
}

/* Fused exact 0-ULP MB3+ BF16->F32 accumulation + L2 sum-of-squares (0 extra DRAM reads). */
double f32_add_bf16_inplace_sum_sq(
    float* __restrict__ dst,
    const uint16_t* __restrict__ src,
    int64_t n,
    int num_threads
) {
    if (n <= 0) return 0.0;
    double total = 0.0;
    const int64_t n_vec = n & ~15LL;
    if (n_vec > 0) {
        #pragma omp parallel num_threads(num_threads) if(n_vec >= 32768 && num_threads > 1) reduction(+:total)
        {
            __m512 acc = _mm512_setzero_ps();
            #pragma omp for schedule(static)
            for (int64_t i = 0; i < n_vec; i += 16) {
                __m512 vd = _mm512_loadu_ps(dst + i);
                __m512 vs = _bf16_to_f32_512(src + i);
                __m512 s = _mm512_add_ps(vd, vs);
                _mm512_storeu_ps(dst + i, s);
                acc = _mm512_fmadd_ps(s, s, acc);
            }
            float tmp[16];
            _mm512_storeu_ps(tmp, acc);
            double local_sum = 0.0;
            for (int k = 0; k < 16; ++k) local_sum += (double)tmp[k];
            total += local_sum;
        }
    }
    for (int64_t i = n_vec; i < n; ++i) {
        float s = dst[i] + _bf16_to_f32_scalar(src[i]);
        dst[i] = s;
        total += (double)s * (double)s;
    }
    return total;
}

/* Fused exact F32 in-place accumulation + L2 sum-of-squares (0 extra DRAM reads). */
double f32_add_inplace_sum_sq(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int64_t n,
    int num_threads
) {
    if (n <= 0) return 0.0;
    double total = 0.0;
    const int64_t n_vec = n & ~15LL;
    if (n_vec > 0) {
        #pragma omp parallel num_threads(num_threads) if(n_vec >= 32768 && num_threads > 1) reduction(+:total)
        {
            __m512 acc = _mm512_setzero_ps();
            #pragma omp for schedule(static)
            for (int64_t i = 0; i < n_vec; i += 16) {
                __m512 vd = _mm512_loadu_ps(dst + i);
                __m512 vs = _mm512_loadu_ps(src + i);
                __m512 s = _mm512_add_ps(vd, vs);
                _mm512_storeu_ps(dst + i, s);
                acc = _mm512_fmadd_ps(s, s, acc);
            }
            float tmp[16];
            _mm512_storeu_ps(tmp, acc);
            double local_sum = 0.0;
            for (int k = 0; k < 16; ++k) local_sum += (double)tmp[k];
            total += local_sum;
        }
    }
    for (int64_t i = n_vec; i < n; ++i) {
        float s = dst[i] + src[i];
        dst[i] = s;
        total += (double)s * (double)s;
    }
    return total;
}

/* -------------------------------------------------------------------------
 * Exact 0-ULP Bit-Identical 128x128 UE8M0 FP8 E4M3FN Weight Quantization
 * (Matches SM100 CuTe _Sm100Fp8WeightQuant128x128PackedUe8m0 bit-for-bit!)
 * ------------------------------------------------------------------------- */

static inline __m256i _f32_to_bf16_rn_16(__m512 v) {
    __m512i u = _mm512_castps_si512(v);
    __m512i abs_u = _mm512_and_si512(u, _mm512_set1_epi32(0x7FFFFFFF));
    __mmask16 is_nan = _mm512_cmpgt_epu32_mask(abs_u, _mm512_set1_epi32(0x7F800000));
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    __m512i rb = _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb);
    __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(u, rb), 16);
    rounded = _mm512_mask_mov_epi32(rounded, is_nan, _mm512_set1_epi32(0x7FC0));
    return _mm512_cvtepi32_epi16(rounded);
}

static inline __m128i _f32_to_e4m3fn_16(__m512 v) {
    const __m512i u = _mm512_castps_si512(v);
    const __m512i sign32 = _mm512_and_si512(u, _mm512_set1_epi32((int)0x80000000u));
    const __m512i abs_u = _mm512_and_si512(u, _mm512_set1_epi32(0x7FFFFFFF));
    const __m512 abs_f = _mm512_castsi512_ps(abs_u);

    __m512i shifted = _mm512_sub_epi32(abs_u, _mm512_set1_epi32(0x3C000000));
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(shifted, 20), _mm512_set1_epi32(1));
    __m512i norm_mag = _mm512_srli_epi32(
        _mm512_add_epi32(_mm512_add_epi32(shifted, _mm512_set1_epi32(0x7FFFF)), lsb),
        20
    );

    /* Exact IEEE-754 RNE subnormal conversion (ULP = 2^-9 via +2^14 magic add). */
    __m512i sub_mag = _mm512_sub_epi32(
        _mm512_castps_si512(_mm512_add_ps(abs_f, _mm512_set1_ps(16384.0f))),
        _mm512_set1_epi32(0x46800000)
    );

    __mmask16 is_sub = _mm512_cmplt_epu32_mask(abs_u, _mm512_set1_epi32(0x3C800000));
    __mmask16 is_sat = _mm512_cmpge_epu32_mask(abs_u, _mm512_set1_epi32(0x43E00000));
    __mmask16 is_nan = _mm512_cmpgt_epu32_mask(abs_u, _mm512_set1_epi32(0x7F800000));

    __m512i mag = _mm512_mask_mov_epi32(norm_mag, is_sub, sub_mag);
    mag = _mm512_mask_mov_epi32(mag, is_sat, _mm512_set1_epi32(0x7E));
    mag = _mm512_mask_mov_epi32(mag, is_nan, _mm512_set1_epi32(0x7F));
    return _mm512_cvtepi32_epi8(_mm512_or_si512(_mm512_srli_epi32(sign32, 24), mag));
}

static inline void _ue8m0_from_bf16_vmax(
    __m512i vmax_vec, uint16_t scalar_max, float* out_inv_sc, uint32_t* out_exp_byte
) {
    uint16_t tmp[32] __attribute__((aligned(64)));
    _mm512_store_si512((void*)tmp, vmax_vec);
    uint16_t m16 = scalar_max;
    for (int i = 0; i < 32; ++i) {
        if (tmp[i] > m16) m16 = tmp[i];
    }
    uint32_t mu32 = ((uint32_t)m16) << 16;
    float blk_max;
    __builtin_memcpy(&blk_max, &mu32, 4);
    /* Exact 3-insn PTX _fp8_ue8m0_from_amax_f32 (0x38D1B717 = 1e-4f exact). */
    const uint32_t floor_bits = 0x38D1B717u;
    float floor_f;
    __builtin_memcpy(&floor_f, &floor_bits, 4);
    float mx = (blk_max > floor_f) ? blk_max : floor_f;
    uint32_t mx_bits;
    __builtin_memcpy(&mx_bits, &mx, 4);
    mx_bits = mx_bits + 0x001FFFFFu;
    uint32_t exp_bits = (mx_bits & 0x7F800000u) - 0x04000000u;
    uint32_t inv_bits = 0x7F000000u - exp_bits;
    __builtin_memcpy(out_inv_sc, &inv_bits, 4);
    *out_exp_byte = exp_bits >> 23;
}

static inline void _quant_strip_pass2_row(
    const uint16_t* __restrict__ bp,
    uint8_t* __restrict__ qp,
    int64_t nt_sub,
    int64_t cols_total,
    const float* __restrict__ inv_sc_arr,
    int can_stream
) {
    for (int64_t t = 0; t < nt_sub; ++t) {
        int64_t tc = t * 128;
        int64_t cols = (tc + 128 <= cols_total) ? 128 : (cols_total - tc);
        __m512 vinv = _mm512_set1_ps(inv_sc_arr[t]);
        if (can_stream && cols == 128) {
            for (int64_t c = 0; c < 128; c += 64) {
                __m128i q0 = _f32_to_e4m3fn_16(_mm512_mul_ps(_bf16_to_f32_512(bp + tc + c), vinv));
                __m128i q1 = _f32_to_e4m3fn_16(_mm512_mul_ps(_bf16_to_f32_512(bp + tc + c + 16), vinv));
                __m128i q2 = _f32_to_e4m3fn_16(_mm512_mul_ps(_bf16_to_f32_512(bp + tc + c + 32), vinv));
                __m128i q3 = _f32_to_e4m3fn_16(_mm512_mul_ps(_bf16_to_f32_512(bp + tc + c + 48), vinv));
                __m512i q64 = _mm512_inserti32x4(
                    _mm512_inserti32x4(
                        _mm512_inserti32x4(_mm512_castsi128_si512(q0), q1, 1),
                        q2, 2
                    ),
                    q3, 3
                );
                _mm512_stream_si512((void*)(qp + tc + c), q64);
            }
        } else {
            int64_t c = 0;
            for (; c + 16 <= cols; c += 16) {
                __m128i q0 = _f32_to_e4m3fn_16(_mm512_mul_ps(_bf16_to_f32_512(bp + tc + c), vinv));
                _mm_storeu_si128((__m128i*)(qp + tc + c), q0);
            }
            if (c < cols) {
                uint16_t pad_b[16] = {0};
                for (int64_t j = 0; j < cols - c; ++j) pad_b[j] = bp[tc + c + j];
                uint8_t pad_q[16];
                _mm_storeu_si128((__m128i*)pad_q, _f32_to_e4m3fn_16(_mm512_mul_ps(_bf16_to_f32_512(pad_b), vinv)));
                for (int64_t j = 0; j < cols - c; ++j) qp[tc + c + j] = pad_q[j];
            }
        }
    }
}

/* Parallel AVX-512 bulk 128x128 UE8M0 FP8 weight quantizer (FP32 or BF16 input, arbitrary [B,N,K]). */
int fp8_quant_weight_128x128_cpu(
    const void* __restrict__ w_raw,
    uint8_t* __restrict__ q,
    int32_t* __restrict__ tw,
    int64_t B, int64_t N, int64_t K,
    int in_is_bf16,
    int num_threads
) {
    if (B <= 0 || N <= 0 || K <= 0) return 0;
    const int64_t n_tiles = (N + 127) / 128;
    const int64_t k_tiles = (K + 127) / 128;
    const int64_t k_packed = (k_tiles + 3) / 4;
    const int64_t total_strips = B * n_tiles;
    const int64_t k_super_tiles = (k_tiles <= 48) ? k_tiles : 48;
    const int64_t k_super = k_super_tiles * 128;
    const int can_stream = ((((uintptr_t)q) & 63u) == 0) && ((K & 63) == 0);
    const float* w_f32 = (const float*)w_raw;
    const uint16_t* w_bf = (const uint16_t*)w_raw;
    int alloc_failed = 0;

    #pragma omp parallel num_threads(num_threads) if(total_strips >= 2 && B * N * K >= 32768 && num_threads > 1)
    {
        uint16_t* strip_bf16 = _get_tls_fp8_strip((size_t)128 * (size_t)k_super);
        if (strip_bf16 == NULL) {
            #pragma omp atomic write
            alloc_failed = 1;
        }
        #pragma omp barrier
        if (!alloc_failed) {
            __m512i tile_vmax[48];
            uint16_t tile_smax[48];
            float inv_sc_arr[48];
            const __m512i mask_abs512 = _mm512_set1_epi16(0x7FFF);
            const __m512i inf16_512 = _mm512_set1_epi16(0x7F80);

            #pragma omp for schedule(static) nowait
            for (int64_t strip = 0; strip < total_strips; ++strip) {
                int64_t b = strip / n_tiles;
                int64_t nt = strip % n_tiles;
                int64_t r0 = nt * 128;
                int64_t rows = (r0 + 128 <= N) ? 128 : (N - r0);
                int64_t b_off = b * N * K;
                int32_t* tw_row = tw + (b * n_tiles + nt) * k_packed;
                for (int64_t kp = 0; kp < k_packed; ++kp) tw_row[kp] = 0;

                for (int64_t kt0 = 0; kt0 < k_tiles; kt0 += k_super_tiles) {
                    int64_t nt_sub = (kt0 + k_super_tiles <= k_tiles) ? k_super_tiles : (k_tiles - kt0);
                    int64_t c_base = kt0 * 128;
                    int64_t cols_total = (c_base + nt_sub * 128 <= K) ? (nt_sub * 128) : (K - c_base);
                    int64_t stride_bp = nt_sub * 128;

                    for (int64_t t = 0; t < nt_sub; ++t) {
                        tile_vmax[t] = _mm512_setzero_si512();
                        tile_smax[t] = 0;
                    }

                    for (int64_t r = 0; r < rows; ++r) {
                        int64_t row_off = b_off + (r0 + r) * K + c_base;
                        uint16_t* bp = strip_bf16 + r * stride_bp;
                        for (int64_t t = 0; t < nt_sub; ++t) {
                            int64_t tc = t * 128;
                            int64_t cols = (tc + 128 <= cols_total) ? 128 : (cols_total - tc);
                            __m512i vmax = tile_vmax[t];
                            uint16_t smax = tile_smax[t];
                            int64_t c = 0;
                            if (in_is_bf16) {
                                const uint16_t* rp = w_bf + row_off + tc;
                                for (; c + 32 <= cols; c += 32) {
                                    __m512i b32 = _mm512_loadu_si512((const void*)(rp + c));
                                    _mm512_store_si512((void*)(bp + tc + c), b32);
                                    __m512i ab = _mm512_and_si512(b32, mask_abs512);
                                    __mmask32 nan_m = _mm512_cmpgt_epu16_mask(ab, inf16_512);
                                    vmax = _mm512_max_epu16(vmax, _mm512_maskz_mov_epi16((__mmask32)~nan_m, ab));
                                }
                                for (; c < cols; ++c) {
                                    uint16_t b16 = rp[c];
                                    bp[tc + c] = b16;
                                    uint16_t ab = b16 & 0x7FFFu;
                                    if (ab <= 0x7F80u && ab > smax) smax = ab;
                                }
                            } else {
                                const float* rp = w_f32 + row_off + tc;
                                for (; c + 32 <= cols; c += 32) {
                                    __m256i bf0 = _f32_to_bf16_rn_16(_mm512_loadu_ps(rp + c));
                                    __m256i bf1 = _f32_to_bf16_rn_16(_mm512_loadu_ps(rp + c + 16));
                                    __m512i b32 = _mm512_inserti64x4(_mm512_castsi256_si512(bf0), bf1, 1);
                                    _mm512_store_si512((void*)(bp + tc + c), b32);
                                    __m512i ab = _mm512_and_si512(b32, mask_abs512);
                                    __mmask32 nan_m = _mm512_cmpgt_epu16_mask(ab, inf16_512);
                                    vmax = _mm512_max_epu16(vmax, _mm512_maskz_mov_epi16((__mmask32)~nan_m, ab));
                                }
                                for (; c < cols; ++c) {
                                    uint16_t b16 = _f32_to_bf16_rn_scalar(rp[c]);
                                    bp[tc + c] = b16;
                                    uint16_t ab = b16 & 0x7FFFu;
                                    if (ab <= 0x7F80u && ab > smax) smax = ab;
                                }
                            }
                            tile_vmax[t] = vmax;
                            tile_smax[t] = smax;
                        }
                    }

                    for (int64_t t = 0; t < nt_sub; ++t) {
                        uint32_t exp_byte = 0;
                        _ue8m0_from_bf16_vmax(tile_vmax[t], tile_smax[t], &inv_sc_arr[t], &exp_byte);
                        int64_t kt = kt0 + t;
                        tw_row[kt >> 2] |= (int32_t)((exp_byte & 0xFFu) << ((kt & 3) * 8));
                    }

                    for (int64_t r = 0; r < rows; ++r) {
                        _quant_strip_pass2_row(
                            strip_bf16 + r * stride_bp,
                            q + b_off + (r0 + r) * K + c_base,
                            nt_sub,
                            cols_total,
                            inv_sc_arr,
                            can_stream
                        );
                    }
                }
            }
            if (can_stream) _mm_sfence();
        }
    }
    return alloc_failed ? -1 : 0;
}

/* Fused single-pass AVX-512 CPU AdamW (FP32 p, BF16/FP32 g, BF16 m/v SR) + 128x128 UE8M0 FP8 quant.
 * 0-ULP bit-identical on p, m, v, q_u8, and tile_words to unfused adamw_f32p_bf16mv_sr + GPU quant! */
int adamw_f32p_bf16mv_sr_fp8_quant(
    float* __restrict__ p,
    const void* __restrict__ g_raw,
    uint16_t* __restrict__ m,
    uint16_t* __restrict__ v,
    uint8_t* __restrict__ q,
    int32_t* __restrict__ tw,
    int64_t B, int64_t N, int64_t K,
    int g_is_bf16,
    float lr, float beta1, float beta2, float wd, float eps,
    float bc1_inv, float bc2_inv_sqrt, float grad_scale, int maximize,
    uint32_t seed, int num_threads
) {
    if (B <= 0 || N <= 0 || K <= 0) return 0;
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;
    const float step_size = lr * bc1_inv;
    const float wd_scale = 1.0f - lr * wd;
    const float eff_gs = maximize ? -grad_scale : grad_scale;
    const int do_gs = (eff_gs != 1.0f);
    const int64_t n_tiles = (N + 127) / 128;
    const int64_t k_tiles = (K + 127) / 128;
    const int64_t k_packed = (k_tiles + 3) / 4;
    const int64_t total_strips = B * n_tiles;
    const int64_t k_super_tiles = (k_tiles <= 48) ? k_tiles : 48;
    const int64_t k_super = k_super_tiles * 128;
    const int can_stream = ((((uintptr_t)q) & 63u) == 0) && ((K & 63) == 0);
    const uint16_t* g_bf = (const uint16_t*)g_raw;
    const float* g_f32 = (const float*)g_raw;
    int alloc_failed = 0;

    #pragma omp parallel num_threads(num_threads) if(total_strips >= 2 && B * N * K >= 16384 && num_threads > 1)
    {
        uint16_t* strip_bf16 = _get_tls_fp8_strip((size_t)128 * (size_t)k_super);
        if (strip_bf16 == NULL) {
            #pragma omp atomic write
            alloc_failed = 1;
        }
        #pragma omp barrier
        if (!alloc_failed) {
            __m512i tile_vmax[48];
            uint16_t tile_smax[48];
            float inv_sc_arr[48];
            const __m512 v_b1 = _mm512_set1_ps(beta1);
            const __m512 v_1mb1 = _mm512_set1_ps(one_minus_b1);
            const __m512 v_b2 = _mm512_set1_ps(beta2);
            const __m512 v_1mb2 = _mm512_set1_ps(one_minus_b2);
            const __m512 v_ss = _mm512_set1_ps(step_size);
            const __m512 v_wd = _mm512_set1_ps(wd_scale);
            const __m512 v_bc2s = _mm512_set1_ps(bc2_inv_sqrt);
            const __m512 v_eps = _mm512_set1_ps(eps);
            const __m512 v_gs = _mm512_set1_ps(eff_gs);
            const __m512i lane_offs = _mm512_set_epi32(
                15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
            );
            const __m512i seed_vec = _mm512_set1_epi32((int)seed);
            const __m512i mask_abs512 = _mm512_set1_epi16(0x7FFF);
            const __m512i inf16_512 = _mm512_set1_epi16(0x7F80);

            #pragma omp for schedule(static) nowait
            for (int64_t strip = 0; strip < total_strips; ++strip) {
                int64_t b = strip / n_tiles;
                int64_t nt = strip % n_tiles;
                int64_t r0 = nt * 128;
                int64_t rows = (r0 + 128 <= N) ? 128 : (N - r0);
                int64_t b_off = b * N * K;
                int32_t* tw_row = tw + (b * n_tiles + nt) * k_packed;
                for (int64_t kp = 0; kp < k_packed; ++kp) tw_row[kp] = 0;

                for (int64_t kt0 = 0; kt0 < k_tiles; kt0 += k_super_tiles) {
                    int64_t nt_sub = (kt0 + k_super_tiles <= k_tiles) ? k_super_tiles : (k_tiles - kt0);
                    int64_t c_base = kt0 * 128;
                    int64_t cols_total = (c_base + nt_sub * 128 <= K) ? (nt_sub * 128) : (K - c_base);
                    int64_t stride_bp = nt_sub * 128;

                    for (int64_t t = 0; t < nt_sub; ++t) {
                        tile_vmax[t] = _mm512_setzero_si512();
                        tile_smax[t] = 0;
                    }

                    for (int64_t r = 0; r < rows; ++r) {
                        int64_t row_off = b_off + (r0 + r) * K + c_base;
                        uint16_t* bp = strip_bf16 + r * stride_bp;
                        for (int64_t t = 0; t < nt_sub; ++t) {
                            int64_t tc = t * 128;
                            int64_t cols = (tc + 128 <= cols_total) ? 128 : (cols_total - tc);
                            __m512i vmax = tile_vmax[t];
                            uint16_t smax = tile_smax[t];
                            int64_t c = 0;
                            for (; c + 32 <= cols; c += 32) {
                                int64_t i0 = row_off + tc + c;
                                __m512 vp0 = _mm512_loadu_ps(p + i0);
                                __m512 vg0 = g_is_bf16 ? _bf16_to_f32_512(g_bf + i0) : _mm512_loadu_ps(g_f32 + i0);
                                if (do_gs) vg0 = _mm512_mul_ps(vg0, v_gs);
                                __m512 vm0 = _bf16_to_f32_512(m + i0);
                                __m512 vv0 = _bf16_to_f32_512(v + i0);
                                vp0 = _mm512_mul_ps(vp0, v_wd);
                                vm0 = _mm512_fmadd_ps(v_1mb1, vg0, _mm512_mul_ps(v_b1, vm0));
                                vv0 = _mm512_fmadd_ps(v_1mb2, _mm512_mul_ps(vg0, vg0), _mm512_mul_ps(v_b2, vv0));
                                vp0 = _mm512_fnmadd_ps(
                                    v_ss,
                                    _mm512_div_ps(vm0, _mm512_fmadd_ps(_mm512_sqrt_ps(vv0), v_bc2s, v_eps)),
                                    vp0
                                );
                                _mm512_storeu_ps(p + i0, vp0);
                                uint32_t hi0 = (uint32_t)((uint64_t)i0 >> 32);
                                __m512i idx0 = _mm512_xor_si512(
                                    _mm512_add_epi32(_mm512_set1_epi32((int)(uint32_t)i0), lane_offs),
                                    _mm512_set1_epi32((int)hi0)
                                );
                                _f32_to_bf16_sr_pair_512(m + i0, vm0, v + i0, vv0, idx0, seed_vec);
                                __m256i bf0 = _f32_to_bf16_rn_16(vp0);

                                int64_t i1 = i0 + 16;
                                __m512 vp1 = _mm512_loadu_ps(p + i1);
                                __m512 vg1 = g_is_bf16 ? _bf16_to_f32_512(g_bf + i1) : _mm512_loadu_ps(g_f32 + i1);
                                if (do_gs) vg1 = _mm512_mul_ps(vg1, v_gs);
                                __m512 vm1 = _bf16_to_f32_512(m + i1);
                                __m512 vv1 = _bf16_to_f32_512(v + i1);
                                vp1 = _mm512_mul_ps(vp1, v_wd);
                                vm1 = _mm512_fmadd_ps(v_1mb1, vg1, _mm512_mul_ps(v_b1, vm1));
                                vv1 = _mm512_fmadd_ps(v_1mb2, _mm512_mul_ps(vg1, vg1), _mm512_mul_ps(v_b2, vv1));
                                vp1 = _mm512_fnmadd_ps(
                                    v_ss,
                                    _mm512_div_ps(vm1, _mm512_fmadd_ps(_mm512_sqrt_ps(vv1), v_bc2s, v_eps)),
                                    vp1
                                );
                                _mm512_storeu_ps(p + i1, vp1);
                                uint32_t hi1 = (uint32_t)((uint64_t)i1 >> 32);
                                __m512i idx1 = _mm512_xor_si512(
                                    _mm512_add_epi32(_mm512_set1_epi32((int)(uint32_t)i1), lane_offs),
                                    _mm512_set1_epi32((int)hi1)
                                );
                                _f32_to_bf16_sr_pair_512(m + i1, vm1, v + i1, vv1, idx1, seed_vec);
                                __m256i bf1 = _f32_to_bf16_rn_16(vp1);

                                __m512i b32 = _mm512_inserti64x4(_mm512_castsi256_si512(bf0), bf1, 1);
                                _mm512_store_si512((void*)(bp + tc + c), b32);
                                __m512i ab = _mm512_and_si512(b32, mask_abs512);
                                __mmask32 nan_m = _mm512_cmpgt_epu16_mask(ab, inf16_512);
                                vmax = _mm512_max_epu16(vmax, _mm512_maskz_mov_epi16((__mmask32)~nan_m, ab));
                            }
                            for (; c < cols; ++c) {
                                int64_t idx64 = row_off + tc + c;
                                float gf = g_is_bf16 ? _bf16_to_f32_scalar(g_bf[idx64]) : g_f32[idx64];
                                if (do_gs) gf *= eff_gs;
                                float pf = p[idx64] * wd_scale;
                                float mf = fmaf(one_minus_b1, gf, beta1 * _bf16_to_f32_scalar(m[idx64]));
                                float vf = fmaf(one_minus_b2, gf * gf, beta2 * _bf16_to_f32_scalar(v[idx64]));
                                float denom = fmaf(sqrtf(vf), bc2_inv_sqrt, eps);
                                float pnew = fmaf(-step_size, mf / denom, pf);
                                p[idx64] = pnew;
                                _f32_to_bf16_sr_pair_scalar(m + idx64, mf, v + idx64, vf, idx64, seed);
                                uint16_t b16 = _f32_to_bf16_rn_scalar(pnew);
                                bp[tc + c] = b16;
                                uint16_t ab = b16 & 0x7FFFu;
                                if (ab <= 0x7F80u && ab > smax) smax = ab;
                            }
                            tile_vmax[t] = vmax;
                            tile_smax[t] = smax;
                        }
                    }

                    for (int64_t t = 0; t < nt_sub; ++t) {
                        uint32_t exp_byte = 0;
                        _ue8m0_from_bf16_vmax(tile_vmax[t], tile_smax[t], &inv_sc_arr[t], &exp_byte);
                        int64_t kt = kt0 + t;
                        tw_row[kt >> 2] |= (int32_t)((exp_byte & 0xFFu) << ((kt & 3) * 8));
                    }

                    for (int64_t r = 0; r < rows; ++r) {
                        _quant_strip_pass2_row(
                            strip_bf16 + r * stride_bp,
                            q + b_off + (r0 + r) * K + c_base,
                            nt_sub,
                            cols_total,
                            inv_sc_arr,
                            can_stream
                        );
                    }
                }
            }
            if (can_stream) _mm_sfence();
        }
    }
    return alloc_failed ? -1 : 0;
}

/* Out-of-place non-temporal speculative AVX-512 CPU AdamW (FP32 p, BF16/FP32 g, BF16 m/v SR)
 * + 128x128 UE8M0 FP8 quant. Reads (p_in, g, m_in, v_in) without mutating originals and
 * streams updated (p_out, m_out, v_out, q, tw) with exact 0-ULP parity vs in-place
 * adamw_f32p_bf16mv_sr_fp8_quant. Supports sub-ms cooperative cancellation via cancel_flag.
 * Returns 0 on full completion, 1 if cancelled, -1 on TLS scratch allocation failure. */
int adamw_f32p_bf16mv_sr_fp8_quant_oop(
    const float* __restrict__ p_in,
    float* __restrict__ p_out,
    const void* __restrict__ g_raw,
    const uint16_t* __restrict__ m_in,
    uint16_t* __restrict__ m_out,
    const uint16_t* __restrict__ v_in,
    uint16_t* __restrict__ v_out,
    uint8_t* __restrict__ q,
    int32_t* __restrict__ tw,
    int64_t B, int64_t N, int64_t K,
    int g_is_bf16,
    float lr, float beta1, float beta2, float wd, float eps,
    float bc1_inv, float bc2_inv_sqrt, float grad_scale, int maximize,
    uint32_t seed, int num_threads,
    const int* cancel_flag
) {
    if (B <= 0 || N <= 0 || K <= 0) return 0;
    if (cancel_flag != NULL && __atomic_load_n(cancel_flag, __ATOMIC_RELAXED) != 0) return 1;
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;
    const float step_size = lr * bc1_inv;
    const float wd_scale = 1.0f - lr * wd;
    const float eff_gs = maximize ? -grad_scale : grad_scale;
    const int do_gs = (eff_gs != 1.0f);
    const int64_t n_tiles = (N + 127) / 128;
    const int64_t k_tiles = (K + 127) / 128;
    const int64_t k_packed = (k_tiles + 3) / 4;
    const int64_t total_strips = B * n_tiles;
    const int64_t k_super_tiles = (k_tiles <= 48) ? k_tiles : 48;
    const int64_t k_super = k_super_tiles * 128;
    const int can_stream_q = ((((uintptr_t)q) & 63u) == 0) && ((K & 63) == 0);
    const int can_stream_p = ((((uintptr_t)p_out) & 63u) == 0) && ((K & 15) == 0);
    const int can_stream_mv = ((((uintptr_t)m_out) & 63u) == 0) && ((((uintptr_t)v_out) & 63u) == 0) && ((K & 31) == 0);
    const uint16_t* g_bf = (const uint16_t*)g_raw;
    const float* g_f32 = (const float*)g_raw;
    int alloc_failed = 0;
    int was_cancelled = 0;

    #pragma omp parallel num_threads(num_threads) if(total_strips >= 2 && B * N * K >= 16384 && num_threads > 1)
    {
        uint16_t* strip_bf16 = _get_tls_fp8_strip((size_t)128 * (size_t)k_super);
        if (strip_bf16 == NULL) {
            #pragma omp atomic write
            alloc_failed = 1;
        }
        #pragma omp barrier
        if (!alloc_failed) {
            __m512i tile_vmax[48];
            uint16_t tile_smax[48];
            float inv_sc_arr[48];
            const __m512 v_b1 = _mm512_set1_ps(beta1);
            const __m512 v_1mb1 = _mm512_set1_ps(one_minus_b1);
            const __m512 v_b2 = _mm512_set1_ps(beta2);
            const __m512 v_1mb2 = _mm512_set1_ps(one_minus_b2);
            const __m512 v_ss = _mm512_set1_ps(step_size);
            const __m512 v_wd = _mm512_set1_ps(wd_scale);
            const __m512 v_bc2s = _mm512_set1_ps(bc2_inv_sqrt);
            const __m512 v_eps = _mm512_set1_ps(eps);
            const __m512 v_gs = _mm512_set1_ps(eff_gs);
            const __m512i lane_offs = _mm512_set_epi32(
                15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
            );
            const __m512i seed_vec = _mm512_set1_epi32((int)seed);
            const __m512i mask_abs512 = _mm512_set1_epi16(0x7FFF);
            const __m512i inf16_512 = _mm512_set1_epi16(0x7F80);

            #pragma omp for schedule(static) nowait
            for (int64_t strip = 0; strip < total_strips; ++strip) {
                if (cancel_flag != NULL && __atomic_load_n(cancel_flag, __ATOMIC_RELAXED) != 0) {
                    #pragma omp atomic write
                    was_cancelled = 1;
                    continue;
                }
                int64_t b = strip / n_tiles;
                int64_t nt = strip % n_tiles;
                int64_t r0 = nt * 128;
                int64_t rows = (r0 + 128 <= N) ? 128 : (N - r0);
                int64_t b_off = b * N * K;
                int32_t* tw_row = tw + (b * n_tiles + nt) * k_packed;
                for (int64_t kp = 0; kp < k_packed; ++kp) tw_row[kp] = 0;

                for (int64_t kt0 = 0; kt0 < k_tiles; kt0 += k_super_tiles) {
                    if (cancel_flag != NULL && __atomic_load_n(cancel_flag, __ATOMIC_RELAXED) != 0) {
                        #pragma omp atomic write
                        was_cancelled = 1;
                        break;
                    }
                    int64_t nt_sub = (kt0 + k_super_tiles <= k_tiles) ? k_super_tiles : (k_tiles - kt0);
                    int64_t c_base = kt0 * 128;
                    int64_t cols_total = (c_base + nt_sub * 128 <= K) ? (nt_sub * 128) : (K - c_base);
                    int64_t stride_bp = nt_sub * 128;

                    for (int64_t t = 0; t < nt_sub; ++t) {
                        tile_vmax[t] = _mm512_setzero_si512();
                        tile_smax[t] = 0;
                    }

                    for (int64_t r = 0; r < rows; ++r) {
                        int64_t row_off = b_off + (r0 + r) * K + c_base;
                        uint16_t* bp = strip_bf16 + r * stride_bp;
                        for (int64_t t = 0; t < nt_sub; ++t) {
                            int64_t tc = t * 128;
                            int64_t cols = (tc + 128 <= cols_total) ? 128 : (cols_total - tc);
                            __m512i vmax = tile_vmax[t];
                            uint16_t smax = tile_smax[t];
                            int64_t c = 0;
                            for (; c + 32 <= cols; c += 32) {
                                int64_t i0 = row_off + tc + c;
                                __m512 vp0 = _mm512_loadu_ps(p_in + i0);
                                __m512 vg0 = g_is_bf16 ? _bf16_to_f32_512(g_bf + i0) : _mm512_loadu_ps(g_f32 + i0);
                                if (do_gs) vg0 = _mm512_mul_ps(vg0, v_gs);
                                __m512 vm0 = _bf16_to_f32_512(m_in + i0);
                                __m512 vv0 = _bf16_to_f32_512(v_in + i0);
                                vp0 = _mm512_mul_ps(vp0, v_wd);
                                vm0 = _mm512_fmadd_ps(v_1mb1, vg0, _mm512_mul_ps(v_b1, vm0));
                                vv0 = _mm512_fmadd_ps(v_1mb2, _mm512_mul_ps(vg0, vg0), _mm512_mul_ps(v_b2, vv0));
                                vp0 = _mm512_fnmadd_ps(
                                    v_ss,
                                    _mm512_div_ps(vm0, _mm512_fmadd_ps(_mm512_sqrt_ps(vv0), v_bc2s, v_eps)),
                                    vp0
                                );
                                if (can_stream_p) {
                                    _mm512_stream_ps(p_out + i0, vp0);
                                } else {
                                    _mm512_storeu_ps(p_out + i0, vp0);
                                }
                                uint32_t hi0 = (uint32_t)((uint64_t)i0 >> 32);
                                __m512i idx0 = _mm512_xor_si512(
                                    _mm512_add_epi32(_mm512_set1_epi32((int)(uint32_t)i0), lane_offs),
                                    _mm512_set1_epi32((int)hi0)
                                );
                                __m256i sm0, sv0;
                                _f32_to_bf16_sr_pair_vals_512(vm0, vv0, idx0, seed_vec, &sm0, &sv0);
                                __m256i bf0 = _f32_to_bf16_rn_16(vp0);

                                int64_t i1 = i0 + 16;
                                __m512 vp1 = _mm512_loadu_ps(p_in + i1);
                                __m512 vg1 = g_is_bf16 ? _bf16_to_f32_512(g_bf + i1) : _mm512_loadu_ps(g_f32 + i1);
                                if (do_gs) vg1 = _mm512_mul_ps(vg1, v_gs);
                                __m512 vm1 = _bf16_to_f32_512(m_in + i1);
                                __m512 vv1 = _bf16_to_f32_512(v_in + i1);
                                vp1 = _mm512_mul_ps(vp1, v_wd);
                                vm1 = _mm512_fmadd_ps(v_1mb1, vg1, _mm512_mul_ps(v_b1, vm1));
                                vv1 = _mm512_fmadd_ps(v_1mb2, _mm512_mul_ps(vg1, vg1), _mm512_mul_ps(v_b2, vv1));
                                vp1 = _mm512_fnmadd_ps(
                                    v_ss,
                                    _mm512_div_ps(vm1, _mm512_fmadd_ps(_mm512_sqrt_ps(vv1), v_bc2s, v_eps)),
                                    vp1
                                );
                                if (can_stream_p) {
                                    _mm512_stream_ps(p_out + i1, vp1);
                                } else {
                                    _mm512_storeu_ps(p_out + i1, vp1);
                                }
                                uint32_t hi1 = (uint32_t)((uint64_t)i1 >> 32);
                                __m512i idx1 = _mm512_xor_si512(
                                    _mm512_add_epi32(_mm512_set1_epi32((int)(uint32_t)i1), lane_offs),
                                    _mm512_set1_epi32((int)hi1)
                                );
                                __m256i sm1, sv1;
                                _f32_to_bf16_sr_pair_vals_512(vm1, vv1, idx1, seed_vec, &sm1, &sv1);
                                __m256i bf1 = _f32_to_bf16_rn_16(vp1);

                                if (can_stream_mv) {
                                    _mm512_stream_si512(
                                        (void*)(m_out + i0),
                                        _mm512_inserti64x4(_mm512_castsi256_si512(sm0), sm1, 1)
                                    );
                                    _mm512_stream_si512(
                                        (void*)(v_out + i0),
                                        _mm512_inserti64x4(_mm512_castsi256_si512(sv0), sv1, 1)
                                    );
                                } else {
                                    _mm256_storeu_si256((__m256i*)(m_out + i0), sm0);
                                    _mm256_storeu_si256((__m256i*)(v_out + i0), sv0);
                                    _mm256_storeu_si256((__m256i*)(m_out + i1), sm1);
                                    _mm256_storeu_si256((__m256i*)(v_out + i1), sv1);
                                }

                                __m512i b32 = _mm512_inserti64x4(_mm512_castsi256_si512(bf0), bf1, 1);
                                _mm512_store_si512((void*)(bp + tc + c), b32);
                                __m512i ab = _mm512_and_si512(b32, mask_abs512);
                                __mmask32 nan_m = _mm512_cmpgt_epu16_mask(ab, inf16_512);
                                vmax = _mm512_max_epu16(vmax, _mm512_maskz_mov_epi16((__mmask32)~nan_m, ab));
                            }
                            for (; c < cols; ++c) {
                                int64_t idx = row_off + tc + c;
                                float fp = p_in[idx] * wd_scale;
                                float fg = g_is_bf16 ? _bf16_to_f32_scalar(g_bf[idx]) : g_f32[idx];
                                if (do_gs) fg *= eff_gs;
                                float fm = fmaf(one_minus_b1, fg, beta1 * _bf16_to_f32_scalar(m_in[idx]));
                                float fv = fmaf(one_minus_b2, fg * fg, beta2 * _bf16_to_f32_scalar(v_in[idx]));
                                float denom = fmaf(sqrtf(fv), bc2_inv_sqrt, eps);
                                fp = fmaf(-step_size, fm / denom, fp);
                                p_out[idx] = fp;
                                _f32_to_bf16_sr_pair_scalar(m_out + idx, fm, v_out + idx, fv, idx, seed);
                                uint16_t b16 = _f32_to_bf16_rn_scalar(fp);
                                bp[tc + c] = b16;
                                uint16_t ab = b16 & 0x7FFFu;
                                if (ab <= 0x7F80u && ab > smax) smax = ab;
                            }
                            tile_vmax[t] = vmax;
                            tile_smax[t] = smax;
                        }
                    }

                    for (int64_t t = 0; t < nt_sub; ++t) {
                        uint32_t exp_byte = 0;
                        _ue8m0_from_bf16_vmax(tile_vmax[t], tile_smax[t], &inv_sc_arr[t], &exp_byte);
                        int64_t kt = kt0 + t;
                        tw_row[kt >> 2] |= (int32_t)((exp_byte & 0xFFu) << ((kt & 3) * 8));
                    }

                    for (int64_t r = 0; r < rows; ++r) {
                        _quant_strip_pass2_row(
                            strip_bf16 + r * stride_bp,
                            q + b_off + (r0 + r) * K + c_base,
                            nt_sub,
                            cols_total,
                            inv_sc_arr,
                            can_stream_q
                        );
                    }
                }
            }
            if (can_stream_q || can_stream_p || can_stream_mv) _mm_sfence();
        }
    }
    if (alloc_failed) return -1;
    if (was_cancelled || (cancel_flag != NULL && __atomic_load_n(cancel_flag, __ATOMIC_RELAXED) != 0)) return 1;
    return 0;
}

/* Fused single-pass AVX-512 CPU AdamW (FP32 p, BF16/FP32 g, FP32 m/v) + 128x128 UE8M0 FP8 quant. */
int adamw_f32p_f32mv_fp8_quant(
    float* __restrict__ p,
    const void* __restrict__ g_raw,
    float* __restrict__ m,
    float* __restrict__ v,
    uint8_t* __restrict__ q,
    int32_t* __restrict__ tw,
    int64_t B, int64_t N, int64_t K,
    int g_is_bf16,
    float lr, float beta1, float beta2, float wd, float eps,
    float bc1_inv, float bc2_inv_sqrt, float grad_scale, int maximize,
    int num_threads
) {
    if (B <= 0 || N <= 0 || K <= 0) return 0;
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;
    const float step_size = lr * bc1_inv;
    const float wd_scale = 1.0f - lr * wd;
    const float eff_gs = maximize ? -grad_scale : grad_scale;
    const int do_gs = (eff_gs != 1.0f);
    const int64_t n_tiles = (N + 127) / 128;
    const int64_t k_tiles = (K + 127) / 128;
    const int64_t k_packed = (k_tiles + 3) / 4;
    const int64_t total_strips = B * n_tiles;
    const int64_t k_super_tiles = (k_tiles <= 48) ? k_tiles : 48;
    const int64_t k_super = k_super_tiles * 128;
    const int can_stream = ((((uintptr_t)q) & 63u) == 0) && ((K & 63) == 0);
    const uint16_t* g_bf = (const uint16_t*)g_raw;
    const float* g_f32 = (const float*)g_raw;
    int alloc_failed = 0;

    #pragma omp parallel num_threads(num_threads) if(total_strips >= 2 && B * N * K >= 16384 && num_threads > 1)
    {
        uint16_t* strip_bf16 = _get_tls_fp8_strip((size_t)128 * (size_t)k_super);
        if (strip_bf16 == NULL) {
            #pragma omp atomic write
            alloc_failed = 1;
        }
        #pragma omp barrier
        if (!alloc_failed) {
            __m512i tile_vmax[48];
            uint16_t tile_smax[48];
            float inv_sc_arr[48];
            const __m512 v_b1 = _mm512_set1_ps(beta1);
            const __m512 v_1mb1 = _mm512_set1_ps(one_minus_b1);
            const __m512 v_b2 = _mm512_set1_ps(beta2);
            const __m512 v_1mb2 = _mm512_set1_ps(one_minus_b2);
            const __m512 v_ss = _mm512_set1_ps(step_size);
            const __m512 v_wd = _mm512_set1_ps(wd_scale);
            const __m512 v_bc2s = _mm512_set1_ps(bc2_inv_sqrt);
            const __m512 v_eps = _mm512_set1_ps(eps);
            const __m512 v_gs = _mm512_set1_ps(eff_gs);
            const __m512i mask_abs512 = _mm512_set1_epi16(0x7FFF);
            const __m512i inf16_512 = _mm512_set1_epi16(0x7F80);

            #pragma omp for schedule(static) nowait
            for (int64_t strip = 0; strip < total_strips; ++strip) {
                int64_t b = strip / n_tiles;
                int64_t nt = strip % n_tiles;
                int64_t r0 = nt * 128;
                int64_t rows = (r0 + 128 <= N) ? 128 : (N - r0);
                int64_t b_off = b * N * K;
                int32_t* tw_row = tw + (b * n_tiles + nt) * k_packed;
                for (int64_t kp = 0; kp < k_packed; ++kp) tw_row[kp] = 0;

                for (int64_t kt0 = 0; kt0 < k_tiles; kt0 += k_super_tiles) {
                    int64_t nt_sub = (kt0 + k_super_tiles <= k_tiles) ? k_super_tiles : (k_tiles - kt0);
                    int64_t c_base = kt0 * 128;
                    int64_t cols_total = (c_base + nt_sub * 128 <= K) ? (nt_sub * 128) : (K - c_base);
                    int64_t stride_bp = nt_sub * 128;

                    for (int64_t t = 0; t < nt_sub; ++t) {
                        tile_vmax[t] = _mm512_setzero_si512();
                        tile_smax[t] = 0;
                    }

                    for (int64_t r = 0; r < rows; ++r) {
                        int64_t row_off = b_off + (r0 + r) * K + c_base;
                        uint16_t* bp = strip_bf16 + r * stride_bp;
                        for (int64_t t = 0; t < nt_sub; ++t) {
                            int64_t tc = t * 128;
                            int64_t cols = (tc + 128 <= cols_total) ? 128 : (cols_total - tc);
                            __m512i vmax = tile_vmax[t];
                            uint16_t smax = tile_smax[t];
                            int64_t c = 0;
                            for (; c + 32 <= cols; c += 32) {
                                int64_t i0 = row_off + tc + c;
                                __m512 vp0 = _mm512_loadu_ps(p + i0);
                                __m512 vg0 = g_is_bf16 ? _bf16_to_f32_512(g_bf + i0) : _mm512_loadu_ps(g_f32 + i0);
                                if (do_gs) vg0 = _mm512_mul_ps(vg0, v_gs);
                                __m512 vm0 = _mm512_loadu_ps(m + i0);
                                __m512 vv0 = _mm512_loadu_ps(v + i0);
                                vp0 = _mm512_mul_ps(vp0, v_wd);
                                vm0 = _mm512_fmadd_ps(v_1mb1, vg0, _mm512_mul_ps(v_b1, vm0));
                                vv0 = _mm512_fmadd_ps(v_1mb2, _mm512_mul_ps(vg0, vg0), _mm512_mul_ps(v_b2, vv0));
                                vp0 = _mm512_fnmadd_ps(
                                    v_ss,
                                    _mm512_div_ps(vm0, _mm512_fmadd_ps(_mm512_sqrt_ps(vv0), v_bc2s, v_eps)),
                                    vp0
                                );
                                _mm512_storeu_ps(p + i0, vp0);
                                _mm512_storeu_ps(m + i0, vm0);
                                _mm512_storeu_ps(v + i0, vv0);
                                __m256i bf0 = _f32_to_bf16_rn_16(vp0);

                                int64_t i1 = i0 + 16;
                                __m512 vp1 = _mm512_loadu_ps(p + i1);
                                __m512 vg1 = g_is_bf16 ? _bf16_to_f32_512(g_bf + i1) : _mm512_loadu_ps(g_f32 + i1);
                                if (do_gs) vg1 = _mm512_mul_ps(vg1, v_gs);
                                __m512 vm1 = _mm512_loadu_ps(m + i1);
                                __m512 vv1 = _mm512_loadu_ps(v + i1);
                                vp1 = _mm512_mul_ps(vp1, v_wd);
                                vm1 = _mm512_fmadd_ps(v_1mb1, vg1, _mm512_mul_ps(v_b1, vm1));
                                vv1 = _mm512_fmadd_ps(v_1mb2, _mm512_mul_ps(vg1, vg1), _mm512_mul_ps(v_b2, vv1));
                                vp1 = _mm512_fnmadd_ps(
                                    v_ss,
                                    _mm512_div_ps(vm1, _mm512_fmadd_ps(_mm512_sqrt_ps(vv1), v_bc2s, v_eps)),
                                    vp1
                                );
                                _mm512_storeu_ps(p + i1, vp1);
                                _mm512_storeu_ps(m + i1, vm1);
                                _mm512_storeu_ps(v + i1, vv1);
                                __m256i bf1 = _f32_to_bf16_rn_16(vp1);

                                __m512i b32 = _mm512_inserti64x4(_mm512_castsi256_si512(bf0), bf1, 1);
                                _mm512_store_si512((void*)(bp + tc + c), b32);
                                __m512i ab = _mm512_and_si512(b32, mask_abs512);
                                __mmask32 nan_m = _mm512_cmpgt_epu16_mask(ab, inf16_512);
                                vmax = _mm512_max_epu16(vmax, _mm512_maskz_mov_epi16((__mmask32)~nan_m, ab));
                            }
                            for (; c < cols; ++c) {
                                int64_t idx64 = row_off + tc + c;
                                float gf = g_is_bf16 ? _bf16_to_f32_scalar(g_bf[idx64]) : g_f32[idx64];
                                if (do_gs) gf *= eff_gs;
                                float pf = p[idx64] * wd_scale;
                                float mf = fmaf(one_minus_b1, gf, beta1 * m[idx64]);
                                float vf = fmaf(one_minus_b2, gf * gf, beta2 * v[idx64]);
                                float denom = fmaf(sqrtf(vf), bc2_inv_sqrt, eps);
                                float pnew = fmaf(-step_size, mf / denom, pf);
                                p[idx64] = pnew;
                                m[idx64] = mf;
                                v[idx64] = vf;
                                uint16_t b16 = _f32_to_bf16_rn_scalar(pnew);
                                bp[tc + c] = b16;
                                uint16_t ab = b16 & 0x7FFFu;
                                if (ab <= 0x7F80u && ab > smax) smax = ab;
                            }
                            tile_vmax[t] = vmax;
                            tile_smax[t] = smax;
                        }
                    }

                    for (int64_t t = 0; t < nt_sub; ++t) {
                        uint32_t exp_byte = 0;
                        _ue8m0_from_bf16_vmax(tile_vmax[t], tile_smax[t], &inv_sc_arr[t], &exp_byte);
                        int64_t kt = kt0 + t;
                        tw_row[kt >> 2] |= (int32_t)((exp_byte & 0xFFu) << ((kt & 3) * 8));
                    }

                    for (int64_t r = 0; r < rows; ++r) {
                        _quant_strip_pass2_row(
                            strip_bf16 + r * stride_bp,
                            q + b_off + (r0 + r) * K + c_base,
                            nt_sub,
                            cols_total,
                            inv_sc_arr,
                            can_stream
                        );
                    }
                }
            }
            if (can_stream) _mm_sfence();
        }
    }
    return alloc_failed ? -1 : 0;
}

static inline void _f32_to_bf16_rn_range(uint16_t* __restrict__ dp, const float* __restrict__ sp, int64_t count) {
    int64_t n_vec = count & ~15LL;
    for (int64_t i = 0; i < n_vec; i += 16) {
        __m256i bf = _f32_to_bf16_rn_16(_mm512_loadu_ps(sp + i));
        _mm256_storeu_si256((__m256i*)(dp + i), bf);
    }
    for (int64_t i = n_vec; i < count; ++i) {
        dp[i] = _f32_to_bf16_rn_scalar(sp[i]);
    }
}

#else /* !IK_HAS_AVX512: portable C99 (ARM64 Grace / non-AVX-512 x86_64) */

static inline uint8_t _f32_to_e4m3fn_scalar(float v) {
    uint32_t u;
    __builtin_memcpy(&u, &v, 4);
    uint32_t sign32 = u & 0x80000000u;
    uint32_t abs_u = u & 0x7FFFFFFFu;
    float abs_f;
    __builtin_memcpy(&abs_f, &abs_u, 4);
    uint32_t mag;
    if (abs_u > 0x7F800000u) {
        mag = 0x7Fu;
    } else if (abs_u >= 0x43E00000u) {
        mag = 0x7Eu;
    } else if (abs_u < 0x3C800000u) {
        float tmp = abs_f + 16384.0f;
        uint32_t tmp_u;
        __builtin_memcpy(&tmp_u, &tmp, 4);
        mag = tmp_u - 0x46800000u;
    } else {
        uint32_t shifted = abs_u - 0x3C000000u;
        uint32_t lsb = (shifted >> 20) & 1u;
        mag = (shifted + 0x7FFFFu + lsb) >> 20;
    }
    return (uint8_t)((sign32 >> 24) | mag);
}

static inline void _ue8m0_from_bf16_smax(uint16_t m16, float* out_inv_sc, uint32_t* out_exp_byte) {
    uint32_t mu32 = ((uint32_t)m16) << 16;
    float blk_max;
    __builtin_memcpy(&blk_max, &mu32, 4);
    const uint32_t floor_bits = 0x38D1B717u;
    float floor_f;
    __builtin_memcpy(&floor_f, &floor_bits, 4);
    float mx = (blk_max > floor_f) ? blk_max : floor_f;
    uint32_t mx_bits;
    __builtin_memcpy(&mx_bits, &mx, 4);
    mx_bits = mx_bits + 0x001FFFFFu;
    uint32_t exp_bits = (mx_bits & 0x7F800000u) - 0x04000000u;
    uint32_t inv_bits = 0x7F000000u - exp_bits;
    __builtin_memcpy(out_inv_sc, &inv_bits, 4);
    *out_exp_byte = exp_bits >> 23;
}

static inline void _quant_strip_pass2_row(
    const uint16_t* __restrict__ bp,
    uint8_t* __restrict__ qp,
    int64_t nt_sub,
    int64_t cols_total,
    const float* __restrict__ inv_sc_arr
) {
    for (int64_t t = 0; t < nt_sub; ++t) {
        int64_t tc = t * 128;
        int64_t cols = (tc + 128 <= cols_total) ? 128 : (cols_total - tc);
        float inv_sc = inv_sc_arr[t];
        for (int64_t c = 0; c < cols; ++c) {
            qp[tc + c] = _f32_to_e4m3fn_scalar(_bf16_to_f32_scalar(bp[tc + c]) * inv_sc);
        }
    }
}

void adamw_f32p_bf16g_f32mv(
    float* __restrict__ p,
    const uint16_t* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    int64_t n,
    float lr, float beta1, float beta2, float wd, float eps,
    float bc1_inv, float bc2_inv_sqrt, float grad_scale, int maximize,
    int num_threads
) {
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;
    const float step_size = lr * bc1_inv;
    const float wd_scale = 1.0f - lr * wd;
    const float eff_gs = maximize ? -grad_scale : grad_scale;
    const int do_gs = (eff_gs != 1.0f);
    #pragma omp parallel for num_threads(num_threads) if(n >= 16384 && num_threads > 1) schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        float gf = _bf16_to_f32_scalar(g[i]);
        if (do_gs) gf *= eff_gs;
        float pf = p[i] * wd_scale;
        float mf = fmaf(one_minus_b1, gf, beta1 * m[i]);
        float vf = fmaf(one_minus_b2, gf * gf, beta2 * v[i]);
        float denom = fmaf(sqrtf(vf), bc2_inv_sqrt, eps);
        p[i] = fmaf(-step_size, mf / denom, pf);
        m[i] = mf;
        v[i] = vf;
    }
}

void adamw_f32p_bf16mv_sr(
    float* __restrict__ p,
    const void* __restrict__ g_raw,
    uint16_t* __restrict__ m,
    uint16_t* __restrict__ v,
    int64_t n,
    int g_is_bf16,
    float lr, float beta1, float beta2, float wd, float eps,
    float bc1_inv, float bc2_inv_sqrt, float grad_scale, int maximize,
    uint32_t seed, int num_threads
) {
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;
    const float step_size = lr * bc1_inv;
    const float wd_scale = 1.0f - lr * wd;
    const float eff_gs = maximize ? -grad_scale : grad_scale;
    const int do_gs = (eff_gs != 1.0f);
    const uint16_t* g_bf = (const uint16_t*)g_raw;
    const float* g_f32 = (const float*)g_raw;
    #pragma omp parallel for num_threads(num_threads) if(n >= 16384 && num_threads > 1) schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        float gf = g_is_bf16 ? _bf16_to_f32_scalar(g_bf[i]) : g_f32[i];
        if (do_gs) gf *= eff_gs;
        float pf = p[i] * wd_scale;
        float mf = fmaf(one_minus_b1, gf, beta1 * _bf16_to_f32_scalar(m[i]));
        float vf = fmaf(one_minus_b2, gf * gf, beta2 * _bf16_to_f32_scalar(v[i]));
        float denom = fmaf(sqrtf(vf), bc2_inv_sqrt, eps);
        p[i] = fmaf(-step_size, mf / denom, pf);
        _f32_to_bf16_sr_pair_scalar(m + i, mf, v + i, vf, i, seed);
    }
}

double bf16_sum_sq(const uint16_t* __restrict__ g, int64_t n, int num_threads) {
    double total = 0.0;
    #pragma omp parallel for num_threads(num_threads) if(n >= 32768 && num_threads > 1) reduction(+:total) schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        double v = (double)_bf16_to_f32_scalar(g[i]);
        total += v * v;
    }
    return total;
}

void bf16_copy_nt(uint16_t* __restrict__ dst, const uint16_t* __restrict__ src, int64_t n, int num_threads) {
    if (n <= 0) return;
    #pragma omp parallel for num_threads(num_threads) if(n >= 65536 && num_threads > 1) schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        dst[i] = src[i];
    }
}

double bf16_copy_nt_sum_sq(uint16_t* __restrict__ dst, const uint16_t* __restrict__ src, int64_t n, int num_threads) {
    if (n <= 0) return 0.0;
    double total = 0.0;
    #pragma omp parallel for num_threads(num_threads) if(n >= 65536 && num_threads > 1) reduction(+:total) schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        uint16_t b = src[i];
        dst[i] = b;
        double v = (double)_bf16_to_f32_scalar(b);
        total += v * v;
    }
    return total;
}

void bf16_pair_add_to_f32(float* __restrict__ dst, const uint16_t* __restrict__ prev, const uint16_t* __restrict__ src, int64_t n, int num_threads) {
    if (n <= 0) return;
    #pragma omp parallel for num_threads(num_threads) if(n >= 32768 && num_threads > 1) schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        dst[i] = _bf16_to_f32_scalar(prev[i]) + _bf16_to_f32_scalar(src[i]);
    }
}

double bf16_pair_add_to_f32_sum_sq(float* __restrict__ dst, const uint16_t* __restrict__ prev, const uint16_t* __restrict__ src, int64_t n, int num_threads) {
    if (n <= 0) return 0.0;
    double total = 0.0;
    #pragma omp parallel for num_threads(num_threads) if(n >= 32768 && num_threads > 1) reduction(+:total) schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        float s = _bf16_to_f32_scalar(prev[i]) + _bf16_to_f32_scalar(src[i]);
        dst[i] = s;
        total += (double)s * (double)s;
    }
    return total;
}

void f32_add_bf16_inplace(float* __restrict__ dst, const uint16_t* __restrict__ src, int64_t n, int num_threads) {
    if (n <= 0) return;
    #pragma omp parallel for num_threads(num_threads) if(n >= 32768 && num_threads > 1) schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        dst[i] += _bf16_to_f32_scalar(src[i]);
    }
}

double f32_add_bf16_inplace_sum_sq(float* __restrict__ dst, const uint16_t* __restrict__ src, int64_t n, int num_threads) {
    if (n <= 0) return 0.0;
    double total = 0.0;
    #pragma omp parallel for num_threads(num_threads) if(n >= 32768 && num_threads > 1) reduction(+:total) schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        float s = dst[i] + _bf16_to_f32_scalar(src[i]);
        dst[i] = s;
        total += (double)s * (double)s;
    }
    return total;
}

double f32_add_inplace_sum_sq(float* __restrict__ dst, const float* __restrict__ src, int64_t n, int num_threads) {
    if (n <= 0) return 0.0;
    double total = 0.0;
    #pragma omp parallel for num_threads(num_threads) if(n >= 32768 && num_threads > 1) reduction(+:total) schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        float s = dst[i] + src[i];
        dst[i] = s;
        total += (double)s * (double)s;
    }
    return total;
}

int fp8_quant_weight_128x128_cpu(
    const void* __restrict__ w_raw,
    uint8_t* __restrict__ q,
    int32_t* __restrict__ tw,
    int64_t B, int64_t N, int64_t K,
    int in_is_bf16,
    int num_threads
) {
    if (B <= 0 || N <= 0 || K <= 0) return 0;
    const int64_t n_tiles = (N + 127) / 128;
    const int64_t k_tiles = (K + 127) / 128;
    const int64_t k_packed = (k_tiles + 3) / 4;
    const int64_t total_strips = B * n_tiles;
    const int64_t k_super_tiles = (k_tiles <= 48) ? k_tiles : 48;
    const int64_t k_super = k_super_tiles * 128;
    const float* w_f32 = (const float*)w_raw;
    const uint16_t* w_bf = (const uint16_t*)w_raw;
    int alloc_failed = 0;

    #pragma omp parallel num_threads(num_threads) if(total_strips >= 2 && B * N * K >= 32768 && num_threads > 1)
    {
        uint16_t* strip_bf16 = _get_tls_fp8_strip((size_t)128 * (size_t)k_super);
        if (strip_bf16 == NULL) {
            #pragma omp atomic write
            alloc_failed = 1;
        }
        #pragma omp barrier
        if (!alloc_failed) {
            uint16_t tile_smax[48];
            float inv_sc_arr[48];
            #pragma omp for schedule(static) nowait
            for (int64_t strip = 0; strip < total_strips; ++strip) {
                int64_t b = strip / n_tiles;
                int64_t nt = strip % n_tiles;
                int64_t r0 = nt * 128;
                int64_t rows = (r0 + 128 <= N) ? 128 : (N - r0);
                int64_t b_off = b * N * K;
                int32_t* tw_row = tw + (b * n_tiles + nt) * k_packed;
                for (int64_t kp = 0; kp < k_packed; ++kp) tw_row[kp] = 0;
                for (int64_t kt0 = 0; kt0 < k_tiles; kt0 += k_super_tiles) {
                    int64_t nt_sub = (kt0 + k_super_tiles <= k_tiles) ? k_super_tiles : (k_tiles - kt0);
                    int64_t c_base = kt0 * 128;
                    int64_t cols_total = (c_base + nt_sub * 128 <= K) ? (nt_sub * 128) : (K - c_base);
                    int64_t stride_bp = nt_sub * 128;
                    for (int64_t t = 0; t < nt_sub; ++t) tile_smax[t] = 0;
                    for (int64_t r = 0; r < rows; ++r) {
                        int64_t row_off = b_off + (r0 + r) * K + c_base;
                        uint16_t* bp = strip_bf16 + r * stride_bp;
                        for (int64_t t = 0; t < nt_sub; ++t) {
                            int64_t tc = t * 128;
                            int64_t cols = (tc + 128 <= cols_total) ? 128 : (cols_total - tc);
                            uint16_t smax = tile_smax[t];
                            if (in_is_bf16) {
                                const uint16_t* rp = w_bf + row_off + tc;
                                for (int64_t c = 0; c < cols; ++c) {
                                    uint16_t b16 = rp[c];
                                    bp[tc + c] = b16;
                                    uint16_t ab = b16 & 0x7FFFu;
                                    if (ab <= 0x7F80u && ab > smax) smax = ab;
                                }
                            } else {
                                const float* rp = w_f32 + row_off + tc;
                                for (int64_t c = 0; c < cols; ++c) {
                                    uint16_t b16 = _f32_to_bf16_rn_scalar(rp[c]);
                                    bp[tc + c] = b16;
                                    uint16_t ab = b16 & 0x7FFFu;
                                    if (ab <= 0x7F80u && ab > smax) smax = ab;
                                }
                            }
                            tile_smax[t] = smax;
                        }
                    }
                    for (int64_t t = 0; t < nt_sub; ++t) {
                        uint32_t exp_byte = 0;
                        _ue8m0_from_bf16_smax(tile_smax[t], &inv_sc_arr[t], &exp_byte);
                        int64_t kt = kt0 + t;
                        tw_row[kt >> 2] |= (int32_t)((exp_byte & 0xFFu) << ((kt & 3) * 8));
                    }
                    for (int64_t r = 0; r < rows; ++r) {
                        _quant_strip_pass2_row(strip_bf16 + r * stride_bp, q + b_off + (r0 + r) * K + c_base, nt_sub, cols_total, inv_sc_arr);
                    }
                }
            }
        }
    }
    return alloc_failed ? -1 : 0;
}

int adamw_f32p_bf16mv_sr_fp8_quant(
    float* __restrict__ p,
    const void* __restrict__ g_raw,
    uint16_t* __restrict__ m,
    uint16_t* __restrict__ v,
    uint8_t* __restrict__ q,
    int32_t* __restrict__ tw,
    int64_t B, int64_t N, int64_t K,
    int g_is_bf16,
    float lr, float beta1, float beta2, float wd, float eps,
    float bc1_inv, float bc2_inv_sqrt, float grad_scale, int maximize,
    uint32_t seed, int num_threads
) {
    if (B <= 0 || N <= 0 || K <= 0) return 0;
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;
    const float step_size = lr * bc1_inv;
    const float wd_scale = 1.0f - lr * wd;
    const float eff_gs = maximize ? -grad_scale : grad_scale;
    const int do_gs = (eff_gs != 1.0f);
    const int64_t n_tiles = (N + 127) / 128;
    const int64_t k_tiles = (K + 127) / 128;
    const int64_t k_packed = (k_tiles + 3) / 4;
    const int64_t total_strips = B * n_tiles;
    const int64_t k_super_tiles = (k_tiles <= 48) ? k_tiles : 48;
    const int64_t k_super = k_super_tiles * 128;
    const uint16_t* g_bf = (const uint16_t*)g_raw;
    const float* g_f32 = (const float*)g_raw;
    int alloc_failed = 0;

    #pragma omp parallel num_threads(num_threads) if(total_strips >= 2 && B * N * K >= 16384 && num_threads > 1)
    {
        uint16_t* strip_bf16 = _get_tls_fp8_strip((size_t)128 * (size_t)k_super);
        if (strip_bf16 == NULL) {
            #pragma omp atomic write
            alloc_failed = 1;
        }
        #pragma omp barrier
        if (!alloc_failed) {
            uint16_t tile_smax[48];
            float inv_sc_arr[48];
            #pragma omp for schedule(static) nowait
            for (int64_t strip = 0; strip < total_strips; ++strip) {
                int64_t b = strip / n_tiles;
                int64_t nt = strip % n_tiles;
                int64_t r0 = nt * 128;
                int64_t rows = (r0 + 128 <= N) ? 128 : (N - r0);
                int64_t b_off = b * N * K;
                int32_t* tw_row = tw + (b * n_tiles + nt) * k_packed;
                for (int64_t kp = 0; kp < k_packed; ++kp) tw_row[kp] = 0;
                for (int64_t kt0 = 0; kt0 < k_tiles; kt0 += k_super_tiles) {
                    int64_t nt_sub = (kt0 + k_super_tiles <= k_tiles) ? k_super_tiles : (k_tiles - kt0);
                    int64_t c_base = kt0 * 128;
                    int64_t cols_total = (c_base + nt_sub * 128 <= K) ? (nt_sub * 128) : (K - c_base);
                    int64_t stride_bp = nt_sub * 128;
                    for (int64_t t = 0; t < nt_sub; ++t) tile_smax[t] = 0;
                    for (int64_t r = 0; r < rows; ++r) {
                        int64_t row_off = b_off + (r0 + r) * K + c_base;
                        uint16_t* bp = strip_bf16 + r * stride_bp;
                        for (int64_t t = 0; t < nt_sub; ++t) {
                            int64_t tc = t * 128;
                            int64_t cols = (tc + 128 <= cols_total) ? 128 : (cols_total - tc);
                            uint16_t smax = tile_smax[t];
                            for (int64_t c = 0; c < cols; ++c) {
                                int64_t idx64 = row_off + tc + c;
                                float gf = g_is_bf16 ? _bf16_to_f32_scalar(g_bf[idx64]) : g_f32[idx64];
                                if (do_gs) gf *= eff_gs;
                                float pf = p[idx64] * wd_scale;
                                float mf = fmaf(one_minus_b1, gf, beta1 * _bf16_to_f32_scalar(m[idx64]));
                                float vf = fmaf(one_minus_b2, gf * gf, beta2 * _bf16_to_f32_scalar(v[idx64]));
                                float denom = fmaf(sqrtf(vf), bc2_inv_sqrt, eps);
                                float pnew = fmaf(-step_size, mf / denom, pf);
                                p[idx64] = pnew;
                                _f32_to_bf16_sr_pair_scalar(m + idx64, mf, v + idx64, vf, idx64, seed);
                                uint16_t b16 = _f32_to_bf16_rn_scalar(pnew);
                                bp[tc + c] = b16;
                                uint16_t ab = b16 & 0x7FFFu;
                                if (ab <= 0x7F80u && ab > smax) smax = ab;
                            }
                            tile_smax[t] = smax;
                        }
                    }
                    for (int64_t t = 0; t < nt_sub; ++t) {
                        uint32_t exp_byte = 0;
                        _ue8m0_from_bf16_smax(tile_smax[t], &inv_sc_arr[t], &exp_byte);
                        int64_t kt = kt0 + t;
                        tw_row[kt >> 2] |= (int32_t)((exp_byte & 0xFFu) << ((kt & 3) * 8));
                    }
                    for (int64_t r = 0; r < rows; ++r) {
                        _quant_strip_pass2_row(strip_bf16 + r * stride_bp, q + b_off + (r0 + r) * K + c_base, nt_sub, cols_total, inv_sc_arr);
                    }
                }
            }
        }
    }
    return alloc_failed ? -1 : 0;
}

int adamw_f32p_bf16mv_sr_fp8_quant_oop(
    const float* __restrict__ p_in,
    float* __restrict__ p_out,
    const void* __restrict__ g_raw,
    const uint16_t* __restrict__ m_in,
    uint16_t* __restrict__ m_out,
    const uint16_t* __restrict__ v_in,
    uint16_t* __restrict__ v_out,
    uint8_t* __restrict__ q,
    int32_t* __restrict__ tw,
    int64_t B, int64_t N, int64_t K,
    int g_is_bf16,
    float lr, float beta1, float beta2, float wd, float eps,
    float bc1_inv, float bc2_inv_sqrt, float grad_scale, int maximize,
    uint32_t seed, int num_threads,
    const int* cancel_flag
) {
    if (B <= 0 || N <= 0 || K <= 0) return 0;
    if (cancel_flag != NULL && __atomic_load_n(cancel_flag, __ATOMIC_RELAXED) != 0) return 1;
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;
    const float step_size = lr * bc1_inv;
    const float wd_scale = 1.0f - lr * wd;
    const float eff_gs = maximize ? -grad_scale : grad_scale;
    const int do_gs = (eff_gs != 1.0f);
    const int64_t n_tiles = (N + 127) / 128;
    const int64_t k_tiles = (K + 127) / 128;
    const int64_t k_packed = (k_tiles + 3) / 4;
    const int64_t total_strips = B * n_tiles;
    const int64_t k_super_tiles = (k_tiles <= 48) ? k_tiles : 48;
    const int64_t k_super = k_super_tiles * 128;
    const uint16_t* g_bf = (const uint16_t*)g_raw;
    const float* g_f32 = (const float*)g_raw;
    int alloc_failed = 0;
    int was_cancelled = 0;

    #pragma omp parallel num_threads(num_threads) if(total_strips >= 2 && B * N * K >= 16384 && num_threads > 1)
    {
        uint16_t* strip_bf16 = _get_tls_fp8_strip((size_t)128 * (size_t)k_super);
        if (strip_bf16 == NULL) {
            #pragma omp atomic write
            alloc_failed = 1;
        }
        #pragma omp barrier
        if (!alloc_failed) {
            uint16_t tile_smax[48];
            float inv_sc_arr[48];
            #pragma omp for schedule(static) nowait
            for (int64_t strip = 0; strip < total_strips; ++strip) {
                if (cancel_flag != NULL && __atomic_load_n(cancel_flag, __ATOMIC_RELAXED) != 0) {
                    #pragma omp atomic write
                    was_cancelled = 1;
                    continue;
                }
                int64_t b = strip / n_tiles;
                int64_t nt = strip % n_tiles;
                int64_t r0 = nt * 128;
                int64_t rows = (r0 + 128 <= N) ? 128 : (N - r0);
                int64_t b_off = b * N * K;
                int32_t* tw_row = tw + (b * n_tiles + nt) * k_packed;
                for (int64_t kp = 0; kp < k_packed; ++kp) tw_row[kp] = 0;
                for (int64_t kt0 = 0; kt0 < k_tiles; kt0 += k_super_tiles) {
                    if (cancel_flag != NULL && __atomic_load_n(cancel_flag, __ATOMIC_RELAXED) != 0) {
                        #pragma omp atomic write
                        was_cancelled = 1;
                        break;
                    }
                    int64_t nt_sub = (kt0 + k_super_tiles <= k_tiles) ? k_super_tiles : (k_tiles - kt0);
                    int64_t c_base = kt0 * 128;
                    int64_t cols_total = (c_base + nt_sub * 128 <= K) ? (nt_sub * 128) : (K - c_base);
                    int64_t stride_bp = nt_sub * 128;
                    for (int64_t t = 0; t < nt_sub; ++t) tile_smax[t] = 0;
                    for (int64_t r = 0; r < rows; ++r) {
                        int64_t row_off = b_off + (r0 + r) * K + c_base;
                        uint16_t* bp = strip_bf16 + r * stride_bp;
                        for (int64_t t = 0; t < nt_sub; ++t) {
                            int64_t tc = t * 128;
                            int64_t cols = (tc + 128 <= cols_total) ? 128 : (cols_total - tc);
                            uint16_t smax = tile_smax[t];
                            for (int64_t c = 0; c < cols; ++c) {
                                int64_t idx = row_off + tc + c;
                                float fg = g_is_bf16 ? _bf16_to_f32_scalar(g_bf[idx]) : g_f32[idx];
                                if (do_gs) fg *= eff_gs;
                                float fp = p_in[idx] * wd_scale;
                                float fm = fmaf(one_minus_b1, fg, beta1 * _bf16_to_f32_scalar(m_in[idx]));
                                float fv = fmaf(one_minus_b2, fg * fg, beta2 * _bf16_to_f32_scalar(v_in[idx]));
                                float denom = fmaf(sqrtf(fv), bc2_inv_sqrt, eps);
                                float pnew = fmaf(-step_size, fm / denom, fp);
                                p_out[idx] = pnew;
                                _f32_to_bf16_sr_pair_scalar(m_out + idx, fm, v_out + idx, fv, idx, seed);
                                uint16_t b16 = _f32_to_bf16_rn_scalar(pnew);
                                bp[tc + c] = b16;
                                uint16_t ab = b16 & 0x7FFFu;
                                if (ab <= 0x7F80u && ab > smax) smax = ab;
                            }
                            tile_smax[t] = smax;
                        }
                    }
                    for (int64_t t = 0; t < nt_sub; ++t) {
                        uint32_t exp_byte = 0;
                        _ue8m0_from_bf16_smax(tile_smax[t], &inv_sc_arr[t], &exp_byte);
                        int64_t kt = kt0 + t;
                        tw_row[kt >> 2] |= (int32_t)((exp_byte & 0xFFu) << ((kt & 3) * 8));
                    }
                    for (int64_t r = 0; r < rows; ++r) {
                        _quant_strip_pass2_row(strip_bf16 + r * stride_bp, q + b_off + (r0 + r) * K + c_base, nt_sub, cols_total, inv_sc_arr);
                    }
                }
            }
        }
    }
    if (alloc_failed) return -1;
    if (was_cancelled || (cancel_flag != NULL && __atomic_load_n(cancel_flag, __ATOMIC_RELAXED) != 0)) return 1;
    return 0;
}

int adamw_f32p_f32mv_fp8_quant(
    float* __restrict__ p,
    const void* __restrict__ g_raw,
    float* __restrict__ m,
    float* __restrict__ v,
    uint8_t* __restrict__ q,
    int32_t* __restrict__ tw,
    int64_t B, int64_t N, int64_t K,
    int g_is_bf16,
    float lr, float beta1, float beta2, float wd, float eps,
    float bc1_inv, float bc2_inv_sqrt, float grad_scale, int maximize,
    int num_threads
) {
    if (B <= 0 || N <= 0 || K <= 0) return 0;
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;
    const float step_size = lr * bc1_inv;
    const float wd_scale = 1.0f - lr * wd;
    const float eff_gs = maximize ? -grad_scale : grad_scale;
    const int do_gs = (eff_gs != 1.0f);
    const int64_t n_tiles = (N + 127) / 128;
    const int64_t k_tiles = (K + 127) / 128;
    const int64_t k_packed = (k_tiles + 3) / 4;
    const int64_t total_strips = B * n_tiles;
    const int64_t k_super_tiles = (k_tiles <= 48) ? k_tiles : 48;
    const int64_t k_super = k_super_tiles * 128;
    const uint16_t* g_bf = (const uint16_t*)g_raw;
    const float* g_f32 = (const float*)g_raw;
    int alloc_failed = 0;

    #pragma omp parallel num_threads(num_threads) if(total_strips >= 2 && B * N * K >= 16384 && num_threads > 1)
    {
        uint16_t* strip_bf16 = _get_tls_fp8_strip((size_t)128 * (size_t)k_super);
        if (strip_bf16 == NULL) {
            #pragma omp atomic write
            alloc_failed = 1;
        }
        #pragma omp barrier
        if (!alloc_failed) {
            uint16_t tile_smax[48];
            float inv_sc_arr[48];
            #pragma omp for schedule(static) nowait
            for (int64_t strip = 0; strip < total_strips; ++strip) {
                int64_t b = strip / n_tiles;
                int64_t nt = strip % n_tiles;
                int64_t r0 = nt * 128;
                int64_t rows = (r0 + 128 <= N) ? 128 : (N - r0);
                int64_t b_off = b * N * K;
                int32_t* tw_row = tw + (b * n_tiles + nt) * k_packed;
                for (int64_t kp = 0; kp < k_packed; ++kp) tw_row[kp] = 0;
                for (int64_t kt0 = 0; kt0 < k_tiles; kt0 += k_super_tiles) {
                    int64_t nt_sub = (kt0 + k_super_tiles <= k_tiles) ? k_super_tiles : (k_tiles - kt0);
                    int64_t c_base = kt0 * 128;
                    int64_t cols_total = (c_base + nt_sub * 128 <= K) ? (nt_sub * 128) : (K - c_base);
                    int64_t stride_bp = nt_sub * 128;
                    for (int64_t t = 0; t < nt_sub; ++t) tile_smax[t] = 0;
                    for (int64_t r = 0; r < rows; ++r) {
                        int64_t row_off = b_off + (r0 + r) * K + c_base;
                        uint16_t* bp = strip_bf16 + r * stride_bp;
                        for (int64_t t = 0; t < nt_sub; ++t) {
                            int64_t tc = t * 128;
                            int64_t cols = (tc + 128 <= cols_total) ? 128 : (cols_total - tc);
                            uint16_t smax = tile_smax[t];
                            for (int64_t c = 0; c < cols; ++c) {
                                int64_t idx64 = row_off + tc + c;
                                float gf = g_is_bf16 ? _bf16_to_f32_scalar(g_bf[idx64]) : g_f32[idx64];
                                if (do_gs) gf *= eff_gs;
                                float pf = p[idx64] * wd_scale;
                                float mf = fmaf(one_minus_b1, gf, beta1 * m[idx64]);
                                float vf = fmaf(one_minus_b2, gf * gf, beta2 * v[idx64]);
                                float denom = fmaf(sqrtf(vf), bc2_inv_sqrt, eps);
                                float pnew = fmaf(-step_size, mf / denom, pf);
                                p[idx64] = pnew;
                                m[idx64] = mf;
                                v[idx64] = vf;
                                uint16_t b16 = _f32_to_bf16_rn_scalar(pnew);
                                bp[tc + c] = b16;
                                uint16_t ab = b16 & 0x7FFFu;
                                if (ab <= 0x7F80u && ab > smax) smax = ab;
                            }
                            tile_smax[t] = smax;
                        }
                    }
                    for (int64_t t = 0; t < nt_sub; ++t) {
                        uint32_t exp_byte = 0;
                        _ue8m0_from_bf16_smax(tile_smax[t], &inv_sc_arr[t], &exp_byte);
                        int64_t kt = kt0 + t;
                        tw_row[kt >> 2] |= (int32_t)((exp_byte & 0xFFu) << ((kt & 3) * 8));
                    }
                    for (int64_t r = 0; r < rows; ++r) {
                        _quant_strip_pass2_row(strip_bf16 + r * stride_bp, q + b_off + (r0 + r) * K + c_base, nt_sub, cols_total, inv_sc_arr);
                    }
                }
            }
        }
    }
    return alloc_failed ? -1 : 0;
}

static inline void _f32_to_bf16_rn_range(uint16_t* __restrict__ dp, const float* __restrict__ sp, int64_t count) {
    for (int64_t i = 0; i < count; ++i) {
        dp[i] = _f32_to_bf16_rn_scalar(sp[i]);
    }
}

#endif /* IK_HAS_AVX512 */

/* ---- Shared batch-pack CPU offload shards into a contiguous staging buffer ----
 * mode == 0: raw memcpy of src_counts[t] bytes.
 * mode == 1: exact 0-ULP IEEE-754 RN-even float32->bfloat16 of src_counts[t] float32 elems.
 */
void pack_cpu_shards_batch(
    uint8_t* __restrict__ dst_bytes,
    const int64_t* __restrict__ dst_byte_offsets,
    const uintptr_t* __restrict__ src_ptrs,
    const int64_t* __restrict__ src_counts,
    const int32_t* __restrict__ src_modes,
    int64_t n_tensors,
    int64_t total_out_bytes,
    int64_t max_out_bytes,
    int num_threads
) {
    if (n_tensors <= 0) return;
    if (max_out_bytes >= (512LL * 1024LL) && total_out_bytes >= (512LL * 1024LL) && num_threads > 1) {
        /* Single barrier-free parallel region across all tensors in the FSDP group. */
        #pragma omp parallel num_threads(num_threads)
        {
            const int tid = omp_get_thread_num();
            const int nthr = omp_get_num_threads();
            for (int64_t t = 0; t < n_tensors; ++t) {
                int64_t count = src_counts[t];
                if (count <= 0) continue;
                uint8_t* dst = dst_bytes + dst_byte_offsets[t];
                const void* src = (const void*)src_ptrs[t];
                if (src_modes[t] == 1) {
                    const float* sp = (const float*)src;
                    uint16_t* dp = (uint16_t*)dst;
                    if (count >= 131072) {
#if IK_HAS_AVX512
                        int64_t n_vec = count & ~15LL;
                        int64_t n_chunks = n_vec >> 4;
                        int64_t c_lo = (n_chunks * (int64_t)tid) / nthr;
                        int64_t c_hi = (n_chunks * (int64_t)(tid + 1)) / nthr;
                        int64_t lo = c_lo << 4;
                        int64_t hi = c_hi << 4;
                        _f32_to_bf16_rn_range(dp + lo, sp + lo, hi - lo);
                        if (tid == 0) {
                            for (int64_t i = n_vec; i < count; ++i) {
                                dp[i] = _f32_to_bf16_rn_scalar(sp[i]);
                            }
                        }
#else
                        int64_t lo = (count * (int64_t)tid) / nthr;
                        int64_t hi = (count * (int64_t)(tid + 1)) / nthr;
                        _f32_to_bf16_rn_range(dp + lo, sp + lo, hi - lo);
#endif
                    } else if (tid == (int)(t % nthr)) {
                        _f32_to_bf16_rn_range(dp, sp, count);
                    }
                } else {
                    if (count >= (512LL * 1024LL)) {
                        const uint8_t* sp = (const uint8_t*)src;
                        int64_t lo = (count * (int64_t)tid) / nthr;
                        int64_t hi = (count * (int64_t)(tid + 1)) / nthr;
                        if (lo < hi) memcpy(dst + lo, sp + lo, (size_t)(hi - lo));
                    } else if (tid == (int)(t % nthr)) {
                        memcpy(dst, src, (size_t)count);
                    }
                }
            }
        }
        return;
    }

    #pragma omp parallel for num_threads(num_threads) if(total_out_bytes >= (512LL * 1024LL) && n_tensors >= 4 && num_threads > 1) schedule(guided)
    for (int64_t t = 0; t < n_tensors; ++t) {
        int64_t count = src_counts[t];
        if (count <= 0) continue;
        uint8_t* dst = dst_bytes + dst_byte_offsets[t];
        const void* src = (const void*)src_ptrs[t];
        if (src_modes[t] == 1) {
            _f32_to_bf16_rn_range((uint16_t*)dst, (const float*)src, count);
        } else {
            memcpy(dst, src, (size_t)count);
        }
    }
}
