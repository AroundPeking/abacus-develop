#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_hip.h"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace ModuleRI
{
namespace fe
{
namespace
{

using Complex = std::complex<double>;

inline void hip_check(hipError_t err, const char* file, int line)
{
    if (err != hipSuccess)
    {
        throw std::runtime_error(std::string("HIP error at ") + file + ":" + std::to_string(line) + ": "
                                 + hipGetErrorString(err));
    }
}

inline void hipblas_check(hipblasStatus_t st, const char* file, int line)
{
    if (st != HIPBLAS_STATUS_SUCCESS)
    {
        throw std::runtime_error(std::string("hipBLAS error at ") + file + ":" + std::to_string(line)
                                 + ": status=" + std::to_string(static_cast<int>(st)));
    }
}

#define HIP_CHECK(call) hip_check((call), __FILE__, __LINE__)
#define HIPBLAS_CHECK(call) hipblas_check((call), __FILE__, __LINE__)

inline const hipblasDoubleComplex* as_hb(const hipDoubleComplex* ptr)
{
    return reinterpret_cast<const hipblasDoubleComplex*>(ptr);
}

inline hipblasDoubleComplex* as_hb(hipDoubleComplex* ptr)
{
    return reinterpret_cast<hipblasDoubleComplex*>(ptr);
}

inline hipblasStatus_t zgemm_wrap(
    hipblasHandle_t h, hipblasOperation_t ta, hipblasOperation_t tb,
    int m, int n, int k,
    const hipDoubleComplex* alpha,
    const hipDoubleComplex* A, int lda,
    const hipDoubleComplex* B, int ldb,
    const hipDoubleComplex* beta,
    hipDoubleComplex* C, int ldc)
{
    return hipblasZgemm(h, ta, tb, m, n, k, as_hb(alpha), as_hb(A), lda, as_hb(B), ldb, as_hb(beta), as_hb(C), ldc);
}

inline hipblasStatus_t zgemm_strided_wrap(
    hipblasHandle_t h, hipblasOperation_t ta, hipblasOperation_t tb,
    int m, int n, int k,
    const hipDoubleComplex* alpha,
    const hipDoubleComplex* A, int lda, long long strideA,
    const hipDoubleComplex* B, int ldb, long long strideB,
    const hipDoubleComplex* beta,
    hipDoubleComplex* C, int ldc, long long strideC,
    int batchCount)
{
    return hipblasZgemmStridedBatched(h, ta, tb, m, n, k, as_hb(alpha), as_hb(A), lda, strideA,
                                      as_hb(B), ldb, strideB, as_hb(beta), as_hb(C), ldc, strideC, batchCount);
}

struct HipDeviceMetric
{
    double abs_det;
    double half_g[6];
    double inv_j[9];
};

// ============================================================================
// Device helper arithmetic for hipDoubleComplex
// ============================================================================

__device__ __forceinline__ hipDoubleComplex dc_make(double r, double i)
{
    return make_hipDoubleComplex(r, i);
}

__device__ __forceinline__ hipDoubleComplex dc_add(hipDoubleComplex a, hipDoubleComplex b)
{
    return make_hipDoubleComplex(a.x + b.x, a.y + b.y);
}

__device__ __forceinline__ hipDoubleComplex dc_sub(hipDoubleComplex a, hipDoubleComplex b)
{
    return make_hipDoubleComplex(a.x - b.x, a.y - b.y);
}

__device__ __forceinline__ hipDoubleComplex dc_mul(hipDoubleComplex a, hipDoubleComplex b)
{
    return make_hipDoubleComplex(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__device__ __forceinline__ hipDoubleComplex dc_div(hipDoubleComplex a, hipDoubleComplex b)
{
    const double d = b.x * b.x + b.y * b.y;
    return make_hipDoubleComplex((a.x * b.x + a.y * b.y) / d, (a.y * b.x - a.x * b.y) / d);
}

__device__ __forceinline__ hipDoubleComplex dc_scale(double s, hipDoubleComplex a)
{
    return make_hipDoubleComplex(s * a.x, s * a.y);
}

__device__ __forceinline__ hipDoubleComplex dc_conj(hipDoubleComplex a)
{
    return make_hipDoubleComplex(a.x, -a.y);
}

__device__ __forceinline__ double dc_norm2(hipDoubleComplex a)
{
    return a.x * a.x + a.y * a.y;
}

// ============================================================================
// Phase 4: Multi-color ZERO-ATOMIC matrix-free 3D sum-factorization kernel
// (templated on USE_ATOMIC: false = conflict-free colored scatter, true = fallback)
// ============================================================================

template <int P, int QN, bool USE_ATOMIC>
__global__ void fe_apply_shifted_mf_kernel(
    int num_elems_in_launch,
    int color_offset,
    const int* __restrict__ color_elem_ids,
    int ndof,
    int ncols,
    int has_k,
    double kx,
    double ky,
    double kz,
    hipDoubleComplex eff_s,
    const double* __restrict__ b1d_g,
    const double* __restrict__ d1d_g,
    const double* __restrict__ w3d_g,
    const int* __restrict__ elem_dofs,
    const HipDeviceMetric* __restrict__ elem_metrics,
    const double* __restrict__ elem_vloc_w,
    const hipDoubleComplex* __restrict__ X,
    hipDoubleComplex* __restrict__ Y)
{
    constexpr int P2 = P * P;
    constexpr int P3 = P2 * P;
    constexpr int Q2 = QN * QN;
    constexpr int Q3 = Q2 * QN;
    constexpr int MAX_N = (P3 > Q3) ? P3 : Q3;

    const int bi = blockIdx.x;
    const int col = blockIdx.y;
    if (bi >= num_elems_in_launch || col >= ncols) { return; }
    const int e = USE_ATOMIC ? bi : color_elem_ids[color_offset + bi];

    const int tid = threadIdx.x;

    __shared__ double s_b1d[QN * P];
    __shared__ double s_d1d[QN * P];
    __shared__ hipDoubleComplex bufA[MAX_N];
    __shared__ hipDoubleComplex bufB[MAX_N];
    __shared__ hipDoubleComplex bufC[MAX_N];
    __shared__ hipDoubleComplex bufD[MAX_N];

    if (tid < QN * P)
    {
        s_b1d[tid] = b1d_g[tid];
        s_d1d[tid] = d1d_g[tid];
    }

    const std::size_t col_off = static_cast<std::size_t>(col) * static_cast<std::size_t>(ndof);
    const int* edofs = elem_dofs + static_cast<std::size_t>(e) * P3;
    int my_dof = 0;
    if (tid < P3)
    {
        my_dof = edofs[tid];
        bufA[tid] = X[col_off + my_dof];
    }
    __syncthreads();

    // Forward Stage 1: k1 -> i1, shape [QN, P, P]
    {
        hipDoubleComplex r_t1 = dc_make(0.0, 0.0);
        hipDoubleComplex r_d1 = dc_make(0.0, 0.0);
        if (tid < QN * P2)
        {
            const int i1 = tid % QN;
            const int k23 = tid / QN;
            const int u_base = k23 * P;
            const int b_base = i1 * P;
#pragma unroll
            for (int k1 = 0; k1 < P; ++k1)
            {
                const hipDoubleComplex uk = bufA[u_base + k1];
                const double bv = s_b1d[b_base + k1];
                const double dv = s_d1d[b_base + k1];
                r_t1.x += bv * uk.x;
                r_t1.y += bv * uk.y;
                r_d1.x += dv * uk.x;
                r_d1.y += dv * uk.y;
            }
        }
        __syncthreads();
        if (tid < QN * P2)
        {
            bufA[tid] = r_t1;
            bufB[tid] = r_d1;
        }
        __syncthreads();
    }

    // Forward Stage 2: k2 -> i2, shape [QN, QN, P]
    {
        hipDoubleComplex r_t2 = dc_make(0.0, 0.0);
        hipDoubleComplex r_gx2 = dc_make(0.0, 0.0);
        hipDoubleComplex r_gy2 = dc_make(0.0, 0.0);
        if (tid < Q2 * P)
        {
            const int i1 = tid % QN;
            const int rem = tid / QN;
            const int i2 = rem % QN;
            const int k3 = rem / QN;
            const int b_base = i2 * P;
#pragma unroll
            for (int k2 = 0; k2 < P; ++k2)
            {
                const int in_idx = i1 + QN * (k2 + P * k3);
                const hipDoubleComplex tv = bufA[in_idx];
                const hipDoubleComplex dv = bufB[in_idx];
                const double bk = s_b1d[b_base + k2];
                const double dk = s_d1d[b_base + k2];
                r_t2.x += bk * tv.x;
                r_t2.y += bk * tv.y;
                r_gx2.x += bk * dv.x;
                r_gx2.y += bk * dv.y;
                r_gy2.x += dk * tv.x;
                r_gy2.y += dk * tv.y;
            }
        }
        __syncthreads();
        if (tid < Q2 * P)
        {
            bufA[tid] = r_t2;
            bufB[tid] = r_gx2;
            bufC[tid] = r_gy2;
        }
        __syncthreads();
    }

    // Forward Stage 3: k3 -> i3, shape [QN, QN, QN] + Pointwise Physics
    {
        hipDoubleComplex uq = dc_make(0.0, 0.0);
        hipDoubleComplex gx = dc_make(0.0, 0.0);
        hipDoubleComplex gy = dc_make(0.0, 0.0);
        hipDoubleComplex gz = dc_make(0.0, 0.0);
        if (tid < Q3)
        {
            const int i1 = tid % QN;
            const int rem = tid / QN;
            const int i2 = rem % QN;
            const int i3 = rem / QN;
            const int b_base = i3 * P;
#pragma unroll
            for (int k3 = 0; k3 < P; ++k3)
            {
                const int in_idx = i1 + QN * (i2 + QN * k3);
                const hipDoubleComplex tv = bufA[in_idx];
                const hipDoubleComplex xv = bufB[in_idx];
                const hipDoubleComplex yv = bufC[in_idx];
                const double bk = s_b1d[b_base + k3];
                const double dk = s_d1d[b_base + k3];
                uq.x += bk * tv.x;
                uq.y += bk * tv.y;
                gx.x += bk * xv.x;
                gx.y += bk * xv.y;
                gy.x += bk * yv.x;
                gy.y += bk * yv.y;
                gz.x += dk * tv.x;
                gz.y += dk * tv.y;
            }

            const HipDeviceMetric m = elem_metrics[e];
            const double w_eff = w3d_g[tid] * m.abs_det;
            const double evw = elem_vloc_w[static_cast<std::size_t>(e) * Q3 + tid];
            const double g00 = m.half_g[0], g01 = m.half_g[1], g02 = m.half_g[2];
            const double g11 = m.half_g[3], g12 = m.half_g[4], g22 = m.half_g[5];

            const hipDoubleComplex c_mass = dc_make(evw + eff_s.x * w_eff, eff_s.y * w_eff);
            const hipDoubleComplex uv = uq;
            const hipDoubleComplex ux = gx;
            const hipDoubleComplex uy = gy;
            const hipDoubleComplex uz = gz;

            if (!has_k)
            {
                uq = dc_mul(c_mass, uv);
                gx = dc_make(w_eff * (g00 * ux.x + g01 * uy.x + g02 * uz.x),
                             w_eff * (g00 * ux.y + g01 * uy.y + g02 * uz.y));
                gy = dc_make(w_eff * (g01 * ux.x + g11 * uy.x + g12 * uz.x),
                             w_eff * (g01 * ux.y + g11 * uy.y + g12 * uz.y));
                gz = dc_make(w_eff * (g02 * ux.x + g12 * uy.x + g22 * uz.x),
                             w_eff * (g02 * ux.y + g12 * uy.y + g22 * uz.y));
            }
            else
            {
                const double ik0 = 0.5 * (kx * m.inv_j[0] + ky * m.inv_j[1] + kz * m.inv_j[2]);
                const double ik1 = 0.5 * (kx * m.inv_j[3] + ky * m.inv_j[4] + kz * m.inv_j[5]);
                const double ik2 = 0.5 * (kx * m.inv_j[6] + ky * m.inv_j[7] + kz * m.inv_j[8]);
                const hipDoubleComplex t_dot = dc_make(-(ik0 * ux.y + ik1 * uy.y + ik2 * uz.y),
                                                       (ik0 * ux.x + ik1 * uy.x + ik2 * uz.x));
                uq = dc_sub(dc_mul(c_mass, uv), dc_scale(w_eff, t_dot));
                gx = dc_make(w_eff * (g00 * ux.x + g01 * uy.x + g02 * uz.x - ik0 * uv.y),
                             w_eff * (g00 * ux.y + g01 * uy.y + g02 * uz.y + ik0 * uv.x));
                gy = dc_make(w_eff * (g01 * ux.x + g11 * uy.x + g12 * uz.x - ik1 * uv.y),
                             w_eff * (g01 * ux.y + g11 * uy.y + g12 * uz.y + ik1 * uv.x));
                gz = dc_make(w_eff * (g02 * ux.x + g12 * uy.x + g22 * uz.x - ik2 * uv.y),
                             w_eff * (g02 * ux.y + g12 * uy.y + g22 * uz.y + ik2 * uv.x));
            }
        }
        __syncthreads();
        if (tid < Q3)
        {
            bufA[tid] = uq;
            bufB[tid] = gx;
            bufC[tid] = gy;
            bufD[tid] = gz;
        }
        __syncthreads();
    }

    // Adjoint Stage 3T: i3 -> k3, shape [QN, QN, P]
    {
        hipDoubleComplex sa = dc_make(0.0, 0.0);
        hipDoubleComplex sbx = dc_make(0.0, 0.0);
        hipDoubleComplex sby = dc_make(0.0, 0.0);
        if (tid < Q2 * P)
        {
            const int i1 = tid % QN;
            const int rem = tid / QN;
            const int i2 = rem % QN;
            const int k3 = rem / QN;
#pragma unroll
            for (int i3 = 0; i3 < QN; ++i3)
            {
                const int in_idx = i1 + QN * (i2 + QN * i3);
                const double bk = s_b1d[i3 * P + k3];
                const double dk = s_d1d[i3 * P + k3];
                const hipDoubleComplex uqv = bufA[in_idx];
                const hipDoubleComplex gxv = bufB[in_idx];
                const hipDoubleComplex gyv = bufC[in_idx];
                const hipDoubleComplex gzv = bufD[in_idx];
                sa.x += bk * uqv.x + dk * gzv.x;
                sa.y += bk * uqv.y + dk * gzv.y;
                sbx.x += bk * gxv.x;
                sbx.y += bk * gxv.y;
                sby.x += bk * gyv.x;
                sby.y += bk * gyv.y;
            }
        }
        __syncthreads();
        if (tid < Q2 * P)
        {
            bufA[tid] = sa;
            bufB[tid] = sbx;
            bufC[tid] = sby;
        }
        __syncthreads();
    }

    // Adjoint Stage 2T: i2 -> k2, shape [QN, P, P]
    {
        hipDoubleComplex sa = dc_make(0.0, 0.0);
        hipDoubleComplex sbx = dc_make(0.0, 0.0);
        if (tid < QN * P2)
        {
            const int i1 = tid % QN;
            const int rem = tid / QN;
            const int k2 = rem % P;
            const int k3 = rem / P;
#pragma unroll
            for (int i2 = 0; i2 < QN; ++i2)
            {
                const int in_idx = i1 + QN * (i2 + QN * k3);
                const double bk = s_b1d[i2 * P + k2];
                const double dk = s_d1d[i2 * P + k2];
                const hipDoubleComplex a3v = bufA[in_idx];
                const hipDoubleComplex bx3v = bufB[in_idx];
                const hipDoubleComplex by3v = bufC[in_idx];
                sa.x += bk * a3v.x + dk * by3v.x;
                sa.y += bk * a3v.y + dk * by3v.y;
                sbx.x += bk * bx3v.x;
                sbx.y += bk * bx3v.y;
            }
        }
        __syncthreads();
        if (tid < QN * P2)
        {
            bufA[tid] = sa;
            bufB[tid] = sbx;
        }
        __syncthreads();
    }

    // Adjoint Stage 1T: i1 -> k1, shape [P, P, P] + zero-atomic or atomic scatter
    if (tid < P3)
    {
        const int k1 = tid % P;
        const int k23 = tid / P;
        const int in_base = k23 * QN;
        hipDoubleComplex sum = dc_make(0.0, 0.0);
#pragma unroll
        for (int i1 = 0; i1 < QN; ++i1)
        {
            const double bk = s_b1d[i1 * P + k1];
            const double dk = s_d1d[i1 * P + k1];
            const hipDoubleComplex a2v = bufA[in_base + i1];
            const hipDoubleComplex bx2v = bufB[in_base + i1];
            sum.x += bk * a2v.x + dk * bx2v.x;
            sum.y += bk * a2v.y + dk * bx2v.y;
        }
        if (USE_ATOMIC)
        {
            double* y_addr = reinterpret_cast<double*>(&Y[col_off + my_dof]);
            atomicAdd(&y_addr[0], sum.x);
            atomicAdd(&y_addr[1], sum.y);
        }
        else
        {
            hipDoubleComplex cur = Y[col_off + my_dof];
            cur.x += sum.x;
            cur.y += sum.y;
            Y[col_off + my_dof] = cur;
        }
    }
}

// ============================================================================
// Phase 4b: Zero-atomic GPU-native 3D sum-factorized complex quadrature -> DOF
// source projection kernel (eliminates ~1400s CPU projection bottleneck on slab).
// ============================================================================

template <int P, int QN>
__global__ void fe_project_quad_to_dof_complex_kernel(
    int num_elems_in_launch,
    int color_offset,
    const int* __restrict__ color_elem_ids,
    int ndof,
    int nquad_total,
    int m_count,
    const double* __restrict__ b1d_g,
    const int* __restrict__ elem_dofs,
    const hipDoubleComplex* __restrict__ w_sq_c,
    const hipDoubleComplex* __restrict__ vtilde_quad_c,
    hipDoubleComplex* __restrict__ out_b_c)
{
    constexpr int P2 = P * P;
    constexpr int P3 = P2 * P;
    constexpr int Q2 = QN * QN;
    constexpr int Q3 = Q2 * QN;
    constexpr int MAX_N = (P3 > Q3) ? P3 : Q3;

    const int bi = blockIdx.x;
    const int col = blockIdx.y;
    if (bi >= num_elems_in_launch || col >= m_count) { return; }
    const int e = color_elem_ids[color_offset + bi];
    const int tid = threadIdx.x;

    __shared__ double s_b1d[QN * P];
    __shared__ hipDoubleComplex bufA[MAX_N];
    __shared__ hipDoubleComplex bufB[MAX_N];

    if (tid < QN * P) { s_b1d[tid] = b1d_g[tid]; }
    if (tid < Q3)
    {
        const std::size_t q_idx = static_cast<std::size_t>(e) * Q3 + tid;
        bufA[tid] = dc_mul(w_sq_c[q_idx],
                           vtilde_quad_c[static_cast<std::size_t>(col) * static_cast<std::size_t>(nquad_total) + q_idx]);
    }
    __syncthreads();

    // Stage 3T: i3 -> k3, shape [QN, QN, P]
    if (tid < Q2 * P)
    {
        const int i1 = tid % QN;
        const int rem = tid / QN;
        const int i2 = rem % QN;
        const int k3 = rem / QN;
        double sr = 0.0, si = 0.0;
#pragma unroll
        for (int i3 = 0; i3 < QN; ++i3)
        {
            const double b = s_b1d[i3 * P + k3];
            const hipDoubleComplex v = bufA[i1 + QN * (i2 + QN * i3)];
            sr += b * v.x;
            si += b * v.y;
        }
        bufB[tid] = dc_make(sr, si);
    }
    __syncthreads();

    // Stage 2T: i2 -> k2, shape [QN, P, P]
    if (tid < QN * P2)
    {
        const int i1 = tid % QN;
        const int rem = tid / QN;
        const int k2 = rem % P;
        const int k3 = rem / P;
        double sr = 0.0, si = 0.0;
#pragma unroll
        for (int i2 = 0; i2 < QN; ++i2)
        {
            const double b = s_b1d[i2 * P + k2];
            const hipDoubleComplex v = bufB[i1 + QN * (i2 + QN * k3)];
            sr += b * v.x;
            si += b * v.y;
        }
        bufA[tid] = dc_make(sr, si);
    }
    __syncthreads();

    // Stage 1T: i1 -> k1, shape [P, P, P] + zero-atomic colored scatter
    if (tid < P3)
    {
        const int k1 = tid % P;
        const int k23 = tid / P;
        const int in_base = k23 * QN;
        double sr = 0.0, si = 0.0;
#pragma unroll
        for (int i1 = 0; i1 < QN; ++i1)
        {
            const double b = s_b1d[i1 * P + k1];
            const hipDoubleComplex v = bufA[in_base + i1];
            sr += b * v.x;
            si += b * v.y;
        }
        const int my_dof = elem_dofs[static_cast<std::size_t>(e) * P3 + tid];
        const std::size_t out_idx = static_cast<std::size_t>(col) * static_cast<std::size_t>(ndof) + my_dof;
        hipDoubleComplex cur = out_b_c[out_idx];
        cur.x += sr;
        cur.y += si;
        out_b_c[out_idx] = cur;
    }
}

// ============================================================================
// Nonlocal Kleinman-Bylander projector kernels (batched across ncols)
// ============================================================================

__global__ void nl_project_real_kernel(
    int total_ch,
    int ndof,
    int ncols,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const double* __restrict__ val_r,
    const hipDoubleComplex* __restrict__ X,
    hipDoubleComplex* __restrict__ proj)
{
    const int c = blockIdx.x;
    const int col = blockIdx.y;
    if (c >= total_ch || col >= ncols) { return; }
    const int begin = row_ptr[c];
    const int end = row_ptr[c + 1];
    const std::size_t x_off = static_cast<std::size_t>(col) * static_cast<std::size_t>(ndof);

    double sr = 0.0, si = 0.0;
    for (int k = begin + threadIdx.x; k < end; k += blockDim.x)
    {
        const double v = val_r[k];
        const hipDoubleComplex xv = X[x_off + col_idx[k]];
        sr += v * xv.x;
        si += v * xv.y;
    }
    __shared__ double sh_r[64];
    __shared__ double sh_i[64];
    sh_r[threadIdx.x] = sr;
    sh_i[threadIdx.x] = si;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (threadIdx.x < s)
        {
            sh_r[threadIdx.x] += sh_r[threadIdx.x + s];
            sh_i[threadIdx.x] += sh_i[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        proj[static_cast<std::size_t>(col) * total_ch + c] = dc_make(sh_r[0], sh_i[0]);
    }
}

__global__ void nl_project_complex_kernel(
    int total_ch,
    int ndof,
    int ncols,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const hipDoubleComplex* __restrict__ val_c,
    const hipDoubleComplex* __restrict__ X,
    hipDoubleComplex* __restrict__ proj)
{
    const int c = blockIdx.x;
    const int col = blockIdx.y;
    if (c >= total_ch || col >= ncols) { return; }
    const int begin = row_ptr[c];
    const int end = row_ptr[c + 1];
    const std::size_t x_off = static_cast<std::size_t>(col) * static_cast<std::size_t>(ndof);

    double sr = 0.0, si = 0.0;
    for (int k = begin + threadIdx.x; k < end; k += blockDim.x)
    {
        const hipDoubleComplex v = dc_conj(val_c[k]);
        const hipDoubleComplex xv = X[x_off + col_idx[k]];
        sr += v.x * xv.x - v.y * xv.y;
        si += v.x * xv.y + v.y * xv.x;
    }
    __shared__ double sh_r[64];
    __shared__ double sh_i[64];
    sh_r[threadIdx.x] = sr;
    sh_i[threadIdx.x] = si;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (threadIdx.x < s)
        {
            sh_r[threadIdx.x] += sh_r[threadIdx.x + s];
            sh_i[threadIdx.x] += sh_i[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        proj[static_cast<std::size_t>(col) * total_ch + c] = dc_make(sh_r[0], sh_i[0]);
    }
}

__global__ void nl_dmat_kernel(
    int total_ch,
    int ncols,
    const int* __restrict__ ch_atom_begin,
    const int* __restrict__ ch_atom_end,
    const int* __restrict__ dmat_row_ptr,
    const double* __restrict__ dmat_vals,
    const hipDoubleComplex* __restrict__ proj,
    hipDoubleComplex* __restrict__ comb)
{
    const int c2 = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y;
    if (c2 >= total_ch || col >= ncols) { return; }
    const int ab = ch_atom_begin[c2];
    const int ae = ch_atom_end[c2];
    const int d_off = dmat_row_ptr[c2];
    const hipDoubleComplex* pcol = proj + static_cast<std::size_t>(col) * total_ch;
    double sr = 0.0, si = 0.0;
    for (int c = ab; c < ae; ++c)
    {
        const double d = dmat_vals[d_off + (c - ab)];
        if (d != 0.0)
        {
            const hipDoubleComplex pc = pcol[c];
            sr += d * pc.x;
            si += d * pc.y;
        }
    }
    comb[static_cast<std::size_t>(col) * total_ch + c2] = dc_make(sr, si);
}

__global__ void nl_scatter_real_kernel(
    int total_ch,
    int ndof,
    int ncols,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const double* __restrict__ val_r,
    const hipDoubleComplex* __restrict__ comb,
    hipDoubleComplex* __restrict__ Y)
{
    const int c2 = blockIdx.x;
    const int col = blockIdx.y;
    if (c2 >= total_ch || col >= ncols) { return; }
    const hipDoubleComplex cc = comb[static_cast<std::size_t>(col) * total_ch + c2];
    if (cc.x == 0.0 && cc.y == 0.0) { return; }
    const int begin = row_ptr[c2];
    const int end = row_ptr[c2 + 1];
    const std::size_t y_off = static_cast<std::size_t>(col) * static_cast<std::size_t>(ndof);
    for (int k = begin + threadIdx.x; k < end; k += blockDim.x)
    {
        const double v = val_r[k];
        double* y_addr = reinterpret_cast<double*>(&Y[y_off + col_idx[k]]);
        atomicAdd(&y_addr[0], v * cc.x);
        atomicAdd(&y_addr[1], v * cc.y);
    }
}

__global__ void nl_scatter_complex_kernel(
    int total_ch,
    int ndof,
    int ncols,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const hipDoubleComplex* __restrict__ val_c,
    const hipDoubleComplex* __restrict__ comb,
    hipDoubleComplex* __restrict__ Y)
{
    const int c2 = blockIdx.x;
    const int col = blockIdx.y;
    if (c2 >= total_ch || col >= ncols) { return; }
    const hipDoubleComplex cc = comb[static_cast<std::size_t>(col) * total_ch + c2];
    if (cc.x == 0.0 && cc.y == 0.0) { return; }
    const int begin = row_ptr[c2];
    const int end = row_ptr[c2 + 1];
    const std::size_t y_off = static_cast<std::size_t>(col) * static_cast<std::size_t>(ndof);
    for (int k = begin + threadIdx.x; k < end; k += blockDim.x)
    {
        const hipDoubleComplex p = dc_mul(val_c[k], cc);
        double* y_addr = reinterpret_cast<double*>(&Y[y_off + col_idx[k]]);
        atomicAdd(&y_addr[0], p.x);
        atomicAdd(&y_addr[1], p.y);
    }
}

// ============================================================================
// Linear algebra, Split-K, GPU-resident B extraction, and Fused 2D-LDS FDM kernels
// ============================================================================

__global__ void complex_to_split_real_kernel(
    std::size_t ntot,
    const hipDoubleComplex* __restrict__ in,
    double* __restrict__ out_re,
    double* __restrict__ out_im)
{
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < ntot)
    {
        const hipDoubleComplex v = in[idx];
        out_re[idx] = v.x;
        out_im[idx] = v.y;
    }
}

__global__ void extract_real_kernel(
    std::size_t ntot,
    const hipDoubleComplex* __restrict__ in,
    double* __restrict__ out_re)
{
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < ntot)
    {
        out_re[idx] = in[idx].x;
    }
}

__global__ void real_to_complex_kernel(
    std::size_t ntot,
    const double* __restrict__ in_re,
    hipDoubleComplex* __restrict__ out)
{
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < ntot)
    {
        out[idx] = dc_make(in_re[idx], 0.0);
    }
}

__global__ void split_real_to_complex_kernel(
    std::size_t ntot,
    const double* __restrict__ in_re,
    const double* __restrict__ in_im,
    hipDoubleComplex* __restrict__ out)
{
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < ntot)
    {
        out[idx] = dc_make(in_re[idx], in_im[idx]);
    }
}

__global__ void split_real_axpy_complex_kernel(
    std::size_t ntot,
    double alpha,
    const double* __restrict__ in_re,
    const double* __restrict__ in_im,
    hipDoubleComplex* __restrict__ out)
{
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < ntot)
    {
        hipDoubleComplex cur = out[idx];
        cur.x += alpha * in_re[idx];
        cur.y += alpha * in_im[idx];
        out[idx] = cur;
    }
}

__global__ void splitk_reduce_kernel(
    int n_elems,
    int n_splits,
    const double* __restrict__ in_splits,
    double* __restrict__ out)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) { return; }
    double sum = 0.0;
    for (int s = 0; s < n_splits; ++s)
    {
        sum += in_splits[static_cast<std::size_t>(s) * static_cast<std::size_t>(n_elems) + idx];
    }
    out[idx] = sum;
}

__global__ void scale_rows_complex_kernel(
    int nrows,
    int ncols,
    const hipDoubleComplex* __restrict__ scale,
    hipDoubleComplex* __restrict__ mat)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y;
    if (r < nrows && c < ncols)
    {
        const std::size_t idx = static_cast<std::size_t>(c) * nrows + r;
        mat[idx] = dc_mul(scale[r], mat[idx]);
    }
}

// Phase 4: Fused 2D-LDS Mode-1 + Mode-2 FP32 FDM forward kernel (fuses complex->split-float + Mode-1 + Mode-2)
// Grid: dim3(N3, ncols, 2), Block: dim3(256), Dynamic LDS: 2 * N2 * (N1 + 1) * sizeof(float)
__global__ void fdm_mode12_fwd_fused_fp32_kernel(
    int N1,
    int N2,
    int N3,
    const float* __restrict__ q1a,
    const float* __restrict__ q2a,
    const hipDoubleComplex* __restrict__ d_in,
    float* __restrict__ out_re,
    float* __restrict__ out_im)
{
    const int i3 = blockIdx.x;
    const int col = blockIdx.y;
    const int is_im = blockIdx.z;
    const int N12 = N1 * N2;
    const int ld = N1 + 1;
    const std::size_t slice_off = static_cast<std::size_t>(col * N3 + i3) * static_cast<std::size_t>(N12);

    extern __shared__ float smem[];
    float* s_A = smem;
    float* s_B = smem + N2 * ld;

    const hipDoubleComplex* in_ptr = d_in + slice_off;
    for (int idx = threadIdx.x; idx < N12; idx += blockDim.x)
    {
        const int i1 = idx % N1;
        const int i2 = idx / N1;
        const hipDoubleComplex v = in_ptr[idx];
        s_A[i2 * ld + i1] = static_cast<float>(is_im ? v.y : v.x);
    }
    __syncthreads();

    // Mode-1: B[m1, i2] = sum_{i1} q1a[i1 + m1 * N1] * A[i1, i2]
    for (int idx = threadIdx.x; idx < N12; idx += blockDim.x)
    {
        const int m1 = idx % N1;
        const int i2 = idx / N1;
        const float* q_col = q1a + m1 * N1;
        const float* a_row = s_A + i2 * ld;
        float sum = 0.0f;
        for (int i1 = 0; i1 < N1; ++i1)
        {
            sum = fmaf(q_col[i1], a_row[i1], sum);
        }
        s_B[i2 * ld + m1] = sum;
    }
    __syncthreads();

    // Mode-2: out[m1, m2] = sum_{i2} B[m1, i2] * q2a[i2 + m2 * N2]
    float* out_ptr = (is_im ? out_im : out_re) + slice_off;
    for (int idx = threadIdx.x; idx < N12; idx += blockDim.x)
    {
        const int m1 = idx % N1;
        const int m2 = idx / N1;
        const float* q_col = q2a + m2 * N2;
        float sum = 0.0f;
        for (int i2 = 0; i2 < N2; ++i2)
        {
            sum = fmaf(s_B[i2 * ld + m1], q_col[i2], sum);
        }
        out_ptr[idx] = sum;
    }
}

// Phase 4: Fused 2D-LDS Mode-2 + Mode-1 FP32 FDM inverse kernel (fuses Mode-2 inv + Mode-1 inv + split-float->complex)
// Grid: dim3(N3, ncols, 2), Block: dim3(256), Dynamic LDS: 2 * N2 * (N1 + 1) * sizeof(float)
__global__ void fdm_mode12_inv_fused_fp32_kernel(
    int N1,
    int N2,
    int N3,
    const float* __restrict__ q1,
    const float* __restrict__ q2,
    const float* __restrict__ in_re,
    const float* __restrict__ in_im,
    hipDoubleComplex* __restrict__ d_out)
{
    const int i3 = blockIdx.x;
    const int col = blockIdx.y;
    const int is_im = blockIdx.z;
    const int N12 = N1 * N2;
    const int ld = N1 + 1;
    const std::size_t slice_off = static_cast<std::size_t>(col * N3 + i3) * static_cast<std::size_t>(N12);

    extern __shared__ float smem[];
    float* s_A = smem;
    float* s_B = smem + N2 * ld;

    const float* in_ptr = (is_im ? in_im : in_re) + slice_off;
    for (int idx = threadIdx.x; idx < N12; idx += blockDim.x)
    {
        const int m1 = idx % N1;
        const int m2 = idx / N1;
        s_A[m2 * ld + m1] = in_ptr[idx];
    }
    __syncthreads();

    // Mode-2 inv: B[m1, i2] = sum_{m2} A[m1, m2] * q2[m2 + i2 * N2]
    for (int idx = threadIdx.x; idx < N12; idx += blockDim.x)
    {
        const int m1 = idx % N1;
        const int i2 = idx / N1;
        const float* q_col = q2 + i2 * N2;
        float sum = 0.0f;
        for (int m2 = 0; m2 < N2; ++m2)
        {
            sum = fmaf(s_A[m2 * ld + m1], q_col[m2], sum);
        }
        s_B[i2 * ld + m1] = sum;
    }
    __syncthreads();

    // Mode-1 inv: out[i1, i2] = sum_{m1} q1[m1 + i1 * N1] * B[m1, i2]
    double* out_d = reinterpret_cast<double*>(d_out + slice_off);
    for (int idx = threadIdx.x; idx < N12; idx += blockDim.x)
    {
        const int i1 = idx % N1;
        const int i2 = idx / N1;
        const float* q_col = q1 + i1 * N1;
        const float* b_row = s_B + i2 * ld;
        float sum = 0.0f;
        for (int m1 = 0; m1 < N1; ++m1)
        {
            sum = fmaf(q_col[m1], b_row[m1], sum);
        }
        out_d[2 * idx + is_im] = static_cast<double>(sum);
    }
}

__global__ void fdm_diag_divide_kernel(
    int N1,
    int N2,
    int N3,
    int ncols,
    double inv_vol,
    double hg0,
    double hg1,
    double hg2,
    double shift_re,
    double shift_im,
    const double* __restrict__ lam0,
    const double* __restrict__ lam1,
    const double* __restrict__ lam2,
    hipDoubleComplex* __restrict__ data)
{
    const int N12 = N1 * N2;
    const int Ntot = N12 * N3;
    const std::size_t total = static_cast<std::size_t>(Ntot) * static_cast<std::size_t>(ncols);
    const std::size_t gidx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gidx >= total) { return; }

    const int idx = static_cast<int>(gidx % static_cast<std::size_t>(Ntot));
    const int m1 = idx % N1;
    const int rem = idx / N1;
    const int m2 = rem % N2;
    const int m3 = rem / N2;

    const double re_d = hg0 * lam0[m1] + hg1 * lam1[m2] + hg2 * lam2[m3] + shift_re;
    const double denom = re_d * re_d + shift_im * shift_im;
    const double fac = inv_vol / denom;
    const double mr = fac * re_d;
    const double mi = -fac * shift_im;
    const hipDoubleComplex v = data[gidx];
    data[gidx] = dc_make(v.x * mr - v.y * mi, v.x * mi + v.y * mr);
}

__global__ void complex_double_to_split_float_kernel(
    std::size_t n,
    const hipDoubleComplex* __restrict__ in,
    float* __restrict__ out_re,
    float* __restrict__ out_im)
{
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) { return; }
    const hipDoubleComplex v = in[idx];
    out_re[idx] = static_cast<float>(v.x);
    out_im[idx] = static_cast<float>(v.y);
}

__global__ void split_float_to_complex_double_kernel(
    std::size_t n,
    const float* __restrict__ in_re,
    const float* __restrict__ in_im,
    hipDoubleComplex* __restrict__ out)
{
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) { return; }
    out[idx] = dc_make(static_cast<double>(in_re[idx]), static_cast<double>(in_im[idx]));
}

__global__ void fdm_diag_divide_split_float_kernel(
    int N1,
    int N2,
    int N3,
    int ncols,
    float inv_vol,
    float hg0,
    float hg1,
    float hg2,
    float shift_re,
    float shift_im,
    const float* __restrict__ lam0,
    const float* __restrict__ lam1,
    const float* __restrict__ lam2,
    float* __restrict__ data_re,
    float* __restrict__ data_im)
{
    const int N12 = N1 * N2;
    const int Ntot = N12 * N3;
    const std::size_t total = static_cast<std::size_t>(Ntot) * static_cast<std::size_t>(ncols);
    const std::size_t gidx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gidx >= total) { return; }

    const int idx = static_cast<int>(gidx % static_cast<std::size_t>(Ntot));
    const int m1 = idx % N1;
    const int rem = idx / N1;
    const int m2 = rem % N2;
    const int m3 = rem / N2;

    const float re_d = hg0 * lam0[m1] + hg1 * lam1[m2] + hg2 * lam2[m3] + shift_re;
    const float denom = re_d * re_d + shift_im * shift_im;
    const float fac = inv_vol / denom;
    const float mr = fac * re_d;
    const float mi = -fac * shift_im;
    const float vr = data_re[gidx];
    const float vi = data_im[gidx];
    data_re[gidx] = vr * mr - vi * mi;
    data_im[gidx] = vr * mi + vi * mr;
}

__global__ void gather_cols_kernel(
    int ndof,
    int nact,
    const int* __restrict__ active_cols,
    const hipDoubleComplex* __restrict__ src,
    hipDoubleComplex* __restrict__ dst)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int a = blockIdx.y;
    if (i < ndof && a < nact)
    {
        const int col = active_cols[a];
        dst[static_cast<std::size_t>(a) * ndof + i] = src[static_cast<std::size_t>(col) * ndof + i];
    }
}

__global__ void sub_cols_kernel(
    int ndof,
    int ncols,
    const hipDoubleComplex* __restrict__ b,
    const hipDoubleComplex* __restrict__ ax,
    hipDoubleComplex* __restrict__ r)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y;
    if (i < ndof && c < ncols)
    {
        const std::size_t idx = static_cast<std::size_t>(c) * ndof + i;
        r[idx] = dc_sub(b[idx], ax[idx]);
    }
}

__global__ void col_norm2_kernel(
    int ndof,
    int ncols,
    const hipDoubleComplex* __restrict__ A,
    double* __restrict__ out_norm2)
{
    const int chunk = blockIdx.x;
    const int nchunks = gridDim.x;
    const int col = blockIdx.y;
    if (col >= ncols) { return; }
    const hipDoubleComplex* ptr = A + static_cast<std::size_t>(col) * ndof;
    const int stride = nchunks * blockDim.x;
    double sum = 0.0;
    for (int i = chunk * blockDim.x + threadIdx.x; i < ndof; i += stride)
    {
        sum += dc_norm2(ptr[i]);
    }
    __shared__ double sh[256];
    sh[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (threadIdx.x < s) { sh[threadIdx.x] += sh[threadIdx.x + s]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) { atomicAdd(&out_norm2[col], sh[0]); }
}

__global__ void cocg_denom_kernel(
    int ndof,
    int nact,
    const hipDoubleComplex* __restrict__ P_act,
    const hipDoubleComplex* __restrict__ AP_act,
    hipDoubleComplex* __restrict__ out_denom,
    double* __restrict__ out_p2,
    double* __restrict__ out_ap2)
{
    const int chunk = blockIdx.x;
    const int nchunks = gridDim.x;
    const int a = blockIdx.y;
    if (a >= nact) { return; }
    const hipDoubleComplex* p = P_act + static_cast<std::size_t>(a) * ndof;
    const hipDoubleComplex* ap = AP_act + static_cast<std::size_t>(a) * ndof;
    const int stride = nchunks * blockDim.x;
    double dr = 0.0, di = 0.0, p2 = 0.0, ap2 = 0.0;
    for (int i = chunk * blockDim.x + threadIdx.x; i < ndof; i += stride)
    {
        const hipDoubleComplex pv = p[i];
        const hipDoubleComplex apv = ap[i];
        dr += pv.x * apv.x - pv.y * apv.y;
        di += pv.x * apv.y + pv.y * apv.x;
        p2 += dc_norm2(pv);
        ap2 += dc_norm2(apv);
    }
    __shared__ double sh_dr[256], sh_di[256], sh_p2[256], sh_ap2[256];
    sh_dr[threadIdx.x] = dr;
    sh_di[threadIdx.x] = di;
    sh_p2[threadIdx.x] = p2;
    sh_ap2[threadIdx.x] = ap2;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (threadIdx.x < s)
        {
            sh_dr[threadIdx.x] += sh_dr[threadIdx.x + s];
            sh_di[threadIdx.x] += sh_di[threadIdx.x + s];
            sh_p2[threadIdx.x] += sh_p2[threadIdx.x + s];
            sh_ap2[threadIdx.x] += sh_ap2[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        atomicAdd(&out_denom[a].x, sh_dr[0]);
        atomicAdd(&out_denom[a].y, sh_di[0]);
        atomicAdd(&out_p2[a], sh_p2[0]);
        atomicAdd(&out_ap2[a], sh_ap2[0]);
    }
}

// Phase 4: Device-resident COCG scalar kernels (eliminate per-iter host syncs!)
__global__ void cocg_init_rho_kernel(
    int nact,
    const int* __restrict__ active_cols,
    const hipDoubleComplex* __restrict__ in_rho_act,
    hipDoubleComplex* __restrict__ d_rho)
{
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a < nact)
    {
        d_rho[active_cols[a]] = in_rho_act[a];
    }
}

__global__ void cocg_compute_alpha_kernel(
    int nact,
    const int* __restrict__ active_cols,
    const hipDoubleComplex* __restrict__ d_rho,
    const hipDoubleComplex* __restrict__ d_denom,
    const double* __restrict__ d_p2,
    const double* __restrict__ d_ap2,
    uint8_t* __restrict__ d_done,
    hipDoubleComplex* __restrict__ d_alpha_act,
    uint8_t* __restrict__ d_skip_act)
{
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= nact) { return; }
    const int col = active_cols[a];
    if (d_done[col])
    {
        d_skip_act[a] = 1;
        d_alpha_act[a] = dc_make(0.0, 0.0);
        return;
    }
    const hipDoubleComplex denom = d_denom[a];
    const double abs_d = sqrt(dc_norm2(denom));
    const double scale = sqrt(d_p2[a] * d_ap2[a]);
    if (abs_d <= 1e-30 * scale)
    {
        d_skip_act[a] = 1;
        d_alpha_act[a] = dc_make(0.0, 0.0);
        d_done[col] = 1;
    }
    else
    {
        d_skip_act[a] = 0;
        d_alpha_act[a] = dc_div(d_rho[col], denom);
    }
}

__global__ void cocg_check_res_kernel(
    int nact,
    int iter,
    double tol,
    const int* __restrict__ active_cols,
    const uint8_t* __restrict__ d_skip_act,
    const double* __restrict__ d_r2,
    const double* __restrict__ d_bnorm,
    int* __restrict__ d_iters,
    double* __restrict__ d_res,
    uint8_t* __restrict__ d_done,
    uint8_t* __restrict__ d_conv)
{
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= nact || d_skip_act[a]) { return; }
    const int col = active_cols[a];
    d_iters[col] = iter;
    const double rel = sqrt(d_r2[a]) / d_bnorm[col];
    d_res[col] = rel;
    if (rel <= tol)
    {
        d_done[col] = 1;
        d_conv[col] = 1;
    }
}

__global__ void cocg_compute_beta_kernel(
    int nact,
    const int* __restrict__ active_cols,
    const hipDoubleComplex* __restrict__ d_rho_new_act,
    hipDoubleComplex* __restrict__ d_rho,
    uint8_t* __restrict__ d_done,
    hipDoubleComplex* __restrict__ d_beta_act,
    uint8_t* __restrict__ d_skip_act)
{
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= nact) { return; }
    const int col = active_cols[a];
    const hipDoubleComplex old_rho = d_rho[col];
    if (d_done[col] || sqrt(dc_norm2(old_rho)) <= 1e-30)
    {
        d_skip_act[a] = 1;
        d_beta_act[a] = dc_make(0.0, 0.0);
        d_done[col] = 1;
    }
    else
    {
        d_skip_act[a] = 0;
        const hipDoubleComplex rn = d_rho_new_act[a];
        d_beta_act[a] = dc_div(rn, old_rho);
        d_rho[col] = rn;
    }
}

__global__ void cocg_update_xr_kernel(
    int ndof,
    int nact,
    const int* __restrict__ active_cols,
    const hipDoubleComplex* __restrict__ alpha_act,
    const uint8_t* __restrict__ skip_act,
    const hipDoubleComplex* __restrict__ P_act,
    const hipDoubleComplex* __restrict__ AP_act,
    hipDoubleComplex* __restrict__ X,
    hipDoubleComplex* __restrict__ R,
    double* __restrict__ out_r2)
{
    const int chunk = blockIdx.x;
    const int nchunks = gridDim.x;
    const int a = blockIdx.y;
    if (a >= nact || skip_act[a]) { return; }
    const int col = active_cols[a];
    const hipDoubleComplex al = alpha_act[a];
    const hipDoubleComplex* p = P_act + static_cast<std::size_t>(a) * ndof;
    const hipDoubleComplex* ap = AP_act + static_cast<std::size_t>(a) * ndof;
    hipDoubleComplex* x = X + static_cast<std::size_t>(col) * ndof;
    hipDoubleComplex* r = R + static_cast<std::size_t>(col) * ndof;
    const int stride = nchunks * blockDim.x;
    double r2 = 0.0;
    for (int i = chunk * blockDim.x + threadIdx.x; i < ndof; i += stride)
    {
        const hipDoubleComplex pv = p[i];
        const hipDoubleComplex apv = ap[i];
        hipDoubleComplex xv = x[i];
        hipDoubleComplex rv = r[i];
        xv.x += al.x * pv.x - al.y * pv.y;
        xv.y += al.x * pv.y + al.y * pv.x;
        rv.x -= al.x * apv.x - al.y * apv.y;
        rv.y -= al.x * apv.y + al.y * apv.x;
        x[i] = xv;
        r[i] = rv;
        r2 += rv.x * rv.x + rv.y * rv.y;
    }
    __shared__ double sh[256];
    sh[threadIdx.x] = r2;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (threadIdx.x < s) { sh[threadIdx.x] += sh[threadIdx.x + s]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) { atomicAdd(&out_r2[a], sh[0]); }
}

__global__ void cocg_udot_rz_kernel(
    int ndof,
    int nact,
    int copy_to_p,
    const int* __restrict__ active_cols,
    const hipDoubleComplex* __restrict__ R_act,
    const hipDoubleComplex* __restrict__ Z_act,
    hipDoubleComplex* __restrict__ P,
    hipDoubleComplex* __restrict__ out_rho)
{
    const int chunk = blockIdx.x;
    const int nchunks = gridDim.x;
    const int a = blockIdx.y;
    if (a >= nact) { return; }
    const int col = active_cols[a];
    const hipDoubleComplex* r = R_act + static_cast<std::size_t>(a) * ndof;
    const hipDoubleComplex* z = Z_act + static_cast<std::size_t>(a) * ndof;
    hipDoubleComplex* p = copy_to_p ? (P + static_cast<std::size_t>(col) * ndof) : nullptr;
    const int stride = nchunks * blockDim.x;
    double sr = 0.0, si = 0.0;
    for (int i = chunk * blockDim.x + threadIdx.x; i < ndof; i += stride)
    {
        const hipDoubleComplex rv = r[i];
        const hipDoubleComplex zv = z[i];
        sr += rv.x * zv.x - rv.y * zv.y;
        si += rv.x * zv.y + rv.y * zv.x;
        if (copy_to_p) { p[i] = zv; }
    }
    __shared__ double sh_r[256], sh_i[256];
    sh_r[threadIdx.x] = sr;
    sh_i[threadIdx.x] = si;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (threadIdx.x < s)
        {
            sh_r[threadIdx.x] += sh_r[threadIdx.x + s];
            sh_i[threadIdx.x] += sh_i[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        atomicAdd(&out_rho[a].x, sh_r[0]);
        atomicAdd(&out_rho[a].y, sh_i[0]);
    }
}

__global__ void cocg_update_p_kernel(
    int ndof,
    int nact,
    const int* __restrict__ active_cols,
    const hipDoubleComplex* __restrict__ beta_act,
    const uint8_t* __restrict__ skip_act,
    const hipDoubleComplex* __restrict__ Z_act,
    hipDoubleComplex* __restrict__ P)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int a = blockIdx.y;
    if (i >= ndof || a >= nact || skip_act[a]) { return; }
    const int col = active_cols[a];
    const hipDoubleComplex bt = beta_act[a];
    const hipDoubleComplex zv = Z_act[static_cast<std::size_t>(a) * ndof + i];
    hipDoubleComplex pv = P[static_cast<std::size_t>(col) * ndof + i];
    P[static_cast<std::size_t>(col) * ndof + i]
        = dc_make(zv.x + bt.x * pv.x - bt.y * pv.y, zv.y + bt.x * pv.y + bt.y * pv.x);
}

// ============================================================================
// Persistent HIP device context (cached per (hamiltonian, prepared, k))
// ============================================================================


// ============================================================================
// Batched Right-Preconditioned GMRES(m) kernels (arbitrary complex k-points)
// ============================================================================

__global__ void gmres_scale_cols_kernel(
    int ndof,
    int nact,
    const double* __restrict__ inv_scale,
    const hipDoubleComplex* __restrict__ src,
    hipDoubleComplex* __restrict__ dst)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int a = blockIdx.y;
    if (i < ndof && a < nact)
    {
        const double s = inv_scale[a];
        const std::size_t idx = static_cast<std::size_t>(a) * ndof + i;
        const hipDoubleComplex v = src[idx];
        dst[idx] = dc_make(s * v.x, s * v.y);
    }
}

__global__ void gmres_cgs_dots_kernel(
    int ndof,
    int nact,
    int nvecs,
    std::size_t stride_v,
    const hipDoubleComplex* __restrict__ V,
    const hipDoubleComplex* __restrict__ W,
    hipDoubleComplex* __restrict__ Hcol)
{
    const int iv = blockIdx.x;
    const int a = blockIdx.y;
    if (iv >= nvecs || a >= nact) { return; }
    const hipDoubleComplex* vi = V + static_cast<std::size_t>(iv) * stride_v + static_cast<std::size_t>(a) * ndof;
    const hipDoubleComplex* wa = W + static_cast<std::size_t>(a) * ndof;
    double sr = 0.0, si = 0.0;
    for (int i = threadIdx.x; i < ndof; i += blockDim.x)
    {
        const hipDoubleComplex u = vi[i];
        const hipDoubleComplex w = wa[i];
        // Hermitian inner product <u, w> = conj(u) * w
        sr += u.x * w.x + u.y * w.y;
        si += u.x * w.y - u.y * w.x;
    }
    __shared__ double sh_r[256];
    __shared__ double sh_i[256];
    sh_r[threadIdx.x] = sr;
    sh_i[threadIdx.x] = si;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (threadIdx.x < s)
        {
            sh_r[threadIdx.x] += sh_r[threadIdx.x + s];
            sh_i[threadIdx.x] += sh_i[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        Hcol[static_cast<std::size_t>(iv) * nact + a] = dc_make(sh_r[0], sh_i[0]);
    }
}

__global__ void gmres_cgs_axpy_kernel(
    int ndof,
    int nact,
    int nvecs,
    std::size_t stride_v,
    const hipDoubleComplex* __restrict__ V,
    const hipDoubleComplex* __restrict__ Hcol,
    hipDoubleComplex* __restrict__ W)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int a = blockIdx.y;
    if (i < ndof && a < nact)
    {
        const std::size_t a_off = static_cast<std::size_t>(a) * ndof + i;
        hipDoubleComplex w = W[a_off];
        for (int iv = 0; iv < nvecs; ++iv)
        {
            const hipDoubleComplex h = Hcol[static_cast<std::size_t>(iv) * nact + a];
            const hipDoubleComplex v = V[static_cast<std::size_t>(iv) * stride_v + a_off];
            w = dc_sub(w, dc_mul(h, v));
        }
        W[a_off] = w;
    }
}

__global__ void gmres_lincomb_kernel(
    int ndof,
    int nact,
    int k_steps,
    std::size_t stride_v,
    const hipDoubleComplex* __restrict__ V,
    const hipDoubleComplex* __restrict__ Y,
    hipDoubleComplex* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int a = blockIdx.y;
    if (i < ndof && a < nact)
    {
        const std::size_t a_off = static_cast<std::size_t>(a) * ndof + i;
        hipDoubleComplex acc = dc_make(0.0, 0.0);
        for (int iv = 0; iv < k_steps; ++iv)
        {
            const hipDoubleComplex y = Y[static_cast<std::size_t>(iv) * nact + a];
            const hipDoubleComplex v = V[static_cast<std::size_t>(iv) * stride_v + a_off];
            acc = dc_add(acc, dc_mul(y, v));
        }
        out[a_off] = acc;
    }
}

__global__ void gmres_add_scatter_kernel(
    int ndof,
    int nact,
    const int* __restrict__ active_cols,
    const hipDoubleComplex* __restrict__ delta,
    hipDoubleComplex* __restrict__ X)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int a = blockIdx.y;
    if (i < ndof && a < nact)
    {
        const int col = active_cols[a];
        const std::size_t dst_idx = static_cast<std::size_t>(col) * ndof + i;
        X[dst_idx] = dc_add(X[dst_idx], delta[static_cast<std::size_t>(a) * ndof + i]);
    }
}

__global__ void gmres_scatter_cols_kernel(
    int ndof,
    int nact,
    const int* __restrict__ active_cols,
    const hipDoubleComplex* __restrict__ src,
    hipDoubleComplex* __restrict__ dst)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int a = blockIdx.y;
    if (i < ndof && a < nact)
    {
        const int col = active_cols[a];
        dst[static_cast<std::size_t>(col) * ndof + i] = src[static_cast<std::size_t>(a) * ndof + i];
    }
}

struct HipContext
{
    int device_id = 0;
    hipStream_t stream = nullptr;
    hipblasHandle_t blas = nullptr;

    // Cache key
    const SternheimerFEHamiltonian* ham_key = nullptr;
    const SternheimerFEDeltaPrepared* prep_key = nullptr;
    double k_key[3] = {0.0, 0.0, 0.0};
    int ndof = 0;
    int p = 0;
    int qn = 0;
    int num_elements = 0;
    int nblock = 0;
    int nretained = 0;
    int occupied_count = 0;
    bool real_block = false;
    bool nonlocal_is_complex = false;
    int total_nl_ch = 0;

    // Multi-color zero-atomic element schedule
    int num_colors = 0;
    std::vector<int> color_offsets;
    int* d_color_elem_ids = nullptr;

    // Static FE operator on GPU
    double* d_b1d = nullptr;
    double* d_d1d = nullptr;
    double* d_w3d = nullptr;
    int* d_elem_dofs = nullptr;
    HipDeviceMetric* d_elem_metrics = nullptr;
    double* d_elem_vloc_w = nullptr;

    // Nonlocal KB projectors on GPU
    int* d_nl_row_ptr = nullptr;
    int* d_nl_col_idx = nullptr;
    double* d_nl_val_r = nullptr;
    hipDoubleComplex* d_nl_val_c = nullptr;
    int* d_nl_ch_atom_begin = nullptr;
    int* d_nl_ch_atom_end = nullptr;
    int* d_nl_dmat_row_ptr = nullptr;
    double* d_nl_dmat_vals = nullptr;

    // Prepared projector & residuals on GPU
    double* d_block_r = nullptr;
    double* d_block_s_r = nullptr;
    double* d_res_r = nullptr;
    hipDoubleComplex* d_block_c = nullptr;
    hipDoubleComplex* d_block_s_c = nullptr;
    hipDoubleComplex* d_res_c = nullptr;

    // FDM tables on GPU
    bool fdm_ready = false;
    bool fdm_is_real = false;
    int fdm_n[3] = {0, 0, 0};
    double fdm_cell_volume = 1.0;
    double fdm_half_g[3] = {0.0, 0.0, 0.0};
    double fdm_mean_vloc = 0.0;
    double* d_fdm_lam[3] = {nullptr, nullptr, nullptr};
    hipDoubleComplex* d_fdm_q[3] = {nullptr, nullptr, nullptr};
    hipDoubleComplex* d_fdm_qa[3] = {nullptr, nullptr, nullptr};
    float* d_fdm_lam_f[3] = {nullptr, nullptr, nullptr};
    float* d_fdm_q_f[3] = {nullptr, nullptr, nullptr};
    float* d_fdm_qa_f[3] = {nullptr, nullptr, nullptr};

    // Persistent contraction & GPU-resident band workspace
    std::size_t cap_cb_bytes = 0;
    std::size_t cap_cx_bytes = 0;
    std::size_t cap_cc_bytes = 0;
    void* d_cb = nullptr;
    hipDoubleComplex* d_cx = nullptr;
    double* d_cx_ri = nullptr;
    void* d_cc = nullptr;
    void* h_cc_pin = nullptr;

    std::size_t cap_band_b_bytes = 0;
    hipDoubleComplex* d_band_b = nullptr;
    std::size_t cap_band_p_bytes = 0;
    hipDoubleComplex* d_band_partials = nullptr;
    std::size_t cap_vtilde_bytes = 0;
    hipDoubleComplex* d_vtilde_quad = nullptr;
    const void* vtilde_key = nullptr;
    int vtilde_nch = 0;
    int vtilde_cached_cols = 0;
    std::size_t vtilde_nquad = 0;
    double vtilde_fp[3] = {0.0, 0.0, 0.0};
    std::size_t cap_w_sq_bytes = 0;
    hipDoubleComplex* d_w_sq = nullptr;

    // Dynamic batch workspace on GPU
    int cap_batch = 0;
    hipDoubleComplex* d_sources = nullptr;
    hipDoubleComplex* d_rhs = nullptr;
    hipDoubleComplex* d_X = nullptr;
    hipDoubleComplex* d_R = nullptr;
    hipDoubleComplex* d_P = nullptr;
    hipDoubleComplex* d_work1 = nullptr;
    hipDoubleComplex* d_work2 = nullptr;
    hipDoubleComplex* d_px = nullptr;
    hipDoubleComplex* d_sh = nullptr;
    hipDoubleComplex* d_fdm_b1 = nullptr;
    hipDoubleComplex* d_fdm_b2 = nullptr;
    hipDoubleComplex* d_coeff = nullptr;
    hipDoubleComplex* d_vmat = nullptr;
    hipDoubleComplex* d_inv_lam = nullptr;
    double* d_ri_x = nullptr;
    double* d_ri_c = nullptr;
    double* d_ri_c_split = nullptr;
    double* d_ri_y = nullptr;
    hipDoubleComplex* d_nl_proj = nullptr;
    hipDoubleComplex* d_nl_comb = nullptr;
    int* d_active = nullptr;
    hipDoubleComplex* d_scalars_c = nullptr;
    hipDoubleComplex* d_rho = nullptr;
    hipDoubleComplex* d_alpha_beta = nullptr;
    double* d_scalars_d = nullptr;
    double* d_bnorm = nullptr;
    double* d_res = nullptr;
    int* d_iters = nullptr;
    uint8_t* d_skip = nullptr;
    uint8_t* d_done = nullptr;
    uint8_t* d_conv = nullptr;

    // Lazy GMRES(m) device workspace (for non-Gamma / complex Hermitian systems)
    int gmres_cap_ndof = 0;
    int gmres_cap_batch = 0;
    int gmres_cap_m = 0;
    hipDoubleComplex* d_gmres_V = nullptr;
    hipDoubleComplex* d_gmres_H1 = nullptr;
    hipDoubleComplex* d_gmres_H2 = nullptr;
    hipDoubleComplex* d_gmres_Y = nullptr;
    double* d_gmres_inv = nullptr;

    HipContext() = default;
    ~HipContext() { destroy(); }

    void free_static()
    {
        auto df = [](auto*& ptr) {
            if (ptr != nullptr)
            {
                hipFree(ptr);
                ptr = nullptr;
            }
        };
        df(d_color_elem_ids);
        num_colors = 0;
        color_offsets.clear();
        df(d_b1d);
        df(d_d1d);
        df(d_w3d);
        df(d_elem_dofs);
        df(d_elem_metrics);
        df(d_elem_vloc_w);
        df(d_nl_row_ptr);
        df(d_nl_col_idx);
        df(d_nl_val_r);
        df(d_nl_val_c);
        df(d_nl_ch_atom_begin);
        df(d_nl_ch_atom_end);
        df(d_nl_dmat_row_ptr);
        df(d_nl_dmat_vals);
        df(d_block_r);
        df(d_block_s_r);
        df(d_res_r);
        df(d_block_c);
        df(d_block_s_c);
        df(d_res_c);
        for (int d = 0; d < 3; ++d)
        {
            df(d_fdm_lam[d]);
            df(d_fdm_q[d]);
            df(d_fdm_qa[d]);
            df(d_fdm_lam_f[d]);
            df(d_fdm_q_f[d]);
            df(d_fdm_qa_f[d]);
        }
        fdm_is_real = false;
        ham_key = nullptr;
        prep_key = nullptr;
    }

    void free_contract()
    {
        if (d_cb != nullptr) { hipFree(d_cb); d_cb = nullptr; }
        if (d_cx != nullptr) { hipFree(d_cx); d_cx = nullptr; }
        if (d_cx_ri != nullptr) { hipFree(d_cx_ri); d_cx_ri = nullptr; }
        if (d_cc != nullptr) { hipFree(d_cc); d_cc = nullptr; }
        if (h_cc_pin != nullptr) { hipHostFree(h_cc_pin); h_cc_pin = nullptr; }
        if (d_band_b != nullptr) { hipFree(d_band_b); d_band_b = nullptr; }
        if (d_band_partials != nullptr) { hipFree(d_band_partials); d_band_partials = nullptr; }
        if (d_vtilde_quad != nullptr) { hipFree(d_vtilde_quad); d_vtilde_quad = nullptr; }
        if (d_w_sq != nullptr) { hipFree(d_w_sq); d_w_sq = nullptr; }
        cap_cb_bytes = 0;
        cap_cx_bytes = 0;
        cap_cc_bytes = 0;
        cap_band_b_bytes = 0;
        cap_band_p_bytes = 0;
        cap_vtilde_bytes = 0;
        vtilde_key = nullptr;
        vtilde_nch = 0;
        vtilde_cached_cols = 0;
        vtilde_nquad = 0;
        cap_w_sq_bytes = 0;
    }

    void free_batch()
    {
        auto df = [](auto*& ptr) {
            if (ptr != nullptr)
            {
                hipFree(ptr);
                ptr = nullptr;
            }
        };
        df(d_sources);
        df(d_rhs);
        df(d_X);
        df(d_R);
        df(d_P);
        df(d_work1);
        df(d_work2);
        df(d_px);
        df(d_sh);
        df(d_fdm_b1);
        df(d_fdm_b2);
        df(d_coeff);
        df(d_vmat);
        df(d_inv_lam);
        df(d_ri_x);
        df(d_ri_c);
        df(d_ri_c_split);
        df(d_ri_y);
        df(d_nl_proj);
        df(d_nl_comb);
        df(d_active);
        df(d_scalars_c);
        df(d_rho);
        df(d_alpha_beta);
        df(d_scalars_d);
        df(d_bnorm);
        df(d_res);
        df(d_iters);
        df(d_skip);
        df(d_done);
        df(d_conv);
        cap_batch = 0;
        free_gmres();
    }

    void free_gmres()
    {
        auto df = [](auto*& ptr) {
            if (ptr != nullptr)
            {
                hipFree(ptr);
                ptr = nullptr;
            }
        };
        df(d_gmres_V);
        df(d_gmres_H1);
        df(d_gmres_H2);
        df(d_gmres_Y);
        df(d_gmres_inv);
        gmres_cap_ndof = 0;
        gmres_cap_batch = 0;
        gmres_cap_m = 0;
    }

    void ensure_gmres(int nbatch, int m)
    {
        if (ndof <= gmres_cap_ndof && nbatch <= gmres_cap_batch && m <= gmres_cap_m && d_gmres_V != nullptr)
        {
            return;
        }
        free_gmres();
        const int b = std::max(nbatch, cap_batch);
        const std::size_t v_elems = static_cast<std::size_t>(m + 1) * static_cast<std::size_t>(ndof) * static_cast<std::size_t>(b);
        HIP_CHECK(hipMalloc(&d_gmres_V, v_elems * sizeof(hipDoubleComplex)));
        HIP_CHECK(hipMalloc(&d_gmres_H1, static_cast<std::size_t>(m + 1) * static_cast<std::size_t>(b) * sizeof(hipDoubleComplex)));
        HIP_CHECK(hipMalloc(&d_gmres_H2, static_cast<std::size_t>(m + 1) * static_cast<std::size_t>(b) * sizeof(hipDoubleComplex)));
        HIP_CHECK(hipMalloc(&d_gmres_Y, static_cast<std::size_t>(m) * static_cast<std::size_t>(b) * sizeof(hipDoubleComplex)));
        HIP_CHECK(hipMalloc(&d_gmres_inv, static_cast<std::size_t>(b) * sizeof(double)));
        gmres_cap_ndof = ndof;
        gmres_cap_batch = b;
        gmres_cap_m = m;
    }

    void destroy()
    {
        free_contract();
        free_batch();
        free_static();
        if (blas != nullptr)
        {
            hipblasDestroy(blas);
            blas = nullptr;
        }
        if (stream != nullptr)
        {
            hipStreamDestroy(stream);
            stream = nullptr;
        }
    }

    void init_device()
    {
        if (blas != nullptr)
        {
            HIP_CHECK(hipSetDevice(device_id));
            return;
        }
        int ndev = 0;
        HIP_CHECK(hipGetDeviceCount(&ndev));
        if (ndev <= 0) { throw std::runtime_error("No HIP/DCU devices available."); }
        int dev = 0;
        if (const char* env_dev = std::getenv("ABACUS_STERNHEIMER_FE_GPU_DEVICE"))
        {
            dev = std::atoi(env_dev) % ndev;
        }
        else if (const char* lr = std::getenv("OMPI_COMM_WORLD_LOCAL_RANK"))
        {
            dev = std::atoi(lr) % ndev;
        }
        else if (const char* lr = std::getenv("MPI_LOCALRANKID"))
        {
            dev = std::atoi(lr) % ndev;
        }
        else if (const char* lr = std::getenv("I_MPI_LOCAL_RANK"))
        {
            dev = std::atoi(lr) % ndev;
        }
        else if (const char* lr = std::getenv("PMI_LOCAL_RANK"))
        {
            dev = std::atoi(lr) % ndev;
        }
        else if (const char* lr = std::getenv("PMI_RANK"))
        {
            dev = std::atoi(lr) % ndev;
        }
        else if (const char* lr = std::getenv("SLURM_LOCALID"))
        {
            dev = std::atoi(lr) % ndev;
        }
        if (dev < 0) { dev = 0; }
        device_id = dev;
        HIP_CHECK(hipSetDevice(device_id));
        HIP_CHECK(hipStreamCreate(&stream));
        HIPBLAS_CHECK(hipblasCreate(&blas));
        HIPBLAS_CHECK(hipblasSetStream(blas, stream));
        if (std::getenv("ABACUS_STERNHEIMER_FE_PROFILE") != nullptr)
        {
            hipDeviceProp_t prop{};
            hipGetDeviceProperties(&prop, device_id);
            std::fprintf(stderr, "[FE-HIP] Bound to device %d/%d (%s, gcnArch=%s, HBM=%.1f GB)\n",
                         device_id, ndev, prop.name, prop.gcnArchName,
                         static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
            std::fflush(stderr);
        }
    }

    void ensure_static(const SternheimerFEHamiltonian& ham,
                       const SternheimerFEDeltaPrepared& prep,
                       const double k[3])
    {
        init_device();
        if (ham_key == &ham && prep_key == &prep && k_key[0] == k[0] && k_key[1] == k[1] && k_key[2] == k[2]
            && ndof == ham.ndof() && nblock == static_cast<int>(prep.block.size())
            && nretained == static_cast<int>(prep.retained_energies.size()))
        {
            return;
        }
        free_batch();
        free_static();

        ham_key = &ham;
        prep_key = &prep;
        k_key[0] = k[0];
        k_key[1] = k[1];
        k_key[2] = k[2];
        ndof = ham.ndof();
        p = ham.poly_p();
        qn = ham.quad_n();
        num_elements = ham.num_elements();
        nblock = static_cast<int>(prep.block.size());
        nretained = static_cast<int>(prep.retained_energies.size());
        occupied_count = prep.occupied_count;
        real_block = prep.real_block && !prep.block_real_flat.empty();
        nonlocal_is_complex = ham.nonlocal_is_complex();

        auto upload = [&](auto*& dst, const void* src, std::size_t nbytes) {
            if (nbytes == 0) { return; }
            HIP_CHECK(hipMalloc(&dst, nbytes));
            HIP_CHECK(hipMemcpyAsync(dst, src, nbytes, hipMemcpyHostToDevice, stream));
        };

        upload(d_b1d, ham.b1d().data(), ham.b1d().size() * sizeof(double));
        upload(d_d1d, ham.d1d().data(), ham.d1d().size() * sizeof(double));
        upload(d_w3d, ham.w3d().data(), ham.w3d().size() * sizeof(double));
        upload(d_elem_dofs, ham.elem_dofs().data(), ham.elem_dofs().size() * sizeof(int));
        upload(d_elem_vloc_w, ham.elem_vloc_w().data(), ham.elem_vloc_w().size() * sizeof(double));

        // Phase 4: Build conflict-free greedy graph coloring of FE elements (zero FP64 atomics on gfx906!)
        {
            const int p3 = p * p * p;
            const auto& edofs = ham.elem_dofs();
            std::vector<uint64_t> dof_colors(static_cast<std::size_t>(ndof), 0ULL);
            std::vector<int> elem_color(static_cast<std::size_t>(num_elements), 0);
            int max_c = -1;
            bool ok = true;
            for (int e = 0; e < num_elements; ++e)
            {
                uint64_t used = 0ULL;
                const int* ed = edofs.data() + static_cast<std::size_t>(e) * p3;
                for (int i = 0; i < p3; ++i) { used |= dof_colors[static_cast<std::size_t>(ed[i])]; }
                if (~used == 0ULL) { ok = false; break; }
                const int c = __builtin_ctzll(~used);
                elem_color[static_cast<std::size_t>(e)] = c;
                if (c > max_c) { max_c = c; }
                const uint64_t bit = (1ULL << c);
                for (int i = 0; i < p3; ++i) { dof_colors[static_cast<std::size_t>(ed[i])] |= bit; }
            }
            if (ok && max_c >= 0)
            {
                num_colors = max_c + 1;
                std::vector<int> counts(static_cast<std::size_t>(num_colors), 0);
                for (int c : elem_color) { ++counts[static_cast<std::size_t>(c)]; }
                color_offsets.assign(static_cast<std::size_t>(num_colors + 1), 0);
                for (int c = 0; c < num_colors; ++c)
                {
                    color_offsets[static_cast<std::size_t>(c + 1)]
                        = color_offsets[static_cast<std::size_t>(c)] + counts[static_cast<std::size_t>(c)];
                }
                std::vector<int> cursor = color_offsets;
                std::vector<int> color_elem_ids(static_cast<std::size_t>(num_elements), 0);
                for (int e = 0; e < num_elements; ++e)
                {
                    const int c = elem_color[static_cast<std::size_t>(e)];
                    color_elem_ids[static_cast<std::size_t>(cursor[static_cast<std::size_t>(c)]++)] = e;
                }
                upload(d_color_elem_ids, color_elem_ids.data(), color_elem_ids.size() * sizeof(int));
                if (std::getenv("ABACUS_STERNHEIMER_FE_PROFILE") != nullptr)
                {
                    std::fprintf(stderr, "[FE-HIP] Zero-atomic FE graph coloring: %d elements -> %d colors\n",
                                 num_elements, num_colors);
                    std::fflush(stderr);
                }
            }
        }

        const auto& hm = ham.elem_metrics();
        std::vector<HipDeviceMetric> dm(hm.size());
        for (std::size_t e = 0; e < hm.size(); ++e)
        {
            dm[e].abs_det = hm[e].abs_det;
            for (int i = 0; i < 6; ++i) { dm[e].half_g[i] = hm[e].half_g[i]; }
            for (int a = 0; a < 3; ++a)
            {
                for (int d = 0; d < 3; ++d) { dm[e].inv_j[a * 3 + d] = hm[e].inv_j[a][d]; }
            }
        }
        upload(d_elem_metrics, dm.data(), dm.size() * sizeof(HipDeviceMetric));

        // Flatten nonlocal projectors
        const auto& atoms = ham.nonlocal_atoms();
        std::vector<int> row_ptr(1, 0);
        std::vector<int> col_idx;
        std::vector<double> val_r;
        std::vector<hipDoubleComplex> val_c;
        std::vector<int> ch_atom_begin;
        std::vector<int> ch_atom_end;
        std::vector<int> dmat_row_ptr;
        std::vector<double> dmat_vals;
        total_nl_ch = 0;
        for (const auto& atom : atoms)
        {
            const int nch = static_cast<int>(atom.rows.size());
            const int ab = total_nl_ch;
            const int ae = ab + nch;
            for (int c = 0; c < nch; ++c)
            {
                const auto& r = atom.rows[static_cast<std::size_t>(c)];
                col_idx.insert(col_idx.end(), r.indices.begin(), r.indices.end());
                if (!nonlocal_is_complex)
                {
                    val_r.insert(val_r.end(), r.values.begin(), r.values.end());
                }
                else
                {
                    for (const auto& vc : r.values_c) { val_c.push_back(make_hipDoubleComplex(vc.real(), vc.imag())); }
                }
                row_ptr.push_back(static_cast<int>(col_idx.size()));
                ch_atom_begin.push_back(ab);
                ch_atom_end.push_back(ae);
                dmat_row_ptr.push_back(static_cast<int>(dmat_vals.size()));
                for (int c_in = 0; c_in < nch; ++c_in)
                {
                    dmat_vals.push_back(atom.d_matrix[static_cast<std::size_t>(c_in)][static_cast<std::size_t>(c)]);
                }
            }
            total_nl_ch += nch;
        }
        if (total_nl_ch > 0)
        {
            upload(d_nl_row_ptr, row_ptr.data(), row_ptr.size() * sizeof(int));
            upload(d_nl_col_idx, col_idx.data(), col_idx.size() * sizeof(int));
            if (!nonlocal_is_complex)
            {
                upload(d_nl_val_r, val_r.data(), val_r.size() * sizeof(double));
            }
            else
            {
                upload(d_nl_val_c, val_c.data(), val_c.size() * sizeof(hipDoubleComplex));
            }
            upload(d_nl_ch_atom_begin, ch_atom_begin.data(), ch_atom_begin.size() * sizeof(int));
            upload(d_nl_ch_atom_end, ch_atom_end.data(), ch_atom_end.size() * sizeof(int));
            upload(d_nl_dmat_row_ptr, dmat_row_ptr.data(), dmat_row_ptr.size() * sizeof(int));
            upload(d_nl_dmat_vals, dmat_vals.data(), dmat_vals.size() * sizeof(double));
        }

        // Upload projector & residuals
        if (nblock > 0)
        {
            if (real_block)
            {
                upload(d_block_r, prep.block_real_flat.data(), prep.block_real_flat.size() * sizeof(double));
                upload(d_block_s_r, prep.block_s_real_flat.data(), prep.block_s_real_flat.size() * sizeof(double));
                if (nretained > 0 && !prep.residuals_real_flat.empty())
                {
                    upload(d_res_r, prep.residuals_real_flat.data(), prep.residuals_real_flat.size() * sizeof(double));
                }
            }
            else
            {
                upload(d_block_c, prep.block_flat.data(), prep.block_flat.size() * sizeof(Complex));
                upload(d_block_s_c, prep.block_s_flat.data(), prep.block_s_flat.size() * sizeof(Complex));
                if (nretained > 0 && !prep.residuals_flat.empty())
                {
                    upload(d_res_c, prep.residuals_flat.data(), prep.residuals_flat.size() * sizeof(Complex));
                }
            }
        }

        // Upload FDM tables (also detect real FDM at Gamma for FP32 real split-complex path)
        fdm_ready = prep.fdm.ready;
        fdm_is_real = false;
        if (fdm_ready)
        {
            fdm_cell_volume = prep.fdm.cell_volume;
            fdm_mean_vloc = prep.fdm.mean_vloc;
            double max_im = 0.0;
            for (int d = 0; d < 3; ++d)
            {
                fdm_n[d] = prep.fdm.n[d];
                fdm_half_g[d] = prep.fdm.half_g[d];
                upload(d_fdm_lam[d], prep.fdm.lambda[d].data(), prep.fdm.lambda[d].size() * sizeof(double));
                upload(d_fdm_q[d], prep.fdm.q[d].data(), prep.fdm.q[d].size() * sizeof(Complex));
                upload(d_fdm_qa[d], prep.fdm.q_adj[d].data(), prep.fdm.q_adj[d].size() * sizeof(Complex));
                for (const auto& z : prep.fdm.q[d]) { max_im = std::max(max_im, std::abs(z.imag())); }
                for (const auto& z : prep.fdm.q_adj[d]) { max_im = std::max(max_im, std::abs(z.imag())); }
            }
            if (max_im < 1e-12)
            {
                fdm_is_real = true;
                for (int d = 0; d < 3; ++d)
                {
                    std::vector<float> lam_f(prep.fdm.lambda[d].size());
                    for (std::size_t i = 0; i < lam_f.size(); ++i) { lam_f[i] = static_cast<float>(prep.fdm.lambda[d][i]); }
                    std::vector<float> q_f(prep.fdm.q[d].size());
                    for (std::size_t i = 0; i < q_f.size(); ++i) { q_f[i] = static_cast<float>(prep.fdm.q[d][i].real()); }
                    std::vector<float> qa_f(prep.fdm.q_adj[d].size());
                    for (std::size_t i = 0; i < qa_f.size(); ++i) { qa_f[i] = static_cast<float>(prep.fdm.q_adj[d][i].real()); }
                    upload(d_fdm_lam_f[d], lam_f.data(), lam_f.size() * sizeof(float));
                    upload(d_fdm_q_f[d], q_f.data(), q_f.size() * sizeof(float));
                    upload(d_fdm_qa_f[d], qa_f.data(), qa_f.size() * sizeof(float));
                }
            }
        }
        HIP_CHECK(hipStreamSynchronize(stream));
    }

    void ensure_batch(int nbatch)
    {
        if (nbatch <= cap_batch) { return; }
        free_batch();
        cap_batch = nbatch;
        const std::size_t nv = static_cast<std::size_t>(ndof) * static_cast<std::size_t>(cap_batch);
        const std::size_t m_max = static_cast<std::size_t>(std::max({1, nblock, nretained}));

        HIP_CHECK(hipMalloc(&d_sources, nv * sizeof(hipDoubleComplex)));
        HIP_CHECK(hipMalloc(&d_rhs, nv * sizeof(hipDoubleComplex)));
        HIP_CHECK(hipMalloc(&d_X, nv * sizeof(hipDoubleComplex)));
        HIP_CHECK(hipMalloc(&d_R, nv * sizeof(hipDoubleComplex)));
        HIP_CHECK(hipMalloc(&d_P, nv * sizeof(hipDoubleComplex)));
        HIP_CHECK(hipMalloc(&d_work1, nv * sizeof(hipDoubleComplex)));
        HIP_CHECK(hipMalloc(&d_work2, nv * sizeof(hipDoubleComplex)));
        HIP_CHECK(hipMalloc(&d_px, nv * sizeof(hipDoubleComplex)));
        HIP_CHECK(hipMalloc(&d_sh, nv * sizeof(hipDoubleComplex)));
        HIP_CHECK(hipMalloc(&d_fdm_b1, nv * sizeof(hipDoubleComplex)));
        HIP_CHECK(hipMalloc(&d_fdm_b2, nv * sizeof(hipDoubleComplex)));
        HIP_CHECK(hipMalloc(&d_coeff, m_max * static_cast<std::size_t>(cap_batch) * sizeof(hipDoubleComplex)));
        if (nretained > 0)
        {
            HIP_CHECK(hipMalloc(&d_vmat, static_cast<std::size_t>(nretained) * cap_batch * sizeof(hipDoubleComplex)));
            HIP_CHECK(hipMalloc(&d_inv_lam, static_cast<std::size_t>(nretained) * sizeof(hipDoubleComplex)));
        }
        if (real_block)
        {
            HIP_CHECK(hipMalloc(&d_ri_x, 2 * nv * sizeof(double)));
            HIP_CHECK(hipMalloc(&d_ri_c, 2 * m_max * static_cast<std::size_t>(cap_batch) * sizeof(double)));
            HIP_CHECK(hipMalloc(&d_ri_c_split, 32 * 2 * m_max * static_cast<std::size_t>(cap_batch) * sizeof(double)));
            HIP_CHECK(hipMalloc(&d_ri_y, 2 * nv * sizeof(double)));
        }
        if (total_nl_ch > 0)
        {
            HIP_CHECK(hipMalloc(&d_nl_proj, static_cast<std::size_t>(total_nl_ch) * cap_batch * sizeof(hipDoubleComplex)));
            HIP_CHECK(hipMalloc(&d_nl_comb, static_cast<std::size_t>(total_nl_ch) * cap_batch * sizeof(hipDoubleComplex)));
        }
        HIP_CHECK(hipMalloc(&d_active, static_cast<std::size_t>(cap_batch) * sizeof(int)));
        HIP_CHECK(hipMalloc(&d_scalars_c, static_cast<std::size_t>(cap_batch) * sizeof(hipDoubleComplex)));
        HIP_CHECK(hipMalloc(&d_rho, static_cast<std::size_t>(cap_batch) * sizeof(hipDoubleComplex)));
        HIP_CHECK(hipMalloc(&d_alpha_beta, static_cast<std::size_t>(cap_batch) * sizeof(hipDoubleComplex)));
        HIP_CHECK(hipMalloc(&d_scalars_d, 3 * static_cast<std::size_t>(cap_batch) * sizeof(double)));
        HIP_CHECK(hipMalloc(&d_bnorm, static_cast<std::size_t>(cap_batch) * sizeof(double)));
        HIP_CHECK(hipMalloc(&d_res, static_cast<std::size_t>(cap_batch) * sizeof(double)));
        HIP_CHECK(hipMalloc(&d_iters, static_cast<std::size_t>(cap_batch) * sizeof(int)));
        HIP_CHECK(hipMalloc(&d_skip, static_cast<std::size_t>(cap_batch) * sizeof(uint8_t)));
        HIP_CHECK(hipMalloc(&d_done, static_cast<std::size_t>(cap_batch) * sizeof(uint8_t)));
        HIP_CHECK(hipMalloc(&d_conv, static_cast<std::size_t>(cap_batch) * sizeof(uint8_t)));
    }

    void real_mat_complex_gemm_gpu(
        hipblasOperation_t transA,
        int m,
        int ncols,
        int k,
        double alpha,
        const double* d_A,
        int lda,
        const hipDoubleComplex* d_X_in,
        bool add_to_y,
        hipDoubleComplex* d_Y_out)
    {
        const std::size_t kn = static_cast<std::size_t>(k) * static_cast<std::size_t>(ncols);
        const std::size_t mn = static_cast<std::size_t>(m) * static_cast<std::size_t>(ncols);
        const int blk = 256;
        hipLaunchKernelGGL(complex_to_split_real_kernel,
                           dim3((kn + blk - 1) / blk), dim3(blk), 0, stream,
                           kn, d_X_in, d_ri_x, d_ri_x + kn);
        const double one_d = 1.0, zero_d = 0.0;
        double* dst_r = (m == ndof) ? d_ri_y : d_ri_c;
        HIPBLAS_CHECK(hipblasDgemm(blas, transA, HIPBLAS_OP_N,
                                   m, 2 * ncols, k,
                                   &one_d, d_A, lda,
                                   d_ri_x, k,
                                   &zero_d, dst_r, m));
        if (add_to_y)
        {
            hipLaunchKernelGGL(split_real_axpy_complex_kernel,
                               dim3((mn + blk - 1) / blk), dim3(blk), 0, stream,
                               mn, alpha, dst_r, dst_r + mn, d_Y_out);
        }
        else if (alpha == 1.0)
        {
            hipLaunchKernelGGL(split_real_to_complex_kernel,
                               dim3((mn + blk - 1) / blk), dim3(blk), 0, stream,
                               mn, dst_r, dst_r + mn, d_Y_out);
        }
        else
        {
            HIP_CHECK(hipMemsetAsync(d_Y_out, 0, mn * sizeof(hipDoubleComplex), stream));
            hipLaunchKernelGGL(split_real_axpy_complex_kernel,
                               dim3((mn + blk - 1) / blk), dim3(blk), 0, stream,
                               mn, alpha, dst_r, dst_r + mn, d_Y_out);
        }
    }

    // Phase 4: Split-K fused real projector (saturates all 60 CUs for skinny-K nblock x 2*ncols x ndof)
    void proj_real_fused_gpu(const double* d_left_r, const double* d_right_r,
                             const hipDoubleComplex* d_in, hipDoubleComplex* d_out, int ncols)
    {
        const std::size_t kn = static_cast<std::size_t>(ndof) * static_cast<std::size_t>(ncols);
        const int blk = 256;
        hipLaunchKernelGGL(complex_to_split_real_kernel,
                           dim3((kn + blk - 1) / blk), dim3(blk), 0, stream,
                           kn, d_in, d_ri_x, d_ri_x + kn);
        const double one_d = 1.0, zero_d = 0.0, mone_d = -1.0;

        int splitk = 16;
        if (const char* sk_env = std::getenv("ABACUS_STERNHEIMER_FE_HIP_SPLITK"))
        {
            splitk = std::atoi(sk_env);
        }
        if (splitk > 32) { splitk = 32; }
        if (splitk > 1 && ndof >= 16384 && nblock > 0 && nblock <= 128 && d_ri_c_split != nullptr)
        {
            const int k_chunk = ndof / splitk;
            const int k_rem = ndof - splitk * k_chunk;
            const int out_elems = nblock * 2 * ncols;
            HIPBLAS_CHECK(hipblasDgemmStridedBatched(
                blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                nblock, 2 * ncols, k_chunk,
                &one_d,
                d_right_r, ndof, static_cast<long long>(k_chunk),
                d_ri_x, ndof, static_cast<long long>(k_chunk),
                &zero_d,
                d_ri_c_split, nblock, static_cast<long long>(out_elems),
                splitk));
            if (k_rem > 0)
            {
                const int k_off = splitk * k_chunk;
                HIPBLAS_CHECK(hipblasDgemm(
                    blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                    nblock, 2 * ncols, k_rem,
                    &one_d,
                    d_right_r + k_off, ndof,
                    d_ri_x + k_off, ndof,
                    &one_d,
                    d_ri_c_split, nblock));
            }
            hipLaunchKernelGGL(splitk_reduce_kernel,
                               dim3((out_elems + blk - 1) / blk), dim3(blk), 0, stream,
                               out_elems, splitk, d_ri_c_split, d_ri_c);
        }
        else
        {
            HIPBLAS_CHECK(hipblasDgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                       nblock, 2 * ncols, ndof,
                                       &one_d, d_right_r, ndof,
                                       d_ri_x, ndof,
                                       &zero_d, d_ri_c, nblock));
        }

        HIPBLAS_CHECK(hipblasDgemm(blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                   ndof, 2 * ncols, nblock,
                                   &mone_d, d_left_r, ndof,
                                   d_ri_c, nblock,
                                   &one_d, d_ri_x, ndof));
        hipLaunchKernelGGL(split_real_to_complex_kernel,
                           dim3((kn + blk - 1) / blk), dim3(blk), 0, stream,
                           kn, d_ri_x, d_ri_x + kn, d_out);
    }

    void proj_batch_gpu(const hipDoubleComplex* d_in, hipDoubleComplex* d_out, int ncols)
    {
        if (ncols <= 0) { return; }
        if (nblock == 0)
        {
            if (d_out != d_in)
            {
                const std::size_t bytes = static_cast<std::size_t>(ndof) * ncols * sizeof(hipDoubleComplex);
                HIP_CHECK(hipMemcpyAsync(d_out, d_in, bytes, hipMemcpyDeviceToDevice, stream));
            }
            return;
        }
        if (real_block)
        {
            proj_real_fused_gpu(d_block_r, d_block_s_r, d_in, d_out, ncols);
        }
        else
        {
            const std::size_t bytes = static_cast<std::size_t>(ndof) * ncols * sizeof(hipDoubleComplex);
            if (d_out != d_in) { HIP_CHECK(hipMemcpyAsync(d_out, d_in, bytes, hipMemcpyDeviceToDevice, stream)); }
            const hipDoubleComplex one = make_hipDoubleComplex(1.0, 0.0);
            const hipDoubleComplex zero = make_hipDoubleComplex(0.0, 0.0);
            const hipDoubleComplex mone = make_hipDoubleComplex(-1.0, 0.0);
            HIPBLAS_CHECK(zgemm_wrap(blas, HIPBLAS_OP_C, HIPBLAS_OP_N,
                                     nblock, ncols, ndof, &one, d_block_s_c, ndof, d_in, ndof, &zero, d_coeff, nblock));
            HIPBLAS_CHECK(zgemm_wrap(blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                     ndof, ncols, nblock, &mone, d_block_c, ndof, d_coeff, nblock, &one, d_out, ndof));
        }
    }

    void proj_adj_batch_gpu(const hipDoubleComplex* d_in, hipDoubleComplex* d_out, int ncols)
    {
        if (ncols <= 0) { return; }
        if (nblock == 0)
        {
            if (d_out != d_in)
            {
                const std::size_t bytes = static_cast<std::size_t>(ndof) * ncols * sizeof(hipDoubleComplex);
                HIP_CHECK(hipMemcpyAsync(d_out, d_in, bytes, hipMemcpyDeviceToDevice, stream));
            }
            return;
        }
        if (real_block)
        {
            proj_real_fused_gpu(d_block_s_r, d_block_r, d_in, d_out, ncols);
        }
        else
        {
            const std::size_t bytes = static_cast<std::size_t>(ndof) * ncols * sizeof(hipDoubleComplex);
            if (d_out != d_in) { HIP_CHECK(hipMemcpyAsync(d_out, d_in, bytes, hipMemcpyDeviceToDevice, stream)); }
            const hipDoubleComplex one = make_hipDoubleComplex(1.0, 0.0);
            const hipDoubleComplex zero = make_hipDoubleComplex(0.0, 0.0);
            const hipDoubleComplex mone = make_hipDoubleComplex(-1.0, 0.0);
            HIPBLAS_CHECK(zgemm_wrap(blas, HIPBLAS_OP_C, HIPBLAS_OP_N,
                                     nblock, ncols, ndof, &one, d_block_c, ndof, d_in, ndof, &zero, d_coeff, nblock));
            HIPBLAS_CHECK(zgemm_wrap(blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                     ndof, ncols, nblock, &mone, d_block_s_c, ndof, d_coeff, nblock, &one, d_out, ndof));
        }
    }

    void apply_ham_batch_gpu(const double k[3], Complex shift_s,
                             const hipDoubleComplex* d_in, hipDoubleComplex* d_out, int ncols)
    {
        if (ncols <= 0) { return; }
        const std::size_t bytes = static_cast<std::size_t>(ndof) * ncols * sizeof(hipDoubleComplex);
        HIP_CHECK(hipMemsetAsync(d_out, 0, bytes, stream));

        const double k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
        const int has_k = (k[0] != 0.0 || k[1] != 0.0 || k[2] != 0.0) ? 1 : 0;
        const hipDoubleComplex eff_s = make_hipDoubleComplex(shift_s.real() + 0.5 * k2, shift_s.imag());

        const char* color_env = std::getenv("ABACUS_STERNHEIMER_FE_HIP_COLOR_HAM");
        const bool use_color = (num_colors > 0) && (color_env == nullptr || std::atoi(color_env) != 0);

        auto launch_mf = [&](int count, int offset, bool atomic_mode) {
            dim3 grid(count, ncols);
            if (!atomic_mode)
            {
                if (p == 5 && qn == 5)
                {
                    hipLaunchKernelGGL((fe_apply_shifted_mf_kernel<5, 5, false>), grid, dim3(128), 0, stream,
                                       count, offset, d_color_elem_ids, ndof, ncols, has_k, k[0], k[1], k[2], eff_s,
                                       d_b1d, d_d1d, d_w3d, d_elem_dofs, d_elem_metrics, d_elem_vloc_w, d_in, d_out);
                }
                else if (p == 4 && qn == 4)
                {
                    hipLaunchKernelGGL((fe_apply_shifted_mf_kernel<4, 4, false>), grid, dim3(64), 0, stream,
                                       count, offset, d_color_elem_ids, ndof, ncols, has_k, k[0], k[1], k[2], eff_s,
                                       d_b1d, d_d1d, d_w3d, d_elem_dofs, d_elem_metrics, d_elem_vloc_w, d_in, d_out);
                }
                else if (p == 3 && qn == 3)
                {
                    hipLaunchKernelGGL((fe_apply_shifted_mf_kernel<3, 3, false>), grid, dim3(64), 0, stream,
                                       count, offset, d_color_elem_ids, ndof, ncols, has_k, k[0], k[1], k[2], eff_s,
                                       d_b1d, d_d1d, d_w3d, d_elem_dofs, d_elem_metrics, d_elem_vloc_w, d_in, d_out);
                }
            }
            else
            {
                if (p == 5 && qn == 5)
                {
                    hipLaunchKernelGGL((fe_apply_shifted_mf_kernel<5, 5, true>), grid, dim3(128), 0, stream,
                                       count, 0, nullptr, ndof, ncols, has_k, k[0], k[1], k[2], eff_s,
                                       d_b1d, d_d1d, d_w3d, d_elem_dofs, d_elem_metrics, d_elem_vloc_w, d_in, d_out);
                }
                else if (p == 4 && qn == 4)
                {
                    hipLaunchKernelGGL((fe_apply_shifted_mf_kernel<4, 4, true>), grid, dim3(64), 0, stream,
                                       count, 0, nullptr, ndof, ncols, has_k, k[0], k[1], k[2], eff_s,
                                       d_b1d, d_d1d, d_w3d, d_elem_dofs, d_elem_metrics, d_elem_vloc_w, d_in, d_out);
                }
                else if (p == 3 && qn == 3)
                {
                    hipLaunchKernelGGL((fe_apply_shifted_mf_kernel<3, 3, true>), grid, dim3(64), 0, stream,
                                       count, 0, nullptr, ndof, ncols, has_k, k[0], k[1], k[2], eff_s,
                                       d_b1d, d_d1d, d_w3d, d_elem_dofs, d_elem_metrics, d_elem_vloc_w, d_in, d_out);
                }
            }
        };

        if (use_color)
        {
            for (int c = 0; c < num_colors; ++c)
            {
                const int off = color_offsets[static_cast<std::size_t>(c)];
                const int cnt = color_offsets[static_cast<std::size_t>(c + 1)] - off;
                if (cnt > 0) { launch_mf(cnt, off, false); }
            }
        }
        else
        {
            launch_mf(num_elements, 0, true);
        }

        if (total_nl_ch > 0)
        {
            dim3 nl_grid(total_nl_ch, ncols);
            if (!nonlocal_is_complex)
            {
                hipLaunchKernelGGL(nl_project_real_kernel, nl_grid, dim3(64), 0, stream,
                                   total_nl_ch, ndof, ncols, d_nl_row_ptr, d_nl_col_idx, d_nl_val_r, d_in, d_nl_proj);
            }
            else
            {
                hipLaunchKernelGGL(nl_project_complex_kernel, nl_grid, dim3(64), 0, stream,
                                   total_nl_ch, ndof, ncols, d_nl_row_ptr, d_nl_col_idx, d_nl_val_c, d_in, d_nl_proj);
            }
            dim3 dmat_grid((total_nl_ch + 63) / 64, ncols);
            hipLaunchKernelGGL(nl_dmat_kernel, dmat_grid, dim3(64), 0, stream,
                               total_nl_ch, ncols, d_nl_ch_atom_begin, d_nl_ch_atom_end,
                               d_nl_dmat_row_ptr, d_nl_dmat_vals, d_nl_proj, d_nl_comb);
            if (!nonlocal_is_complex)
            {
                hipLaunchKernelGGL(nl_scatter_real_kernel, nl_grid, dim3(64), 0, stream,
                                   total_nl_ch, ndof, ncols, d_nl_row_ptr, d_nl_col_idx, d_nl_val_r, d_nl_comb, d_out);
            }
            else
            {
                hipLaunchKernelGGL(nl_scatter_complex_kernel, nl_grid, dim3(64), 0, stream,
                                   total_nl_ch, ndof, ncols, d_nl_row_ptr, d_nl_col_idx, d_nl_val_c, d_nl_comb, d_out);
            }
        }
    }

    void apply_fdm_batch_gpu(double shift_re, double shift_im,
                             const hipDoubleComplex* d_in, hipDoubleComplex* d_out, int ncols)
    {
        if (ncols <= 0) { return; }
        const int N1 = fdm_n[0], N2 = fdm_n[1], N3 = fdm_n[2];
        const int N12 = N1 * N2;
        const int Ntot = N12 * N3;

        const char* fdm_fp32_env = std::getenv("ABACUS_STERNHEIMER_FE_FDM_FP32");
        const bool use_fp32_fdm = fdm_is_real && (fdm_fp32_env == nullptr || std::atoi(fdm_fp32_env) != 0);
        if (use_fp32_fdm)
        {
            const std::size_t kn = static_cast<std::size_t>(Ntot) * static_cast<std::size_t>(ncols);
            float* b1_f = reinterpret_cast<float*>(d_fdm_b1);
            float* b2_f = reinterpret_cast<float*>(d_fdm_b2);
            const int blk = 256;
            const int ncol2 = 2 * ncols;
            const float one_f = 1.0f, zero_f = 0.0f;

            const char* fused_fdm_env = std::getenv("ABACUS_STERNHEIMER_FE_HIP_FUSED_FDM");
            const std::size_t lds_bytes = static_cast<std::size_t>(2 * N2 * (N1 + 1)) * sizeof(float);
            const bool use_fused_m12 = (N1 <= 64 && N2 <= 64 && lds_bytes <= 49152)
                                       && (fused_fdm_env != nullptr && std::atoi(fused_fdm_env) != 0);

            if (use_fused_m12)
            {
                hipLaunchKernelGGL(fdm_mode12_fwd_fused_fp32_kernel,
                                   dim3(N3, ncols, 2), dim3(256), lds_bytes, stream,
                                   N1, N2, N3, d_fdm_qa_f[0], d_fdm_qa_f[1],
                                   d_in, b2_f, b2_f + kn);
            }
            else
            {
                hipLaunchKernelGGL(complex_double_to_split_float_kernel,
                                   dim3((kn + blk - 1) / blk), dim3(blk), 0, stream,
                                   kn, d_in, b2_f, b2_f + kn);
                HIPBLAS_CHECK(hipblasSgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                           N1, N2 * N3 * ncol2, N1,
                                           &one_f, d_fdm_qa_f[0], N1, b2_f, N1, &zero_f, b1_f, N1));
                HIPBLAS_CHECK(hipblasSgemmStridedBatched(blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                                         N1, N2, N2,
                                                         &one_f, b1_f, N1, N12,
                                                         d_fdm_qa_f[1], N2, 0,
                                                         &zero_f, b2_f, N1, N12,
                                                         N3 * ncol2));
            }

            HIPBLAS_CHECK(hipblasSgemmStridedBatched(blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                                     N12, N3, N3,
                                                     &one_f, b2_f, N12, Ntot,
                                                     d_fdm_qa_f[2], N3, 0,
                                                     &zero_f, b1_f, N12, Ntot,
                                                     ncol2));
            hipLaunchKernelGGL(fdm_diag_divide_split_float_kernel,
                               dim3((kn + blk - 1) / blk), dim3(blk), 0, stream,
                               N1, N2, N3, ncols, static_cast<float>(1.0 / fdm_cell_volume),
                               static_cast<float>(fdm_half_g[0]),
                               static_cast<float>(fdm_half_g[1]),
                               static_cast<float>(fdm_half_g[2]),
                               static_cast<float>(shift_re),
                               static_cast<float>(shift_im),
                               d_fdm_lam_f[0], d_fdm_lam_f[1], d_fdm_lam_f[2],
                               b1_f, b1_f + kn);
            HIPBLAS_CHECK(hipblasSgemmStridedBatched(blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                                     N12, N3, N3,
                                                     &one_f, b1_f, N12, Ntot,
                                                     d_fdm_q_f[2], N3, 0,
                                                     &zero_f, b2_f, N12, Ntot,
                                                     ncol2));

            if (use_fused_m12)
            {
                hipLaunchKernelGGL(fdm_mode12_inv_fused_fp32_kernel,
                                   dim3(N3, ncols, 2), dim3(256), lds_bytes, stream,
                                   N1, N2, N3, d_fdm_q_f[0], d_fdm_q_f[1],
                                   b2_f, b2_f + kn, d_out);
            }
            else
            {
                HIPBLAS_CHECK(hipblasSgemmStridedBatched(blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                                         N1, N2, N2,
                                                         &one_f, b2_f, N1, N12,
                                                         d_fdm_q_f[1], N2, 0,
                                                         &zero_f, b1_f, N1, N12,
                                                         N3 * ncol2));
                HIPBLAS_CHECK(hipblasSgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                           N1, N2 * N3 * ncol2, N1,
                                           &one_f, d_fdm_q_f[0], N1, b1_f, N1, &zero_f, b2_f, N1));
                hipLaunchKernelGGL(split_float_to_complex_double_kernel,
                                   dim3((kn + blk - 1) / blk), dim3(blk), 0, stream,
                                   kn, b2_f, b2_f + kn, d_out);
            }
            return;
        }

        const hipDoubleComplex one = make_hipDoubleComplex(1.0, 0.0);
        const hipDoubleComplex zero = make_hipDoubleComplex(0.0, 0.0);

        HIPBLAS_CHECK(zgemm_wrap(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                 N1, N2 * N3 * ncols, N1,
                                 &one, d_fdm_qa[0], N1, d_in, N1, &zero, d_fdm_b1, N1));
        HIPBLAS_CHECK(zgemm_strided_wrap(blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                         N1, N2, N2,
                                         &one, d_fdm_b1, N1, N12,
                                         d_fdm_qa[1], N2, 0,
                                         &zero, d_fdm_b2, N1, N12,
                                         N3 * ncols));
        HIPBLAS_CHECK(zgemm_strided_wrap(blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                         N12, N3, N3,
                                         &one, d_fdm_b2, N12, Ntot,
                                         d_fdm_qa[2], N3, 0,
                                         &zero, d_fdm_b1, N12, Ntot,
                                         ncols));
        const std::size_t total = static_cast<std::size_t>(Ntot) * static_cast<std::size_t>(ncols);
        const int blk = 256;
        hipLaunchKernelGGL(fdm_diag_divide_kernel,
                           dim3((total + blk - 1) / blk), dim3(blk), 0, stream,
                           N1, N2, N3, ncols, 1.0 / fdm_cell_volume,
                           fdm_half_g[0], fdm_half_g[1], fdm_half_g[2],
                           shift_re, shift_im,
                           d_fdm_lam[0], d_fdm_lam[1], d_fdm_lam[2], d_fdm_b1);
        HIPBLAS_CHECK(zgemm_strided_wrap(blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                         N12, N3, N3,
                                         &one, d_fdm_b1, N12, Ntot,
                                         d_fdm_q[2], N3, 0,
                                         &zero, d_fdm_b2, N12, Ntot,
                                         ncols));
        HIPBLAS_CHECK(zgemm_strided_wrap(blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                         N1, N2, N2,
                                         &one, d_fdm_b2, N1, N12,
                                         d_fdm_q[1], N2, 0,
                                         &zero, d_fdm_b1, N1, N12,
                                         N3 * ncols));
        HIPBLAS_CHECK(zgemm_wrap(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                 N1, N2 * N3 * ncols, N1,
                                 &one, d_fdm_q[0], N1, d_fdm_b1, N1, &zero, d_out, N1));
    }

    // Phase 4: Device-resident COCG solver.
    // Precondition: d_rhs is populated on GPU; d_X holds initial guess (or zero if !has_initial_guess).
    // Postcondition: d_X holds raw solution, d_work1 holds P * d_X (external solution) on GPU.
    void solve_cocg_device_resident(
        const SternheimerFEHamiltonian& hamiltonian,
        const double k[3],
        const SternheimerFEDeltaPrepared& prepared,
        double omega,
        double epsilon_occupied,
        int nbatch,
        bool has_initial_guess,
        double tol,
        int max_it,
        const SternheimerFESolveOptions& options,
        const std::complex<double>* sources_flat_for_fallback,
        const std::complex<double>* v_override_flat,
        SternheimerFEBatchWorkspace* workspace,
        std::vector<int>& col_iters,
        std::vector<double>& col_res,
        std::vector<uint8_t>& col_conv)
    {
        const Complex shift_s = -Complex(epsilon_occupied, -omega);
        const double fdm_shift_re = std::max(prepared.fdm.mean_vloc - epsilon_occupied, 0.05);
        const bool do_prof = (std::getenv("ABACUS_STERNHEIMER_FE_PROFILE_SYNC") != nullptr
                              && std::atoi(std::getenv("ABACUS_STERNHEIMER_FE_PROFILE_SYNC")) != 0);
        auto now_s = []() { return std::chrono::steady_clock::now(); };
        auto dt_s = [&](const std::chrono::steady_clock::time_point& t0) {
            HIP_CHECK(hipStreamSynchronize(stream));
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        };

        auto apply_batch_gpu = [&](const hipDoubleComplex* d_in, hipDoubleComplex* d_out, int ncols) {
            if (ncols <= 0) { return; }
            if (workspace != nullptr) { workspace->n_apply_cols += ncols; }
            const auto t_p0 = do_prof ? now_s() : std::chrono::steady_clock::time_point{};
            proj_batch_gpu(d_in, d_px, ncols);
            if (do_prof && workspace != nullptr) { workspace->t_proj += dt_s(t_p0); }

            const auto t_h0 = do_prof ? now_s() : std::chrono::steady_clock::time_point{};
            apply_ham_batch_gpu(k, shift_s, d_px, d_sh, ncols);
            if (do_prof && workspace != nullptr) { workspace->t_ham += dt_s(t_h0); }

            const auto t_r0 = do_prof ? now_s() : std::chrono::steady_clock::time_point{};
            if (nretained > 0)
            {
                if (real_block && d_res_r != nullptr)
                {
                    real_mat_complex_gemm_gpu(HIPBLAS_OP_T, nretained, ncols, ndof, 1.0,
                                              d_res_r, ndof, d_px, false, d_coeff);
                    hipLaunchKernelGGL(scale_rows_complex_kernel,
                                       dim3((nretained + 63) / 64, ncols), dim3(64), 0, stream,
                                       nretained, ncols, d_inv_lam, d_coeff);
                    real_mat_complex_gemm_gpu(HIPBLAS_OP_N, ndof, ncols, nretained, 1.0,
                                              d_res_r, ndof, d_coeff, true, d_sh);
                }
                else if (d_res_c != nullptr)
                {
                    const hipDoubleComplex one = make_hipDoubleComplex(1.0, 0.0);
                    const hipDoubleComplex zero = make_hipDoubleComplex(0.0, 0.0);
                    HIPBLAS_CHECK(zgemm_wrap(blas, HIPBLAS_OP_C, HIPBLAS_OP_N,
                                             nretained, ncols, ndof, &one, d_res_c, ndof,
                                             d_px, ndof, &zero, d_coeff, nretained));
                    hipLaunchKernelGGL(scale_rows_complex_kernel,
                                       dim3((nretained + 63) / 64, ncols), dim3(64), 0, stream,
                                       nretained, ncols, d_inv_lam, d_coeff);
                    HIPBLAS_CHECK(zgemm_wrap(blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                             ndof, ncols, nretained, &one, d_res_c, ndof,
                                             d_coeff, nretained, &one, d_sh, ndof));
                }
            }
            if (do_prof && workspace != nullptr) { workspace->t_res += dt_s(t_r0); }

            const auto t_pa0 = do_prof ? now_s() : std::chrono::steady_clock::time_point{};
            proj_adj_batch_gpu(d_sh, d_out, ncols);
            if (do_prof && workspace != nullptr) { workspace->t_proj += dt_s(t_pa0); }
        };

        auto precond_batch_gpu = [&](const hipDoubleComplex* d_in, hipDoubleComplex* d_out, int ncols) {
            if (ncols <= 0) { return; }
            if (workspace != nullptr) { workspace->n_fdm_cols += ncols; }
            const auto t_f0 = do_prof ? now_s() : std::chrono::steady_clock::time_point{};
            apply_fdm_batch_gpu(fdm_shift_re, omega, d_in, d_out, ncols);
            if (do_prof && workspace != nullptr) { workspace->t_fdm += dt_s(t_f0); }
        };

        constexpr int kRedChunks = 16;
        const std::size_t batch_bytes = static_cast<std::size_t>(ndof) * nbatch * sizeof(hipDoubleComplex);

        std::vector<double> h_norm2(static_cast<std::size_t>(nbatch), 0.0);
        HIP_CHECK(hipMemsetAsync(d_scalars_d, 0, nbatch * sizeof(double), stream));
        hipLaunchKernelGGL(col_norm2_kernel, dim3(kRedChunks, nbatch), dim3(256), 0, stream,
                           ndof, nbatch, d_rhs, d_scalars_d);
        HIP_CHECK(hipMemcpyAsync(h_norm2.data(), d_scalars_d, nbatch * sizeof(double), hipMemcpyDeviceToHost, stream));
        if (!has_initial_guess)
        {
            HIP_CHECK(hipMemsetAsync(d_X, 0, batch_bytes, stream));
        }
        HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<double> bnorm(static_cast<std::size_t>(nbatch), 0.0);
        col_iters.assign(static_cast<std::size_t>(nbatch), 0);
        col_res.assign(static_cast<std::size_t>(nbatch), 0.0);
        std::vector<uint8_t> col_done(static_cast<std::size_t>(nbatch), 0);
        col_conv.assign(static_cast<std::size_t>(nbatch), 0);
        for (int j = 0; j < nbatch; ++j)
        {
            bnorm[static_cast<std::size_t>(j)] = std::sqrt(h_norm2[static_cast<std::size_t>(j)]);
            if (bnorm[static_cast<std::size_t>(j)] == 0.0)
            {
                col_done[static_cast<std::size_t>(j)] = 1;
                col_conv[static_cast<std::size_t>(j)] = 1;
            }
        }

        if (has_initial_guess)
        {
            apply_batch_gpu(d_X, d_work1, nbatch);
            hipLaunchKernelGGL(sub_cols_kernel, dim3((ndof + 255) / 256, nbatch), dim3(256), 0, stream,
                               ndof, nbatch, d_rhs, d_work1, d_R);
            HIP_CHECK(hipMemsetAsync(d_scalars_d, 0, nbatch * sizeof(double), stream));
            hipLaunchKernelGGL(col_norm2_kernel, dim3(kRedChunks, nbatch), dim3(256), 0, stream,
                               ndof, nbatch, d_R, d_scalars_d);
            HIP_CHECK(hipMemcpyAsync(h_norm2.data(), d_scalars_d, nbatch * sizeof(double), hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            for (int j = 0; j < nbatch; ++j)
            {
                if (col_done[static_cast<std::size_t>(j)]) { continue; }
                const double rel = std::sqrt(h_norm2[static_cast<std::size_t>(j)]) / bnorm[static_cast<std::size_t>(j)];
                col_res[static_cast<std::size_t>(j)] = rel;
                if (rel <= tol)
                {
                    col_done[static_cast<std::size_t>(j)] = 1;
                    col_conv[static_cast<std::size_t>(j)] = 1;
                }
            }
        }
        else
        {
            HIP_CHECK(hipMemcpyAsync(d_R, d_rhs, batch_bytes, hipMemcpyDeviceToDevice, stream));
        }

        std::vector<int> active;
        active.reserve(static_cast<std::size_t>(nbatch));
        for (int j = 0; j < nbatch; ++j)
        {
            if (!col_done[static_cast<std::size_t>(j)]) { active.push_back(j); }
        }

        HIP_CHECK(hipMemcpyAsync(d_bnorm, bnorm.data(), nbatch * sizeof(double), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_done, col_done.data(), nbatch * sizeof(uint8_t), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_conv, col_conv.data(), nbatch * sizeof(uint8_t), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_iters, col_iters.data(), nbatch * sizeof(int), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_res, col_res.data(), nbatch * sizeof(double), hipMemcpyHostToDevice, stream));

        if (!active.empty())
        {
            const int nact = static_cast<int>(active.size());
            HIP_CHECK(hipMemcpyAsync(d_active, active.data(), nact * sizeof(int), hipMemcpyHostToDevice, stream));
            const hipDoubleComplex* r_act = d_R;
            if (nact != nbatch)
            {
                hipLaunchKernelGGL(gather_cols_kernel, dim3((ndof + 255) / 256, nact), dim3(256), 0, stream,
                                   ndof, nact, d_active, d_R, d_work1);
                r_act = d_work1;
            }
            precond_batch_gpu(r_act, d_work2, nact);
            HIP_CHECK(hipMemsetAsync(d_scalars_c, 0, nact * sizeof(hipDoubleComplex), stream));
            hipLaunchKernelGGL(cocg_udot_rz_kernel, dim3(kRedChunks, nact), dim3(256), 0, stream,
                               ndof, nact, 1, d_active, r_act, d_work2, d_P, d_scalars_c);
            hipLaunchKernelGGL(cocg_init_rho_kernel, dim3((nact + 63) / 64), dim3(64), 0, stream,
                               nact, d_active, d_scalars_c, d_rho);
        }

        int sync_interval = 2;
        if (const char* si_env = std::getenv("ABACUS_STERNHEIMER_FE_HIP_SYNC_INTERVAL"))
        {
            const int parsed = std::atoi(si_env);
            if (parsed >= 1 && parsed <= 16) { sync_interval = parsed; }
        }
        int sync_min_iter = 6;
        if (const char* sm_env = std::getenv("ABACUS_STERNHEIMER_FE_HIP_SYNC_MIN_ITER"))
        {
            const int parsed = std::atoi(sm_env);
            if (parsed >= 1 && parsed <= 50) { sync_min_iter = parsed; }
        }

        int iter = 0;
        bool active_dirty_on_device = false;
        while (!active.empty() && iter < max_it)
        {
            const int nact = static_cast<int>(active.size());
            if (active_dirty_on_device)
            {
                HIP_CHECK(hipMemcpyAsync(d_active, active.data(), nact * sizeof(int), hipMemcpyHostToDevice, stream));
                active_dirty_on_device = false;
            }
            const hipDoubleComplex* p_act = d_P;
            if (nact != nbatch)
            {
                hipLaunchKernelGGL(gather_cols_kernel, dim3((ndof + 255) / 256, nact), dim3(256), 0, stream,
                                   ndof, nact, d_active, d_P, d_work1);
                p_act = d_work1;
            }
            apply_batch_gpu(p_act, d_work2, nact);
            ++iter;

            // Device-resident denom -> alpha -> update XR -> check residual (ZERO host syncs!)
            HIP_CHECK(hipMemsetAsync(d_scalars_c, 0, nact * sizeof(hipDoubleComplex), stream));
            HIP_CHECK(hipMemsetAsync(d_scalars_d, 0, 2 * nact * sizeof(double), stream));
            hipLaunchKernelGGL(cocg_denom_kernel, dim3(kRedChunks, nact), dim3(256), 0, stream,
                               ndof, nact, p_act, d_work2,
                               d_scalars_c, d_scalars_d, d_scalars_d + nact);
            hipLaunchKernelGGL(cocg_compute_alpha_kernel, dim3((nact + 63) / 64), dim3(64), 0, stream,
                               nact, d_active, d_rho, d_scalars_c, d_scalars_d, d_scalars_d + nact,
                               d_done, d_alpha_beta, d_skip);
            HIP_CHECK(hipMemsetAsync(d_scalars_d, 0, nact * sizeof(double), stream));
            hipLaunchKernelGGL(cocg_update_xr_kernel, dim3(kRedChunks, nact), dim3(256), 0, stream,
                               ndof, nact, d_active, d_alpha_beta, d_skip,
                               p_act, d_work2, d_X, d_R, d_scalars_d);
            hipLaunchKernelGGL(cocg_check_res_kernel, dim3((nact + 63) / 64), dim3(64), 0, stream,
                               nact, iter, 0.9 * tol, d_active, d_skip, d_scalars_d, d_bnorm,
                               d_iters, d_res, d_done, d_conv);

            // Periodic host compaction of active columns
            const bool do_sync = (iter >= max_it)
                                 || (iter >= sync_min_iter && ((iter - sync_min_iter) % sync_interval == 0));
            if (do_sync)
            {
                HIP_CHECK(hipMemcpyAsync(col_done.data(), d_done, nbatch * sizeof(uint8_t), hipMemcpyDeviceToHost, stream));
                HIP_CHECK(hipStreamSynchronize(stream));
                std::vector<int> next_active;
                next_active.reserve(active.size());
                for (int col : active)
                {
                    if (!col_done[static_cast<std::size_t>(col)]) { next_active.push_back(col); }
                }
                if (next_active.size() != active.size())
                {
                    active.swap(next_active);
                    active_dirty_on_device = true;
                }
                if (active.empty() || iter >= max_it) { break; }
            }

            const int nact2 = static_cast<int>(active.size());
            if (active_dirty_on_device)
            {
                HIP_CHECK(hipMemcpyAsync(d_active, active.data(), nact2 * sizeof(int), hipMemcpyHostToDevice, stream));
                active_dirty_on_device = false;
            }
            const hipDoubleComplex* r_act2 = d_R;
            if (nact2 != nbatch)
            {
                hipLaunchKernelGGL(gather_cols_kernel, dim3((ndof + 255) / 256, nact2), dim3(256), 0, stream,
                                   ndof, nact2, d_active, d_R, d_work1);
                r_act2 = d_work1;
            }
            precond_batch_gpu(r_act2, d_work2, nact2);
            HIP_CHECK(hipMemsetAsync(d_scalars_c, 0, nact2 * sizeof(hipDoubleComplex), stream));
            hipLaunchKernelGGL(cocg_udot_rz_kernel, dim3(kRedChunks, nact2), dim3(256), 0, stream,
                               ndof, nact2, 0, d_active, r_act2, d_work2, d_P, d_scalars_c);
            hipLaunchKernelGGL(cocg_compute_beta_kernel, dim3((nact2 + 63) / 64), dim3(64), 0, stream,
                               nact2, d_active, d_scalars_c, d_rho, d_done, d_alpha_beta, d_skip);
            hipLaunchKernelGGL(cocg_update_p_kernel, dim3((ndof + 255) / 256, nact2), dim3(256), 0, stream,
                               ndof, nact2, d_active, d_alpha_beta, d_skip, d_work2, d_P);
        }

        // Pull iteration counts & verify true residuals in one batch on GPU
        HIP_CHECK(hipMemcpyAsync(col_iters.data(), d_iters, nbatch * sizeof(int), hipMemcpyDeviceToHost, stream));
        apply_batch_gpu(d_X, d_work1, nbatch);
        hipLaunchKernelGGL(sub_cols_kernel, dim3((ndof + 255) / 256, nbatch), dim3(256), 0, stream,
                           ndof, nbatch, d_rhs, d_work1, d_work2);
        HIP_CHECK(hipMemsetAsync(d_scalars_d, 0, nbatch * sizeof(double), stream));
        hipLaunchKernelGGL(col_norm2_kernel, dim3(kRedChunks, nbatch), dim3(256), 0, stream,
                           ndof, nbatch, d_work2, d_scalars_d);
        HIP_CHECK(hipMemcpyAsync(h_norm2.data(), d_scalars_d, nbatch * sizeof(double),
                                 hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<int> fallback_cols;
        for (int j = 0; j < nbatch; ++j)
        {
            if (bnorm[static_cast<std::size_t>(j)] == 0.0) { continue; }
            const double rel = std::sqrt(h_norm2[static_cast<std::size_t>(j)]) / bnorm[static_cast<std::size_t>(j)];
            col_res[static_cast<std::size_t>(j)] = rel;
            col_conv[static_cast<std::size_t>(j)] = (rel <= tol) ? 1 : 0;
            if (!col_conv[static_cast<std::size_t>(j)]) { fallback_cols.push_back(j); }
        }

        if (!fallback_cols.empty() && std::getenv("ABACUS_STERNHEIMER_FE_PROFILE") != nullptr)
        {
            std::fprintf(stderr, "[FE-HIP-FALLBACK] omega=%.4f fallback=%zu/%d max_res=%.3e\n",
                         omega, fallback_cols.size(), nbatch,
                         *std::max_element(col_res.begin(), col_res.end()));
            std::fflush(stderr);
        }
        if (!fallback_cols.empty() && sources_flat_for_fallback != nullptr)
        {
            std::vector<Complex> h_X(static_cast<std::size_t>(ndof) * nbatch);
            HIP_CHECK(hipMemcpyAsync(h_X.data(), d_X, batch_bytes, hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            for (int j : fallback_cols)
            {
                std::vector<Complex> src(sources_flat_for_fallback + static_cast<std::size_t>(j) * ndof,
                                         sources_flat_for_fallback + static_cast<std::size_t>(j + 1) * ndof);
                std::vector<Complex> v_ov;
                if (v_override_flat != nullptr && nretained > 0)
                {
                    v_ov.assign(v_override_flat + static_cast<std::size_t>(j) * nretained,
                                v_override_flat + static_cast<std::size_t>(j + 1) * nretained);
                }
                std::vector<Complex> ig(h_X.data() + static_cast<std::size_t>(j) * ndof,
                                        h_X.data() + static_cast<std::size_t>(j + 1) * ndof);
                auto s = solve_sternheimer_fe_delta_prepared(
                    hamiltonian, k, prepared, omega, src, options,
                    v_override_flat ? &v_ov : nullptr, &ig, &epsilon_occupied);
                std::memcpy(h_X.data() + static_cast<std::size_t>(j) * ndof, s.external.data(), ndof * sizeof(Complex));
                col_iters[static_cast<std::size_t>(j)] = s.iterations;
                col_res[static_cast<std::size_t>(j)] = s.relative_residual;
                col_conv[static_cast<std::size_t>(j)] = s.converged ? 1 : 0;
            }
            HIP_CHECK(hipMemcpyAsync(d_X, h_X.data(), batch_bytes, hipMemcpyHostToDevice, stream));
        }

        // Final projected external solution: d_work1 = P * d_X
        proj_batch_gpu(d_X, d_work1, nbatch);
    }

    // Batched Right-Preconditioned GMRES(m) with CGS2 on GPU for arbitrary complex k-points.
    // Same pre/postconditions as solve_cocg_device_resident.
    void solve_gmres_device_resident(
        const SternheimerFEHamiltonian& hamiltonian,
        const double k[3],
        const SternheimerFEDeltaPrepared& prepared,
        double omega,
        double epsilon_occupied,
        int nbatch,
        bool has_initial_guess,
        double tol,
        int max_it,
        const SternheimerFESolveOptions& options,
        const std::complex<double>* sources_flat_for_fallback,
        const std::complex<double>* v_override_flat,
        SternheimerFEBatchWorkspace* workspace,
        std::vector<int>& col_iters,
        std::vector<double>& col_res,
        std::vector<uint8_t>& col_conv)
    {
        const Complex shift_s = -Complex(epsilon_occupied, -omega);
        const double fdm_shift_re = std::max(prepared.fdm.mean_vloc - epsilon_occupied, 0.05);
        int restart_m = 30;
        if (const char* m_env = std::getenv("ABACUS_STERNHEIMER_FE_GMRES_RESTART"))
        {
            const int parsed = std::atoi(m_env);
            if (parsed >= 5 && parsed <= 60) { restart_m = parsed; }
        }
        restart_m = std::min(restart_m, std::max(1, max_it));
        ensure_gmres(nbatch, restart_m);

        const bool do_prof = (std::getenv("ABACUS_STERNHEIMER_FE_PROFILE_SYNC") != nullptr
                              && std::atoi(std::getenv("ABACUS_STERNHEIMER_FE_PROFILE_SYNC")) != 0);
        auto now_s = []() { return std::chrono::steady_clock::now(); };
        auto dt_s = [&](const std::chrono::steady_clock::time_point& t0) {
            HIP_CHECK(hipStreamSynchronize(stream));
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        };

        auto apply_batch_gpu = [&](const hipDoubleComplex* d_in, hipDoubleComplex* d_out, int ncols) {
            if (ncols <= 0) { return; }
            if (workspace != nullptr) { workspace->n_apply_cols += ncols; }
            const auto t_p0 = do_prof ? now_s() : std::chrono::steady_clock::time_point{};
            proj_batch_gpu(d_in, d_px, ncols);
            if (do_prof && workspace != nullptr) { workspace->t_proj += dt_s(t_p0); }

            const auto t_h0 = do_prof ? now_s() : std::chrono::steady_clock::time_point{};
            apply_ham_batch_gpu(k, shift_s, d_px, d_sh, ncols);
            if (do_prof && workspace != nullptr) { workspace->t_ham += dt_s(t_h0); }

            const auto t_r0 = do_prof ? now_s() : std::chrono::steady_clock::time_point{};
            if (nretained > 0)
            {
                if (real_block && d_res_r != nullptr)
                {
                    real_mat_complex_gemm_gpu(HIPBLAS_OP_T, nretained, ncols, ndof, 1.0,
                                              d_res_r, ndof, d_px, false, d_coeff);
                    hipLaunchKernelGGL(scale_rows_complex_kernel,
                                       dim3((nretained + 63) / 64, ncols), dim3(64), 0, stream,
                                       nretained, ncols, d_inv_lam, d_coeff);
                    real_mat_complex_gemm_gpu(HIPBLAS_OP_N, ndof, ncols, nretained, 1.0,
                                              d_res_r, ndof, d_coeff, true, d_sh);
                }
                else if (d_res_c != nullptr)
                {
                    const hipDoubleComplex one = make_hipDoubleComplex(1.0, 0.0);
                    const hipDoubleComplex zero = make_hipDoubleComplex(0.0, 0.0);
                    HIPBLAS_CHECK(zgemm_wrap(blas, HIPBLAS_OP_C, HIPBLAS_OP_N,
                                             nretained, ncols, ndof, &one, d_res_c, ndof,
                                             d_px, ndof, &zero, d_coeff, nretained));
                    hipLaunchKernelGGL(scale_rows_complex_kernel,
                                       dim3((nretained + 63) / 64, ncols), dim3(64), 0, stream,
                                       nretained, ncols, d_inv_lam, d_coeff);
                    HIPBLAS_CHECK(zgemm_wrap(blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                             ndof, ncols, nretained, &one, d_res_c, ndof,
                                             d_coeff, nretained, &one, d_sh, ndof));
                }
            }
            if (do_prof && workspace != nullptr) { workspace->t_res += dt_s(t_r0); }

            const auto t_pa0 = do_prof ? now_s() : std::chrono::steady_clock::time_point{};
            proj_adj_batch_gpu(d_sh, d_out, ncols);
            if (do_prof && workspace != nullptr) { workspace->t_proj += dt_s(t_pa0); }
        };

        auto precond_batch_gpu = [&](const hipDoubleComplex* d_in, hipDoubleComplex* d_out, int ncols) {
            if (ncols <= 0) { return; }
            if (workspace != nullptr) { workspace->n_fdm_cols += ncols; }
            const auto t_f0 = do_prof ? now_s() : std::chrono::steady_clock::time_point{};
            apply_fdm_batch_gpu(fdm_shift_re, omega, d_in, d_out, ncols);
            if (do_prof && workspace != nullptr) { workspace->t_fdm += dt_s(t_f0); }
        };

        constexpr int kRedChunks = 16;
        const std::size_t batch_bytes = static_cast<std::size_t>(ndof) * nbatch * sizeof(hipDoubleComplex);

        std::vector<double> h_norm2(static_cast<std::size_t>(nbatch), 0.0);
        HIP_CHECK(hipMemsetAsync(d_scalars_d, 0, nbatch * sizeof(double), stream));
        hipLaunchKernelGGL(col_norm2_kernel, dim3(kRedChunks, nbatch), dim3(256), 0, stream,
                           ndof, nbatch, d_rhs, d_scalars_d);
        HIP_CHECK(hipMemcpyAsync(h_norm2.data(), d_scalars_d, nbatch * sizeof(double), hipMemcpyDeviceToHost, stream));
        if (!has_initial_guess)
        {
            HIP_CHECK(hipMemsetAsync(d_X, 0, batch_bytes, stream));
        }
        HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<double> bnorm(static_cast<std::size_t>(nbatch), 0.0);
        col_iters.assign(static_cast<std::size_t>(nbatch), 0);
        col_res.assign(static_cast<std::size_t>(nbatch), 0.0);
        std::vector<uint8_t> col_done(static_cast<std::size_t>(nbatch), 0);
        col_conv.assign(static_cast<std::size_t>(nbatch), 0);
        for (int j = 0; j < nbatch; ++j)
        {
            bnorm[static_cast<std::size_t>(j)] = std::sqrt(h_norm2[static_cast<std::size_t>(j)]);
            if (bnorm[static_cast<std::size_t>(j)] == 0.0)
            {
                col_done[static_cast<std::size_t>(j)] = 1;
                col_conv[static_cast<std::size_t>(j)] = 1;
            }
        }

        if (has_initial_guess)
        {
            apply_batch_gpu(d_X, d_work1, nbatch);
            hipLaunchKernelGGL(sub_cols_kernel, dim3((ndof + 255) / 256, nbatch), dim3(256), 0, stream,
                               ndof, nbatch, d_rhs, d_work1, d_R);
            HIP_CHECK(hipMemsetAsync(d_scalars_d, 0, nbatch * sizeof(double), stream));
            hipLaunchKernelGGL(col_norm2_kernel, dim3(kRedChunks, nbatch), dim3(256), 0, stream,
                               ndof, nbatch, d_R, d_scalars_d);
            HIP_CHECK(hipMemcpyAsync(h_norm2.data(), d_scalars_d, nbatch * sizeof(double), hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            for (int j = 0; j < nbatch; ++j)
            {
                if (col_done[static_cast<std::size_t>(j)]) { continue; }
                const double rel = std::sqrt(h_norm2[static_cast<std::size_t>(j)]) / bnorm[static_cast<std::size_t>(j)];
                col_res[static_cast<std::size_t>(j)] = rel;
                if (rel <= tol)
                {
                    col_done[static_cast<std::size_t>(j)] = 1;
                    col_conv[static_cast<std::size_t>(j)] = 1;
                }
            }
        }
        else
        {
            HIP_CHECK(hipMemcpyAsync(d_R, d_rhs, batch_bytes, hipMemcpyDeviceToDevice, stream));
        }

        std::vector<int> active;
        active.reserve(static_cast<std::size_t>(nbatch));
        std::vector<double> h_inv(static_cast<std::size_t>(nbatch), 0.0);
        std::vector<Complex> h_h1, h_h2, h_Y;

        while (true)
        {
            active.clear();
            int max_rem = 0;
            for (int j = 0; j < nbatch; ++j)
            {
                if (!col_done[static_cast<std::size_t>(j)] && col_iters[static_cast<std::size_t>(j)] < max_it)
                {
                    active.push_back(j);
                    max_rem = std::max(max_rem, max_it - col_iters[static_cast<std::size_t>(j)]);
                }
            }
            if (active.empty() || max_rem <= 0) { break; }
            const int nact = static_cast<int>(active.size());
            const int m_this = std::min(restart_m, max_rem);
            const std::size_t stride_v = static_cast<std::size_t>(ndof) * static_cast<std::size_t>(nact);
            const dim3 vec_grid((ndof + 255) / 256, nact);

            HIP_CHECK(hipMemcpyAsync(d_active, active.data(), nact * sizeof(int), hipMemcpyHostToDevice, stream));
            hipLaunchKernelGGL(gather_cols_kernel, vec_grid, dim3(256), 0, stream,
                               ndof, nact, d_active, d_R, d_work2);
            HIP_CHECK(hipMemsetAsync(d_scalars_d, 0, nact * sizeof(double), stream));
            hipLaunchKernelGGL(col_norm2_kernel, dim3(kRedChunks, nact), dim3(256), 0, stream,
                               ndof, nact, d_work2, d_scalars_d);
            HIP_CHECK(hipMemcpyAsync(h_norm2.data(), d_scalars_d, nact * sizeof(double), hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));

            std::vector<std::vector<Complex>> H_mat(static_cast<std::size_t>(nact),
                                                    std::vector<Complex>(static_cast<std::size_t>((m_this + 1) * m_this), Complex(0.0, 0.0)));
            std::vector<std::vector<Complex>> cs_c(static_cast<std::size_t>(nact), std::vector<Complex>(static_cast<std::size_t>(m_this), Complex(1.0, 0.0)));
            std::vector<std::vector<double>> cs_s(static_cast<std::size_t>(nact), std::vector<double>(static_cast<std::size_t>(m_this), 0.0));
            std::vector<std::vector<Complex>> g_vec(static_cast<std::size_t>(nact), std::vector<Complex>(static_cast<std::size_t>(m_this + 1), Complex(0.0, 0.0)));
            std::vector<int> col_k(static_cast<std::size_t>(nact), 0);
            std::vector<uint8_t> col_hit(static_cast<std::size_t>(nact), 0);

            int n_hit = 0;
            for (int a = 0; a < nact; ++a)
            {
                const double beta = std::sqrt(h_norm2[static_cast<std::size_t>(a)]);
                g_vec[static_cast<std::size_t>(a)][0] = Complex(beta, 0.0);
                if (beta <= 1e-30)
                {
                    h_inv[static_cast<std::size_t>(a)] = 0.0;
                    col_hit[static_cast<std::size_t>(a)] = 1;
                    ++n_hit;
                }
                else
                {
                    h_inv[static_cast<std::size_t>(a)] = 1.0 / beta;
                }
            }
            if (n_hit == nact)
            {
                for (int j : active) { col_done[static_cast<std::size_t>(j)] = 1; col_conv[static_cast<std::size_t>(j)] = 1; }
                break;
            }

            HIP_CHECK(hipMemcpyAsync(d_gmres_inv, h_inv.data(), nact * sizeof(double), hipMemcpyHostToDevice, stream));
            hipLaunchKernelGGL(gmres_scale_cols_kernel, vec_grid, dim3(256), 0, stream,
                               ndof, nact, d_gmres_inv, d_work2, d_gmres_V);

            int k_steps = 0;
            for (int j = 0; j < m_this; ++j)
            {
                const hipDoubleComplex* d_Vj = d_gmres_V + static_cast<std::size_t>(j) * stride_v;
                // Right preconditioning: z = M^{-1} v_j, w = A z
                precond_batch_gpu(d_Vj, d_work1, nact);
                apply_batch_gpu(d_work1, d_work2, nact);

                const int nvecs = j + 1;
                const std::size_t h_count = static_cast<std::size_t>(nvecs) * static_cast<std::size_t>(nact);
                // CGS Pass 1
                hipLaunchKernelGGL(gmres_cgs_dots_kernel, dim3(nvecs, nact), dim3(256), 0, stream,
                                   ndof, nact, nvecs, stride_v, d_gmres_V, d_work2, d_gmres_H1);
                hipLaunchKernelGGL(gmres_cgs_axpy_kernel, vec_grid, dim3(256), 0, stream,
                                   ndof, nact, nvecs, stride_v, d_gmres_V, d_gmres_H1, d_work2);
                // CGS Pass 2 (reorthogonalization)
                hipLaunchKernelGGL(gmres_cgs_dots_kernel, dim3(nvecs, nact), dim3(256), 0, stream,
                                   ndof, nact, nvecs, stride_v, d_gmres_V, d_work2, d_gmres_H2);
                hipLaunchKernelGGL(gmres_cgs_axpy_kernel, vec_grid, dim3(256), 0, stream,
                                   ndof, nact, nvecs, stride_v, d_gmres_V, d_gmres_H2, d_work2);

                HIP_CHECK(hipMemsetAsync(d_scalars_d, 0, nact * sizeof(double), stream));
                hipLaunchKernelGGL(col_norm2_kernel, dim3(kRedChunks, nact), dim3(256), 0, stream,
                                   ndof, nact, d_work2, d_scalars_d);

                h_h1.resize(h_count);
                h_h2.resize(h_count);
                HIP_CHECK(hipMemcpyAsync(h_h1.data(), d_gmres_H1, h_count * sizeof(Complex), hipMemcpyDeviceToHost, stream));
                HIP_CHECK(hipMemcpyAsync(h_h2.data(), d_gmres_H2, h_count * sizeof(Complex), hipMemcpyDeviceToHost, stream));
                HIP_CHECK(hipMemcpyAsync(h_norm2.data(), d_scalars_d, nact * sizeof(double), hipMemcpyDeviceToHost, stream));
                HIP_CHECK(hipStreamSynchronize(stream));

                k_steps = j + 1;
                n_hit = 0;
                for (int a = 0; a < nact; ++a)
                {
                    const double wnorm = std::sqrt(h_norm2[static_cast<std::size_t>(a)]);
                    h_inv[static_cast<std::size_t>(a)] = (wnorm > 1e-30) ? (1.0 / wnorm) : 0.0;
                    if (col_hit[static_cast<std::size_t>(a)])
                    {
                        ++n_hit;
                        continue;
                    }
                    auto& Ha = H_mat[static_cast<std::size_t>(a)];
                    for (int i = 0; i < nvecs; ++i)
                    {
                        const std::size_t idx = static_cast<std::size_t>(i) * nact + a;
                        Ha[static_cast<std::size_t>(i) * m_this + j] = h_h1[idx] + h_h2[idx];
                    }
                    Ha[static_cast<std::size_t>(j + 1) * m_this + j] = Complex(wnorm, 0.0);

                    // Apply previous unitary Givens rotations
                    for (int i = 0; i < j; ++i)
                    {
                        const Complex ci = cs_c[static_cast<std::size_t>(a)][static_cast<std::size_t>(i)];
                        const double si = cs_s[static_cast<std::size_t>(a)][static_cast<std::size_t>(i)];
                        const Complex hi = Ha[static_cast<std::size_t>(i) * m_this + j];
                        const Complex hi1 = Ha[static_cast<std::size_t>(i + 1) * m_this + j];
                        Ha[static_cast<std::size_t>(i) * m_this + j] = std::conj(ci) * hi + si * hi1;
                        Ha[static_cast<std::size_t>(i + 1) * m_this + j] = -si * hi + ci * hi1;
                    }

                    // New Givens rotation eliminating Ha[j+1, j] (real >= 0)
                    const Complex hjj = Ha[static_cast<std::size_t>(j) * m_this + j];
                    const double hj1 = Ha[static_cast<std::size_t>(j + 1) * m_this + j].real();
                    const double r = std::hypot(std::abs(hjj), hj1);
                    Complex cj(1.0, 0.0);
                    double sj = 0.0;
                    if (r > 0.0)
                    {
                        cj = hjj / r;
                        sj = hj1 / r;
                    }
                    cs_c[static_cast<std::size_t>(a)][static_cast<std::size_t>(j)] = cj;
                    cs_s[static_cast<std::size_t>(a)][static_cast<std::size_t>(j)] = sj;
                    Ha[static_cast<std::size_t>(j) * m_this + j] = Complex(r, 0.0);
                    Ha[static_cast<std::size_t>(j + 1) * m_this + j] = Complex(0.0, 0.0);

                    const Complex gj = g_vec[static_cast<std::size_t>(a)][static_cast<std::size_t>(j)];
                    g_vec[static_cast<std::size_t>(a)][static_cast<std::size_t>(j)] = std::conj(cj) * gj;
                    g_vec[static_cast<std::size_t>(a)][static_cast<std::size_t>(j + 1)] = -sj * gj;

                    const int orig_j = active[static_cast<std::size_t>(a)];
                    col_k[static_cast<std::size_t>(a)] = j + 1;
                    col_iters[static_cast<std::size_t>(orig_j)] += 1;
                    const double est_rel = std::abs(g_vec[static_cast<std::size_t>(a)][static_cast<std::size_t>(j + 1)])
                                           / bnorm[static_cast<std::size_t>(orig_j)];
                    if (est_rel <= tol * 0.9 || wnorm <= 1e-30 || col_iters[static_cast<std::size_t>(orig_j)] >= max_it)
                    {
                        col_hit[static_cast<std::size_t>(a)] = 1;
                        ++n_hit;
                    }
                }

                if (n_hit == nact) { break; }
                if (j + 1 < m_this)
                {
                    HIP_CHECK(hipMemcpyAsync(d_gmres_inv, h_inv.data(), nact * sizeof(double), hipMemcpyHostToDevice, stream));
                    hipDoubleComplex* d_Vj1 = d_gmres_V + static_cast<std::size_t>(j + 1) * stride_v;
                    hipLaunchKernelGGL(gmres_scale_cols_kernel, vec_grid, dim3(256), 0, stream,
                                       ndof, nact, d_gmres_inv, d_work2, d_Vj1);
                }
            }

            // Host triangular back-substitution for each active column
            h_Y.assign(static_cast<std::size_t>(k_steps) * static_cast<std::size_t>(nact), Complex(0.0, 0.0));
            for (int a = 0; a < nact; ++a)
            {
                const int ka = col_k[static_cast<std::size_t>(a)];
                if (ka <= 0) { continue; }
                const auto& Ha = H_mat[static_cast<std::size_t>(a)];
                std::vector<Complex> ya(static_cast<std::size_t>(ka), Complex(0.0, 0.0));
                for (int i = ka - 1; i >= 0; --i)
                {
                    Complex sum = g_vec[static_cast<std::size_t>(a)][static_cast<std::size_t>(i)];
                    for (int c = i + 1; c < ka; ++c)
                    {
                        sum -= Ha[static_cast<std::size_t>(i) * m_this + c] * ya[static_cast<std::size_t>(c)];
                    }
                    const Complex diag = Ha[static_cast<std::size_t>(i) * m_this + i];
                    ya[static_cast<std::size_t>(i)] = (std::abs(diag) > 1e-30) ? (sum / diag) : Complex(0.0, 0.0);
                }
                for (int i = 0; i < ka; ++i)
                {
                    h_Y[static_cast<std::size_t>(i) * nact + a] = ya[static_cast<std::size_t>(i)];
                }
            }

            // Update X += M^{-1} (V * Y) on GPU
            HIP_CHECK(hipMemcpyAsync(d_gmres_Y, h_Y.data(), h_Y.size() * sizeof(Complex), hipMemcpyHostToDevice, stream));
            hipLaunchKernelGGL(gmres_lincomb_kernel, vec_grid, dim3(256), 0, stream,
                               ndof, nact, k_steps, stride_v, d_gmres_V, d_gmres_Y, d_work2);
            precond_batch_gpu(d_work2, d_work1, nact);
            hipLaunchKernelGGL(gmres_add_scatter_kernel, vec_grid, dim3(256), 0, stream,
                               ndof, nact, d_active, d_work1, d_X);

            // Recompute true residual on active columns
            hipLaunchKernelGGL(gather_cols_kernel, vec_grid, dim3(256), 0, stream,
                               ndof, nact, d_active, d_X, d_work1);
            apply_batch_gpu(d_work1, d_work2, nact);
            hipLaunchKernelGGL(gather_cols_kernel, vec_grid, dim3(256), 0, stream,
                               ndof, nact, d_active, d_rhs, d_work1);
            hipLaunchKernelGGL(sub_cols_kernel, vec_grid, dim3(256), 0, stream,
                               ndof, nact, d_work1, d_work2, d_work2);
            hipLaunchKernelGGL(gmres_scatter_cols_kernel, vec_grid, dim3(256), 0, stream,
                               ndof, nact, d_active, d_work2, d_R);
            HIP_CHECK(hipMemsetAsync(d_scalars_d, 0, nact * sizeof(double), stream));
            hipLaunchKernelGGL(col_norm2_kernel, dim3(kRedChunks, nact), dim3(256), 0, stream,
                               ndof, nact, d_work2, d_scalars_d);
            HIP_CHECK(hipMemcpyAsync(h_norm2.data(), d_scalars_d, nact * sizeof(double), hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));

            for (int a = 0; a < nact; ++a)
            {
                const int orig_j = active[static_cast<std::size_t>(a)];
                const double rel = std::sqrt(h_norm2[static_cast<std::size_t>(a)]) / bnorm[static_cast<std::size_t>(orig_j)];
                col_res[static_cast<std::size_t>(orig_j)] = rel;
                if (rel <= tol)
                {
                    col_done[static_cast<std::size_t>(orig_j)] = 1;
                    col_conv[static_cast<std::size_t>(orig_j)] = 1;
                }
            }
        }

        std::vector<int> fallback_cols;
        for (int j = 0; j < nbatch; ++j)
        {
            if (bnorm[static_cast<std::size_t>(j)] == 0.0) { continue; }
            if (!col_conv[static_cast<std::size_t>(j)]) { fallback_cols.push_back(j); }
        }
        if (!fallback_cols.empty() && sources_flat_for_fallback != nullptr)
        {
            std::vector<Complex> h_X(static_cast<std::size_t>(ndof) * nbatch);
            HIP_CHECK(hipMemcpyAsync(h_X.data(), d_X, batch_bytes, hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            for (int j : fallback_cols)
            {
                std::vector<Complex> src(sources_flat_for_fallback + static_cast<std::size_t>(j) * ndof,
                                         sources_flat_for_fallback + static_cast<std::size_t>(j + 1) * ndof);
                std::vector<Complex> v_ov;
                if (v_override_flat != nullptr && nretained > 0)
                {
                    v_ov.assign(v_override_flat + static_cast<std::size_t>(j) * nretained,
                                v_override_flat + static_cast<std::size_t>(j + 1) * nretained);
                }
                std::vector<Complex> ig(h_X.data() + static_cast<std::size_t>(j) * ndof,
                                        h_X.data() + static_cast<std::size_t>(j + 1) * ndof);
                auto s = solve_sternheimer_fe_delta_prepared(
                    hamiltonian, k, prepared, omega, src, options,
                    v_override_flat ? &v_ov : nullptr, &ig, &epsilon_occupied);
                std::memcpy(h_X.data() + static_cast<std::size_t>(j) * ndof, s.external.data(), ndof * sizeof(Complex));
                col_iters[static_cast<std::size_t>(j)] = s.iterations;
                col_res[static_cast<std::size_t>(j)] = s.relative_residual;
                col_conv[static_cast<std::size_t>(j)] = s.converged ? 1 : 0;
            }
            HIP_CHECK(hipMemcpyAsync(d_X, h_X.data(), batch_bytes, hipMemcpyHostToDevice, stream));
        }

        // Final projected external solution: d_work1 = P * d_X
        proj_batch_gpu(d_X, d_work1, nbatch);
    }
};

std::mutex g_hip_mutex;
std::unique_ptr<HipContext> g_hip_ctx;

} // namespace

int sternheimer_fe_hip_device_count()
{
    int ndev = 0;
    hipError_t err = hipGetDeviceCount(&ndev);
    if (err != hipSuccess)
    {
        (void)hipGetLastError();
        return 0;
    }
    return ndev;
}

bool sternheimer_fe_hip_enabled()
{
    if (const char* env = std::getenv("ABACUS_STERNHEIMER_FE_GPU"))
    {
        if (std::atoi(env) == 0) { return false; }
    }
    return sternheimer_fe_hip_device_count() > 0;
}

int sternheimer_fe_hip_batch_size()
{
    int bs = 64;
    if (const char* env = std::getenv("ABACUS_STERNHEIMER_FE_GPU_BATCH"))
    {
        const int parsed = std::atoi(env);
        if (parsed >= 1 && parsed <= 512) { bs = parsed; }
    }
    return bs;
}

void sternheimer_fe_hip_clear_cache()
{
    std::lock_guard<std::mutex> lock(g_hip_mutex);
    g_hip_ctx.reset();
}

bool solve_sternheimer_fe_delta_prepared_batch_hip(
    const SternheimerFEHamiltonian& hamiltonian,
    const double k[3],
    const SternheimerFEDeltaPrepared& prepared,
    double omega,
    int nbatch,
    const std::complex<double>* sources_flat,
    const SternheimerFESolveOptions& options,
    const std::complex<double>* v_override_flat,
    const std::complex<double>* initial_guess_flat,
    const double* epsilon_occupied_override,
    SternheimerFEBatchWorkspace* workspace,
    SternheimerFEBatchSolveResult& out_result)
{
    if (!sternheimer_fe_hip_enabled()) { return false; }
    if (!hamiltonian.matrix_free_ready()) { return false; }
    const int p = hamiltonian.poly_p();
    const int qn = hamiltonian.quad_n();
    if (!((p == 5 && qn == 5) || (p == 4 && qn == 4) || (p == 3 && qn == 3))) { return false; }

    const char* precond_env = std::getenv("ABACUS_STERNHEIMER_FE_PRECOND");
    const bool force_jacobi = (precond_env != nullptr && std::strcmp(precond_env, "jacobi") == 0);
    const bool enable_pmg = (precond_env != nullptr && std::strcmp(precond_env, "pmg") == 0);
    const bool use_fdm = options.jacobi_preconditioner && !force_jacobi && !enable_pmg && prepared.fdm.ready;
    if (!use_fdm) { return false; }

    const double k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
    const bool is_gamma = (k2 < 1e-24);
    const char* solver_env = std::getenv("ABACUS_STERNHEIMER_FE_SOLVER");
    const bool force_gmres = (solver_env != nullptr && std::strcmp(solver_env, "gmres") == 0);
    const bool use_cocg = is_gamma && prepared.real_block && !prepared.block_real_flat.empty() && !force_gmres;

    const int ndof = hamiltonian.ndof();
    const int nretained = static_cast<int>(prepared.retained_energies.size());
    out_result = SternheimerFEBatchSolveResult{};
    out_result.solution_flat.assign(static_cast<std::size_t>(ndof) * nbatch, Complex(0.0, 0.0));
    out_result.external_flat.assign(static_cast<std::size_t>(ndof) * nbatch, Complex(0.0, 0.0));
    out_result.coefficients_flat.assign(static_cast<std::size_t>(nretained) * nbatch, Complex(0.0, 0.0));
    if (nbatch <= 0 || ndof <= 0) { return true; }

    std::lock_guard<std::mutex> lock(g_hip_mutex);
    if (!g_hip_ctx) { g_hip_ctx.reset(new HipContext()); }
    HipContext& ctx = *g_hip_ctx;
    ctx.ensure_static(hamiltonian, prepared, k);
    ctx.ensure_batch(nbatch);

    const double epsilon_occupied
        = (epsilon_occupied_override != nullptr) ? *epsilon_occupied_override : prepared.epsilon_occupied;
    double tol = options.tolerance;
    if (const char* tol_env = std::getenv("ABACUS_STERNHEIMER_FE_TOL"))
    {
        const double parsed = std::atof(tol_env);
        if (parsed > 0.0) { tol = parsed; }
    }
    const int max_it = options.max_iterations;

    const std::size_t batch_bytes = static_cast<std::size_t>(ndof) * nbatch * sizeof(hipDoubleComplex);
    HIP_CHECK(hipMemcpyAsync(ctx.d_sources, sources_flat, batch_bytes, hipMemcpyHostToDevice, ctx.stream));

    std::vector<Complex> inv_lambda(static_cast<std::size_t>(nretained));
    if (nretained > 0)
    {
        for (int a = 0; a < nretained; ++a)
        {
            inv_lambda[static_cast<std::size_t>(a)]
                = Complex(1.0, 0.0) / Complex(epsilon_occupied - prepared.retained_energies[static_cast<std::size_t>(a)], -omega);
        }
        HIP_CHECK(hipMemcpyAsync(ctx.d_inv_lam, inv_lambda.data(),
                                 static_cast<std::size_t>(nretained) * sizeof(hipDoubleComplex),
                                 hipMemcpyHostToDevice, ctx.stream));
        if (v_override_flat != nullptr)
        {
            HIP_CHECK(hipMemcpyAsync(ctx.d_vmat, v_override_flat,
                                     static_cast<std::size_t>(nretained) * nbatch * sizeof(hipDoubleComplex),
                                     hipMemcpyHostToDevice, ctx.stream));
        }
        else if (ctx.real_block)
        {
            const double* d_ret_r = ctx.d_block_r + static_cast<std::size_t>(ctx.occupied_count) * ndof;
            ctx.real_mat_complex_gemm_gpu(HIPBLAS_OP_T, nretained, nbatch, ndof, 1.0,
                                          d_ret_r, ndof, ctx.d_sources, false, ctx.d_vmat);
        }
        else
        {
            const hipDoubleComplex one = make_hipDoubleComplex(1.0, 0.0);
            const hipDoubleComplex zero = make_hipDoubleComplex(0.0, 0.0);
            const hipDoubleComplex* d_ret_c = ctx.d_block_c + static_cast<std::size_t>(ctx.occupied_count) * ndof;
            HIPBLAS_CHECK(zgemm_wrap(ctx.blas, HIPBLAS_OP_C, HIPBLAS_OP_N,
                                     nretained, nbatch, ndof, &one, d_ret_c, ndof,
                                     ctx.d_sources, ndof, &zero, ctx.d_vmat, nretained));
        }

        HIP_CHECK(hipMemcpyAsync(ctx.d_coeff, ctx.d_vmat,
                                 static_cast<std::size_t>(nretained) * nbatch * sizeof(hipDoubleComplex),
                                 hipMemcpyDeviceToDevice, ctx.stream));
        hipLaunchKernelGGL(scale_rows_complex_kernel,
                           dim3((nretained + 63) / 64, nbatch), dim3(64), 0, ctx.stream,
                           nretained, nbatch, ctx.d_inv_lam, ctx.d_coeff);
        if (ctx.real_block && ctx.d_res_r != nullptr)
        {
            ctx.real_mat_complex_gemm_gpu(HIPBLAS_OP_N, ndof, nbatch, nretained, 1.0,
                                          ctx.d_res_r, ndof, ctx.d_coeff, true, ctx.d_sources);
        }
        else if (ctx.d_res_c != nullptr)
        {
            const hipDoubleComplex one = make_hipDoubleComplex(1.0, 0.0);
            HIPBLAS_CHECK(zgemm_wrap(ctx.blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                     ndof, nbatch, nretained, &one, ctx.d_res_c, ndof,
                                     ctx.d_coeff, nretained, &one, ctx.d_sources, ndof));
        }
    }

    ctx.proj_adj_batch_gpu(ctx.d_sources, ctx.d_rhs, nbatch);
    if (initial_guess_flat != nullptr)
    {
        HIP_CHECK(hipMemcpyAsync(ctx.d_X, initial_guess_flat, batch_bytes, hipMemcpyHostToDevice, ctx.stream));
    }

    std::vector<int> col_iters;
    std::vector<double> col_res;
    std::vector<uint8_t> col_conv;
    if (use_cocg)
    {
        ctx.solve_cocg_device_resident(
            hamiltonian, k, prepared, omega, epsilon_occupied, nbatch,
            initial_guess_flat != nullptr, tol, max_it, options,
            sources_flat, v_override_flat, workspace,
            col_iters, col_res, col_conv);
    }
    else
    {
        ctx.solve_gmres_device_resident(
            hamiltonian, k, prepared, omega, epsilon_occupied, nbatch,
            initial_guess_flat != nullptr, tol, max_it, options,
            sources_flat, v_override_flat, workspace,
            col_iters, col_res, col_conv);
    }

    HIP_CHECK(hipMemcpyAsync(out_result.external_flat.data(), ctx.d_work1, batch_bytes,
                             hipMemcpyDeviceToHost, ctx.stream));

    if (nretained > 0)
    {
        if (ctx.real_block && ctx.d_res_r != nullptr)
        {
            ctx.real_mat_complex_gemm_gpu(HIPBLAS_OP_T, nretained, nbatch, ndof, 1.0,
                                          ctx.d_res_r, ndof, ctx.d_X, false, ctx.d_coeff);
        }
        else if (ctx.d_res_c != nullptr)
        {
            const hipDoubleComplex one = make_hipDoubleComplex(1.0, 0.0);
            const hipDoubleComplex zero = make_hipDoubleComplex(0.0, 0.0);
            HIPBLAS_CHECK(zgemm_wrap(ctx.blas, HIPBLAS_OP_C, HIPBLAS_OP_N,
                                     nretained, nbatch, ndof, &one, ctx.d_res_c, ndof,
                                     ctx.d_X, ndof, &zero, ctx.d_coeff, nretained));
        }
        std::vector<Complex> h_vmat(static_cast<std::size_t>(nretained) * nbatch);
        std::vector<Complex> h_rc(static_cast<std::size_t>(nretained) * nbatch);
        HIP_CHECK(hipMemcpyAsync(h_vmat.data(), ctx.d_vmat, h_vmat.size() * sizeof(Complex),
                                 hipMemcpyDeviceToHost, ctx.stream));
        HIP_CHECK(hipMemcpyAsync(h_rc.data(), ctx.d_coeff, h_rc.size() * sizeof(Complex),
                                 hipMemcpyDeviceToHost, ctx.stream));
        HIP_CHECK(hipStreamSynchronize(ctx.stream));
        for (int j = 0; j < nbatch; ++j)
        {
            for (int a = 0; a < nretained; ++a)
            {
                const std::size_t idx = static_cast<std::size_t>(j) * nretained + a;
                out_result.coefficients_flat[idx] = inv_lambda[static_cast<std::size_t>(a)] * (-h_vmat[idx] + h_rc[idx]);
            }
        }
        HIP_CHECK(hipMemcpyAsync(ctx.d_coeff, out_result.coefficients_flat.data(),
                                 out_result.coefficients_flat.size() * sizeof(Complex),
                                 hipMemcpyHostToDevice, ctx.stream));
        if (ctx.real_block)
        {
            const double* d_ret_r = ctx.d_block_r + static_cast<std::size_t>(ctx.occupied_count) * ndof;
            ctx.real_mat_complex_gemm_gpu(HIPBLAS_OP_N, ndof, nbatch, nretained, 1.0,
                                          d_ret_r, ndof, ctx.d_coeff, true, ctx.d_work1);
        }
        else
        {
            const hipDoubleComplex one = make_hipDoubleComplex(1.0, 0.0);
            const hipDoubleComplex* d_ret_c = ctx.d_block_c + static_cast<std::size_t>(ctx.occupied_count) * ndof;
            HIPBLAS_CHECK(zgemm_wrap(ctx.blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                     ndof, nbatch, nretained, &one, d_ret_c, ndof,
                                     ctx.d_coeff, nretained, &one, ctx.d_work1, ndof));
        }
        HIP_CHECK(hipMemcpyAsync(out_result.solution_flat.data(), ctx.d_work1, batch_bytes,
                                 hipMemcpyDeviceToHost, ctx.stream));
        HIP_CHECK(hipStreamSynchronize(ctx.stream));
    }
    else
    {
        HIP_CHECK(hipStreamSynchronize(ctx.stream));
        std::memcpy(out_result.solution_flat.data(), out_result.external_flat.data(), batch_bytes);
    }

    for (int j = 0; j < nbatch; ++j)
    {
        if (!col_conv[static_cast<std::size_t>(j)] || col_res[static_cast<std::size_t>(j)] > tol * 10.0)
        {
            out_result.all_converged = false;
        }
        if (workspace != nullptr)
        {
            workspace->n_solves += 1;
            workspace->total_iters += col_iters[static_cast<std::size_t>(j)];
        }
        out_result.max_iterations = std::max(out_result.max_iterations, col_iters[static_cast<std::size_t>(j)]);
        out_result.max_relative_residual = std::max(out_result.max_relative_residual, col_res[static_cast<std::size_t>(j)]);
    }
    return true;
}

// Phase 4b: Complex-native GPU-resident zero-copy band pipeline (nretained == 0, Gamma COCG)
bool assemble_sternheimer_fe_chi0_band_hip(
    const SternheimerFEHamiltonian& hamiltonian,
    const double k[3],
    const SternheimerFEDeltaPrepared& prepared,
    const std::vector<double>& frequencies,
    const std::vector<int>& freq_order,
    double eps_n,
    double occ,
    int nchannel,
    int channel_begin,
    int channel_end,
    const std::complex<double>* b_flat,
    const SternheimerFESolveOptions& options,
    SternheimerFEBatchWorkspace* workspace,
    std::vector<std::vector<std::complex<double>>>& partials,
    bool& all_converged,
    int& max_iterations,
    double& max_relative_residual,
    double& t_contract_accum,
    const std::vector<double>* quad_weights_ptr,
    const std::vector<std::vector<std::complex<double>>>* vtilde_quad_ptr,
    const std::vector<std::complex<double>>* src_u_quad_n_ptr,
    double* t_src_accum)
{
    if (!sternheimer_fe_hip_enabled()) { return false; }
    if (!hamiltonian.matrix_free_ready()) { return false; }
    if (!prepared.retained_energies.empty()) { return false; }
    const int p = hamiltonian.poly_p();
    const int qn = hamiltonian.quad_n();
    if (!((p == 5 && qn == 5) || (p == 4 && qn == 4) || (p == 3 && qn == 3))) { return false; }

    const char* precond_env = std::getenv("ABACUS_STERNHEIMER_FE_PRECOND");
    const bool force_jacobi = (precond_env != nullptr && std::strcmp(precond_env, "jacobi") == 0);
    const bool enable_pmg = (precond_env != nullptr && std::strcmp(precond_env, "pmg") == 0);
    const bool use_fdm = options.jacobi_preconditioner && !force_jacobi && !enable_pmg && prepared.fdm.ready;
    if (!use_fdm) { return false; }

    const double k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
    const bool is_gamma = (k2 < 1e-24);
    const char* solver_env = std::getenv("ABACUS_STERNHEIMER_FE_SOLVER");
    const bool force_gmres = (solver_env != nullptr && std::strcmp(solver_env, "gmres") == 0);
    const bool use_cocg = is_gamma && prepared.real_block && !prepared.block_real_flat.empty() && !force_gmres;

    const int ndof = hamiltonian.ndof();
    const int nfreq = static_cast<int>(frequencies.size());
    const int total_ch = std::max(0, channel_end - channel_begin);
    if (nchannel <= 0 || total_ch <= 0 || ndof <= 0 || nfreq <= 0) { return true; }

    const bool use_gpu_quad = (b_flat == nullptr && quad_weights_ptr != nullptr
                               && vtilde_quad_ptr != nullptr && src_u_quad_n_ptr != nullptr);
    if (!use_gpu_quad && b_flat == nullptr) { return false; }

    const std::size_t b_elems = static_cast<std::size_t>(ndof) * static_cast<std::size_t>(nchannel);
    const std::size_t b_complex_bytes = b_elems * sizeof(hipDoubleComplex);
    if (b_complex_bytes > 5500ULL * 1024ULL * 1024ULL) { return false; }

    const std::size_t nquad_total = static_cast<std::size_t>(hamiltonian.num_elements())
                                    * static_cast<std::size_t>(qn * qn * qn);
    const bool log_prof = (std::getenv("ABACUS_STERNHEIMER_FE_PROFILE") != nullptr);
    if (use_gpu_quad)
    {
        if (quad_weights_ptr->size() != nquad_total || src_u_quad_n_ptr->size() != nquad_total
            || static_cast<int>(vtilde_quad_ptr->size()) != nchannel)
        {
            if (log_prof) { std::fprintf(stderr, "[FE-HIP-QUAD-SKIP] size mismatch: qw=%zu sq=%zu vq=%zu nquad=%zu nch=%d\n", quad_weights_ptr->size(), src_u_quad_n_ptr->size(), vtilde_quad_ptr->size(), nquad_total, nchannel); std::fflush(stderr); }
            return false;
        }
    }

    std::lock_guard<std::mutex> lock(g_hip_mutex);
    if (!g_hip_ctx) { g_hip_ctx.reset(new HipContext()); }
    HipContext& ctx = *g_hip_ctx;
    ctx.ensure_static(hamiltonian, prepared, k);
    if (use_gpu_quad && ctx.num_colors <= 0) { return false; }

    const int gpu_bs = sternheimer_fe_hip_batch_size();
    const int nbatches_n = std::max(1, (total_ch + gpu_bs - 1) / std::max(1, gpu_bs));
    int max_cur_b = 0;
    for (int ib = 0; ib < nbatches_n; ++ib)
    {
        const int rb = (ib * total_ch) / nbatches_n;
        const int re = ((ib + 1) * total_ch) / nbatches_n;
        max_cur_b = std::max(max_cur_b, re - rb);
    }
    ctx.ensure_batch(max_cur_b);

    // Ensure GPU-resident complex B (4.04 GB for slab, 0.34 GB for h2o) and GPU partials (29 MB for slab)
    if (b_complex_bytes > ctx.cap_band_b_bytes)
    {
        if (ctx.d_band_b != nullptr) { hipFree(ctx.d_band_b); ctx.d_band_b = nullptr; }
        HIP_CHECK(hipMalloc(&ctx.d_band_b, b_complex_bytes));
        ctx.cap_band_b_bytes = b_complex_bytes;
    }
    const std::size_t p_elems_per_freq = static_cast<std::size_t>(nchannel) * static_cast<std::size_t>(total_ch);
    const std::size_t need_p_bytes = static_cast<std::size_t>(nfreq) * p_elems_per_freq * sizeof(hipDoubleComplex);
    if (need_p_bytes > ctx.cap_band_p_bytes)
    {
        if (ctx.d_band_partials != nullptr) { hipFree(ctx.d_band_partials); ctx.d_band_partials = nullptr; }
        HIP_CHECK(hipMalloc(&ctx.d_band_partials, need_p_bytes));
        ctx.cap_band_p_bytes = need_p_bytes;
    }

    const auto t_up0 = std::chrono::steady_clock::now();
    if (use_gpu_quad)
    {
        const std::size_t col_quad_bytes = nquad_total * sizeof(hipDoubleComplex);
        const std::size_t full_vtilde_bytes = static_cast<std::size_t>(nchannel) * col_quad_bytes;
        const double fp0 = (*vtilde_quad_ptr)[0][0].real();
        const double fp1 = (*vtilde_quad_ptr)[static_cast<std::size_t>(nchannel / 2)][nquad_total / 2].real();
        const double fp2 = (*vtilde_quad_ptr)[static_cast<std::size_t>(nchannel - 1)][nquad_total - 1].real();
        const bool full_cached = (ctx.d_vtilde_quad != nullptr && ctx.vtilde_cached_cols == nchannel
                                  && ctx.vtilde_key == static_cast<const void*>(vtilde_quad_ptr)
                                  && ctx.vtilde_nch == nchannel && ctx.vtilde_nquad == nquad_total
                                  && ctx.vtilde_fp[0] == fp0 && ctx.vtilde_fp[1] == fp1 && ctx.vtilde_fp[2] == fp2);
        bool cache_all = full_cached;
        int m_tile = nchannel;
        if (!full_cached)
        {
            std::size_t free_mem = 0, total_mem = 0;
            HIP_CHECK(hipMemGetInfo(&free_mem, &total_mem));
            const std::size_t avail = free_mem + ctx.cap_vtilde_bytes;
            const std::size_t guard = 1800ULL * 1024ULL * 1024ULL;
            if (full_vtilde_bytes + guard <= avail)
            {
                cache_all = true;
                m_tile = nchannel;
                if (full_vtilde_bytes > ctx.cap_vtilde_bytes)
                {
                    if (ctx.d_vtilde_quad != nullptr) { hipFree(ctx.d_vtilde_quad); ctx.d_vtilde_quad = nullptr; }
                    HIP_CHECK(hipMalloc(&ctx.d_vtilde_quad, full_vtilde_bytes));
                    ctx.cap_vtilde_bytes = full_vtilde_bytes;
                }
                for (int alpha = 0; alpha < nchannel; ++alpha)
                {
                    const auto& vq = (*vtilde_quad_ptr)[static_cast<std::size_t>(alpha)];
                    if (vq.size() != nquad_total) { return false; }
                    HIP_CHECK(hipMemcpy(ctx.d_vtilde_quad + static_cast<std::size_t>(alpha) * nquad_total,
                                        vq.data(), col_quad_bytes, hipMemcpyHostToDevice));
                }
                ctx.vtilde_key = static_cast<const void*>(vtilde_quad_ptr);
                ctx.vtilde_nch = nchannel;
                ctx.vtilde_cached_cols = nchannel;
                ctx.vtilde_nquad = nquad_total;
                ctx.vtilde_fp[0] = fp0; ctx.vtilde_fp[1] = fp1; ctx.vtilde_fp[2] = fp2;
                if (log_prof)
                {
                    std::fprintf(stderr, "[FE-HIP] Cached complex vtilde_quad on DCU: %d x %zu (%.2f GB)\n",
                                 nchannel, nquad_total, static_cast<double>(full_vtilde_bytes) / (1024.0 * 1024.0 * 1024.0));
                    std::fflush(stderr);
                }
            }
            else
            {
                // Tiled GPU projection: stream 256-channel tiles (~1.84 GB) to keep HBM well under 16 GB
                m_tile = std::min(nchannel, 256);
                const std::size_t tile_bytes = static_cast<std::size_t>(m_tile) * col_quad_bytes;
                if (tile_bytes > ctx.cap_vtilde_bytes)
                {
                    if (ctx.d_vtilde_quad != nullptr) { hipFree(ctx.d_vtilde_quad); ctx.d_vtilde_quad = nullptr; }
                    HIP_CHECK(hipMalloc(&ctx.d_vtilde_quad, tile_bytes));
                    ctx.cap_vtilde_bytes = tile_bytes;
                }
                ctx.vtilde_cached_cols = 0;
                if (log_prof && ctx.vtilde_key != static_cast<const void*>(vtilde_quad_ptr))
                {
                    std::fprintf(stderr, "[FE-HIP] Tiled complex vtilde_quad GPU projection: %d x %zu (tile=%d, %.2f GB buf)\n",
                                 nchannel, nquad_total, m_tile, static_cast<double>(tile_bytes) / (1024.0 * 1024.0 * 1024.0));
                    std::fflush(stderr);
                    ctx.vtilde_key = static_cast<const void*>(vtilde_quad_ptr);
                }
            }
        }

        const std::size_t w_sq_bytes = nquad_total * sizeof(hipDoubleComplex);
        if (w_sq_bytes > ctx.cap_w_sq_bytes)
        {
            if (ctx.d_w_sq != nullptr) { hipFree(ctx.d_w_sq); ctx.d_w_sq = nullptr; }
            HIP_CHECK(hipMalloc(&ctx.d_w_sq, w_sq_bytes));
            ctx.cap_w_sq_bytes = w_sq_bytes;
        }
        std::vector<hipDoubleComplex> h_w_sq(nquad_total);
        const double* qw = quad_weights_ptr->data();
        const std::complex<double>* sq = src_u_quad_n_ptr->data();
        for (std::size_t q = 0; q < nquad_total; ++q)
        {
            const double mw = -qw[q];
            h_w_sq[q] = make_hipDoubleComplex(mw * sq[q].real(), mw * sq[q].imag());
        }
        HIP_CHECK(hipMemcpyAsync(ctx.d_w_sq, h_w_sq.data(), w_sq_bytes, hipMemcpyHostToDevice, ctx.stream));
        HIP_CHECK(hipMemsetAsync(ctx.d_band_b, 0, b_complex_bytes, ctx.stream));

        auto launch_proj_tile = [&](int m0, int cm, const hipDoubleComplex* d_vq_ptr) {
            hipDoubleComplex* d_out_ptr = ctx.d_band_b + static_cast<std::size_t>(m0) * static_cast<std::size_t>(ndof);
            for (int c = 0; c < ctx.num_colors; ++c)
            {
                const int off = ctx.color_offsets[static_cast<std::size_t>(c)];
                const int cnt = ctx.color_offsets[static_cast<std::size_t>(c + 1)] - off;
                if (cnt <= 0) { continue; }
                dim3 grid(cnt, cm);
                if (p == 5 && qn == 5)
                {
                    hipLaunchKernelGGL((fe_project_quad_to_dof_complex_kernel<5, 5>), grid, dim3(128), 0, ctx.stream,
                                       cnt, off, ctx.d_color_elem_ids, ndof, static_cast<int>(nquad_total), cm,
                                       ctx.d_b1d, ctx.d_elem_dofs, ctx.d_w_sq, d_vq_ptr, d_out_ptr);
                }
                else if (p == 4 && qn == 4)
                {
                    hipLaunchKernelGGL((fe_project_quad_to_dof_complex_kernel<4, 4>), grid, dim3(64), 0, ctx.stream,
                                       cnt, off, ctx.d_color_elem_ids, ndof, static_cast<int>(nquad_total), cm,
                                       ctx.d_b1d, ctx.d_elem_dofs, ctx.d_w_sq, d_vq_ptr, d_out_ptr);
                }
                else if (p == 3 && qn == 3)
                {
                    hipLaunchKernelGGL((fe_project_quad_to_dof_complex_kernel<3, 3>), grid, dim3(64), 0, ctx.stream,
                                       cnt, off, ctx.d_color_elem_ids, ndof, static_cast<int>(nquad_total), cm,
                                       ctx.d_b1d, ctx.d_elem_dofs, ctx.d_w_sq, d_vq_ptr, d_out_ptr);
                }
            }
        };

        if (cache_all)
        {
            launch_proj_tile(0, nchannel, ctx.d_vtilde_quad);
        }
        else
        {
            for (int m0 = 0; m0 < nchannel; m0 += m_tile)
            {
                const int cm = std::min(m_tile, nchannel - m0);
                for (int c = 0; c < cm; ++c)
                {
                    const auto& vq = (*vtilde_quad_ptr)[static_cast<std::size_t>(m0 + c)];
                    if (vq.size() != nquad_total) { return false; }
                    HIP_CHECK(hipMemcpyAsync(ctx.d_vtilde_quad + static_cast<std::size_t>(c) * nquad_total,
                                             vq.data(), col_quad_bytes, hipMemcpyHostToDevice, ctx.stream));
                }
                launch_proj_tile(m0, cm, ctx.d_vtilde_quad);
            }
        }
        HIP_CHECK(hipStreamSynchronize(ctx.stream));
        if (t_src_accum != nullptr)
        {
            *t_src_accum += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_up0).count();
        }
    }
    else
    {
        HIP_CHECK(hipMemcpyAsync(ctx.d_band_b, b_flat, b_complex_bytes, hipMemcpyHostToDevice, ctx.stream));
    }
    HIP_CHECK(hipMemsetAsync(ctx.d_band_partials, 0, need_p_bytes, ctx.stream));

    double tol = options.tolerance;
    if (const char* tol_env = std::getenv("ABACUS_STERNHEIMER_FE_TOL"))
    {
        const double parsed = std::atof(tol_env);
        if (parsed > 0.0) { tol = parsed; }
    }
    const int max_it = options.max_iterations;
    const hipDoubleComplex minus_occ_c = make_hipDoubleComplex(-occ, 0.0);
    const hipDoubleComplex zero_c = make_hipDoubleComplex(0.0, 0.0);

    std::vector<int> col_iters;
    std::vector<double> col_res;
    std::vector<uint8_t> col_conv;

    for (int ib = 0; ib < nbatches_n; ++ib)
    {
        const int rel_begin = (ib * total_ch) / nbatches_n;
        const int rel_end = ((ib + 1) * total_ch) / nbatches_n;
        const int cur_b = rel_end - rel_begin;
        const std::size_t kn = static_cast<std::size_t>(ndof) * static_cast<std::size_t>(cur_b);

        // Direct pointer into GPU-resident complex d_band_b (ZERO PCIe H2D, ZERO copy!)
        const hipDoubleComplex* d_src_ptr
            = ctx.d_band_b + static_cast<std::size_t>(channel_begin + rel_begin) * static_cast<std::size_t>(ndof);
        // Compute rhs = P^H * sources ONCE for all frequencies (sources & P^H are freq-independent!)
        ctx.proj_adj_batch_gpu(d_src_ptr, ctx.d_rhs, cur_b);

        const std::complex<double>* src_host_fallback
            = (b_flat != nullptr)
                  ? (b_flat + static_cast<std::size_t>(channel_begin + rel_begin) * static_cast<std::size_t>(ndof))
                  : nullptr;

        for (int fi = 0; fi < nfreq; ++fi)
        {
            const int ifreq = freq_order[static_cast<std::size_t>(fi)];
            const double omega = frequencies[static_cast<std::size_t>(ifreq)];

            if (use_cocg)
            {
                ctx.solve_cocg_device_resident(
                    hamiltonian, k, prepared, omega, eps_n, cur_b,
                    (fi > 0), tol, max_it, options,
                    src_host_fallback, nullptr, workspace,
                    col_iters, col_res, col_conv);
            }
            else
            {
                ctx.solve_gmres_device_resident(
                    hamiltonian, k, prepared, omega, eps_n, cur_b,
                    (fi > 0), tol, max_it, options,
                    src_host_fallback, nullptr, workspace,
                    col_iters, col_res, col_conv);
            }

            for (int j = 0; j < cur_b; ++j)
            {
                if (!col_conv[static_cast<std::size_t>(j)] || col_res[static_cast<std::size_t>(j)] > tol * 10.0)
                {
                    all_converged = false;
                }
                if (workspace != nullptr)
                {
                    workspace->n_solves += 1;
                    workspace->total_iters += col_iters[static_cast<std::size_t>(j)];
                }
                max_iterations = std::max(max_iterations, col_iters[static_cast<std::size_t>(j)]);
                max_relative_residual = std::max(max_relative_residual, col_res[static_cast<std::size_t>(j)]);
            }

            // Direct GPU-resident ZGEMM contraction into d_band_partials (ZERO host copies, ZERO intermediate buffers!)
            const auto t_c0 = std::chrono::steady_clock::now();
            hipDoubleComplex* d_p_dst
                = ctx.d_band_partials
                  + static_cast<std::size_t>(ifreq) * p_elems_per_freq
                  + static_cast<std::size_t>(rel_begin) * static_cast<std::size_t>(nchannel);
            HIPBLAS_CHECK(zgemm_wrap(ctx.blas, HIPBLAS_OP_C, HIPBLAS_OP_N,
                                     nchannel, cur_b, ndof,
                                     &minus_occ_c, ctx.d_band_b, ndof,
                                     ctx.d_work1, ndof,
                                     &zero_c, d_p_dst, nchannel));

            // Keep external solution in d_X ON GPU as warm start for next frequency (ZERO PCIe!)
            if (fi + 1 < nfreq)
            {
                HIP_CHECK(hipMemcpyAsync(ctx.d_X, ctx.d_work1, kn * sizeof(hipDoubleComplex),
                                         hipMemcpyDeviceToDevice, ctx.stream));
            }
            t_contract_accum += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_c0).count();
        }
    }

    // Download tiny GPU partials (29 MB total on slab) ONCE per band and add to host partials
    const auto t_dl0 = std::chrono::steady_clock::now();
    std::vector<Complex> h_p(static_cast<std::size_t>(nfreq) * p_elems_per_freq);
    HIP_CHECK(hipMemcpyAsync(h_p.data(), ctx.d_band_partials, need_p_bytes, hipMemcpyDeviceToHost, ctx.stream));
    HIP_CHECK(hipStreamSynchronize(ctx.stream));
    for (int ifreq = 0; ifreq < nfreq; ++ifreq)
    {
        Complex* dst = partials[static_cast<std::size_t>(ifreq)].data()
                       + static_cast<std::size_t>(channel_begin) * static_cast<std::size_t>(nchannel);
        const Complex* src = h_p.data() + static_cast<std::size_t>(ifreq) * p_elems_per_freq;
        for (std::size_t i = 0; i < p_elems_per_freq; ++i) { dst[i] += src[i]; }
    }
    t_contract_accum += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dl0).count();
    (void)t_up0;
    return true;
}

bool contract_sternheimer_fe_chi0_hip(
    int nchannel,
    int total_ch,
    int ndof,
    int nfreq,
    double occ,
    const std::complex<double>* b_flat,
    const std::vector<std::vector<std::complex<double>>>& x_all,
    int channel_begin,
    std::vector<std::vector<std::complex<double>>>& partials)
{
    if (!sternheimer_fe_hip_enabled()) { return false; }
    if (nchannel <= 0 || total_ch <= 0 || ndof <= 0 || nfreq <= 0) { return true; }

    std::lock_guard<std::mutex> lock(g_hip_mutex);
    if (!g_hip_ctx) { g_hip_ctx.reset(new HipContext()); }
    HipContext& ctx = *g_hip_ctx;
    ctx.init_device();

    bool b_is_real = true;
    const std::size_t b_elems = static_cast<std::size_t>(ndof) * static_cast<std::size_t>(nchannel);
    for (std::size_t i = 0; i < b_elems; i += 97)
    {
        if (std::abs(b_flat[i].imag()) > 1e-13)
        {
            b_is_real = false;
            break;
        }
    }

    const std::size_t max_b_bytes = 3ULL * 1024ULL * 1024ULL * 1024ULL;
    const std::size_t elem_b_bytes = b_is_real ? sizeof(double) : sizeof(hipDoubleComplex);
    const int max_m_fit = std::max(1, static_cast<int>(max_b_bytes / (static_cast<std::size_t>(ndof) * elem_b_bytes)));
    const int m_tile = std::min(nchannel, max_m_fit);
    const int n_tile = std::min(total_ch, 256);

    const std::size_t need_cb = static_cast<std::size_t>(ndof) * static_cast<std::size_t>(m_tile) * elem_b_bytes;
    const std::size_t need_cx = static_cast<std::size_t>(ndof) * static_cast<std::size_t>(n_tile) * sizeof(hipDoubleComplex);
    const std::size_t need_cc = static_cast<std::size_t>(m_tile) * static_cast<std::size_t>(n_tile) * sizeof(hipDoubleComplex);

    if (need_cb > ctx.cap_cb_bytes)
    {
        if (ctx.d_cb != nullptr) { hipFree(ctx.d_cb); ctx.d_cb = nullptr; }
        HIP_CHECK(hipMalloc(&ctx.d_cb, need_cb));
        ctx.cap_cb_bytes = need_cb;
    }
    if (need_cx > ctx.cap_cx_bytes)
    {
        if (ctx.d_cx != nullptr) { hipFree(ctx.d_cx); ctx.d_cx = nullptr; }
        if (ctx.d_cx_ri != nullptr) { hipFree(ctx.d_cx_ri); ctx.d_cx_ri = nullptr; }
        HIP_CHECK(hipMalloc(&ctx.d_cx, need_cx));
        HIP_CHECK(hipMalloc(&ctx.d_cx_ri, need_cx));
        ctx.cap_cx_bytes = need_cx;
    }
    if (need_cc > ctx.cap_cc_bytes)
    {
        if (ctx.d_cc != nullptr) { hipFree(ctx.d_cc); ctx.d_cc = nullptr; }
        if (ctx.h_cc_pin != nullptr) { hipHostFree(ctx.h_cc_pin); ctx.h_cc_pin = nullptr; }
        HIP_CHECK(hipMalloc(&ctx.d_cc, need_cc));
        HIP_CHECK(hipHostMalloc(&ctx.h_cc_pin, need_cc, hipHostMallocDefault));
        ctx.cap_cc_bytes = need_cc;
    }

    if (b_is_real)
    {
        const double minus_occ_d = -occ;
        const double zero_d = 0.0;
        double* d_b_real = static_cast<double*>(ctx.d_cb);
        double* d_c_ri = static_cast<double*>(ctx.d_cc);
        const int blk = 256;
        for (int m0 = 0; m0 < nchannel; m0 += m_tile)
        {
            const int cm = std::min(m_tile, nchannel - m0);
            // Stream complex B in n_tile chunks through d_cx and extract .real() ON GPU (no CPU WC writes!)
            for (int c0 = 0; c0 < cm; c0 += n_tile)
            {
                const int cc = std::min(n_tile, cm - c0);
                const std::size_t n_sub = static_cast<std::size_t>(ndof) * static_cast<std::size_t>(cc);
                HIP_CHECK(hipMemcpyAsync(ctx.d_cx,
                                         b_flat + static_cast<std::size_t>(m0 + c0) * static_cast<std::size_t>(ndof),
                                         n_sub * sizeof(hipDoubleComplex),
                                         hipMemcpyHostToDevice, ctx.stream));
                hipLaunchKernelGGL(extract_real_kernel,
                                   dim3((n_sub + blk - 1) / blk), dim3(blk), 0, ctx.stream,
                                   n_sub, ctx.d_cx,
                                   d_b_real + static_cast<std::size_t>(c0) * static_cast<std::size_t>(ndof));
            }
            for (int ifreq = 0; ifreq < nfreq; ++ifreq)
            {
                const std::complex<double>* x_ptr = x_all[static_cast<std::size_t>(ifreq)].data();
                std::complex<double>* p_tile
                    = partials[static_cast<std::size_t>(ifreq)].data()
                      + static_cast<std::size_t>(channel_begin) * static_cast<std::size_t>(nchannel);
                for (int n0 = 0; n0 < total_ch; n0 += n_tile)
                {
                    const int cn = std::min(n_tile, total_ch - n0);
                    const std::size_t kn = static_cast<std::size_t>(ndof) * static_cast<std::size_t>(cn);
                    HIP_CHECK(hipMemcpyAsync(ctx.d_cx,
                                             x_ptr + static_cast<std::size_t>(n0) * static_cast<std::size_t>(ndof),
                                             kn * sizeof(hipDoubleComplex),
                                             hipMemcpyHostToDevice, ctx.stream));
                    hipLaunchKernelGGL(complex_to_split_real_kernel,
                                       dim3((kn + blk - 1) / blk), dim3(blk), 0, ctx.stream,
                                       kn, ctx.d_cx, ctx.d_cx_ri, ctx.d_cx_ri + kn);
                    HIPBLAS_CHECK(hipblasDgemm(ctx.blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                               cm, 2 * cn, ndof,
                                               &minus_occ_d, d_b_real, ndof,
                                               ctx.d_cx_ri, ndof,
                                               &zero_d, d_c_ri, cm));
                    const std::size_t cmcn = static_cast<std::size_t>(cm) * static_cast<std::size_t>(cn);
                    HIP_CHECK(hipMemcpyAsync(ctx.h_cc_pin, d_c_ri, 2 * cmcn * sizeof(double),
                                             hipMemcpyDeviceToHost, ctx.stream));
                    HIP_CHECK(hipStreamSynchronize(ctx.stream));
                    const double* hc_re = static_cast<const double*>(ctx.h_cc_pin);
                    const double* hc_im = hc_re + cmcn;
                    for (int c = 0; c < cn; ++c)
                    {
                        std::complex<double>* dst = p_tile + static_cast<std::size_t>(n0 + c) * static_cast<std::size_t>(nchannel) + m0;
                        const double* sr = hc_re + static_cast<std::size_t>(c) * static_cast<std::size_t>(cm);
                        const double* si = hc_im + static_cast<std::size_t>(c) * static_cast<std::size_t>(cm);
                        for (int r = 0; r < cm; ++r) { dst[r] += Complex(sr[r], si[r]); }
                    }
                }
            }
        }
        return true;
    }

    const hipDoubleComplex minus_occ = make_hipDoubleComplex(-occ, 0.0);
    const hipDoubleComplex zero = make_hipDoubleComplex(0.0, 0.0);
    hipDoubleComplex* d_b = static_cast<hipDoubleComplex*>(ctx.d_cb);
    hipDoubleComplex* d_c = static_cast<hipDoubleComplex*>(ctx.d_cc);
    std::complex<double>* h_c = static_cast<std::complex<double>*>(ctx.h_cc_pin);
    for (int m0 = 0; m0 < nchannel; m0 += m_tile)
    {
        const int cm = std::min(m_tile, nchannel - m0);
        HIP_CHECK(hipMemcpyAsync(d_b,
                                 b_flat + static_cast<std::size_t>(m0) * static_cast<std::size_t>(ndof),
                                 static_cast<std::size_t>(ndof) * static_cast<std::size_t>(cm) * sizeof(hipDoubleComplex),
                                 hipMemcpyHostToDevice, ctx.stream));
        for (int ifreq = 0; ifreq < nfreq; ++ifreq)
        {
            const std::complex<double>* x_ptr = x_all[static_cast<std::size_t>(ifreq)].data();
            std::complex<double>* p_tile
                = partials[static_cast<std::size_t>(ifreq)].data()
                  + static_cast<std::size_t>(channel_begin) * static_cast<std::size_t>(nchannel);
            for (int n0 = 0; n0 < total_ch; n0 += n_tile)
            {
                const int cn = std::min(n_tile, total_ch - n0);
                HIP_CHECK(hipMemcpyAsync(ctx.d_cx,
                                         x_ptr + static_cast<std::size_t>(n0) * static_cast<std::size_t>(ndof),
                                         static_cast<std::size_t>(ndof) * static_cast<std::size_t>(cn) * sizeof(hipDoubleComplex),
                                         hipMemcpyHostToDevice, ctx.stream));
                HIPBLAS_CHECK(zgemm_wrap(ctx.blas, HIPBLAS_OP_C, HIPBLAS_OP_N,
                                         cm, cn, ndof,
                                         &minus_occ, d_b, ndof, ctx.d_cx, ndof,
                                         &zero, d_c, cm));
                HIP_CHECK(hipMemcpyAsync(h_c, d_c,
                                         static_cast<std::size_t>(cm) * static_cast<std::size_t>(cn) * sizeof(hipDoubleComplex),
                                         hipMemcpyDeviceToHost, ctx.stream));
                HIP_CHECK(hipStreamSynchronize(ctx.stream));
                for (int c = 0; c < cn; ++c)
                {
                    std::complex<double>* dst = p_tile + static_cast<std::size_t>(n0 + c) * static_cast<std::size_t>(nchannel) + m0;
                    const std::complex<double>* src = h_c + static_cast<std::size_t>(c) * static_cast<std::size_t>(cm);
                    for (int r = 0; r < cm; ++r) { dst[r] += src[r]; }
                }
            }
        }
    }
    return true;
}


namespace
{

__global__ void k_fegw_build_M(
    int nquad, int ntb, int n2,
    const hipDoubleComplex* __restrict__ phase_G,
    const hipDoubleComplex* __restrict__ uk,
    const hipDoubleComplex* __restrict__ rhs,
    hipDoubleComplex* __restrict__ dst)
{
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(nquad) * ntb * n2;
    if (idx >= total) { return; }
    const int q = static_cast<int>(idx % static_cast<std::size_t>(nquad));
    const std::size_t col = idx / static_cast<std::size_t>(nquad);
    const int ib = static_cast<int>(col / static_cast<std::size_t>(n2));
    const int j = static_cast<int>(col % static_cast<std::size_t>(n2));
    const hipDoubleComplex pg = phase_G[q];
    const hipDoubleComplex u = uk[static_cast<std::size_t>(ib) * nquad + q];
    const hipDoubleComplex r = rhs[static_cast<std::size_t>(j) * nquad + q];
    const double tx = pg.x * u.x + pg.y * u.y;
    const double ty = pg.y * u.x - pg.x * u.y;
    dst[idx] = make_hipDoubleComplex(tx * r.x - ty * r.y, tx * r.y + ty * r.x);
}

__global__ void k_fegw_det_reduce(
    int nch, int nctrl, int ntb, int nfreq, int itk, int itau,
    double inv_nq, double mu_ha, double tau,
    const double* __restrict__ f_energies,
    const hipDoubleComplex* __restrict__ X,
    const hipDoubleComplex* __restrict__ KX,
    double* __restrict__ d_pos,
    double* __restrict__ d_neg)
{
    const int ib = blockIdx.x;
    if (ib >= ntb) { return; }
    __shared__ double sh_pos[256];
    __shared__ double sh_neg[256];
    double lp = 0.0, ln = 0.0;
    const std::size_t ntot = static_cast<std::size_t>(nctrl) * nch;
    const std::size_t base = static_cast<std::size_t>(ib) * ntot;
    for (std::size_t t = threadIdx.x; t < ntot; t += blockDim.x)
    {
        const int a = static_cast<int>(t / static_cast<std::size_t>(nch));
        const hipDoubleComplex xa = X[base + t];
        const hipDoubleComplex kxa = KX[base + t];
        const double w_re = xa.x * kxa.x + xa.y * kxa.y;
        const double de = f_energies[a] - mu_ha;
        if (de > 0.0) { lp += exp(-de * tau) * w_re; }
        else          { ln -= exp( de * tau) * w_re; }
    }
    sh_pos[threadIdx.x] = lp;
    sh_neg[threadIdx.x] = ln;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
        {
            sh_pos[threadIdx.x] += sh_pos[threadIdx.x + stride];
            sh_neg[threadIdx.x] += sh_neg[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        const std::size_t out_i = (static_cast<std::size_t>(itk) * ntb + ib) * nfreq + itau;
        d_pos[out_i] = inv_nq * sh_pos[0];
        d_neg[out_i] = inv_nq * sh_neg[0];
    }
}

__global__ void k_fegw_stoch_reduce(
    int nch, int ns, int ntb, int nfreq, int itk, int itau, int is_sin,
    double inv_nq, double inv_ns,
    const hipDoubleComplex* __restrict__ U,
    const hipDoubleComplex* __restrict__ KV,
    double* __restrict__ d_out)
{
    const int ib = blockIdx.x;
    if (ib >= ntb) { return; }
    __shared__ double sh[256];
    double loc = 0.0;
    const std::size_t ntot = static_cast<std::size_t>(ns) * nch;
    const std::size_t base = static_cast<std::size_t>(ib) * ntot;
    for (std::size_t t = threadIdx.x; t < ntot; t += blockDim.x)
    {
        const hipDoubleComplex u = U[base + t];
        const hipDoubleComplex kv = KV[base + t];
        if (is_sin == 0) { loc += u.x * kv.x + u.y * kv.y; }
        else             { loc += u.x * kv.y - u.y * kv.x; }
    }
    sh[threadIdx.x] = loc;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride) { sh[threadIdx.x] += sh[threadIdx.x + stride]; }
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        const std::size_t out_i = (static_cast<std::size_t>(itk) * ntb + ib) * nfreq + itau;
        d_out[out_i] = -inv_nq * inv_ns * sh[0];
    }
}

struct FeGwContractWorkspace
{
    hipDoubleComplex* d_WPhi = nullptr; std::size_t cap_WPhi = 0;
    hipDoubleComplex* d_KT   = nullptr; std::size_t cap_KT = 0;
    hipDoubleComplex* d_pg   = nullptr; std::size_t cap_pg = 0;
    hipDoubleComplex* d_uk   = nullptr; std::size_t cap_uk = 0;
    hipDoubleComplex* d_rhs  = nullptr; std::size_t cap_rhs = 0;
    double*           d_fe   = nullptr; std::size_t cap_fe = 0;
    hipDoubleComplex* d_M    = nullptr; std::size_t cap_M = 0;
    hipDoubleComplex* d_X    = nullptr; std::size_t cap_X = 0;
    hipDoubleComplex* d_KX   = nullptr; std::size_t cap_KX = 0;
    hipDoubleComplex* d_U    = nullptr; std::size_t cap_U = 0;
    double*           d_out  = nullptr; std::size_t cap_out = 0;

    template <typename T>
    static void ensure(T*& ptr, std::size_t& cap, std::size_t need)
    {
        if (need <= cap) { return; }
        if (ptr) { hipFree(ptr); ptr = nullptr; }
        HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&ptr), need * sizeof(T)));
        cap = need;
    }

    ~FeGwContractWorkspace()
    {
        if (d_WPhi) hipFree(d_WPhi);
        if (d_KT)   hipFree(d_KT);
        if (d_pg)   hipFree(d_pg);
        if (d_uk)   hipFree(d_uk);
        if (d_rhs)  hipFree(d_rhs);
        if (d_fe)   hipFree(d_fe);
        if (d_M)    hipFree(d_M);
        if (d_X)    hipFree(d_X);
        if (d_KX)   hipFree(d_KX);
        if (d_U)    hipFree(d_U);
        if (d_out)  hipFree(d_out);
    }
};

FeGwContractWorkspace& get_fegw_ws()
{
    static FeGwContractWorkspace ws;
    return ws;
}

} // anonymous namespace

bool contract_sternheimer_fe_gw_q_hip(
    int nquad,
    int nch,
    int nfreq,
    int ntb,
    int ns,
    int ntk,
    double inv_nq,
    double inv_ns,
    double mu_ha,
    const double* tau_ha,
    const std::complex<double>* WPhi_q,
    const std::vector<std::vector<std::complex<double>>>& K_T,
    const std::vector<const std::complex<double>*>& phase_G_list,
    const std::vector<const std::complex<double>*>& uk_list,
    const std::vector<int>& nctrl_list,
    const std::vector<const std::complex<double>*>& fa_list,
    const std::vector<const double*>& f_energies_list,
    const std::vector<const std::complex<double>*>& zs_list,
    const std::vector<std::vector<const std::complex<double>*>>& dy_cos_list,
    const std::vector<std::vector<const std::complex<double>*>>& dy_sin_list,
    double* sigc_det_pos,
    double* sigc_det_neg,
    double* sigc_comp_cos,
    double* sigc_comp_sin)
{
    if (!sternheimer_fe_hip_enabled()) { return false; }
    if (nquad <= 0 || nch <= 0 || nfreq <= 0 || ntb <= 0 || ntk <= 0) { return true; }

    std::lock_guard<std::mutex> lock(g_hip_mutex);
    if (!g_hip_ctx) { g_hip_ctx.reset(new HipContext()); }
    HipContext& ctx = *g_hip_ctx;
    ctx.init_device();

    FeGwContractWorkspace& ws = get_fegw_ws();
    int max_nctrl = ns;
    for (int itk = 0; itk < ntk; ++itk)
    {
        if (nctrl_list[itk] > max_nctrl) { max_nctrl = nctrl_list[itk]; }
    }
    const std::size_t max_cols = static_cast<std::size_t>(ntb) * max_nctrl;
    const std::size_t st_cols = static_cast<std::size_t>(ntb) * ns;
    const std::size_t out_n = static_cast<std::size_t>(ntk) * ntb * nfreq;

    FeGwContractWorkspace::ensure(ws.d_WPhi, ws.cap_WPhi, static_cast<std::size_t>(nquad) * nch);
    FeGwContractWorkspace::ensure(ws.d_KT,   ws.cap_KT,   static_cast<std::size_t>(nfreq) * nch * nch);
    FeGwContractWorkspace::ensure(ws.d_pg,   ws.cap_pg,   static_cast<std::size_t>(nquad));
    FeGwContractWorkspace::ensure(ws.d_uk,   ws.cap_uk,   static_cast<std::size_t>(ntb) * nquad);
    FeGwContractWorkspace::ensure(ws.d_rhs,  ws.cap_rhs,  static_cast<std::size_t>(max_nctrl) * nquad);
    FeGwContractWorkspace::ensure(ws.d_fe,   ws.cap_fe,   static_cast<std::size_t>(max_nctrl));
    FeGwContractWorkspace::ensure(ws.d_M,    ws.cap_M,    static_cast<std::size_t>(nquad) * max_cols);
    FeGwContractWorkspace::ensure(ws.d_X,    ws.cap_X,    static_cast<std::size_t>(nch) * max_cols);
    FeGwContractWorkspace::ensure(ws.d_KX,   ws.cap_KX,   static_cast<std::size_t>(nch) * max_cols);
    FeGwContractWorkspace::ensure(ws.d_U,    ws.cap_U,    static_cast<std::size_t>(nch) * st_cols);
    FeGwContractWorkspace::ensure(ws.d_out,  ws.cap_out,  4 * out_n);

    double* d_pos = ws.d_out;
    double* d_neg = ws.d_out + out_n;
    double* d_cos = ws.d_out + 2 * out_n;
    double* d_sin = ws.d_out + 3 * out_n;
    HIP_CHECK(hipMemsetAsync(ws.d_out, 0, 4 * out_n * sizeof(double), ctx.stream));

    HIP_CHECK(hipMemcpyAsync(ws.d_WPhi, WPhi_q,
                             static_cast<std::size_t>(nquad) * nch * sizeof(hipDoubleComplex),
                             hipMemcpyHostToDevice, ctx.stream));
    for (int itau = 0; itau < nfreq; ++itau)
    {
        HIP_CHECK(hipMemcpyAsync(ws.d_KT + static_cast<std::size_t>(itau) * nch * nch,
                                 K_T[static_cast<std::size_t>(itau)].data(),
                                 static_cast<std::size_t>(nch) * nch * sizeof(hipDoubleComplex),
                                 hipMemcpyHostToDevice, ctx.stream));
    }

    const hipDoubleComplex one = make_hipDoubleComplex(1.0, 0.0);
    const hipDoubleComplex zero = make_hipDoubleComplex(0.0, 0.0);

    for (int itk = 0; itk < ntk; ++itk)
    {
        HIP_CHECK(hipMemcpyAsync(ws.d_pg, phase_G_list[itk],
                                 static_cast<std::size_t>(nquad) * sizeof(hipDoubleComplex),
                                 hipMemcpyHostToDevice, ctx.stream));
        HIP_CHECK(hipMemcpyAsync(ws.d_uk, uk_list[itk],
                                 static_cast<std::size_t>(ntb) * nquad * sizeof(hipDoubleComplex),
                                 hipMemcpyHostToDevice, ctx.stream));

        // 1) Deterministic AO-control-space contraction
        const int nctrl = nctrl_list[itk];
        if (nctrl > 0)
        {
            const int tot_cols = ntb * nctrl;
            HIP_CHECK(hipMemcpyAsync(ws.d_rhs, fa_list[itk],
                                     static_cast<std::size_t>(nctrl) * nquad * sizeof(hipDoubleComplex),
                                     hipMemcpyHostToDevice, ctx.stream));
            HIP_CHECK(hipMemcpyAsync(ws.d_fe, f_energies_list[itk],
                                     static_cast<std::size_t>(nctrl) * sizeof(double),
                                     hipMemcpyHostToDevice, ctx.stream));
            const std::size_t tot_m = static_cast<std::size_t>(nquad) * tot_cols;
            const int grid_m = static_cast<int>((tot_m + 255) / 256);
            k_fegw_build_M<<<grid_m, 256, 0, ctx.stream>>>(
                nquad, ntb, nctrl, ws.d_pg, ws.d_uk, ws.d_rhs, ws.d_M);
            HIPBLAS_CHECK(zgemm_wrap(ctx.blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                     nch, tot_cols, nquad,
                                     &one, ws.d_WPhi, nquad, ws.d_M, nquad,
                                     &zero, ws.d_X, nch));
            for (int itau = 0; itau < nfreq; ++itau)
            {
                const hipDoubleComplex* d_kt = ws.d_KT + static_cast<std::size_t>(itau) * nch * nch;
                HIPBLAS_CHECK(zgemm_wrap(ctx.blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                         nch, tot_cols, nch,
                                         &one, d_kt, nch, ws.d_X, nch,
                                         &zero, ws.d_KX, nch));
                k_fegw_det_reduce<<<ntb, 256, 0, ctx.stream>>>(
                    nch, nctrl, ntb, nfreq, itk, itau,
                    inv_nq, mu_ha, tau_ha[itau],
                    ws.d_fe, ws.d_X, ws.d_KX, d_pos, d_neg);
            }
        }

        // 2) Stochastic FE-complement contraction
        if (ns > 0)
        {
            const int tot_cols = ntb * ns;
            const std::size_t tot_m = static_cast<std::size_t>(nquad) * tot_cols;
            const int grid_m = static_cast<int>((tot_m + 255) / 256);

            HIP_CHECK(hipMemcpyAsync(ws.d_rhs, zs_list[itk],
                                     static_cast<std::size_t>(ns) * nquad * sizeof(hipDoubleComplex),
                                     hipMemcpyHostToDevice, ctx.stream));
            k_fegw_build_M<<<grid_m, 256, 0, ctx.stream>>>(
                nquad, ntb, ns, ws.d_pg, ws.d_uk, ws.d_rhs, ws.d_M);
            HIPBLAS_CHECK(zgemm_wrap(ctx.blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                     nch, tot_cols, nquad,
                                     &one, ws.d_WPhi, nquad, ws.d_M, nquad,
                                     &zero, ws.d_X, nch));

            for (int itau = 0; itau < nfreq; ++itau)
            {
                const hipDoubleComplex* d_kt = ws.d_KT + static_cast<std::size_t>(itau) * nch * nch;
                HIPBLAS_CHECK(zgemm_wrap(ctx.blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                         nch, tot_cols, nch,
                                         &one, d_kt, nch, ws.d_X, nch,
                                         &zero, ws.d_KX, nch));

                // Cos part
                HIP_CHECK(hipMemcpyAsync(ws.d_rhs, dy_cos_list[itk][itau],
                                         static_cast<std::size_t>(ns) * nquad * sizeof(hipDoubleComplex),
                                         hipMemcpyHostToDevice, ctx.stream));
                k_fegw_build_M<<<grid_m, 256, 0, ctx.stream>>>(
                    nquad, ntb, ns, ws.d_pg, ws.d_uk, ws.d_rhs, ws.d_M);
                HIPBLAS_CHECK(zgemm_wrap(ctx.blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                         nch, tot_cols, nquad,
                                         &one, ws.d_WPhi, nquad, ws.d_M, nquad,
                                         &zero, ws.d_U, nch));
                k_fegw_stoch_reduce<<<ntb, 256, 0, ctx.stream>>>(
                    nch, ns, ntb, nfreq, itk, itau, 0,
                    inv_nq, inv_ns, ws.d_U, ws.d_KX, d_cos);

                // Sin part
                HIP_CHECK(hipMemcpyAsync(ws.d_rhs, dy_sin_list[itk][itau],
                                         static_cast<std::size_t>(ns) * nquad * sizeof(hipDoubleComplex),
                                         hipMemcpyHostToDevice, ctx.stream));
                k_fegw_build_M<<<grid_m, 256, 0, ctx.stream>>>(
                    nquad, ntb, ns, ws.d_pg, ws.d_uk, ws.d_rhs, ws.d_M);
                HIPBLAS_CHECK(zgemm_wrap(ctx.blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                         nch, tot_cols, nquad,
                                         &one, ws.d_WPhi, nquad, ws.d_M, nquad,
                                         &zero, ws.d_U, nch));
                k_fegw_stoch_reduce<<<ntb, 256, 0, ctx.stream>>>(
                    nch, ns, ntb, nfreq, itk, itau, 1,
                    inv_nq, inv_ns, ws.d_U, ws.d_KX, d_sin);
            }
        }
    }

    std::vector<double> h_out(4 * out_n);
    HIP_CHECK(hipMemcpyAsync(h_out.data(), ws.d_out, 4 * out_n * sizeof(double),
                             hipMemcpyDeviceToHost, ctx.stream));
    HIP_CHECK(hipStreamSynchronize(ctx.stream));

    for (std::size_t i = 0; i < out_n; ++i)
    {
        sigc_det_pos[i]  += h_out[i];
        sigc_det_neg[i]  += h_out[out_n + i];
        sigc_comp_cos[i] += h_out[2 * out_n + i];
        sigc_comp_sin[i] += h_out[3 * out_n + i];
    }
    return true;
}

} // namespace fe
} // namespace ModuleRI
