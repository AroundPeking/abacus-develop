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

inline hipblasDoubleComplex hb_dc(double r, double i)
{
    return hipblasDoubleComplex{r, i};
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
// Matrix-free 3D sum-factorization kernel (templated for p=5, qn=5 production)
// Register-staged 4-buffer LDS design: 8.4 KB LDS per block -> high occupancy.
// ============================================================================

template <int P, int QN>
__global__ void fe_apply_shifted_mf_kernel(
    int num_elements,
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

    const int e = blockIdx.x;
    const int col = blockIdx.y;
    if (e >= num_elements || col >= ncols) { return; }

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

    // Forward Stage 3: k3 -> i3, shape [QN, QN, QN] + Pointwise Physics (all in registers!)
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
                // (0, ik) * (x, y) = (-ik * y, ik * x)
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

    // Adjoint Stage 1T: i1 -> k1, shape [P, P, P] + FP64 atomicAdd scatter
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
        double* y_addr = reinterpret_cast<double*>(&Y[col_off + my_dof]);
        atomicAdd(&y_addr[0], sum.x);
        atomicAdd(&y_addr[1], sum.y);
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
// Linear algebra & FDM helper kernels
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
    // inv_vol / (re_d + i * shift_im) = fac * (re_d - i * shift_im)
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

// High-occupancy 2D-grid per-column reduction: norm2(A[:, col])
// Launch with dim3(nchunks, ncols), dim3(256); caller must zero out_norm2 before launch.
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

// High-occupancy 2D-grid reduction: (udot(P_act, AP_act), norm2(P_act), norm2(AP_act))
// Launch with dim3(nchunks, nact), dim3(256); caller must zero outputs before launch.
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

// High-occupancy 2D-grid update: X[:, col] += alpha * P_act[:, a], R[:, col] -= alpha * AP_act[:, a], out_r2[a] += norm2
// Launch with dim3(nchunks, nact), dim3(256); caller must zero out_r2 before launch.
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

// High-occupancy 2D-grid reduction: out_rho[a] += udot(R_act[:, a], Z_act[:, a])
// If copy_to_p != 0, also sets P[:, active_cols[a]] = Z_act[:, a].
// Launch with dim3(nchunks, nact), dim3(256); caller must zero out_rho before launch.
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

    // Persistent contraction workspace on GPU & pinned host staging
    std::size_t cap_cb_bytes = 0;
    std::size_t cap_cx_bytes = 0;
    std::size_t cap_cc_bytes = 0;
    void* d_cb = nullptr;
    hipDoubleComplex* d_cx = nullptr;
    double* d_cx_ri = nullptr;
    void* d_cc = nullptr;
    void* h_cb_pin = nullptr;
    void* h_cc_pin = nullptr;

    // Dynamic batch workspace on GPU (grown on demand, never shrinks per solve)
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
    double* d_ri_y = nullptr;
    hipDoubleComplex* d_nl_proj = nullptr;
    hipDoubleComplex* d_nl_comb = nullptr;
    int* d_active = nullptr;
    hipDoubleComplex* d_scalars_c = nullptr;
    double* d_scalars_d = nullptr;
    uint8_t* d_skip = nullptr;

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
        if (h_cb_pin != nullptr) { hipHostFree(h_cb_pin); h_cb_pin = nullptr; }
        if (h_cc_pin != nullptr) { hipHostFree(h_cc_pin); h_cc_pin = nullptr; }
        cap_cb_bytes = 0;
        cap_cx_bytes = 0;
        cap_cc_bytes = 0;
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
        df(d_ri_y);
        df(d_nl_proj);
        df(d_nl_comb);
        df(d_active);
        df(d_scalars_c);
        df(d_scalars_d);
        df(d_skip);
        cap_batch = 0;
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
        else if (const char* lr = std::getenv("SLURM_LOCALID"))
        {
            dev = std::atoi(lr) % ndev;
        }
        else if (const char* lr = std::getenv("PMI_LOCAL_RANK"))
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
                // Note: CPU add_nonlocal sums d_matrix[c_in][c2] * projected[c_in], so row c2 needs column c2 of d_matrix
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
            HIP_CHECK(hipMalloc(&d_ri_y, 2 * nv * sizeof(double)));
        }
        if (total_nl_ch > 0)
        {
            HIP_CHECK(hipMalloc(&d_nl_proj, static_cast<std::size_t>(total_nl_ch) * cap_batch * sizeof(hipDoubleComplex)));
            HIP_CHECK(hipMalloc(&d_nl_comb, static_cast<std::size_t>(total_nl_ch) * cap_batch * sizeof(hipDoubleComplex)));
        }
        HIP_CHECK(hipMalloc(&d_active, static_cast<std::size_t>(cap_batch) * sizeof(int)));
        HIP_CHECK(hipMalloc(&d_scalars_c, static_cast<std::size_t>(cap_batch) * sizeof(hipDoubleComplex)));
        HIP_CHECK(hipMalloc(&d_scalars_d, 3 * static_cast<std::size_t>(cap_batch) * sizeof(double)));
        HIP_CHECK(hipMalloc(&d_skip, static_cast<std::size_t>(cap_batch) * sizeof(uint8_t)));
    }

    // Real matrix A (m x k or k x m) * complex X (k x ncols) -> complex Y (m x ncols)
    // If add_to_y is true: Y += alpha * op(A) * X; else Y = alpha * op(A) * X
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

    // Fused real-projector path: 3 HBM passes (split -> B^T*X -> X -= A*C in-place -> join)
    // instead of 9 passes (memcpy + 2x split/join + separate axpy).
    void proj_real_fused_gpu(const double* d_left_r, const double* d_right_r,
                             const hipDoubleComplex* d_in, hipDoubleComplex* d_out, int ncols)
    {
        const std::size_t kn = static_cast<std::size_t>(ndof) * static_cast<std::size_t>(ncols);
        const int blk = 256;
        hipLaunchKernelGGL(complex_to_split_real_kernel,
                           dim3((kn + blk - 1) / blk), dim3(blk), 0, stream,
                           kn, d_in, d_ri_x, d_ri_x + kn);
        const double one_d = 1.0, zero_d = 0.0, mone_d = -1.0;
        HIPBLAS_CHECK(hipblasDgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                   nblock, 2 * ncols, ndof,
                                   &one_d, d_right_r, ndof,
                                   d_ri_x, ndof,
                                   &zero_d, d_ri_c, nblock));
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

        dim3 grid(num_elements, ncols);
        if (p == 5 && qn == 5)
        {
            hipLaunchKernelGGL((fe_apply_shifted_mf_kernel<5, 5>), grid, dim3(128), 0, stream,
                               num_elements, ndof, ncols, has_k, k[0], k[1], k[2], eff_s,
                               d_b1d, d_d1d, d_w3d, d_elem_dofs, d_elem_metrics, d_elem_vloc_w,
                               d_in, d_out);
        }
        else if (p == 4 && qn == 4)
        {
            hipLaunchKernelGGL((fe_apply_shifted_mf_kernel<4, 4>), grid, dim3(64), 0, stream,
                               num_elements, ndof, ncols, has_k, k[0], k[1], k[2], eff_s,
                               d_b1d, d_d1d, d_w3d, d_elem_dofs, d_elem_metrics, d_elem_vloc_w,
                               d_in, d_out);
        }
        else if (p == 3 && qn == 3)
        {
            hipLaunchKernelGGL((fe_apply_shifted_mf_kernel<3, 3>), grid, dim3(64), 0, stream,
                               num_elements, ndof, ncols, has_k, k[0], k[1], k[2], eff_s,
                               d_b1d, d_d1d, d_w3d, d_elem_dofs, d_elem_metrics, d_elem_vloc_w,
                               d_in, d_out);
        }
        else
        {
            throw std::runtime_error("Unsupported (p, qn) for FE HIP matrix-free kernel.");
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

        // Fast path: FP32 real split-complex FDM (2x fewer FLOPs real vs complex, 2x less HBM, 2x FP32 TFLOPS)
        const char* fdm_fp32_env = std::getenv("ABACUS_STERNHEIMER_FE_FDM_FP32");
        const bool use_fp32_fdm = fdm_is_real && (fdm_fp32_env == nullptr || std::atoi(fdm_fp32_env) != 0);
        if (use_fp32_fdm)
        {
            const std::size_t kn = static_cast<std::size_t>(Ntot) * static_cast<std::size_t>(ncols);
            float* b1_f = reinterpret_cast<float*>(d_fdm_b1);
            float* b2_f = reinterpret_cast<float*>(d_fdm_b2);
            const int blk = 256;
            hipLaunchKernelGGL(complex_double_to_split_float_kernel,
                               dim3((kn + blk - 1) / blk), dim3(blk), 0, stream,
                               kn, d_in, b2_f, b2_f + kn);
            const int ncol2 = 2 * ncols;
            const float one_f = 1.0f, zero_f = 0.0f;
            HIPBLAS_CHECK(hipblasSgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                       N1, N2 * N3 * ncol2, N1,
                                       &one_f, d_fdm_qa_f[0], N1, b2_f, N1, &zero_f, b1_f, N1));
            HIPBLAS_CHECK(hipblasSgemmStridedBatched(blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                                     N1, N2, N2,
                                                     &one_f, b1_f, N1, N12,
                                                     d_fdm_qa_f[1], N2, 0,
                                                     &zero_f, b2_f, N1, N12,
                                                     N3 * ncol2));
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
            return;
        }

        const hipDoubleComplex one = make_hipDoubleComplex(1.0, 0.0);
        const hipDoubleComplex zero = make_hipDoubleComplex(0.0, 0.0);

        // Mode-1 forward: q1a^T (N1 x N1) * in (N1 x N2*N3*ncols) -> b1
        HIPBLAS_CHECK(zgemm_wrap(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                   N1, N2 * N3 * ncols, N1,
                                   &one, d_fdm_qa[0], N1, d_in, N1, &zero, d_fdm_b1, N1));
        // Mode-2 forward: N3*ncols slices of (N1 x N2) * q2a (N2 x N2) -> b2
        HIPBLAS_CHECK(zgemm_strided_wrap(blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                                 N1, N2, N2,
                                                 &one, d_fdm_b1, N1, N12,
                                                 d_fdm_qa[1], N2, 0,
                                                 &zero, d_fdm_b2, N1, N12,
                                                 N3 * ncols));
        // Mode-3 forward: ncols slices of (N12 x N3) * q3a (N3 x N3) -> b1
        HIPBLAS_CHECK(zgemm_strided_wrap(blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                                 N12, N3, N3,
                                                 &one, d_fdm_b2, N12, Ntot,
                                                 d_fdm_qa[2], N3, 0,
                                                 &zero, d_fdm_b1, N12, Ntot,
                                                 ncols));
        // Diagonal divide
        const std::size_t total = static_cast<std::size_t>(Ntot) * static_cast<std::size_t>(ncols);
        const int blk = 256;
        hipLaunchKernelGGL(fdm_diag_divide_kernel,
                           dim3((total + blk - 1) / blk), dim3(blk), 0, stream,
                           N1, N2, N3, ncols, 1.0 / fdm_cell_volume,
                           fdm_half_g[0], fdm_half_g[1], fdm_half_g[2],
                           shift_re, shift_im,
                           d_fdm_lam[0], d_fdm_lam[1], d_fdm_lam[2], d_fdm_b1);
        // Mode-3 inverse: ncols slices of (N12 x N3) * q3 (N3 x N3) -> b2
        HIPBLAS_CHECK(zgemm_strided_wrap(blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                                 N12, N3, N3,
                                                 &one, d_fdm_b1, N12, Ntot,
                                                 d_fdm_q[2], N3, 0,
                                                 &zero, d_fdm_b2, N12, Ntot,
                                                 ncols));
        // Mode-2 inverse: N3*ncols slices of (N1 x N2) * q2 (N2 x N2) -> b1
        HIPBLAS_CHECK(zgemm_strided_wrap(blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                                 N1, N2, N2,
                                                 &one, d_fdm_b2, N1, N12,
                                                 d_fdm_q[1], N2, 0,
                                                 &zero, d_fdm_b1, N1, N12,
                                                 N3 * ncols));
        // Mode-1 inverse: q1^T (N1 x N1) * b1 (N1 x N2*N3*ncols) -> out
        HIPBLAS_CHECK(zgemm_wrap(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                   N1, N2 * N3 * ncols, N1,
                                   &one, d_fdm_q[0], N1, d_fdm_b1, N1, &zero, d_out, N1));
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

    // Check FDM & COCG eligibility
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
    if (!use_cocg) { return false; }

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
    const Complex shift_s = -Complex(epsilon_occupied, -omega);
    const double fdm_shift_re = std::max(prepared.fdm.mean_vloc - epsilon_occupied, 0.05);
    double tol = options.tolerance;
    if (const char* tol_env = std::getenv("ABACUS_STERNHEIMER_FE_TOL"))
    {
        const double parsed = std::atof(tol_env);
        if (parsed > 0.0) { tol = parsed; }
    }
    const int max_it = options.max_iterations;

    // Gate per-kernel GPU stream sync behind ABACUS_STERNHEIMER_FE_PROFILE_SYNC=1 so
    // standard ABACUS_STERNHEIMER_FE_PROFILE=1 never stalls the GPU pipeline.
    const bool do_prof = (std::getenv("ABACUS_STERNHEIMER_FE_PROFILE_SYNC") != nullptr
                          && std::atoi(std::getenv("ABACUS_STERNHEIMER_FE_PROFILE_SYNC")) != 0);
    auto now_s = []() { return std::chrono::steady_clock::now(); };
    auto dt_s = [&](const std::chrono::steady_clock::time_point& t0) {
        HIP_CHECK(hipStreamSynchronize(ctx.stream));
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    // Upload sources and optional inv_lambda / v_override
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

        // adjusted = sources + residuals * (inv_lambda * V_mat)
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

    // rhs = P^H adjusted
    ctx.proj_adj_batch_gpu(ctx.d_sources, ctx.d_rhs, nbatch);

    auto apply_batch_gpu = [&](const hipDoubleComplex* d_in, hipDoubleComplex* d_out, int ncols) {
        if (ncols <= 0) { return; }
        if (workspace != nullptr) { workspace->n_apply_cols += ncols; }
        const auto t_p0 = do_prof ? now_s() : std::chrono::steady_clock::time_point{};
        ctx.proj_batch_gpu(d_in, ctx.d_px, ncols);
        if (do_prof && workspace != nullptr) { workspace->t_proj += dt_s(t_p0); }

        const auto t_h0 = do_prof ? now_s() : std::chrono::steady_clock::time_point{};
        ctx.apply_ham_batch_gpu(k, shift_s, ctx.d_px, ctx.d_sh, ncols);
        if (do_prof && workspace != nullptr) { workspace->t_ham += dt_s(t_h0); }

        const auto t_r0 = do_prof ? now_s() : std::chrono::steady_clock::time_point{};
        if (nretained > 0)
        {
            if (ctx.real_block && ctx.d_res_r != nullptr)
            {
                ctx.real_mat_complex_gemm_gpu(HIPBLAS_OP_T, nretained, ncols, ndof, 1.0,
                                              ctx.d_res_r, ndof, ctx.d_px, false, ctx.d_coeff);
                hipLaunchKernelGGL(scale_rows_complex_kernel,
                                   dim3((nretained + 63) / 64, ncols), dim3(64), 0, ctx.stream,
                                   nretained, ncols, ctx.d_inv_lam, ctx.d_coeff);
                ctx.real_mat_complex_gemm_gpu(HIPBLAS_OP_N, ndof, ncols, nretained, 1.0,
                                              ctx.d_res_r, ndof, ctx.d_coeff, true, ctx.d_sh);
            }
            else if (ctx.d_res_c != nullptr)
            {
                const hipDoubleComplex one = make_hipDoubleComplex(1.0, 0.0);
                const hipDoubleComplex zero = make_hipDoubleComplex(0.0, 0.0);
                HIPBLAS_CHECK(zgemm_wrap(ctx.blas, HIPBLAS_OP_C, HIPBLAS_OP_N,
                                           nretained, ncols, ndof, &one, ctx.d_res_c, ndof,
                                           ctx.d_px, ndof, &zero, ctx.d_coeff, nretained));
                hipLaunchKernelGGL(scale_rows_complex_kernel,
                                   dim3((nretained + 63) / 64, ncols), dim3(64), 0, ctx.stream,
                                   nretained, ncols, ctx.d_inv_lam, ctx.d_coeff);
                HIPBLAS_CHECK(zgemm_wrap(ctx.blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                           ndof, ncols, nretained, &one, ctx.d_res_c, ndof,
                                           ctx.d_coeff, nretained, &one, ctx.d_sh, ndof));
            }
        }
        if (do_prof && workspace != nullptr) { workspace->t_res += dt_s(t_r0); }

        const auto t_pa0 = do_prof ? now_s() : std::chrono::steady_clock::time_point{};
        ctx.proj_adj_batch_gpu(ctx.d_sh, d_out, ncols);
        if (do_prof && workspace != nullptr) { workspace->t_proj += dt_s(t_pa0); }
    };

    auto precond_batch_gpu = [&](const hipDoubleComplex* d_in, hipDoubleComplex* d_out, int ncols) {
        if (ncols <= 0) { return; }
        if (workspace != nullptr) { workspace->n_fdm_cols += ncols; }
        const auto t_f0 = do_prof ? now_s() : std::chrono::steady_clock::time_point{};
        ctx.apply_fdm_batch_gpu(fdm_shift_re, omega, d_in, d_out, ncols);
        if (do_prof && workspace != nullptr) { workspace->t_fdm += dt_s(t_f0); }
    };

    // Initial guess & bnorm (high-occupancy 2D-grid reductions: kRedChunks blocks per column)
    constexpr int kRedChunks = 16;
    std::vector<double> h_norm2(static_cast<std::size_t>(nbatch), 0.0);
    HIP_CHECK(hipMemsetAsync(ctx.d_scalars_d, 0, nbatch * sizeof(double), ctx.stream));
    hipLaunchKernelGGL(col_norm2_kernel, dim3(kRedChunks, nbatch), dim3(256), 0, ctx.stream,
                       ndof, nbatch, ctx.d_rhs, ctx.d_scalars_d);
    HIP_CHECK(hipMemcpyAsync(h_norm2.data(), ctx.d_scalars_d, nbatch * sizeof(double), hipMemcpyDeviceToHost, ctx.stream));

    if (initial_guess_flat != nullptr)
    {
        HIP_CHECK(hipMemcpyAsync(ctx.d_X, initial_guess_flat, batch_bytes, hipMemcpyHostToDevice, ctx.stream));
    }
    else
    {
        HIP_CHECK(hipMemsetAsync(ctx.d_X, 0, batch_bytes, ctx.stream));
    }
    HIP_CHECK(hipStreamSynchronize(ctx.stream));

    std::vector<double> bnorm(static_cast<std::size_t>(nbatch), 0.0);
    std::vector<int> col_iters(static_cast<std::size_t>(nbatch), 0);
    std::vector<double> col_res(static_cast<std::size_t>(nbatch), 0.0);
    std::vector<uint8_t> col_done(static_cast<std::size_t>(nbatch), 0);
    std::vector<uint8_t> col_conv(static_cast<std::size_t>(nbatch), 0);
    for (int j = 0; j < nbatch; ++j)
    {
        bnorm[static_cast<std::size_t>(j)] = std::sqrt(h_norm2[static_cast<std::size_t>(j)]);
        if (bnorm[static_cast<std::size_t>(j)] == 0.0)
        {
            col_done[static_cast<std::size_t>(j)] = 1;
            col_conv[static_cast<std::size_t>(j)] = 1;
        }
    }

    // R = rhs - A X (if initial_guess) else rhs
    if (initial_guess_flat != nullptr)
    {
        apply_batch_gpu(ctx.d_X, ctx.d_work1, nbatch);
        hipLaunchKernelGGL(sub_cols_kernel, dim3((ndof + 255) / 256, nbatch), dim3(256), 0, ctx.stream,
                           ndof, nbatch, ctx.d_rhs, ctx.d_work1, ctx.d_R);
        HIP_CHECK(hipMemsetAsync(ctx.d_scalars_d, 0, nbatch * sizeof(double), ctx.stream));
        hipLaunchKernelGGL(col_norm2_kernel, dim3(kRedChunks, nbatch), dim3(256), 0, ctx.stream,
                           ndof, nbatch, ctx.d_R, ctx.d_scalars_d);
        HIP_CHECK(hipMemcpyAsync(h_norm2.data(), ctx.d_scalars_d, nbatch * sizeof(double), hipMemcpyDeviceToHost, ctx.stream));
        HIP_CHECK(hipStreamSynchronize(ctx.stream));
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
        HIP_CHECK(hipMemcpyAsync(ctx.d_R, ctx.d_rhs, batch_bytes, hipMemcpyDeviceToDevice, ctx.stream));
    }

    std::vector<int> active;
    active.reserve(static_cast<std::size_t>(nbatch));
    for (int j = 0; j < nbatch; ++j)
    {
        if (!col_done[static_cast<std::size_t>(j)]) { active.push_back(j); }
    }

    std::vector<Complex> rho(static_cast<std::size_t>(nbatch), Complex(0.0, 0.0));
    std::vector<hipDoubleComplex> h_sc(static_cast<std::size_t>(nbatch));
    std::vector<double> h_sd(static_cast<std::size_t>(3 * nbatch));
    std::vector<uint8_t> h_skip(static_cast<std::size_t>(nbatch));

    if (!active.empty())
    {
        const int nact = static_cast<int>(active.size());
        HIP_CHECK(hipMemcpyAsync(ctx.d_active, active.data(), nact * sizeof(int), hipMemcpyHostToDevice, ctx.stream));
        const hipDoubleComplex* r_act = ctx.d_R;
        if (nact != nbatch)
        {
            hipLaunchKernelGGL(gather_cols_kernel, dim3((ndof + 255) / 256, nact), dim3(256), 0, ctx.stream,
                               ndof, nact, ctx.d_active, ctx.d_R, ctx.d_work1);
            r_act = ctx.d_work1;
        }
        precond_batch_gpu(r_act, ctx.d_work2, nact);
        HIP_CHECK(hipMemsetAsync(ctx.d_scalars_c, 0, nact * sizeof(hipDoubleComplex), ctx.stream));
        hipLaunchKernelGGL(cocg_udot_rz_kernel, dim3(kRedChunks, nact), dim3(256), 0, ctx.stream,
                           ndof, nact, 1, ctx.d_active, r_act, ctx.d_work2, ctx.d_P, ctx.d_scalars_c);
        HIP_CHECK(hipMemcpyAsync(h_sc.data(), ctx.d_scalars_c, nact * sizeof(hipDoubleComplex),
                                 hipMemcpyDeviceToHost, ctx.stream));
        HIP_CHECK(hipStreamSynchronize(ctx.stream));
        for (int a = 0; a < nact; ++a)
        {
            rho[static_cast<std::size_t>(active[static_cast<std::size_t>(a)])]
                = Complex(h_sc[static_cast<std::size_t>(a)].x, h_sc[static_cast<std::size_t>(a)].y);
        }
    }

    int iter = 0;
    while (!active.empty() && iter < max_it)
    {
        const int nact = static_cast<int>(active.size());
        HIP_CHECK(hipMemcpyAsync(ctx.d_active, active.data(), nact * sizeof(int), hipMemcpyHostToDevice, ctx.stream));
        const hipDoubleComplex* p_act = ctx.d_P;
        if (nact != nbatch)
        {
            hipLaunchKernelGGL(gather_cols_kernel, dim3((ndof + 255) / 256, nact), dim3(256), 0, ctx.stream,
                               ndof, nact, ctx.d_active, ctx.d_P, ctx.d_work1);
            p_act = ctx.d_work1;
        }
        apply_batch_gpu(p_act, ctx.d_work2, nact);
        ++iter;

        HIP_CHECK(hipMemsetAsync(ctx.d_scalars_c, 0, nact * sizeof(hipDoubleComplex), ctx.stream));
        HIP_CHECK(hipMemsetAsync(ctx.d_scalars_d, 0, 2 * nact * sizeof(double), ctx.stream));
        hipLaunchKernelGGL(cocg_denom_kernel, dim3(kRedChunks, nact), dim3(256), 0, ctx.stream,
                           ndof, nact, p_act, ctx.d_work2,
                           ctx.d_scalars_c, ctx.d_scalars_d, ctx.d_scalars_d + nact);
        HIP_CHECK(hipMemcpyAsync(h_sc.data(), ctx.d_scalars_c, nact * sizeof(hipDoubleComplex),
                                 hipMemcpyDeviceToHost, ctx.stream));
        HIP_CHECK(hipMemcpyAsync(h_sd.data(), ctx.d_scalars_d, 2 * nact * sizeof(double),
                                 hipMemcpyDeviceToHost, ctx.stream));
        HIP_CHECK(hipStreamSynchronize(ctx.stream));

        for (int a = 0; a < nact; ++a)
        {
            const int col = active[static_cast<std::size_t>(a)];
            const Complex denom(h_sc[static_cast<std::size_t>(a)].x, h_sc[static_cast<std::size_t>(a)].y);
            const double p2 = h_sd[static_cast<std::size_t>(a)];
            const double ap2 = h_sd[static_cast<std::size_t>(nact + a)];
            if (std::abs(denom) <= 1e-30 * std::sqrt(p2 * ap2))
            {
                h_skip[static_cast<std::size_t>(a)] = 1;
                h_sc[static_cast<std::size_t>(a)] = make_hipDoubleComplex(0.0, 0.0);
                col_done[static_cast<std::size_t>(col)] = 1;
            }
            else
            {
                h_skip[static_cast<std::size_t>(a)] = 0;
                const Complex alpha = rho[static_cast<std::size_t>(col)] / denom;
                h_sc[static_cast<std::size_t>(a)] = make_hipDoubleComplex(alpha.real(), alpha.imag());
            }
        }
        HIP_CHECK(hipMemcpyAsync(ctx.d_scalars_c, h_sc.data(), nact * sizeof(hipDoubleComplex),
                                 hipMemcpyHostToDevice, ctx.stream));
        HIP_CHECK(hipMemcpyAsync(ctx.d_skip, h_skip.data(), nact * sizeof(uint8_t),
                                 hipMemcpyHostToDevice, ctx.stream));
        HIP_CHECK(hipMemsetAsync(ctx.d_scalars_d, 0, nact * sizeof(double), ctx.stream));
        hipLaunchKernelGGL(cocg_update_xr_kernel, dim3(kRedChunks, nact), dim3(256), 0, ctx.stream,
                           ndof, nact, ctx.d_active, ctx.d_scalars_c, ctx.d_skip,
                           p_act, ctx.d_work2, ctx.d_X, ctx.d_R, ctx.d_scalars_d);
        HIP_CHECK(hipMemcpyAsync(h_sd.data(), ctx.d_scalars_d, nact * sizeof(double),
                                 hipMemcpyDeviceToHost, ctx.stream));
        HIP_CHECK(hipStreamSynchronize(ctx.stream));

        std::vector<int> next_active;
        next_active.reserve(active.size());
        for (int a = 0; a < nact; ++a)
        {
            const int col = active[static_cast<std::size_t>(a)];
            if (h_skip[static_cast<std::size_t>(a)]) { continue; }
            col_iters[static_cast<std::size_t>(col)] = iter;
            const double rel = std::sqrt(h_sd[static_cast<std::size_t>(a)]) / bnorm[static_cast<std::size_t>(col)];
            col_res[static_cast<std::size_t>(col)] = rel;
            if (rel <= tol)
            {
                col_done[static_cast<std::size_t>(col)] = 1;
                col_conv[static_cast<std::size_t>(col)] = 1;
            }
            else
            {
                next_active.push_back(col);
            }
        }
        active.swap(next_active);
        if (active.empty() || iter >= max_it) { break; }

        const int nact2 = static_cast<int>(active.size());
        HIP_CHECK(hipMemcpyAsync(ctx.d_active, active.data(), nact2 * sizeof(int), hipMemcpyHostToDevice, ctx.stream));
        const hipDoubleComplex* r_act2 = ctx.d_R;
        if (nact2 != nbatch)
        {
            hipLaunchKernelGGL(gather_cols_kernel, dim3((ndof + 255) / 256, nact2), dim3(256), 0, ctx.stream,
                               ndof, nact2, ctx.d_active, ctx.d_R, ctx.d_work1);
            r_act2 = ctx.d_work1;
        }
        precond_batch_gpu(r_act2, ctx.d_work2, nact2);
        HIP_CHECK(hipMemsetAsync(ctx.d_scalars_c, 0, nact2 * sizeof(hipDoubleComplex), ctx.stream));
        hipLaunchKernelGGL(cocg_udot_rz_kernel, dim3(kRedChunks, nact2), dim3(256), 0, ctx.stream,
                           ndof, nact2, 0, ctx.d_active, r_act2, ctx.d_work2, ctx.d_P, ctx.d_scalars_c);
        HIP_CHECK(hipMemcpyAsync(h_sc.data(), ctx.d_scalars_c, nact2 * sizeof(hipDoubleComplex),
                                 hipMemcpyDeviceToHost, ctx.stream));
        HIP_CHECK(hipStreamSynchronize(ctx.stream));

        next_active.clear();
        for (int a = 0; a < nact2; ++a)
        {
            const int col = active[static_cast<std::size_t>(a)];
            if (std::abs(rho[static_cast<std::size_t>(col)]) <= 1e-30)
            {
                h_skip[static_cast<std::size_t>(a)] = 1;
                h_sc[static_cast<std::size_t>(a)] = make_hipDoubleComplex(0.0, 0.0);
                col_done[static_cast<std::size_t>(col)] = 1;
            }
            else
            {
                h_skip[static_cast<std::size_t>(a)] = 0;
                const Complex rho_new(h_sc[static_cast<std::size_t>(a)].x, h_sc[static_cast<std::size_t>(a)].y);
                const Complex beta = rho_new / rho[static_cast<std::size_t>(col)];
                rho[static_cast<std::size_t>(col)] = rho_new;
                h_sc[static_cast<std::size_t>(a)] = make_hipDoubleComplex(beta.real(), beta.imag());
                next_active.push_back(col);
            }
        }
        HIP_CHECK(hipMemcpyAsync(ctx.d_scalars_c, h_sc.data(), nact2 * sizeof(hipDoubleComplex),
                                 hipMemcpyHostToDevice, ctx.stream));
        HIP_CHECK(hipMemcpyAsync(ctx.d_skip, h_skip.data(), nact2 * sizeof(uint8_t),
                                 hipMemcpyHostToDevice, ctx.stream));
        hipLaunchKernelGGL(cocg_update_p_kernel, dim3((ndof + 255) / 256, nact2), dim3(256), 0, ctx.stream,
                           ndof, nact2, ctx.d_active, ctx.d_scalars_c, ctx.d_skip, ctx.d_work2, ctx.d_P);
        active.swap(next_active);
    }

    // Verify true residuals in one batch on GPU
    apply_batch_gpu(ctx.d_X, ctx.d_work1, nbatch);
    hipLaunchKernelGGL(sub_cols_kernel, dim3((ndof + 255) / 256, nbatch), dim3(256), 0, ctx.stream,
                       ndof, nbatch, ctx.d_rhs, ctx.d_work1, ctx.d_work2);
    HIP_CHECK(hipMemsetAsync(ctx.d_scalars_d, 0, nbatch * sizeof(double), ctx.stream));
    hipLaunchKernelGGL(col_norm2_kernel, dim3(kRedChunks, nbatch), dim3(256), 0, ctx.stream,
                       ndof, nbatch, ctx.d_work2, ctx.d_scalars_d);
    HIP_CHECK(hipMemcpyAsync(h_norm2.data(), ctx.d_scalars_d, nbatch * sizeof(double),
                             hipMemcpyDeviceToHost, ctx.stream));
    HIP_CHECK(hipStreamSynchronize(ctx.stream));

    std::vector<int> fallback_cols;
    for (int j = 0; j < nbatch; ++j)
    {
        if (bnorm[static_cast<std::size_t>(j)] == 0.0) { continue; }
        const double rel = std::sqrt(h_norm2[static_cast<std::size_t>(j)]) / bnorm[static_cast<std::size_t>(j)];
        col_res[static_cast<std::size_t>(j)] = rel;
        col_conv[static_cast<std::size_t>(j)] = (rel <= tol) ? 1 : 0;
        if (!col_conv[static_cast<std::size_t>(j)]) { fallback_cols.push_back(j); }
    }

    // Rare breakdown fallback on CPU
    if (!fallback_cols.empty())
    {
        std::vector<Complex> h_X(static_cast<std::size_t>(ndof) * nbatch);
        HIP_CHECK(hipMemcpyAsync(h_X.data(), ctx.d_X, batch_bytes, hipMemcpyDeviceToHost, ctx.stream));
        HIP_CHECK(hipStreamSynchronize(ctx.stream));
        for (int j : fallback_cols)
        {
            std::vector<Complex> src(sources_flat + static_cast<std::size_t>(j) * ndof,
                                     sources_flat + static_cast<std::size_t>(j + 1) * ndof);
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
                v_override_flat ? &v_ov : nullptr, &ig, epsilon_occupied_override);
            std::memcpy(h_X.data() + static_cast<std::size_t>(j) * ndof, s.external.data(), ndof * sizeof(Complex));
            col_iters[static_cast<std::size_t>(j)] = s.iterations;
            col_res[static_cast<std::size_t>(j)] = s.relative_residual;
            col_conv[static_cast<std::size_t>(j)] = s.converged ? 1 : 0;
        }
        HIP_CHECK(hipMemcpyAsync(ctx.d_X, h_X.data(), batch_bytes, hipMemcpyHostToDevice, ctx.stream));
    }

    // Final reconstruction: external = P X, plus retained coefficients & solution
    ctx.proj_batch_gpu(ctx.d_X, ctx.d_work1, nbatch);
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

    // Detect real B (Gamma) to cut H2D transfer & GEMM FLOPs by 2x via real Dgemm.
    bool b_is_real = true;
    const std::size_t b_elems = static_cast<std::size_t>(ndof) * static_cast<std::size_t>(nchannel);
    for (std::size_t i = 0; i < b_elems; ++i)
    {
        if (std::abs(b_flat[i].imag()) > 1e-13)
        {
            b_is_real = false;
            break;
        }
    }

    // Keep persistent contraction buffers comfortably inside 16 GB HBM alongside solver workspace.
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
        if (ctx.h_cb_pin != nullptr) { hipHostFree(ctx.h_cb_pin); ctx.h_cb_pin = nullptr; }
        HIP_CHECK(hipMalloc(&ctx.d_cb, need_cb));
        HIP_CHECK(hipHostMalloc(&ctx.h_cb_pin, need_cb, hipHostMallocDefault));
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
        double* hb = static_cast<double*>(ctx.h_cb_pin);
        double* d_b_real = static_cast<double*>(ctx.d_cb);
        double* d_c_ri = static_cast<double*>(ctx.d_cc);
        const int blk = 256;
        for (int m0 = 0; m0 < nchannel; m0 += m_tile)
        {
            const int cm = std::min(m_tile, nchannel - m0);
            const std::size_t n_b = static_cast<std::size_t>(ndof) * static_cast<std::size_t>(cm);
            const std::complex<double>* b_src = b_flat + static_cast<std::size_t>(m0) * static_cast<std::size_t>(ndof);
            for (std::size_t i = 0; i < n_b; ++i) { hb[i] = b_src[i].real(); }
            HIP_CHECK(hipMemcpyAsync(d_b_real, hb, n_b * sizeof(double), hipMemcpyHostToDevice, ctx.stream));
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

} // namespace fe
} // namespace ModuleRI
