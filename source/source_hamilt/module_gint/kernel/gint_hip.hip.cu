#include "gint_hip.h"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace ModuleGint
{
namespace HipGrid
{
namespace
{
void check(hipError_t status)
{
    if (status != hipSuccess)
    {
        throw std::runtime_error(hipGetErrorString(status));
    }
}

void blas_check(hipblasStatus_t status)
{
    if (status != HIPBLAS_STATUS_SUCCESS)
    {
        throw std::runtime_error("HIP Gint: hipBLAS operation failed");
    }
}

template <typename T>
bool reserve(T*& ptr, size_t count)
{
    const auto status = hipMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T));
    if (status == hipErrorOutOfMemory)
    {
        (void)hipGetLastError();
        return false;
    }
    check(status);
    return true;
}

struct Batch
{
    int first;
    int size;
    int pair_begin;
    int pairs;
};

__global__ void weight(const double* phi, const double* v, const int* points, double scale,
                       int pitch, double* weighted)
{
    const int r = blockIdx.x;
    const double w = v[points[r]] * scale;
    for (int j = threadIdx.x; j < pitch; j += blockDim.x)
    {
        weighted[r * pitch + j] = phi[r * pitch + j] * w;
    }
    return;
}

// Different grids and periodic images can add to the same H(R) element.
__global__ void scatter(const Pair* pairs, const double* dense, int pitch, double* hr)
{
    const Pair p = pairs[blockIdx.x];
    if (!p.upper)
    {
        return;
    }
    const int start = (p.grid * pitch + p.i) * pitch + p.j;
    for (int k = threadIdx.x; k < p.ni * p.nj; k += blockDim.x)
    {
        const int element = start + (k / p.nj) * pitch + k % p.nj;
        atomicAdd(hr + p.offset + k, dense[element]);
    }
    return;
}

// Match PhiOperator::phi_mul_dm for a symmetric D. BLAS reads the upper
// triangle in column-major order, i.e. the lower triangle in row-major storage.
__global__ void gather(const Pair* pairs, const double* dm, int pitch, double* dense)
{
    const Pair p = pairs[blockIdx.x];
    if (p.i > p.j)
    {
        return;
    }
    const int start = (p.grid * pitch + p.i) * pitch + p.j;
    for (int k = threadIdx.x; k < p.ni * p.nj; k += blockDim.x)
    {
        const int row = k / p.nj;
        const int col = k % p.nj;
        const int src = (p.i == p.j && row < col) ? col * p.nj + row : k;
        const double factor = p.i == p.j ? 1.0 : 2.0;
        dense[start + row * pitch + col] = factor * dm[p.offset + src];
    }
    return;
}

constexpr int threads = 256;
__global__ void reduce_density(const double* phi, const double* phi_dm, int pitch,
                               const int* points, double* rho)
{
    __shared__ double partial[threads];
    const int tid = threadIdx.x;
    const int r = blockIdx.x;
    double value = 0.0;
    for (int k = tid; k < pitch; k += threads)
    {
        const int index = r * pitch + k;
        value += phi[index] * phi_dm[index];
    }
    partial[tid] = value;
    __syncthreads();
    for (int stride = threads / 2; stride > 0; stride /= 2)
    {
        if (tid < stride)
        {
            partial[tid] += partial[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0)
    {
        rho[points[r]] += partial[0];
    }
    return;
}
} // namespace

struct Plan
{
    int device = -1;
    int rows = 0;
    int pitch = 0;
    int batch = 0;
    int points = 0;
    int nnr = 0;
    int capacity = 0;
    int used = 0;
    hipblasHandle_t handle = nullptr;
    double* phi = nullptr;
    double* temp = nullptr;
    double* dense = nullptr;
    double* mesh = nullptr;
    double* blocks = nullptr;
    int* indices = nullptr;
    Pair* pairs = nullptr;
    std::vector<Batch> batches;

    ~Plan()
    {
        int previous = -1;
        if (device < 0 || hipGetDevice(&previous) != hipSuccess)
        {
            return;
        }
        if (previous != device && hipSetDevice(device) != hipSuccess)
        {
            return;
        }
        if (handle)
        {
            hipblasDestroy(handle);
        }
        (void)hipFree(phi);
        (void)hipFree(temp);
        (void)hipFree(dense);
        (void)hipFree(mesh);
        (void)hipFree(blocks);
        (void)hipFree(indices);
        (void)hipFree(pairs);
        if (previous != device)
        {
            (void)hipSetDevice(previous);
        }
    }

    void check_device() const
    {
        int current = -1;
        check(hipGetDevice(&current));
        if (current != device)
        {
            throw std::runtime_error("HIP Gint: active device changed during grid lifetime");
        }
    }
};

std::shared_ptr<Plan> allocate(int grids, int rows, int pitch, int points, int nnr, int max_pairs)
{
    const size_t square = static_cast<size_t>(pitch) * pitch;
    const size_t panel = static_cast<size_t>(pitch) * rows;
    // Bound the transient GEMM buffers and reserve at least half the available
    // memory for ELPA, EXX and the rest of the application.
    const size_t limit = 256u * 1024 * 1024 / sizeof(double);
    if (!square || !panel || !max_pairs || square + panel > limit)
    {
        return {};
    }
    const int batch = std::min(16, static_cast<int>(limit / (square + panel)));
    const size_t elements = grids * panel + batch * (square + panel) + points + nnr;
    const size_t bytes = elements * sizeof(double) + points * sizeof(int) + max_pairs * sizeof(Pair);
    size_t available = 0;
    size_t total = 0;
    check(hipMemGetInfo(&available, &total));
    if (bytes > available / 2)
    {
        return {};
    }
    auto p = std::make_shared<Plan>();
    check(hipGetDevice(&p->device));
    p->rows = rows;
    p->pitch = pitch;
    p->batch = batch;
    p->points = points;
    p->nnr = nnr;
    p->capacity = max_pairs;
    if (!reserve(p->phi, grids * panel) || !reserve(p->temp, batch * panel)
        || !reserve(p->dense, batch * square) || !reserve(p->blocks, nnr)
        || !reserve(p->indices, points) || !reserve(p->pairs, max_pairs) || !reserve(p->mesh, points))
    {
        return {};
    }
    blas_check(hipblasCreate(&p->handle));
    return p;
}

int batch_size(const Plan& plan)
{
    return plan.batch;
}

void upload(Plan& p, int first, int n, const double* phi, const int* points, const std::vector<Pair>& pairs)
{
    const size_t start = static_cast<size_t>(first) * p.rows;
    const size_t count = static_cast<size_t>(n) * p.rows;
    if (n > p.batch || start + count > p.points || pairs.size() > static_cast<size_t>(p.capacity - p.used))
    {
        throw std::runtime_error("HIP Gint: grid metadata exceeds plan capacity");
    }
    check(hipMemcpy(p.phi + start * p.pitch, phi, count * p.pitch * sizeof(double), hipMemcpyHostToDevice));
    check(hipMemcpy(p.indices + start, points, count * sizeof(int), hipMemcpyHostToDevice));
    if (!pairs.empty())
    {
        check(hipMemcpy(p.pairs + p.used, pairs.data(), pairs.size() * sizeof(Pair), hipMemcpyHostToDevice));
        const int length = static_cast<int>(pairs.size());
        p.batches.push_back({first, n, p.used, length});
        p.used += length;
    }
}

void potential(Plan& p, const double* v, double volume, double* hr)
{
    p.check_device();
    const int ld = p.pitch;
    const int panel = ld * p.rows;
    const int square = ld * ld;
    const double one = 1;
    const double zero = 0;
    check(hipMemcpy(p.mesh, v, p.points * sizeof(double), hipMemcpyHostToDevice));
    check(hipMemset(p.blocks, 0, p.nnr * sizeof(double)));
    for (const auto& b : p.batches)
    {
        const size_t start = static_cast<size_t>(b.first) * p.rows;
        const double* phi = p.phi + start * ld;
        weight<<<b.size * p.rows, threads>>>(phi, p.mesh, p.indices + start, volume, ld, p.temp);
        check(hipGetLastError());
        // hipBLAS sees the transpose of each row-major matrix.
        blas_check(hipblasDgemmStridedBatched(p.handle, HIPBLAS_OP_N, HIPBLAS_OP_T, ld, ld, p.rows,
                                              &one, p.temp, ld, panel, phi, ld, panel,
                                              &zero, p.dense, ld, square, b.size));
        scatter<<<b.pairs, threads>>>(p.pairs + b.pair_begin, p.dense, ld, p.blocks);
        check(hipGetLastError());
    }
    check(hipMemcpy(hr, p.blocks, p.nnr * sizeof(double), hipMemcpyDeviceToHost));
    return;
}

void density(Plan& p, const double* dm, double* rho)
{
    p.check_device();
    const int ld = p.pitch;
    const int panel = ld * p.rows;
    const int square = ld * ld;
    const double one = 1;
    const double zero = 0;
    check(hipMemcpy(p.blocks, dm, p.nnr * sizeof(double), hipMemcpyHostToDevice));
    check(hipMemcpy(p.mesh, rho, p.points * sizeof(double), hipMemcpyHostToDevice));
    for (const auto& b : p.batches)
    {
        const size_t start = static_cast<size_t>(b.first) * p.rows;
        const double* phi = p.phi + start * ld;
        check(hipMemset(p.dense, 0, b.size * square * sizeof(double)));
        gather<<<b.pairs, threads>>>(p.pairs + b.pair_begin, p.blocks, ld, p.dense);
        check(hipGetLastError());
        blas_check(hipblasDgemmStridedBatched(p.handle, HIPBLAS_OP_N, HIPBLAS_OP_N, ld, p.rows, ld,
                                              &one, p.dense, ld, square, phi, ld, panel,
                                              &zero, p.temp, ld, panel, b.size));
        reduce_density<<<b.size * p.rows, threads>>>(phi, p.temp, ld, p.indices + start, p.mesh);
        check(hipGetLastError());
    }
    check(hipMemcpy(rho, p.mesh, p.points * sizeof(double), hipMemcpyDeviceToHost));
    return;
}
} // namespace HipGrid
} // namespace ModuleGint
