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
__global__ void gather(const Pair* pairs, const double* dm, int pitch, double* dense, bool symmetric)
{
    const Pair p = pairs[blockIdx.x];
    if (symmetric && p.i > p.j)
    {
        return;
    }
    const int start = (p.grid * pitch + p.i) * pitch + p.j;
    for (int k = threadIdx.x; k < p.ni * p.nj; k += blockDim.x)
    {
        const int row = k / p.nj;
        const int col = k % p.nj;
        const int src = (symmetric && p.i == p.j && row < col) ? col * p.nj + row : k;
        const double factor = symmetric && p.i != p.j ? 2.0 : 1.0;
        dense[start + row * pitch + col] = factor * dm[p.offset + src];
    }
    return;
}

constexpr int threads = 256;

// Copy each grid's row-major phi (rows x pitch) into column-major rows x pitch
// storage, so the density GEMM can run as phi^T * D with both operands untransposed.
constexpr int tile = 32;
__global__ void transpose_phi(const double* phi, int rows, int pitch, double* phit)
{
    __shared__ double buffer[tile][tile + 1];
    const size_t panel = static_cast<size_t>(rows) * pitch;
    const double* in = phi + blockIdx.z * panel;
    double* out = phit + blockIdx.z * panel;
    const int j0 = blockIdx.x * tile;
    const int r0 = blockIdx.y * tile;
    for (int y = threadIdx.y; y < tile; y += blockDim.y)
    {
        const int r = r0 + y;
        const int j = j0 + threadIdx.x;
        if (r < rows && j < pitch)
        {
            buffer[y][threadIdx.x] = in[static_cast<size_t>(r) * pitch + j];
        }
    }
    __syncthreads();
    for (int y = threadIdx.y; y < tile; y += blockDim.y)
    {
        const int j = j0 + y;
        const int r = r0 + threadIdx.x;
        if (r < rows && j < pitch)
        {
            out[static_cast<size_t>(j) * rows + r] = buffer[threadIdx.x][y];
        }
    }
    return;
}

// rho(r) += sum_k phit(r, k) * phi_dm(r, k), both column-major rows x pitch per grid.
// threadIdx.x walks grid points (coalesced), threadIdx.y splits the orbital sum.
constexpr int reduce_points = 64;
constexpr int reduce_slices = 16;
__global__ void __launch_bounds__(reduce_points * reduce_slices) reduce_density_t(const double* phit, const double* phi_dm, int rows, int pitch,
                                 const int* points, double* rho)
{
    __shared__ double partial[reduce_slices][reduce_points];
    const size_t panel = static_cast<size_t>(rows) * pitch;
    const int r = blockIdx.x * reduce_points + threadIdx.x;
    const double* a = phit + blockIdx.y * panel;
    const double* b = phi_dm + blockIdx.y * panel;
    double value = 0.0;
    if (r < rows)
    {
        for (int k = threadIdx.y; k < pitch; k += reduce_slices)
        {
            const size_t index = static_cast<size_t>(k) * rows + r;
            value += a[index] * b[index];
        }
    }
    partial[threadIdx.y][threadIdx.x] = value;
    __syncthreads();
    for (int stride = reduce_slices / 2; stride > 0; stride /= 2)
    {
        if (threadIdx.y < stride)
        {
            partial[threadIdx.y][threadIdx.x] += partial[threadIdx.y + stride][threadIdx.x];
        }
        __syncthreads();
    }
    if (threadIdx.y == 0 && r < rows)
    {
        rho[points[blockIdx.y * rows + r]] += partial[0][threadIdx.x];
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
    double* force = nullptr;
    std::vector<int> owners;
    double* phi = nullptr;
    double* temp = nullptr;
    double* phit = nullptr;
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
        (void)hipFree(force);
        (void)hipFree(phi);
        (void)hipFree(temp);
        (void)hipFree(phit);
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
    const size_t elements = grids * panel + batch * (square + 2 * panel) + points + nnr;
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
    if (!reserve(p->phi, grids * panel) || !reserve(p->temp, batch * panel) || !reserve(p->phit, batch * panel)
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

void density(Plan& p, const double* dm, double* rho, bool symmetric)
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
        gather<<<b.pairs, threads>>>(p.pairs + b.pair_begin, p.blocks, ld, p.dense, symmetric);
        check(hipGetLastError());
        // rho_r = phi_r^T D phi_r is evaluated as (phi^T D)_r . phi_r with phi^T stored
        // column-major: on gfx906 this NN GEMM (rows x ld x ld) runs about 3x faster
        // than D * phi (ld x rows x ld).
        transpose_phi<<<dim3((ld + tile - 1) / tile, (p.rows + tile - 1) / tile, b.size), dim3(tile, 8)>>>(
            phi, p.rows, ld, p.phit);
        check(hipGetLastError());
        blas_check(hipblasDgemmStridedBatched(p.handle, HIPBLAS_OP_N, HIPBLAS_OP_N, p.rows, ld, ld,
                                              &one, p.phit, p.rows, panel, p.dense, ld, square,
                                              &zero, p.temp, p.rows, panel, b.size));
        reduce_density_t<<<dim3((p.rows + reduce_points - 1) / reduce_points, b.size),
                           dim3(reduce_points, reduce_slices)>>>(p.phit, p.temp, p.rows, ld,
                                                                 p.indices + start, p.mesh);
        check(hipGetLastError());
    }
    check(hipMemcpy(rho, p.mesh, p.points * sizeof(double), hipMemcpyDeviceToHost));
    return;
}
// Each column belongs to one atom image. Sum in grid order on the
// host, avoiding atomics between translated images of the same atom.
__global__ void reduce_force_columns(const double* product, const double* samples, int pitch, int rows,
                                     size_t stride, double* out)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= pitch) return;
    const int first = (blockIdx.y * rows) * pitch + col;
    for (int axis = 0; axis < 3; ++axis)
    {
        const double* derivative = samples + (axis + 1) * stride;
        double value = 0.;
        for (int i = first; i < first + rows * pitch; i += pitch)
        {
            value += product[i] * derivative[i];
        }
        out[3 * (blockIdx.y * pitch + col) + axis] = 2. * value;
    }
}

bool reserve_force(Plan& p, int& pitch)
{
    p.check_device();
    if (p.force)
    {
        pitch = 0; // Already uploaded for this geometry.
        return true;
    }
    pitch = p.pitch;
    const size_t columns = static_cast<size_t>(pitch) * (p.points / p.rows);
    const size_t elements = columns * (4 * p.rows + 3);
    size_t available = 0;
    size_t total = 0;
    check(hipMemGetInfo(&available, &total));
    if (elements * sizeof(double) > available / 3 || !reserve(p.force, elements)) return false;
    p.owners.resize(columns, -1);
    return true;
}

void upload_force(Plan& p, int first, int grids, const double* values, const int* owners)
{
    const size_t stride = static_cast<size_t>(p.points) * p.pitch;
    const size_t col = static_cast<size_t>(first) * p.pitch;
    const size_t count = static_cast<size_t>(grids) * p.pitch;
    if (!p.force || col + count > p.owners.size()) throw std::out_of_range("HIP force grids");
    std::copy_n(owners, count, p.owners.begin() + col);
    for (int field = 0; field < 4; ++field)
    {
        check(hipMemcpy(p.force + field * stride + col * p.rows, values + field * count * p.rows,
                        count * p.rows * sizeof(double), hipMemcpyHostToDevice));
    }
}

void force(Plan& p, const double* dm, const double* v, double volume, double* result, int atoms)
{
    p.check_device();
    const int ld = p.pitch;
    const int panel = ld * p.rows;
    const int square = ld * ld;
    const size_t stride = static_cast<size_t>(p.points) * ld;
    double* out = p.force + 4 * stride;
    const double one = 1.;
    const double zero = 0.;
    check(hipMemcpy(p.blocks, dm, p.nnr * sizeof(double), hipMemcpyHostToDevice));
    check(hipMemcpy(p.mesh, v, p.points * sizeof(double), hipMemcpyHostToDevice));
    check(hipMemset(out, 0, 3 * p.owners.size() * sizeof(double)));
    for (const Batch& b : p.batches)
    {
        const size_t start = static_cast<size_t>(b.first) * p.rows;
        const double* phi = p.force + start * ld;
        check(hipMemset(p.dense, 0, b.size * square * sizeof(double)));
        gather<<<b.pairs, threads>>>(p.pairs + b.pair_begin, p.blocks, ld, p.dense, false);
        check(hipGetLastError());
        weight<<<b.size * p.rows, threads>>>(phi, p.mesh, p.indices + start, volume, ld, p.phit);
        check(hipGetLastError());
        // Row-major (V * phi) D is D^T (V * phi)^T in column-major BLAS.
        blas_check(hipblasDgemmStridedBatched(p.handle, HIPBLAS_OP_N, HIPBLAS_OP_N, ld, p.rows, ld,
                                              &one, p.dense, ld, square, p.phit, ld, panel,
                                              &zero, p.temp, ld, panel, b.size));
        reduce_force_columns<<<dim3((ld + threads - 1) / threads, b.size), threads>>>(
            p.temp, phi, ld, p.rows, stride, out + 3 * static_cast<size_t>(b.first) * ld);
        check(hipGetLastError());
    }
    std::vector<double> values(p.owners.size() * 3);
    check(hipMemcpy(values.data(), out, values.size() * sizeof(double), hipMemcpyDeviceToHost));
    for (size_t i = 0; i < p.owners.size(); ++i)
    {
        const int atom = p.owners[i];
        if (atom < 0) continue;
        if (atom >= atoms) throw std::out_of_range("HIP force atom index");
        for (int axis = 0; axis < 3; ++axis) result[3 * atom + axis] += values[3 * i + axis];
    }
}
} // namespace HipGrid
} // namespace ModuleGint
