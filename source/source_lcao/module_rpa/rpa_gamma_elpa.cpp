#include "rpa_gamma_elpa.h"
#include <RI/global/Tensor.h>
#include "source_base/module_external/blacs_connector.h"

#include <elpa/elpa.h>
#include <elpa/elpa_configured_options.h>
#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <limits>
#include <string>
#include <vector>

#if !ELPA_WITH_AMD_GPU_VERSION
#error "ENABLE_RPA_ELPA_GPU requires ELPA built with AMD GPU support"
#endif

namespace ModuleRI
{
namespace
{
void check_elpa(int status, const char* what)
{
    if (status != ELPA_OK)
    {
        throw std::runtime_error(std::string("ELPA ") + what + ": " + elpa_strerr(status));
    }
}

void check_hip(hipError_t status)
{
    if (status != hipSuccess)
    {
        throw std::runtime_error(std::string("Gamma overlap: ") + hipGetErrorString(status));
    }
}

void check_blas(hipblasStatus_t status)
{
    if (status != HIPBLAS_STATUS_SUCCESS)
    {
        throw std::runtime_error("Gamma overlap hipBLAS error " + std::to_string(status));
    }
}

struct DeviceBuffer
{
    double* ptr = nullptr;
    explicit DeviceBuffer(std::size_t size)
    {
        check_hip(hipMalloc(reinterpret_cast<void**>(&ptr), size * sizeof(double)));
    }
    ~DeviceBuffer() { static_cast<void>(hipFree(ptr)); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct BlasHandle
{
    hipblasHandle_t handle = nullptr;
    BlasHandle() { check_blas(hipblasCreate(&handle)); }
    ~BlasHandle() { hipblasDestroy(handle); }
    BlasHandle(const BlasHandle&) = delete;
    BlasHandle& operator=(const BlasHandle&) = delete;
};

struct ElpaSolver
{
    elpa_t handle = nullptr;
    int grid = -1;
    ElpaSolver() { check_elpa(elpa_init(ELPA_API_VERSION), "init"); }
    ElpaSolver(const ElpaSolver&) = delete;
    ElpaSolver& operator=(const ElpaSolver&) = delete;
    ~ElpaSolver()
    {
        int status = ELPA_OK;
        if (handle) elpa_deallocate(handle, &status);
        if (grid >= 0) Cblacs_gridexit(grid);
        elpa_uninit(&status);
    }

    void set(const char* name, int value)
    {
        int status = ELPA_OK;
        elpa_set_integer(handle, name, value, &status);
        check_elpa(status, name);
    }

    void setup(int n, int device)
    {
        // The caller restricts this backend to one MPI rank. ELPA needs
        // a Fortran communicator handle even for the 1 x 1 process grid.
        int status = ELPA_OK;
        handle = elpa_allocate(&status);
        check_elpa(status, "allocate");
        if (!handle)
        {
            throw std::runtime_error("Failed to allocate ELPA overlap solver.");
        }
        grid = Csys2blacs_handle(MPI_COMM_SELF);
        char layout = 'R';
        Cblacs_gridinit(&grid, &layout, 1, 1);
        const int comm = MPI_Comm_c2f(MPI_COMM_SELF);
        const int nblk = std::min(64, n);
        set("na", n);
        set("nev", n);
        set("local_nrows", n);
        set("local_ncols", n);
        set("nblk", nblk);
        set("mpi_comm_parent", comm);
        set("process_row", 0);
        set("process_col", 0);
        set("blacs_context", grid);
        check_elpa(elpa_setup(handle), "setup");
        set("solver", ELPA_SOLVER_1STAGE);
        set("amd-gpu", 1);
        set("use_gpu_id", device);
        check_elpa(elpa_setup_gpu(handle), "setup GPU");
    }
};

struct OverlapBlock
{
    int row;
    int col;
    int rows;
    int cols;
    std::complex<double>* data;
};

const std::array<double, 3> gamma = {0, 0, 0};

std::vector<int> offsets(const GammaOverlapMap& map)
{
    std::vector<int> result(1, 0);
    for (std::size_t i = 0; i < map.size(); ++i)
    {
        const auto& shape = map.at(i).at({i, gamma}).shape;
        if (shape.size() != 2 || shape[1] > std::numeric_limits<int>::max() - result.back())
        {
            throw std::runtime_error("Invalid Gamma overlap dimensions.");
        }
        result.push_back(result.back() + shape[1]);
    }
    return result;
}

bool real_blocks(const GammaOverlapMap& map,
                 const std::vector<int>& rows,
                 const std::vector<int>& cols,
                 std::vector<OverlapBlock>& blocks)
{
    for (std::size_t i = 0; i < map.size(); ++i)
    {
        for (std::size_t j = 0; j < map.size(); ++j)
        {
            const auto& tensor = map.at(i).at({j, gamma});
            const int nr = rows[i + 1] - rows[i];
            const int nc = cols[j + 1] - cols[j];
            if (tensor.shape.size() != 2 || tensor.shape[0] != nr || tensor.shape[1] != nc)
            {
                throw std::runtime_error("Inconsistent Gamma overlap block shape.");
            }
            if (!nr || !nc)
            {
                continue;
            }
            const std::size_t count = std::size_t(nr) * nc;
            auto* data = tensor.ptr();
            for (std::size_t k = 0; k < count; ++k)
            {
                if (data[k].imag() != 0.0 || !std::isfinite(data[k].real()))
                {
                    return false;
                }
            }
            blocks.push_back({rows[i], cols[j], nr, nc, data});
        }
    }
    return true;
}

// Copy a column panel between row-major atom blocks and column-major BLAS.
// Each column is read once and can subsequently be overwritten by its result.
void transfer_panel(const std::vector<OverlapBlock>& blocks, double* panel, int ld,
                    int first, int last, bool pack)
{
    for (const auto& b : blocks)
    {
        const int begin = std::max(first, b.col);
        const int end = std::min(last, b.col + b.cols);
        if (begin >= end) continue;
        for (int i = 0; i < b.rows; ++i)
        {
            auto* row = b.data + std::size_t(i) * b.cols;
            for (int j = begin; j < end; ++j)
            {
                auto& value = panel[std::size_t(j - first) * ld + b.row + i];
                if (pack) value = row[j - b.col].real();
                else row[j - b.col] = value;
            }
        }
    }
}
} // namespace

bool project_gamma_elpa(int nproc, int nq, double cutoff, const GammaOverlapMap& small, GammaOverlapMap& cross)
{
    if (nproc != 1 || nq != 1 || small.empty() || small.size() != cross.size()
        || !small.at(0).count({0, gamma}))
    {
        return false;
    }
    const auto rows = offsets(small);
    const auto cols = offsets(cross);
    const int n = rows.back();
    const int full_size = cols.back();
    std::vector<OverlapBlock> ss;
    std::vector<OverlapBlock> sf;
    if (!n || !full_size || !real_blocks(small, rows, rows, ss) || !real_blocks(cross, rows, cols, sf))
    {
        return false;
    }

    const std::size_t square = std::size_t(n) * n;
    const int width = std::min(n, 512);
    const std::size_t panel_size = std::size_t(n) * width;
    std::vector<double> matrix(square);
    transfer_panel(ss, matrix.data(), n, 0, n, true);
    // LAPACK reads Fortran upper from a row-major tensor, i.e. the
    // original lower triangle. Give the identical triangle to ELPA.
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < j; ++i)
        {
            auto& upper = matrix[std::size_t(j) * n + i];
            const auto lower = matrix[std::size_t(i) * n + j];
            if (std::abs(upper - lower) > 1.e-10) return false;
            upper = lower;
        }
    }

    // Finish all fallback checks before touching the HIP runtime.
    int device = 0;
    check_hip(hipGetDevice(&device));
    DeviceBuffer a(square);
    DeviceBuffer vectors(square);
    DeviceBuffer diagonal(n);
    check_hip(hipMemcpy(a.ptr, matrix.data(), square * sizeof(double), hipMemcpyHostToDevice));
    std::vector<double>().swap(matrix);
    {
        ElpaSolver solver;
        solver.setup(n, device);
        int status = ELPA_OK;
        elpa_eigenvectors_double(solver.handle, a.ptr, diagonal.ptr, vectors.ptr, &status);
        check_elpa(status, "standard eigenproblem");
        check_hip(hipDeviceSynchronize());
    }

    // Match Inverse_Matrix::using_syev. Only the spectrum visits the host.
    std::vector<double> weights(n);
    check_hip(hipMemcpy(weights.data(), diagonal.ptr, n * sizeof(double), hipMemcpyDeviceToHost));
    const double largest = std::max(0.0, *std::max_element(weights.begin(), weights.end()));
    const double threshold = largest * cutoff;
    for (auto& value : weights)
    {
        if (!std::isfinite(value)) throw std::runtime_error("Invalid ELPA overlap eigenvalue.");
        value = value > threshold ? std::sqrt(1.0 / value) : 0.0;
    }
    check_hip(hipMemcpy(diagonal.ptr, weights.data(), n * sizeof(double), hipMemcpyHostToDevice));
    BlasHandle blas;
    const double one = 1.0;
    const double zero = 0.0;
    check_blas(hipblasDdgmm(blas.handle, HIPBLAS_SIDE_RIGHT, n, n, vectors.ptr, n, diagonal.ptr, 1, a.ptr, n));
    check_blas(hipblasDgemm(blas.handle, HIPBLAS_OP_N, HIPBLAS_OP_T, n, n, n,
                            &one, a.ptr, n, a.ptr, n, &zero, vectors.ptr, n));

    // Keep the inverse on the device. Reuse A for each small-full panel.
    DeviceBuffer result(panel_size);
    std::vector<double> panel(panel_size);
    for (int col = 0; col < full_size; )
    {
        const int cols = std::min(width, full_size - col);
        const int end = col + cols;
        const std::size_t bytes = std::size_t(n) * cols * sizeof(double);
        transfer_panel(sf, panel.data(), n, col, end, true);
        check_hip(hipMemcpy(a.ptr, panel.data(), bytes, hipMemcpyHostToDevice));
        check_blas(hipblasDgemm(blas.handle, HIPBLAS_OP_N, HIPBLAS_OP_N, n, cols, n,
                                &one, vectors.ptr, n, a.ptr, n, &zero, result.ptr, n));
        check_hip(hipMemcpy(panel.data(), result.ptr, bytes, hipMemcpyDeviceToHost));
        transfer_panel(sf, panel.data(), n, col, end, false);
        col = end;
    }
    return true;
}
} // namespace ModuleRI
