#include "rpa_overlap_solver.h"


#ifdef __MPI
#include "source_base/parallel_comm.h"
#include "source_base/module_external/blacs_connector.h"
#include "source_base/module_external/scalapack_connector.h"
#include <mpi.h>
#endif

#if defined(__ELPA) && defined(__MPI)
#include <elpa/elpa.h>
#include <elpa/elpa_configured_options.h>
#if (defined(__ROCM) && ELPA_WITH_AMD_GPU_VERSION) || (defined(__CUDA) && ELPA_WITH_NVIDIA_GPU_VERSION)
#define ABACUS_RPA_ELPA_GPU
#endif
#endif

#if defined(__DDLA) && defined(__MPI)
#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#endif

#if defined(__ROCM)
#include <hip/hip_runtime_api.h>
#elif defined(__CUDA)
#include <cuda_runtime_api.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

extern "C"
{
    void dsyevd_(const char* jobz,
                 const char* uplo,
                 const int* n,
                 double* a,
                 const int* lda,
                 double* w,
                 double* work,
                 const int* lwork,
                 int* iwork,
                 const int* liwork,
                 int* info);

    void zheevd_(const char* jobz,
                 const char* uplo,
                 const int* n,
                 std::complex<double>* a,
                 const int* lda,
                 double* w,
                 std::complex<double>* work,
                 const int* lwork,
                 double* rwork,
                 const int* lrwork,
                 int* iwork,
                 const int* liwork,
                 int* info);

    void dgemm_(const char* transa,
                const char* transb,
                const int* m,
                const int* n,
                const int* k,
                const double* alpha,
                const double* a,
                const int* lda,
                const double* b,
                const int* ldb,
                const double* beta,
                double* c,
                const int* ldc);

    void zgemm_(const char* transa,
                const char* transb,
                const int* m,
                const int* n,
                const int* k,
                const std::complex<double>* alpha,
                const std::complex<double>* a,
                const int* lda,
                const std::complex<double>* b,
                const int* ldb,
                const std::complex<double>* beta,
                std::complex<double>* c,
                const int* ldc);
}


#ifdef __MPI
extern "C"
{
    void pdsyevd_(const char* jobz,
                  const char* uplo,
                  const int* n,
                  double* a,
                  const int* ia,
                  const int* ja,
                  const int* desca,
                  double* w,
                  double* z,
                  const int* iz,
                  const int* jz,
                  const int* descz,
                  double* work,
                  const int* lwork,
                  int* iwork,
                  const int* liwork,
                  int* info);

    void pzheevd_(const char* jobz,
                  const char* uplo,
                  const int* n,
                  std::complex<double>* a,
                  const int* ia,
                  const int* ja,
                  const int* desca,
                  double* w,
                  std::complex<double>* z,
                  const int* iz,
                  const int* jz,
                  const int* descz,
                  std::complex<double>* work,
                  const int* lwork,
                  double* rwork,
                  const int* lrwork,
                  int* iwork,
                  const int* liwork,
                  int* info);
}
#endif

namespace ModuleRI
{

const char* overlap_backend_name(OverlapSolverBackend backend)
{
    switch (backend)
    {
    case OverlapSolverBackend::Auto:
        return "auto";
    case OverlapSolverBackend::DdlaGpu:
        return "ddla_gpu";
    case OverlapSolverBackend::DdlaCpu:
        return "ddla_cpu";
    case OverlapSolverBackend::ElpaGpu:
        return "elpa_gpu";
    case OverlapSolverBackend::ElpaCpu:
        return "elpa_cpu";
    case OverlapSolverBackend::Scalapack:
        return "scalapack";
    case OverlapSolverBackend::Lapack:
        return "lapack";
    }
    return "auto";
}

OverlapSolverBackend parse_overlap_backend(const char* env_value)
{
    if (!env_value || env_value[0] == 0)
    {
        return OverlapSolverBackend::Auto;
    }
    std::string s(env_value);
    for (char& c : s)
    {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (s == "auto") return OverlapSolverBackend::Auto;
    if (s == "ddla" || s == "ddla_gpu") return OverlapSolverBackend::DdlaGpu;
    if (s == "ddla_cpu") return OverlapSolverBackend::DdlaCpu;
    if (s == "elpa" || s == "elpa_gpu") return OverlapSolverBackend::ElpaGpu;
    if (s == "elpa_cpu") return OverlapSolverBackend::ElpaCpu;
    if (s == "scalapack") return OverlapSolverBackend::Scalapack;
    if (s == "lapack" || s == "cpu_local") return OverlapSolverBackend::Lapack;
    throw std::invalid_argument("Unknown ABACUS_RPA_OVERLAP_BACKEND value: " + std::string(env_value));
}

namespace
{
using Complex = std::complex<double>;

inline double to_scalar_real(const Complex& v) { return v.real(); }
inline Complex to_scalar_complex(const Complex& v) { return v; }

template <typename Scalar>
inline Scalar from_complex(const Complex& v);

template <>
inline double from_complex<double>(const Complex& v)
{
    return v.real();
}

template <>
inline Complex from_complex<Complex>(const Complex& v)
{
    return v;
}

template <typename Scalar>
inline Complex to_complex(const Scalar& v);

template <>
inline Complex to_complex<double>(const double& v)
{
    return Complex(v, 0.0);
}

template <>
inline Complex to_complex<Complex>(const Complex& v)
{
    return v;
}

void invert_local_lapack(int n,
                         const std::vector<OverlapBlockView>& blocks,
                         double cutoff,
                         double& hermitian_defect)
{
    const std::size_t un = static_cast<std::size_t>(n);
    // Column-major dense matrix A(i, j) = a_col[j * un + i]
    std::vector<Complex> a_col(un * un, Complex(0.0, 0.0));
    double max_imag = 0.0;
    for (const auto& b : blocks)
    {
        for (int i = 0; i < b.rows; ++i)
        {
            const auto* src = b.data + static_cast<std::size_t>(i) * b.cols;
            for (int j = 0; j < b.cols; ++j)
            {
                const Complex v = src[j];
                max_imag = std::max(max_imag, std::abs(v.imag()));
                a_col[static_cast<std::size_t>(b.col + j) * un + static_cast<std::size_t>(b.row + i)] = v;
            }
        }
    }
    double defect = 0.0;
    for (int i = 0; i < n; ++i)
    {
        for (int j = i; j < n; ++j)
        {
            const Complex a_ij = a_col[static_cast<std::size_t>(j) * un + i];
            const Complex a_ji = a_col[static_cast<std::size_t>(i) * un + j];
            defect = std::max(defect, std::abs(a_ij - std::conj(a_ji)));
        }
    }
    hermitian_defect = defect;

    const char jobz = 'V';
    const char uplo = 'U';
    std::vector<double> w(un, 0.0);
    int info = 0;

    if (max_imag <= 1e-12)
    {
        std::vector<double> a_real(un * un, 0.0);
        for (std::size_t k = 0; k < un * un; ++k) a_real[k] = a_col[k].real();
        double wkopt = 0.0;
        int iwkopt = 0;
        int lwork = -1, liwork = -1;
        dsyevd_(&jobz, &uplo, &n, a_real.data(), &n, w.data(), &wkopt, &lwork, &iwkopt, &liwork, &info);
        if (info != 0) throw std::runtime_error("LAPACK dsyevd workspace query failed, info=" + std::to_string(info));
        lwork = std::max(1, static_cast<int>(wkopt) + 1);
        liwork = std::max(1, iwkopt);
        std::vector<double> work(static_cast<std::size_t>(lwork));
        std::vector<int> iwork(static_cast<std::size_t>(liwork));
        dsyevd_(&jobz, &uplo, &n, a_real.data(), &n, w.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
        if (info != 0) throw std::runtime_error("LAPACK dsyevd failed, info=" + std::to_string(info));

        const double max_ev = w.empty() ? 0.0 : w.back();
        const double threshold = max_ev * cutoff;
        std::vector<double> z_scaled(un * un, 0.0);
        for (int j = 0; j < n; ++j)
        {
            const double scale = (w[j] > threshold && w[j] > 0.0) ? (1.0 / w[j]) : 0.0;
            if (scale != 0.0)
            {
                const double* src_col = a_real.data() + static_cast<std::size_t>(j) * un;
                double* dst_col = z_scaled.data() + static_cast<std::size_t>(j) * un;
                for (int i = 0; i < n; ++i) dst_col[i] = src_col[i] * scale;
            }
        }
        std::vector<double> inv_real(un * un, 0.0);
        const char transa = 'N', transb = 'T';
        const double alpha = 1.0, beta = 0.0;
        dgemm_(&transa, &transb, &n, &n, &n, &alpha, z_scaled.data(), &n, a_real.data(), &n, &beta, inv_real.data(), &n);

        for (const auto& b : blocks)
        {
            for (int i = 0; i < b.rows; ++i)
            {
                auto* dst = b.data + static_cast<std::size_t>(i) * b.cols;
                for (int j = 0; j < b.cols; ++j)
                {
                    const int gi = b.row + i;
                    const int gj = b.col + j;
                    const double val = (gi <= gj)
                        ? inv_real[static_cast<std::size_t>(gj) * un + gi]
                        : inv_real[static_cast<std::size_t>(gi) * un + gj];
                    dst[j] = Complex(val, 0.0);
                }
            }
        }
    }
    else
    {
        Complex wkopt(0.0, 0.0);
        double rwkopt = 0.0;
        int iwkopt = 0;
        int lwork = -1, lrwork = -1, liwork = -1;
        zheevd_(&jobz, &uplo, &n, a_col.data(), &n, w.data(), &wkopt, &lwork, &rwkopt, &lrwork, &iwkopt, &liwork, &info);
        if (info != 0) throw std::runtime_error("LAPACK zheevd workspace query failed, info=" + std::to_string(info));
        lwork = std::max(1, static_cast<int>(wkopt.real()) + 1);
        lrwork = std::max(1, static_cast<int>(rwkopt) + 1);
        liwork = std::max(1, iwkopt);
        std::vector<Complex> work(static_cast<std::size_t>(lwork));
        std::vector<double> rwork(static_cast<std::size_t>(lrwork));
        std::vector<int> iwork(static_cast<std::size_t>(liwork));
        zheevd_(&jobz, &uplo, &n, a_col.data(), &n, w.data(), work.data(), &lwork, rwork.data(), &lrwork, iwork.data(), &liwork, &info);
        if (info != 0) throw std::runtime_error("LAPACK zheevd failed, info=" + std::to_string(info));

        const double max_ev = w.empty() ? 0.0 : w.back();
        const double threshold = max_ev * cutoff;
        std::vector<Complex> z_scaled(un * un, Complex(0.0, 0.0));
        for (int j = 0; j < n; ++j)
        {
            const double scale = (w[j] > threshold && w[j] > 0.0) ? (1.0 / w[j]) : 0.0;
            if (scale != 0.0)
            {
                const Complex* src_col = a_col.data() + static_cast<std::size_t>(j) * un;
                Complex* dst_col = z_scaled.data() + static_cast<std::size_t>(j) * un;
                for (int i = 0; i < n; ++i) dst_col[i] = src_col[i] * scale;
            }
        }
        std::vector<Complex> inv_c(un * un, Complex(0.0, 0.0));
        const char transa = 'N', transb = 'C';
        const Complex alpha(1.0, 0.0), beta(0.0, 0.0);
        zgemm_(&transa, &transb, &n, &n, &n, &alpha, z_scaled.data(), &n, a_col.data(), &n, &beta, inv_c.data(), &n);

        for (const auto& b : blocks)
        {
            for (int i = 0; i < b.rows; ++i)
            {
                auto* dst = b.data + static_cast<std::size_t>(i) * b.cols;
                for (int j = 0; j < b.cols; ++j)
                {
                    const int gi = b.row + i;
                    const int gj = b.col + j;
                    dst[j] = (gi <= gj)
                        ? inv_c[static_cast<std::size_t>(gj) * un + gi]
                        : std::conj(inv_c[static_cast<std::size_t>(gi) * un + gj]);
                }
            }
        }
    }
}

#ifdef __MPI

} // namespace

BlacsGrid2D::BlacsGrid2D(int n_in, MPI_Comm comm_in) : comm(comm_in), n(n_in)
{
    const MPICommGroup group(comm);
    nproc = group.gsize;
    rank = group.grank;
    nprow = static_cast<int>(std::floor(std::sqrt(static_cast<double>(nproc))));
    while (nprow > 1 && (nproc % nprow) != 0)
    {
        --nprow;
    }
    npcol = nproc / nprow;

    ictxt = Csys2blacs_handle(comm);
    char layout = 'R';
    Cblacs_gridinit(&ictxt, &layout, nprow, npcol);
    Cblacs_gridinfo(ictxt, &nprow, &npcol, &myprow, &mypcol);

    // ELPA needs data in every process row and column
    nb = std::min(64, std::max(1, n / std::max(nprow, npcol)));
    const int izero = 0;
    nrows_loc = numroc_(&n, &nb, &myprow, &izero, &nprow);
    ncols_loc = numroc_(&n, &nb, &mypcol, &izero, &npcol);
    lld = std::max(1, nrows_loc);
    int info = 0;
    descinit_(desc, &n, &n, &nb, &nb, &izero, &izero, &ictxt, &lld, &info);
    if (info != 0)
    {
        throw std::runtime_error("descinit_ failed in RPA overlap solver, info=" + std::to_string(info));
    }
}

BlacsGrid2D::~BlacsGrid2D()
{
    if (ictxt >= 0)
    {
        Cblacs_gridexit(ictxt);
    }
}

namespace
{
bool check_gpu_one_rank_per_device(MPI_Comm comm, int& device_id)
{
    device_id = 0;
#if defined(__ROCM) || defined(__CUDA)
    int ndev = 0;
#if defined(__ROCM)
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev <= 0)
    {
        ndev = 0;
    }
#elif defined(__CUDA)
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0)
    {
        ndev = 0;
    }
#endif
    MPI_Comm shm_comm = MPI_COMM_NULL;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm_comm);
    int local_rank = 0;
    int local_size = 1;
    if (shm_comm != MPI_COMM_NULL)
    {
        MPI_Comm_rank(shm_comm, &local_rank);
        MPI_Comm_size(shm_comm, &local_size);
        MPI_Comm_free(&shm_comm);
    }
    int ok = (ndev > 0 && local_size <= ndev) ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm);
    if (!ok)
    {
        return false;
    }
    device_id = local_rank % ndev;
#if defined(__ROCM)
    (void)hipSetDevice(device_id);
#elif defined(__CUDA)
    (void)cudaSetDevice(device_id);
#endif
    return true;
#else
    (void)comm;
    return false;
#endif
}

bool is_matrix_real(const std::vector<OverlapBlockView>& blocks, double tol = 1e-12)
{
    double max_im = 0.0;
    for (const auto& b : blocks)
    {
        const std::size_t sz = static_cast<std::size_t>(b.rows) * b.cols;
        for (std::size_t k = 0; k < sz; ++k)
        {
            const double im = std::abs(b.data[k].imag());
            if (im > max_im) max_im = im;
        }
    }
    return max_im <= tol;
}

double compute_hermitian_defect(const std::vector<OverlapBlockView>& blocks)
{
    // Fast lookup by (row, col) block origin
    std::vector<const OverlapBlockView*> sorted;
    sorted.reserve(blocks.size());
    for (const auto& b : blocks) sorted.push_back(&b);
    auto cmp = [](const OverlapBlockView* a, const OverlapBlockView* b)
    {
        if (a->row != b->row) return a->row < b->row;
        return a->col < b->col;
    };
    std::sort(sorted.begin(), sorted.end(), cmp);

    double defect = 0.0;
    for (const auto* b : sorted)
    {
        if (b->row > b->col) continue;
        if (b->row == b->col)
        {
            for (int i = 0; i < b->rows; ++i)
            {
                for (int j = i; j < b->cols; ++j)
                {
                    const auto v1 = b->data[static_cast<std::size_t>(i) * b->cols + j];
                    const auto v2 = b->data[static_cast<std::size_t>(j) * b->cols + i];
                    defect = std::max(defect, std::abs(v1 - std::conj(v2)));
                }
            }
        }
        else
        {
            OverlapBlockView key{b->col, b->row, 0, 0, nullptr};
            auto it = std::lower_bound(sorted.begin(), sorted.end(), &key, cmp);
            if (it != sorted.end() && (*it)->row == b->col && (*it)->col == b->row)
            {
                const auto* bt = *it;
                for (int i = 0; i < b->rows; ++i)
                {
                    for (int j = 0; j < b->cols; ++j)
                    {
                        const auto v1 = b->data[static_cast<std::size_t>(i) * b->cols + j];
                        const auto v2 = bt->data[static_cast<std::size_t>(j) * bt->cols + i];
                        defect = std::max(defect, std::abs(v1 - std::conj(v2)));
                    }
                }
            }
        }
    }
    return defect;
}

template <typename Scalar>
void scatter_blocks_to_2d(const BlacsGrid2D& grid,
                          const std::vector<OverlapBlockView>& blocks,
                          std::vector<Scalar>& a_loc)
{
    const std::size_t storage = static_cast<std::size_t>(grid.lld) * std::max(1, grid.ncols_loc);
    a_loc.assign(storage, Scalar(0));
    if (grid.nrows_loc == 0 || grid.ncols_loc == 0) return;

    std::vector<int> row_map;
    std::vector<int> col_map;
    for (const auto& b : blocks)
    {
        row_map.resize(b.rows);
        bool any_row = false;
        for (int i = 0; i < b.rows; ++i)
        {
            const int lr = grid.global_to_local_row(b.row + i);
            row_map[i] = lr;
            if (lr >= 0) any_row = true;
        }
        if (!any_row) continue;

        col_map.resize(b.cols);
        bool any_col = false;
        for (int j = 0; j < b.cols; ++j)
        {
            const int lc = grid.global_to_local_col(b.col + j);
            col_map[j] = lc;
            if (lc >= 0) any_col = true;
        }
        if (!any_col) continue;

        for (int i = 0; i < b.rows; ++i)
        {
            const int lr = row_map[i];
            if (lr < 0) continue;
            const auto* src_row = b.data + static_cast<std::size_t>(i) * b.cols;
            for (int j = 0; j < b.cols; ++j)
            {
                const int lc = col_map[j];
                if (lc < 0) continue;
                a_loc[static_cast<std::size_t>(lc) * grid.lld + lr] = from_complex<Scalar>(src_row[j]);
            }
        }
    }
}

template <typename Scalar>
void scale_eigenvector_columns(const BlacsGrid2D& grid,
                               const std::vector<double>& w,
                               double cutoff,
                               const std::vector<Scalar>& z_loc,
                               std::vector<Scalar>& z_scaled_loc)
{
    const double max_w = *std::max_element(w.begin(), w.end());
    const double thresh = max_w * cutoff;
    z_scaled_loc.resize(z_loc.size());
    if (grid.nrows_loc == 0 || grid.ncols_loc == 0) return;

#pragma omp parallel for schedule(static) if (grid.ncols_loc >= 16)
    for (int lc = 0; lc < grid.ncols_loc; ++lc)
    {
        const int gc = grid.local_to_global_col(lc);
        const double eig = w[gc];
        const double inv_eig = (eig > thresh) ? (1.0 / eig) : 0.0;
        const Scalar* src = z_loc.data() + static_cast<std::size_t>(lc) * grid.lld;
        Scalar* dst = z_scaled_loc.data() + static_cast<std::size_t>(lc) * grid.lld;
        if (inv_eig == 0.0)
        {
            std::fill_n(dst, grid.nrows_loc, Scalar(0));
        }
        else
        {
            for (int lr = 0; lr < grid.nrows_loc; ++lr)
            {
                dst[lr] = src[lr] * inv_eig;
            }
        }
    }
}

template <typename Scalar>
void scalapack_gemm_zzh(const BlacsGrid2D& grid,
                        const std::vector<Scalar>& z_scaled_loc,
                        const std::vector<Scalar>& z_loc,
                        std::vector<Scalar>& c_loc);

template <>
void scalapack_gemm_zzh<double>(const BlacsGrid2D& grid,
                                const std::vector<double>& z_scaled_loc,
                                const std::vector<double>& z_loc,
                                std::vector<double>& c_loc)
{
    c_loc.assign(static_cast<std::size_t>(grid.lld) * std::max(1, grid.ncols_loc), 0.0);
    const char transa = 'N';
    const char transb = 'T';
    const int ione = 1;
    const double alpha = 1.0;
    const double beta = 0.0;
    pdgemm_(&transa,
            &transb,
            &grid.n,
            &grid.n,
            &grid.n,
            &alpha,
            const_cast<double*>(z_scaled_loc.data()),
            &ione,
            &ione,
            const_cast<int*>(grid.desc),
            const_cast<double*>(z_loc.data()),
            &ione,
            &ione,
            const_cast<int*>(grid.desc),
            &beta,
            c_loc.data(),
            &ione,
            &ione,
            const_cast<int*>(grid.desc));
}

template <>
void scalapack_gemm_zzh<Complex>(const BlacsGrid2D& grid,
                                 const std::vector<Complex>& z_scaled_loc,
                                 const std::vector<Complex>& z_loc,
                                 std::vector<Complex>& c_loc)
{
    c_loc.assign(static_cast<std::size_t>(grid.lld) * std::max(1, grid.ncols_loc), Complex(0.0, 0.0));
    const char transa = 'N';
    const char transb = 'C';
    const int ione = 1;
    const Complex alpha(1.0, 0.0);
    const Complex beta(0.0, 0.0);
    pzgemm_(&transa,
            &transb,
            &grid.n,
            &grid.n,
            &grid.n,
            &alpha,
            const_cast<Complex*>(z_scaled_loc.data()),
            &ione,
            &ione,
            const_cast<int*>(grid.desc),
            const_cast<Complex*>(z_loc.data()),
            &ione,
            &ione,
            const_cast<int*>(grid.desc),
            &beta,
            c_loc.data(),
            &ione,
            &ione,
            const_cast<int*>(grid.desc));
}

template <typename Scalar>
void scalapack_syevd(const BlacsGrid2D& grid,
                     std::vector<Scalar>& a_loc,
                     std::vector<double>& w,
                     std::vector<Scalar>& z_loc);

template <>
void scalapack_syevd<double>(const BlacsGrid2D& grid,
                             std::vector<double>& a_loc,
                             std::vector<double>& w,
                             std::vector<double>& z_loc)
{
    const char jobz = 'V';
    const char uplo = 'U';
    const int ione = 1;
    w.resize(grid.n);
    z_loc.resize(a_loc.size());
    double work_q = 0.0;
    int iwork_q = 0;
    int lwork = -1;
    int liwork = -1;
    int info = 0;
    pdsyevd_(&jobz,
             &uplo,
             &grid.n,
             a_loc.data(),
             &ione,
             &ione,
             grid.desc,
             w.data(),
             z_loc.data(),
             &ione,
             &ione,
             grid.desc,
             &work_q,
             &lwork,
             &iwork_q,
             &liwork,
             &info);
    if (info != 0)
    {
        throw std::runtime_error("ScaLAPACK pdsyevd workspace query failed, info=" + std::to_string(info));
    }
    lwork = std::max(1, static_cast<int>(work_q) + 1024);
    liwork = std::max(1, iwork_q + 256);
    std::vector<double> work(lwork);
    std::vector<int> iwork(liwork);
    pdsyevd_(&jobz,
             &uplo,
             &grid.n,
             a_loc.data(),
             &ione,
             &ione,
             grid.desc,
             w.data(),
             z_loc.data(),
             &ione,
             &ione,
             grid.desc,
             work.data(),
             &lwork,
             iwork.data(),
             &liwork,
             &info);
    if (info != 0)
    {
        throw std::runtime_error("ScaLAPACK pdsyevd failed, info=" + std::to_string(info));
    }
}

template <>
void scalapack_syevd<Complex>(const BlacsGrid2D& grid,
                              std::vector<Complex>& a_loc,
                              std::vector<double>& w,
                              std::vector<Complex>& z_loc)
{
    const char jobz = 'V';
    const char uplo = 'U';
    const int ione = 1;
    w.resize(grid.n);
    z_loc.resize(a_loc.size());
    Complex work_q(0.0, 0.0);
    double rwork_q = 0.0;
    int iwork_q = 0;
    int lwork = -1;
    int lrwork = -1;
    int liwork = -1;
    int info = 0;
    pzheevd_(&jobz,
             &uplo,
             &grid.n,
             a_loc.data(),
             &ione,
             &ione,
             grid.desc,
             w.data(),
             z_loc.data(),
             &ione,
             &ione,
             grid.desc,
             &work_q,
             &lwork,
             &rwork_q,
             &lrwork,
             &iwork_q,
             &liwork,
             &info);
    if (info != 0)
    {
        throw std::runtime_error("ScaLAPACK pzheevd workspace query failed, info=" + std::to_string(info));
    }
    lwork = std::max(1, static_cast<int>(work_q.real()) + 1024);
    lrwork = std::max(1, static_cast<int>(rwork_q) + 1024);
    liwork = std::max(1, iwork_q + 256);
    std::vector<Complex> work(lwork);
    std::vector<double> rwork(lrwork);
    std::vector<int> iwork(liwork);
    pzheevd_(&jobz,
             &uplo,
             &grid.n,
             a_loc.data(),
             &ione,
             &ione,
             grid.desc,
             w.data(),
             z_loc.data(),
             &ione,
             &ione,
             grid.desc,
             work.data(),
             &lwork,
             rwork.data(),
             &lrwork,
             iwork.data(),
             &liwork,
             &info);
    if (info != 0)
    {
        throw std::runtime_error("ScaLAPACK pzheevd failed, info=" + std::to_string(info));
    }
}

#if defined(__ELPA)
template <typename Scalar>
void solve_with_elpa(const BlacsGrid2D& grid,
                     bool use_gpu,
                     int device_id,
                     double cutoff,
                     std::vector<Scalar>& a_loc,
                     std::vector<Scalar>& c_loc)
{
    int err = ELPA_OK;
    if (elpa_init(ELPA_API_VERSION) != ELPA_OK)
    {
        throw std::runtime_error("ELPA initialization failed in RPA overlap solver");
    }
    elpa_t handle = elpa_allocate(&err);
    if (err != ELPA_OK || !handle)
    {
        elpa_uninit(&err);
        throw std::runtime_error("ELPA allocation failed in RPA overlap solver");
    }
    struct ElpaGuard
    {
        elpa_t h;
        ~ElpaGuard()
        {
            int e = ELPA_OK;
            if (h) elpa_deallocate(h, &e);
            elpa_uninit(&e);
        }
    } guard{handle};

    auto set_int = [&](const char* key, int val)
    {
        int e = ELPA_OK;
        elpa_set_integer(handle, key, val, &e);
        if (e != ELPA_OK)
        {
            throw std::runtime_error(std::string("ELPA set ") + key + " failed: " + elpa_strerr(e));
        }
    };

    set_int("na", grid.n);
    set_int("nev", grid.n);
    set_int("local_nrows", grid.nrows_loc);
    set_int("local_ncols", grid.ncols_loc);
    set_int("nblk", grid.nb);
    set_int("mpi_comm_parent", MPI_Comm_c2f(grid.comm));
    set_int("process_row", grid.myprow);
    set_int("process_col", grid.mypcol);
    set_int("blacs_context", grid.ictxt);
#ifdef _OPENMP
    {
        int e = ELPA_OK;
        elpa_set_integer(handle, "omp_threads", omp_get_max_threads(), &e);
    }
#endif
    if (elpa_setup(handle) != ELPA_OK)
    {
        throw std::runtime_error("ELPA setup failed in RPA overlap solver");
    }
    set_int("solver", ELPA_SOLVER_1STAGE);

    if (use_gpu)
    {
#if defined(__ROCM)
        set_int("amd-gpu", 1);
#elif defined(__CUDA)
        set_int("nvidia-gpu", 1);
#else
        throw std::runtime_error("ELPA GPU requested in a non-GPU ABACUS build");
#endif
        int e = ELPA_OK;
        elpa_set_integer(handle, "use_gpu_id", device_id, &e);
        if (elpa_setup_gpu(handle) != ELPA_OK)
        {
            throw std::runtime_error("ELPA elpa_setup_gpu failed in RPA overlap solver");
        }
    }

    std::vector<double> w(grid.n, 0.0);
    std::vector<Scalar> z_loc(a_loc.size(), Scalar(0));
    elpa_eigenvectors(handle, a_loc.data(), w.data(), z_loc.data(), &err);
    if (err != ELPA_OK)
    {
        throw std::runtime_error(std::string("ELPA elpa_eigenvectors failed: ") + elpa_strerr(err));
    }

    std::vector<Scalar> z_scaled_loc;
    scale_eigenvector_columns(grid, w, cutoff, z_loc, z_scaled_loc);
    scalapack_gemm_zzh(grid, z_scaled_loc, z_loc, c_loc);
}
#endif // __ELPA

#if defined(__DDLA)
// LibDDLA handle on the process grid of the solver.
struct DdlaSession
{
    ddla::DdlaHandle_t handle = nullptr;

    DdlaSession(const BlacsGrid2D& grid, const bool use_gpu)
    {
        const ddla::DdlaBackend backend = use_gpu ? ddla::DdlaBackend::GPU : ddla::DdlaBackend::CPU;
        if (!ddla::ddlaBackendAvailable(backend))
        {
            throw std::runtime_error("Requested LibDDLA backend is not available in this build");
        }
        ddla::DDLA_CHECK(ddla::ddlaInit(handle, backend));
        ddla::DDLA_CHECK(ddla::ddlaSet(handle, grid.comm, grid.nprow, grid.npcol, 'R'));
    }
    DdlaSession(const DdlaSession&) = delete;
    DdlaSession& operator=(const DdlaSession&) = delete;
    ~DdlaSession() { ddla::ddlaDestroy(handle); }
};

template <typename Scalar>
void solve_with_ddla(const BlacsGrid2D& grid,
                     bool use_gpu,
                     double cutoff,
                     std::vector<Scalar>& a_loc,
                     std::vector<Scalar>& c_loc)
{
    const DdlaSession session(grid, use_gpu);
    ddla::DdlaHandle_t handle = session.handle;

    const std::size_t storage = static_cast<std::size_t>(grid.lld) * std::max(1, grid.ncols_loc);
    const std::size_t pitch = static_cast<std::size_t>(grid.lld) * sizeof(Scalar);
    const std::size_t width = static_cast<std::size_t>(grid.nrows_loc) * sizeof(Scalar);

    ddla::vector<Scalar> a_dev(handle, storage);
    ddla::vector<Scalar> z_dev(handle, storage);
    if (grid.nrows_loc > 0 && grid.ncols_loc > 0)
    {
        ddla::DDLA_CHECK(ddla::ddlaMemcpy2D(handle, a_dev.data(), pitch, a_loc.data(), pitch, width, grid.ncols_loc));
    }

    std::vector<double> w(grid.n, 0.0);
    int info = 0;
    ddla::pheevd(handle, 'V', 'U', grid.n, grid.n, a_dev.data(), grid.desc, w.data(), z_dev.data(), grid.desc, info);
    if (info != 0)
    {
        throw std::runtime_error("LibDDLA pheevd failed in RPA overlap solver, info=" + std::to_string(info));
    }

    std::vector<Scalar> z_loc(storage, Scalar(0));
    if (grid.nrows_loc > 0 && grid.ncols_loc > 0)
    {
        ddla::DDLA_CHECK(ddla::ddlaMemcpy2D(handle, z_loc.data(), pitch, z_dev.data(), pitch, width, grid.ncols_loc));
    }
    ddla::DDLA_CHECK(ddla::ddlaSynchronize(handle));

    std::vector<Scalar> z_scaled_loc;
    scale_eigenvector_columns(grid, w, cutoff, z_loc, z_scaled_loc);
    if (grid.nrows_loc > 0 && grid.ncols_loc > 0)
    {
        ddla::DDLA_CHECK(
            ddla::ddlaMemcpy2D(handle, a_dev.data(), pitch, z_scaled_loc.data(), pitch, width, grid.ncols_loc));
    }

    ddla::vector<Scalar> c_dev(handle, storage);
    constexpr char trans_adj = std::is_same<Scalar, double>::value ? 'T' : 'C';
    ddla::pgemm(handle,
                'N',
                trans_adj,
                grid.n,
                grid.n,
                grid.n,
                Scalar(1),
                a_dev.data(),
                grid.desc,
                z_dev.data(),
                grid.desc,
                Scalar(0),
                c_dev.data(),
                grid.desc);

    c_loc.assign(storage, Scalar(0));
    if (grid.nrows_loc > 0 && grid.ncols_loc > 0)
    {
        ddla::DDLA_CHECK(ddla::ddlaMemcpy2D(handle, c_loc.data(), pitch, c_dev.data(), pitch, width, grid.ncols_loc));
    }
    ddla::DDLA_CHECK(ddla::ddlaSynchronize(handle));
}
#endif // __DDLA

template <typename Scalar>
void gather_2d_to_blocks(const BlacsGrid2D& grid,
                         const std::vector<Scalar>& c_loc,
                         const std::vector<OverlapBlockView>& blocks)
{
    std::size_t total_elems = 0;
    for (const auto& b : blocks)
    {
        total_elems += static_cast<std::size_t>(b.rows) * b.cols;
    }

    constexpr std::size_t kDoublesPerElem = std::is_same<Scalar, double>::value ? 1 : 2;
    std::vector<double> flat(total_elems * kDoublesPerElem, 0.0);

    std::vector<int> row_map;
    std::vector<int> col_map;
    std::size_t offset = 0;
    for (const auto& b : blocks)
    {
        const std::size_t bsz = static_cast<std::size_t>(b.rows) * b.cols;
        if (grid.nrows_loc > 0 && grid.ncols_loc > 0)
        {
            row_map.resize(b.rows);
            bool any_row = false;
            for (int i = 0; i < b.rows; ++i)
            {
                const int lr = grid.global_to_local_row(b.row + i);
                row_map[i] = lr;
                if (lr >= 0) any_row = true;
            }
            if (any_row)
            {
                col_map.resize(b.cols);
                bool any_col = false;
                for (int j = 0; j < b.cols; ++j)
                {
                    const int lc = grid.global_to_local_col(b.col + j);
                    col_map[j] = lc;
                    if (lc >= 0) any_col = true;
                }
                if (any_col)
                {
                    for (int i = 0; i < b.rows; ++i)
                    {
                        const int lr = row_map[i];
                        if (lr < 0) continue;
                        const std::size_t row_off = offset + static_cast<std::size_t>(i) * b.cols;
                        for (int j = 0; j < b.cols; ++j)
                        {
                            const int lc = col_map[j];
                            if (lc < 0) continue;
                            const Scalar val = c_loc[static_cast<std::size_t>(lc) * grid.lld + lr];
                            if constexpr (std::is_same<Scalar, double>::value)
                            {
                                flat[row_off + j] = val;
                            }
                            else
                            {
                                flat[(row_off + j) * 2] = val.real();
                                flat[(row_off + j) * 2 + 1] = val.imag();
                            }
                        }
                    }
                }
            }
        }
        offset += bsz;
    }

    if (grid.nproc > 1)
    {
        const std::size_t total_doubles = flat.size();
        constexpr std::size_t kChunk = static_cast<std::size_t>(1) << 27; // ~1 GB per chunk
        for (std::size_t pos = 0; pos < total_doubles; pos += kChunk)
        {
            const int cnt = static_cast<int>(std::min(kChunk, total_doubles - pos));
            MPI_Allreduce(MPI_IN_PLACE, flat.data() + pos, cnt, MPI_DOUBLE, MPI_SUM, grid.comm);
        }
    }

    offset = 0;
    for (const auto& b : blocks)
    {
        const std::size_t bsz = static_cast<std::size_t>(b.rows) * b.cols;
        if constexpr (std::is_same<Scalar, double>::value)
        {
            for (std::size_t k = 0; k < bsz; ++k)
            {
                b.data[k] = Complex(flat[offset + k], 0.0);
            }
        }
        else
        {
            for (std::size_t k = 0; k < bsz; ++k)
            {
                b.data[k] = Complex(flat[(offset + k) * 2], flat[(offset + k) * 2 + 1]);
            }
        }
        offset += bsz;
    }
}

OverlapSolverBackend resolve_backend(OverlapSolverBackend requested, MPI_Comm comm, int n, int& device_id)
{
    device_id = 0;
    if (requested == OverlapSolverBackend::Lapack)
    {
        return OverlapSolverBackend::Lapack;
    }

    const bool gpu_ok = check_gpu_one_rank_per_device(comm, device_id);

    if (requested == OverlapSolverBackend::Auto)
    {
        // Keep tiny matrices local to avoid BLACS/MPI setup overhead.
        if (n < 256)
        {
            return OverlapSolverBackend::Lapack;
        }
#if defined(__DDLA)
        if (gpu_ok && ddla::ddlaBackendAvailable(ddla::DdlaBackend::GPU))
        {
            return OverlapSolverBackend::DdlaGpu;
        }
#endif
#if defined(ABACUS_RPA_ELPA_GPU)
        if (gpu_ok)
        {
            return OverlapSolverBackend::ElpaGpu;
        }
#endif
#if defined(__ELPA)
        return OverlapSolverBackend::ElpaCpu;
#elif defined(__DDLA)
        if (ddla::ddlaBackendAvailable(ddla::DdlaBackend::CPU))
        {
            return OverlapSolverBackend::DdlaCpu;
        }
#endif
        return OverlapSolverBackend::Scalapack;
    }

    if (requested == OverlapSolverBackend::DdlaGpu)
    {
#if defined(__DDLA)
        if (gpu_ok && ddla::ddlaBackendAvailable(ddla::DdlaBackend::GPU))
        {
            return OverlapSolverBackend::DdlaGpu;
        }
#endif
        throw std::runtime_error("ABACUS_RPA_OVERLAP_BACKEND=ddla_gpu requested, but GPU LibDDLA is unavailable");
    }
    if (requested == OverlapSolverBackend::DdlaCpu)
    {
#if defined(__DDLA)
        if (ddla::ddlaBackendAvailable(ddla::DdlaBackend::CPU))
        {
            return OverlapSolverBackend::DdlaCpu;
        }
#endif
        throw std::runtime_error("ABACUS_RPA_OVERLAP_BACKEND=ddla_cpu requested, but CPU LibDDLA is unavailable");
    }
    if (requested == OverlapSolverBackend::ElpaGpu)
    {
#if defined(ABACUS_RPA_ELPA_GPU)
        if (gpu_ok)
        {
            return OverlapSolverBackend::ElpaGpu;
        }
#endif
        throw std::runtime_error("ABACUS_RPA_OVERLAP_BACKEND=elpa_gpu requested, but GPU ELPA is unavailable");
    }
    if (requested == OverlapSolverBackend::ElpaCpu)
    {
#if defined(__ELPA)
        return OverlapSolverBackend::ElpaCpu;
#endif
        throw std::runtime_error("ABACUS_RPA_OVERLAP_BACKEND=elpa_cpu requested, but ELPA is not enabled");
    }
    return OverlapSolverBackend::Scalapack;
}

template <typename Scalar>
void invert_distributed(const BlacsGrid2D& grid,
                        OverlapSolverBackend backend,
                        int device_id,
                        double cutoff,
                        std::vector<Scalar>& a_loc,
                        std::vector<Scalar>& c_loc)
{
    switch (backend)
    {
#if defined(__DDLA)
    case OverlapSolverBackend::DdlaGpu:
        solve_with_ddla(grid, true, cutoff, a_loc, c_loc);
        break;
    case OverlapSolverBackend::DdlaCpu:
        solve_with_ddla(grid, false, cutoff, a_loc, c_loc);
        break;
#endif
#if defined(__ELPA)
    case OverlapSolverBackend::ElpaGpu:
        solve_with_elpa(grid, true, device_id, cutoff, a_loc, c_loc);
        break;
    case OverlapSolverBackend::ElpaCpu:
        solve_with_elpa(grid, false, device_id, cutoff, a_loc, c_loc);
        break;
#endif
    case OverlapSolverBackend::Scalapack:
    {
        std::vector<double> w;
        std::vector<Scalar> z_loc;
        scalapack_syevd(grid, a_loc, w, z_loc);
        std::vector<Scalar> z_scaled_loc;
        scale_eigenvector_columns(grid, w, cutoff, z_loc, z_scaled_loc);
        scalapack_gemm_zzh(grid, z_scaled_loc, z_loc, c_loc);
        break;
    }
    default:
        throw std::runtime_error("Unsupported distributed overlap backend");
    }
}

template <typename Scalar>
void solve_distributed_typed(const BlacsGrid2D& grid,
                             OverlapSolverBackend backend,
                             int device_id,
                             const std::vector<OverlapBlockView>& blocks,
                             double cutoff)
{
    std::vector<Scalar> a_loc;
    scatter_blocks_to_2d(grid, blocks, a_loc);

    std::vector<Scalar> c_loc;
    invert_distributed(grid, backend, device_id, cutoff, a_loc, c_loc);
    gather_2d_to_blocks(grid, c_loc, blocks);
}

#endif // __MPI

} // namespace

#ifdef __MPI
OverlapSolverBackend select_overlap_solver(OverlapSolverBackend requested, MPI_Comm comm, int n, int& device)
{
    return resolve_backend(requested, comm, n, device);
}

void BlacsGrid2D::invert_real(OverlapSolverBackend backend, int device, double cutoff,
                              std::vector<double>& local, std::vector<double>& inverse) const
{
    invert_distributed(*this, backend, device, cutoff, local, inverse);
}

void BlacsGrid2D::multiply_real(OverlapSolverBackend backend, int m, const int* cross_desc,
                                std::vector<double>& square, std::vector<double>& cross,
                                std::vector<double>& result) const
{
#if defined(__DDLA)
    if (backend == OverlapSolverBackend::DdlaGpu)
    {
        const DdlaSession session(*this, true);
        ddla::vector<double> square_dev(session.handle, square.size());
        ddla::vector<double> cross_dev(session.handle, cross.size());
        ddla::vector<double> result_dev(session.handle, result.size());
        ddla::DDLA_CHECK(ddla::ddlaMemcpy(session.handle, square_dev.data(), square.data(),
                                          square.size() * sizeof(double)));
        ddla::DDLA_CHECK(ddla::ddlaMemcpy(session.handle, cross_dev.data(), cross.data(),
                                          cross.size() * sizeof(double)));
        ddla::pgemm(session.handle, 'N', 'N', n, m, n, 1.0, square_dev.data(), desc, cross_dev.data(), cross_desc,
                    0.0, result_dev.data(), cross_desc);
        ddla::DDLA_CHECK(ddla::ddlaMemcpy(session.handle, result.data(), result_dev.data(),
                                          result.size() * sizeof(double)));
        ddla::DDLA_CHECK(ddla::ddlaSynchronize(session.handle));
        return;
    }
#endif
    const char trans = 'N';
    const int one = 1;
    const double alpha = 1.0;
    const double beta = 0.0;
    int* square_desc = const_cast<int*>(desc);
    int* other_desc = const_cast<int*>(cross_desc);
    pdgemm_(&trans, &trans, &n, &m, &n, &alpha, square.data(), &one, &one, square_desc,
            cross.data(), &one, &one, other_desc, &beta, result.data(), &one, &one, other_desc);
}
#endif

std::string invert_overlap_matrix_unified(int n,
                                          const std::vector<OverlapBlockView>& blocks,
                                          double cutoff,
                                          int nproc,
                                          double& hermitian_defect,
                                          OverlapSolverBackend requested)
{
    hermitian_defect = 0.0;
    if (n <= 0)
    {
        return "empty";
    }

#ifdef __MPI
    const MPI_Comm comm = (nproc > 1) ? MPI_COMM_WORLD : MPI_COMM_SELF;
    int device_id = 0;
    const OverlapSolverBackend backend = resolve_backend(requested, comm, n, device_id);
    if (backend == OverlapSolverBackend::Lapack)
    {
        invert_local_lapack(n, blocks, cutoff, hermitian_defect);
        return overlap_backend_name(OverlapSolverBackend::Lapack);
    }

    hermitian_defect = compute_hermitian_defect(blocks);
    const bool real_sym = is_matrix_real(blocks);
    BlacsGrid2D grid(n, comm);
    if (real_sym)
    {
        solve_distributed_typed<double>(grid, backend, device_id, blocks, cutoff);
        return std::string(overlap_backend_name(backend)) + "(real)";
    }
    else
    {
        solve_distributed_typed<Complex>(grid, backend, device_id, blocks, cutoff);
        return std::string(overlap_backend_name(backend)) + "(complex)";
    }
#else
    (void)nproc;
    (void)requested;
    invert_local_lapack(n, blocks, cutoff, hermitian_defect);
    return overlap_backend_name(OverlapSolverBackend::Lapack);
#endif
}

} // namespace ModuleRI
