#ifndef ABACUS_RPA_OVERLAP_SOLVER_H
#define ABACUS_RPA_OVERLAP_SOLVER_H

#ifdef __MPI
#include <mpi.h>
#endif
#include <complex>
#include <string>
#include <vector>

namespace ModuleRI
{

enum class OverlapSolverBackend
{
    Auto,
    DdlaGpu,
    DdlaCpu,
    ElpaGpu,
    ElpaCpu,
    Scalapack,
    Lapack,
};

#ifdef __MPI
struct BlacsGrid2D
{
    MPI_Comm comm = MPI_COMM_SELF;
    int nproc = 1;
    int rank = 0;
    int ictxt = -1;
    int nprow = 1;
    int npcol = 1;
    int myprow = 0;
    int mypcol = 0;
    int n = 0;
    int nb = 64;
    int nrows_loc = 0;
    int ncols_loc = 0;
    int lld = 1;
    int desc[9] = {0};

    BlacsGrid2D(int n_in, MPI_Comm comm_in);
    ~BlacsGrid2D();
    void invert_real(OverlapSolverBackend backend, int device, double cutoff,
                     std::vector<double>& local, std::vector<double>& inverse) const;
    /// result = square * cross, where cross and result have m columns and the descriptor cross_desc.
    void multiply_real(OverlapSolverBackend backend, int m, const int* cross_desc,
                       std::vector<double>& square, std::vector<double>& cross, std::vector<double>& result) const;
    BlacsGrid2D(const BlacsGrid2D&) = delete;
    BlacsGrid2D& operator=(const BlacsGrid2D&) = delete;

    inline int global_to_local_row(int gi) const
    {
        const int blk = gi / nb;
        if (blk % nprow != myprow) return -1;
        return (blk / nprow) * nb + (gi % nb);
    }

    inline int global_to_local_col(int gj) const
    {
        const int blk = gj / nb;
        if (blk % npcol != mypcol) return -1;
        return (blk / npcol) * nb + (gj % nb);
    }

    inline int local_to_global_col(int lc) const
    {
        const int blk = lc / nb;
        return (blk * npcol + mypcol) * nb + (lc % nb);
    }
};

OverlapSolverBackend select_overlap_solver(OverlapSolverBackend requested, MPI_Comm comm, int n, int& device);
#endif

struct OverlapBlockView
{
    int row = 0;
    int col = 0;
    int rows = 0;
    int cols = 0;
    std::complex<double>* data = nullptr;
};

const char* overlap_backend_name(OverlapSolverBackend backend);
OverlapSolverBackend parse_overlap_backend(const char* env_value);

// Unified distributed pseudoinverse of an N x N Hermitian overlap matrix S:
//   S^+ = V * diag(lambda_k > lambda_max * cutoff ? 1/lambda_k : 0) * V^H
// Automatically selects the real-symmetric (double) path when max|Im(S)| <= 1e-12
// and the complex-Hermitian (std::complex<double>) path otherwise.
// Supports LibDDLA (GPU/CPU), ELPA (GPU/CPU), ScaLAPACK (pdsyevd/pzheevd),
// and local LAPACK fallback.
// Returns the name of the backend actually used.
std::string invert_overlap_matrix_unified(
    int n,
    const std::vector<OverlapBlockView>& blocks,
    double cutoff,
    int nproc,
    double& hermitian_defect,
    OverlapSolverBackend requested = OverlapSolverBackend::Auto);

} // namespace ModuleRI

#endif // ABACUS_RPA_OVERLAP_SOLVER_H
