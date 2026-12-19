#ifndef ABACUS_RPA_OVERLAP_SOLVER_H
#define ABACUS_RPA_OVERLAP_SOLVER_H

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
