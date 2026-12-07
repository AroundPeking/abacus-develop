#ifndef STERNHEIMER_FE_ASSEMBLY_H
#define STERNHEIMER_FE_ASSEMBLY_H

// Real-matrix assembly for the FE Delta-Sternheimer backend.
//
// For a periodic slab the Bloch sector depends on three real matrices only:
//   S_IJ = int N_I N_J,
//   A_IJ = int grad N_I . grad N_J,
//   D_j,IJ = int N_I d_j N_J,
// because the Bloch basis is N_I(r) e^{i k.r} and the phase cancels in the
// integrand.  With a real nodal basis the kinetic matrix in sector k is
//   T(k) = 1/2 [ A + |k|^2 S + i k.(D^T - D) ].
// Keeping the real matrices separate means one assembly serves all k points
// and all frequencies.

#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_mesh.h"

#include <complex>
#include <vector>

namespace ModuleRI
{
namespace fe
{

struct SternheimerFESparseMatrix
{
    int rows = 0;
    std::vector<int> row_ptr;
    std::vector<int> col;
    std::vector<double> val;

    double at(int i, int j) const;
};

struct SternheimerFESystem
{
    SternheimerFESparseMatrix overlap; // S
    SternheimerFESparseMatrix kinetic; // A
    SternheimerFESparseMatrix derivative[3]; // D_j
    int ndof = 0;
};

// Quadrature points per reference direction; 5 is exact for order-4 products.
SternheimerFESystem assemble_sternheimer_fe_system(const SternheimerFEMesh& mesh,
                                                   int quadrature_points = 5);

// y = 1/2 [ A x + |k|^2 S x + i k.(D^T - D) x ]; x and y have ndof entries.
void apply_sternheimer_fe_bloch_hamiltonian(const SternheimerFESystem& system,
                                            const double k[3],
                                            const std::vector<std::complex<double>>& x,
                                            std::vector<std::complex<double>>& y);

// y = S x (real matrix, complex vector).
void apply_sternheimer_fe_overlap(const SternheimerFESystem& system,
                                  const std::vector<std::complex<double>>& x,
                                  std::vector<std::complex<double>>& y);

// Solve S x = rhs with conjugate gradients (S is real symmetric positive
// definite).  Returns the final relative residual.
double solve_sternheimer_fe_overlap_cg(const SternheimerFESystem& system,
                                       const std::vector<std::complex<double>>& rhs,
                                       std::vector<std::complex<double>>& x,
                                       double tolerance,
                                       int max_iterations,
                                       int* iterations_used);

// Dense copy of any assembled real matrix (row-major, size rows*rows).
std::vector<double> sternheimer_fe_dense(const SternheimerFESparseMatrix& matrix);

} // namespace fe
} // namespace ModuleRI

#endif
