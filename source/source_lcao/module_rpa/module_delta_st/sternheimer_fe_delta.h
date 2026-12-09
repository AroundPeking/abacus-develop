#ifndef STERNHEIMER_FE_DELTA_H
#define STERNHEIMER_FE_DELTA_H

// Matrix-free Delta-Sternheimer solve in the FE space.
//
// Equation (from the derivation section):
//   P^dagger [ H(k) - (eps - i omega) S + R Lambda^{-1} R^dagger ] P x
//     = P^dagger [ b - R Lambda^{-1} v ],
// with F the S-orthonormal occupied + retained virtual block,
//   P = I - F (F^dagger S F)^{-1} F^dagger S,   P^dagger = I - S F (F^dagger S F)^{-1} F^dagger,
//   r_a = (H - eps_a S) a_a,  Lambda_a = eps_occ - eps_a - i omega,
//   v_a = a_a^dagger b,
//   c_a = Lambda^{-1} (v + R^dagger x),  delta u = P x + F c.
//
// The solve also provides the reference "full projected Sternheimer" response
// in the space orthogonal to the occupied block only; the Delta response must
// reproduce it exactly because the finite-block elimination is an algebraic
// identity, not an approximation.

#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_hamiltonian.h"

#include <complex>
#include <vector>

namespace ModuleRI
{
namespace fe
{

struct SternheimerFESolveOptions
{
    double tolerance = 1e-12;
    int max_iterations = 4000;
    int krylov_dimension = 50;
    bool jacobi_preconditioner = true; // floored diagonal (shift) preconditioner
};

// Frequency-independent Delta elimination data.  The retained residuals
// r_a = (H - eps_a S) a_a and the S-orthonormalized block do not depend on the
// channel or on omega, so they are built once per state and reused for every
// (channel, frequency) solve.
struct SternheimerFEDeltaPrepared
{
    std::vector<std::vector<std::complex<double>>> block;
    // S applied to every block vector, built once: the adjoint projector needs
    // S F at every Krylov iteration, and recomputing it there was the dominant
    // cost of the whole response solve.
    std::vector<std::vector<std::complex<double>>> block_s;
    int occupied_count = 0;
    std::vector<std::vector<std::complex<double>>> residuals;
    std::vector<double> retained_energies;
    double epsilon_occupied = 0.0;
    // Fast real-valued storage when all block/residual vectors are real (k == 0),
    // enabling complex-symmetric COCG and 2x lighter projection bandwidth.
    bool real_block = false;
    std::vector<std::vector<double>> block_real;
    std::vector<std::vector<double>> block_s_real;
    std::vector<std::vector<double>> residuals_real;
    // Contiguous column-major flat buffers for MKL BLAS-2/BLAS-3 projections.
    int ndof = 0;
    std::vector<std::complex<double>> block_flat;
    std::vector<std::complex<double>> block_s_flat;
    std::vector<std::complex<double>> residuals_flat;
    std::vector<double> block_real_flat;
    std::vector<double> block_s_real_flat;
    std::vector<double> residuals_real_flat;
    std::vector<std::complex<float>> block_flat_f;
    std::vector<std::complex<float>> block_s_flat_f;
    std::vector<std::complex<float>> residuals_flat_f;
    std::vector<float> block_real_flat_f;
    std::vector<float> block_s_real_flat_f;
    std::vector<float> residuals_real_flat_f;
    struct FDMData
    {
        bool ready = false;
        int n[3] = {0, 0, 0};
        double cell_volume = 1.0;
        double half_g[3] = {0.0, 0.0, 0.0};
        double mean_vloc = 0.0;
        std::vector<double> lambda[3];
        std::vector<std::complex<double>> q[3];
        std::vector<std::complex<double>> q_adj[3];
    };
    FDMData fdm;
};

struct SternheimerFESolveResult
{
    std::vector<std::complex<double>> solution;
    std::vector<std::complex<double>> external;      // P x (Delta solve only)
    std::vector<std::complex<double>> coefficients;  // c_a (Delta solve only)
    int iterations = 0;
    double relative_residual = 0.0;
    bool converged = false;
};

// S-orthonormalize the columns of the input block (modified Gram-Schmidt with
// the FE mass matrix).  Vectors that become linearly dependent are dropped.
void orthonormalize_sternheimer_fe_block(const SternheimerFESystem& system,
                                         std::vector<std::vector<std::complex<double>>>& block);

// Rotate an S-orthonormal block into Ritz eigenpairs of H(k): diagonalize the
// Hermitian subspace matrix F^dagger H F and return the rotated block together
// with the Ritz energies.  The finite-block elimination is exact only for a
// Ritz block, because it uses <a_j|H - eps_i S|a_i> = 0.
void ritz_rotate_sternheimer_fe_block(const SternheimerFESystem& system,
                                      const SternheimerFEHamiltonian& hamiltonian,
                                      const double k[3],
                                      std::vector<std::vector<std::complex<double>>>& block,
                                      std::vector<double>& energies);

// Full projected Sternheimer solve, unknown orthogonal to the occupied block.
SternheimerFESolveResult solve_sternheimer_fe_projected(const SternheimerFEHamiltonian& hamiltonian,
                                                        const double k[3],
                                                        double epsilon_occupied,
                                                        double omega,
                                                        const std::vector<std::vector<std::complex<double>>>& occupied,
                                                        const std::vector<std::complex<double>>& source,
                                                        const SternheimerFESolveOptions& options);

SternheimerFEDeltaPrepared prepare_sternheimer_fe_delta(const SternheimerFEHamiltonian& hamiltonian,
                                                        const double k[3],
                                                        double epsilon_occupied,
                                                        const std::vector<std::vector<std::complex<double>>>& occupied,
                                                        const std::vector<std::vector<std::complex<double>>>& retained,
                                                        const std::vector<double>& retained_energies);

// Delta-Sternheimer solve reusing a prepared elimination structure.
// Optional v_override supplies precomputed internal couplings v_a = a_a^dagger b
// (e.g. -V_{a,n}^alpha in Hartree for isolated_ri); optional initial_guess
// warm-starts GMRES (e.g. from an adjacent frequency).
SternheimerFESolveResult solve_sternheimer_fe_delta_prepared(
    const SternheimerFEHamiltonian& hamiltonian,
    const double k[3],
    const SternheimerFEDeltaPrepared& prepared,
    double omega,
    const std::vector<std::complex<double>>& source,
    const SternheimerFESolveOptions& options,
    const std::vector<std::complex<double>>* v_override = nullptr,
    const std::vector<std::complex<double>>* initial_guess = nullptr,
    const double* epsilon_occupied_override = nullptr);

// Delta-Sternheimer solve with the retained virtual block eliminated.
SternheimerFESolveResult solve_sternheimer_fe_delta(const SternheimerFEHamiltonian& hamiltonian,
                                                    const double k[3],
                                                    double epsilon_occupied,
                                                    double omega,
                                                    const std::vector<std::vector<std::complex<double>>>& occupied,
                                                    const std::vector<std::vector<std::complex<double>>>& retained,
                                                    const std::vector<double>& retained_energies,
                                                    const std::vector<std::complex<double>>& source,
                                                    const SternheimerFESolveOptions& options);

// Full projected solve that returns everything needed for comparisons.
std::vector<std::complex<double>> solve_sternheimer_fe_full_projected(const SternheimerFEHamiltonian& hamiltonian,
                                                                     const double k[3],
                                                                     double epsilon_occupied,
                                                                     double omega,
                                                                     const std::vector<std::vector<std::complex<double>>>& occupied,
                                                                     const std::vector<std::complex<double>>& source,
                                                                     const SternheimerFESolveOptions& options);


struct SternheimerFEBatchSolveResult
{
    std::vector<std::complex<double>> solution_flat;
    std::vector<std::complex<double>> external_flat;
    std::vector<std::complex<double>> coefficients_flat;
    int max_iterations = 0;
    double max_relative_residual = 0.0;
    bool all_converged = true;
};


struct SternheimerFEBatchWorkspace
{
    std::vector<double> x_ri, y_ri;
    std::vector<float> x_rf, y_rf, c_rf;
    std::vector<std::complex<float>> x_cf, y_cf, c_cf;
    std::vector<std::complex<double>> coeff_buf, px_batch, sh_batch;
    std::vector<std::complex<double>> x_col, y_col, fdm_in_col, fdm_out_col, fdm_b1, fdm_b2;
    std::vector<std::complex<double>> v_mat, adjusted, rhs, X, R, P, work1, work2;
    std::vector<std::vector<std::complex<double>>> V;
    std::vector<std::vector<std::complex<double>>> H, G, CS0, CS1;
    // Timing accumulators (seconds)
    double t_proj = 0.0, t_ham = 0.0, t_res = 0.0, t_fdm = 0.0, t_krylov = 0.0, t_setup = 0.0;
    long long n_apply_cols = 0, n_fdm_cols = 0, n_solves = 0, total_iters = 0;
};

SternheimerFEBatchSolveResult solve_sternheimer_fe_delta_prepared_batch(
    const SternheimerFEHamiltonian& hamiltonian,
    const double k[3],
    const SternheimerFEDeltaPrepared& prepared,
    double omega,
    int nbatch,
    const std::complex<double>* sources_flat,
    const SternheimerFESolveOptions& options,
    const std::complex<double>* v_override_flat = nullptr,
    const std::complex<double>* initial_guess_flat = nullptr,
    const double* epsilon_occupied_override = nullptr,
    SternheimerFEBatchWorkspace* workspace = nullptr);

} // namespace fe
} // namespace ModuleRI

#endif
