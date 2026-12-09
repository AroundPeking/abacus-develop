#ifndef STERNHEIMER_FE_GW_H
#define STERNHEIMER_FE_GW_H

// Non-uniform 3D Finite-Element Delta-Sternheimer Green's function for G0W0.
//
// Exploits the weak-form FE identity (no S^{-1} or S^{-1/2} needed):
//   For dual Z4 random vectors z_s with E[z_s z_s^dagger] = I,
//     [H(p) - (mu - i omega) S] u_s = z_s  =>  y_s = -u_s = [(mu - i omega) S - H(p)]^{-1} z_s,
//   so E[y_s z_s^dagger] = G_FE(p, -i omega) = [(mu - i omega) S - H(p)]^{-1}.
//
// Using the S-orthonormal Ritz control space F (F^dagger S F = I, F^dagger H F = diag(eps_a)):
//   G_FE(p, -i omega) = F diag(1 / (mu - i omega - eps_a)) F^dagger  [exact deterministic]
//                     + E[(y_s - G_det z_s) z_s^dagger]              [zero-AO-variance complement]
//
// Positive imaginary frequencies follow by exact Hermiticity:
//   G_FE(p, +i omega) = [G_FE(p, -i omega)]^dagger,
// requiring solves ONLY at the N_freq positive minimax frequencies (not O(N_freq^2) shifts).

#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_delta.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_hamiltonian.h"

#include <complex>
#include <cstdint>
#include <array>
#include <functional>
#include <string>
#include <vector>

namespace ModuleRI
{
namespace fe
{

struct SternheimerFEGWRitzControl
{
    // S-orthonormalized Ritz eigenvectors (ncontrol x ndof) and eigenvalues (Ha).
    std::vector<std::vector<std::complex<double>>> vectors;
    std::vector<double> energies_ha;
};

struct SternheimerFEGWGreenResult
{
    int ndof = 0;
    int ncontrol = 0;
    int nsamples = 0;
    double mu_ha = 0.0;
    std::vector<double> frequencies_ha;
    SternheimerFEGWRitzControl control;
    // Dual Z4 random vectors z_s, column-major (ndof x nsamples).
    std::vector<std::complex<double>> z_samples_flat;
    // Per-frequency control-variate complement response Delta y_s(p, -i omega_m),
    // column-major (ndof x nsamples).
    std::vector<std::vector<std::complex<double>>> delta_y_neg_flat;
    int max_iterations = 0;
    double max_relative_residual = 0.0;
    bool all_converged = true;
};

// Build S-orthonormal Ritz control space from candidate FE coefficient vectors.
SternheimerFEGWRitzControl build_fe_gw_ritz_control_space(
    const SternheimerFEHamiltonian& hamiltonian,
    const double k[3],
    const std::vector<std::vector<std::complex<double>>>& candidates);

// Generate deterministic seeded Z4 dual random vectors (column-major ndof x nsamples).
std::vector<std::complex<double>> make_fe_gw_z4_dual_samples(
    int ndof,
    int nsamples,
    std::int64_t sample_begin,
    std::uint64_t seed,
    std::uint64_t k_tag);

// Solve for the FE Delta-ST Green's function at all positive imaginary frequencies
// using the existing MKL BLAS-3 mini-batch Schur-complement Delta solver.
SternheimerFEGWGreenResult solve_fe_gw_greens_function_imagfreq(
    const SternheimerFEHamiltonian& hamiltonian,
    const double k[3],
    double mu_ha,
    const SternheimerFEGWRitzControl& control,
    const std::vector<double>& frequencies_ha,
    int nsamples,
    const std::vector<std::complex<double>>& z_samples_flat,
    const SternheimerFESolveOptions& options,
    SternheimerFEBatchWorkspace* workspace = nullptr,
    bool decouple_complement = false);

// Evaluate matrix elements <phi_L | G(p, +-i omega_m) | phi_R> = b_L^dagger G_FE b_R
// where b_L = S phi_L (ndof x nL, col-major) and b_R = S phi_R (ndof x nR, col-major).
// Returns (nL x nR) column-major matrix; if deterministic_only=true, omits stochastic complement.
std::vector<std::complex<double>> evaluate_fe_gw_greens_matrix(
    const SternheimerFEGWGreenResult& result,
    int ifreq,
    bool positive_omega,
    int nL,
    const std::complex<double>* bL_flat,
    int nR,
    const std::complex<double>* bR_flat,
    bool deterministic_only = false);






struct SternheimerFEGWPeriodicInput
{
    SternheimerFEGridFunction local_potential;
    std::vector<SternheimerFENonlocalAtom> atoms;
    std::vector<std::array<double, 3>> atom_fractional_coords;

    int n1 = 3;
    int n2 = 3;
    int nz = 3;
    int order = 4;
    double grade_xy_strength = 0.0;
    double grade_xy_sigma = 0.12;
    double grade_z_strength = 0.0;
    double grade_z_sigma = 0.10;
    int quadrature_points = 5;
    double solver_tolerance = 1.0e-5;
    int solver_max_iterations = 500;

    int num_channels = 0;
    int nsamples = 16;
    std::int64_t sample_begin = 0;
    std::uint64_t seed = 20261205ULL;

    std::string tfgrid_path;
    std::string wc_dir;
    std::string out_dir;

    std::vector<std::array<double, 3>> kpoints_reduced;
    std::vector<int> target_k_indices;
    int max_target_bands = 0; // 0 = all bands

    std::function<void(int, std::vector<std::vector<std::complex<double>>>&, std::vector<double>&)>
        kpoint_wavefunctions_provider;

    std::function<void(int, std::vector<std::vector<std::complex<double>>>&)>
        qpoint_channels_provider;

    // Optional per-q grid-FFT Coulomb projection matrix V_grid(q)_{alpha,beta}
    // using the exact same Bloch ABF sampling and periodic Poisson solver as
    // qpoint_channels_provider. Required when wc_dir holds raw W_q_*.bin files
    // (including q=0 Head+Wing) so K_T = V_grid^{-1} W_q V_grid^{-1} matches
    // the discrete FFT potential gauge of chan_r and stays positive-definite.
    std::function<void(int, std::vector<std::complex<double>>&)>
        qpoint_coulomb_matrix_provider;
};

struct SternheimerFEGWPeriodicResult
{
    int ndof = 0;
    int nbands = 0;
    int nfreq = 0;
    int max_iterations = 0;
    double max_relative_residual = 0.0;
    bool all_converged = true;
    double solve_seconds = 0.0;
    double contract_seconds = 0.0;
};

SternheimerFEGWPeriodicResult run_sternheimer_fe_gw_periodic(
    const SternheimerFEGWPeriodicInput& input);

} // namespace fe
} // namespace ModuleRI

#endif
