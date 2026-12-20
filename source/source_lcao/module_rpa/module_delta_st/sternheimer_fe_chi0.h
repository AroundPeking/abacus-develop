#ifndef STERNHEIMER_FE_CHI0_H
#define STERNHEIMER_FE_CHI0_H

// FE chi0 assembly.
//
// For every occupied state n, channel alpha and positive imaginary frequency
// omega the Delta solver returns delta psi_{n,alpha}(i omega).  The response
// matrix in the auxiliary basis is assembled as
//
//   chi0_{alpha beta}(i omega) = sum_n [ <b_{n alpha}|delta psi_{n beta}(i omega)>
//                                      + <delta psi_{n alpha}(i omega)|b_{n beta}> ],
//
// which is Hermitian in (alpha, beta) and real at imaginary frequencies.
// The caller supplies the channel sources b_{n alpha} = -Q V_alpha psi_n as FE
// coefficient vectors; building them from the ABACUS ABS potentials and the
// occupied orbitals is the producer-side step.

#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_delta.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_hamiltonian.h"

#include <complex>
#include <functional>
#include <vector>

namespace ModuleRI
{
namespace fe
{

struct SternheimerFEChi0Input
{
    // Occupied states (S-orthonormal coefficients) and their energies.
    std::vector<std::vector<std::complex<double>>> occupied;
    std::vector<double> occupied_energies;
    // Optional per-state occupation weights (defaults to 1.0 for every state if empty).
    std::vector<double> occupations;
    // Retained virtual Ritz block for the Delta elimination.
    std::vector<std::vector<std::complex<double>>> retained;
    std::vector<double> retained_energies;
    // Channel sources: channel_sources[n][alpha] is b_{n alpha}.
    std::vector<std::vector<std::vector<std::complex<double>>>> channel_sources;
    // Optional streaming per-band source provider: if set, fills out_b_flat (ndof x nchannel,
    // column-major) for occupied state n on demand, avoiding allocating channel_sources[nocc][nch][ndof].
    int num_channels_override = 0;
    std::function<void(int, std::complex<double>*)> channel_sources_band_provider;
    // Optional raw quadrature-grid pointers for GPU-native source projection (avoids CPU
    // project_sternheimer_fe_quadrature_values and host b_flat materialization).
    const std::vector<double>* quad_weights_ptr = nullptr;
    const std::vector<std::vector<std::complex<double>>>* vtilde_quad_ptr = nullptr;
    const std::vector<std::vector<std::complex<double>>>* src_u_quad_ptr = nullptr;
    // Optional precomputed internal couplings v_{n, alpha, a} = -V_{a, n}^alpha
    // in Hartree (for isolated_ri analytic AO contraction).  Empty -> use <a_a|b_{n alpha}>.
    std::vector<std::vector<std::vector<std::complex<double>>>> channel_v_override;
    // Positive imaginary frequencies.
    std::vector<double> frequencies;
    // MPI channel shard: this rank solves channels [channel_begin, channel_end).
    // Negative values mean "all channels" (serial / test use).
    int channel_begin = -1;
    int channel_end = -1;
};

struct SternheimerFEChi0Result
{
    int nchannels = 0;
    // chi0[ifrequency][alpha][beta]
    std::vector<std::vector<std::vector<std::complex<double>>>> chi0;
    int max_iterations = 0;
    double max_relative_residual = 0.0;
    bool all_converged = true;
};

SternheimerFEChi0Result assemble_sternheimer_fe_chi0(const SternheimerFEHamiltonian& hamiltonian,
                                                     const double k[3],
                                                     const SternheimerFEChi0Input& input,
                                                     const SternheimerFESolveOptions& options);

} // namespace fe
} // namespace ModuleRI

#endif
