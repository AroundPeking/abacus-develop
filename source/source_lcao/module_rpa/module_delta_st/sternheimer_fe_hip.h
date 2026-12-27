#ifndef STERNHEIMER_FE_HIP_H
#define STERNHEIMER_FE_HIP_H

// Pure C++ interface to the HIP/DCU backend for the Finite-Element
// Delta-Sternheimer batched solver. Zero ROCm/HIP headers are exposed here so
// all ABACUS host translation units compile identically with or without HIP.

#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_delta.h"

#include <complex>
#include <vector>

namespace ModuleRI
{
namespace fe
{

// Returns true when built with __DELTA_ST_HIP, at least one HIP/DCU device is
// visible, and ABACUS_STERNHEIMER_FE_GPU is not explicitly set to "0".
bool sternheimer_fe_hip_enabled();

// Returns the number of visible HIP/DCU devices (0 if unavailable).
int sternheimer_fe_hip_device_count();

// Returns the preferred batch width for GPU solves (default 64, overridden by
// ABACUS_STERNHEIMER_FE_GPU_BATCH).
int sternheimer_fe_hip_batch_size();

// Release any cached persistent HIP device context (optional cleanup).
void sternheimer_fe_hip_clear_cache();

// GPU-accelerated batched Delta-Sternheimer solve.
// Returns true if the solve was executed on GPU (populating `out_result` and
// optionally updating `workspace` timing/iteration counters).
// Returns false if the problem configuration is unsupported on GPU (caller
// should transparently fall back to the CPU path).
bool solve_sternheimer_fe_delta_prepared_batch_hip(
    const SternheimerFEHamiltonian& hamiltonian,
    const double k[3],
    const SternheimerFEDeltaPrepared& prepared,
    double omega,
    int nbatch,
    const std::complex<double>* sources_flat,
    const SternheimerFESolveOptions& options,
    const std::complex<double>* v_override_flat,
    const std::complex<double>* initial_guess_flat,
    const double* epsilon_occupied_override,
    SternheimerFEBatchWorkspace* workspace,
    SternheimerFEBatchSolveResult& out_result);

// GPU-accelerated BLAS-3 contraction:
//   partials[ifreq][:, channel_begin : channel_begin + total_ch] += (-occ) * B^H * X[ifreq]
// Returns true if executed on GPU; false if HIP is disabled/unavailable.
bool contract_sternheimer_fe_chi0_hip(
    int nchannel,
    int total_ch,
    int ndof,
    int nfreq,
    double occ,
    const std::complex<double>* b_flat,
    const std::vector<std::vector<std::complex<double>>>& x_all,
    int channel_begin,
    std::vector<std::vector<std::complex<double>>>& partials);

// Phase 4 GPU-resident zero-copy band pipeline:
// Uploads B_n once to GPU, loops over channel batches and all frequencies
// entirely on GPU (keeping warm-start X on GPU across frequencies), and
// contracts (-occ) * B_n^H * X_n directly into GPU partials without host x_all
// copies or PCIe roundtrips.
// Returns true if executed on GPU; false if unsupported (caller falls back).
bool assemble_sternheimer_fe_chi0_band_hip(
    const SternheimerFEHamiltonian& hamiltonian,
    const double k[3],
    const SternheimerFEDeltaPrepared& prepared,
    const std::vector<double>& frequencies,
    const std::vector<int>& freq_order,
    double eps_n,
    double occ,
    int nchannel,
    int channel_begin,
    int channel_end,
    const std::complex<double>* b_flat,
    const SternheimerFESolveOptions& options,
    SternheimerFEBatchWorkspace* workspace,
    std::vector<std::vector<std::complex<double>>>& partials,
    bool& all_converged,
    int& max_iterations,
    double& max_relative_residual,
    double& t_contract_accum,
    const std::vector<double>* quad_weights_ptr = nullptr,
    const std::vector<std::vector<std::complex<double>>>* vtilde_quad_ptr = nullptr,
    const std::vector<std::complex<double>>* src_u_quad_n_ptr = nullptr,
    double* t_src_accum = nullptr);


// GPU-accelerated Stage-2 FE-GW contraction for one q-point across all target k-points.
// Returns true if executed on GPU; false if HIP is disabled/unavailable.
bool contract_sternheimer_fe_gw_q_hip(
    int nquad,
    int nch,
    int nfreq,
    int ntb,
    int ns,
    int ntk,
    double inv_nq,
    double inv_ns,
    double mu_ha,
    const double* tau_ha,
    const std::complex<double>* WPhi_q,
    const std::vector<std::vector<std::complex<double>>>& K_T,
    const std::vector<const std::complex<double>*>& phase_G_list,
    const std::vector<const std::complex<double>*>& uk_list,
    const std::vector<int>& nctrl_list,
    const std::vector<const std::complex<double>*>& fa_list,
    const std::vector<const double*>& f_energies_list,
    const std::vector<const std::complex<double>*>& zs_list,
    const std::vector<std::vector<const std::complex<double>*>>& dy_cos_list,
    const std::vector<std::vector<const std::complex<double>*>>& dy_sin_list,
    double* sigc_det_pos,
    double* sigc_det_neg,
    double* sigc_comp_cos,
    double* sigc_comp_sin);

} // namespace fe
} // namespace ModuleRI

#endif
