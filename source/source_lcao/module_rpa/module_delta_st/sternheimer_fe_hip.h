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

} // namespace fe
} // namespace ModuleRI

#endif
