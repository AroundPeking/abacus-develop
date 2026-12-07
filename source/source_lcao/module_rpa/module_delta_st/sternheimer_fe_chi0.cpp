#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_chi0.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#ifdef __MPI
#include <mpi.h>
#endif

namespace ModuleRI
{
namespace fe
{

namespace
{

std::complex<double> dot(const std::vector<std::complex<double>>& a,
                         const std::vector<std::complex<double>>& b)
{
    std::complex<double> sum(0.0, 0.0);
    const std::size_t n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) { sum += std::conj(a[i]) * b[i]; }
    return sum;
}

} // namespace

SternheimerFEChi0Result assemble_sternheimer_fe_chi0(const SternheimerFEHamiltonian& hamiltonian,
                                                     const double k[3],
                                                     const SternheimerFEChi0Input& input,
                                                     const SternheimerFESolveOptions& options)
{
    const int nocc = static_cast<int>(input.occupied.size());
    const int nfreq = static_cast<int>(input.frequencies.size());
    if (nocc == 0 || nfreq == 0)
    {
        throw std::invalid_argument("FE chi0 needs at least one occupied state and one frequency.");
    }
    if (static_cast<int>(input.occupied_energies.size()) != nocc)
    {
        throw std::invalid_argument("FE chi0: occupied energies and states differ in size.");
    }
    const int nchannel = static_cast<int>(input.channel_sources[0].size());
    if (nchannel == 0) { throw std::invalid_argument("FE chi0 needs at least one channel."); }
    for (const auto& per_state: input.channel_sources)
    {
        if (static_cast<int>(per_state.size()) != nchannel)
        {
            throw std::invalid_argument("FE chi0: every occupied state needs the same channel count.");
        }
    }

    SternheimerFEChi0Result result;
    result.nchannels = nchannel;
    result.chi0.assign(static_cast<std::size_t>(nfreq),
                       std::vector<std::vector<std::complex<double>>>(
                           static_cast<std::size_t>(nchannel),
                           std::vector<std::complex<double>>(static_cast<std::size_t>(nchannel),
                                                            std::complex<double>(0.0, 0.0))));

    // Frequency-independent elimination data, built once per state.
    // The response delta_psi_n must be orthogonal to ALL occupied states
    // (not just state n), otherwise lower occupied states enter the complement
    // with negative energy denominators (eps_m - eps_n < 0), making the shifted
    // operator indefinite and producing spurious positive eigenvalues in chi0.
    // Frequency-independent elimination data, built once per k-point and shared
    // across occupied bands (only epsilon_occupied differs between bands).
    std::vector<SternheimerFEDeltaPrepared> prepared(static_cast<std::size_t>(nocc));
    prepared[0] = prepare_sternheimer_fe_delta(hamiltonian, k, input.occupied_energies[0],
                                               input.occupied, input.retained, input.retained_energies);
    for (int n = 1; n < nocc; ++n)
    {
        prepared[static_cast<std::size_t>(n)] = prepared[0];
        prepared[static_cast<std::size_t>(n)].epsilon_occupied = input.occupied_energies[static_cast<std::size_t>(n)];
    }

    const int channel_begin = input.channel_begin >= 0 ? input.channel_begin : 0;
    const int channel_end = input.channel_end >= 0 ? input.channel_end : nchannel;
    if (channel_begin < 0 || channel_end > nchannel || channel_begin > channel_end)
    {
        throw std::invalid_argument("FE chi0: invalid channel range.");
    }
    const bool use_occupations = !input.occupations.empty();
    if (use_occupations && static_cast<int>(input.occupations.size()) != nocc)
    {
        throw std::invalid_argument("FE chi0: occupations and occupied states differ in size.");
    }
    const bool use_v_override = !input.channel_v_override.empty();
    if (use_v_override && static_cast<int>(input.channel_v_override.size()) != nocc)
    {
        throw std::invalid_argument("FE chi0: channel_v_override and occupied states differ in size.");
    }

    // Order frequencies from highest omega to lowest omega so that each
    // (alpha, n) chain warm-starts GMRES from the better-conditioned higher
    // frequency (inspired by multi-frequency Sternheimer solvers).
    std::vector<int> freq_order(static_cast<std::size_t>(nfreq));
    for (int f = 0; f < nfreq; ++f) { freq_order[static_cast<std::size_t>(f)] = f; }
    std::sort(freq_order.begin(), freq_order.end(), [&](int a, int b) {
        return input.frequencies[static_cast<std::size_t>(a)] > input.frequencies[static_cast<std::size_t>(b)];
    });

    // Partial branch per frequency: A_{row,col} = -sum_n f_n conj(<b_row|dpsi_col>).
    // Because the OpenMP loop is over unique columns alpha, each thread writes
    // to disjoint columns with zero lock contention.
    std::vector<std::vector<std::complex<double>>> partials(
        static_cast<std::size_t>(nfreq),
        std::vector<std::complex<double>>(static_cast<std::size_t>(nchannel) * static_cast<std::size_t>(nchannel),
                                          std::complex<double>(0.0, 0.0)));

    bool all_converged = true;
    int max_iterations = 0;
    double max_relative_residual = 0.0;

#pragma omp parallel for schedule(dynamic)
    for (int alpha = channel_begin; alpha < channel_end; ++alpha)
    {
        bool local_converged = true;
        int local_max_iter = 0;
        double local_max_res = 0.0;
        for (int n = 0; n < nocc; ++n)
        {
            const double occ = use_occupations ? input.occupations[static_cast<std::size_t>(n)] : 1.0;
            if (occ == 0.0) { continue; }
            const auto& source_n_alpha = input.channel_sources[static_cast<std::size_t>(n)][static_cast<std::size_t>(alpha)];
            const std::vector<std::complex<double>>* v_override_ptr
                = use_v_override
                      ? &input.channel_v_override[static_cast<std::size_t>(n)][static_cast<std::size_t>(alpha)]
                      : nullptr;
            std::vector<std::complex<double>> prev_external;
            for (int fi = 0; fi < nfreq; ++fi)
            {
                const int ifreq = freq_order[static_cast<std::size_t>(fi)];
                const double omega = input.frequencies[static_cast<std::size_t>(ifreq)];
                const SternheimerFESolveResult solve = solve_sternheimer_fe_delta_prepared(
                    hamiltonian,
                    k,
                    prepared[static_cast<std::size_t>(n)],
                    omega,
                    source_n_alpha,
                    options,
                    v_override_ptr,
                    prev_external.empty() ? nullptr : &prev_external);
                prev_external = solve.external;
                if (!solve.converged || solve.relative_residual > options.tolerance * 10.0)
                {
                    local_converged = false;
                }
                local_max_iter = std::max(local_max_iter, solve.iterations);
                local_max_res = std::max(local_max_res, solve.relative_residual);

                auto& partial = partials[static_cast<std::size_t>(ifreq)];
                for (int row = 0; row < nchannel; ++row)
                {
                    const auto& b_row = input.channel_sources[static_cast<std::size_t>(n)][static_cast<std::size_t>(row)];
                    std::complex<double> entry(0.0, 0.0);
                    if (use_v_override)
                    {
                        // External component contracted on FE mesh; internal
                        // component contracted via exact analytic AO couplings.
                        entry = -dot(b_row, solve.external);
                        const auto& v_row = input.channel_v_override[static_cast<std::size_t>(n)][static_cast<std::size_t>(row)];
                        for (std::size_t a = 0; a < solve.coefficients.size(); ++a)
                        {
                            entry -= std::conj(v_row[a]) * solve.coefficients[a];
                        }
                    }
                    else
                    {
                        entry = -dot(b_row, solve.solution);
                    }
                    partial[static_cast<std::size_t>(row) * static_cast<std::size_t>(nchannel)
                            + static_cast<std::size_t>(alpha)]
                        += occ * entry;
                }
            }
        }
#pragma omp critical
        {
            if (!local_converged) { all_converged = false; }
            max_iterations = std::max(max_iterations, local_max_iter);
            max_relative_residual = std::max(max_relative_residual, local_max_res);
        }
    }

    result.all_converged = all_converged;
    result.max_iterations = max_iterations;
    result.max_relative_residual = max_relative_residual;

    for (int ifreq = 0; ifreq < nfreq; ++ifreq)
    {
        auto& partial = partials[static_cast<std::size_t>(ifreq)];
#ifdef __MPI
        if (nchannel > 0)
        {
            MPI_Allreduce(MPI_IN_PLACE, partial.data(), nchannel * nchannel, MPI_CXX_DOUBLE_COMPLEX, MPI_SUM,
                          MPI_COMM_WORLD);
        }
#endif
        // Hermitian completion: chi0 = A + A^H (identical to the pair formula).
        for (int row = 0; row < nchannel; ++row)
        {
            for (int col = 0; col < nchannel; ++col)
            {
                const std::complex<double> a = partial[static_cast<std::size_t>(row) * static_cast<std::size_t>(nchannel)
                                          + static_cast<std::size_t>(col)];
                const std::complex<double> b = partial[static_cast<std::size_t>(col) * static_cast<std::size_t>(nchannel)
                                          + static_cast<std::size_t>(row)];
                result.chi0[static_cast<std::size_t>(ifreq)][static_cast<std::size_t>(row)][static_cast<std::size_t>(col)]
                    = a + std::conj(b);
            }
        }
    }
    return result;
}

} // namespace fe
} // namespace ModuleRI
