#include <chrono>
#include <cstdio>
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_chi0.h"
#ifdef __DELTA_ST_HIP
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_hip.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#ifdef __MPI
#include <mpi.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __MKL
#include <mkl_cblas.h>
#include <mkl_service.h>
#include <mkl_lapacke.h>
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
    const int nocc = static_cast<int>(input.occupied_energies.size());
    const int nfreq = static_cast<int>(input.frequencies.size());
    if (nocc == 0 || nfreq == 0 || input.occupied.empty())
    {
        throw std::invalid_argument("FE chi0 needs at least one source state, one projected state, and one frequency.");
    }
    if (!input.channel_sources_band_provider && static_cast<int>(input.channel_sources.size()) != nocc)
    {
        throw std::invalid_argument("FE chi0: channel_sources and occupied_energies differ in size.");
    }
    const bool use_band_provider = static_cast<bool>(input.channel_sources_band_provider);
    const int nchannel = use_band_provider ? input.num_channels_override
                                           : (input.channel_sources.empty() ? 0 : static_cast<int>(input.channel_sources[0].size()));
    if (nchannel <= 0) { throw std::invalid_argument("FE chi0 needs at least one channel."); }
    if (!use_band_provider)
    {
        for (const auto& per_state: input.channel_sources)
        {
            if (static_cast<int>(per_state.size()) != nchannel)
            {
                throw std::invalid_argument("FE chi0: every occupied state needs the same channel count.");
            }
        }
    }

    SternheimerFEChi0Result result;
    result.nchannels = nchannel;
    result.chi0.assign(static_cast<std::size_t>(nfreq),
                       std::vector<std::vector<std::complex<double>>>(
                           static_cast<std::size_t>(nchannel),
                           std::vector<std::complex<double>>(static_cast<std::size_t>(nchannel),
                                                            std::complex<double>(0.0, 0.0))));

    // Build ONE shared frequency- and state-independent Delta elimination structure.
    // All occupied states share the same occupied+retained projector, residuals, and FDM data;
    // only epsilon_occupied varies per state (passed via epsilon_occupied_override).
    const SternheimerFEDeltaPrepared prepared
        = prepare_sternheimer_fe_delta(hamiltonian, k, input.occupied_energies[0],
                                       input.occupied, input.retained, input.retained_energies);

    const int ndof = hamiltonian.system().ndof;
    const int nretained = static_cast<int>(prepared.residuals.size());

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

    // Order frequencies from highest omega to lowest omega for warm-starting.
    std::vector<int> freq_order(static_cast<std::size_t>(nfreq));
    for (int f = 0; f < nfreq; ++f) { freq_order[static_cast<std::size_t>(f)] = f; }
    std::sort(freq_order.begin(), freq_order.end(), [&](int a, int b) {
        return input.frequencies[static_cast<std::size_t>(a)] > input.frequencies[static_cast<std::size_t>(b)];
    });

    // Partial branch per frequency stored COLUMN-MAJOR:
    //   partial[col * nchannel + row] = -sum_n f_n <b_row | dpsi_{n,col}>.
    std::vector<std::vector<std::complex<double>>> partials(
        static_cast<std::size_t>(nfreq),
        std::vector<std::complex<double>>(static_cast<std::size_t>(nchannel) * static_cast<std::size_t>(nchannel),
                                          std::complex<double>(0.0, 0.0)));

    bool all_converged = true;
    int max_iterations = 0;
    double max_relative_residual = 0.0;

#ifdef __MKL
    // BLAS-3 batched contraction path:
    // For each occupied state n, pack B_n (ndof x nchannel) and V_n (nretained x nchannel),
    // solve channels in tiles using OpenMP (with 1 MKL thread per OpenMP thread),
    // then contract all (row, alpha) pairs via multi-threaded cblas_zgemm.
    int omp_threads = 1;
#ifdef _OPENMP
    omp_threads = omp_get_max_threads();
#endif
    int local_batch = 16;
    if (const char* lb_env = std::getenv("ABACUS_STERNHEIMER_FE_LOCAL_BATCH"))
    {
        const int parsed = std::atoi(lb_env);
        if (parsed >= 1 && parsed <= 128) { local_batch = parsed; }
    }
    const int total_ch = std::max(0, channel_end - channel_begin);
    // Keep enough tasks to feed all OpenMP threads cleanly
    if (total_ch > 0 && omp_threads > 1)
    {
        while (local_batch > 1 && (total_ch + local_batch - 1) / local_batch < omp_threads)
        {
            local_batch = std::max(1, local_batch / 2);
        }
    }
    const int nbatches = (total_ch + local_batch - 1) / std::max(1, local_batch);

    std::vector<std::complex<double>> b_flat;
    std::vector<std::complex<double>> v_flat;
    if (use_v_override && nretained > 0)
    {
        v_flat.resize(static_cast<std::size_t>(nretained) * static_cast<std::size_t>(nchannel));
    }
    const bool do_prof = (std::getenv("ABACUS_STERNHEIMER_FE_PROFILE") != nullptr);
    int prof_max_n = nocc;
    if (const char* pmn = std::getenv("ABACUS_STERNHEIMER_FE_PROFILE_MAX_N")) { const int v = std::atoi(pmn); if (v > 0 && v < prof_max_n) prof_max_n = v; }
    int prof_min_n = 0;
    if (const char* pmin = std::getenv("ABACUS_STERNHEIMER_FE_PROFILE_MIN_N")) { const int v = std::atoi(pmin); if (v > 0 && v < prof_max_n) prof_min_n = v; }
    double svd_tol = 1.0e-5;
    if (const char* svd_env = std::getenv("ABACUS_STERNHEIMER_FE_CHANNEL_SVD_TOL"))
    {
        const double parsed = std::atof(svd_env);
        if (parsed <= 0.0) { svd_tol = 0.0; }
        else if (parsed < 1.0) { svd_tol = parsed; }
    }
    bool hip_active = false;
#ifdef __DELTA_ST_HIP
    hip_active = sternheimer_fe_hip_enabled();
#endif
    int band_group = 1;
    if (!hip_active)
    {
        if (const char* bg_env = std::getenv("ABACUS_STERNHEIMER_FE_BAND_GROUP"))
        {
            const int parsed = std::atoi(bg_env);
            if (parsed > 1) { band_group = std::min(parsed, std::max(1, prof_max_n)); }
        }
    }
    std::vector<SternheimerFEBatchWorkspace> thread_ws(static_cast<std::size_t>(omp_threads));
    double t_src_all = 0.0;
    double t_contract_all = 0.0;
    double t_svd_all = 0.0;
    long long svd_rank_sum = 0;
    int svd_n_count = 0;
    const auto t_chi0_0 = std::chrono::steady_clock::now();


    if (band_group > 1 && total_ch == nchannel && total_ch > 0)
    {
        // Cap default local_batch on large FE meshes so thread_ws (omp_threads * cur_b * m * ndof)
        // stays bounded (~14 GB at lb=4 on 64 threads, ndof=230k vs ~120 GB at lb=32).
        int bg_lb = (ndof >= 100000) ? 4 : 8;
        if (const char* lb_env = std::getenv("ABACUS_STERNHEIMER_FE_LOCAL_BATCH"))
        {
            const int parsed = std::atoi(lb_env);
            if (parsed >= 1 && parsed <= 128) { bg_lb = parsed; }
        }
        local_batch = bg_lb;
        std::vector<std::complex<double>> gram_buf;
        std::vector<double> evals_buf;
        std::vector<std::complex<double>> tmp_nr_buf;

        for (int n0 = prof_min_n; n0 < prof_max_n; n0 += band_group)
        {
            const auto t_bg0 = std::chrono::steady_clock::now();
            int bg_max_it = 0;
            double bg_max_res = 0.0;
            struct BandGroupEntry
            {
                int n = 0;
                double occ = 1.0;
                double eps_n = 0.0;
                bool used_svd = false;
                int solve_ch = 0;
                std::vector<std::complex<double>> solve_b;
                std::vector<std::complex<double>> solve_v;
                std::vector<std::complex<double>> w_r;
                std::vector<std::vector<std::complex<double>>> t_rr;
            };
            std::vector<BandGroupEntry> group;
            const int n_end = std::min(prof_max_n, n0 + band_group);
            group.reserve(static_cast<std::size_t>(n_end - n0));

            for (int n = n0; n < n_end; ++n)
            {
                const double occ = use_occupations ? input.occupations[static_cast<std::size_t>(n)] : 1.0;
                if (occ == 0.0) { continue; }
                BandGroupEntry entry;
                entry.n = n;
                entry.occ = occ;
                entry.eps_n = input.occupied_energies[static_cast<std::size_t>(n)];
                if (b_flat.empty())
                {
                    b_flat.resize(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(nchannel));
                }
                if (use_band_provider)
                {
                    const auto t_src0 = std::chrono::steady_clock::now();
                    input.channel_sources_band_provider(n, b_flat.data());
                    t_src_all += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_src0).count();
                    if (use_v_override && nretained > 0)
                    {
#pragma omp parallel for schedule(static)
                        for (int row = 0; row < nchannel; ++row)
                        {
                            std::memcpy(&v_flat[static_cast<std::size_t>(row) * static_cast<std::size_t>(nretained)],
                                        input.channel_v_override[static_cast<std::size_t>(n)][static_cast<std::size_t>(row)].data(),
                                        static_cast<std::size_t>(nretained) * sizeof(std::complex<double>));
                        }
                    }
                }
                else
                {
                    const auto& sources_n = input.channel_sources[static_cast<std::size_t>(n)];
#pragma omp parallel for schedule(static)
                    for (int row = 0; row < nchannel; ++row)
                    {
                        std::memcpy(&b_flat[static_cast<std::size_t>(row) * static_cast<std::size_t>(ndof)],
                                    sources_n[static_cast<std::size_t>(row)].data(),
                                    static_cast<std::size_t>(ndof) * sizeof(std::complex<double>));
                        if (use_v_override && nretained > 0)
                        {
                            std::memcpy(&v_flat[static_cast<std::size_t>(row) * static_cast<std::size_t>(nretained)],
                                        input.channel_v_override[static_cast<std::size_t>(n)][static_cast<std::size_t>(row)].data(),
                                        static_cast<std::size_t>(nretained) * sizeof(std::complex<double>));
                        }
                    }
                }

                entry.solve_ch = total_ch;
                if ((svd_tol > 0.0 || (do_prof && n == 0)) && total_ch > 1)
                {
                    const auto t_s0 = std::chrono::steady_clock::now();
                    gram_buf.assign(static_cast<std::size_t>(total_ch) * static_cast<std::size_t>(total_ch),
                                    std::complex<double>(0.0, 0.0));
                    evals_buf.assign(static_cast<std::size_t>(total_ch), 0.0);
                    const int prev_m = mkl_set_num_threads_local(omp_threads);
                    const double d_one = 1.0, d_zero = 0.0;
                    cblas_zherk(CblasColMajor, CblasUpper, CblasConjTrans, total_ch, ndof,
                                d_one, b_flat.data(), ndof, d_zero, gram_buf.data(), total_ch);
                    if (use_v_override && nretained > 0)
                    {
                        cblas_zherk(CblasColMajor, CblasUpper, CblasConjTrans, total_ch, nretained,
                                    d_one, v_flat.data(), nretained, d_one, gram_buf.data(), total_ch);
                    }
                    const char jobz = (svd_tol > 0.0) ? 'V' : 'N';
                    LAPACKE_zheevd(LAPACK_COL_MAJOR, jobz, 'U', total_ch,
                                   reinterpret_cast<MKL_Complex16*>(gram_buf.data()), total_ch, evals_buf.data());
                    const double smax = std::sqrt(std::max(0.0, evals_buf.back()));
                    if (do_prof && n == 0)
                    {
                        int r3 = 0, r4 = 0, r5 = 0, r6 = 0;
                        for (double ev : evals_buf)
                        {
                            const double sv = std::sqrt(std::max(0.0, ev));
                            if (sv > 1e-3 * smax) ++r3;
                            if (sv > 1e-4 * smax) ++r4;
                            if (sv > 1e-5 * smax) ++r5;
                            if (sv > 1e-6 * smax) ++r6;
                        }
                        std::fprintf(stderr, "[FE-SVD] n=0 nch=%d smax=%.3e rank(1e-3)=%d rank(1e-4)=%d rank(1e-5)=%d rank(1e-6)=%d\n",
                                     total_ch, smax, r3, r4, r5, r6);
                        std::fflush(stderr);
                    }
                    if (svd_tol > 0.0 && smax > 0.0)
                    {
                        int first_keep = total_ch;
                        const double cut = svd_tol * smax;
                        for (int idx = 0; idx < total_ch; ++idx)
                        {
                            if (std::sqrt(std::max(0.0, evals_buf[static_cast<std::size_t>(idx)])) > cut)
                            {
                                first_keep = idx;
                                break;
                            }
                        }
                        const int rank = total_ch - first_keep;
                        if (rank > 0 && rank < total_ch)
                        {
                            entry.used_svd = true;
                            entry.solve_ch = rank;
                            entry.w_r.assign(gram_buf.begin() + static_cast<std::size_t>(first_keep) * static_cast<std::size_t>(total_ch),
                                             gram_buf.end());
                            entry.solve_b.resize(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(rank));
                            const std::complex<double> one(1.0, 0.0), zero(0.0, 0.0);
                            cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                        ndof, rank, total_ch,
                                        &one, b_flat.data(), ndof,
                                        entry.w_r.data(), total_ch,
                                        &zero, entry.solve_b.data(), ndof);
                            if (use_v_override && nretained > 0)
                            {
                                entry.solve_v.resize(static_cast<std::size_t>(nretained) * static_cast<std::size_t>(rank));
                                cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                            nretained, rank, total_ch,
                                            &one, v_flat.data(), nretained,
                                            entry.w_r.data(), total_ch,
                                            &zero, entry.solve_v.data(), nretained);
                            }
                        }
                    }
                    mkl_set_num_threads_local(prev_m);
                    t_svd_all += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_s0).count();
                }
                if (!entry.used_svd)
                {
                    entry.solve_b = b_flat;
                    if (use_v_override && nretained > 0) { entry.solve_v = v_flat; }
                }
                entry.t_rr.assign(static_cast<std::size_t>(nfreq),
                                  std::vector<std::complex<double>>(
                                      static_cast<std::size_t>(entry.solve_ch) * static_cast<std::size_t>(entry.solve_ch),
                                      std::complex<double>(0.0, 0.0)));
                svd_rank_sum += entry.solve_ch;
                ++svd_n_count;
                group.push_back(std::move(entry));
            }
            if (group.empty()) { continue; }

            struct BGTask { int g; int rel_begin; int rel_end; };
            std::vector<BGTask> tasks;
            const int G = static_cast<int>(group.size());
            // Balanced 1-wave or multi-wave partitioning across all G bands to eliminate stragglers
            const bool explicit_bg_lb = (std::getenv("ABACUS_STERNHEIMER_FE_LOCAL_BATCH") != nullptr
                                         && std::atoi(std::getenv("ABACUS_STERNHEIMER_FE_LOCAL_BATCH")) > 0);
            for (int g = 0; g < G; ++g)
            {
                const int sc = group[static_cast<std::size_t>(g)].solve_ch;
                const int ideal_g = std::max(1, omp_threads / G);
                int nb_g = std::max(1, (sc + bg_lb - 1) / std::max(1, bg_lb));
                if (!explicit_bg_lb && sc <= ideal_g * bg_lb)
                {
                    nb_g = std::min(sc, ideal_g);
                }
                else if (nb_g > ideal_g && nb_g <= (ideal_g * 5) / 4 && sc <= ideal_g * (bg_lb + 2))
                {
                    // Snap slight overshoot only when batch width stays near bg_lb.
                    nb_g = ideal_g;
                }
                for (int ib = 0; ib < nb_g; ++ib)
                {
                    const int rb = (ib * sc) / nb_g;
                    const int re = ((ib + 1) * sc) / nb_g;
                    if (re > rb) { tasks.push_back({g, rb, re}); }
                }
            }
            // Interleave tasks across bands so dynamic scheduling balances cleanly
            const int ntasks = static_cast<int>(tasks.size());
#ifdef _OPENMP
            omp_set_max_active_levels(1);
#endif
#pragma omp parallel num_threads(omp_threads)
            {
                const int prev_mkl = mkl_set_num_threads_local(1);
                bool local_conv = true;
                int local_max_it = 0;
                double local_max_res = 0.0;
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                SternheimerFEBatchWorkspace* my_ws = &thread_ws[static_cast<std::size_t>(tid)];
                std::vector<std::complex<double>> prev_ext;
                const std::complex<double> one(1.0, 0.0);
                const std::complex<double> zero(0.0, 0.0);

#pragma omp for schedule(dynamic)
                for (int it = 0; it < ntasks; ++it)
                {
                    const BGTask& tk = tasks[static_cast<std::size_t>(it)];
                    BandGroupEntry& ge = group[static_cast<std::size_t>(tk.g)];
                    const int cur_b = tk.rel_end - tk.rel_begin;
                    const std::complex<double>* src_b
                        = ge.solve_b.data() + static_cast<std::size_t>(tk.rel_begin) * static_cast<std::size_t>(ndof);
                    const std::complex<double>* v_b
                        = (use_v_override && nretained > 0)
                              ? (ge.solve_v.data() + static_cast<std::size_t>(tk.rel_begin) * static_cast<std::size_t>(nretained))
                              : nullptr;
                    prev_ext.clear();
                    for (int fi = 0; fi < nfreq; ++fi)
                    {
                        const int ifreq = freq_order[static_cast<std::size_t>(fi)];
                        const double omega = input.frequencies[static_cast<std::size_t>(ifreq)];
                        SternheimerFEBatchSolveResult bres = solve_sternheimer_fe_delta_prepared_batch(
                            hamiltonian, k, prepared, omega, cur_b, src_b, options,
                            v_b, prev_ext.empty() ? nullptr : prev_ext.data(), &ge.eps_n, my_ws);
                        if (!bres.all_converged) { local_conv = false; }
                        local_max_it = std::max(local_max_it, bres.max_iterations);
                        local_max_res = std::max(local_max_res, bres.max_relative_residual);

                        const std::complex<double>* x_ptr
                            = use_v_override ? bres.external_flat.data() : bres.solution_flat.data();
                        std::complex<double>* t_col
                            = ge.t_rr[static_cast<std::size_t>(ifreq)].data()
                              + static_cast<std::size_t>(tk.rel_begin) * static_cast<std::size_t>(ge.solve_ch);
                        cblas_zgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                    ge.solve_ch, cur_b, ndof,
                                    &one, ge.solve_b.data(), ndof,
                                    x_ptr, ndof,
                                    &zero, t_col, ge.solve_ch);
                        if (use_v_override && nretained > 0)
                        {
                            cblas_zgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                        ge.solve_ch, cur_b, nretained,
                                        &one, ge.solve_v.data(), nretained,
                                        bres.coefficients_flat.data(), nretained,
                                        &one, t_col, ge.solve_ch);
                        }
                        prev_ext = std::move(bres.external_flat);
                    }
                }
                mkl_set_num_threads_local(prev_mkl);
#pragma omp critical
                {
                    if (!local_conv) { all_converged = false; }
                    bg_max_it = std::max(bg_max_it, local_max_it);
                    bg_max_res = std::max(bg_max_res, local_max_res);
                    max_iterations = std::max(max_iterations, local_max_it);
                    max_relative_residual = std::max(max_relative_residual, local_max_res);
                }
            }

            // Fast multi-threaded W_r * T_rr * W_r^H accumulation into partials
            const auto t_c0 = std::chrono::steady_clock::now();
            const int prev_mkl = mkl_set_num_threads_local(omp_threads);
            const std::complex<double> one(1.0, 0.0);
            const std::complex<double> zero(0.0, 0.0);
            for (int g = 0; g < G; ++g)
            {
                const BandGroupEntry& ge = group[static_cast<std::size_t>(g)];
                const std::complex<double> minus_occ(-ge.occ, 0.0);
                if (ge.used_svd)
                {
                    tmp_nr_buf.resize(static_cast<std::size_t>(nchannel) * static_cast<std::size_t>(ge.solve_ch));
                    for (int ifreq = 0; ifreq < nfreq; ++ifreq)
                    {
                        std::complex<double>* p_tile = partials[static_cast<std::size_t>(ifreq)].data();
                        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    nchannel, ge.solve_ch, ge.solve_ch,
                                    &one, ge.w_r.data(), total_ch,
                                    ge.t_rr[static_cast<std::size_t>(ifreq)].data(), ge.solve_ch,
                                    &zero, tmp_nr_buf.data(), nchannel);
                        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                    nchannel, total_ch, ge.solve_ch,
                                    &minus_occ, tmp_nr_buf.data(), nchannel,
                                    ge.w_r.data(), total_ch,
                                    &one, p_tile, nchannel);
                    }
                }
                else
                {
                    for (int ifreq = 0; ifreq < nfreq; ++ifreq)
                    {
                        std::complex<double>* p_tile = partials[static_cast<std::size_t>(ifreq)].data();
                        const auto& trr = ge.t_rr[static_cast<std::size_t>(ifreq)];
#pragma omp parallel for schedule(static)
                        for (std::size_t idx = 0; idx < trr.size(); ++idx)
                        {
                            p_tile[idx] += minus_occ * trr[idx];
                        }
                    }
                }
            }
            mkl_set_num_threads_local(prev_mkl);
            t_contract_all += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_c0).count();
            if (do_prof)
            {
                const double bg_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_bg0).count();
                std::fprintf(stderr, "[FE-BG] bands=%d..%d wall=%.2fs max_iter=%d max_res=%.2e\n",
                             n0, n_end - 1, bg_wall, bg_max_it, bg_max_res);
                std::fflush(stderr);
            }
        }
    }
    else
    {
    std::vector<std::vector<std::complex<double>>> x_all;
    std::vector<std::vector<std::complex<double>>> c_all;
    if (use_v_override && nretained > 0)
    {
        c_all.assign(
            static_cast<std::size_t>(nfreq),
            std::vector<std::complex<double>>(static_cast<std::size_t>(nretained) * static_cast<std::size_t>(std::max(1, total_ch))));
    }

    std::vector<std::complex<double>> gram_buf;
    std::vector<double> evals_buf;
    std::vector<std::complex<double>> b_comp;
    std::vector<std::complex<double>> v_comp;
    std::vector<std::complex<double>> t_rr_buf;
    std::vector<std::complex<double>> tmp_nr_buf;
    for (int n = 0; n < prof_max_n; ++n)
    {
        const double occ = use_occupations ? input.occupations[static_cast<std::size_t>(n)] : 1.0;
        if (occ == 0.0) { continue; }
        const double eps_n = input.occupied_energies[static_cast<std::size_t>(n)];
#ifdef __DELTA_ST_HIP
        if (hip_active && svd_tol == 0.0 && !use_v_override && nretained == 0 && total_ch > 0
            && input.quad_weights_ptr != nullptr && input.vtilde_quad_ptr != nullptr
            && input.src_u_quad_ptr != nullptr
            && static_cast<std::size_t>(n) < input.src_u_quad_ptr->size())
        {
            if (assemble_sternheimer_fe_chi0_band_hip(
                    hamiltonian, k, prepared, input.frequencies, freq_order,
                    eps_n, occ, nchannel, channel_begin, channel_end,
                    nullptr, options, &thread_ws[0], partials,
                    all_converged, max_iterations, max_relative_residual, t_contract_all,
                    input.quad_weights_ptr, input.vtilde_quad_ptr,
                    &(*input.src_u_quad_ptr)[static_cast<std::size_t>(n)], &t_src_all))
            {
                svd_rank_sum += total_ch;
                ++svd_n_count;
                local_batch = sternheimer_fe_hip_batch_size();
                continue;
            }
        }
#endif
        if (b_flat.empty())
        {
            b_flat.resize(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(nchannel));
        }
        if (use_band_provider)
        {
            const auto t_src0 = std::chrono::steady_clock::now();
            input.channel_sources_band_provider(n, b_flat.data());
            t_src_all += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_src0).count();
            if (use_v_override && nretained > 0)
            {
#pragma omp parallel for schedule(static)
                for (int row = 0; row < nchannel; ++row)
                {
                    std::memcpy(&v_flat[static_cast<std::size_t>(row) * static_cast<std::size_t>(nretained)],
                                input.channel_v_override[static_cast<std::size_t>(n)][static_cast<std::size_t>(row)].data(),
                                static_cast<std::size_t>(nretained) * sizeof(std::complex<double>));
                }
            }
        }
        else
        {
            const auto& sources_n = input.channel_sources[static_cast<std::size_t>(n)];
#pragma omp parallel for schedule(static)
            for (int row = 0; row < nchannel; ++row)
            {
                std::memcpy(&b_flat[static_cast<std::size_t>(row) * static_cast<std::size_t>(ndof)],
                            sources_n[static_cast<std::size_t>(row)].data(),
                            static_cast<std::size_t>(ndof) * sizeof(std::complex<double>));
                if (use_v_override && nretained > 0)
                {
                    std::memcpy(&v_flat[static_cast<std::size_t>(row) * static_cast<std::size_t>(nretained)],
                                input.channel_v_override[static_cast<std::size_t>(n)][static_cast<std::size_t>(row)].data(),
                                static_cast<std::size_t>(nretained) * sizeof(std::complex<double>));
                }
            }
        }

        const std::complex<double>* b_tile_ptr
            = b_flat.data() + static_cast<std::size_t>(channel_begin) * static_cast<std::size_t>(ndof);
        const std::complex<double>* v_tile_ptr
            = (use_v_override && nretained > 0)
                  ? (v_flat.data() + static_cast<std::size_t>(channel_begin) * static_cast<std::size_t>(nretained))
                  : nullptr;

        bool used_svd = false;
        int solve_ch = total_ch;
        const std::complex<double>* solve_b_ptr = b_tile_ptr;
        const std::complex<double>* solve_v_ptr = v_tile_ptr;
        const std::complex<double>* w_r_ptr = nullptr;

        if ((svd_tol > 0.0 || (do_prof && n == 0)) && total_ch > 1)
        {
            const auto t_s0 = std::chrono::steady_clock::now();
            gram_buf.assign(static_cast<std::size_t>(total_ch) * static_cast<std::size_t>(total_ch),
                            std::complex<double>(0.0, 0.0));
            evals_buf.assign(static_cast<std::size_t>(total_ch), 0.0);
            const int prev_m = mkl_set_num_threads_local(omp_threads);
            const double d_one = 1.0, d_zero = 0.0;
            cblas_zherk(CblasColMajor, CblasUpper, CblasConjTrans, total_ch, ndof,
                        d_one, b_tile_ptr, ndof, d_zero, gram_buf.data(), total_ch);
            if (use_v_override && nretained > 0)
            {
                cblas_zherk(CblasColMajor, CblasUpper, CblasConjTrans, total_ch, nretained,
                            d_one, v_tile_ptr, nretained, d_one, gram_buf.data(), total_ch);
            }
            const char jobz = (svd_tol > 0.0) ? 'V' : 'N';
            LAPACKE_zheevd(LAPACK_COL_MAJOR, jobz, 'U', total_ch,
                           reinterpret_cast<MKL_Complex16*>(gram_buf.data()), total_ch, evals_buf.data());
            const double smax = std::sqrt(std::max(0.0, evals_buf.back()));
            if (do_prof && n == 0)
            {
                int r3 = 0, r4 = 0, r5 = 0, r6 = 0;
                for (double ev : evals_buf)
                {
                    const double sv = std::sqrt(std::max(0.0, ev));
                    if (sv > 1e-3 * smax) ++r3;
                    if (sv > 1e-4 * smax) ++r4;
                    if (sv > 1e-5 * smax) ++r5;
                    if (sv > 1e-6 * smax) ++r6;
                }
                std::fprintf(stderr, "[FE-SVD] n=0 nch=%d smax=%.3e rank(1e-3)=%d rank(1e-4)=%d rank(1e-5)=%d rank(1e-6)=%d%c",
                             total_ch, smax, r3, r4, r5, r6, 10);
                std::fflush(stderr);
            }
            if (svd_tol > 0.0 && smax > 0.0)
            {
                int k_start = total_ch;
                const double thresh = svd_tol * smax;
                for (int k = 0; k < total_ch; ++k)
                {
                    if (std::sqrt(std::max(0.0, evals_buf[static_cast<std::size_t>(k)])) > thresh)
                    {
                        k_start = k;
                        break;
                    }
                }
                const int rank_n = total_ch - k_start;
                if (rank_n <= 0)
                {
                    mkl_set_num_threads_local(prev_m);
                    t_svd_all += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_s0).count();
                    continue;
                }
                if (rank_n < total_ch)
                {
                    w_r_ptr = gram_buf.data() + static_cast<std::size_t>(k_start) * static_cast<std::size_t>(total_ch);
                    b_comp.resize(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(rank_n));
                    const std::complex<double> one(1.0, 0.0), zero(0.0, 0.0);
                    cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                ndof, rank_n, total_ch,
                                &one, b_tile_ptr, ndof, w_r_ptr, total_ch, &zero, b_comp.data(), ndof);
                    if (use_v_override && nretained > 0)
                    {
                        v_comp.resize(static_cast<std::size_t>(nretained) * static_cast<std::size_t>(rank_n));
                        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    nretained, rank_n, total_ch,
                                    &one, v_tile_ptr, nretained, w_r_ptr, total_ch, &zero, v_comp.data(), nretained);
                        solve_v_ptr = v_comp.data();
                    }
                    solve_b_ptr = b_comp.data();
                    solve_ch = rank_n;
                    used_svd = true;
                }
            }
            mkl_set_num_threads_local(prev_m);
            t_svd_all += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_s0).count();
        }
        svd_rank_sum += solve_ch;
        ++svd_n_count;

#ifdef __DELTA_ST_HIP
        if (hip_active && !used_svd && !use_v_override && nretained == 0 && total_ch > 0)
        {
            if (assemble_sternheimer_fe_chi0_band_hip(
                    hamiltonian, k, prepared, input.frequencies, freq_order,
                    eps_n, occ, nchannel, channel_begin, channel_end,
                    b_flat.data(), options, &thread_ws[0], partials,
                    all_converged, max_iterations, max_relative_residual, t_contract_all))
            {
                local_batch = sternheimer_fe_hip_batch_size();
                continue;
            }
        }
#endif
        if (x_all.empty())
        {
            x_all.assign(
                static_cast<std::size_t>(nfreq),
                std::vector<std::complex<double>>(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(std::max(1, total_ch))));
        }

        int outer_threads = hip_active ? 1 : omp_threads;
        if (!hip_active)
        {
            if (const char* ot_env = std::getenv("ABACUS_STERNHEIMER_FE_OUTER_THREADS"))
            {
                const int parsed = std::atoi(ot_env);
                if (parsed > 0 && parsed < outer_threads) { outer_threads = parsed; }
            }
        }
        int inner_threads = std::max(1, omp_threads / std::max(1, outer_threads));
        if (const char* it_env = std::getenv("ABACUS_STERNHEIMER_FE_INNER_THREADS"))
        {
            const int parsed = std::atoi(it_env);
            if (parsed > 0) { inner_threads = parsed; }
        }
#ifdef _OPENMP
        omp_set_max_active_levels((outer_threads > 1 && inner_threads > 1) ? 2 : 1);
#endif
        int nbatches_n = 1;
        if (solve_ch > 0)
        {
            if (hip_active)
            {
                int gpu_bs = 64;
#ifdef __DELTA_ST_HIP
                gpu_bs = sternheimer_fe_hip_batch_size();
#endif
                local_batch = gpu_bs;
                nbatches_n = std::max(1, (solve_ch + gpu_bs - 1) / std::max(1, gpu_bs));
            }
            else
            {
                const bool explicit_lb = (std::getenv("ABACUS_STERNHEIMER_FE_LOCAL_BATCH") != nullptr
                                          && std::atoi(std::getenv("ABACUS_STERNHEIMER_FE_LOCAL_BATCH")) > 0);
                if (explicit_lb)
                {
                    int lb_n = local_batch;
                    if (outer_threads > 1)
                    {
                        while (lb_n > 1 && (solve_ch + lb_n - 1) / lb_n < outer_threads)
                        {
                            lb_n = std::max(1, lb_n / 2);
                        }
                    }
                    nbatches_n = (solve_ch + lb_n - 1) / std::max(1, lb_n);
                }
                else
                {
                    // Exact balanced wave partitioning: eliminate partial tail waves completely
                    const int waves = (solve_ch > outer_threads * 48) ? 2 : 1;
                    nbatches_n = std::min(solve_ch, std::max(1, waves * outer_threads));
                }
            }
        }

        auto run_batch = [&](const int ib,
                             SternheimerFEBatchWorkspace* my_ws,
                             std::vector<std::complex<double>>& prev_ext,
                             bool& local_conv,
                             int& local_max_it,
                             double& local_max_res) {
            const int rel_begin = (ib * solve_ch) / nbatches_n;
            const int rel_end = ((ib + 1) * solve_ch) / nbatches_n;
            const int cur_b = rel_end - rel_begin;
            const std::complex<double>* src_b
                = solve_b_ptr + static_cast<std::size_t>(rel_begin) * static_cast<std::size_t>(ndof);
            const std::complex<double>* v_b
                = (use_v_override && nretained > 0)
                      ? (solve_v_ptr + static_cast<std::size_t>(rel_begin) * static_cast<std::size_t>(nretained))
                      : nullptr;
            prev_ext.clear();
            for (int fi = 0; fi < nfreq; ++fi)
            {
                const int ifreq = freq_order[static_cast<std::size_t>(fi)];
                const double omega = input.frequencies[static_cast<std::size_t>(ifreq)];
                SternheimerFEBatchSolveResult bres = solve_sternheimer_fe_delta_prepared_batch(
                    hamiltonian, k, prepared, omega, cur_b, src_b, options,
                    v_b, prev_ext.empty() ? nullptr : prev_ext.data(), &eps_n, my_ws);
                if (!bres.all_converged) { local_conv = false; }
                local_max_it = std::max(local_max_it, bres.max_iterations);
                local_max_res = std::max(local_max_res, bres.max_relative_residual);

                const std::complex<double>* x_ptr
                    = use_v_override ? bres.external_flat.data() : bres.solution_flat.data();
                std::memcpy(&x_all[static_cast<std::size_t>(ifreq)]
                                  [static_cast<std::size_t>(rel_begin) * static_cast<std::size_t>(ndof)],
                            x_ptr,
                            static_cast<std::size_t>(ndof) * static_cast<std::size_t>(cur_b) * sizeof(std::complex<double>));
                if (use_v_override && nretained > 0)
                {
                    std::memcpy(&c_all[static_cast<std::size_t>(ifreq)]
                                      [static_cast<std::size_t>(rel_begin) * static_cast<std::size_t>(nretained)],
                                bres.coefficients_flat.data(),
                                static_cast<std::size_t>(nretained) * static_cast<std::size_t>(cur_b) * sizeof(std::complex<double>));
                }
                prev_ext = std::move(bres.external_flat);
            }
        };

        if (outer_threads <= 1)
        {
            const int prev_mkl = mkl_set_num_threads_local(inner_threads);
            bool local_conv = true;
            int local_max_it = 0;
            double local_max_res = 0.0;
            std::vector<std::complex<double>> prev_ext;
            for (int ib = 0; ib < nbatches_n; ++ib)
            {
                run_batch(ib, &thread_ws[0], prev_ext, local_conv, local_max_it, local_max_res);
            }
            mkl_set_num_threads_local(prev_mkl);
            if (!local_conv) { all_converged = false; }
            max_iterations = std::max(max_iterations, local_max_it);
            max_relative_residual = std::max(max_relative_residual, local_max_res);
        }
        else
        {
#pragma omp parallel num_threads(outer_threads)
            {
                const int prev_mkl = mkl_set_num_threads_local(inner_threads);
                bool local_conv = true;
                int local_max_it = 0;
                double local_max_res = 0.0;
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                std::vector<std::complex<double>> prev_ext;
#pragma omp for schedule(dynamic)
                for (int ib = 0; ib < nbatches_n; ++ib)
                {
                    run_batch(ib, &thread_ws[static_cast<std::size_t>(tid)], prev_ext, local_conv, local_max_it, local_max_res);
                }
                mkl_set_num_threads_local(prev_mkl);
#pragma omp critical
                {
                    if (!local_conv) { all_converged = false; }
                    max_iterations = std::max(max_iterations, local_max_it);
                    max_relative_residual = std::max(max_relative_residual, local_max_res);
                }
            }
        }

        // Single multi-threaded BLAS-3 contraction over all solved columns
        if (solve_ch > 0)
        {
            const auto t_c0 = std::chrono::steady_clock::now();
            const int prev_mkl = mkl_set_num_threads_local(omp_threads);
            const std::complex<double> minus_occ(-occ, 0.0);
            const std::complex<double> one(1.0, 0.0);
            const std::complex<double> zero(0.0, 0.0);
            if (!used_svd)
            {
                bool gpu_contracted = false;
#ifdef __DELTA_ST_HIP
                if (hip_active)
                {
                    gpu_contracted = contract_sternheimer_fe_chi0_hip(
                        nchannel, total_ch, ndof, nfreq, occ,
                        b_flat.data(), x_all, channel_begin, partials);
                }
#endif
                for (int ifreq = 0; ifreq < nfreq; ++ifreq)
                {
                    std::complex<double>* p_tile
                        = partials[static_cast<std::size_t>(ifreq)].data()
                          + static_cast<std::size_t>(channel_begin) * static_cast<std::size_t>(nchannel);
                    if (!gpu_contracted)
                    {
                        cblas_zgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                    nchannel, total_ch, ndof,
                                    &minus_occ, b_flat.data(), ndof,
                                    x_all[static_cast<std::size_t>(ifreq)].data(), ndof,
                                    &one, p_tile, nchannel);
                    }
                    if (use_v_override && nretained > 0)
                    {
                        cblas_zgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                    nchannel, total_ch, nretained,
                                    &minus_occ, v_flat.data(), nretained,
                                    c_all[static_cast<std::size_t>(ifreq)].data(), nretained,
                                    &one, p_tile, nchannel);
                    }
                }
            }
            else if (total_ch == nchannel)
            {
                t_rr_buf.resize(static_cast<std::size_t>(solve_ch) * static_cast<std::size_t>(solve_ch));
                tmp_nr_buf.resize(static_cast<std::size_t>(nchannel) * static_cast<std::size_t>(solve_ch));
                for (int ifreq = 0; ifreq < nfreq; ++ifreq)
                {
                    std::complex<double>* p_tile = partials[static_cast<std::size_t>(ifreq)].data();
                    cblas_zgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                solve_ch, solve_ch, ndof,
                                &one, solve_b_ptr, ndof,
                                x_all[static_cast<std::size_t>(ifreq)].data(), ndof,
                                &zero, t_rr_buf.data(), solve_ch);
                    if (use_v_override && nretained > 0)
                    {
                        cblas_zgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                    solve_ch, solve_ch, nretained,
                                    &one, solve_v_ptr, nretained,
                                    c_all[static_cast<std::size_t>(ifreq)].data(), nretained,
                                    &one, t_rr_buf.data(), solve_ch);
                    }
                    cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                nchannel, solve_ch, solve_ch,
                                &one, w_r_ptr, total_ch, t_rr_buf.data(), solve_ch,
                                &zero, tmp_nr_buf.data(), nchannel);
                    cblas_zgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                nchannel, total_ch, solve_ch,
                                &minus_occ, tmp_nr_buf.data(), nchannel, w_r_ptr, total_ch,
                                &one, p_tile, nchannel);
                }
            }
            else
            {
                tmp_nr_buf.resize(static_cast<std::size_t>(nchannel) * static_cast<std::size_t>(solve_ch));
                for (int ifreq = 0; ifreq < nfreq; ++ifreq)
                {
                    std::complex<double>* p_tile
                        = partials[static_cast<std::size_t>(ifreq)].data()
                          + static_cast<std::size_t>(channel_begin) * static_cast<std::size_t>(nchannel);
                    cblas_zgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                nchannel, solve_ch, ndof,
                                &one, b_flat.data(), ndof,
                                x_all[static_cast<std::size_t>(ifreq)].data(), ndof,
                                &zero, tmp_nr_buf.data(), nchannel);
                    if (use_v_override && nretained > 0)
                    {
                        cblas_zgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                    nchannel, solve_ch, nretained,
                                    &one, v_flat.data(), nretained,
                                    c_all[static_cast<std::size_t>(ifreq)].data(), nretained,
                                    &one, tmp_nr_buf.data(), nchannel);
                    }
                    cblas_zgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                nchannel, total_ch, solve_ch,
                                &minus_occ, tmp_nr_buf.data(), nchannel, w_r_ptr, total_ch,
                                &one, p_tile, nchannel);
                }
            }
            mkl_set_num_threads_local(prev_mkl);
            t_contract_all += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_c0).count();
        }
    }
    }
    if (do_prof) {
        double tp=0, th=0, tr=0, tf=0; long long na=0, nf=0, ns=0, ti=0;
        for (const auto& w : thread_ws) { tp += w.t_proj; th += w.t_ham; tr += w.t_res; tf += w.t_fdm; na += w.n_apply_cols; nf += w.n_fdm_cols; ns += w.n_solves; ti += w.total_iters; }
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_chi0_0).count();
        const double avg_rank = svd_n_count > 0 ? double(svd_rank_sum) / double(svd_n_count) : double(total_ch);
        std::fprintf(stderr, "[FE-PROF] wall=%.2fs nocc_done=%d nch=%d avg_rank=%.1f svd_tol=%.1e nblock=%d nret=%d lb=%d thr=%d avg_iter=%.2f | thread_sum(s): proj=%.1f ham=%.1f res=%.1f fdm=%.1f | src=%.2fs svd=%.2fs contract=%.2fs%c",
                     wall, prof_max_n, total_ch, avg_rank, svd_tol, static_cast<int>(prepared.block.size()), nretained, local_batch, omp_threads, ns > 0 ? double(ti)/double(ns) : 0.0, tp, th, tr, tf, t_src_all, t_svd_all, t_contract_all, 10);
        std::fflush(stderr);
    }
#else
    if (use_band_provider)
    {
        std::vector<std::complex<double>> b_flat_n(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(nchannel));
        for (int n = 0; n < nocc; ++n)
        {
            const double occ = use_occupations ? input.occupations[static_cast<std::size_t>(n)] : 1.0;
            if (occ == 0.0) { continue; }
            const double eps_n = input.occupied_energies[static_cast<std::size_t>(n)];
            input.channel_sources_band_provider(n, b_flat_n.data());
#pragma omp parallel for schedule(dynamic)
            for (int alpha = channel_begin; alpha < channel_end; ++alpha)
            {
                bool local_converged = true;
                int local_max_iter = 0;
                double local_max_res = 0.0;
                const std::complex<double>* src_ptr = b_flat_n.data() + static_cast<std::size_t>(alpha) * static_cast<std::size_t>(ndof);
                std::vector<std::complex<double>> source_n_alpha(src_ptr, src_ptr + ndof);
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
                        hamiltonian, k, prepared, omega, source_n_alpha, options,
                        v_override_ptr, prev_external.empty() ? nullptr : &prev_external, &eps_n);
                    prev_external = solve.external;
                    if (!solve.converged || solve.relative_residual > options.tolerance * 10.0) { local_converged = false; }
                    local_max_iter = std::max(local_max_iter, solve.iterations);
                    local_max_res = std::max(local_max_res, solve.relative_residual);
                    auto& partial = partials[static_cast<std::size_t>(ifreq)];
                    const auto& x_vec = use_v_override ? solve.external : solve.solution;
                    for (int row = 0; row < nchannel; ++row)
                    {
                        const std::complex<double>* brow = b_flat_n.data() + static_cast<std::size_t>(row) * static_cast<std::size_t>(ndof);
                        std::complex<double> sum(0.0, 0.0);
                        for (int i = 0; i < ndof; ++i) { sum += std::conj(brow[i]) * x_vec[static_cast<std::size_t>(i)]; }
                        std::complex<double> entry = -sum;
                        if (use_v_override)
                        {
                            const auto& v_row = input.channel_v_override[static_cast<std::size_t>(n)][static_cast<std::size_t>(row)];
                            for (std::size_t a = 0; a < solve.coefficients.size(); ++a)
                            {
                                entry -= std::conj(v_row[a]) * solve.coefficients[a];
                            }
                        }
                        partial[static_cast<std::size_t>(alpha) * static_cast<std::size_t>(nchannel)
                                + static_cast<std::size_t>(row)]
                            += occ * entry;
                    }
                }
#pragma omp critical
                {
                    if (!local_converged) { all_converged = false; }
                    max_iterations = std::max(max_iterations, local_max_iter);
                    max_relative_residual = std::max(max_relative_residual, local_max_res);
                }
            }
        }
    }
    else
    {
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
                const double eps_n = input.occupied_energies[static_cast<std::size_t>(n)];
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
                        hamiltonian, k, prepared, omega, source_n_alpha, options,
                        v_override_ptr, prev_external.empty() ? nullptr : &prev_external, &eps_n);
                    prev_external = solve.external;
                    if (!solve.converged || solve.relative_residual > options.tolerance * 10.0) { local_converged = false; }
                    local_max_iter = std::max(local_max_iter, solve.iterations);
                    local_max_res = std::max(local_max_res, solve.relative_residual);
                    auto& partial = partials[static_cast<std::size_t>(ifreq)];
                    for (int row = 0; row < nchannel; ++row)
                    {
                        const auto& b_row = input.channel_sources[static_cast<std::size_t>(n)][static_cast<std::size_t>(row)];
                        std::complex<double> entry(0.0, 0.0);
                        if (use_v_override)
                        {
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
                        partial[static_cast<std::size_t>(alpha) * static_cast<std::size_t>(nchannel)
                                + static_cast<std::size_t>(row)]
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
    }
#endif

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
        // Hermitian completion: chi0 = A + A^H (partial is column-major: A_{row,col} = partial[col*nchannel + row]).
        for (int row = 0; row < nchannel; ++row)
        {
            for (int col = 0; col < nchannel; ++col)
            {
                const std::complex<double> a = partial[static_cast<std::size_t>(col) * static_cast<std::size_t>(nchannel)
                                          + static_cast<std::size_t>(row)];
                const std::complex<double> b = partial[static_cast<std::size_t>(row) * static_cast<std::size_t>(nchannel)
                                          + static_cast<std::size_t>(col)];
                result.chi0[static_cast<std::size_t>(ifreq)][static_cast<std::size_t>(row)][static_cast<std::size_t>(col)]
                    = a + std::conj(b);
            }
        }
    }
    if (std::getenv("ABACUS_STERNHEIMER_FE_PROFILE") != nullptr && nfreq > 0 && nchannel > 0)
    {
        double tr0 = 0.0, frob2 = 0.0;
        for (int r = 0; r < nchannel; ++r)
        {
            tr0 += result.chi0[0][static_cast<std::size_t>(r)][static_cast<std::size_t>(r)].real();
            for (int c = 0; c < nchannel; ++c)
            {
                frob2 += std::norm(result.chi0[0][static_cast<std::size_t>(r)][static_cast<std::size_t>(c)]);
            }
        }
        std::fprintf(stderr, "[FE-CHI0-CHECK] ifreq=0 tr=%.12e frob=%.12e\n", tr0, std::sqrt(frob2));
        std::fflush(stderr);
    }
    return result;
}

} // namespace fe
} // namespace ModuleRI
