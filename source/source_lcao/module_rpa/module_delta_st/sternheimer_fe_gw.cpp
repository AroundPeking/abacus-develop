#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_gw.h"

#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_assembly.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_mesh.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_transfer.h"
#ifdef __DELTA_ST_HIP
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_hip.h"
#endif
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sys/stat.h>
#ifdef __MPI
#include <mpi.h>
#endif

#include <algorithm>
#include <cmath>
#include <stdexcept>

extern "C" {
void zheev_(const char* jobz, const char* uplo, const int* n,
            std::complex<double>* a, const int* lda, double* w,
            std::complex<double>* work, const int* lwork, double* rwork, int* info);
void zgemm_(const char* transa, const char* transb, const int* m, const int* n, const int* k,
            const std::complex<double>* alpha, const std::complex<double>* a, const int* lda,
            const std::complex<double>* b, const int* ldb, const std::complex<double>* beta,
            std::complex<double>* c, const int* ldc);
}

namespace ModuleRI
{
namespace fe
{
namespace
{
using Complex = std::complex<double>;

std::uint64_t splitmix64(std::uint64_t x)
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
} // namespace

SternheimerFEGWRitzControl build_fe_gw_ritz_control_space(
    const SternheimerFEHamiltonian& hamiltonian,
    const double k[3],
    const std::vector<std::vector<Complex>>& candidates)
{
    SternheimerFEGWRitzControl result;
    if (candidates.empty()) return result;

    const SternheimerFESystem& system = hamiltonian.system();
    const int ndof = system.ndof;
    std::vector<std::vector<Complex>> ortho = candidates;
    orthonormalize_sternheimer_fe_block(system, ortho);
    const int nctrl = static_cast<int>(ortho.size());
    if (nctrl == 0) return result;

    // Build H_proj(a, b) = <ortho_a | H(k) | ortho_b>
    std::vector<Complex> h_proj(static_cast<std::size_t>(nctrl) * nctrl, Complex(0.0, 0.0));
    std::vector<Complex> hv(static_cast<std::size_t>(ndof));
    for (int b = 0; b < nctrl; ++b)
    {
        hamiltonian.apply(k, ortho[static_cast<std::size_t>(b)], hv);
        for (int a = 0; a <= b; ++a)
        {
            Complex val(0.0, 0.0);
            const auto& va = ortho[static_cast<std::size_t>(a)];
            for (int i = 0; i < ndof; ++i) val += std::conj(va[i]) * hv[i];
            h_proj[static_cast<std::size_t>(a) + static_cast<std::size_t>(b) * nctrl] = val;
            if (a != b)
                h_proj[static_cast<std::size_t>(b) + static_cast<std::size_t>(a) * nctrl] = std::conj(val);
        }
    }

    // Diagonalize Hermitian H_proj
    std::vector<double> w(static_cast<std::size_t>(nctrl), 0.0);
    std::vector<double> rwork(static_cast<std::size_t>(std::max(1, 3 * nctrl - 2)), 0.0);
    Complex work_query(0.0, 0.0);
    int lwork = -1;
    int info = 0;
    const char jobz = 'V';
    const char uplo = 'U';
    zheev_(&jobz, &uplo, &nctrl, h_proj.data(), &nctrl, w.data(), &work_query, &lwork, rwork.data(), &info);
    lwork = std::max(1, static_cast<int>(work_query.real()));
    std::vector<Complex> work(static_cast<std::size_t>(lwork));
    zheev_(&jobz, &uplo, &nctrl, h_proj.data(), &nctrl, w.data(), work.data(), &lwork, rwork.data(), &info);
    if (info != 0) throw std::runtime_error("build_fe_gw_ritz_control_space: zheev failed");

    // Rotate ortho vectors into Ritz eigenbasis
    result.energies_ha = std::move(w);
    result.vectors.assign(static_cast<std::size_t>(nctrl), std::vector<Complex>(static_cast<std::size_t>(ndof), Complex(0.0, 0.0)));
    for (int a = 0; a < nctrl; ++a)
    {
        auto& out_vec = result.vectors[static_cast<std::size_t>(a)];
        for (int b = 0; b < nctrl; ++b)
        {
            const Complex coeff = h_proj[static_cast<std::size_t>(b) + static_cast<std::size_t>(a) * nctrl];
            const auto& in_vec = ortho[static_cast<std::size_t>(b)];
            for (int i = 0; i < ndof; ++i) out_vec[i] += coeff * in_vec[i];
        }
    }
    return result;
}

std::vector<Complex> make_fe_gw_z4_dual_samples(
    int ndof,
    int nsamples,
    std::int64_t sample_begin,
    std::uint64_t seed,
    std::uint64_t k_tag)
{
    if (ndof <= 0 || nsamples <= 0 || sample_begin < 0)
        throw std::invalid_argument("Invalid dimensions for FE GW Z4 samples");
    static const Complex kPhases[4] = {
        Complex(1.0, 0.0), Complex(-1.0, 0.0), Complex(0.0, 1.0), Complex(0.0, -1.0)
    };
    std::vector<Complex> z(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(nsamples));
    for (int s = 0; s < nsamples; ++s)
    {
        const std::uint64_t s_key = splitmix64(
            seed ^ (k_tag * 0x9e3779b97f4a7c15ULL) ^
            (static_cast<std::uint64_t>(sample_begin + s) * 0xbf58476d1ce4e5b9ULL));
        for (int i = 0; i < ndof; ++i)
        {
            const std::uint64_t h = splitmix64(s_key ^ (static_cast<std::uint64_t>(i) + 1ULL));
            z[static_cast<std::size_t>(i) + static_cast<std::size_t>(s) * ndof] = kPhases[h & 3ULL];
        }
    }
    return z;
}

SternheimerFEGWGreenResult solve_fe_gw_greens_function_imagfreq(
    const SternheimerFEHamiltonian& hamiltonian,
    const double k[3],
    double mu_ha,
    const SternheimerFEGWRitzControl& control,
    const std::vector<double>& frequencies_ha,
    int nsamples,
    const std::vector<Complex>& z_samples_flat,
    const SternheimerFESolveOptions& options,
    SternheimerFEBatchWorkspace* workspace,
    bool decouple_complement)
{
    const int ndof = hamiltonian.ndof();
    const int nctrl = static_cast<int>(control.vectors.size());
    if (static_cast<int>(control.energies_ha.size()) != nctrl)
        throw std::invalid_argument("FE GW Ritz control vectors/energies size mismatch");
    if (nsamples <= 0 || static_cast<int>(z_samples_flat.size()) != ndof * nsamples)
        throw std::invalid_argument("FE GW z_samples_flat size mismatch");

    SternheimerFEGWGreenResult result;
    result.ndof = ndof;
    result.ncontrol = nctrl;
    result.nsamples = nsamples;
    result.mu_ha = mu_ha;
    result.frequencies_ha = frequencies_ha;
    result.control = control;
    result.z_samples_flat = z_samples_flat;
    result.delta_y_neg_flat.resize(frequencies_ha.size());

    // Prepare Delta solver: either pure projected complement Q_comp (decouple_complement=true)
    // or unprojected Schur-complement with control variate subtraction (decouple_complement=false).
    const std::vector<std::vector<Complex>> empty_vecs;
    const std::vector<double> empty_e;
    const SternheimerFEDeltaPrepared prepared = decouple_complement
        ? prepare_sternheimer_fe_delta(hamiltonian, k, mu_ha, control.vectors, empty_vecs, empty_e)
        : prepare_sternheimer_fe_delta(hamiltonian, k, mu_ha, empty_vecs, control.vectors, control.energies_ha);

    // Precompute F_flat (ndof x nctrl) and F^dagger Z (nctrl x nsamples)
    std::vector<Complex> f_flat(static_cast<std::size_t>(ndof) * nctrl);
    for (int a = 0; a < nctrl; ++a)
        std::copy(control.vectors[static_cast<std::size_t>(a)].begin(),
                  control.vectors[static_cast<std::size_t>(a)].end(),
                  f_flat.begin() + static_cast<std::size_t>(a) * ndof);

    std::vector<Complex> fdz(static_cast<std::size_t>(nctrl) * nsamples, Complex(0.0, 0.0));
    if (nctrl > 0)
    {
        const char ta = 'C', tb = 'N';
        const Complex one(1.0, 0.0), zero(0.0, 0.0);
        zgemm_(&ta, &tb, &nctrl, &nsamples, &ndof,
               &one, f_flat.data(), &ndof,
               z_samples_flat.data(), &ndof,
               &zero, fdz.data(), &nctrl);
    }

    SternheimerFEBatchWorkspace local_ws;
    SternheimerFEBatchWorkspace* ws = workspace ? workspace : &local_ws;
    std::vector<Complex> scaled_fdz(static_cast<std::size_t>(nctrl) * nsamples);

    for (std::size_t ifreq = 0; ifreq < frequencies_ha.size(); ++ifreq)
    {
        const double omega = frequencies_ha[ifreq];
        // Solves [H(k) - (mu - i omega) S] u_s = z_s for all s=0..nsamples-1 in one BLAS-3 batch
        const SternheimerFEBatchSolveResult batch = solve_sternheimer_fe_delta_prepared_batch(
            hamiltonian, k, prepared, omega, nsamples, z_samples_flat.data(), options,
            nullptr, nullptr, &mu_ha, ws);

        result.max_iterations = std::max(result.max_iterations, batch.max_iterations);
        result.max_relative_residual = std::max(result.max_relative_residual, batch.max_relative_residual);
        result.all_converged = result.all_converged && batch.all_converged;

        // y_s = -u_s = [(mu - i omega) S - H(k)]^{-1} z_s
        auto& dy = result.delta_y_neg_flat[ifreq];
        dy.resize(static_cast<std::size_t>(ndof) * nsamples);
        for (std::size_t idx = 0; idx < dy.size(); ++idx) dy[idx] = -batch.solution_flat[idx];

        // Subtract exact deterministic control variate only when not using pure projected complement
        if (!decouple_complement && nctrl > 0)
        {
            for (int s = 0; s < nsamples; ++s)
                for (int a = 0; a < nctrl; ++a)
                {
                    const Complex denom(mu_ha - control.energies_ha[static_cast<std::size_t>(a)], -omega);
                    scaled_fdz[static_cast<std::size_t>(a) + static_cast<std::size_t>(s) * nctrl]
                        = fdz[static_cast<std::size_t>(a) + static_cast<std::size_t>(s) * nctrl] / denom;
                }
            const char ta = 'N', tb = 'N';
            const Complex minus_one(-1.0, 0.0), one(1.0, 0.0);
            zgemm_(&ta, &tb, &ndof, &nsamples, &nctrl,
                   &minus_one, f_flat.data(), &ndof,
                   scaled_fdz.data(), &nctrl,
                   &one, dy.data(), &ndof);
        }
    }
    return result;
}

std::vector<Complex> evaluate_fe_gw_greens_matrix(
    const SternheimerFEGWGreenResult& result,
    int ifreq,
    bool positive_omega,
    int nL,
    const Complex* bL_flat,
    int nR,
    const Complex* bR_flat,
    bool deterministic_only)
{
    if (ifreq < 0 || ifreq >= static_cast<int>(result.frequencies_ha.size()))
        throw std::out_of_range("evaluate_fe_gw_greens_matrix: invalid ifreq");
    const int ndof = result.ndof;
    const int nctrl = result.ncontrol;
    const int ns = result.nsamples;
    const double omega = result.frequencies_ha[static_cast<std::size_t>(ifreq)];

    // By exact Hermiticity of H(p) and S:
    //   G_{LR}(+i omega) = [G_{RL}(-i omega)]^dagger.
    if (positive_omega)
    {
        const auto g_rl_neg = evaluate_fe_gw_greens_matrix(
            result, ifreq, false, nR, bR_flat, nL, bL_flat, deterministic_only);
        std::vector<Complex> g_lr_pos(static_cast<std::size_t>(nL) * nR);
        for (int j = 0; j < nR; ++j)
            for (int i = 0; i < nL; ++i)
                g_lr_pos[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * nL]
                    = std::conj(g_rl_neg[static_cast<std::size_t>(j) + static_cast<std::size_t>(i) * nR]);
        return g_lr_pos;
    }

    std::vector<Complex> g_mat(static_cast<std::size_t>(nL) * nR, Complex(0.0, 0.0));
    const char tc = 'C', tn = 'N';
    const Complex one(1.0, 0.0), zero(0.0, 0.0);

    // 1) Exact deterministic part: (bL^dagger F) * diag(1/(mu - i omega - eps_a)) * (F^dagger bR)
    if (nctrl > 0)
    {
        std::vector<Complex> f_flat(static_cast<std::size_t>(ndof) * nctrl);
        for (int a = 0; a < nctrl; ++a)
            std::copy(result.control.vectors[static_cast<std::size_t>(a)].begin(),
                      result.control.vectors[static_cast<std::size_t>(a)].end(),
                      f_flat.begin() + static_cast<std::size_t>(a) * ndof);

        std::vector<Complex> bLf(static_cast<std::size_t>(nL) * nctrl);
        std::vector<Complex> fbR(static_cast<std::size_t>(nctrl) * nR);
        zgemm_(&tc, &tn, &nL, &nctrl, &ndof, &one, bL_flat, &ndof, f_flat.data(), &ndof, &zero, bLf.data(), &nL);
        zgemm_(&tc, &tn, &nctrl, &nR, &ndof, &one, f_flat.data(), &ndof, bR_flat, &ndof, &zero, fbR.data(), &nctrl);

        for (int j = 0; j < nR; ++j)
            for (int a = 0; a < nctrl; ++a)
            {
                const Complex denom(result.mu_ha - result.control.energies_ha[static_cast<std::size_t>(a)], -omega);
                fbR[static_cast<std::size_t>(a) + static_cast<std::size_t>(j) * nctrl] /= denom;
            }
        zgemm_(&tn, &tn, &nL, &nR, &nctrl, &one, bLf.data(), &nL, fbR.data(), &nctrl, &one, g_mat.data(), &nL);
    }

    // 2) Stochastic complement-space correction: (1/Ns) (bL^dagger Delta_Y) (Z^dagger bR)
    if (!deterministic_only && ns > 0)
    {
        const auto& dy = result.delta_y_neg_flat[static_cast<std::size_t>(ifreq)];
        std::vector<Complex> bL_dy(static_cast<std::size_t>(nL) * ns);
        std::vector<Complex> z_bR(static_cast<std::size_t>(ns) * nR);
        zgemm_(&tc, &tn, &nL, &ns, &ndof, &one, bL_flat, &ndof, dy.data(), &ndof, &zero, bL_dy.data(), &nL);
        zgemm_(&tc, &tn, &ns, &nR, &ndof, &one, result.z_samples_flat.data(), &ndof, bR_flat, &ndof, &zero, z_bR.data(), &ns);
        const Complex inv_ns(1.0 / static_cast<double>(ns), 0.0);
        zgemm_(&tn, &tn, &nL, &nR, &ns, &inv_ns, bL_dy.data(), &nL, z_bR.data(), &ns, &one, g_mat.data(), &nL);
    }

    return g_mat;
}

namespace
{

void gw_compute_dual_rows(const double cell[3][3], double dual[3][3])
{
    const double a0[3] = {cell[0][0], cell[1][0], cell[2][0]};
    const double a1[3] = {cell[0][1], cell[1][1], cell[2][1]};
    const double a2[3] = {cell[0][2], cell[1][2], cell[2][2]};
    auto cross = [](const double u[3], const double v[3], double out[3]) {
        out[0] = u[1] * v[2] - u[2] * v[1];
        out[1] = u[2] * v[0] - u[0] * v[2];
        out[2] = u[0] * v[1] - u[1] * v[0];
    };
    double c12[3], c20[3], c01[3];
    cross(a1, a2, c12);
    cross(a2, a0, c20);
    cross(a0, a1, c01);
    const double vol = a0[0] * c12[0] + a0[1] * c12[1] + a0[2] * c12[2];
    for (int d = 0; d < 3; ++d)
    {
        dual[0][d] = c12[d] / vol;
        dual[1][d] = c20[d] / vol;
        dual[2][d] = c01[d] / vol;
    }
}

void gw_strip_bloch_phase(const std::vector<std::complex<double>>& values,
                          const int dims[3],
                          const double cell[3][3],
                          const std::array<double, 3>& k_reduced,
                          SternheimerFEGridFunction& out_re,
                          SternheimerFEGridFunction& out_im)
{
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const int n0 = dims[0], n1 = dims[1], n2 = dims[2];
    const std::size_t ntot = static_cast<std::size_t>(n0) * n1 * n2;
    out_re.dims[0] = out_im.dims[0] = n0;
    out_re.dims[1] = out_im.dims[1] = n1;
    out_re.dims[2] = out_im.dims[2] = n2;
    out_re.z_fastest = out_im.z_fastest = true;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            out_re.cell[r][c] = out_im.cell[r][c] = cell[r][c];
    out_re.values.resize(ntot);
    out_im.values.resize(ntot);
    for (int i0 = 0; i0 < n0; ++i0)
    {
        const double f0 = static_cast<double>(i0) / static_cast<double>(n0);
        for (int i1 = 0; i1 < n1; ++i1)
        {
            const double f1 = static_cast<double>(i1) / static_cast<double>(n1);
            for (int i2 = 0; i2 < n2; ++i2)
            {
                const double f2 = static_cast<double>(i2) / static_cast<double>(n2);
                const double arg = -kTwoPi * (k_reduced[0] * f0 + k_reduced[1] * f1 + k_reduced[2] * f2);
                const std::complex<double> ph(std::cos(arg), std::sin(arg));
                const std::size_t idx = static_cast<std::size_t>(i2)
                    + static_cast<std::size_t>(n2) * (static_cast<std::size_t>(i1)
                    + static_cast<std::size_t>(n1) * static_cast<std::size_t>(i0));
                const std::complex<double> u = values[idx] * ph;
                out_re.values[idx] = u.real();
                out_im.values[idx] = u.imag();
            }
        }
    }
}

void gw_eval_fe_block_at_quad(const SternheimerFEQuadratureCache& cache,
                              int ncols,
                              const std::complex<double>* nodal_colmajor,
                              std::complex<double>* quad_colmajor)
{
    const int ndof = cache.ndof;
    const int nquad = static_cast<int>(cache.points.size());
    const int ne = cache.num_elements;
    const int ls = cache.local_size;
    const int nq3 = cache.nq3;
#pragma omp parallel for schedule(static)
    for (int col = 0; col < ncols; ++col)
    {
        const std::complex<double>* v = nodal_colmajor + static_cast<std::size_t>(col) * ndof;
        std::complex<double>* dst = quad_colmajor + static_cast<std::size_t>(col) * nquad;
        for (int e = 0; e < ne; ++e)
        {
            const int* dofs = &cache.element_dofs[static_cast<std::size_t>(e) * ls];
            std::complex<double>* dst_e = dst + static_cast<std::size_t>(e) * nq3;
            for (int q = 0; q < nq3; ++q)
            {
                const double* Nq = &cache.basis_at_quad[static_cast<std::size_t>(q) * ls];
                std::complex<double> acc(0.0, 0.0);
                for (int a = 0; a < ls; ++a) { acc += Nq[a] * v[dofs[a]]; }
                dst_e[q] = acc;
            }
        }
    }
}

struct GWMinimaxTFGrid
{
    int nfreq = 0;
    int ntau = 0;
    double mu_ha = 0.0;
    double beta_ha = 0.0; // 0.0 => T=0 minimax; >0 => finite-T Matsubara (SparseIR)
    std::vector<double> omega_ha;
    std::vector<double> tau_ha;
    std::vector<double> cos_f2t; // row=itau (ntau), col=ifreq (nfreq)
    std::vector<double> sin_f2t; // row=itau (ntau), col=ifreq (nfreq)
    std::vector<double> cos_t2f; // row=ifreq (nfreq), col=itau (ntau)
    std::vector<double> sin_t2f; // row=ifreq (nfreq), col=itau (ntau)
};

// Build the FE-GW contraction kernel K_T(tau) = (V_grid^{-1} W_q(tau) V_grid^{-1})^*
// from raw LibRPA screened-Coulomb matrices W_q_*.bin and the ABACUS grid-FFT
// Coulomb projection V_grid(q).
// Why this is needed instead of using Ewald V_f^{-1}:
// 1. At q=0, Ewald V_f can carry spurious negative eigenvalues (e.g. -2.67 in Si,
//    larger in Cu/Ag/Zn halides) and differs from the FFT Poisson chan_r
//    on the G=0 sector, causing a ~23.5% Head+Wing overestimate when mixed.
// 2. Stage 2 evaluates X = WPhi_q^T * M_f (unconjugated WPhi_q), which lies in
//    the range of V_grid^*(q), and contracts X^H * K_T * X via Fortran
//    column-major zgemm_. Legacy row-major K_q_*.bin files implicitly supplied
//    K^T = K^* when passed to Fortran zgemm_; taking std::conj here preserves
//    that exact convention for general complex q != -q mod G (otherwise near-null
//    1e-5 V_grid modes do not cancel against V^* and explode sigc to ~1e4 Ha).
void build_kt_from_raw_w_and_vgrid(int iq,
                                     int nch,
                                     double rtol,
                                     const std::vector<std::complex<double>>& vgrid_row,
                                     const std::vector<std::vector<std::complex<double>>>& w_rows,
                                     std::vector<std::vector<std::complex<double>>>& k_cols)
{
    const std::size_t nch_sz = static_cast<std::size_t>(nch);
    const std::size_t mat_sz = nch_sz * nch_sz;
    if (vgrid_row.size() != mat_sz)
    {
        throw std::runtime_error("FE-GW: inconsistent V_grid matrix size.");
    }
    // Load Hermitian V_grid into Fortran column-major buffer and symmetrize.
    std::vector<std::complex<double>> a(mat_sz);
    for (int col = 0; col < nch; ++col)
    {
        for (int row = 0; row < nch; ++row)
        {
            const std::complex<double> v1 = vgrid_row[static_cast<std::size_t>(row) * nch_sz + col];
            const std::complex<double> v2 = vgrid_row[static_cast<std::size_t>(col) * nch_sz + row];
            a[static_cast<std::size_t>(col) * nch_sz + row] = 0.5 * (v1 + std::conj(v2));
        }
    }
    std::vector<double> evals(nch_sz, 0.0);
    const int rwork_len = std::max(1, 3 * nch - 2);
    std::vector<double> rwork(static_cast<std::size_t>(rwork_len), 0.0);
    std::complex<double> work_query(0.0, 0.0);
    int lwork = -1;
    int info = 0;
    const char jobz = 'V';
    const char uplo = 'U';
    zheev_(&jobz, &uplo, &nch, a.data(), &nch, evals.data(), &work_query, &lwork, rwork.data(), &info);
    if (info != 0)
    {
        throw std::runtime_error("FE-GW: zheev_ workspace query failed on V_grid.");
    }
    const int work_req = static_cast<int>(std::ceil(work_query.real()));
    lwork = std::max(1, work_req);
    std::vector<std::complex<double>> work(static_cast<std::size_t>(lwork));
    zheev_(&jobz, &uplo, &nch, a.data(), &nch, evals.data(), work.data(), &lwork, rwork.data(), &info);
    if (info != 0)
    {
        throw std::runtime_error("FE-GW: zheev_ failed on V_grid.");
    }
    const double lam_max = evals[nch - 1];
    const double thr = rtol * lam_max;
    int n_kept = 0;
    double min_kept = lam_max;
    std::vector<std::complex<double>> u_scaled(mat_sz, std::complex<double>(0.0, 0.0));
    for (int j = 0; j < nch; ++j)
    {
        if (evals[j] > thr)
        {
            if (n_kept == 0)
            {
                min_kept = evals[j];
            }
            ++n_kept;
            const double inv_s = 1.0 / std::sqrt(evals[j]);
            for (int i = 0; i < nch; ++i)
            {
                u_scaled[static_cast<std::size_t>(j) * nch_sz + i] = inv_s * a[static_cast<std::size_t>(j) * nch_sz + i];
            }
        }
    }

    const std::complex<double> one(1.0, 0.0);
    const std::complex<double> zero(0.0, 0.0);
    const char transN = 'N';
    const char transC = 'C';
    std::vector<std::complex<double>> v_inv(mat_sz);
    zgemm_(&transN, &transC, &nch, &nch, &nch, &one,
           u_scaled.data(), &nch, u_scaled.data(), &nch, &zero, v_inv.data(), &nch);

#pragma omp parallel
    {
        std::vector<std::complex<double>> w_col(mat_sz);
        std::vector<std::complex<double>> tmp(mat_sz);
#pragma omp for schedule(static)
        for (std::size_t itau = 0; itau < w_rows.size(); ++itau)
        {
            for (int col = 0; col < nch; ++col)
            {
                for (int row = 0; row < nch; ++row)
                {
                    const std::complex<double> w1 = w_rows[itau][static_cast<std::size_t>(row) * nch_sz + col];
                    const std::complex<double> w2 = w_rows[itau][static_cast<std::size_t>(col) * nch_sz + row];
                    w_col[static_cast<std::size_t>(col) * nch_sz + row] = 0.5 * (w1 + std::conj(w2));
                }
            }
            zgemm_(&transN, &transN, &nch, &nch, &nch, &one,
                   w_col.data(), &nch, v_inv.data(), &nch, &zero, tmp.data(), &nch);
            zgemm_(&transN, &transN, &nch, &nch, &nch, &one,
                   v_inv.data(), &nch, tmp.data(), &nch, &zero, k_cols[itau].data(), &nch);
            // Conjugate so Fortran column-major zgemm_ sees K^T = K^*, matching row-major K_q_*.bin.
            for (std::size_t idx = 0; idx < mat_sz; ++idx)
            {
                k_cols[itau][idx] = std::conj(k_cols[itau][idx]);
            }
        }
    }
    if (iq == 0)
    {
        std::fprintf(stderr,
                     "[FE-GW] q=0 V_grid inverse: kept=%d/%d max_eig=%.6e min_kept=%.6e min_all=%.6e\n",
                     n_kept, nch, lam_max, min_kept, evals[0]);
        std::fflush(stderr);
    }
}

GWMinimaxTFGrid load_gw_tfgrid(const std::string& path)
{
    std::ifstream ifs(path);
    if (!ifs) { throw std::runtime_error("FE-GW: failed to open tfgrid_path: " + path); }
    GWMinimaxTFGrid g;
    std::string first_token;
    ifs >> first_token;
    if (first_token == "MATSUBARA")
    {
        ifs >> g.nfreq >> g.ntau >> g.mu_ha >> g.beta_ha;
        if (g.nfreq <= 0 || g.ntau <= 0 || !(g.beta_ha > 0.0))
        {
            throw std::runtime_error("FE-GW: invalid MATSUBARA header in tfgrid_path.");
        }
    }
    else
    {
        g.nfreq = std::stoi(first_token);
        g.ntau = g.nfreq;
        ifs >> g.mu_ha;
        g.beta_ha = 0.0;
        if (g.nfreq <= 0) { throw std::runtime_error("FE-GW: invalid nfreq in tfgrid_path."); }
    }
    g.omega_ha.resize(g.nfreq);
    g.tau_ha.resize(g.ntau);
    g.cos_f2t.resize(static_cast<std::size_t>(g.ntau) * g.nfreq);
    g.sin_f2t.resize(static_cast<std::size_t>(g.ntau) * g.nfreq);
    g.cos_t2f.resize(static_cast<std::size_t>(g.nfreq) * g.ntau);
    g.sin_t2f.resize(static_cast<std::size_t>(g.nfreq) * g.ntau);
    for (int i = 0; i < g.nfreq; ++i) ifs >> g.omega_ha[i];
    for (int i = 0; i < g.ntau; ++i) ifs >> g.tau_ha[i];
    for (std::size_t i = 0; i < g.cos_t2f.size(); ++i) ifs >> g.cos_t2f[i];
    for (std::size_t i = 0; i < g.sin_t2f.size(); ++i) ifs >> g.sin_t2f[i];
    for (std::size_t i = 0; i < g.cos_f2t.size(); ++i) ifs >> g.cos_f2t[i];
    for (std::size_t i = 0; i < g.sin_f2t.size(); ++i) ifs >> g.sin_f2t[i];
    if (!ifs) { throw std::runtime_error("FE-GW: truncated tfgrid_path: " + path); }
    return g;
}

} // namespace

SternheimerFEGWPeriodicResult run_sternheimer_fe_gw_periodic(
    const SternheimerFEGWPeriodicInput& input)
{
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const GWMinimaxTFGrid tfg = load_gw_tfgrid(input.tfgrid_path);
    const int nfreq = tfg.nfreq;
    const int ntau = tfg.ntau;
    const int nk = static_cast<int>(input.kpoints_reduced.size());
    const int nch = input.num_channels;
    const int ns = input.nsamples;
    if (nk <= 0 || nch <= 0 || ns <= 0)
    {
        throw std::invalid_argument("FE-GW periodic driver requires positive nk, num_channels, nsamples.");
    }

    SternheimerFEMeshSpec spec;
    for (int d = 0; d < 3; ++d)
    {
        spec.a1[d] = input.local_potential.cell[d][0];
        spec.a2[d] = input.local_potential.cell[d][1];
        spec.a3[d] = input.local_potential.cell[d][2];
    }
    double dual[3][3];
    gw_compute_dual_rows(input.local_potential.cell, dual);
    spec.n1 = input.n1;
    spec.n2 = input.n2;
    spec.nz = input.nz;
    spec.order = input.order;
    spec.periodic_x = spec.periodic_y = spec.periodic_z = true;

    SternheimerFEMesh mesh(spec);
    const int ndof = mesh.ndof();
    const SternheimerFESystem system = assemble_sternheimer_fe_system(mesh, input.quadrature_points);
    const SternheimerFEQuadratureCache quad_cache
        = build_sternheimer_fe_quadrature_cache(mesh, input.quadrature_points);
    const int nquad = static_cast<int>(quad_cache.points.size());

    SternheimerFEGridFunction local_ha = input.local_potential;
    for (double& v : local_ha.values) { v *= 0.5; }
    SternheimerFEHamiltonian hamiltonian(mesh, system, &local_ha,
                                         input.atoms.empty() ? nullptr : &input.atoms,
                                         input.quadrature_points);

    std::vector<std::array<double, 3>> quad_frac(nquad);
    for (int q = 0; q < nquad; ++q)
    {
        const auto& r = quad_cache.points[q];
        for (int d = 0; d < 3; ++d)
            quad_frac[q][d] = dual[d][0] * r[0] + dual[d][1] * r[1] + dual[d][2] * r[2];
    }

    auto reduced_to_cart = [&](const std::array<double, 3>& k_red, double k_cart[3]) {
        for (int c = 0; c < 3; ++c)
            k_cart[c] = kTwoPi * (k_red[0] * dual[0][c] + k_red[1] * dual[1][c] + k_red[2] * dual[2][c]);
    };

    std::vector<int> target_ks = input.target_k_indices;
    if (target_ks.empty())
    {
        target_ks.resize(nk);
        for (int i = 0; i < nk; ++i) target_ks[i] = i;
    }

    std::fprintf(stderr, "[FE-GW] mesh=%dx%dx%d order=%d ndof=%d nquad=%d nk=%d nch=%d nfreq=%d ntau=%d Ns=%d mu=%.6f Ha beta=%.2f\n",
                 spec.n1, spec.n2, spec.nz, spec.order, ndof, nquad, nk, nch, nfreq, ntau, ns, tfg.mu_ha, tfg.beta_ha);
    std::fflush(stderr);

    // Stage 1: Solve FE Green's function at all nk p-points (16 positive frequencies only!)
    int mpi_rank = 0;
    int mpi_size = 1;
#ifdef __MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
#endif
    const auto t_solve0 = std::chrono::steady_clock::now();
    int nbands = 0;
    struct PPointData
    {
        int nctrl = 0;
        std::vector<double> f_energies_ha;
        std::vector<std::complex<double>> u_quad;    // nquad x nbands (col-major)
        std::vector<std::complex<double>> f_quad;    // nquad x nctrl  (col-major)
        std::vector<std::complex<double>> z_quad;    // nquad x ns     (col-major)
        std::vector<std::vector<std::complex<double>>> dy_cos_quad; // [itau] nquad x ns
        std::vector<std::vector<std::complex<double>>> dy_sin_quad; // [itau] nquad x ns
    };
    std::vector<PPointData> pdata(nk);

    SternheimerFESolveOptions solve_opts;
    solve_opts.tolerance = input.solver_tolerance;
    solve_opts.max_iterations = input.solver_max_iterations;
    solve_opts.jacobi_preconditioner = true;
    SternheimerFEBatchWorkspace workspace;

    SternheimerFEGWPeriodicResult result;
    result.ndof = ndof;
    result.nfreq = nfreq;

    for (int ip = 0; ip < nk; ++ip)
    {
        if (ip % mpi_size != mpi_rank) continue;
        const auto tp0 = std::chrono::steady_clock::now();
        std::vector<std::vector<std::complex<double>>> psi_k;
        std::vector<double> eig_ry;
        input.kpoint_wavefunctions_provider(ip, psi_k, eig_ry);
        if (nbands == 0) { nbands = static_cast<int>(psi_k.size()); result.nbands = nbands; }

        double p_cart[3];
        reduced_to_cart(input.kpoints_reduced[ip], p_cart);
        hamiltonian.rebuild_nonlocal_for_k(p_cart);

        PPointData& pd = pdata[ip];
        pd.u_quad.resize(static_cast<std::size_t>(nquad) * nbands);
        std::vector<std::vector<std::complex<double>>> wf_fe(nbands);

#pragma omp parallel
        {
            SternheimerFEGridFunction w_re, w_im;
            std::vector<double> re_q, im_q;
            std::vector<std::complex<double>> u_q(nquad), rhs;
#pragma omp for schedule(dynamic)
            for (int ib = 0; ib < nbands; ++ib)
            {
                gw_strip_bloch_phase(psi_k[ib], input.local_potential.dims, input.local_potential.cell,
                                     input.kpoints_reduced[ip], w_re, w_im);
                interpolate_sternheimer_fe_grid(w_re, quad_cache.points, re_q);
                interpolate_sternheimer_fe_grid(w_im, quad_cache.points, im_q);
                std::complex<double>* dst = pd.u_quad.data() + static_cast<std::size_t>(ib) * nquad;
                for (int q = 0; q < nquad; ++q)
                {
                    u_q[q] = std::complex<double>(re_q[q], im_q[q]);
                    dst[q] = u_q[q];
                }
                project_sternheimer_fe_quadrature_values(quad_cache, u_q, rhs);
                solve_sternheimer_fe_overlap_cg(system, rhs, wf_fe[ib], 1e-12, 4000, nullptr);
            }
        }

        const bool use_ritz_det = (std::getenv("ABACUS_STERNHEIMER_FE_GW_USE_RITZ_DET") != nullptr
                                   && std::atoi(std::getenv("ABACUS_STERNHEIMER_FE_GW_USE_RITZ_DET")) != 0);
        const SternheimerFEGWRitzControl ctrl = build_fe_gw_ritz_control_space(hamiltonian, p_cart, wf_fe);
        if (ip == 0)
        {
            int n_ks_occ = 0, n_ritz_flip = 0;
            double max_occ_shift_ev = 0.0;
            const int ncheck = std::min(static_cast<int>(eig_ry.size()), static_cast<int>(ctrl.energies_ha.size()));
            for (int ib = 0; ib < ncheck; ++ib)
            {
                const double e_ks = 0.5 * eig_ry[ib];
                if (e_ks < tfg.mu_ha)
                {
                    ++n_ks_occ;
                    if (ctrl.energies_ha[ib] > tfg.mu_ha) ++n_ritz_flip;
                    max_occ_shift_ev = std::max(max_occ_shift_ev, std::abs(ctrl.energies_ha[ib] - e_ks) * 27.211386245988);
                }
            }
            std::fprintf(stderr,
                         "[FE-GW] mode=%s ip=0 ks_occ=%d ritz_flipped_above_mu=%d max_occ_ritz_shift=%.3f eV\n",
                         use_ritz_det ? "ritz_coupled" : "ks_det_decoupled_Q",
                         n_ks_occ, n_ritz_flip, max_occ_shift_ev);
            std::fflush(stderr);
        }

        if (use_ritz_det)
        {
            pd.nctrl = static_cast<int>(ctrl.vectors.size());
            pd.f_energies_ha = ctrl.energies_ha;
            std::vector<std::complex<double>> f_nodal(static_cast<std::size_t>(ndof) * pd.nctrl);
            for (int a = 0; a < pd.nctrl; ++a)
                std::copy(ctrl.vectors[a].begin(), ctrl.vectors[a].end(),
                          f_nodal.begin() + static_cast<std::size_t>(a) * ndof);
            pd.f_quad.resize(static_cast<std::size_t>(nquad) * pd.nctrl);
            gw_eval_fe_block_at_quad(quad_cache, pd.nctrl, f_nodal.data(), pd.f_quad.data());
        }
        else
        {
            pd.nctrl = nbands;
            pd.f_energies_ha.resize(nbands);
            for (int ib = 0; ib < nbands; ++ib) pd.f_energies_ha[ib] = 0.5 * eig_ry[ib];
            pd.f_quad = pd.u_quad;
        }

        // Draw seeded Z4 dual random vectors & solve at 16 positive frequencies
        const std::vector<std::complex<double>> z_flat = make_fe_gw_z4_dual_samples(
            ndof, ns, input.sample_begin, input.seed, static_cast<std::uint64_t>(ip + 1));
        const SternheimerFEGWGreenResult gres = solve_fe_gw_greens_function_imagfreq(
            hamiltonian, p_cart, tfg.mu_ha, ctrl, tfg.omega_ha, ns, z_flat, solve_opts, &workspace, !use_ritz_det);

        result.max_iterations = std::max(result.max_iterations, gres.max_iterations);
        result.max_relative_residual = std::max(result.max_relative_residual, gres.max_relative_residual);
        result.all_converged = result.all_converged && gres.all_converged;

        // Evaluate z_flat at quadrature points
        pd.z_quad.resize(static_cast<std::size_t>(nquad) * ns);
        gw_eval_fe_block_at_quad(quad_cache, ns, z_flat.data(), pd.z_quad.data());

        // Transform delta_y_neg(ifreq) -> dy_cos(itau) and dy_sin(itau) in FE nodal space, then eval at quad
        pd.dy_cos_quad.resize(ntau);
        pd.dy_sin_quad.resize(ntau);
        const std::size_t n_nodal_ns = static_cast<std::size_t>(ndof) * ns;
        std::vector<std::complex<double>> dy_cos_nodal(n_nodal_ns), dy_sin_nodal(n_nodal_ns);
        for (int itau = 0; itau < ntau; ++itau)
        {
            std::fill(dy_cos_nodal.begin(), dy_cos_nodal.end(), std::complex<double>(0.0, 0.0));
            std::fill(dy_sin_nodal.begin(), dy_sin_nodal.end(), std::complex<double>(0.0, 0.0));
            for (int ifreq = 0; ifreq < nfreq; ++ifreq)
            {
                const double wc = tfg.cos_f2t[static_cast<std::size_t>(itau) * nfreq + ifreq];
                const double ws = tfg.sin_f2t[static_cast<std::size_t>(itau) * nfreq + ifreq];
                const auto& dy = gres.delta_y_neg_flat[ifreq];
                for (std::size_t idx = 0; idx < n_nodal_ns; ++idx)
                {
                    dy_cos_nodal[idx] += wc * dy[idx];
                    dy_sin_nodal[idx] += ws * dy[idx];
                }
            }
            pd.dy_cos_quad[itau].resize(static_cast<std::size_t>(nquad) * ns);
            pd.dy_sin_quad[itau].resize(static_cast<std::size_t>(nquad) * ns);
            gw_eval_fe_block_at_quad(quad_cache, ns, dy_cos_nodal.data(), pd.dy_cos_quad[itau].data());
            gw_eval_fe_block_at_quad(quad_cache, ns, dy_sin_nodal.data(), pd.dy_sin_quad[itau].data());
        }
        const double tp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        if (mpi_rank == 0)
        {
            std::fprintf(stderr, "[FE-GW] p %d/%d nctrl=%d max_iter=%d max_res=%.2e elapsed_s=%.2f\n",
                         ip + 1, nk, pd.nctrl, gres.max_iterations, gres.max_relative_residual, tp_s);
            std::fflush(stderr);
        }
    }
#ifdef __MPI
    if (mpi_size > 1)
    {
        const auto t_sync0 = std::chrono::steady_clock::now();
        MPI_Bcast(&nbands, 1, MPI_INT, 0, MPI_COMM_WORLD);
        result.nbands = nbands;
        int max_iter_global = result.max_iterations;
        double max_res_global = result.max_relative_residual;
        int all_conv_local = result.all_converged ? 1 : 0;
        int all_conv_global = 1;
        MPI_Allreduce(&result.max_iterations, &max_iter_global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&result.max_relative_residual, &max_res_global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&all_conv_local, &all_conv_global, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        result.max_iterations = max_iter_global;
        result.max_relative_residual = max_res_global;
        result.all_converged = (all_conv_global != 0);
        for (int ip = 0; ip < nk; ++ip)
        {
            const int owner = ip % mpi_size;
            auto& pd = pdata[ip];
            MPI_Bcast(&pd.nctrl, 1, MPI_INT, owner, MPI_COMM_WORLD);
            if (mpi_rank != owner)
            {
                pd.f_energies_ha.resize(static_cast<std::size_t>(pd.nctrl));
                pd.u_quad.resize(static_cast<std::size_t>(nquad) * nbands);
                pd.f_quad.resize(static_cast<std::size_t>(nquad) * pd.nctrl);
                pd.z_quad.resize(static_cast<std::size_t>(nquad) * ns);
                pd.dy_cos_quad.assign(ntau, std::vector<std::complex<double>>(static_cast<std::size_t>(nquad) * ns));
                pd.dy_sin_quad.assign(ntau, std::vector<std::complex<double>>(static_cast<std::size_t>(nquad) * ns));
            }
            MPI_Bcast(pd.f_energies_ha.data(), pd.nctrl, MPI_DOUBLE, owner, MPI_COMM_WORLD);
            MPI_Bcast(pd.u_quad.data(), 2 * nquad * nbands, MPI_DOUBLE, owner, MPI_COMM_WORLD);
            MPI_Bcast(pd.f_quad.data(), 2 * nquad * pd.nctrl, MPI_DOUBLE, owner, MPI_COMM_WORLD);
            MPI_Bcast(pd.z_quad.data(), 2 * nquad * ns, MPI_DOUBLE, owner, MPI_COMM_WORLD);
            for (int itau = 0; itau < ntau; ++itau)
            {
                MPI_Bcast(pd.dy_cos_quad[itau].data(), 2 * nquad * ns, MPI_DOUBLE, owner, MPI_COMM_WORLD);
                MPI_Bcast(pd.dy_sin_quad[itau].data(), 2 * nquad * ns, MPI_DOUBLE, owner, MPI_COMM_WORLD);
            }
        }
        if (mpi_rank == 0)
        {
            const double t_sync = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sync0).count();
            std::fprintf(stderr, "[FE-GW] Stage-1 MPI sync (ranks=%d) completed in %.2f s\n", mpi_size, t_sync);
            std::fflush(stderr);
        }
    }
#endif
    result.solve_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_solve0).count();

    // Stage 2: Contract in imaginary time tau over all q-points
    const auto t_con0 = std::chrono::steady_clock::now();
    const int ntk = static_cast<int>(target_ks.size());
    const int ntb = (input.max_target_bands > 0 && input.max_target_bands < nbands) ? input.max_target_bands : nbands;
    auto sidx = [&](int itk, int ib, int itau) -> std::size_t {
        return (static_cast<std::size_t>(itk) * ntb + ib) * ntau + itau;
    };
    std::vector<double> sigc_det_pos(static_cast<std::size_t>(ntk) * ntb * ntau, 0.0);
    std::vector<double> sigc_det_neg(static_cast<std::size_t>(ntk) * ntb * ntau, 0.0);
    std::vector<double> sigc_comp_cos(static_cast<std::size_t>(ntk) * ntb * ntau, 0.0);
    std::vector<double> sigc_comp_sin(static_cast<std::size_t>(ntk) * ntb * ntau, 0.0);

    const std::complex<double> one(1.0, 0.0), zero(0.0, 0.0);
    const char transT = 'T', transN = 'N';
    const double inv_nq = 1.0 / static_cast<double>(nk);
    const double inv_ns = 1.0 / static_cast<double>(ns);

    std::vector<std::complex<double>> WPhi_q(static_cast<std::size_t>(nquad) * nch);
    std::vector<std::vector<std::complex<double>>> K_T(ntau, std::vector<std::complex<double>>(static_cast<std::size_t>(nch) * nch));

    for (int iq = 0; iq < nk; ++iq)
    {
        if (iq % mpi_size != mpi_rank) continue;
        // Prefer raw W_q_<iq>_itau_<itau>.bin (paired with exact V_grid^{-1}) if present; else legacy K_q_*.bin.
        const std::string w0_path = input.wc_dir + "/W_q_" + std::to_string(iq) + "_itau_0.bin";
        const std::string k0_path = input.wc_dir + "/K_q_" + std::to_string(iq) + "_itau_0.bin";
        std::ifstream test_w(w0_path, std::ios::binary);
        const bool use_raw_w = static_cast<bool>(test_w);
        test_w.close();
        const std::streamsize k_bytes = static_cast<std::streamsize>(sizeof(std::complex<double>) * nch * nch);
        if (use_raw_w)
        {
            if (!input.qpoint_coulomb_matrix_provider)
            {
                throw std::runtime_error("FE-GW: raw W_q file present without qpoint_coulomb_matrix_provider.");
            }
            std::vector<std::vector<std::complex<double>>> w_rows(
                static_cast<std::size_t>(ntau),
                std::vector<std::complex<double>>(static_cast<std::size_t>(nch) * nch));
            for (int itau = 0; itau < ntau; ++itau)
            {
                const std::string fn = input.wc_dir + "/W_q_" + std::to_string(iq) + "_itau_" + std::to_string(itau) + ".bin";
                std::ifstream ifs(fn, std::ios::binary);
                ifs.read(reinterpret_cast<char*>(w_rows[static_cast<std::size_t>(itau)].data()), k_bytes);
                if (!ifs) { throw std::runtime_error("FE-GW: failed reading " + fn); }
            }
            std::vector<std::complex<double>> vgrid_row;
            input.qpoint_coulomb_matrix_provider(iq, vgrid_row);
            build_kt_from_raw_w_and_vgrid(iq, nch, 1.0e-8, vgrid_row, w_rows, K_T);
        }
        else
        {
            std::ifstream test_k(k0_path, std::ios::binary);
            if (!test_k)
            {
                std::fprintf(stderr, "[FE-GW] q %d/%d skipped (no %s or %s)\n",
                             iq + 1, nk, w0_path.c_str(), k0_path.c_str());
                continue;
            }
            test_k.close();
            for (int itau = 0; itau < ntau; ++itau)
            {
                const std::string fn = input.wc_dir + "/K_q_" + std::to_string(iq) + "_itau_" + std::to_string(itau) + ".bin";
                std::ifstream ifs(fn, std::ios::binary);
                ifs.read(reinterpret_cast<char*>(K_T[static_cast<std::size_t>(itau)].data()), k_bytes);
                if (!ifs) { throw std::runtime_error("FE-GW: failed reading " + fn); }
            }
        }

        const auto tq0 = std::chrono::steady_clock::now();
        std::vector<std::vector<std::complex<double>>> chan_r;
        input.qpoint_channels_provider(iq, chan_r);

#pragma omp parallel
        {
            SternheimerFEGridFunction v_re, v_im;
            std::vector<double> re_q, im_q;
#pragma omp for schedule(static)
            for (int alpha = 0; alpha < nch; ++alpha)
            {
                gw_strip_bloch_phase(chan_r[alpha], input.local_potential.dims, input.local_potential.cell,
                                     input.kpoints_reduced[iq], v_re, v_im);
                interpolate_sternheimer_fe_grid(v_re, quad_cache.points, re_q);
                interpolate_sternheimer_fe_grid(v_im, quad_cache.points, im_q);
                std::complex<double>* dst = WPhi_q.data() + static_cast<std::size_t>(alpha) * nquad;
                for (int q = 0; q < nquad; ++q)
                    dst[q] = quad_cache.weights[q] * std::complex<double>(re_q[q], im_q[q]);
            }
        }

        bool q_contracted_on_gpu = false;
#ifdef __DELTA_ST_HIP
        if (sternheimer_fe_hip_enabled() && tfg.beta_ha == 0.0 && ntau == nfreq)
        {
            std::vector<std::vector<std::complex<double>>> phase_G_vecs(static_cast<std::size_t>(ntk), std::vector<std::complex<double>>(nquad));
            std::vector<const std::complex<double>*> phase_G_ptrs(static_cast<std::size_t>(ntk));
            std::vector<const std::complex<double>*> uk_ptrs(static_cast<std::size_t>(ntk));
            std::vector<int> nctrl_vec(static_cast<std::size_t>(ntk));
            std::vector<const std::complex<double>*> fa_ptrs(static_cast<std::size_t>(ntk));
            std::vector<const double*> fe_ptrs(static_cast<std::size_t>(ntk));
            std::vector<const std::complex<double>*> zs_ptrs(static_cast<std::size_t>(ntk));
            std::vector<std::vector<const std::complex<double>*>> dy_cos_ptrs(static_cast<std::size_t>(ntk), std::vector<const std::complex<double>*>(nfreq));
            std::vector<std::vector<const std::complex<double>*>> dy_sin_ptrs(static_cast<std::size_t>(ntk), std::vector<const std::complex<double>*>(nfreq));

            for (int itk = 0; itk < ntk; ++itk)
            {
                const int ik = target_ks[itk];
                int ip_found = -1;
                int g_int[3] = {0, 0, 0};
                for (int ip = 0; ip < nk; ++ip)
                {
                    bool ok = true;
                    int gtmp[3];
                    for (int d = 0; d < 3; ++d)
                    {
                        const double diff = input.kpoints_reduced[ik][d] - input.kpoints_reduced[iq][d] - input.kpoints_reduced[ip][d];
                        const double rd = std::round(diff);
                        if (std::abs(diff - rd) > 1e-5) { ok = false; break; }
                        gtmp[d] = static_cast<int>(rd);
                    }
                    if (ok) { ip_found = ip; g_int[0] = gtmp[0]; g_int[1] = gtmp[1]; g_int[2] = gtmp[2]; break; }
                }
                if (ip_found < 0) { throw std::runtime_error("FE-GW: failed to match p = k - q in kpoints_reduced."); }
                for (int q = 0; q < nquad; ++q)
                {
                    const double arg = -kTwoPi * (g_int[0] * quad_frac[q][0] + g_int[1] * quad_frac[q][1] + g_int[2] * quad_frac[q][2]);
                    phase_G_vecs[itk][q] = std::complex<double>(std::cos(arg), std::sin(arg));
                }
                const PPointData& pk = pdata[ik];
                const PPointData& pp = pdata[ip_found];
                phase_G_ptrs[itk] = phase_G_vecs[itk].data();
                uk_ptrs[itk] = pk.u_quad.data();
                nctrl_vec[itk] = pp.nctrl;
                fa_ptrs[itk] = pp.f_quad.data();
                fe_ptrs[itk] = pp.f_energies_ha.data();
                zs_ptrs[itk] = pp.z_quad.data();
                for (int itau = 0; itau < nfreq; ++itau)
                {
                    dy_cos_ptrs[itk][itau] = pp.dy_cos_quad[itau].data();
                    dy_sin_ptrs[itk][itau] = pp.dy_sin_quad[itau].data();
                }
            }

            q_contracted_on_gpu = contract_sternheimer_fe_gw_q_hip(
                nquad, nch, nfreq, ntb, ns, ntk,
                inv_nq, inv_ns, tfg.mu_ha, tfg.tau_ha.data(),
                WPhi_q.data(), K_T,
                phase_G_ptrs, uk_ptrs, nctrl_vec, fa_ptrs, fe_ptrs, zs_ptrs,
                dy_cos_ptrs, dy_sin_ptrs,
                sigc_det_pos.data(), sigc_det_neg.data(),
                sigc_comp_cos.data(), sigc_comp_sin.data());
        }
#endif
        if (!q_contracted_on_gpu)
        for (int itk = 0; itk < ntk; ++itk)
        {
            const int ik = target_ks[itk];
            // Find ip and integer G = k - q - p
            int ip_found = -1;
            int g_int[3] = {0, 0, 0};
            for (int ip = 0; ip < nk; ++ip)
            {
                bool ok = true;
                int gtmp[3];
                for (int d = 0; d < 3; ++d)
                {
                    const double diff = input.kpoints_reduced[ik][d] - input.kpoints_reduced[iq][d] - input.kpoints_reduced[ip][d];
                    const double rd = std::round(diff);
                    if (std::abs(diff - rd) > 1e-5) { ok = false; break; }
                    gtmp[d] = static_cast<int>(rd);
                }
                if (ok) { ip_found = ip; g_int[0] = gtmp[0]; g_int[1] = gtmp[1]; g_int[2] = gtmp[2]; break; }
            }
            if (ip_found < 0) { throw std::runtime_error("FE-GW: failed to match p = k - q in kpoints_reduced."); }

            std::vector<std::complex<double>> phase_G(nquad);
            for (int q = 0; q < nquad; ++q)
            {
                const double arg = -kTwoPi * (g_int[0] * quad_frac[q][0] + g_int[1] * quad_frac[q][1] + g_int[2] * quad_frac[q][2]);
                phase_G[q] = std::complex<double>(std::cos(arg), std::sin(arg));
            }

            const PPointData& pk = pdata[ik];
            const PPointData& pp = pdata[ip_found];
            const int nctrl = pp.nctrl;

            // Deterministic AO-control-space contraction (batched over bands & control states)
            {
                const int tot_cols = ntb * nctrl;
                std::vector<std::complex<double>> M_f(static_cast<std::size_t>(nquad) * tot_cols);
#pragma omp parallel for schedule(static)
                for (int ib = 0; ib < ntb; ++ib)
                {
                    const std::complex<double>* uk = pk.u_quad.data() + static_cast<std::size_t>(ib) * nquad;
                    for (int a = 0; a < nctrl; ++a)
                    {
                        const std::complex<double>* fa = pp.f_quad.data() + static_cast<std::size_t>(a) * nquad;
                        std::complex<double>* dst = M_f.data() + static_cast<std::size_t>(ib * nctrl + a) * nquad;
                        for (int q = 0; q < nquad; ++q) dst[q] = phase_G[q] * std::conj(uk[q]) * fa[q];
                    }
                }
                std::vector<std::complex<double>> X(static_cast<std::size_t>(nch) * tot_cols);
                zgemm_(&transT, &transN, &nch, &tot_cols, &nquad, &one,
                       WPhi_q.data(), &nquad, M_f.data(), &nquad, &zero, X.data(), &nch);

                std::vector<std::complex<double>> KX(static_cast<std::size_t>(nch) * tot_cols);
                for (int itau = 0; itau < ntau; ++itau)
                {
                    zgemm_(&transN, &transN, &nch, &tot_cols, &nch, &one,
                           K_T[itau].data(), &nch, X.data(), &nch, &zero, KX.data(), &nch);
                    const double tau = tfg.tau_ha[itau];
                    for (int ib = 0; ib < ntb; ++ib)
                    {
                        double acc_pos = 0.0, acc_neg = 0.0;
                        for (int a = 0; a < nctrl; ++a)
                        {
                            const std::complex<double>* xa = X.data() + static_cast<std::size_t>(ib * nctrl + a) * nch;
                            const std::complex<double>* kxa = KX.data() + static_cast<std::size_t>(ib * nctrl + a) * nch;
                            double w_re = 0.0;
                            for (int al = 0; al < nch; ++al)
                                w_re += xa[al].real() * kxa[al].real() + xa[al].imag() * kxa[al].imag();
                            const double de = pp.f_energies_ha[a] - tfg.mu_ha;
                            if (tfg.beta_ha > 0.0)
                            {
                                const double b = tfg.beta_ha;
                                const double denom = 1.0 + std::exp(-b * std::abs(de));
                                if (de >= 0.0)
                                {
                                    acc_pos += (std::exp(-de * tau) / denom) * w_re;
                                    acc_neg -= (std::exp(-de * (b - tau)) / denom) * w_re;
                                }
                                else
                                {
                                    acc_pos += (std::exp(de * (b - tau)) / denom) * w_re;
                                    acc_neg -= (std::exp(de * tau) / denom) * w_re;
                                }
                            }
                            else
                            {
                                if (de > 0.0) acc_pos += std::exp(-de * tau) * w_re; // -(-exp(-de*tau)) = +exp
                                else          acc_neg -= std::exp( de * tau) * w_re; // -(+exp( de*tau)) = -exp
                            }
                        }
                        sigc_det_pos[sidx(itk, ib, itau)] += inv_nq * acc_pos;
                        sigc_det_neg[sidx(itk, ib, itau)] += inv_nq * acc_neg;
                    }
                }
            }

            // Stochastic FE-complement contraction
            {
                const int tot_cols = ntb * ns;
                std::vector<std::complex<double>> M_buf(static_cast<std::size_t>(nquad) * tot_cols);
#pragma omp parallel for schedule(static)
                for (int ib = 0; ib < ntb; ++ib)
                {
                    const std::complex<double>* uk = pk.u_quad.data() + static_cast<std::size_t>(ib) * nquad;
                    for (int s = 0; s < ns; ++s)
                    {
                        const std::complex<double>* zs = pp.z_quad.data() + static_cast<std::size_t>(s) * nquad;
                        std::complex<double>* dst = M_buf.data() + static_cast<std::size_t>(ib * ns + s) * nquad;
                        for (int q = 0; q < nquad; ++q) dst[q] = phase_G[q] * std::conj(uk[q]) * zs[q];
                    }
                }
                std::vector<std::complex<double>> V(static_cast<std::size_t>(nch) * tot_cols);
                zgemm_(&transT, &transN, &nch, &tot_cols, &nquad, &one,
                       WPhi_q.data(), &nquad, M_buf.data(), &nquad, &zero, V.data(), &nch);

                std::vector<std::complex<double>> KV(static_cast<std::size_t>(nch) * tot_cols);
                std::vector<std::complex<double>> U_buf(static_cast<std::size_t>(nch) * tot_cols);

                for (int itau = 0; itau < ntau; ++itau)
                {
                    zgemm_(&transN, &transN, &nch, &tot_cols, &nch, &one,
                           K_T[itau].data(), &nch, V.data(), &nch, &zero, KV.data(), &nch);

                    // Cos part
#pragma omp parallel for schedule(static)
                    for (int ib = 0; ib < ntb; ++ib)
                    {
                        const std::complex<double>* uk = pk.u_quad.data() + static_cast<std::size_t>(ib) * nquad;
                        for (int s = 0; s < ns; ++s)
                        {
                            const std::complex<double>* dys = pp.dy_cos_quad[itau].data() + static_cast<std::size_t>(s) * nquad;
                            std::complex<double>* dst = M_buf.data() + static_cast<std::size_t>(ib * ns + s) * nquad;
                            for (int q = 0; q < nquad; ++q) dst[q] = phase_G[q] * std::conj(uk[q]) * dys[q];
                        }
                    }
                    zgemm_(&transT, &transN, &nch, &tot_cols, &nquad, &one,
                           WPhi_q.data(), &nquad, M_buf.data(), &nquad, &zero, U_buf.data(), &nch);
                    for (int ib = 0; ib < ntb; ++ib)
                    {
                        double re_sum = 0.0;
                        for (int s = 0; s < ns; ++s)
                        {
                            const std::complex<double>* u = U_buf.data() + static_cast<std::size_t>(ib * ns + s) * nch;
                            const std::complex<double>* kv = KV.data() + static_cast<std::size_t>(ib * ns + s) * nch;
                            for (int al = 0; al < nch; ++al)
                                re_sum += u[al].real() * kv[al].real() + u[al].imag() * kv[al].imag();
                        }
                        sigc_comp_cos[sidx(itk, ib, itau)] -= inv_nq * inv_ns * re_sum;
                    }

                    // Sin part
#pragma omp parallel for schedule(static)
                    for (int ib = 0; ib < ntb; ++ib)
                    {
                        const std::complex<double>* uk = pk.u_quad.data() + static_cast<std::size_t>(ib) * nquad;
                        for (int s = 0; s < ns; ++s)
                        {
                            const std::complex<double>* dys = pp.dy_sin_quad[itau].data() + static_cast<std::size_t>(s) * nquad;
                            std::complex<double>* dst = M_buf.data() + static_cast<std::size_t>(ib * ns + s) * nquad;
                            for (int q = 0; q < nquad; ++q) dst[q] = phase_G[q] * std::conj(uk[q]) * dys[q];
                        }
                    }
                    zgemm_(&transT, &transN, &nch, &tot_cols, &nquad, &one,
                           WPhi_q.data(), &nquad, M_buf.data(), &nquad, &zero, U_buf.data(), &nch);
                    for (int ib = 0; ib < ntb; ++ib)
                    {
                        double im_sum = 0.0;
                        for (int s = 0; s < ns; ++s)
                        {
                            const std::complex<double>* u = U_buf.data() + static_cast<std::size_t>(ib * ns + s) * nch;
                            const std::complex<double>* kv = KV.data() + static_cast<std::size_t>(ib * ns + s) * nch;
                            for (int al = 0; al < nch; ++al)
                                im_sum += u[al].real() * kv[al].imag() - u[al].imag() * kv[al].real();
                        }
                        sigc_comp_sin[sidx(itk, ib, itau)] -= inv_nq * inv_ns * im_sum;
                    }
                }
            }
        }
        const double tq_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tq0).count();
        if (mpi_rank == 0)
        {
            std::fprintf(stderr, "[FE-GW] q %d/%d contracted %d k-points in %.2f s\n", iq + 1, nk, ntk, tq_s);
            std::fflush(stderr);
        }
    }
#ifdef __MPI
    if (mpi_size > 1)
    {
        MPI_Allreduce(MPI_IN_PLACE, sigc_det_pos.data(), static_cast<int>(sigc_det_pos.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, sigc_det_neg.data(), static_cast<int>(sigc_det_neg.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, sigc_comp_cos.data(), static_cast<int>(sigc_comp_cos.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, sigc_comp_sin.data(), static_cast<int>(sigc_comp_sin.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    }
#endif
    result.contract_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_con0).count();

    // Stage 3: Transform tau -> iw and write text outputs (rank 0 only)
    if (mpi_rank == 0)
    {
    mkdir(input.out_dir.c_str(), 0755);
    std::ofstream f_det(input.out_dir + "/sigc_fe_gw_det.txt");
    std::ofstream f_cmp(input.out_dir + "/sigc_fe_gw_comp.txt");
    std::ofstream f_ful(input.out_dir + "/sigc_fe_gw_full.txt");
    f_det << std::setprecision(15);
    f_cmp << std::setprecision(15);
    f_ful << std::setprecision(15);
    f_det << "# ik ib ifreq omega_ha Re_Ha Im_Ha\n";
    f_cmp << "# ik ib ifreq omega_ha Re_Ha Im_Ha\n";
    f_ful << "# ik ib ifreq omega_ha Re_Ha Im_Ha\n";

    for (int itk = 0; itk < ntk; ++itk)
    {
        const int ik = target_ks[itk];
        for (int ib = 0; ib < ntb; ++ib)
        {
            for (int iw = 0; iw < nfreq; ++iw)
            {
                double det_re = 0.0, det_im = 0.0, cmp_re = 0.0, cmp_im = 0.0;
                for (int itau = 0; itau < ntau; ++itau)
                {
                    const double c = tfg.cos_t2f[static_cast<std::size_t>(iw) * ntau + itau];
                    const double s = tfg.sin_t2f[static_cast<std::size_t>(iw) * ntau + itau];
                    const double d_pos = sigc_det_pos[sidx(itk, ib, itau)];
                    const double d_neg = sigc_det_neg[sidx(itk, ib, itau)];
                    det_re += 0.5 * (d_pos + d_neg) * c;
                    det_im += 0.5 * (d_pos - d_neg) * s;
                    cmp_re += sigc_comp_cos[sidx(itk, ib, itau)] * c;
                    cmp_im += sigc_comp_sin[sidx(itk, ib, itau)] * s;
                }
                f_det << ik << ' ' << ib << ' ' << iw << ' ' << tfg.omega_ha[iw] << ' ' << det_re << ' ' << det_im << '\n';
                f_cmp << ik << ' ' << ib << ' ' << iw << ' ' << tfg.omega_ha[iw] << ' ' << cmp_re << ' ' << cmp_im << '\n';
                f_ful << ik << ' ' << ib << ' ' << iw << ' ' << tfg.omega_ha[iw] << ' ' << (det_re + cmp_re) << ' ' << (det_im + cmp_im) << '\n';
            }
        }
    }
    std::fprintf(stderr, "[FE-GW] COMPLETE solve_s=%.2f contract_s=%.2f out_dir=%s (mpi_size=%d)\n",
                 result.solve_seconds, result.contract_seconds, input.out_dir.c_str(), mpi_size);
    std::fflush(stderr);
    }
#ifdef __MPI
    if (mpi_size > 1) { MPI_Barrier(MPI_COMM_WORLD); }
#endif
    return result;
}

} // namespace fe
} // namespace ModuleRI
