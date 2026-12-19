#include <chrono>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_delta.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_basis.h"
#ifdef __DELTA_ST_HIP
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_hip.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <stdexcept>

#ifdef __MKL
#include <mkl_cblas.h>
#include <mkl_service.h>
#endif

namespace ModuleRI
{
namespace fe
{

namespace
{

using Complex = std::complex<double>;

double norm(const std::vector<Complex>& x)
{
    double sum = 0.0;
    for (const auto& v: x) { sum += std::norm(v); }
    return std::sqrt(sum);
}

Complex dot(const std::vector<Complex>& a, const std::vector<Complex>& b)
{
    Complex sum(0.0, 0.0);
    const std::size_t n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) { sum += std::conj(a[i]) * b[i]; }
    return sum;
}

Complex dot_real(const std::vector<double>& a, const std::vector<Complex>& b)
{
    double re = 0.0, im = 0.0;
    const std::size_t n = std::min(a.size(), b.size());
    const double* a_ptr = a.data();
    const Complex* b_ptr = b.data();
    for (std::size_t i = 0; i < n; ++i)
    {
        re += a_ptr[i] * b_ptr[i].real();
        im += a_ptr[i] * b_ptr[i].imag();
    }
    return Complex(re, im);
}

Complex udot(const std::vector<Complex>& a, const std::vector<Complex>& b)
{
    Complex sum(0.0, 0.0);
    const std::size_t n = std::min(a.size(), b.size());
    const Complex* a_ptr = a.data();
    const Complex* b_ptr = b.data();
    for (std::size_t i = 0; i < n; ++i) { sum += a_ptr[i] * b_ptr[i]; }
    return sum;
}

void apply_overlap(const SternheimerFESystem& system, const std::vector<Complex>& x,
                   std::vector<Complex>& y)
{
    const SternheimerFESparseMatrix& matrix = system.overlap;
    y.assign(static_cast<std::size_t>(system.ndof), Complex(0.0, 0.0));
    for (int i = 0; i < system.ndof; ++i)
    {
        Complex sum(0.0, 0.0);
        for (int p = matrix.row_ptr[static_cast<std::size_t>(i)];
             p < matrix.row_ptr[static_cast<std::size_t>(i) + 1]; ++p)
        {
            sum += matrix.val[static_cast<std::size_t>(p)]
                   * x[static_cast<std::size_t>(matrix.col[static_cast<std::size_t>(p)])];
        }
        y[static_cast<std::size_t>(i)] = sum;
    }
}

// GMRES(m) with right-preconditioning-free restarts.
template <typename Operator, typename Precond>
bool gmres(Operator&& apply, Precond&& precond, const std::vector<Complex>& b, std::vector<Complex>& x,
           double tolerance, int max_iterations, int krylov_dimension, int* iterations_out,
           double* residual_out, const std::vector<Complex>* initial_guess = nullptr)
{
    const int n = static_cast<int>(b.size());
    const double bnorm = norm(b);
    if (bnorm == 0.0)
    {
        x.assign(static_cast<std::size_t>(n), Complex(0.0, 0.0));
        if (iterations_out != nullptr) { *iterations_out = 0; }
        if (residual_out != nullptr) { *residual_out = 0.0; }
        return true;
    }

    std::vector<Complex> residual = b;
    if (initial_guess != nullptr && static_cast<int>(initial_guess->size()) == n)
    {
        x = *initial_guess;
        std::vector<Complex> ax;
        apply(x, ax);
        for (int i = 0; i < n; ++i)
        {
            residual[static_cast<std::size_t>(i)] = b[static_cast<std::size_t>(i)] - ax[static_cast<std::size_t>(i)];
        }
    }
    else
    {
        x.assign(static_cast<std::size_t>(n), Complex(0.0, 0.0));
    }
    double beta = norm(residual);
    int iteration = 0;
    const int m = std::min(krylov_dimension, n);
    // Preallocate Krylov workspace once across all restarts.
    std::vector<std::vector<Complex>> v(static_cast<std::size_t>(m + 1),
                                       std::vector<Complex>(static_cast<std::size_t>(n)));
    std::vector<std::vector<Complex>> h(static_cast<std::size_t>(m + 1),
                                        std::vector<Complex>(static_cast<std::size_t>(m), Complex(0.0, 0.0)));
    std::vector<Complex> g(static_cast<std::size_t>(m + 1), Complex(0.0, 0.0));
    std::vector<std::vector<Complex>> cs(static_cast<std::size_t>(m),
                                         std::vector<Complex>(2, Complex(0.0, 0.0)));
    std::vector<Complex> w(static_cast<std::size_t>(n));
    std::vector<Complex> preconditioned(static_cast<std::size_t>(n));
    std::vector<Complex> update(static_cast<std::size_t>(n));
    std::vector<Complex> corrected(static_cast<std::size_t>(n));
    std::vector<Complex> ax(static_cast<std::size_t>(n));
    std::vector<Complex> y(static_cast<std::size_t>(m));

    while (iteration < max_iterations && beta / bnorm > tolerance)
    {
        for (int i = 0; i <= m; ++i) { std::fill(h[static_cast<std::size_t>(i)].begin(), h[static_cast<std::size_t>(i)].end(), Complex(0.0, 0.0)); }
        std::fill(g.begin(), g.end(), Complex(0.0, 0.0));

        const double inv_beta = 1.0 / beta;
        for (int i = 0; i < n; ++i) { v[0][static_cast<std::size_t>(i)] = residual[static_cast<std::size_t>(i)] * inv_beta; }
        g[0] = beta;

        int k = 0;
        for (; k < m; ++k)
        {
            precond(v[static_cast<std::size_t>(k)], preconditioned);
            apply(preconditioned, w);
            for (int j = 0; j <= k; ++j)
            {
                const Complex hjk = dot(v[static_cast<std::size_t>(j)], w);
                h[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] = hjk;
                const Complex* vj = v[static_cast<std::size_t>(j)].data();
                Complex* w_ptr = w.data();
                for (int i = 0; i < n; ++i) { w_ptr[i] -= hjk * vj[i]; }
            }
            const double wnorm = norm(w);
            h[static_cast<std::size_t>(k + 1)][static_cast<std::size_t>(k)] = wnorm;
            const double inv_wnorm = wnorm > 0.0 ? (1.0 / wnorm) : 0.0;
            Complex* vk1 = v[static_cast<std::size_t>(k + 1)].data();
            const Complex* w_ptr = w.data();
            for (int i = 0; i < n; ++i) { vk1[i] = w_ptr[i] * inv_wnorm; }
            // Apply previous Givens rotations.
            for (int j = 0; j < k; ++j)
            {
                const Complex t = cs[static_cast<std::size_t>(j)][0] * h[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)]
                                  + cs[static_cast<std::size_t>(j)][1] * h[static_cast<std::size_t>(j) + 1][static_cast<std::size_t>(k)];
                h[static_cast<std::size_t>(j) + 1][static_cast<std::size_t>(k)]
                    = -std::conj(cs[static_cast<std::size_t>(j)][1]) * h[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)]
                      + std::conj(cs[static_cast<std::size_t>(j)][0]) * h[static_cast<std::size_t>(j) + 1][static_cast<std::size_t>(k)];
                h[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] = t;
            }
            // New Givens rotation.
            const Complex a = h[static_cast<std::size_t>(k)][static_cast<std::size_t>(k)];
            const Complex bb = h[static_cast<std::size_t>(k + 1)][static_cast<std::size_t>(k)];
            const double denom = std::sqrt(std::norm(a) + std::norm(bb));
            if (denom == 0.0) { break; }
            cs[static_cast<std::size_t>(k)][0] = std::conj(a) / denom;
            cs[static_cast<std::size_t>(k)][1] = std::conj(bb) / denom;
            h[static_cast<std::size_t>(k)][static_cast<std::size_t>(k)] = denom;
            h[static_cast<std::size_t>(k + 1)][static_cast<std::size_t>(k)] = Complex(0.0, 0.0);
            g[static_cast<std::size_t>(k + 1)]
                = -cs[static_cast<std::size_t>(k)][1] * g[static_cast<std::size_t>(k)];
            g[static_cast<std::size_t>(k)] = cs[static_cast<std::size_t>(k)][0] * g[static_cast<std::size_t>(k)];
            beta = std::abs(g[static_cast<std::size_t>(k + 1)]);
            ++iteration;
            if (beta / bnorm <= tolerance) { ++k; break; }
        }

        // Solve the triangular system and update x.
        for (int i = k - 1; i >= 0; --i)
        {
            Complex sum = g[static_cast<std::size_t>(i)];
            for (int j = i + 1; j < k; ++j)
            {
                sum -= h[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] * y[static_cast<std::size_t>(j)];
            }
            y[static_cast<std::size_t>(i)] = sum / h[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)];
        }
        // Right preconditioning: only the update of this restart goes through
        // M^{-1}; applying it to the accumulated x would corrupt earlier
        // restarts.
        std::fill(update.begin(), update.end(), Complex(0.0, 0.0));
        for (int j = 0; j < k; ++j)
        {
            const Complex yj = y[static_cast<std::size_t>(j)];
            const Complex* vj = v[static_cast<std::size_t>(j)].data();
            Complex* upd_ptr = update.data();
            for (int i = 0; i < n; ++i) { upd_ptr[i] += yj * vj[i]; }
        }
        precond(update, corrected);
        for (int i = 0; i < n; ++i) { x[static_cast<std::size_t>(i)] += corrected[static_cast<std::size_t>(i)]; }
        // True residual.
        apply(x, ax);
        for (int i = 0; i < n; ++i) { residual[static_cast<std::size_t>(i)] = b[static_cast<std::size_t>(i)] - ax[static_cast<std::size_t>(i)]; }
        beta = norm(residual);
        if (iteration >= max_iterations) { break; }
    }
    if (iterations_out != nullptr) { *iterations_out = iteration; }
    if (residual_out != nullptr) { *residual_out = beta / bnorm; }
    return beta / bnorm <= tolerance;
}

// Preconditioned Conjugate Orthogonal Conjugate Gradient (COCG) for
// complex-symmetric linear systems A^T = A with complex-symmetric M^T = M.
// Avoids GMRES restarts and Krylov orthogonalization overhead.
template <typename Operator, typename Precond>
bool cocg(Operator&& apply, Precond&& precond, const std::vector<Complex>& b, std::vector<Complex>& x,
          double tolerance, int max_iterations, int* iterations_out, double* residual_out,
          const std::vector<Complex>* initial_guess = nullptr)
{
    const int n = static_cast<int>(b.size());
    const double bnorm = norm(b);
    if (bnorm == 0.0)
    {
        x.assign(static_cast<std::size_t>(n), Complex(0.0, 0.0));
        if (iterations_out != nullptr) { *iterations_out = 0; }
        if (residual_out != nullptr) { *residual_out = 0.0; }
        return true;
    }

    std::vector<Complex> r = b;
    std::vector<Complex> ap(static_cast<std::size_t>(n));
    if (initial_guess != nullptr && static_cast<int>(initial_guess->size()) == n)
    {
        x = *initial_guess;
        apply(x, ap);
        for (int i = 0; i < n; ++i)
        {
            r[static_cast<std::size_t>(i)] = b[static_cast<std::size_t>(i)] - ap[static_cast<std::size_t>(i)];
        }
    }
    else
    {
        x.assign(static_cast<std::size_t>(n), Complex(0.0, 0.0));
    }
    double rnorm = norm(r);
    if (rnorm / bnorm <= tolerance)
    {
        if (iterations_out != nullptr) { *iterations_out = 0; }
        if (residual_out != nullptr) { *residual_out = rnorm / bnorm; }
        return true;
    }

    std::vector<Complex> z(static_cast<std::size_t>(n));
    precond(r, z);
    std::vector<Complex> p = z;
    Complex rho = udot(r, z);
    int iteration = 0;
    while (iteration < max_iterations)
    {
        apply(p, ap);
        const Complex denom = udot(p, ap);
        if (std::abs(denom) <= 1e-30 * norm(p) * norm(ap)) { break; }
        const Complex alpha = rho / denom;
        Complex* x_ptr = x.data();
        Complex* r_ptr = r.data();
        const Complex* p_ptr = p.data();
        const Complex* ap_ptr = ap.data();
        double r2 = 0.0;
        for (int i = 0; i < n; ++i)
        {
            x_ptr[i] += alpha * p_ptr[i];
            r_ptr[i] -= alpha * ap_ptr[i];
            r2 += std::norm(r_ptr[i]);
        }
        ++iteration;
        rnorm = std::sqrt(r2);
        if (rnorm / bnorm <= tolerance) { break; }
        precond(r, z);
        const Complex rho_new = udot(r, z);
        if (std::abs(rho) <= 1e-30) { break; }
        const Complex beta = rho_new / rho;
        rho = rho_new;
        Complex* p_mut = p.data();
        const Complex* z_ptr = z.data();
        for (int i = 0; i < n; ++i) { p_mut[i] = z_ptr[i] + beta * p_mut[i]; }
    }
    // Verify true residual at exit.
    apply(x, ap);
    double true_r2 = 0.0;
    for (int i = 0; i < n; ++i) { true_r2 += std::norm(b[static_cast<std::size_t>(i)] - ap[static_cast<std::size_t>(i)]); }
    const double rel_res = std::sqrt(true_r2) / bnorm;
    if (iterations_out != nullptr) { *iterations_out = iteration; }
    if (residual_out != nullptr) { *residual_out = rel_res; }
    return rel_res <= tolerance;
}

// S-projection onto the complement of an S-orthonormal block.
//
// One overlap application is enough: S x is computed once and reused for every
// block vector.  Applying S inside the loop (the original form) cost one sparse
// matvec per block vector per Krylov iteration, which dominated the solve.
void apply_projector(const std::vector<std::vector<Complex>>& block,
                     const std::vector<std::vector<Complex>>* block_s,
                     const SternheimerFESystem& system,
                     const std::vector<Complex>& x,
                     std::vector<Complex>& y)
{
    if (block.empty())
    {
        y = x;
        return;
    }
    y = x;
    if (block_s != nullptr && block_s->size() == block.size())
    {
        // S is real symmetric, so f_j^dagger S x == (S f_j)^dagger x.
        // Reusing cached block_s eliminates one full sparse S*x matvec per Krylov iteration.
        for (std::size_t j = 0; j < block.size(); ++j)
        {
            const Complex coeff = dot((*block_s)[j], x);
            const auto& f = block[j];
            for (std::size_t i = 0; i < y.size(); ++i) { y[i] -= coeff * f[i]; }
        }
        return;
    }
    std::vector<Complex> sx;
    apply_overlap(system, x, sx);
    for (std::size_t j = 0; j < block.size(); ++j)
    {
        // Coefficient <f_j|x>_S = f_j^dagger S x.
        const Complex coeff = dot(block[j], sx);
        const auto& f = block[j];
        for (std::size_t i = 0; i < y.size(); ++i) { y[i] -= coeff * f[i]; }
    }
}

// Adjoint projector P^dagger y = y - S F (F^dagger y).  S f is supplied by the
// caller so that it is applied once per block vector for the whole solve.
void apply_projector_adjoint(const std::vector<std::vector<Complex>>& block,
                             const std::vector<std::vector<Complex>>& block_s,
                             const std::vector<Complex>& y,
                             std::vector<Complex>& out)
{
    out = y;
    const std::size_t n = std::min(block.size(), block_s.size());
    for (std::size_t j = 0; j < n; ++j)
    {
        const Complex coeff = dot(block[j], y);
        const auto& sf = block_s[j];
        for (std::size_t i = 0; i < out.size(); ++i) { out[i] -= coeff * sf[i]; }
    }
}

void apply_projector_real(const std::vector<std::vector<double>>& block,
                          const std::vector<std::vector<double>>& block_s,
                          const std::vector<Complex>& x,
                          std::vector<Complex>& y)
{
    y = x;
    const std::size_t nvec = block.size();
    const std::size_t ndof = y.size();
    Complex* y_ptr = y.data();
    for (std::size_t j = 0; j < nvec; ++j)
    {
        const Complex coeff = dot_real(block_s[j], x);
        const double* f_ptr = block[j].data();
        for (std::size_t i = 0; i < ndof; ++i) { y_ptr[i] -= coeff * f_ptr[i]; }
    }
}

void apply_projector_adjoint_real(const std::vector<std::vector<double>>& block,
                                  const std::vector<std::vector<double>>& block_s,
                                  const std::vector<Complex>& y,
                                  std::vector<Complex>& out)
{
    out = y;
    const std::size_t nvec = block.size();
    const std::size_t ndof = out.size();
    Complex* out_ptr = out.data();
    for (std::size_t j = 0; j < nvec; ++j)
    {
        const Complex coeff = dot_real(block[j], y);
        const double* sf_ptr = block_s[j].data();
        for (std::size_t i = 0; i < ndof; ++i) { out_ptr[i] -= coeff * sf_ptr[i]; }
    }
}

#ifdef __MKL
void apply_projector_flat_c(int ndof, int nblock,
                            const Complex* block_flat,
                            const Complex* block_s_flat,
                            const std::vector<Complex>& x,
                            std::vector<Complex>& y,
                            std::vector<Complex>& coeff)
{
    y = x;
    if (nblock <= 0 || ndof <= 0) { return; }
    coeff.resize(static_cast<std::size_t>(nblock));
    const Complex one(1.0, 0.0), zero(0.0, 0.0), minus_one(-1.0, 0.0);
    cblas_zgemv(CblasColMajor, CblasConjTrans, ndof, nblock,
                &one, block_s_flat, ndof, x.data(), 1, &zero, coeff.data(), 1);
    cblas_zgemv(CblasColMajor, CblasNoTrans, ndof, nblock,
                &minus_one, block_flat, ndof, coeff.data(), 1, &one, y.data(), 1);
}

void apply_projector_adjoint_flat_c(int ndof, int nblock,
                                    const Complex* block_flat,
                                    const Complex* block_s_flat,
                                    const std::vector<Complex>& y,
                                    std::vector<Complex>& out,
                                    std::vector<Complex>& coeff)
{
    out = y;
    if (nblock <= 0 || ndof <= 0) { return; }
    coeff.resize(static_cast<std::size_t>(nblock));
    const Complex one(1.0, 0.0), zero(0.0, 0.0), minus_one(-1.0, 0.0);
    cblas_zgemv(CblasColMajor, CblasConjTrans, ndof, nblock,
                &one, block_flat, ndof, y.data(), 1, &zero, coeff.data(), 1);
    cblas_zgemv(CblasColMajor, CblasNoTrans, ndof, nblock,
                &minus_one, block_s_flat, ndof, coeff.data(), 1, &one, out.data(), 1);
}

void apply_projector_flat_r(int ndof, int nblock,
                            const double* block_r,
                            const double* block_s_r,
                            const std::vector<Complex>& x,
                            std::vector<Complex>& y,
                            std::vector<double>& ri_buf,
                            std::vector<double>& coeff_r)
{
    y.resize(static_cast<std::size_t>(ndof));
    if (nblock <= 0 || ndof <= 0) { y = x; return; }
    ri_buf.resize(static_cast<std::size_t>(2 * ndof));
    coeff_r.resize(static_cast<std::size_t>(2 * nblock));
    double* xr = ri_buf.data();
    double* xi = xr + ndof;
    const Complex* xp = x.data();
    for (int i = 0; i < ndof; ++i)
    {
        xr[i] = xp[i].real();
        xi[i] = xp[i].imag();
    }
    cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, nblock, 2, ndof,
                1.0, block_s_r, ndof, ri_buf.data(), ndof, 0.0, coeff_r.data(), nblock);
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, ndof, 2, nblock,
                -1.0, block_r, ndof, coeff_r.data(), nblock, 1.0, ri_buf.data(), ndof);
    Complex* yp = y.data();
    for (int i = 0; i < ndof; ++i) { yp[i] = Complex(xr[i], xi[i]); }
}

void apply_projector_adjoint_flat_r(int ndof, int nblock,
                                    const double* block_r,
                                    const double* block_s_r,
                                    const std::vector<Complex>& y,
                                    std::vector<Complex>& out,
                                    std::vector<double>& ri_buf,
                                    std::vector<double>& coeff_r)
{
    apply_projector_flat_r(ndof, nblock, block_s_r, block_r, y, out, ri_buf, coeff_r);
}
#endif


} // namespace

void orthonormalize_sternheimer_fe_block(const SternheimerFESystem& system,
                                         std::vector<std::vector<std::complex<double>>>& block)
{
    const std::size_t m = block.size();
    if (m == 0) { return; }
    const int ndof = static_cast<int>(block.front().size());
    std::vector<std::vector<Complex>> sblock(m);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < static_cast<int>(m); ++i)
    {
        apply_overlap(system, block[static_cast<std::size_t>(i)], sblock[static_cast<std::size_t>(i)]);
    }
    std::vector<std::vector<Complex>> result;
    result.reserve(m);
    std::vector<Complex> q_flat(static_cast<std::size_t>(ndof) * m);
    std::vector<Complex> sq_flat(static_cast<std::size_t>(ndof) * m);
    std::vector<Complex> coeffs(m);
    const Complex one(1.0, 0.0), zero(0.0, 0.0), neg_one(-1.0, 0.0);
    int k = 0;
    for (std::size_t idx = 0; idx < m; ++idx)
    {
        auto& vec = block[idx];
        auto& svec = sblock[idx];
        if (k > 0)
        {
            for (int pass = 0; pass < 2; ++pass)
            {
#ifdef __MKL
                cblas_zgemv(CblasColMajor, CblasConjTrans, ndof, k,
                            &one, q_flat.data(), ndof, svec.data(), 1, &zero, coeffs.data(), 1);
                cblas_zgemv(CblasColMajor, CblasNoTrans, ndof, k,
                            &neg_one, q_flat.data(), ndof, coeffs.data(), 1, &one, vec.data(), 1);
                cblas_zgemv(CblasColMajor, CblasNoTrans, ndof, k,
                            &neg_one, sq_flat.data(), ndof, coeffs.data(), 1, &one, svec.data(), 1);
#else
                for (int j = 0; j < k; ++j)
                {
                    Complex c(0.0, 0.0);
                    const Complex* qj = q_flat.data() + static_cast<std::size_t>(j) * ndof;
                    const Complex* sqj = sq_flat.data() + static_cast<std::size_t>(j) * ndof;
                    for (int r = 0; r < ndof; ++r) { c += std::conj(qj[r]) * svec[r]; }
                    for (int r = 0; r < ndof; ++r) { vec[r] -= c * qj[r]; svec[r] -= c * sqj[r]; }
                }
#endif
            }
        }
        const double s_norm = std::sqrt(std::max(0.0, dot(vec, svec).real()));
        if (s_norm < 1e-10) { continue; }
        const double inv = 1.0 / s_norm;
        Complex* qk = q_flat.data() + static_cast<std::size_t>(k) * ndof;
        Complex* sqk = sq_flat.data() + static_cast<std::size_t>(k) * ndof;
        for (int r = 0; r < ndof; ++r)
        {
            vec[static_cast<std::size_t>(r)] *= inv;
            svec[static_cast<std::size_t>(r)] *= inv;
            qk[r] = vec[static_cast<std::size_t>(r)];
            sqk[r] = svec[static_cast<std::size_t>(r)];
        }
        result.push_back(std::move(vec));
        ++k;
    }
    block = std::move(result);
}

namespace
{

// Cyclic Jacobi diagonalization of a small Hermitian matrix.  For the 2x2
// block [[alpha, a], [a*, gamma]] with a = r e^{i phi}, the unitary
//   U = [[c, s e^{i phi}], [-s e^{-i phi}, c]]
// zeroes the off-diagonal for tan(2 theta) = -2 r / (alpha - gamma).
// On return a is diagonal and the columns of vec hold the eigenvectors.
void hermitian_jacobi(std::vector<std::vector<Complex>>& a,
                      std::vector<std::vector<Complex>>& vec,
                      std::vector<double>& eigenvalues)
{
    const int n = static_cast<int>(a.size());
    vec.assign(static_cast<std::size_t>(n), std::vector<Complex>(static_cast<std::size_t>(n), Complex(0.0, 0.0)));
    for (int i = 0; i < n; ++i) { vec[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)] = 1.0; }

    for (int sweep = 0; sweep < 200; ++sweep)
    {
        double off = 0.0;
        for (int p = 0; p < n; ++p)
        {
            for (int q = p + 1; q < n; ++q) { off += std::norm(a[static_cast<std::size_t>(p)][static_cast<std::size_t>(q)]); }
        }
        if (off < 1e-26) { break; }
        for (int p = 0; p < n; ++p)
        {
            for (int q = p + 1; q < n; ++q)
            {
                const Complex apq = a[static_cast<std::size_t>(p)][static_cast<std::size_t>(q)];
                const double r = std::abs(apq);
                if (r < 1e-20) { continue; }
                const double app = a[static_cast<std::size_t>(p)][static_cast<std::size_t>(p)].real();
                const double aqq = a[static_cast<std::size_t>(q)][static_cast<std::size_t>(q)].real();
                const double theta = 0.5 * std::atan2(-2.0 * r, app - aqq);
                const double c = std::cos(theta);
                const double s = std::sin(theta);
                const Complex phase = apq / r;
                // A <- J^dagger A J, applied in place on rows/columns p and q.
                for (int k = 0; k < n; ++k)
                {
                    const Complex akp = a[static_cast<std::size_t>(k)][static_cast<std::size_t>(p)];
                    const Complex akq = a[static_cast<std::size_t>(k)][static_cast<std::size_t>(q)];
                    a[static_cast<std::size_t>(k)][static_cast<std::size_t>(p)] = c * akp - s * std::conj(phase) * akq;
                    a[static_cast<std::size_t>(k)][static_cast<std::size_t>(q)] = s * phase * akp + c * akq;
                }
                for (int k = 0; k < n; ++k)
                {
                    const Complex apk = a[static_cast<std::size_t>(p)][static_cast<std::size_t>(k)];
                    const Complex aqk = a[static_cast<std::size_t>(q)][static_cast<std::size_t>(k)];
                    a[static_cast<std::size_t>(p)][static_cast<std::size_t>(k)] = c * apk - s * phase * aqk;
                    a[static_cast<std::size_t>(q)][static_cast<std::size_t>(k)] = s * std::conj(phase) * apk + c * aqk;
                }
                a[static_cast<std::size_t>(p)][static_cast<std::size_t>(q)] = Complex(0.0, 0.0);
                a[static_cast<std::size_t>(q)][static_cast<std::size_t>(p)] = Complex(0.0, 0.0);
                // V <- V J.
                for (int k = 0; k < n; ++k)
                {
                    const Complex vkp = vec[static_cast<std::size_t>(k)][static_cast<std::size_t>(p)];
                    const Complex vkq = vec[static_cast<std::size_t>(k)][static_cast<std::size_t>(q)];
                    vec[static_cast<std::size_t>(k)][static_cast<std::size_t>(p)] = c * vkp - s * std::conj(phase) * vkq;
                    vec[static_cast<std::size_t>(k)][static_cast<std::size_t>(q)] = s * phase * vkp + c * vkq;
                }
            }
        }
    }
    eigenvalues.assign(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) { eigenvalues[static_cast<std::size_t>(i)] = a[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)].real(); }
}

SternheimerFEDeltaPrepared::FDMData build_fdm_data(const SternheimerFEHamiltonian& hamiltonian,
                                                   const double k[3])
{
    SternheimerFEDeltaPrepared::FDMData fdm;
    const SternheimerFEMesh& mesh = hamiltonian.mesh();
    if (!mesh.periodic_x() || !mesh.periodic_y() || !mesh.periodic_z()) { return fdm; }
    fdm.n[0] = mesh.nn1();
    fdm.n[1] = mesh.nn2();
    fdm.n[2] = mesh.nnz();
    if (fdm.n[0] <= 0 || fdm.n[1] <= 0 || fdm.n[2] <= 0
        || fdm.n[0] * fdm.n[1] * fdm.n[2] != mesh.ndof())
    {
        return fdm;
    }
    double cell[3][3];
    mesh.cell(cell);
    const double det = cell[0][0] * (cell[1][1] * cell[2][2] - cell[1][2] * cell[2][1])
                       - cell[0][1] * (cell[1][0] * cell[2][2] - cell[1][2] * cell[2][0])
                       + cell[0][2] * (cell[1][0] * cell[2][1] - cell[1][1] * cell[2][0]);
    if (std::abs(det) < 1e-14) { return fdm; }
    fdm.cell_volume = std::abs(det);
    const double inv_det = 1.0 / det;
    double dual[3][3];
    dual[0][0] = (cell[1][1] * cell[2][2] - cell[1][2] * cell[2][1]) * inv_det;
    dual[0][1] = (cell[0][2] * cell[2][1] - cell[0][1] * cell[2][2]) * inv_det;
    dual[0][2] = (cell[0][1] * cell[1][2] - cell[0][2] * cell[1][1]) * inv_det;
    dual[1][0] = (cell[1][2] * cell[2][0] - cell[1][0] * cell[2][2]) * inv_det;
    dual[1][1] = (cell[0][0] * cell[2][2] - cell[0][2] * cell[2][0]) * inv_det;
    dual[1][2] = (cell[0][2] * cell[1][0] - cell[0][0] * cell[1][2]) * inv_det;
    dual[2][0] = (cell[1][0] * cell[2][1] - cell[1][1] * cell[2][0]) * inv_det;
    dual[2][1] = (cell[0][1] * cell[2][0] - cell[0][0] * cell[2][1]) * inv_det;
    dual[2][2] = (cell[0][0] * cell[1][1] - cell[0][1] * cell[1][0]) * inv_det;

    double kappa[3];
    for (int d = 0; d < 3; ++d)
    {
        fdm.half_g[d] = 0.5 * (dual[d][0] * dual[d][0] + dual[d][1] * dual[d][1] + dual[d][2] * dual[d][2]);
        kappa[d] = k[0] * cell[0][d] + k[1] * cell[1][d] + k[2] * cell[2][d];
    }
    if (hamiltonian.has_local_potential())
    {
        const auto& s_diag = hamiltonian.overlap_diag();
        const auto& v_diag = hamiltonian.local_diag();
        double sum_s = 0.0, sum_v = 0.0;
        for (std::size_t i = 0; i < s_diag.size(); ++i) { sum_s += s_diag[i]; sum_v += v_diag[i]; }
        fdm.mean_vloc = (sum_s > 1e-30) ? (sum_v / sum_s) : 0.0;
    }

    const int order = mesh.order();
    const int p = order + 1;
    const LagrangeBasis1D basis(order);
    const GaussLegendre1D gl(order + 1);
    std::vector<double> m_ref(static_cast<std::size_t>(p * p), 0.0);
    std::vector<double> g_ref(static_cast<std::size_t>(p * p), 0.0);
    std::vector<double> k_ref(static_cast<std::size_t>(p * p), 0.0);
    for (int q = 0; q < gl.size(); ++q)
    {
        const double xi = gl.point(q);
        const double w = gl.weight(q);
        for (int a = 0; a < p; ++a)
        {
            const double va = basis.value(a, xi);
            const double da = basis.derivative(a, xi);
            for (int b = 0; b < p; ++b)
            {
                const double vb = basis.value(b, xi);
                const double db = basis.derivative(b, xi);
                m_ref[static_cast<std::size_t>(a * p + b)] += w * va * vb;
                g_ref[static_cast<std::size_t>(a * p + b)] += w * va * db;
                k_ref[static_cast<std::size_t>(a * p + b)] += w * da * db;
            }
        }
    }

    const int ne_arr[3] = {mesh.n1(), mesh.n2(), mesh.nz()};
    const std::vector<double>* frac_arr[3]
        = {&mesh.element_fraction_x(), &mesh.element_fraction_y(), &mesh.element_fraction_z()};

    for (int d = 0; d < 3; ++d)
    {
        const int N = fdm.n[d];
        const int ne = ne_arr[d];
        const auto& fracs = *frac_arr[d];
        std::vector<double> M(static_cast<std::size_t>(N * N), 0.0);
        std::vector<std::vector<Complex>> H(static_cast<std::size_t>(N),
                                            std::vector<Complex>(static_cast<std::size_t>(N), Complex(0.0, 0.0)));
        for (int ie = 0; ie < ne; ++ie)
        {
            const double he = fracs[static_cast<std::size_t>(ie + 1)] - fracs[static_cast<std::size_t>(ie)];
            const double inv_he = 1.0 / he;
            const double k2_he = kappa[d] * kappa[d] * he;
            for (int a = 0; a < p; ++a)
            {
                const int ia = (order * ie + a) % N;
                for (int b = 0; b < p; ++b)
                {
                    const int ib = (order * ie + b) % N;
                    const double mab = m_ref[static_cast<std::size_t>(a * p + b)];
                    const double kab = k_ref[static_cast<std::size_t>(a * p + b)];
                    const double gab = g_ref[static_cast<std::size_t>(a * p + b)];
                    const double gba = g_ref[static_cast<std::size_t>(b * p + a)];
                    M[static_cast<std::size_t>(ia * N + ib)] += he * mab;
                    H[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)]
                        += Complex(kab * inv_he + k2_he * mab, kappa[d] * (gba - gab));
                }
            }
        }
        std::vector<double> L(static_cast<std::size_t>(N * N), 0.0);
        for (int i = 0; i < N; ++i)
        {
            for (int j = 0; j <= i; ++j)
            {
                double sum = M[static_cast<std::size_t>(i * N + j)];
                for (int c = 0; c < j; ++c)
                {
                    sum -= L[static_cast<std::size_t>(i * N + c)] * L[static_cast<std::size_t>(j * N + c)];
                }
                if (i == j)
                {
                    if (sum <= 1e-18) { return fdm; }
                    L[static_cast<std::size_t>(i * N + j)] = std::sqrt(sum);
                }
                else
                {
                    L[static_cast<std::size_t>(i * N + j)] = sum / L[static_cast<std::size_t>(j * N + j)];
                }
            }
        }
        std::vector<std::vector<Complex>> Y(static_cast<std::size_t>(N),
                                            std::vector<Complex>(static_cast<std::size_t>(N), Complex(0.0, 0.0)));
        for (int col = 0; col < N; ++col)
        {
            for (int i = 0; i < N; ++i)
            {
                Complex sum = H[static_cast<std::size_t>(i)][static_cast<std::size_t>(col)];
                for (int c = 0; c < i; ++c)
                {
                    sum -= L[static_cast<std::size_t>(i * N + c)] * Y[static_cast<std::size_t>(c)][static_cast<std::size_t>(col)];
                }
                Y[static_cast<std::size_t>(i)][static_cast<std::size_t>(col)] = sum / L[static_cast<std::size_t>(i * N + i)];
            }
        }
        std::vector<std::vector<Complex>> Ht(static_cast<std::size_t>(N),
                                             std::vector<Complex>(static_cast<std::size_t>(N), Complex(0.0, 0.0)));
        for (int row = 0; row < N; ++row)
        {
            for (int j = 0; j < N; ++j)
            {
                Complex sum = Y[static_cast<std::size_t>(row)][static_cast<std::size_t>(j)];
                for (int c = 0; c < j; ++c)
                {
                    sum -= L[static_cast<std::size_t>(j * N + c)] * Ht[static_cast<std::size_t>(row)][static_cast<std::size_t>(c)];
                }
                Ht[static_cast<std::size_t>(row)][static_cast<std::size_t>(j)] = sum / L[static_cast<std::size_t>(j * N + j)];
            }
        }
        for (int i = 0; i < N; ++i)
        {
            Ht[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)]
                = Complex(Ht[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)].real(), 0.0);
            for (int j = i + 1; j < N; ++j)
            {
                const Complex avg = 0.5 * (Ht[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
                                           + std::conj(Ht[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)]));
                Ht[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = avg;
                Ht[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = std::conj(avg);
            }
        }
        std::vector<std::vector<Complex>> U;
        hermitian_jacobi(Ht, U, fdm.lambda[d]);
        for (double& lam: fdm.lambda[d]) { if (lam < 0.0) { lam = 0.0; } }
        fdm.q[d].assign(static_cast<std::size_t>(N * N), Complex(0.0, 0.0));
        fdm.q_adj[d].assign(static_cast<std::size_t>(N * N), Complex(0.0, 0.0));
        for (int m = 0; m < N; ++m)
        {
            for (int i = N - 1; i >= 0; --i)
            {
                Complex sum = U[static_cast<std::size_t>(i)][static_cast<std::size_t>(m)];
                for (int c = i + 1; c < N; ++c)
                {
                    sum -= L[static_cast<std::size_t>(c * N + i)] * fdm.q[d][static_cast<std::size_t>(c * N + m)];
                }
                const Complex qim = sum / L[static_cast<std::size_t>(i * N + i)];
                fdm.q[d][static_cast<std::size_t>(i * N + m)] = qim;
                fdm.q_adj[d][static_cast<std::size_t>(m * N + i)] = std::conj(qim);
            }
        }
    }
    fdm.ready = true;
    return fdm;
}

void apply_fdm(const SternheimerFEDeltaPrepared::FDMData& fdm,
               double shift_re,
               double shift_im,
               const std::vector<Complex>& in,
               std::vector<Complex>& out,
               std::vector<Complex>& buf1,
               std::vector<Complex>& buf2)
{
    const int N1 = fdm.n[0], N2 = fdm.n[1], N3 = fdm.n[2];
    const int N12 = N1 * N2;
    const int N23 = N2 * N3;
    const int Ntot = N12 * N3;
    buf1.resize(static_cast<std::size_t>(Ntot));
    buf2.resize(static_cast<std::size_t>(Ntot));
    out.resize(static_cast<std::size_t>(Ntot));

    const Complex* q1a = fdm.q_adj[0].data();
    const Complex* q2a = fdm.q_adj[1].data();
    const Complex* q3a = fdm.q_adj[2].data();
    const Complex* q1 = fdm.q[0].data();
    const Complex* q2 = fdm.q[1].data();
    const Complex* q3 = fdm.q[2].data();
    const Complex* in_p = in.data();
    Complex* b1_p = buf1.data();
    Complex* b2_p = buf2.data();
    Complex* out_p = out.data();

#ifdef __MKL
    const Complex one(1.0, 0.0), zero(0.0, 0.0);
    // Mode-1 forward: B1[m1, col] = sum_i1 q1a[m1*N1 + i1] * in[i1, col]
    cblas_zgemm(CblasColMajor, CblasTrans, CblasNoTrans, N1, N23, N1,
                &one, q1a, N1, in_p, N1, &zero, b1_p, N1);
    // Mode-2 forward: per i3 slice (N1 x N2) * q2a_cm (N2 x N2)
    for (int i3 = 0; i3 < N3; ++i3)
    {
        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, N1, N2, N2,
                    &one, b1_p + static_cast<std::size_t>(i3 * N12), N1,
                    q2a, N2, &zero, b2_p + static_cast<std::size_t>(i3 * N12), N1);
    }
    // Mode-3 forward: B2 (N12 x N3) * q3a_cm (N3 x N3)
    cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, N12, N3, N3,
                &one, b2_p, N12, q3a, N3, &zero, b1_p, N12);
#else
    for (int col = 0; col < N23; ++col)
    {
        const Complex* src = in_p + static_cast<std::size_t>(col * N1);
        Complex* dst = b1_p + static_cast<std::size_t>(col * N1);
        for (int m1 = 0; m1 < N1; ++m1)
        {
            const Complex* row = q1a + static_cast<std::size_t>(m1 * N1);
            Complex sum(0.0, 0.0);
            for (int i1 = 0; i1 < N1; ++i1) { sum += row[i1] * src[i1]; }
            dst[m1] = sum;
        }
    }
    for (int i3 = 0; i3 < N3; ++i3)
    {
        const Complex* src_slice = b1_p + static_cast<std::size_t>(i3 * N12);
        Complex* dst_slice = b2_p + static_cast<std::size_t>(i3 * N12);
        for (int m2 = 0; m2 < N2; ++m2)
        {
            Complex* dst_row = dst_slice + static_cast<std::size_t>(m2 * N1);
            const Complex c0 = q2a[static_cast<std::size_t>(m2 * N2)];
            for (int m1 = 0; m1 < N1; ++m1) { dst_row[m1] = c0 * src_slice[m1]; }
            for (int i2 = 1; i2 < N2; ++i2)
            {
                const Complex c = q2a[static_cast<std::size_t>(m2 * N2 + i2)];
                const Complex* src_row = src_slice + static_cast<std::size_t>(i2 * N1);
                for (int m1 = 0; m1 < N1; ++m1) { dst_row[m1] += c * src_row[m1]; }
            }
        }
    }
    for (int m3 = 0; m3 < N3; ++m3)
    {
        Complex* dst_sl = b1_p + static_cast<std::size_t>(m3 * N12);
        const Complex c0 = q3a[static_cast<std::size_t>(m3 * N3)];
        for (int p = 0; p < N12; ++p) { dst_sl[p] = c0 * b2_p[p]; }
        for (int i3 = 1; i3 < N3; ++i3)
        {
            const Complex c = q3a[static_cast<std::size_t>(m3 * N3 + i3)];
            const Complex* src_sl = b2_p + static_cast<std::size_t>(i3 * N12);
            for (int p = 0; p < N12; ++p) { dst_sl[p] += c * src_sl[p]; }
        }
    }
#endif

    const double inv_vol = 1.0 / fdm.cell_volume;
    for (int m3 = 0; m3 < N3; ++m3)
    {
        const double k3 = fdm.half_g[2] * fdm.lambda[2][static_cast<std::size_t>(m3)] + shift_re;
        for (int m2 = 0; m2 < N2; ++m2)
        {
            const double k23 = k3 + fdm.half_g[1] * fdm.lambda[1][static_cast<std::size_t>(m2)];
            Complex* row = b1_p + static_cast<std::size_t>((m3 * N2 + m2) * N1);
            for (int m1 = 0; m1 < N1; ++m1)
            {
                const double re_d = k23 + fdm.half_g[0] * fdm.lambda[0][static_cast<std::size_t>(m1)];
                row[m1] *= inv_vol / Complex(re_d, shift_im);
            }
        }
    }

#ifdef __MKL
    // Mode-3 inverse: B1 (N12 x N3) * q3_cm (N3 x N3)
    cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, N12, N3, N3,
                &one, b1_p, N12, q3, N3, &zero, b2_p, N12);
    // Mode-2 inverse: per i3 slice (N1 x N2) * q2_cm (N2 x N2)
    for (int i3 = 0; i3 < N3; ++i3)
    {
        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, N1, N2, N2,
                    &one, b2_p + static_cast<std::size_t>(i3 * N12), N1,
                    q2, N2, &zero, b1_p + static_cast<std::size_t>(i3 * N12), N1);
    }
    // Mode-1 inverse: q1_cm^T (N1 x N1) * B1 (N1 x N23)
    cblas_zgemm(CblasColMajor, CblasTrans, CblasNoTrans, N1, N23, N1,
                &one, q1, N1, b1_p, N1, &zero, out_p, N1);
#else
    for (int i3 = 0; i3 < N3; ++i3)
    {
        Complex* dst_sl = b2_p + static_cast<std::size_t>(i3 * N12);
        const Complex c0 = q3[static_cast<std::size_t>(i3 * N3)];
        for (int p = 0; p < N12; ++p) { dst_sl[p] = c0 * b1_p[p]; }
        for (int m3 = 1; m3 < N3; ++m3)
        {
            const Complex c = q3[static_cast<std::size_t>(i3 * N3 + m3)];
            const Complex* src_sl = b1_p + static_cast<std::size_t>(m3 * N12);
            for (int p = 0; p < N12; ++p) { dst_sl[p] += c * src_sl[p]; }
        }
    }
    for (int i3 = 0; i3 < N3; ++i3)
    {
        const Complex* src_slice = b2_p + static_cast<std::size_t>(i3 * N12);
        Complex* dst_slice = b1_p + static_cast<std::size_t>(i3 * N12);
        for (int i2 = 0; i2 < N2; ++i2)
        {
            Complex* dst_row = dst_slice + static_cast<std::size_t>(i2 * N1);
            const Complex c0 = q2[static_cast<std::size_t>(i2 * N2)];
            for (int m1 = 0; m1 < N1; ++m1) { dst_row[m1] = c0 * src_slice[m1]; }
            for (int m2 = 1; m2 < N2; ++m2)
            {
                const Complex c = q2[static_cast<std::size_t>(i2 * N2 + m2)];
                const Complex* src_row = src_slice + static_cast<std::size_t>(m2 * N1);
                for (int m1 = 0; m1 < N1; ++m1) { dst_row[m1] += c * src_row[m1]; }
            }
        }
    }
    for (int col = 0; col < N23; ++col)
    {
        const Complex* src = b1_p + static_cast<std::size_t>(col * N1);
        Complex* dst = out_p + static_cast<std::size_t>(col * N1);
        for (int i1 = 0; i1 < N1; ++i1)
        {
            const Complex* row = q1 + static_cast<std::size_t>(i1 * N1);
            Complex sum(0.0, 0.0);
            for (int m1 = 0; m1 < N1; ++m1) { sum += row[m1] * src[m1]; }
            dst[i1] = sum;
        }
    }
#endif
}

} // namespace

void ritz_rotate_sternheimer_fe_block(const SternheimerFESystem& system,
                                      const SternheimerFEHamiltonian& hamiltonian,
                                      const double k[3],
                                      std::vector<std::vector<std::complex<double>>>& block,
                                      std::vector<double>& energies)
{
    const int n = static_cast<int>(block.size());
    if (n == 0) { energies.clear(); return; }
    orthonormalize_sternheimer_fe_block(system, block);
    const int m = static_cast<int>(block.size());
    std::vector<std::vector<Complex>> h_sub(static_cast<std::size_t>(m),
                                            std::vector<Complex>(static_cast<std::size_t>(m), Complex(0.0, 0.0)));
    for (int i = 0; i < m; ++i)
    {
        std::vector<Complex> hx;
        hamiltonian.apply(k, block[static_cast<std::size_t>(i)], hx);
        for (int j = 0; j < m; ++j) { h_sub[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = dot(block[static_cast<std::size_t>(j)], hx); }
    }
    std::vector<std::vector<Complex>> vec;
    hermitian_jacobi(h_sub, vec, energies);
    std::vector<std::vector<Complex>> rotated(static_cast<std::size_t>(m),
                                             std::vector<Complex>(static_cast<std::size_t>(block[0].size()), Complex(0.0, 0.0)));
    for (int i = 0; i < m; ++i)
    {
        for (int j = 0; j < m; ++j)
        {
            for (std::size_t q = 0; q < rotated[static_cast<std::size_t>(i)].size(); ++q)
            {
                rotated[static_cast<std::size_t>(i)][q] += block[static_cast<std::size_t>(j)][q]
                                                           * vec[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)];
            }
        }
    }
    block = std::move(rotated);
}

SternheimerFESolveResult solve_sternheimer_fe_projected(const SternheimerFEHamiltonian& hamiltonian,
                                                        const double k[3],
                                                        double epsilon_occupied,
                                                        double omega,
                                                        const std::vector<std::vector<std::complex<double>>>& occupied,
                                                        const std::vector<std::complex<double>>& source,
                                                        const SternheimerFESolveOptions& options)
{
    const SternheimerFESystem& system = hamiltonian.system();
    const int ndof = system.ndof;

    // S F is fixed for the whole solve: build it once instead of once per
    // Krylov iteration.
    std::vector<std::vector<Complex>> occupied_s(occupied.size(),
                                                 std::vector<Complex>(static_cast<std::size_t>(ndof)));
    for (std::size_t j = 0; j < occupied.size(); ++j) { apply_overlap(system, occupied[j], occupied_s[j]); }

    const Complex shift_s = -Complex(epsilon_occupied, -omega);
    std::vector<Complex> px(static_cast<std::size_t>(ndof));
    std::vector<Complex> z(static_cast<std::size_t>(ndof));
    auto apply = [&](const std::vector<Complex>& x, std::vector<Complex>& y) {
        apply_projector(occupied, &occupied_s, system, x, px);
        hamiltonian.apply_shifted(k, shift_s, px, z);
        apply_projector_adjoint(occupied, occupied_s, z, y);
    };

    std::vector<Complex> rhs;
    apply_projector_adjoint(occupied, occupied_s, source, rhs);

    SternheimerFESolveResult result;
    auto identity_precond = [](const std::vector<Complex>& in, std::vector<Complex>& out) { out = in; };
    result.converged = gmres(apply, identity_precond, rhs, result.solution, options.tolerance,
                             options.max_iterations, options.krylov_dimension, &result.iterations,
                             &result.relative_residual);
    // The solution lives in the complement of the occupied block.
    std::vector<Complex> projected;
    apply_projector(occupied, &occupied_s, system, result.solution, projected);
    result.solution = std::move(projected);
    return result;
}

SternheimerFEDeltaPrepared prepare_sternheimer_fe_delta(const SternheimerFEHamiltonian& hamiltonian,
                                                        const double k[3],
                                                        double epsilon_occupied,
                                                        const std::vector<std::vector<Complex>>& occupied,
                                                        const std::vector<std::vector<Complex>>& retained,
                                                        const std::vector<double>& retained_energies)
{
    const SternheimerFESystem& system = hamiltonian.system();
    const int ndof = system.ndof;
    SternheimerFEDeltaPrepared prepared;
    prepared.epsilon_occupied = epsilon_occupied;
    prepared.block = occupied;
    for (const auto& vector: retained) { prepared.block.push_back(vector); }
    orthonormalize_sternheimer_fe_block(system, prepared.block);
    const int nblock = static_cast<int>(prepared.block.size());
    prepared.occupied_count = static_cast<int>(occupied.size());
    const int nretained = std::max(0, nblock - prepared.occupied_count);
    prepared.retained_energies.assign(static_cast<std::size_t>(nretained), 0.0);
    for (int a = 0; a < nretained; ++a)
    {
        prepared.retained_energies[static_cast<std::size_t>(a)]
            = a < static_cast<int>(retained_energies.size()) ? retained_energies[static_cast<std::size_t>(a)] : 0.0;
    }
    // Cache S applied to every block vector: the adjoint projector needs it at
    // every Krylov iteration, and it is frequency- and channel-independent.
    prepared.block_s.assign(prepared.block.size(),
                            std::vector<Complex>(static_cast<std::size_t>(ndof)));
    for (std::size_t j = 0; j < prepared.block.size(); ++j)
    {
        apply_overlap(system, prepared.block[j], prepared.block_s[j]);
    }

    // r_a = (H(k) - eps_a S) a_a does not depend on the channel or on omega.
    prepared.residuals.assign(static_cast<std::size_t>(nretained),
                              std::vector<Complex>(static_cast<std::size_t>(ndof)));
    for (int a = 0; a < nretained; ++a)
    {
        const int index = prepared.occupied_count + a;
        std::vector<Complex> hx;
        hamiltonian.apply(k, prepared.block[static_cast<std::size_t>(index)], hx);
        std::vector<Complex> sx;
        apply_overlap(system, prepared.block[static_cast<std::size_t>(index)], sx);
        const double eps_a = prepared.retained_energies[static_cast<std::size_t>(a)];
        std::vector<Complex>& r = prepared.residuals[static_cast<std::size_t>(a)];
        for (int i = 0; i < ndof; ++i)
        {
            r[static_cast<std::size_t>(i)] = hx[static_cast<std::size_t>(i)] - eps_a * sx[static_cast<std::size_t>(i)];
        }
    }

    // Detect whether all block/residual vectors are real (standard at Gamma).
    double max_im = 0.0;
    for (const auto& vec: prepared.block)
    {
        for (const auto& v: vec) { max_im = std::max(max_im, std::abs(v.imag())); }
    }
    for (const auto& vec: prepared.residuals)
    {
        for (const auto& v: vec) { max_im = std::max(max_im, std::abs(v.imag())); }
    }
    prepared.real_block = (max_im < 1e-13);
    if (prepared.real_block)
    {
        prepared.block_real.resize(prepared.block.size(), std::vector<double>(static_cast<std::size_t>(ndof)));
        prepared.block_s_real.resize(prepared.block_s.size(), std::vector<double>(static_cast<std::size_t>(ndof)));
        for (std::size_t j = 0; j < prepared.block.size(); ++j)
        {
            for (int i = 0; i < ndof; ++i)
            {
                prepared.block_real[j][static_cast<std::size_t>(i)] = prepared.block[j][static_cast<std::size_t>(i)].real();
                prepared.block_s_real[j][static_cast<std::size_t>(i)] = prepared.block_s[j][static_cast<std::size_t>(i)].real();
            }
        }
        prepared.residuals_real.resize(prepared.residuals.size(), std::vector<double>(static_cast<std::size_t>(ndof)));
        for (std::size_t a = 0; a < prepared.residuals.size(); ++a)
        {
            for (int i = 0; i < ndof; ++i)
            {
                prepared.residuals_real[a][static_cast<std::size_t>(i)] = prepared.residuals[a][static_cast<std::size_t>(i)].real();
            }
        }
    }
    prepared.ndof = ndof;
    prepared.block_flat.resize(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(nblock));
    prepared.block_s_flat.resize(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(nblock));
    for (int j = 0; j < nblock; ++j)
    {
        std::memcpy(&prepared.block_flat[static_cast<std::size_t>(j) * static_cast<std::size_t>(ndof)],
                    prepared.block[static_cast<std::size_t>(j)].data(),
                    static_cast<std::size_t>(ndof) * sizeof(Complex));
        std::memcpy(&prepared.block_s_flat[static_cast<std::size_t>(j) * static_cast<std::size_t>(ndof)],
                    prepared.block_s[static_cast<std::size_t>(j)].data(),
                    static_cast<std::size_t>(ndof) * sizeof(Complex));
    }
    prepared.residuals_flat.resize(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(nretained));
    for (int a = 0; a < nretained; ++a)
    {
        std::memcpy(&prepared.residuals_flat[static_cast<std::size_t>(a) * static_cast<std::size_t>(ndof)],
                    prepared.residuals[static_cast<std::size_t>(a)].data(),
                    static_cast<std::size_t>(ndof) * sizeof(Complex));
    }
    if (prepared.real_block)
    {
        prepared.block_real_flat.resize(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(nblock));
        prepared.block_s_real_flat.resize(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(nblock));
        for (int j = 0; j < nblock; ++j)
        {
            std::memcpy(&prepared.block_real_flat[static_cast<std::size_t>(j) * static_cast<std::size_t>(ndof)],
                        prepared.block_real[static_cast<std::size_t>(j)].data(),
                        static_cast<std::size_t>(ndof) * sizeof(double));
            std::memcpy(&prepared.block_s_real_flat[static_cast<std::size_t>(j) * static_cast<std::size_t>(ndof)],
                        prepared.block_s_real[static_cast<std::size_t>(j)].data(),
                        static_cast<std::size_t>(ndof) * sizeof(double));
        }
        prepared.residuals_real_flat.resize(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(nretained));
        for (int a = 0; a < nretained; ++a)
        {
            std::memcpy(&prepared.residuals_real_flat[static_cast<std::size_t>(a) * static_cast<std::size_t>(ndof)],
                        prepared.residuals_real[static_cast<std::size_t>(a)].data(),
                        static_cast<std::size_t>(ndof) * sizeof(double));
        }
    }
    // Populate FP32 flat copies for optional mixed-precision inner projections
    prepared.block_flat_f.resize(prepared.block_flat.size());
    for (std::size_t i = 0; i < prepared.block_flat.size(); ++i)
        prepared.block_flat_f[i] = std::complex<float>(static_cast<float>(prepared.block_flat[i].real()), static_cast<float>(prepared.block_flat[i].imag()));
    prepared.block_s_flat_f.resize(prepared.block_s_flat.size());
    for (std::size_t i = 0; i < prepared.block_s_flat.size(); ++i)
        prepared.block_s_flat_f[i] = std::complex<float>(static_cast<float>(prepared.block_s_flat[i].real()), static_cast<float>(prepared.block_s_flat[i].imag()));
    prepared.residuals_flat_f.resize(prepared.residuals_flat.size());
    for (std::size_t i = 0; i < prepared.residuals_flat.size(); ++i)
        prepared.residuals_flat_f[i] = std::complex<float>(static_cast<float>(prepared.residuals_flat[i].real()), static_cast<float>(prepared.residuals_flat[i].imag()));
    if (prepared.real_block)
    {
        prepared.block_real_flat_f.resize(prepared.block_real_flat.size());
        for (std::size_t i = 0; i < prepared.block_real_flat.size(); ++i)
            prepared.block_real_flat_f[i] = static_cast<float>(prepared.block_real_flat[i]);
        prepared.block_s_real_flat_f.resize(prepared.block_s_real_flat.size());
        for (std::size_t i = 0; i < prepared.block_s_real_flat.size(); ++i)
            prepared.block_s_real_flat_f[i] = static_cast<float>(prepared.block_s_real_flat[i]);
        prepared.residuals_real_flat_f.resize(prepared.residuals_real_flat.size());
        for (std::size_t i = 0; i < prepared.residuals_real_flat.size(); ++i)
            prepared.residuals_real_flat_f[i] = static_cast<float>(prepared.residuals_real_flat[i]);
    }
    prepared.fdm = build_fdm_data(hamiltonian, k);
    return prepared;
}

SternheimerFESolveResult solve_sternheimer_fe_delta_prepared(const SternheimerFEHamiltonian& hamiltonian,
                                                            const double k[3],
                                                            const SternheimerFEDeltaPrepared& prepared,
                                                            double omega,
                                                            const std::vector<Complex>& source,
                                                            const SternheimerFESolveOptions& options,
                                                            const std::vector<Complex>* v_override,
                                                            const std::vector<Complex>* initial_guess,
                                                            const double* epsilon_occupied_override)
{
    const SternheimerFESystem& system = hamiltonian.system();
    const int ndof = system.ndof;
    const auto& block = prepared.block;
    const int nblock = static_cast<int>(block.size());
    const int nretained = static_cast<int>(prepared.residuals.size());
    const double epsilon_occupied
        = (epsilon_occupied_override != nullptr) ? *epsilon_occupied_override : prepared.epsilon_occupied;

    std::vector<Complex> inv_lambda(static_cast<std::size_t>(nretained));
    for (int a = 0; a < nretained; ++a)
    {
        const Complex lambda(epsilon_occupied - prepared.retained_energies[static_cast<std::size_t>(a)], -omega);
        inv_lambda[static_cast<std::size_t>(a)] = 1.0 / lambda;
    }
    std::vector<Complex> v(static_cast<std::size_t>(nretained));
    if (v_override != nullptr)
    {
        if (static_cast<int>(v_override->size()) != nretained)
        {
            throw std::invalid_argument("FE Delta solve: v_override size does not match retained block.");
        }
        v = *v_override;
    }
    else
    {
        for (int a = 0; a < nretained; ++a)
        {
            v[static_cast<std::size_t>(a)] = dot(block[static_cast<std::size_t>(prepared.occupied_count + a)], source);
        }
    }

    const Complex shift_s = -Complex(epsilon_occupied, -omega);
    const double k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
    const Complex eff_s = shift_s + Complex(0.5 * k2, 0.0);
    const bool is_gamma = (k[0] == 0.0 && k[1] == 0.0 && k[2] == 0.0);
    const bool use_real_proj = prepared.real_block;

    std::vector<Complex> px_work(static_cast<std::size_t>(ndof));
    std::vector<Complex> shifted_work(static_cast<std::size_t>(ndof));
#ifdef __MKL
    const bool use_flat_c = (static_cast<int>(prepared.block_flat.size()) == ndof * nblock);
    const bool use_flat_r = use_real_proj && (static_cast<int>(prepared.block_real_flat.size()) == ndof * nblock);
    std::vector<Complex> blas_coeff_c(static_cast<std::size_t>(std::max(nblock, nretained)));
    std::vector<double> blas_ri_buf(static_cast<std::size_t>(2 * ndof));
    std::vector<double> blas_coeff_r(static_cast<std::size_t>(2 * std::max(nblock, nretained)));
#endif
    auto apply = [&](const std::vector<Complex>& x, std::vector<Complex>& y) {
#ifdef __MKL
        if (use_flat_r)
        {
            apply_projector_flat_r(ndof, nblock, prepared.block_real_flat.data(), prepared.block_s_real_flat.data(),
                                   x, px_work, blas_ri_buf, blas_coeff_r);
            hamiltonian.apply_shifted(k, shift_s, px_work, shifted_work);
            if (nretained > 0)
            {
                double* xr = blas_ri_buf.data();
                double* xi = xr + ndof;
                const Complex* pxp = px_work.data();
                for (int i = 0; i < ndof; ++i) { xr[i] = pxp[i].real(); xi[i] = pxp[i].imag(); }
                cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, nretained, 2, ndof,
                            1.0, prepared.residuals_real_flat.data(), ndof,
                            blas_ri_buf.data(), ndof, 0.0, blas_coeff_r.data(), nretained);
                double* cr = blas_coeff_r.data();
                double* ci = cr + nretained;
                for (int a = 0; a < nretained; ++a)
                {
                    const Complex s = inv_lambda[static_cast<std::size_t>(a)] * Complex(cr[a], ci[a]);
                    cr[a] = s.real();
                    ci[a] = s.imag();
                }
                cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, ndof, 2, nretained,
                            1.0, prepared.residuals_real_flat.data(), ndof,
                            blas_coeff_r.data(), nretained, 0.0, blas_ri_buf.data(), ndof);
                Complex* sp = shifted_work.data();
                for (int i = 0; i < ndof; ++i) { sp[i] += Complex(xr[i], xi[i]); }
            }
            apply_projector_adjoint_flat_r(ndof, nblock, prepared.block_real_flat.data(), prepared.block_s_real_flat.data(),
                                           shifted_work, y, blas_ri_buf, blas_coeff_r);
            return;
        }
        if (use_flat_c)
        {
            apply_projector_flat_c(ndof, nblock, prepared.block_flat.data(), prepared.block_s_flat.data(),
                                   x, px_work, blas_coeff_c);
            hamiltonian.apply_shifted(k, shift_s, px_work, shifted_work);
            if (nretained > 0)
            {
                const Complex one(1.0, 0.0), zero(0.0, 0.0);
                cblas_zgemv(CblasColMajor, CblasConjTrans, ndof, nretained,
                            &one, prepared.residuals_flat.data(), ndof, px_work.data(), 1,
                            &zero, blas_coeff_c.data(), 1);
                for (int a = 0; a < nretained; ++a)
                {
                    blas_coeff_c[static_cast<std::size_t>(a)] *= inv_lambda[static_cast<std::size_t>(a)];
                }
                cblas_zgemv(CblasColMajor, CblasNoTrans, ndof, nretained,
                            &one, prepared.residuals_flat.data(), ndof, blas_coeff_c.data(), 1,
                            &one, shifted_work.data(), 1);
            }
            apply_projector_adjoint_flat_c(ndof, nblock, prepared.block_flat.data(), prepared.block_s_flat.data(),
                                           shifted_work, y, blas_coeff_c);
            return;
        }
#endif
        if (use_real_proj)
        {
            apply_projector_real(prepared.block_real, prepared.block_s_real, x, px_work);
            hamiltonian.apply_shifted(k, shift_s, px_work, shifted_work);
            Complex* shifted_ptr = shifted_work.data();
            for (int a = 0; a < nretained; ++a)
            {
                const auto& r_a = prepared.residuals_real[static_cast<std::size_t>(a)];
                const Complex scale = inv_lambda[static_cast<std::size_t>(a)] * dot_real(r_a, px_work);
                const double* r_ptr = r_a.data();
                for (int i = 0; i < ndof; ++i) { shifted_ptr[i] += scale * r_ptr[i]; }
            }
            apply_projector_adjoint_real(prepared.block_real, prepared.block_s_real, shifted_work, y);
        }
        else
        {
            apply_projector(block, &prepared.block_s, system, x, px_work);
            hamiltonian.apply_shifted(k, shift_s, px_work, shifted_work);
            Complex* shifted_ptr = shifted_work.data();
            for (int a = 0; a < nretained; ++a)
            {
                const auto& r_a = prepared.residuals[static_cast<std::size_t>(a)];
                const Complex scale = inv_lambda[static_cast<std::size_t>(a)] * dot(r_a, px_work);
                const Complex* r_ptr = r_a.data();
                for (int i = 0; i < ndof; ++i) { shifted_ptr[i] += scale * r_ptr[i]; }
            }
            apply_projector_adjoint(block, prepared.block_s, shifted_work, y);
        }
    };

    const char* precond_env = std::getenv("ABACUS_STERNHEIMER_FE_PRECOND");
    const bool force_jacobi = (precond_env != nullptr && std::strcmp(precond_env, "jacobi") == 0);
    const bool enable_pmg = (precond_env != nullptr && std::strcmp(precond_env, "pmg") == 0);
    const bool use_fdm = options.jacobi_preconditioner && !force_jacobi && !enable_pmg && prepared.fdm.ready;
    const bool use_jacobi = options.jacobi_preconditioner && !use_fdm;
    std::vector<Complex> inv_diagonal;
    if (use_jacobi)
    {
        inv_diagonal.assign(static_cast<std::size_t>(ndof), Complex(1.0, 0.0));
        const auto& s_diag = hamiltonian.overlap_diag();
        const auto& a_diag = hamiltonian.kinetic_diag();
        const auto& v_diag = hamiltonian.local_diag();
        for (int i = 0; i < ndof; ++i)
        {
            const double s_ii = s_diag[static_cast<std::size_t>(i)];
            const double a_ii = a_diag[static_cast<std::size_t>(i)];
            const double v_ii = hamiltonian.has_local_potential() ? v_diag[static_cast<std::size_t>(i)] : 0.0;
            Complex d = 0.5 * (a_ii + k2 * s_ii) + v_ii - Complex(epsilon_occupied, -omega) * s_ii;
            const double dof_scale = std::max(
                0.5 * std::abs(a_ii) + (0.5 * k2 + std::abs(epsilon_occupied) + std::abs(omega)) * std::abs(s_ii),
                1e-30);
            const double floor = 1.0e-2 * dof_scale;
            if (std::abs(d) < floor) { d = Complex(floor, 0.0); }
            inv_diagonal[static_cast<std::size_t>(i)] = Complex(1.0, 0.0) / d;
        }
    }
    const bool use_pmg = use_jacobi && enable_pmg && hamiltonian.has_coarse_p1();
    const Complex coarse_shift(std::max(-epsilon_occupied, 0.1) + 0.5 * k2, omega);
    const double fdm_shift_re = std::max(prepared.fdm.mean_vloc - epsilon_occupied, 0.05);
    std::vector<Complex> fdm_buf1, fdm_buf2;
    auto precond = [&](const std::vector<Complex>& in, std::vector<Complex>& out) {
        if (use_fdm)
        {
            apply_fdm(prepared.fdm, fdm_shift_re, omega, in, out, fdm_buf1, fdm_buf2);
            return;
        }
        out.resize(in.size());
        if (!use_jacobi) { out = in; return; }
        const Complex* in_ptr = in.data();
        const Complex* inv_ptr = inv_diagonal.data();
        Complex* out_ptr = out.data();
        const std::size_t n_in = in.size();
        for (std::size_t i = 0; i < n_in; ++i) { out_ptr[i] = in_ptr[i] * inv_ptr[i]; }
        if (use_pmg)
        {
            hamiltonian.add_coarse_p1_correction(coarse_shift, in, out, 40, 1e-5);
        }
    };

    std::vector<Complex> adjusted = source;
    std::vector<Complex> rhs;
#ifdef __MKL
    if (use_flat_c && nretained > 0)
    {
        for (int a = 0; a < nretained; ++a)
        {
            blas_coeff_c[static_cast<std::size_t>(a)] = inv_lambda[static_cast<std::size_t>(a)] * v[static_cast<std::size_t>(a)];
        }
        const Complex one(1.0, 0.0);
        cblas_zgemv(CblasColMajor, CblasNoTrans, ndof, nretained,
                    &one, prepared.residuals_flat.data(), ndof, blas_coeff_c.data(), 1,
                    &one, adjusted.data(), 1);
    }
    else
#endif
    {
        for (int a = 0; a < nretained; ++a)
        {
            const Complex scale = inv_lambda[static_cast<std::size_t>(a)] * v[static_cast<std::size_t>(a)];
            for (int i = 0; i < ndof; ++i)
            {
                adjusted[static_cast<std::size_t>(i)]
                    += scale * prepared.residuals[static_cast<std::size_t>(a)][static_cast<std::size_t>(i)];
            }
        }
    }
#ifdef __MKL
    if (use_flat_r)
    {
        apply_projector_adjoint_flat_r(ndof, nblock, prepared.block_real_flat.data(), prepared.block_s_real_flat.data(),
                                       adjusted, rhs, blas_ri_buf, blas_coeff_r);
    }
    else if (use_flat_c)
    {
        apply_projector_adjoint_flat_c(ndof, nblock, prepared.block_flat.data(), prepared.block_s_flat.data(),
                                       adjusted, rhs, blas_coeff_c);
    }
    else
#endif
    {
        apply_projector_adjoint(block, prepared.block_s, adjusted, rhs);
    }

    SternheimerFESolveResult result;
    const double adjusted_norm = norm(adjusted);
    if (adjusted_norm == 0.0 || norm(rhs) <= 1.0e-13 * adjusted_norm)
    {
        result.solution.assign(static_cast<std::size_t>(ndof), Complex(0.0, 0.0));
        result.converged = true;
        result.iterations = 0;
        result.relative_residual = 0.0;
    }
    else
    {
        const char* solver_env = std::getenv("ABACUS_STERNHEIMER_FE_SOLVER");
        const bool force_gmres = (solver_env != nullptr && std::strcmp(solver_env, "gmres") == 0);
        const bool try_cocg = is_gamma && prepared.real_block && !force_gmres;
        if (try_cocg)
        {
            result.converged = cocg(apply, precond, rhs, result.solution, options.tolerance,
                                    options.max_iterations, &result.iterations,
                                    &result.relative_residual, initial_guess);
        }
        if (!try_cocg || !result.converged)
        {
            result.converged = gmres(apply, precond, rhs, result.solution, options.tolerance,
                                     options.max_iterations, options.krylov_dimension, &result.iterations,
                                     &result.relative_residual, initial_guess);
        }
    }

    std::vector<Complex> px;
#ifdef __MKL
    if (use_flat_r)
    {
        apply_projector_flat_r(ndof, nblock, prepared.block_real_flat.data(), prepared.block_s_real_flat.data(),
                               result.solution, px, blas_ri_buf, blas_coeff_r);
    }
    else if (use_flat_c)
    {
        apply_projector_flat_c(ndof, nblock, prepared.block_flat.data(), prepared.block_s_flat.data(),
                               result.solution, px, blas_coeff_c);
    }
    else
#endif
    {
        apply_projector(block, &prepared.block_s, system, result.solution, px);
    }
    std::vector<Complex> response = px;
    result.external = px;
    result.coefficients.resize(static_cast<std::size_t>(nretained));
#ifdef __MKL
    if (use_flat_c && nretained > 0)
    {
        const Complex one(1.0, 0.0), zero(0.0, 0.0);
        cblas_zgemv(CblasColMajor, CblasConjTrans, ndof, nretained,
                    &one, prepared.residuals_flat.data(), ndof, result.solution.data(), 1,
                    &zero, blas_coeff_c.data(), 1);
        for (int a = 0; a < nretained; ++a)
        {
            result.coefficients[static_cast<std::size_t>(a)]
                = inv_lambda[static_cast<std::size_t>(a)]
                  * (-v[static_cast<std::size_t>(a)] + blas_coeff_c[static_cast<std::size_t>(a)]);
        }
        const Complex* ret_flat
            = prepared.block_flat.data()
              + static_cast<std::size_t>(prepared.occupied_count) * static_cast<std::size_t>(ndof);
        cblas_zgemv(CblasColMajor, CblasNoTrans, ndof, nretained,
                    &one, ret_flat, ndof, result.coefficients.data(), 1,
                    &one, response.data(), 1);
    }
    else
#endif
    {
        for (int a = 0; a < nretained; ++a)
        {
            const Complex c = inv_lambda[static_cast<std::size_t>(a)]
                              * (-v[static_cast<std::size_t>(a)] + dot(prepared.residuals[static_cast<std::size_t>(a)], result.solution));
            result.coefficients[static_cast<std::size_t>(a)] = c;
            const auto& f = block[static_cast<std::size_t>(prepared.occupied_count + a)];
            for (int i = 0; i < ndof; ++i) { response[static_cast<std::size_t>(i)] += c * f[static_cast<std::size_t>(i)]; }
        }
    }
    result.solution = std::move(response);
    return result;
}

SternheimerFESolveResult solve_sternheimer_fe_delta(const SternheimerFEHamiltonian& hamiltonian,
                                                    const double k[3],
                                                    double epsilon_occupied,
                                                    double omega,
                                                    const std::vector<std::vector<Complex>>& occupied,
                                                    const std::vector<std::vector<Complex>>& retained,
                                                    const std::vector<double>& retained_energies,
                                                    const std::vector<Complex>& source,
                                                    const SternheimerFESolveOptions& options)
{
    const SternheimerFEDeltaPrepared prepared
        = prepare_sternheimer_fe_delta(hamiltonian, k, epsilon_occupied, occupied, retained, retained_energies);
    return solve_sternheimer_fe_delta_prepared(hamiltonian, k, prepared, omega, source, options);
}

std::vector<std::complex<double>> solve_sternheimer_fe_full_projected(
    const SternheimerFEHamiltonian& hamiltonian,
    const double k[3],
    double epsilon_occupied,
    double omega,
    const std::vector<std::vector<std::complex<double>>>& occupied,
    const std::vector<std::complex<double>>& source,
    const SternheimerFESolveOptions& options)
{
    const SternheimerFESolveResult result
        = solve_sternheimer_fe_projected(hamiltonian, k, epsilon_occupied, omega, occupied, source, options);
    return result.solution;
}


namespace {

// Helper: real matrix A (m x k, col-major) * complex matrix X (k x n, col-major) -> complex Y (m x n)
// Y = alpha * op(A) * X + beta * Y  where op(A) is NoTrans (m x k) or Trans (k x m).
#ifdef __MKL
void real_mat_complex_gemm(CBLAS_TRANSPOSE transa, int m, int n, int k,
                           double alpha, const double* a, int lda,
                           const std::complex<double>* x, int ldx,
                           double beta, std::complex<double>* y, int ldy,
                           std::vector<double>& x_ri, std::vector<double>& y_ri)
{
    const std::size_t kx = static_cast<std::size_t>(k);
    const std::size_t mx = static_cast<std::size_t>(m);
    const std::size_t nx = static_cast<std::size_t>(n);
    x_ri.resize(kx * nx * 2);
    y_ri.resize(mx * nx * 2);
    double* xr = x_ri.data();
    double* xi = xr + kx * nx;
    for (int j = 0; j < n; ++j)
    {
        const std::complex<double>* xcol = x + static_cast<std::size_t>(j) * static_cast<std::size_t>(ldx);
        double* cr = xr + static_cast<std::size_t>(j) * kx;
        double* ci = xi + static_cast<std::size_t>(j) * kx;
        for (int i = 0; i < k; ++i)
        {
            cr[i] = xcol[i].real();
            ci[i] = xcol[i].imag();
        }
    }
    if (beta != 0.0)
    {
        double* yr = y_ri.data();
        double* yi = yr + mx * nx;
        for (int j = 0; j < n; ++j)
        {
            const std::complex<double>* ycol = y + static_cast<std::size_t>(j) * static_cast<std::size_t>(ldy);
            double* cr = yr + static_cast<std::size_t>(j) * mx;
            double* ci = yi + static_cast<std::size_t>(j) * mx;
            for (int i = 0; i < m; ++i)
            {
                cr[i] = ycol[i].real();
                ci[i] = ycol[i].imag();
            }
        }
    }
    cblas_dgemm(CblasColMajor, transa, CblasNoTrans, m, 2 * n, k,
                alpha, a, lda, x_ri.data(), k, beta, y_ri.data(), m);
    const double* yr = y_ri.data();
    const double* yi = yr + mx * nx;
    for (int j = 0; j < n; ++j)
    {
        std::complex<double>* ycol = y + static_cast<std::size_t>(j) * static_cast<std::size_t>(ldy);
        const double* cr = yr + static_cast<std::size_t>(j) * mx;
        const double* ci = yi + static_cast<std::size_t>(j) * mx;
        for (int i = 0; i < m; ++i)
        {
            ycol[i] = std::complex<double>(cr[i], ci[i]);
        }
    }
}
#endif

} // anonymous namespace

SternheimerFEBatchSolveResult solve_sternheimer_fe_delta_prepared_batch(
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
    SternheimerFEBatchWorkspace* workspace)
{
    SternheimerFEBatchSolveResult result;
    const int ndof = hamiltonian.system().ndof;
    const int nblock = static_cast<int>(prepared.block.size());
    const int nretained = static_cast<int>(prepared.retained_energies.size());
    result.solution_flat.assign(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(nbatch), Complex(0.0, 0.0));
    result.external_flat.assign(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(nbatch), Complex(0.0, 0.0));
    result.coefficients_flat.assign(static_cast<std::size_t>(nretained) * static_cast<std::size_t>(nbatch), Complex(0.0, 0.0));
    if (nbatch <= 0 || ndof <= 0) { return result; }

#ifdef __DELTA_ST_HIP
    if (solve_sternheimer_fe_delta_prepared_batch_hip(
            hamiltonian, k, prepared, omega, nbatch, sources_flat, options,
            v_override_flat, initial_guess_flat, epsilon_occupied_override, workspace, result))
    {
        return result;
    }
#endif

#ifndef __MKL
    // Fallback to single-RHS loop when MKL is unavailable.
    for (int j = 0; j < nbatch; ++j)
    {
        std::vector<Complex> src(sources_flat + static_cast<std::size_t>(j) * ndof,
                                 sources_flat + static_cast<std::size_t>(j + 1) * ndof);
        std::vector<Complex> v_ov;
        if (v_override_flat != nullptr && nretained > 0)
        {
            v_ov.assign(v_override_flat + static_cast<std::size_t>(j) * nretained,
                        v_override_flat + static_cast<std::size_t>(j + 1) * nretained);
        }
        std::vector<Complex> ig;
        if (initial_guess_flat != nullptr)
        {
            ig.assign(initial_guess_flat + static_cast<std::size_t>(j) * ndof,
                      initial_guess_flat + static_cast<std::size_t>(j + 1) * ndof);
        }
        auto s = solve_sternheimer_fe_delta_prepared(
            hamiltonian, k, prepared, omega, src, options,
            v_override_flat ? &v_ov : nullptr,
            initial_guess_flat ? &ig : nullptr,
            epsilon_occupied_override);
        std::memcpy(&result.solution_flat[static_cast<std::size_t>(j) * ndof], s.solution.data(), ndof * sizeof(Complex));
        std::memcpy(&result.external_flat[static_cast<std::size_t>(j) * ndof], s.external.data(), ndof * sizeof(Complex));
        if (nretained > 0)
        {
            std::memcpy(&result.coefficients_flat[static_cast<std::size_t>(j) * nretained], s.coefficients.data(), nretained * sizeof(Complex));
        }
        result.all_converged = result.all_converged && s.converged;
        result.max_iterations = std::max(result.max_iterations, s.iterations);
        result.max_relative_residual = std::max(result.max_relative_residual, s.relative_residual);
    }
    return result;
#else
    int omp_threads = 1;
#ifdef _OPENMP
#endif

    const double epsilon_occupied = (epsilon_occupied_override != nullptr) ? *epsilon_occupied_override : prepared.epsilon_occupied;
    const double k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
    const bool is_gamma = (k2 < 1e-24);
    const bool use_flat_r = is_gamma && prepared.real_block && !prepared.block_real_flat.empty();
    const bool use_flat_c = !prepared.block_flat.empty();
    const Complex shift_s = -Complex(epsilon_occupied, -omega);
    const Complex one(1.0, 0.0), zero(0.0, 0.0), minus_one(-1.0, 0.0);

    std::vector<Complex> inv_lambda(static_cast<std::size_t>(nretained));
    for (int a = 0; a < nretained; ++a)
    {
        inv_lambda[static_cast<std::size_t>(a)]
            = Complex(1.0, 0.0) / Complex(epsilon_occupied - prepared.retained_energies[static_cast<std::size_t>(a)], -omega);
    }

    SternheimerFEBatchWorkspace local_ws;
    SternheimerFEBatchWorkspace& ws = (workspace != nullptr) ? *workspace : local_ws;
    const bool do_prof = (std::getenv("ABACUS_STERNHEIMER_FE_PROFILE") != nullptr);
    auto now_s = []() { return std::chrono::steady_clock::now(); };
    auto dt_s = [](const std::chrono::steady_clock::time_point& t0) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    const auto t_setup0 = do_prof ? now_s() : std::chrono::steady_clock::time_point{};

    auto& x_ri = ws.x_ri;
    auto& y_ri = ws.y_ri;
    auto& coeff_buf = ws.coeff_buf;
    coeff_buf.resize(static_cast<std::size_t>(std::max(nblock, nretained)) * static_cast<std::size_t>(nbatch));

    auto proj_batch = [&](const Complex* x_in, Complex* y_out, int ncols) {
        if (ncols <= 0) { return; }
        std::memcpy(y_out, x_in, static_cast<std::size_t>(ndof) * static_cast<std::size_t>(ncols) * sizeof(Complex));
        if (nblock == 0) { return; }
        if (use_flat_r)
        {
            real_mat_complex_gemm(CblasTrans, nblock, ncols, ndof, 1.0,
                                  prepared.block_s_real_flat.data(), ndof,
                                  x_in, ndof, 0.0, coeff_buf.data(), nblock, x_ri, y_ri);
            real_mat_complex_gemm(CblasNoTrans, ndof, ncols, nblock, -1.0,
                                  prepared.block_real_flat.data(), ndof,
                                  coeff_buf.data(), nblock, 1.0, y_out, ndof, x_ri, y_ri);
        }
        else
        {
            cblas_zgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, nblock, ncols, ndof,
                        &one, prepared.block_s_flat.data(), ndof, x_in, ndof, &zero, coeff_buf.data(), nblock);
            cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, ndof, ncols, nblock,
                        &minus_one, prepared.block_flat.data(), ndof, coeff_buf.data(), nblock, &one, y_out, ndof);
        }
    };

    auto proj_adj_batch = [&](const Complex* x_in, Complex* y_out, int ncols) {
        if (ncols <= 0) { return; }
        std::memcpy(y_out, x_in, static_cast<std::size_t>(ndof) * static_cast<std::size_t>(ncols) * sizeof(Complex));
        if (nblock == 0) { return; }
        if (use_flat_r)
        {
            real_mat_complex_gemm(CblasTrans, nblock, ncols, ndof, 1.0,
                                  prepared.block_real_flat.data(), ndof,
                                  x_in, ndof, 0.0, coeff_buf.data(), nblock, x_ri, y_ri);
            real_mat_complex_gemm(CblasNoTrans, ndof, ncols, nblock, -1.0,
                                  prepared.block_s_real_flat.data(), ndof,
                                  coeff_buf.data(), nblock, 1.0, y_out, ndof, x_ri, y_ri);
        }
        else
        {
            cblas_zgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, nblock, ncols, ndof,
                        &one, prepared.block_flat.data(), ndof, x_in, ndof, &zero, coeff_buf.data(), nblock);
            cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, ndof, ncols, nblock,
                        &minus_one, prepared.block_s_flat.data(), ndof, coeff_buf.data(), nblock, &one, y_out, ndof);
        }
    };

    auto& px_batch = ws.px_batch; px_batch.resize(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(nbatch));
    auto& sh_batch = ws.sh_batch; sh_batch.resize(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(nbatch));
    auto& x_col = ws.x_col; x_col.resize(static_cast<std::size_t>(ndof));
    auto& y_col = ws.y_col; y_col.resize(static_cast<std::size_t>(ndof));
    auto& fdm_in_col = ws.fdm_in_col; fdm_in_col.resize(static_cast<std::size_t>(ndof));
    auto& fdm_out_col = ws.fdm_out_col; fdm_out_col.resize(static_cast<std::size_t>(ndof));
    auto& fdm_b1 = ws.fdm_b1;
    auto& fdm_b2 = ws.fdm_b2;

    const bool use_fp32_proj = (std::getenv("ABACUS_STERNHEIMER_FE_FP32_PROJ") != nullptr
                                && std::atoi(std::getenv("ABACUS_STERNHEIMER_FE_FP32_PROJ")) != 0);
    auto& x_rf = ws.x_rf;
    auto& y_rf = ws.y_rf;
    auto& c_rf = ws.c_rf;
    auto& x_cf = ws.x_cf;
    auto& y_cf = ws.y_cf;
    auto& c_cf = ws.c_cf;
    const std::complex<float> one_cf(1.0f, 0.0f), zero_cf(0.0f, 0.0f), minus_one_cf(-1.0f, 0.0f);

    const int inner_thr = [&]() {
        if (const char* it_env = std::getenv("ABACUS_STERNHEIMER_FE_INNER_THREADS"))
        {
            const int v = std::atoi(it_env);
            if (v > 0) { return v; }
        }
        if (const char* ot_env = std::getenv("ABACUS_STERNHEIMER_FE_OUTER_THREADS"))
        {
            const int ot = std::atoi(ot_env);
            if (ot > 0)
            {
                int tot = 1;
#ifdef _OPENMP
                tot = std::max(1, omp_get_max_threads());
#endif
                return std::max(1, tot / ot);
            }
        }
        return 1;
    }();

    auto fp32_proj_delta = [&](const float* a1_r, const float* a2_r,
                               const std::complex<float>* a1_c, const std::complex<float>* a2_c,
                               int m_dim, const Complex* x_in, Complex* y_out, int ncols,
                               bool copy_x_to_y, float sign_f, const std::vector<Complex>* scale_vec) {
        const std::size_t ntot = static_cast<std::size_t>(ndof) * static_cast<std::size_t>(ncols);
        if (copy_x_to_y)
        {
            std::memcpy(y_out, x_in, ntot * sizeof(Complex));
        }
        if (m_dim <= 0) { return; }
        if (use_flat_r && a1_r != nullptr && a2_r != nullptr)
        {
            const int n2 = 2 * ncols;
            x_rf.resize(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(n2));
            y_rf.resize(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(n2));
            c_rf.resize(static_cast<std::size_t>(m_dim) * static_cast<std::size_t>(n2));
            for (int j = 0; j < ncols; ++j)
            {
                const Complex* xc = x_in + static_cast<std::size_t>(j) * ndof;
                float* xr = x_rf.data() + static_cast<std::size_t>(j) * ndof;
                float* xi = x_rf.data() + static_cast<std::size_t>(j + ncols) * ndof;
                for (int i = 0; i < ndof; ++i)
                {
                    xr[i] = static_cast<float>(xc[i].real());
                    xi[i] = static_cast<float>(xc[i].imag());
                }
            }
            cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans, m_dim, n2, ndof,
                        1.0f, a1_r, ndof, x_rf.data(), ndof, 0.0f, c_rf.data(), m_dim);
            if (scale_vec != nullptr)
            {
                for (int j = 0; j < ncols; ++j)
                {
                    float* cr = c_rf.data() + static_cast<std::size_t>(j) * m_dim;
                    float* ci = c_rf.data() + static_cast<std::size_t>(j + ncols) * m_dim;
                    for (int a = 0; a < m_dim; ++a)
                    {
                        const Complex sc = (*scale_vec)[static_cast<std::size_t>(a)];
                        const double sr = sc.real(), si = sc.imag();
                        const double vr = cr[a], vi = ci[a];
                        cr[a] = static_cast<float>(sr * vr - si * vi);
                        ci[a] = static_cast<float>(sr * vi + si * vr);
                    }
                }
            }
            cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, ndof, n2, m_dim,
                        sign_f, a2_r, ndof, c_rf.data(), m_dim, 0.0f, y_rf.data(), ndof);
            for (int j = 0; j < ncols; ++j)
            {
                Complex* yc = y_out + static_cast<std::size_t>(j) * ndof;
                const float* yr = y_rf.data() + static_cast<std::size_t>(j) * ndof;
                const float* yi = y_rf.data() + static_cast<std::size_t>(j + ncols) * ndof;
                for (int i = 0; i < ndof; ++i)
                {
                    yc[i] += Complex(static_cast<double>(yr[i]), static_cast<double>(yi[i]));
                }
            }
        }
        else if (a1_c != nullptr && a2_c != nullptr)
        {
            x_cf.resize(ntot);
            y_cf.resize(ntot);
            c_cf.resize(static_cast<std::size_t>(m_dim) * static_cast<std::size_t>(ncols));
#pragma omp parallel for schedule(static) num_threads(inner_thr) if(inner_thr > 1 && ntot > 65536)
            for (std::size_t i = 0; i < ntot; ++i)
            {
                x_cf[i] = std::complex<float>(static_cast<float>(x_in[i].real()), static_cast<float>(x_in[i].imag()));
            }
            cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, m_dim, ncols, ndof,
                        &one_cf, a1_c, ndof, x_cf.data(), ndof, &zero_cf, c_cf.data(), m_dim);
            if (scale_vec != nullptr)
            {
                for (int j = 0; j < ncols; ++j)
                {
                    std::complex<float>* col = c_cf.data() + static_cast<std::size_t>(j) * m_dim;
                    for (int a = 0; a < m_dim; ++a)
                    {
                        const Complex sc = (*scale_vec)[static_cast<std::size_t>(a)];
                        col[a] *= std::complex<float>(static_cast<float>(sc.real()), static_cast<float>(sc.imag()));
                    }
                }
            }
            const std::complex<float> alpha_cf(sign_f, 0.0f);
            cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, ndof, ncols, m_dim,
                        &alpha_cf, a2_c, ndof, c_cf.data(), m_dim, &zero_cf, y_cf.data(), ndof);
#pragma omp parallel for schedule(static) num_threads(inner_thr) if(inner_thr > 1 && ntot > 65536)
            for (std::size_t i = 0; i < ntot; ++i)
            {
                y_out[i] += Complex(static_cast<double>(y_cf[i].real()), static_cast<double>(y_cf[i].imag()));
            }
        }
    };

    auto apply_batch = [&](const Complex* x_in, Complex* y_out, int ncols) {
        if (ncols <= 0) { return; }
        ws.n_apply_cols += ncols; const auto t_p0 = do_prof ? now_s() : std::chrono::steady_clock::time_point{};
        if (use_fp32_proj && nblock > 0)
        {
            fp32_proj_delta(use_flat_r ? prepared.block_s_real_flat_f.data() : nullptr,
                            use_flat_r ? prepared.block_real_flat_f.data() : nullptr,
                            prepared.block_s_flat_f.data(), prepared.block_flat_f.data(),
                            nblock, x_in, px_batch.data(), ncols, true, -1.0f, nullptr);
        }
        else
        {
            proj_batch(x_in, px_batch.data(), ncols);
        }
        if (do_prof) { ws.t_proj += dt_s(t_p0); }
        const auto t_h0 = do_prof ? now_s() : std::chrono::steady_clock::time_point{};
        if (inner_thr > 1 && ncols > 1)
        {
            const int nthr = std::min(inner_thr, ncols);
#pragma omp parallel num_threads(nthr)
            {
                std::vector<Complex> xc(static_cast<std::size_t>(ndof));
                std::vector<Complex> yc(static_cast<std::size_t>(ndof));
#pragma omp for schedule(static)
                for (int j = 0; j < ncols; ++j)
                {
                    std::memcpy(xc.data(), px_batch.data() + static_cast<std::size_t>(j) * ndof, ndof * sizeof(Complex));
                    hamiltonian.apply_shifted(k, shift_s, xc, yc);
                    std::memcpy(sh_batch.data() + static_cast<std::size_t>(j) * ndof, yc.data(), ndof * sizeof(Complex));
                }
            }
        }
        else
        {
            for (int j = 0; j < ncols; ++j)
            {
                std::memcpy(x_col.data(), px_batch.data() + static_cast<std::size_t>(j) * ndof, ndof * sizeof(Complex));
                hamiltonian.apply_shifted(k, shift_s, x_col, y_col);
                std::memcpy(sh_batch.data() + static_cast<std::size_t>(j) * ndof, y_col.data(), ndof * sizeof(Complex));
            }
        }
        if (do_prof) { ws.t_ham += dt_s(t_h0); }
        const auto t_r0 = do_prof ? now_s() : std::chrono::steady_clock::time_point{};
        if (nretained > 0)
        {
            if (use_fp32_proj)
            {
                fp32_proj_delta(use_flat_r && !prepared.residuals_real_flat_f.empty() ? prepared.residuals_real_flat_f.data() : nullptr,
                                use_flat_r && !prepared.residuals_real_flat_f.empty() ? prepared.residuals_real_flat_f.data() : nullptr,
                                prepared.residuals_flat_f.data(), prepared.residuals_flat_f.data(),
                                nretained, px_batch.data(), sh_batch.data(), ncols, false, 1.0f, &inv_lambda);
            }
            else if (use_flat_r && !prepared.residuals_real_flat.empty())
            {
                real_mat_complex_gemm(CblasTrans, nretained, ncols, ndof, 1.0,
                                      prepared.residuals_real_flat.data(), ndof,
                                      px_batch.data(), ndof, 0.0, coeff_buf.data(), nretained, x_ri, y_ri);
                for (int j = 0; j < ncols; ++j)
                {
                    Complex* col = coeff_buf.data() + static_cast<std::size_t>(j) * nretained;
                    for (int a = 0; a < nretained; ++a) { col[a] *= inv_lambda[static_cast<std::size_t>(a)]; }
                }
                real_mat_complex_gemm(CblasNoTrans, ndof, ncols, nretained, 1.0,
                                      prepared.residuals_real_flat.data(), ndof,
                                      coeff_buf.data(), nretained, 1.0, sh_batch.data(), ndof, x_ri, y_ri);
            }
            else if (use_flat_c)
            {
                cblas_zgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, nretained, ncols, ndof,
                            &one, prepared.residuals_flat.data(), ndof, px_batch.data(), ndof, &zero, coeff_buf.data(), nretained);
                for (int j = 0; j < ncols; ++j)
                {
                    Complex* col = coeff_buf.data() + static_cast<std::size_t>(j) * nretained;
                    for (int a = 0; a < nretained; ++a) { col[a] *= inv_lambda[static_cast<std::size_t>(a)]; }
                }
                cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, ndof, ncols, nretained,
                            &one, prepared.residuals_flat.data(), ndof, coeff_buf.data(), nretained, &one, sh_batch.data(), ndof);
            }
        }
        if (do_prof) { ws.t_res += dt_s(t_r0); }
        const auto t_pa0 = do_prof ? now_s() : std::chrono::steady_clock::time_point{};
        if (use_fp32_proj && nblock > 0)
        {
            fp32_proj_delta(use_flat_r ? prepared.block_real_flat_f.data() : nullptr,
                            use_flat_r ? prepared.block_s_real_flat_f.data() : nullptr,
                            prepared.block_flat_f.data(), prepared.block_s_flat_f.data(),
                            nblock, sh_batch.data(), y_out, ncols, true, -1.0f, nullptr);
        }
        else
        {
            proj_adj_batch(sh_batch.data(), y_out, ncols);
        }
        if (do_prof) { ws.t_proj += dt_s(t_pa0); }
    };

    const char* precond_env = std::getenv("ABACUS_STERNHEIMER_FE_PRECOND");
    const bool force_jacobi = (precond_env != nullptr && std::strcmp(precond_env, "jacobi") == 0);
    const bool enable_pmg = (precond_env != nullptr && std::strcmp(precond_env, "pmg") == 0);
    const bool use_fdm = options.jacobi_preconditioner && !force_jacobi && !enable_pmg && prepared.fdm.ready;
    const double fdm_shift_re = std::max(prepared.fdm.mean_vloc - epsilon_occupied, 0.05);

    std::vector<Complex> inv_diagonal;
    const bool use_jacobi = options.jacobi_preconditioner && !use_fdm;
    if (use_jacobi)
    {
        inv_diagonal.assign(static_cast<std::size_t>(ndof), Complex(1.0, 0.0));
        const auto& s_diag = hamiltonian.overlap_diag();
        const auto& a_diag = hamiltonian.kinetic_diag();
        const auto& v_diag = hamiltonian.local_diag();
        for (int i = 0; i < ndof; ++i)
        {
            const double s_ii = s_diag[static_cast<std::size_t>(i)];
            const double a_ii = a_diag[static_cast<std::size_t>(i)];
            const double v_ii = hamiltonian.has_local_potential() ? v_diag[static_cast<std::size_t>(i)] : 0.0;
            Complex d = 0.5 * (a_ii + k2 * s_ii) + v_ii - Complex(epsilon_occupied, -omega) * s_ii;
            const double dof_scale = std::max(
                0.5 * std::abs(a_ii) + (0.5 * k2 + std::abs(epsilon_occupied) + std::abs(omega)) * std::abs(s_ii),
                1e-30);
            const double floor = 1.0e-2 * dof_scale;
            if (std::abs(d) < floor) { d = Complex(floor, 0.0); }
            inv_diagonal[static_cast<std::size_t>(i)] = Complex(1.0, 0.0) / d;
        }
    }

    auto precond_batch = [&](const Complex* x_in, Complex* y_out, int ncols) {
        if (ncols <= 0) { return; }
        ws.n_fdm_cols += ncols; const auto t_f0 = do_prof ? now_s() : std::chrono::steady_clock::time_point{};
        if (use_fdm)
        {
            {

                if (inner_thr > 1 && ncols > 1)
                {
                    const int nthr = std::min(inner_thr, ncols);
#pragma omp parallel num_threads(nthr)
                    {
                        std::vector<Complex> in_c(static_cast<std::size_t>(ndof));
                        std::vector<Complex> out_c(static_cast<std::size_t>(ndof));
                        std::vector<Complex> b1_c(static_cast<std::size_t>(ndof));
                        std::vector<Complex> b2_c(static_cast<std::size_t>(ndof));
#pragma omp for schedule(static)
                        for (int j = 0; j < ncols; ++j)
                        {
                            std::memcpy(in_c.data(), x_in + static_cast<std::size_t>(j) * ndof, ndof * sizeof(Complex));
                            apply_fdm(prepared.fdm, fdm_shift_re, omega, in_c, out_c, b1_c, b2_c);
                            std::memcpy(y_out + static_cast<std::size_t>(j) * ndof, out_c.data(), ndof * sizeof(Complex));
                        }
                    }
                }
                else
                {
                    for (int j = 0; j < ncols; ++j)
                    {
                        std::memcpy(fdm_in_col.data(), x_in + static_cast<std::size_t>(j) * ndof, ndof * sizeof(Complex));
                        apply_fdm(prepared.fdm, fdm_shift_re, omega, fdm_in_col, fdm_out_col, fdm_b1, fdm_b2);
                        std::memcpy(y_out + static_cast<std::size_t>(j) * ndof, fdm_out_col.data(), ndof * sizeof(Complex));
                    }
                }
            }
            if (do_prof) { ws.t_fdm += dt_s(t_f0); }
            return;
        }
        if (!use_jacobi)
        {
            std::memcpy(y_out, x_in, static_cast<std::size_t>(ndof) * static_cast<std::size_t>(ncols) * sizeof(Complex));
            return;
        }
        for (int j = 0; j < ncols; ++j)
        {
            const Complex* xc = x_in + static_cast<std::size_t>(j) * ndof;
            Complex* yc = y_out + static_cast<std::size_t>(j) * ndof;
            for (int i = 0; i < ndof; ++i) { yc[i] = xc[i] * inv_diagonal[static_cast<std::size_t>(i)]; }
        }
    };

    // 1. Compute V_mat (nretained x nbatch)
    auto& v_mat = ws.v_mat; v_mat.assign(static_cast<std::size_t>(nretained) * static_cast<std::size_t>(nbatch), Complex(0.0, 0.0));
    if (nretained > 0)
    {
        if (v_override_flat != nullptr)
        {
            std::memcpy(v_mat.data(), v_override_flat, v_mat.size() * sizeof(Complex));
        }
        else if (use_flat_r)
        {
            const double* ret_r = prepared.block_real_flat.data()
                                  + static_cast<std::size_t>(prepared.occupied_count) * static_cast<std::size_t>(ndof);
            real_mat_complex_gemm(CblasTrans, nretained, nbatch, ndof, 1.0,
                                  ret_r, ndof, sources_flat, ndof, 0.0, v_mat.data(), nretained, x_ri, y_ri);
        }
        else
        {
            const Complex* ret_c = prepared.block_flat.data()
                                   + static_cast<std::size_t>(prepared.occupied_count) * static_cast<std::size_t>(ndof);
            cblas_zgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, nretained, nbatch, ndof,
                        &one, ret_c, ndof, sources_flat, ndof, &zero, v_mat.data(), nretained);
        }
    }

    // 2. adjusted = sources + residuals * (inv_lambda * V_mat), rhs = P^H adjusted
    auto& adjusted = ws.adjusted; adjusted.resize(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(nbatch)); std::memcpy(adjusted.data(), sources_flat, adjusted.size() * sizeof(Complex));
    if (nretained > 0)
    {
        for (int j = 0; j < nbatch; ++j)
        {
            const Complex* vc = v_mat.data() + static_cast<std::size_t>(j) * nretained;
            Complex* sc = coeff_buf.data() + static_cast<std::size_t>(j) * nretained;
            for (int a = 0; a < nretained; ++a) { sc[a] = inv_lambda[static_cast<std::size_t>(a)] * vc[a]; }
        }
        if (use_flat_r && !prepared.residuals_real_flat.empty())
        {
            real_mat_complex_gemm(CblasNoTrans, ndof, nbatch, nretained, 1.0,
                                  prepared.residuals_real_flat.data(), ndof,
                                  coeff_buf.data(), nretained, 1.0, adjusted.data(), ndof, x_ri, y_ri);
        }
        else
        {
            cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, ndof, nbatch, nretained,
                        &one, prepared.residuals_flat.data(), ndof, coeff_buf.data(), nretained, &one, adjusted.data(), ndof);
        }
    }
    auto& rhs = ws.rhs; rhs.resize(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(nbatch));
    proj_adj_batch(adjusted.data(), rhs.data(), nbatch);

    // 3. Initial guess & bnorm
    auto& X = ws.X; X.assign(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(nbatch), Complex(0.0, 0.0));
    if (initial_guess_flat != nullptr)
    {
        std::memcpy(X.data(), initial_guess_flat, X.size() * sizeof(Complex));
    }
    std::vector<double> bnorm(static_cast<std::size_t>(nbatch), 0.0);
    std::vector<int> col_iters(static_cast<std::size_t>(nbatch), 0);
    std::vector<double> col_res(static_cast<std::size_t>(nbatch), 0.0);
    std::vector<std::uint8_t> col_done(static_cast<std::size_t>(nbatch), 0);
    std::vector<std::uint8_t> col_conv(static_cast<std::size_t>(nbatch), 0);
#pragma omp parallel for schedule(static) num_threads(std::min(inner_thr, nbatch)) if(inner_thr > 1 && nbatch > 1)
    for (int j = 0; j < nbatch; ++j)
    {
        const Complex* rc = rhs.data() + static_cast<std::size_t>(j) * ndof;
        double s2 = 0.0;
        for (int i = 0; i < ndof; ++i) { s2 += std::norm(rc[i]); }
        bnorm[static_cast<std::size_t>(j)] = std::sqrt(s2);
        if (bnorm[static_cast<std::size_t>(j)] == 0.0)
        {
            std::memset(X.data() + static_cast<std::size_t>(j) * ndof, 0, ndof * sizeof(Complex));
            col_done[static_cast<std::size_t>(j)] = true;
            col_conv[static_cast<std::size_t>(j)] = true;
        }
    }

    const char* solver_env = std::getenv("ABACUS_STERNHEIMER_FE_SOLVER");
    const bool force_gmres = (solver_env != nullptr && std::strcmp(solver_env, "gmres") == 0);
    const bool force_cocg = (solver_env != nullptr && std::strcmp(solver_env, "cocg") == 0);
    const bool try_cocg = is_gamma && prepared.real_block && (force_cocg || (!force_gmres && !use_fp32_proj));
    double tol = options.tolerance;
    if (const char* tol_env = std::getenv("ABACUS_STERNHEIMER_FE_TOL"))
    {
        const double parsed = std::atof(tol_env);
        if (parsed > 0.0) { tol = parsed; }
    }
    const int max_it = options.max_iterations;

    if (try_cocg)
    {
        // Batched COCG
        auto& R = ws.R; R.resize(rhs.size()); std::memcpy(R.data(), rhs.data(), rhs.size() * sizeof(Complex));
        auto& work1 = ws.work1; work1.resize(rhs.size());
        auto& work2 = ws.work2; work2.resize(rhs.size());
        if (initial_guess_flat != nullptr)
        {
            apply_batch(X.data(), work1.data(), nbatch);
            for (int j = 0; j < nbatch; ++j)
            {
                if (col_done[static_cast<std::size_t>(j)]) { continue; }
                Complex* rcol = R.data() + static_cast<std::size_t>(j) * ndof;
                const Complex* axcol = work1.data() + static_cast<std::size_t>(j) * ndof;
                double r2 = 0.0;
                for (int i = 0; i < ndof; ++i) { rcol[i] -= axcol[i]; r2 += std::norm(rcol[i]); }
                const double rel = std::sqrt(r2) / bnorm[static_cast<std::size_t>(j)];
                col_res[static_cast<std::size_t>(j)] = rel;
                if (rel <= tol) { col_done[static_cast<std::size_t>(j)] = true; col_conv[static_cast<std::size_t>(j)] = true; }
            }
        }
        std::vector<int> active;
        active.reserve(static_cast<std::size_t>(nbatch));
        for (int j = 0; j < nbatch; ++j) { if (!col_done[static_cast<std::size_t>(j)]) { active.push_back(j); } }

        auto& P = ws.P; P.assign(rhs.size(), Complex(0.0, 0.0));
        std::vector<Complex> rho(static_cast<std::size_t>(nbatch), Complex(0.0, 0.0));
        if (!active.empty())
        {
            const int nact = static_cast<int>(active.size());
#pragma omp parallel for schedule(static) num_threads(std::min(inner_thr, nact)) if(inner_thr > 1 && nact > 1)
            for (int a = 0; a < nact; ++a)
            {
                std::memcpy(work1.data() + static_cast<std::size_t>(a) * ndof,
                            R.data() + static_cast<std::size_t>(active[static_cast<std::size_t>(a)]) * ndof,
                            ndof * sizeof(Complex));
            }
            precond_batch(work1.data(), work2.data(), nact);
#pragma omp parallel for schedule(static) num_threads(std::min(inner_thr, nact)) if(inner_thr > 1 && nact > 1)
            for (int a = 0; a < nact; ++a)
            {
                const int col = active[static_cast<std::size_t>(a)];
                const Complex* rcol = R.data() + static_cast<std::size_t>(col) * ndof;
                const Complex* zcol = work2.data() + static_cast<std::size_t>(a) * ndof;
                Complex* pcol = P.data() + static_cast<std::size_t>(col) * ndof;
                Complex r_dot_z(0.0, 0.0);
                for (int i = 0; i < ndof; ++i) { pcol[i] = zcol[i]; r_dot_z += rcol[i] * zcol[i]; }
                rho[static_cast<std::size_t>(col)] = r_dot_z;
            }
        }

        int iter = 0;
        while (!active.empty() && iter < max_it)
        {
            const int nact = static_cast<int>(active.size());
#pragma omp parallel for schedule(static) num_threads(std::min(inner_thr, nact)) if(inner_thr > 1 && nact > 1)
            for (int a = 0; a < nact; ++a)
            {
                std::memcpy(work1.data() + static_cast<std::size_t>(a) * ndof,
                            P.data() + static_cast<std::size_t>(active[static_cast<std::size_t>(a)]) * ndof,
                            ndof * sizeof(Complex));
            }
            apply_batch(work1.data(), work2.data(), nact);
            ++iter;
#pragma omp parallel for schedule(static) num_threads(std::min(inner_thr, nact)) if(inner_thr > 1 && nact > 1)
            for (int a = 0; a < nact; ++a)
            {
                const int col = active[static_cast<std::size_t>(a)];
                const Complex* pcol = work1.data() + static_cast<std::size_t>(a) * ndof;
                const Complex* apcol = work2.data() + static_cast<std::size_t>(a) * ndof;
                Complex denom(0.0, 0.0);
                double p2 = 0.0, ap2 = 0.0;
                for (int i = 0; i < ndof; ++i)
                {
                    denom += pcol[i] * apcol[i];
                    p2 += std::norm(pcol[i]);
                    ap2 += std::norm(apcol[i]);
                }
                if (std::abs(denom) <= 1e-30 * std::sqrt(p2 * ap2))
                {
                    col_done[static_cast<std::size_t>(col)] = true;
                    continue;
                }
                const Complex alpha = rho[static_cast<std::size_t>(col)] / denom;
                Complex* xcol = X.data() + static_cast<std::size_t>(col) * ndof;
                Complex* rcol = R.data() + static_cast<std::size_t>(col) * ndof;
                double r2 = 0.0;
                for (int i = 0; i < ndof; ++i)
                {
                    xcol[i] += alpha * pcol[i];
                    rcol[i] -= alpha * apcol[i];
                    r2 += std::norm(rcol[i]);
                }
                col_iters[static_cast<std::size_t>(col)] = iter;
                const double rel = std::sqrt(r2) / bnorm[static_cast<std::size_t>(col)];
                col_res[static_cast<std::size_t>(col)] = rel;
                if (rel <= tol)
                {
                    col_done[static_cast<std::size_t>(col)] = true;
                    col_conv[static_cast<std::size_t>(col)] = true;
                }
            }
            std::vector<int> next_active;
            next_active.reserve(active.size());
            for (int col : active) { if (!col_done[static_cast<std::size_t>(col)]) { next_active.push_back(col); } }
            active.swap(next_active);
            if (active.empty() || iter >= max_it) { break; }

            const int nact2 = static_cast<int>(active.size());
#pragma omp parallel for schedule(static) num_threads(std::min(inner_thr, nact2)) if(inner_thr > 1 && nact2 > 1)
            for (int a = 0; a < nact2; ++a)
            {
                std::memcpy(work1.data() + static_cast<std::size_t>(a) * ndof,
                            R.data() + static_cast<std::size_t>(active[static_cast<std::size_t>(a)]) * ndof,
                            ndof * sizeof(Complex));
            }
            precond_batch(work1.data(), work2.data(), nact2);
#pragma omp parallel for schedule(static) num_threads(std::min(inner_thr, nact2)) if(inner_thr > 1 && nact2 > 1)
            for (int a = 0; a < nact2; ++a)
            {
                const int col = active[static_cast<std::size_t>(a)];
                const Complex* rcol = work1.data() + static_cast<std::size_t>(a) * ndof;
                const Complex* zcol = work2.data() + static_cast<std::size_t>(a) * ndof;
                Complex rho_new(0.0, 0.0);
                for (int i = 0; i < ndof; ++i) { rho_new += rcol[i] * zcol[i]; }
                if (std::abs(rho[static_cast<std::size_t>(col)]) <= 1e-30)
                {
                    col_done[static_cast<std::size_t>(col)] = true;
                    continue;
                }
                const Complex beta = rho_new / rho[static_cast<std::size_t>(col)];
                rho[static_cast<std::size_t>(col)] = rho_new;
                Complex* pcol = P.data() + static_cast<std::size_t>(col) * ndof;
                for (int i = 0; i < ndof; ++i) { pcol[i] = zcol[i] + beta * pcol[i]; }
            }
            next_active.clear();
            for (int col : active) { if (!col_done[static_cast<std::size_t>(col)]) { next_active.push_back(col); } }
            active.swap(next_active);
        }

        // Verify true residuals in one batch
        apply_batch(X.data(), work1.data(), nbatch);
        std::vector<int> fallback_cols;
        for (int j = 0; j < nbatch; ++j)
        {
            if (bnorm[static_cast<std::size_t>(j)] == 0.0) { continue; }
            const Complex* bcol = rhs.data() + static_cast<std::size_t>(j) * ndof;
            const Complex* axcol = work1.data() + static_cast<std::size_t>(j) * ndof;
            double r2 = 0.0;
            for (int i = 0; i < ndof; ++i) { r2 += std::norm(bcol[i] - axcol[i]); }
            const double rel = std::sqrt(r2) / bnorm[static_cast<std::size_t>(j)];
            col_res[static_cast<std::size_t>(j)] = rel;
            col_conv[static_cast<std::size_t>(j)] = (rel <= tol);
            if (!col_conv[static_cast<std::size_t>(j)]) { fallback_cols.push_back(j); }
        }
        // Rare COCG breakdown fallback to single-RHS solve
        if (!fallback_cols.empty())
        {
            for (int j : fallback_cols)
            {
                std::vector<Complex> src(sources_flat + static_cast<std::size_t>(j) * ndof,
                                         sources_flat + static_cast<std::size_t>(j + 1) * ndof);
                std::vector<Complex> v_ov;
                if (v_override_flat != nullptr && nretained > 0)
                {
                    v_ov.assign(v_override_flat + static_cast<std::size_t>(j) * nretained,
                                v_override_flat + static_cast<std::size_t>(j + 1) * nretained);
                }
                std::vector<Complex> ig(X.data() + static_cast<std::size_t>(j) * ndof,
                                        X.data() + static_cast<std::size_t>(j + 1) * ndof);
                SternheimerFESolveOptions opt2 = options;
                // Call single-RHS GMRES fallback directly via env-free path? Actually solve_sternheimer_fe_delta_prepared falls back to GMRES if COCG fails!
                auto s = solve_sternheimer_fe_delta_prepared(
                    hamiltonian, k, prepared, omega, src, opt2,
                    v_override_flat ? &v_ov : nullptr, &ig, epsilon_occupied_override);
                std::memcpy(X.data() + static_cast<std::size_t>(j) * ndof, s.external.data(), ndof * sizeof(Complex));
                col_iters[static_cast<std::size_t>(j)] = s.iterations;
                col_res[static_cast<std::size_t>(j)] = s.relative_residual;
                col_conv[static_cast<std::size_t>(j)] = s.converged;
            }
        }
    }
    else
    {
        // Batched Right-Preconditioned Restarted GMRES(m)
        const int m = std::max(1, std::min(options.krylov_dimension, ndof));
        auto& R = ws.R; R.resize(rhs.size()); std::memcpy(R.data(), rhs.data(), rhs.size() * sizeof(Complex));
        auto& work1 = ws.work1; work1.resize(rhs.size());
        auto& work2 = ws.work2; work2.resize(rhs.size());
        if (initial_guess_flat != nullptr)
        {
            apply_batch(X.data(), work1.data(), nbatch);
            for (int j = 0; j < nbatch; ++j)
            {
                if (col_done[static_cast<std::size_t>(j)]) { continue; }
                Complex* rcol = R.data() + static_cast<std::size_t>(j) * ndof;
                const Complex* axcol = work1.data() + static_cast<std::size_t>(j) * ndof;
                double r2 = 0.0;
                for (int i = 0; i < ndof; ++i) { rcol[i] -= axcol[i]; r2 += std::norm(rcol[i]); }
                const double rel = std::sqrt(r2) / bnorm[static_cast<std::size_t>(j)];
                col_res[static_cast<std::size_t>(j)] = rel;
                if (rel <= tol) { col_done[static_cast<std::size_t>(j)] = true; col_conv[static_cast<std::size_t>(j)] = true; }
            }
        }
        std::vector<int> active;
        active.reserve(static_cast<std::size_t>(nbatch));
        for (int j = 0; j < nbatch; ++j) { if (!col_done[static_cast<std::size_t>(j)]) { active.push_back(j); } }

        // Arnoldi basis V[0..m] lazily sized per Krylov step to avoid allocating all (m+1)
        // vectors when FDM converges in ~10-15 iterations.
        auto& V = ws.V; if (static_cast<int>(V.size()) < m + 1) { V.resize(static_cast<std::size_t>(m) + 1); }
        const std::size_t v_vec_len = static_cast<std::size_t>(ndof) * static_cast<std::size_t>(nbatch);
        if (V[0].size() < v_vec_len) { V[0].resize(v_vec_len); }
        auto& H = ws.H; H.resize(static_cast<std::size_t>(nbatch)); for (int j = 0; j < nbatch; ++j) { H[static_cast<std::size_t>(j)].resize(static_cast<std::size_t>(m + 1) * static_cast<std::size_t>(m)); }
        auto& G = ws.G; G.resize(static_cast<std::size_t>(nbatch)); for (int j = 0; j < nbatch; ++j) { G[static_cast<std::size_t>(j)].resize(static_cast<std::size_t>(m + 1)); }
        auto& CS0 = ws.CS0; CS0.resize(static_cast<std::size_t>(nbatch)); for (int j = 0; j < nbatch; ++j) { CS0[static_cast<std::size_t>(j)].resize(static_cast<std::size_t>(m)); }
        auto& CS1 = ws.CS1; CS1.resize(static_cast<std::size_t>(nbatch)); for (int j = 0; j < nbatch; ++j) { CS1[static_cast<std::size_t>(j)].resize(static_cast<std::size_t>(m)); }
        std::vector<int> inner_k(static_cast<std::size_t>(nbatch), 0);

        while (!active.empty())
        {
            const int nact = static_cast<int>(active.size());
#pragma omp parallel for schedule(static) num_threads(std::min(inner_thr, nact)) if(inner_thr > 1 && nact > 1)
            for (int a = 0; a < nact; ++a)
            {
                const int col = active[static_cast<std::size_t>(a)];
                const Complex* rcol = R.data() + static_cast<std::size_t>(col) * ndof;
                double r2 = 0.0;
                for (int i = 0; i < ndof; ++i) { r2 += std::norm(rcol[i]); }
                const double beta = std::sqrt(r2);
                const double inv_beta = (beta > 0.0) ? (1.0 / beta) : 0.0;
                Complex* v0 = V[0].data() + static_cast<std::size_t>(col) * ndof;
                for (int i = 0; i < ndof; ++i) { v0[i] = rcol[i] * inv_beta; }
                std::fill(H[static_cast<std::size_t>(col)].begin(), H[static_cast<std::size_t>(col)].end(), Complex(0.0, 0.0));
                std::fill(G[static_cast<std::size_t>(col)].begin(), G[static_cast<std::size_t>(col)].end(), Complex(0.0, 0.0));
                G[static_cast<std::size_t>(col)][0] = beta;
                inner_k[static_cast<std::size_t>(col)] = 0;
            }

            std::vector<int> inner_active = active;
            for (int kk = 0; kk < m && !inner_active.empty(); ++kk)
            {
                if (V[static_cast<std::size_t>(kk + 1)].size() < v_vec_len)
                {
                    V[static_cast<std::size_t>(kk + 1)].resize(v_vec_len);
                }
                const int nin = static_cast<int>(inner_active.size());
#pragma omp parallel for schedule(static) num_threads(std::min(inner_thr, nin)) if(inner_thr > 1 && nin > 1)
                for (int a = 0; a < nin; ++a)
                {
                    const int col = inner_active[static_cast<std::size_t>(a)];
                    std::memcpy(work1.data() + static_cast<std::size_t>(a) * ndof,
                                V[static_cast<std::size_t>(kk)].data() + static_cast<std::size_t>(col) * ndof,
                                ndof * sizeof(Complex));
                }
                precond_batch(work1.data(), work2.data(), nin);
                apply_batch(work2.data(), work1.data(), nin);

                std::vector<std::uint8_t> inner_stop(static_cast<std::size_t>(nin), 0);
#pragma omp parallel for schedule(static) num_threads(std::min(inner_thr, nin)) if(inner_thr > 1 && nin > 1)
                for (int a = 0; a < nin; ++a)
                {
                    const int col = inner_active[static_cast<std::size_t>(a)];
                    Complex* w = work1.data() + static_cast<std::size_t>(a) * ndof;
                    auto& hmat = H[static_cast<std::size_t>(col)];
                    auto& gvec = G[static_cast<std::size_t>(col)];
                    auto& cs0 = CS0[static_cast<std::size_t>(col)];
                    auto& cs1 = CS1[static_cast<std::size_t>(col)];
                    for (int j = 0; j <= kk; ++j)
                    {
                        const Complex* vj = V[static_cast<std::size_t>(j)].data() + static_cast<std::size_t>(col) * ndof;
                        Complex hjk(0.0, 0.0);
                        for (int i = 0; i < ndof; ++i) { hjk += std::conj(vj[i]) * w[i]; }
                        hmat[static_cast<std::size_t>(kk) * (m + 1) + static_cast<std::size_t>(j)] = hjk;
                        for (int i = 0; i < ndof; ++i) { w[i] -= hjk * vj[i]; }
                    }
                    double w2 = 0.0;
                    for (int i = 0; i < ndof; ++i) { w2 += std::norm(w[i]); }
                    const double wnorm = std::sqrt(w2);
                    hmat[static_cast<std::size_t>(kk) * (m + 1) + static_cast<std::size_t>(kk + 1)] = wnorm;
                    const double inv_w = (wnorm > 0.0) ? (1.0 / wnorm) : 0.0;
                    Complex* vk1 = V[static_cast<std::size_t>(kk + 1)].data() + static_cast<std::size_t>(col) * ndof;
                    for (int i = 0; i < ndof; ++i) { vk1[i] = w[i] * inv_w; }

                    for (int j = 0; j < kk; ++j)
                    {
                        Complex& hj = hmat[static_cast<std::size_t>(kk) * (m + 1) + static_cast<std::size_t>(j)];
                        Complex& hj1 = hmat[static_cast<std::size_t>(kk) * (m + 1) + static_cast<std::size_t>(j + 1)];
                        const Complex t = cs0[static_cast<std::size_t>(j)] * hj + cs1[static_cast<std::size_t>(j)] * hj1;
                        hj1 = -std::conj(cs1[static_cast<std::size_t>(j)]) * hj + std::conj(cs0[static_cast<std::size_t>(j)]) * hj1;
                        hj = t;
                    }
                    Complex& ha = hmat[static_cast<std::size_t>(kk) * (m + 1) + static_cast<std::size_t>(kk)];
                    Complex& hb = hmat[static_cast<std::size_t>(kk) * (m + 1) + static_cast<std::size_t>(kk + 1)];
                    const double denom = std::sqrt(std::norm(ha) + std::norm(hb));
                    if (denom == 0.0)
                    {
                        inner_k[static_cast<std::size_t>(col)] = kk;
                        inner_stop[static_cast<std::size_t>(a)] = true;
                        continue;
                    }
                    cs0[static_cast<std::size_t>(kk)] = std::conj(ha) / denom;
                    cs1[static_cast<std::size_t>(kk)] = std::conj(hb) / denom;
                    ha = denom;
                    hb = Complex(0.0, 0.0);
                    gvec[static_cast<std::size_t>(kk + 1)] = -cs1[static_cast<std::size_t>(kk)] * gvec[static_cast<std::size_t>(kk)];
                    gvec[static_cast<std::size_t>(kk)] = cs0[static_cast<std::size_t>(kk)] * gvec[static_cast<std::size_t>(kk)];
                    const double beta = std::abs(gvec[static_cast<std::size_t>(kk + 1)]);
                    col_iters[static_cast<std::size_t>(col)] += 1;
                    inner_k[static_cast<std::size_t>(col)] = kk + 1;
                    if (beta / bnorm[static_cast<std::size_t>(col)] <= tol || col_iters[static_cast<std::size_t>(col)] >= max_it)
                    {
                        inner_stop[static_cast<std::size_t>(a)] = true;
                    }
                }
                std::vector<int> next_in;
                next_in.reserve(inner_active.size());
                for (int a = 0; a < nin; ++a)
                {
                    if (!inner_stop[static_cast<std::size_t>(a)]) { next_in.push_back(inner_active[static_cast<std::size_t>(a)]); }
                }
                inner_active.swap(next_in);
            }

            // Back-substitute & form update = sum y_j V_j, then precond(update), then X += corrected
            for (int a = 0; a < nact; ++a)
            {
                const int col = active[static_cast<std::size_t>(a)];
                const int ksteps = inner_k[static_cast<std::size_t>(col)];
                const auto& hmat = H[static_cast<std::size_t>(col)];
                const auto& gvec = G[static_cast<std::size_t>(col)];
                std::vector<Complex> y(static_cast<std::size_t>(ksteps), Complex(0.0, 0.0));
                for (int i = ksteps - 1; i >= 0; --i)
                {
                    Complex sum = gvec[static_cast<std::size_t>(i)];
                    for (int j = i + 1; j < ksteps; ++j)
                    {
                        sum -= hmat[static_cast<std::size_t>(j) * (m + 1) + static_cast<std::size_t>(i)] * y[static_cast<std::size_t>(j)];
                    }
                    y[static_cast<std::size_t>(i)] = sum / hmat[static_cast<std::size_t>(i) * (m + 1) + static_cast<std::size_t>(i)];
                }
                Complex* upd = work1.data() + static_cast<std::size_t>(a) * ndof;
                std::memset(upd, 0, ndof * sizeof(Complex));
                for (int j = 0; j < ksteps; ++j)
                {
                    const Complex yj = y[static_cast<std::size_t>(j)];
                    const Complex* vj = V[static_cast<std::size_t>(j)].data() + static_cast<std::size_t>(col) * ndof;
                    for (int i = 0; i < ndof; ++i) { upd[i] += yj * vj[i]; }
                }
            }
            precond_batch(work1.data(), work2.data(), nact);
#pragma omp parallel for schedule(static) num_threads(std::min(inner_thr, nact)) if(inner_thr > 1 && nact > 1)
            for (int a = 0; a < nact; ++a)
            {
                const int col = active[static_cast<std::size_t>(a)];
                Complex* xcol = X.data() + static_cast<std::size_t>(col) * ndof;
                const Complex* ccol = work2.data() + static_cast<std::size_t>(a) * ndof;
                for (int i = 0; i < ndof; ++i) { xcol[i] += ccol[i]; }
                std::memcpy(work1.data() + static_cast<std::size_t>(a) * ndof, xcol, ndof * sizeof(Complex));
            }
            apply_batch(work1.data(), work2.data(), nact);
            for (int a = 0; a < nact; ++a)
            {
                const int col = active[static_cast<std::size_t>(a)];
                const Complex* bcol = rhs.data() + static_cast<std::size_t>(col) * ndof;
                const Complex* axcol = work2.data() + static_cast<std::size_t>(a) * ndof;
                Complex* rcol = R.data() + static_cast<std::size_t>(col) * ndof;
                double r2 = 0.0;
                for (int i = 0; i < ndof; ++i) { rcol[i] = bcol[i] - axcol[i]; r2 += std::norm(rcol[i]); }
                const double rel = std::sqrt(r2) / bnorm[static_cast<std::size_t>(col)];
                col_res[static_cast<std::size_t>(col)] = rel;
                if (rel <= tol)
                {
                    col_done[static_cast<std::size_t>(col)] = true;
                    col_conv[static_cast<std::size_t>(col)] = true;
                }
                else if (col_iters[static_cast<std::size_t>(col)] >= max_it)
                {
                    col_done[static_cast<std::size_t>(col)] = true;
                }
            }
            std::vector<int> next_act;
            next_act.reserve(active.size());
            for (int col : active) { if (!col_done[static_cast<std::size_t>(col)]) { next_act.push_back(col); } }
            active.swap(next_act);
        }
    }

    // 4. Final reconstruction: external = P X, coefficients = inv_lambda * (-V_mat + residuals^H * X), solution = external + retained * coefficients
    proj_batch(X.data(), result.external_flat.data(), nbatch);
    std::memcpy(result.solution_flat.data(), result.external_flat.data(), result.solution_flat.size() * sizeof(Complex));
    if (nretained > 0)
    {
        if (use_flat_r && !prepared.residuals_real_flat.empty())
        {
            real_mat_complex_gemm(CblasTrans, nretained, nbatch, ndof, 1.0,
                                  prepared.residuals_real_flat.data(), ndof,
                                  X.data(), ndof, 0.0, coeff_buf.data(), nretained, x_ri, y_ri);
        }
        else
        {
            cblas_zgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, nretained, nbatch, ndof,
                        &one, prepared.residuals_flat.data(), ndof, X.data(), ndof, &zero, coeff_buf.data(), nretained);
        }
        for (int j = 0; j < nbatch; ++j)
        {
            const Complex* vc = v_mat.data() + static_cast<std::size_t>(j) * nretained;
            const Complex* rc = coeff_buf.data() + static_cast<std::size_t>(j) * nretained;
            Complex* outc = result.coefficients_flat.data() + static_cast<std::size_t>(j) * nretained;
            for (int a = 0; a < nretained; ++a)
            {
                outc[a] = inv_lambda[static_cast<std::size_t>(a)] * (-vc[a] + rc[a]);
            }
        }
        if (use_flat_r)
        {
            const double* ret_r = prepared.block_real_flat.data()
                                  + static_cast<std::size_t>(prepared.occupied_count) * static_cast<std::size_t>(ndof);
            real_mat_complex_gemm(CblasNoTrans, ndof, nbatch, nretained, 1.0,
                                  ret_r, ndof, result.coefficients_flat.data(), nretained, 1.0,
                                  result.solution_flat.data(), ndof, x_ri, y_ri);
        }
        else
        {
            const Complex* ret_c = prepared.block_flat.data()
                                   + static_cast<std::size_t>(prepared.occupied_count) * static_cast<std::size_t>(ndof);
            cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, ndof, nbatch, nretained,
                        &one, ret_c, ndof, result.coefficients_flat.data(), nretained, &one,
                        result.solution_flat.data(), ndof);
        }
    }

    for (int j = 0; j < nbatch; ++j)
    {
        if (!col_conv[static_cast<std::size_t>(j)] || col_res[static_cast<std::size_t>(j)] > tol * 10.0)
        {
            result.all_converged = false;
        }
        ws.n_solves += 1; ws.total_iters += col_iters[static_cast<std::size_t>(j)];
        result.max_iterations = std::max(result.max_iterations, col_iters[static_cast<std::size_t>(j)]);
        result.max_relative_residual = std::max(result.max_relative_residual, col_res[static_cast<std::size_t>(j)]);
    }

    return result;
#endif
}

} // namespace fe
} // namespace ModuleRI
