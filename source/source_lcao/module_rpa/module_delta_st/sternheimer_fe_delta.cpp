#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_delta.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_basis.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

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


} // namespace

void orthonormalize_sternheimer_fe_block(const SternheimerFESystem& system,
                                         std::vector<std::vector<std::complex<double>>>& block)
{
    std::vector<std::vector<Complex>> result;
    for (auto& vector: block)
    {
        for (const auto& previous: result)
        {
            std::vector<Complex> sx;
            apply_overlap(system, vector, sx);
            const Complex coeff = dot(previous, sx);
            for (std::size_t i = 0; i < vector.size(); ++i) { vector[i] -= coeff * previous[i]; }
        }
        std::vector<Complex> sx;
        apply_overlap(system, vector, sx);
        const double s_norm = std::sqrt(std::max(0.0, dot(vector, sx).real()));
        if (s_norm < 1e-10) { continue; }
        for (auto& value: vector) { value /= s_norm; }
        result.push_back(std::move(vector));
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
        for (std::size_t i = 0; i < s_diag.size(); ++i)
        {
            sum_s += s_diag[i];
            sum_v += v_diag[i];
        }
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

        // Cholesky factorization M = L * L^T (real SPD).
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

        // Transform H_tilde = L^{-1} H L^{-T}.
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

        // Back-substitute L^T * Q = U to get M-orthonormal eigenvectors Q.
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

    // Forward mode 1
    const Complex* q1a = fdm.q_adj[0].data();
    const Complex* in_p = in.data();
    Complex* b1_p = buf1.data();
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

    // Forward mode 2
    const Complex* q2a = fdm.q_adj[1].data();
    Complex* b2_p = buf2.data();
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

    // Forward mode 3
    const Complex* q3a = fdm.q_adj[2].data();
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

    // Diagonal inverse in separable eigenbasis.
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

    // Backward mode 3
    const Complex* q3 = fdm.q[2].data();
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

    // Backward mode 2
    const Complex* q2 = fdm.q[1].data();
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

    // Backward mode 1
    const Complex* q1 = fdm.q[0].data();
    Complex* out_p = out.data();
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
                                                            const std::vector<Complex>* initial_guess)
{
    const SternheimerFESystem& system = hamiltonian.system();
    const int ndof = system.ndof;
    const auto& block = prepared.block;
    const int nretained = static_cast<int>(prepared.residuals.size());
    const double epsilon_occupied = prepared.epsilon_occupied;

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
    auto apply = [&](const std::vector<Complex>& x, std::vector<Complex>& y) {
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

    // Preconditioner: default 3D separable tensor-product Fast Diagonalization
    // Method (FDM) kinetic+mass inverse; override with ABACUS_STERNHEIMER_FE_PRECOND=jacobi|pmg.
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
    for (int a = 0; a < nretained; ++a)
    {
        const Complex scale = inv_lambda[static_cast<std::size_t>(a)] * v[static_cast<std::size_t>(a)];
        for (int i = 0; i < ndof; ++i)
        {
            adjusted[static_cast<std::size_t>(i)]
                += scale * prepared.residuals[static_cast<std::size_t>(a)][static_cast<std::size_t>(i)];
        }
    }
    std::vector<Complex> rhs;
    apply_projector_adjoint(block, prepared.block_s, adjusted, rhs);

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
    apply_projector(block, &prepared.block_s, system, result.solution, px);
    std::vector<Complex> response = px;
    result.external = px;
    result.coefficients.clear();
    for (int a = 0; a < nretained; ++a)
    {
        const Complex c = inv_lambda[static_cast<std::size_t>(a)]
                          * (-v[static_cast<std::size_t>(a)] + dot(prepared.residuals[static_cast<std::size_t>(a)], result.solution));
        result.coefficients.push_back(c);
        const auto& f = block[static_cast<std::size_t>(prepared.occupied_count + a)];
        for (int i = 0; i < ndof; ++i) { response[static_cast<std::size_t>(i)] += c * f[static_cast<std::size_t>(i)]; }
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

} // namespace fe
} // namespace ModuleRI
