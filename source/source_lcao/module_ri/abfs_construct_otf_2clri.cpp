#include "abfs_construct_otf_2clri.h"

#include "source_base/constants.h"
#include "source_base/global_function.h"
#include "source_base/math_sphbes.h"
#include "source_base/module_external/blas_connector.h"
#include "source_base/module_external/lapack_connector.h"
#include "source_base/timer.h"
#include "source_base/tool_quit.h"
#include "source_base/tool_title.h"

#ifdef __MPI
#include <mpi.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace ABFs_Construct
{
namespace OTF_2cLRI
{
namespace
{

constexpr double kPi = 3.14159265358979323846;

// ============================================================================
// Minimal column-major dense matrix wrapper for native BLAS/LAPACK calls
// ============================================================================
struct DenseMat
{
    int nrow = 0;
    int ncol = 0;
    std::vector<double> data;

    DenseMat() = default;
    DenseMat(int r, int c, double val = 0.0) : nrow(r), ncol(c), data(static_cast<std::size_t>(r) * c, val) {}

    inline double& operator()(int i, int j) { return data[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * nrow]; }
    inline double operator()(int i, int j) const { return data[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * nrow]; }
    inline double* ptr() { return data.data(); }
    inline const double* ptr() const { return data.data(); }
    inline bool empty() const { return nrow == 0 || ncol == 0; }
};

DenseMat matmul(const DenseMat& A, bool transA, const DenseMat& B, bool transB, double alpha = 1.0)
{
    const int m = transA ? A.ncol : A.nrow;
    const int k = transA ? A.nrow : A.ncol;
    const int kB = transB ? B.ncol : B.nrow;
    const int n = transB ? B.nrow : B.ncol;
    if (k != kB)
    {
        throw std::runtime_error("OTF_2cLRI::matmul dimension mismatch");
    }
    DenseMat C(m, n, 0.0);
    if (m == 0 || n == 0 || k == 0)
    {
        return C;
    }
    const char ta = transA ? 'T' : 'N';
    const char tb = transB ? 'T' : 'N';
    const double beta = 0.0;
    const int lda = std::max(1, A.nrow);
    const int ldb = std::max(1, B.nrow);
    const int ldc = std::max(1, C.nrow);
    dgemm_(&ta, &tb, &m, &n, &k, &alpha,
           const_cast<double*>(A.ptr()), &lda,
           const_cast<double*>(B.ptr()), &ldb,
           &beta, C.ptr(), &ldc);
    return C;
}

void sym_eigh(DenseMat& A, std::vector<double>& evals)
{
    const int n = A.nrow;
    evals.assign(n, 0.0);
    if (n == 0)
    {
        return;
    }
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < j; ++i)
        {
            const double v = 0.5 * (A(i, j) + A(j, i));
            A(i, j) = v;
            A(j, i) = v;
        }
    }
    const char jobz = 'V';
    const char uplo = 'L';
    const int lda = n;
    int info = 0;
    int lwork = -1;
    double work_query = 0.0;
    dsyev_(&jobz, &uplo, &n, A.ptr(), &lda, evals.data(), &work_query, &lwork, &info);
    lwork = std::max(1, static_cast<int>(work_query));
    std::vector<double> work(static_cast<std::size_t>(lwork));
    dsyev_(&jobz, &uplo, &n, A.ptr(), &lda, evals.data(), work.data(), &lwork, &info);
    if (info != 0)
    {
        throw std::runtime_error("OTF_2cLRI::sym_eigh dsyev_ failed with info=" + std::to_string(info));
    }
}

// Solve SPD linear system A X = B via Cholesky (dpotrf_) + triangular substitution
DenseMat solve_spd(DenseMat A, const DenseMat& B)
{
    const int n = A.nrow;
    const int nrhs = B.ncol;
    DenseMat X = B;
    if (n == 0 || nrhs == 0)
    {
        return X;
    }
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < j; ++i)
        {
            const double v = 0.5 * (A(i, j) + A(j, i));
            A(i, j) = v;
            A(j, i) = v;
        }
    }
    const char uplo = 'L';
    const int lda = n;
    int info = 0;
    dpotrf_(&uplo, &n, A.ptr(), &lda, &info);
    if (info != 0)
    {
        // Fallback to symmetric eigendecomposition pseudo-inverse if slightly ill-conditioned
        DenseMat U = A;
        // Restore symmetric A from B? No, caller only uses solve_spd on strictly SPD V + eta*V_diag.
        // If dpotrf fails, throw so we never silently corrupt coefficients.
        throw std::runtime_error("OTF_2cLRI::solve_spd dpotrf_ failed with info=" + std::to_string(info));
    }
    // Forward substitution: L Y = B
    for (int rhs = 0; rhs < nrhs; ++rhs)
    {
        for (int i = 0; i < n; ++i)
        {
            double s = X(i, rhs);
            for (int k = 0; k < i; ++k)
            {
                s -= A(i, k) * X(k, rhs);
            }
            X(i, rhs) = s / A(i, i);
        }
        // Backward substitution: L^T X = Y
        for (int i = n - 1; i >= 0; --i)
        {
            double s = X(i, rhs);
            for (int k = i + 1; k < n; ++k)
            {
                s -= A(k, i) * X(k, rhs);
            }
            X(i, rhs) = s / A(i, i);
        }
    }
    return X;
}

// Solve PSD system A X = B via eigendecomposition with relative cutoff tol
DenseMat solve_psd_pinv(const DenseMat& A, const DenseMat& B, double tol = 1.0e-11)
{
    const int n = A.nrow;
    if (n == 0 || B.ncol == 0)
    {
        return DenseMat(n, B.ncol, 0.0);
    }
    DenseMat U = A;
    std::vector<double> ev;
    sym_eigh(U, ev);
    const double ev_max = ev.empty() ? 0.0 : ev.back();
    const double thr = std::max(tol * ev_max, 1.0e-14);
    DenseMat UtB = matmul(U, true, B, false);
    for (int i = 0; i < n; ++i)
    {
        const double inv = (ev[i] > thr) ? (1.0 / ev[i]) : 0.0;
        for (int j = 0; j < UtB.ncol; ++j)
        {
            UtB(i, j) *= inv;
        }
    }
    return matmul(U, false, UtB, false);
}

// Pivoted Cholesky #1 on symmetric PSD matrix V: returns selected pivot indices
std::vector<int> pivoted_cholesky_indices(const DenseMat& V, double tol)
{
    const int n = V.nrow;
    std::vector<int> pivots;
    if (n == 0)
    {
        return pivots;
    }
    std::vector<double> diag(n);
    double max_diag = 0.0;
    for (int i = 0; i < n; ++i)
    {
        diag[i] = V(i, i);
        max_diag = std::max(max_diag, diag[i]);
    }
    const double thr = tol * std::max(max_diag, 1.0);
    std::vector<bool> used(n, false);
    // L_rows[k] has length n storing row k of Cholesky factor (for all columns j)
    std::vector<std::vector<double>> L_cols;
    for (int step = 0; step < n; ++step)
    {
        int best = -1;
        double best_val = thr;
        for (int i = 0; i < n; ++i)
        {
            if (!used[i] && diag[i] > best_val)
            {
                best_val = diag[i];
                best = i;
            }
        }
        if (best < 0)
        {
            break;
        }
        used[best] = true;
        pivots.push_back(best);
        const double pivot_sqrt = std::sqrt(best_val);
        std::vector<double> l_vec(n, 0.0);
        for (int j = 0; j < n; ++j)
        {
            if (used[j] && j != best)
            {
                continue;
            }
            double s = V(j, best);
            for (const auto& prev : L_cols)
            {
                s -= prev[j] * prev[best];
            }
            l_vec[j] = s / pivot_sqrt;
        }
        for (int j = 0; j < n; ++j)
        {
            if (!used[j])
            {
                diag[j] -= l_vec[j] * l_vec[j];
            }
        }
        L_cols.push_back(std::move(l_vec));
    }
    std::sort(pivots.begin(), pivots.end());
    return pivots;
}

// ============================================================================
// Quadrature, Spline, Wigner-3j, Real Spherical Harmonics & Gaunt Tables
// ============================================================================
void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w)
{
    DenseMat J(n, n, 0.0);
    for (int k = 0; k < n - 1; ++k)
    {
        const double b = static_cast<double>(k + 1) / std::sqrt(static_cast<double>((2 * k + 1) * (2 * k + 3)));
        J(k, k + 1) = b;
        J(k + 1, k) = b;
    }
    sym_eigh(J, x);
    w.resize(n);
    for (int i = 0; i < n; ++i)
    {
        w[i] = 2.0 * J(0, i) * J(0, i);
    }
}

std::vector<double> radial_simpson_weights(const std::vector<double>& r)
{
    const int n = static_cast<int>(r.size());
    std::vector<double> w(n, 0.0);
    if (n < 2)
    {
        return w;
    }
    const double dr = r[1] - r[0];
    if (n % 2 == 1)
    {
        w[0] = dr / 3.0;
        w[n - 1] = dr / 3.0;
        for (int i = 1; i < n - 1; ++i)
        {
            w[i] = (i % 2 == 1) ? (4.0 * dr / 3.0) : (2.0 * dr / 3.0);
        }
    }
    else
    {
        // Composite Simpson on [0..n-2] + trapezoid on last panel
        w[0] = dr / 3.0;
        for (int i = 1; i < n - 2; ++i)
        {
            w[i] = (i % 2 == 1) ? (4.0 * dr / 3.0) : (2.0 * dr / 3.0);
        }
        w[n - 2] = dr / 3.0 + 0.5 * dr;
        w[n - 1] = 0.5 * dr;
    }
    for (int i = 0; i < n; ++i)
    {
        w[i] *= r[i] * r[i];
    }
    return w;
}

// Natural cubic spline on uniform grid r[i] = i * dr
struct UniformCubicSpline
{
    int n = 0;
    double dr = 0.0;
    double r_max = 0.0;
    std::vector<double> y, b, c, d;

    void build(const std::vector<double>& r, const std::vector<double>& vals)
    {
        n = static_cast<int>(r.size());
        dr = (n > 1) ? (r[1] - r[0]) : 1.0;
        r_max = (n > 0) ? r.back() : 0.0;
        y = vals;
        b.assign(n, 0.0);
        c.assign(n, 0.0);
        d.assign(n, 0.0);
        if (n < 3)
        {
            if (n == 2)
            {
                b[0] = (y[1] - y[0]) / dr;
            }
            return;
        }
        // Natural spline tridiagonal system for c[1..n-2]
        const int m = n - 2;
        std::vector<double> diag(m, 4.0);
        std::vector<double> rhs(m, 0.0);
        const double inv_h2 = 3.0 / (dr * dr);
        for (int i = 0; i < m; ++i)
        {
            rhs[i] = inv_h2 * (y[i + 2] - 2.0 * y[i + 1] + y[i]);
        }
        for (int i = 1; i < m; ++i)
        {
            const double factor = 1.0 / diag[i - 1];
            diag[i] -= factor;
            rhs[i] -= factor * rhs[i - 1];
        }
        c[n - 2] = rhs[m - 1] / diag[m - 1];
        for (int i = m - 2; i >= 0; --i)
        {
            c[i + 1] = (rhs[i] - c[i + 2]) / diag[i];
        }
        for (int i = 0; i < n - 1; ++i)
        {
            b[i] = (y[i + 1] - y[i]) / dr - dr * (2.0 * c[i] + c[i + 1]) / 3.0;
            d[i] = (c[i + 1] - c[i]) / (3.0 * dr);
        }
    }

    inline double eval(double r_val) const
    {
        if (n == 0 || r_val < 0.0 || r_val > r_max)
        {
            return 0.0;
        }
        int i = static_cast<int>(r_val / dr);
        if (i >= n - 1)
        {
            i = n - 2;
        }
        const double dx = r_val - i * dr;
        return y[i] + dx * (b[i] + dx * (c[i] + dx * d[i]));
    }
};

// Exact radial Coulomb potential v_l(r) = (4*pi/(2l+1)) * [r^{-(l+1)} int_0^r t^{l+2} b(t) dt + r^l int_r^{r_c} t^{1-l} b(t) dt]
void radial_coulomb_potential(int l,
                              const std::vector<double>& b,
                              const std::vector<double>& r,
                              std::vector<double>& v_out,
                              double& multipole_M)
{
    const int n = static_cast<int>(r.size());
    const double dr = r[1] - r[0];
    std::vector<double> f_in(n, 0.0), f_out(n, 0.0);
    for (int i = 0; i < n; ++i)
    {
        const double ri = r[i];
        f_in[i] = std::pow(ri, l + 2) * b[i];
        if (i == 0)
        {
            f_out[i] = (l == 0) ? 0.0 : ((l == 1) ? b[0] : 0.0);
        }
        else
        {
            f_out[i] = std::pow(ri, 1 - l) * b[i];
        }
    }
    // Cumulative trapezoid / Simpson-like accurate integration
    std::vector<double> I_in(n, 0.0), I_out(n, 0.0);
    for (int i = 1; i < n; ++i)
    {
        I_in[i] = I_in[i - 1] + 0.5 * dr * (f_in[i - 1] + f_in[i]);
    }
    for (int i = n - 2; i >= 0; --i)
    {
        I_out[i] = I_out[i + 1] + 0.5 * dr * (f_out[i] + f_out[i + 1]);
    }
    // Refine interior points with 4th-order Simpson correction on pairs when possible
    if (n >= 3)
    {
        std::vector<double> S_in(n, 0.0);
        for (int i = 2; i < n; i += 2)
        {
            S_in[i] = S_in[i - 2] + (dr / 3.0) * (f_in[i - 2] + 4.0 * f_in[i - 1] + f_in[i]);
            S_in[i - 1] = S_in[i - 2] + (dr / 12.0) * (5.0 * f_in[i - 2] + 8.0 * f_in[i - 1] - f_in[i]);
        }
        if (n % 2 == 0)
        {
            S_in[n - 1] = S_in[n - 2] + (dr / 12.0) * (5.0 * f_in[n - 1] + 8.0 * f_in[n - 2] - f_in[n - 3]);
        }
        I_in.swap(S_in);

        std::vector<double> S_out(n, 0.0);
        for (int i = n - 3; i >= 0; i -= 2)
        {
            S_out[i] = S_out[i + 2] + (dr / 3.0) * (f_out[i] + 4.0 * f_out[i + 1] + f_out[i + 2]);
            S_out[i + 1] = S_out[i + 2] + (dr / 12.0) * (5.0 * f_out[i + 2] + 8.0 * f_out[i + 1] - f_out[i]);
        }
        if (n % 2 == 0)
        {
            S_out[0] = S_out[1] + (dr / 12.0) * (5.0 * f_out[0] + 8.0 * f_out[1] - f_out[2]);
        }
        I_out.swap(S_out);
    }

    multipole_M = I_in[n - 1];
    const double pref = 4.0 * kPi / static_cast<double>(2 * l + 1);
    v_out.assign(n, 0.0);
    v_out[0] = (l == 0) ? (pref * I_out[0]) : 0.0;
    for (int i = 1; i < n; ++i)
    {
        const double ri = r[i];
        v_out[i] = pref * (I_in[i] / std::pow(ri, l + 1) + std::pow(ri, l) * I_out[i]);
    }
}

inline double log_fact(int n)
{
    return std::lgamma(static_cast<double>(n + 1));
}

// Exact Wigner 3j symbol via Racah formula
double wigner3j(int j1, int j2, int j3, int m1, int m2, int m3)
{
    if (m1 + m2 + m3 != 0)
    {
        return 0.0;
    }
    if (std::abs(m1) > j1 || std::abs(m2) > j2 || std::abs(m3) > j3)
    {
        return 0.0;
    }
    if (j3 < std::abs(j1 - j2) || j3 > j1 + j2)
    {
        return 0.0;
    }
    const double log_tri = 0.5 * (log_fact(j1 + j2 - j3) + log_fact(j1 - j2 + j3) + log_fact(-j1 + j2 + j3)
                                  - log_fact(j1 + j2 + j3 + 1));
    const double log_m = 0.5 * (log_fact(j1 + m1) + log_fact(j1 - m1)
                                + log_fact(j2 + m2) + log_fact(j2 - m2)
                                + log_fact(j3 + m3) + log_fact(j3 - m3));
    const int kmin = std::max({0, j2 - j3 - m1, j1 - j3 + m2});
    const int kmax = std::min({j1 + j2 - j3, j1 - m1, j2 + m2});
    double sum = 0.0;
    for (int k = kmin; k <= kmax; ++k)
    {
        const double log_den = log_fact(k) + log_fact(j1 + j2 - j3 - k)
                               + log_fact(j1 - m1 - k) + log_fact(j2 + m2 - k)
                               + log_fact(j3 - j2 + m1 + k) + log_fact(j3 - j1 - m2 + k);
        const double term = std::exp(log_tri + log_m - log_den);
        sum += (k % 2 == 0) ? term : -term;
    }
    const int phase = ((j1 - j2 - m3) % 2 == 0) ? 1 : -1;
    return phase * sum;
}

// Gaunt for Talman V_AB: int Y_{L,0} Y_{l1,m}^real Y_{l2,m}^real dOmega
double gaunt_L0_val(int L, int l1, int l2, int abs_m)
{
    if ((L + l1 + l2) % 2 != 0 || L < std::abs(l1 - l2) || L > l1 + l2 || abs_m > std::min(l1, l2))
    {
        return 0.0;
    }
    const double pref = std::sqrt(static_cast<double>((2 * L + 1) * (2 * l1 + 1) * (2 * l2 + 1)) / (4.0 * kPi));
    const double sign = (abs_m % 2 == 0) ? 1.0 : -1.0;
    return sign * pref * wigner3j(L, l1, l2, 0, 0, 0) * wigner3j(L, l1, l2, 0, abs_m, -abs_m);
}

// Real-to-complex spherical harmonic unitary coefficients: Y_{l,m}^real = sum_mu c(m,mu) Y_l^mu
std::vector<std::pair<int, std::complex<double>>> real_to_complex_Ylm(int m)
{
    const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
    if (m == 0)
    {
        return {{0, {1.0, 0.0}}};
    }
    if (m > 0)
    {
        const double s = (m % 2 == 0) ? 1.0 : -1.0;
        return {{m, {s * inv_sqrt2, 0.0}}, {-m, {inv_sqrt2, 0.0}}};
    }
    const int am = -m;
    const double s = (am % 2 == 0) ? 1.0 : -1.0;
    return {{am, {0.0, -s * inv_sqrt2}}, {-am, {0.0, inv_sqrt2}}};
}

// Real Gaunt integral: int Y_{l,m}^real Y_{l1,m1}^real Y_{l2,m2}^real dOmega
double gaunt_real_val(int l, int m, int l1, int m1, int l2, int m2)
{
    if ((l + l1 + l2) % 2 != 0 || l < std::abs(l1 - l2) || l > l1 + l2)
    {
        return 0.0;
    }
    const double w0 = wigner3j(l, l1, l2, 0, 0, 0);
    if (w0 == 0.0)
    {
        return 0.0;
    }
    const double pref = std::sqrt(static_cast<double>((2 * l + 1) * (2 * l1 + 1) * (2 * l2 + 1)) / (4.0 * kPi)) * w0;
    const auto c0 = real_to_complex_Ylm(m);
    const auto c1 = real_to_complex_Ylm(m1);
    const auto c2 = real_to_complex_Ylm(m2);
    std::complex<double> acc(0.0, 0.0);
    for (const auto& p0 : c0)
    {
        for (const auto& p1 : c1)
        {
            for (const auto& p2 : c2)
            {
                if (p0.first + p1.first + p2.first != 0)
                {
                    continue;
                }
                acc += p0.second * p1.second * p2.second
                       * wigner3j(l, l1, l2, p0.first, p1.first, p2.first);
            }
        }
    }
    return pref * acc.real();
}

// Normalized real theta part \tilde{P}_{l,m}(theta) such that int_0^pi \tilde{P}_{l,m}^2 sin(theta) dtheta = 1
// Using Ferrers P_l^{|m|}(x) without Condon-Shortley (-1)^m so Y_{lm}^real = \tilde{P}_{l,m}(theta) Phi_m(phi).
void compute_all_plm_theta(int L_max, const std::vector<double>& cos_th,
                           std::vector<std::vector<std::vector<double>>>& P_lm)
{
    const int npts = static_cast<int>(cos_th.size());
    P_lm.resize(L_max + 1);
    for (int l = 0; l <= L_max; ++l)
    {
        P_lm[l].assign(2 * l + 1, std::vector<double>(npts, 0.0));
    }
    for (int ip = 0; ip < npts; ++ip)
    {
        const double x = std::max(-1.0, std::min(1.0, cos_th[ip]));
        const double s = std::sqrt(std::max(0.0, 1.0 - x * x));
        // Ferrers P_l^m(x) for m = 0..L_max, l = m..L_max
        for (int m = 0; m <= L_max; ++m)
        {
            double pmm = 1.0;
            if (m > 0)
            {
                double fact = 1.0;
                for (int k = 1; k <= m; ++k)
                {
                    pmm *= fact * s;
                    fact += 2.0;
                }
            }
            const double norm_mm = std::sqrt(0.5 * (2 * m + 1) * std::exp(log_fact(0) - log_fact(2 * m)));
            P_lm[m][m + m][ip] = norm_mm * pmm;
            if (m > 0)
            {
                P_lm[m][m - m][ip] = norm_mm * pmm;
            }
            if (m + 1 <= L_max)
            {
                double pm1m = x * (2 * m + 1) * pmm;
                const double norm_m1 = std::sqrt(0.5 * (2 * m + 3) * std::exp(log_fact(1) - log_fact(2 * m + 1)));
                P_lm[m + 1][(m + 1) + m][ip] = norm_m1 * pm1m;
                if (m > 0)
                {
                    P_lm[m + 1][(m + 1) - m][ip] = norm_m1 * pm1m;
                }
                double p_prev2 = pmm;
                double p_prev1 = pm1m;
                for (int l = m + 2; l <= L_max; ++l)
                {
                    const double plm = ((2 * l - 1) * x * p_prev1 - (l + m - 1) * p_prev2) / static_cast<double>(l - m);
                    const double norm_lm = std::sqrt(0.5 * (2 * l + 1) * std::exp(log_fact(l - m) - log_fact(l + m)));
                    P_lm[l][l + m][ip] = norm_lm * plm;
                    if (m > 0)
                    {
                        P_lm[l][l - m][ip] = norm_lm * plm;
                    }
                    p_prev2 = p_prev1;
                    p_prev1 = plm;
                }
            }
        }
    }
}

// Phi triple integral: int_0^{2*pi} Phi_m(phi) Phi_m1(phi) Phi_m2(phi) dphi
// where Phi_0 = 1/sqrt(2*pi), Phi_{m>0} = cos(m*phi)/sqrt(pi), Phi_{m<0} = sin(|m|*phi)/sqrt(pi)
double phi_triple_integral(int m, int m1, int m2)
{
    const int nphi = std::max(32, 4 * (std::abs(m) + std::abs(m1) + std::abs(m2)) + 8);
    const double dphi = 2.0 * kPi / nphi;
    const double inv_sqrt_2pi = 1.0 / std::sqrt(2.0 * kPi);
    const double inv_sqrt_pi = 1.0 / std::sqrt(kPi);
    auto eval_phi = [&](int mm, double phi) -> double {
        if (mm == 0)
        {
            return inv_sqrt_2pi;
        }
        if (mm > 0)
        {
            return inv_sqrt_pi * std::cos(mm * phi);
        }
        return inv_sqrt_pi * std::sin((-mm) * phi);
    };
    double acc = 0.0;
    for (int k = 0; k < nphi; ++k)
    {
        const double phi = k * dphi;
        acc += eval_phi(m, phi) * eval_phi(m1, phi) * eval_phi(m2, phi);
    }
    const double val = acc * dphi;
    return (std::abs(val) < 1.0e-13) ? 0.0 : val;
}

// ============================================================================
// Crystal neighbor shell scanner
// ============================================================================
struct PairShell
{
    int sp_a = 0;
    int sp_b = 0;
    double d = 0.0;
    double z_ab = 0.0;
    double z_ba = 0.0;
};

std::vector<PairShell> scan_crystal_shells(const UnitCell& ucell,
                                           const std::vector<double>& rcut_by_type,
                                           double bin_tol,
                                           int max_shells_per_pair,
                                           double rcut_margin = 0.98)
{
    const int ntype = ucell.ntype;
    const double lat0 = ucell.lat0;
    // Lattice vectors in bohr (rows a1, a2, a3)
    const double a1[3] = {ucell.latvec.e11 * lat0, ucell.latvec.e12 * lat0, ucell.latvec.e13 * lat0};
    const double a2[3] = {ucell.latvec.e21 * lat0, ucell.latvec.e22 * lat0, ucell.latvec.e23 * lat0};
    const double a3[3] = {ucell.latvec.e31 * lat0, ucell.latvec.e32 * lat0, ucell.latvec.e33 * lat0};

    // Reciprocal vectors b_k / (2*pi) = rows of inv(cell)^T
    auto cross = [](const double u[3], const double v[3], double out[3]) {
        out[0] = u[1] * v[2] - u[2] * v[1];
        out[1] = u[2] * v[0] - u[0] * v[2];
        out[2] = u[0] * v[1] - u[1] * v[0];
    };
    double c23[3], c31[3], c12[3];
    cross(a2, a3, c23);
    cross(a3, a1, c31);
    cross(a1, a2, c12);
    const double vol = std::abs(a1[0] * c23[0] + a1[1] * c23[1] + a1[2] * c23[2]);
    const double max_rc = *std::max_element(rcut_by_type.begin(), rcut_by_type.end());
    const double d_global_max = 2.0 * max_rc * rcut_margin;

    auto norm3 = [](const double v[3]) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); };
    int n_img[3] = {1, 1, 1};
    if (vol > 1.0e-12)
    {
        n_img[0] = static_cast<int>(std::ceil(d_global_max * norm3(c23) / vol)) + 1;
        n_img[1] = static_cast<int>(std::ceil(d_global_max * norm3(c31) / vol)) + 1;
        n_img[2] = static_cast<int>(std::ceil(d_global_max * norm3(c12) / vol)) + 1;
    }

    struct AtomPos
    {
        int type;
        double r[3];
    };
    std::vector<AtomPos> atoms;
    std::vector<int> sp_counts(ntype, 0);
    for (int it = 0; it < ntype; ++it)
    {
        sp_counts[it] = ucell.atoms[it].na;
        for (int ia = 0; ia < ucell.atoms[it].na; ++ia)
        {
            AtomPos ap;
            ap.type = it;
            ap.r[0] = ucell.atoms[it].tau[ia].x * lat0;
            ap.r[1] = ucell.atoms[it].tau[ia].y * lat0;
            ap.r[2] = ucell.atoms[it].tau[ia].z * lat0;
            atoms.push_back(ap);
        }
    }

    std::vector<std::array<double, 3>> shifts;
    for (int i = -n_img[0]; i <= n_img[0]; ++i)
    {
        for (int j = -n_img[1]; j <= n_img[1]; ++j)
        {
            for (int k = -n_img[2]; k <= n_img[2]; ++k)
            {
                shifts.push_back({i * a1[0] + j * a2[0] + k * a3[0],
                                  i * a1[1] + j * a2[1] + k * a3[1],
                                  i * a1[2] + j * a2[2] + k * a3[2]});
            }
        }
    }

    std::map<std::pair<int, int>, std::vector<double>> raw_dists;
    for (std::size_t ia = 0; ia < atoms.size(); ++ia)
    {
        const int sa = atoms[ia].type;
        for (std::size_t ib = 0; ib < atoms.size(); ++ib)
        {
            const int sb = atoms[ib].type;
            if (sa > sb)
            {
                continue;
            }
            const double d_cut = (rcut_by_type[sa] + rcut_by_type[sb]) * rcut_margin;
            const double dx0 = atoms[ib].r[0] - atoms[ia].r[0];
            const double dy0 = atoms[ib].r[1] - atoms[ia].r[1];
            const double dz0 = atoms[ib].r[2] - atoms[ia].r[2];
            auto& bucket = raw_dists[{sa, sb}];
            for (const auto& sh : shifts)
            {
                const double dx = dx0 + sh[0];
                const double dy = dy0 + sh[1];
                const double dz = dz0 + sh[2];
                const double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (dist > 1.0e-6 && dist < d_cut)
                {
                    bucket.push_back(dist);
                }
            }
        }
    }

    std::vector<PairShell> shells;
    for (auto& kv : raw_dists)
    {
        const int sa = kv.first.first;
        const int sb = kv.first.second;
        auto& d_arr = kv.second;
        std::sort(d_arr.begin(), d_arr.end());
        std::vector<std::vector<double>> clusters;
        for (double dv : d_arr)
        {
            if (clusters.empty() || (dv - clusters.back().front()) > bin_tol)
            {
                clusters.push_back({dv});
            }
            else
            {
                clusters.back().push_back(dv);
            }
        }
        const int n_keep = std::min(static_cast<int>(clusters.size()), max_shells_per_pair);
        for (int ic = 0; ic < n_keep; ++ic)
        {
            const auto& cl = clusters[ic];
            const double d_rep = std::accumulate(cl.begin(), cl.end(), 0.0) / static_cast<double>(cl.size());
            const double n_occ = static_cast<double>(cl.size());
            PairShell ps;
            ps.sp_a = sa;
            ps.sp_b = sb;
            ps.d = d_rep;
            ps.z_ab = n_occ / static_cast<double>(sp_counts[sa]);
            ps.z_ba = n_occ / static_cast<double>(sp_counts[sb]);
            shells.push_back(ps);
        }
    }
    return shells;
}

// ============================================================================
// Per-species precomputed candidate pool & single-center Coulomb data
// ============================================================================
struct SpeciesData
{
    int type_idx = 0;
    std::string label;
    int nr = 0;
    double r_cut = 0.0;
    int l_max_orb = 0;
    int L_max = 0;
    int n_bessel_eff = 22;

    std::vector<double> r_grid;
    std::vector<double> r_weights;
    // orb_radials[l][zeta][ir]
    std::vector<std::vector<std::vector<double>>> orb_radials;
    std::vector<std::vector<UniformCubicSpline>> orb_splines;
    // orb_index: list of (l, zeta, m)
    std::vector<std::tuple<int, int, int>> orb_index;
    int n_orb = 0;

    // Candidate pool per l: b_mat[l] is (nr x nq_l)
    std::vector<DenseMat> b_mat;
    // k-space transforms: b_hat[l] is (n_k x nq_l)
    std::vector<DenseMat> b_hat;
    // Single-center Coulomb matrix V_l[l] is (nq_l x nq_l)
    std::vector<DenseMat> V_l;
    // Potential splines & multipoles: v_splines[l][q], M_moments[l][q]
    std::vector<std::vector<UniformCubicSpline>> v_splines;
    std::vector<std::vector<double>> M_moments;

    // Flat pool indexing: idx_lm[l][m + l] = vector of flat indices (size nq_l)
    std::vector<std::vector<std::vector<int>>> idx_lm;
    // idx_m[m + L_max] = flat indices for magnetic quantum number m
    std::vector<std::vector<int>> idx_m;
    int n_pool = 0;
    DenseMat V_self;

    void init(int T,
              const std::string& lbl,
              const std::vector<std::vector<Numerical_Orbital_Lm>>& lcao_T,
              int L_cap,
              int n_bessel,
              double tau1,
              const std::vector<double>& k_grid,
              const std::vector<double>& k_weights)
    {
        type_idx = T;
        label = lbl;
        const Numerical_Orbital_Lm& ref = lcao_T[0][0];
        nr = ref.getNr();
        r_grid.resize(nr);
        for (int ir = 0; ir < nr; ++ir)
        {
            r_grid[ir] = ref.getRadial(ir);
        }
        r_cut = r_grid.back();
        r_weights = radial_simpson_weights(r_grid);

        l_max_orb = static_cast<int>(lcao_T.size()) - 1;
        L_max = L_cap;

        orb_radials.resize(l_max_orb + 1);
        orb_splines.resize(l_max_orb + 1);
        for (int l = 0; l <= l_max_orb; ++l)
        {
            const int nzeta = static_cast<int>(lcao_T[l].size());
            orb_radials[l].resize(nzeta);
            orb_splines[l].resize(nzeta);
            for (int z = 0; z < nzeta; ++z)
            {
                orb_radials[l][z].resize(nr);
                for (int ir = 0; ir < nr; ++ir)
                {
                    orb_radials[l][z][ir] = lcao_T[l][z].getPsi(ir);
                }
                orb_splines[l][z].build(r_grid, orb_radials[l][z]);
                for (int m = -l; m <= l; ++m)
                {
                    orb_index.emplace_back(l, z, m);
                }
            }
        }
        n_orb = static_cast<int>(orb_index.size());

        // Resolve per-species spherical Bessel candidate count (0 = auto by r_cut so k_max >= 12.5 bohr^-1)
        n_bessel_eff = (n_bessel > 0)
            ? n_bessel
            : std::max(22, std::min(60, static_cast<int>(std::ceil(12.5 * r_cut / kPi))));

        // Precompute spherical Bessel zeros for l = 0..L_max
        std::vector<double> all_zeros(static_cast<std::size_t>(L_max + 1) * n_bessel_eff, 0.0);
        ModuleBase::Sphbes::sphbes_zeros(L_max, n_bessel_eff, all_zeros.data(), true);

        const int nk = static_cast<int>(k_grid.size());
        b_mat.resize(L_max + 1);
        b_hat.resize(L_max + 1);
        V_l.resize(L_max + 1);
        v_splines.resize(L_max + 1);
        M_moments.resize(L_max + 1);

        for (int l = 0; l <= L_max; ++l)
        {
            std::vector<std::vector<double>> cand;

            // 1. On-site AO product overlap-PCA candidates (for l <= 2*l_max_orb)
            if (l <= 2 * l_max_orb)
            {
                std::vector<std::vector<double>> prods;
                for (int l1 = 0; l1 <= l_max_orb; ++l1)
                {
                    for (int z1 = 0; z1 < static_cast<int>(orb_radials[l1].size()); ++z1)
                    {
                        for (int l2 = l1; l2 <= l_max_orb; ++l2)
                        {
                            if (l < std::abs(l1 - l2) || l > l1 + l2 || ((l + l1 + l2) % 2 != 0))
                            {
                                continue;
                            }
                            const int z2_start = (l2 == l1) ? z1 : 0;
                            for (int z2 = z2_start; z2 < static_cast<int>(orb_radials[l2].size()); ++z2)
                            {
                                std::vector<double> p(nr, 0.0);
                                double n2 = 0.0;
                                for (int ir = 0; ir < nr; ++ir)
                                {
                                    p[ir] = orb_radials[l1][z1][ir] * orb_radials[l2][z2][ir];
                                    n2 += r_weights[ir] * p[ir] * p[ir];
                                }
                                if (n2 > 1.0e-18)
                                {
                                    const double inv = 1.0 / std::sqrt(n2);
                                    for (int ir = 0; ir < nr; ++ir)
                                    {
                                        p[ir] *= inv;
                                    }
                                    prods.push_back(std::move(p));
                                }
                            }
                        }
                    }
                }
                const int np = static_cast<int>(prods.size());
                if (np > 0)
                {
                    DenseMat S_prod(np, np, 0.0);
                    for (int i = 0; i < np; ++i)
                    {
                        for (int j = i; j < np; ++j)
                        {
                            double s = 0.0;
                            for (int ir = 0; ir < nr; ++ir)
                            {
                                s += r_weights[ir] * prods[i][ir] * prods[j][ir];
                            }
                            S_prod(i, j) = s;
                            S_prod(j, i) = s;
                        }
                    }
                    std::vector<double> ev;
                    sym_eigh(S_prod, ev);
                    const double ev_max = ev.back();
                    for (int k = np - 1; k >= 0; --k)
                    {
                        if (ev[k] <= 1.0e-4 * ev_max)
                        {
                            break;
                        }
                        std::vector<double> f(nr, 0.0);
                        for (int i = 0; i < np; ++i)
                        {
                            const double c = S_prod(i, k);
                            for (int ir = 0; ir < nr; ++ir)
                            {
                                f[ir] += c * prods[i][ir];
                            }
                        }
                        double n2 = 0.0;
                        for (int ir = 0; ir < nr; ++ir)
                        {
                            n2 += r_weights[ir] * f[ir] * f[ir];
                        }
                        if (n2 > 1.0e-16)
                        {
                            const double inv = 1.0 / std::sqrt(n2);
                            for (int ir = 0; ir < nr; ++ir)
                            {
                                f[ir] *= inv;
                            }
                            f[nr - 1] = 0.0;
                            cand.push_back(std::move(f));
                        }
                    }
                }
            }

            // 2. Truncated spherical Bessel functions j_l(q_{l,alpha} * r)
            for (int alpha = 0; alpha < n_bessel_eff; ++alpha)
            {
                const double q = all_zeros[static_cast<std::size_t>(l) * n_bessel_eff + alpha] / r_cut;
                std::vector<double> f(nr, 0.0);
                ModuleBase::Sphbes::sphbesj(nr, r_grid.data(), q, l, f.data());
                f[nr - 1] = 0.0;
                double n2 = 0.0;
                for (int ir = 0; ir < nr; ++ir)
                {
                    n2 += r_weights[ir] * f[ir] * f[ir];
                }
                if (n2 > 1.0e-18)
                {
                    const double inv = 1.0 / std::sqrt(n2);
                    for (int ir = 0; ir < nr; ++ir)
                    {
                        f[ir] *= inv;
                    }
                    cand.push_back(std::move(f));
                }
            }

            const int n_cand = static_cast<int>(cand.size());
            if (n_cand == 0)
            {
                b_mat[l] = DenseMat(nr, 0);
                b_hat[l] = DenseMat(nk, 0);
                V_l[l] = DenseMat(0, 0);
                continue;
            }

            // Build J_mat (nk x nr) with r_weights folded in
            DenseMat J_mat(nk, nr, 0.0);
            std::vector<double> jl_buf(nr);
            for (int ik = 0; ik < nk; ++ik)
            {
                ModuleBase::Sphbes::sphbesj(nr, r_grid.data(), k_grid[ik], l, jl_buf.data());
                for (int ir = 0; ir < nr; ++ir)
                {
                    J_mat(ik, ir) = jl_buf[ir] * r_weights[ir];
                }
            }

            DenseMat B_cand(nr, n_cand, 0.0);
            for (int q = 0; q < n_cand; ++q)
            {
                for (int ir = 0; ir < nr; ++ir)
                {
                    B_cand(ir, q) = cand[q][ir];
                }
            }
            DenseMat Bh_cand = matmul(J_mat, false, B_cand, false);
            DenseMat Bh_w = Bh_cand;
            for (int q = 0; q < n_cand; ++q)
            {
                for (int ik = 0; ik < nk; ++ik)
                {
                    Bh_w(ik, q) *= k_weights[ik];
                }
            }
            DenseMat V_cand = matmul(Bh_cand, true, Bh_w, false, 8.0);
            for (int i = 0; i < n_cand; ++i)
            {
                for (int j = i + 1; j < n_cand; ++j)
                {
                    const double v = 0.5 * (V_cand(i, j) + V_cand(j, i));
                    V_cand(i, j) = v;
                    V_cand(j, i) = v;
                }
            }

            // Pivoted Cholesky #1 redundancy removal
            const std::vector<int> piv = pivoted_cholesky_indices(V_cand, tau1);
            const int nq = static_cast<int>(piv.size());
            b_mat[l] = DenseMat(nr, nq, 0.0);
            b_hat[l] = DenseMat(nk, nq, 0.0);
            V_l[l] = DenseMat(nq, nq, 0.0);
            v_splines[l].resize(nq);
            M_moments[l].assign(nq, 0.0);

            for (int q = 0; q < nq; ++q)
            {
                const int src = piv[q];
                std::vector<double> bq(nr);
                for (int ir = 0; ir < nr; ++ir)
                {
                    bq[ir] = B_cand(ir, src);
                    b_mat[l](ir, q) = bq[ir];
                }
                for (int ik = 0; ik < nk; ++ik)
                {
                    b_hat[l](ik, q) = Bh_cand(ik, src);
                }
                for (int qp = 0; qp < nq; ++qp)
                {
                    V_l[l](q, qp) = V_cand(src, piv[qp]);
                }
                std::vector<double> vq;
                double Ml = 0.0;
                radial_coulomb_potential(l, bq, r_grid, vq, Ml);
                M_moments[l][q] = Ml;
                v_splines[l][q].build(r_grid, vq);
            }
        }

        // Build flat pool indices
        idx_lm.resize(L_max + 1);
        idx_m.assign(2 * L_max + 1, {});
        int cur = 0;
        for (int l = 0; l <= L_max; ++l)
        {
            idx_lm[l].resize(2 * l + 1);
            const int nq = b_mat[l].ncol;
            for (int m = -l; m <= l; ++m)
            {
                auto& vec = idx_lm[l][m + l];
                vec.resize(nq);
                for (int q = 0; q < nq; ++q)
                {
                    vec[q] = cur;
                    idx_m[m + L_max].push_back(cur);
                    ++cur;
                }
            }
        }
        n_pool = cur;

        // Build block-diagonal V_self
        V_self = DenseMat(n_pool, n_pool, 0.0);
        for (int l = 0; l <= L_max; ++l)
        {
            const int nq = V_l[l].nrow;
            if (nq == 0)
            {
                continue;
            }
            for (int m = -l; m <= l; ++m)
            {
                const auto& idx = idx_lm[l][m + l];
                for (int i = 0; i < nq; ++i)
                {
                    for (int j = 0; j < nq; ++j)
                    {
                        V_self(idx[i], idx[j]) = V_l[l](i, j);
                    }
                }
            }
        }
    }

    inline double eval_pot_radial(int l, int q, double r) const
    {
        if (r <= r_cut)
        {
            return v_splines[l][q].eval(r);
        }
        return (4.0 * kPi / static_cast<double>(2 * l + 1)) * M_moments[l][q] / std::pow(r, l + 1);
    }

    inline double eval_orb_radial(int l, int z, double r) const
    {
        return (r < r_cut) ? orb_splines[l][z].eval(r) : 0.0;
    }
};

// ============================================================================
// Single-center & Heteronuclear Two-Center Coulomb Engine
// ============================================================================
DenseMat build_V_AB_kspace(const SpeciesData& spA,
                           const SpeciesData& spB,
                           double d,
                           const std::vector<double>& k_grid,
                           const std::vector<double>& k_weights)
{
    DenseMat V_AB(spA.n_pool, spB.n_pool, 0.0);
    const int nk = static_cast<int>(k_grid.size());
    const int L_top = spA.L_max + spB.L_max;

    // Precompute j_L(k * d) * k_weights
    std::vector<std::vector<double>> jLw(L_top + 1, std::vector<double>(nk, 0.0));
    for (int L = 0; L <= L_top; ++L)
    {
        ModuleBase::Sphbes::sphbesj(nk, k_grid.data(), d, L, jLw[L].data());
        for (int ik = 0; ik < nk; ++ik)
        {
            jLw[L][ik] *= k_weights[ik];
        }
    }

    for (int l1 = 0; l1 <= spA.L_max; ++l1)
    {
        const int n1 = spA.b_mat[l1].ncol;
        if (n1 == 0)
        {
            continue;
        }
        for (int l2 = 0; l2 <= spB.L_max; ++l2)
        {
            const int n2 = spB.b_mat[l2].ncol;
            if (n2 == 0)
            {
                continue;
            }
            for (int L = std::abs(l1 - l2); L <= l1 + l2; L += 2)
            {
                const int half_exp = (l1 - l2 - L) / 2;
                const double phase = (half_exp % 2 == 0) ? 1.0 : -1.0;
                const double c_L = std::sqrt(4.0 * kPi * (2 * L + 1)) * phase;

                DenseMat Bh1_w = spA.b_hat[l1];
                for (int q = 0; q < n1; ++q)
                {
                    for (int ik = 0; ik < nk; ++ik)
                    {
                        Bh1_w(ik, q) *= jLw[L][ik];
                    }
                }
                DenseMat rad_mat = matmul(Bh1_w, true, spB.b_hat[l2], false, 8.0);
                const int m_lim = std::min(l1, l2);
                for (int m = -m_lim; m <= m_lim; ++m)
                {
                    const double g_val = gaunt_L0_val(L, l1, l2, std::abs(m));
                    if (g_val == 0.0)
                    {
                        continue;
                    }
                    const double scale = c_L * g_val;
                    const auto& i1 = spA.idx_lm[l1][m + l1];
                    const auto& i2 = spB.idx_lm[l2][m + l2];
                    for (int q2 = 0; q2 < n2; ++q2)
                    {
                        for (int q1 = 0; q1 < n1; ++q1)
                        {
                            V_AB(i1[q1], i2[q2]) += scale * rad_mat(q1, q2);
                        }
                    }
                }
            }
        }
    }
    return V_AB;
}

DenseMat solve_single_center_d0(const SpeciesData& sp,
                                const std::vector<double>& k_grid,
                                const std::vector<double>& k_weights)
{
    const int nk = static_cast<int>(k_grid.size());
    const int n_pairs = sp.n_orb * sp.n_orb;
    DenseMat A_A(sp.n_pool, n_pairs, 0.0);

    // Precompute radial integrals rad_int[(l, l1, z1, l2, z2)] (size nq_l)
    using RadKey = std::tuple<int, int, int, int, int>;
    std::map<RadKey, std::vector<double>> rad_int;
    const int l_top = std::min(sp.L_max, 2 * sp.l_max_orb);
    for (int l = 0; l <= l_top; ++l)
    {
        const int nq = sp.b_mat[l].ncol;
        if (nq == 0)
        {
            continue;
        }
        DenseMat J_mat(nk, sp.nr, 0.0);
        std::vector<double> jl_buf(sp.nr);
        for (int ik = 0; ik < nk; ++ik)
        {
            ModuleBase::Sphbes::sphbesj(sp.nr, sp.r_grid.data(), k_grid[ik], l, jl_buf.data());
            for (int ir = 0; ir < sp.nr; ++ir)
            {
                J_mat(ik, ir) = jl_buf[ir] * sp.r_weights[ir];
            }
        }
        for (int l1 = 0; l1 <= sp.l_max_orb; ++l1)
        {
            for (int l2 = 0; l2 <= sp.l_max_orb; ++l2)
            {
                if (l < std::abs(l1 - l2) || l > l1 + l2 || ((l + l1 + l2) % 2 != 0))
                {
                    continue;
                }
                for (int z1 = 0; z1 < static_cast<int>(sp.orb_radials[l1].size()); ++z1)
                {
                    for (int z2 = 0; z2 < static_cast<int>(sp.orb_radials[l2].size()); ++z2)
                    {
                        DenseMat prod(sp.nr, 1, 0.0);
                        for (int ir = 0; ir < sp.nr; ++ir)
                        {
                            prod(ir, 0) = sp.orb_radials[l1][z1][ir] * sp.orb_radials[l2][z2][ir];
                        }
                        DenseMat p_hat = matmul(J_mat, false, prod, false);
                        for (int ik = 0; ik < nk; ++ik)
                        {
                            p_hat(ik, 0) *= k_weights[ik];
                        }
                        DenseMat rint = matmul(sp.b_hat[l], true, p_hat, false, 8.0);
                        std::vector<double> rv(nq);
                        for (int q = 0; q < nq; ++q)
                        {
                            rv[q] = rint(q, 0);
                        }
                        rad_int[{l, l1, z1, l2, z2}] = std::move(rv);
                    }
                }
            }
        }
    }

    for (int i = 0; i < sp.n_orb; ++i)
    {
        int l1, z1, m1;
        std::tie(l1, z1, m1) = sp.orb_index[i];
        for (int j = 0; j < sp.n_orb; ++j)
        {
            int l2, z2, m2;
            std::tie(l2, z2, m2) = sp.orb_index[j];
            const int col = i * sp.n_orb + j;
            const int l_hi = std::min(sp.L_max, l1 + l2);
            for (int l = std::abs(l1 - l2); l <= l_hi; l += 2)
            {
                auto it = rad_int.find({l, l1, z1, l2, z2});
                if (it == rad_int.end())
                {
                    continue;
                }
                const auto& rint = it->second;
                for (int m = -l; m <= l; ++m)
                {
                    const double g_val = gaunt_real_val(l, m, l1, m1, l2, m2);
                    if (g_val == 0.0)
                    {
                        continue;
                    }
                    const auto& idx = sp.idx_lm[l][m + l];
                    for (std::size_t q = 0; q < idx.size(); ++q)
                    {
                        A_A(idx[q], col) = g_val * rint[q];
                    }
                }
            }
        }
    }

    // Solve per m-block using exact PSD pseudo-inverse (d=0 is unregularized)
    DenseMat C0(sp.n_pool, n_pairs, 0.0);
    for (int m = -sp.L_max; m <= sp.L_max; ++m)
    {
        const auto& blk = sp.idx_m[m + sp.L_max];
        const int nb = static_cast<int>(blk.size());
        if (nb == 0)
        {
            continue;
        }
        DenseMat Vb(nb, nb, 0.0);
        DenseMat Ab(nb, n_pairs, 0.0);
        for (int r = 0; r < nb; ++r)
        {
            for (int c = 0; c < nb; ++c)
            {
                Vb(r, c) = sp.V_self(blk[r], blk[c]);
            }
            for (int c = 0; c < n_pairs; ++c)
            {
                Ab(r, c) = A_A(blk[r], c);
            }
        }
        DenseMat Cb = solve_psd_pinv(Vb, Ab, 1.0e-11);
        for (int r = 0; r < nb; ++r)
        {
            for (int c = 0; c < n_pairs; ++c)
            {
                C0(blk[r], c) = Cb(r, c);
            }
        }
    }
    return C0;
}

DenseMat solve_two_center_shell(const SpeciesData& spA,
                                const SpeciesData& spB,
                                double d,
                                const Config& cfg,
                                const std::vector<double>& k_grid,
                                const std::vector<double>& k_weights)
{
    const int nA = spA.n_pool;
    const int nB = spB.n_pool;
    const int n_pairs = spA.n_orb * spB.n_orb;

    // 1. Exact 1D k-space Talman V_AB(d)
    DenseMat V_AB = build_V_AB_kspace(spA, spB, d, k_grid, k_weights);

    // 2. 2D real-space Gauss-Legendre quadrature for three-center A_A, A_B
    std::vector<double> x0, w0, x_th, w_th;
    gauss_legendre(cfg.n_r_panel, x0, w0);
    gauss_legendre(cfg.n_theta, x_th, w_th);

    std::vector<std::pair<double, double>> panels;
    if (d > 0.05 && d < spA.r_cut - 0.05)
    {
        panels.emplace_back(0.0, d);
        panels.emplace_back(d, spA.r_cut);
    }
    else
    {
        panels.emplace_back(0.0, spA.r_cut);
    }
    std::vector<double> rA_1d, wrA_1d;
    for (const auto& pan : panels)
    {
        const double mid = 0.5 * (pan.first + pan.second);
        const double half = 0.5 * (pan.second - pan.first);
        for (int k = 0; k < cfg.n_r_panel; ++k)
        {
            rA_1d.push_back(mid + half * x0[k]);
            wrA_1d.push_back(half * w0[k]);
        }
    }

    // Collect overlapping lens quadrature points where rB < spB.r_cut
    std::vector<double> rA_m, rB_m, cosA_m, cosB_m, w_m;
    for (std::size_t ir = 0; ir < rA_1d.size(); ++ir)
    {
        const double rA = rA_1d[ir];
        const double wr = wrA_1d[ir] * rA * rA;
        for (int it = 0; it < cfg.n_theta; ++it)
        {
            const double cA = x_th[it];
            const double sA = std::sqrt(std::max(0.0, 1.0 - cA * cA));
            const double zA = rA * cA;
            const double rho = rA * sA;
            const double zB = zA - d;
            const double rB = std::sqrt(rho * rho + zB * zB);
            if (rB < spB.r_cut)
            {
                rA_m.push_back(rA);
                rB_m.push_back(rB);
                cosA_m.push_back(cA);
                cosB_m.push_back(rB > 1.0e-30 ? (zB / rB) : 1.0);
                w_m.push_back(wr * w_th[it]);
            }
        }
    }

    DenseMat A_A(nA, n_pairs, 0.0);
    DenseMat A_B(nB, n_pairs, 0.0);
    const int npts = static_cast<int>(rA_m.size());
    if (npts > 0)
    {
        const int L_max_A = std::max(spA.L_max, spA.l_max_orb);
        const int L_max_B = std::max(spB.L_max, spB.l_max_orb);
        std::vector<std::vector<std::vector<double>>> P_A, P_B;
        compute_all_plm_theta(L_max_A, cosA_m, P_A);
        compute_all_plm_theta(L_max_B, cosB_m, P_B);

        // Pre-evaluate AO radials at quadrature points
        std::vector<std::vector<std::vector<double>>> orbA_rad(spA.l_max_orb + 1);
        for (int l = 0; l <= spA.l_max_orb; ++l)
        {
            orbA_rad[l].resize(spA.orb_radials[l].size(), std::vector<double>(npts));
            for (std::size_t z = 0; z < spA.orb_radials[l].size(); ++z)
            {
                for (int p = 0; p < npts; ++p)
                {
                    orbA_rad[l][z][p] = spA.eval_orb_radial(l, static_cast<int>(z), rA_m[p]);
                }
            }
        }
        std::vector<std::vector<std::vector<double>>> orbB_rad(spB.l_max_orb + 1);
        for (int l = 0; l <= spB.l_max_orb; ++l)
        {
            orbB_rad[l].resize(spB.orb_radials[l].size(), std::vector<double>(npts));
            for (std::size_t z = 0; z < spB.orb_radials[l].size(); ++z)
            {
                for (int p = 0; p < npts; ++p)
                {
                    orbB_rad[l][z][p] = spB.eval_orb_radial(l, static_cast<int>(z), rB_m[p]);
                }
            }
        }

        // Group weighted AO products by (m1, m2)
        std::map<std::pair<int, int>, std::vector<std::pair<int, std::vector<double>>>> pair_by_m1m2;
        for (int i = 0; i < spA.n_orb; ++i)
        {
            int l1, z1, m1;
            std::tie(l1, z1, m1) = spA.orb_index[i];
            const auto& r1 = orbA_rad[l1][z1];
            const auto& p1 = P_A[l1][m1 + l1];
            for (int j = 0; j < spB.n_orb; ++j)
            {
                int l2, z2, m2;
                std::tie(l2, z2, m2) = spB.orb_index[j];
                const auto& r2 = orbB_rad[l2][z2];
                const auto& p2 = P_B[l2][m2 + l2];
                std::vector<double> prod(npts);
                for (int p = 0; p < npts; ++p)
                {
                    prod[p] = r1[p] * p1[p] * r2[p] * p2[p] * w_m[p];
                }
                pair_by_m1m2[{m1, m2}].emplace_back(i * spB.n_orb + j, std::move(prod));
            }
        }

        // Pre-evaluate radial potentials at quadrature points
        std::vector<std::vector<std::vector<double>>> vA_m(spA.L_max + 1), vB_m(spB.L_max + 1);
        for (int l = 0; l <= spA.L_max; ++l)
        {
            const int nq = spA.b_mat[l].ncol;
            vA_m[l].resize(nq, std::vector<double>(npts));
            for (int q = 0; q < nq; ++q)
            {
                for (int p = 0; p < npts; ++p)
                {
                    vA_m[l][q][p] = spA.eval_pot_radial(l, q, rA_m[p]);
                }
            }
        }
        for (int l = 0; l <= spB.L_max; ++l)
        {
            const int nq = spB.b_mat[l].ncol;
            vB_m[l].resize(nq, std::vector<double>(npts));
            for (int q = 0; q < nq; ++q)
            {
                for (int p = 0; p < npts; ++p)
                {
                    vB_m[l][q][p] = spB.eval_pot_radial(l, q, rB_m[p]);
                }
            }
        }

        const int m_top = std::max(spA.L_max, spB.L_max);
        for (int m = -m_top; m <= m_top; ++m)
        {
            std::vector<int> coupled_cols;
            std::vector<std::vector<double>> coupled_prods;
            for (const auto& kv : pair_by_m1m2)
            {
                const double iphi = phi_triple_integral(m, kv.first.first, kv.first.second);
                if (iphi == 0.0)
                {
                    continue;
                }
                for (const auto& item : kv.second)
                {
                    coupled_cols.push_back(item.first);
                    std::vector<double> scaled(npts);
                    for (int p = 0; p < npts; ++p)
                    {
                        scaled[p] = iphi * item.second[p];
                    }
                    coupled_prods.push_back(std::move(scaled));
                }
            }
            const int nc = static_cast<int>(coupled_cols.size());
            if (nc == 0)
            {
                continue;
            }
            DenseMat P_mat(npts, nc, 0.0);
            for (int c = 0; c < nc; ++c)
            {
                for (int p = 0; p < npts; ++p)
                {
                    P_mat(p, c) = coupled_prods[c][p];
                }
            }

            if (std::abs(m) <= spA.L_max)
            {
                std::vector<int> idx_m_A;
                for (int l = std::abs(m); l <= spA.L_max; ++l)
                {
                    const auto& idx = spA.idx_lm[l][m + l];
                    idx_m_A.insert(idx_m_A.end(), idx.begin(), idx.end());
                }
                const int nrA = static_cast<int>(idx_m_A.size());
                if (nrA > 0)
                {
                    DenseMat VA(nrA, npts, 0.0);
                    int row = 0;
                    for (int l = std::abs(m); l <= spA.L_max; ++l)
                    {
                        const int nq = spA.b_mat[l].ncol;
                        const auto& pAm = P_A[l][m + l];
                        for (int q = 0; q < nq; ++q)
                        {
                            for (int p = 0; p < npts; ++p)
                            {
                                VA(row, p) = vA_m[l][q][p] * pAm[p];
                            }
                            ++row;
                        }
                    }
                    DenseMat resA = matmul(VA, false, P_mat, false);
                    for (int c = 0; c < nc; ++c)
                    {
                        const int col = coupled_cols[c];
                        for (int r = 0; r < nrA; ++r)
                        {
                            A_A(idx_m_A[r], col) = resA(r, c);
                        }
                    }
                }
            }

            if (std::abs(m) <= spB.L_max)
            {
                std::vector<int> idx_m_B;
                for (int l = std::abs(m); l <= spB.L_max; ++l)
                {
                    const auto& idx = spB.idx_lm[l][m + l];
                    idx_m_B.insert(idx_m_B.end(), idx.begin(), idx.end());
                }
                const int nrB = static_cast<int>(idx_m_B.size());
                if (nrB > 0)
                {
                    DenseMat VB(nrB, npts, 0.0);
                    int row = 0;
                    for (int l = std::abs(m); l <= spB.L_max; ++l)
                    {
                        const int nq = spB.b_mat[l].ncol;
                        const auto& pBm = P_B[l][m + l];
                        for (int q = 0; q < nq; ++q)
                        {
                            for (int p = 0; p < npts; ++p)
                            {
                                VB(row, p) = vB_m[l][q][p] * pBm[p];
                            }
                            ++row;
                        }
                    }
                    DenseMat resB = matmul(VB, false, P_mat, false);
                    for (int c = 0; c < nc; ++c)
                    {
                        const int col = coupled_cols[c];
                        for (int r = 0; r < nrB; ++r)
                        {
                            A_B(idx_m_B[r], col) = resB(r, c);
                        }
                    }
                }
            }
        }
    }

    // 3. Solve regularized two-center Coulomb system per axial m-block
    //    (V_pool + eta * diag(V_AA, V_BB)) C = A
    DenseMat C_pool(nA + nB, n_pairs, 0.0);
    const int m_top = std::max(spA.L_max, spB.L_max);
    for (int m = -m_top; m <= m_top; ++m)
    {
        std::vector<int> idxA, idxB;
        if (std::abs(m) <= spA.L_max)
        {
            idxA = spA.idx_m[m + spA.L_max];
        }
        if (std::abs(m) <= spB.L_max)
        {
            idxB = spB.idx_m[m + spB.L_max];
        }
        const int na = static_cast<int>(idxA.size());
        const int nb = static_cast<int>(idxB.size());
        const int ntot = na + nb;
        if (ntot == 0)
        {
            continue;
        }
        DenseMat Vb(ntot, ntot, 0.0);
        DenseMat Ab(ntot, n_pairs, 0.0);
        const double diag_scale = 1.0 + cfg.eta;
        for (int i = 0; i < na; ++i)
        {
            for (int j = 0; j < na; ++j)
            {
                Vb(i, j) = diag_scale * spA.V_self(idxA[i], idxA[j]);
            }
            for (int j = 0; j < nb; ++j)
            {
                const double v = V_AB(idxA[i], idxB[j]);
                Vb(i, na + j) = v;
                Vb(na + j, i) = v;
            }
            for (int c = 0; c < n_pairs; ++c)
            {
                Ab(i, c) = A_A(idxA[i], c);
            }
        }
        for (int i = 0; i < nb; ++i)
        {
            for (int j = 0; j < nb; ++j)
            {
                Vb(na + i, na + j) = diag_scale * spB.V_self(idxB[i], idxB[j]);
            }
            for (int c = 0; c < n_pairs; ++c)
            {
                Ab(na + i, c) = A_B(idxB[i], c);
            }
        }

        DenseMat Cb = solve_spd(Vb, Ab);
        for (int i = 0; i < na; ++i)
        {
            for (int c = 0; c < n_pairs; ++c)
            {
                C_pool(idxA[i], c) = Cb(i, c);
            }
        }
        for (int i = 0; i < nb; ++i)
        {
            for (int c = 0; c < n_pairs; ++c)
            {
                C_pool(nA + idxB[i], c) = Cb(na + i, c);
            }
        }
    }
    return C_pool;
}

// ============================================================================
// Single-center Coulomb-metric compression + Lowdin L2 orthonormalization
// ============================================================================
void compress_species(const SpeciesData& sp,
                      const std::vector<DenseMat>& M_accum,
                      const Config& cfg,
                      std::vector<std::vector<std::vector<double>>>& psis_T,
                      int& total_ang_out)
{
    struct Mode
    {
        double lam;
        int l;
        int n;
        std::vector<double> x;
    };
    std::vector<Mode> all_modes;

    for (int l = 0; l <= sp.L_max; ++l)
    {
        const int nq = sp.V_l[l].nrow;
        if (nq == 0)
        {
            continue;
        }
        DenseMat U_v = sp.V_l[l];
        std::vector<double> ev_v;
        sym_eigh(U_v, ev_v);
        DenseMat U_vh = U_v;
        DenseMat U_vih = U_v;
        for (int j = 0; j < nq; ++j)
        {
            const double sq = std::sqrt(std::max(ev_v[j], 1.0e-30));
            const double isq = 1.0 / sq;
            for (int i = 0; i < nq; ++i)
            {
                U_vh(i, j) *= sq;
                U_vih(i, j) *= isq;
            }
        }
        DenseMat V_half = matmul(U_vh, false, U_v, true);
        DenseMat V_inv_half = matmul(U_vih, false, U_v, true);
        DenseMat K_mat = matmul(matmul(V_half, false, M_accum[l], false), false, V_half, false);
        std::vector<double> lam;
        sym_eigh(K_mat, lam);
        // Descending order
        DenseMat Y_desc(nq, nq, 0.0);
        for (int k = 0; k < nq; ++k)
        {
            const int src = nq - 1 - k;
            for (int i = 0; i < nq; ++i)
            {
                Y_desc(i, k) = K_mat(i, src);
            }
        }
        DenseMat X = matmul(V_inv_half, false, Y_desc, false);
        for (int k = 0; k < nq; ++k)
        {
            Mode md;
            md.lam = std::max(lam[nq - 1 - k], 0.0);
            md.l = l;
            md.n = k;
            md.x.resize(nq);
            for (int i = 0; i < nq; ++i)
            {
                md.x[i] = X(i, k);
            }
            all_modes.push_back(std::move(md));
        }
    }

    std::vector<std::vector<std::vector<double>>> selected(sp.L_max + 1);
    std::set<std::pair<int, int>> picked;
    total_ang_out = 0;

    // Adaptive l=0 floor: min(cfg.min_s, N_pool_s)
    if (cfg.min_s > 0)
    {
        std::vector<const Mode*> cand0;
        for (const auto& md : all_modes)
        {
            if (md.l == 0)
            {
                cand0.push_back(&md);
            }
        }
        std::sort(cand0.begin(), cand0.end(), [](const Mode* a, const Mode* b) { return a->lam > b->lam; });
        const int k_s = std::min(cfg.min_s, static_cast<int>(cand0.size()));
        for (int i = 0; i < k_s; ++i)
        {
            selected[0].push_back(cand0[i]->x);
            picked.insert({0, cand0[i]->n});
            total_ang_out += 1;
        }
    }

    std::sort(all_modes.begin(), all_modes.end(), [](const Mode& a, const Mode& b) { return a.lam > b.lam; });
    for (const auto& md : all_modes)
    {
        if (picked.count({md.l, md.n}))
        {
            continue;
        }
        if (md.lam >= cfg.eps_cut)
        {
            selected[md.l].push_back(md.x);
            picked.insert({md.l, md.n});
            total_ang_out += (2 * md.l + 1);
        }
    }

    // Trim trailing empty L channels so L_eff is determined automatically by eps_cut
    int L_eff = 0;
    for (int l = sp.L_max; l >= 0; --l)
    {
        if (!selected[l].empty())
        {
            L_eff = l;
            break;
        }
    }

    psis_T.assign(L_eff + 1, {});
    for (int l = 0; l <= L_eff; ++l)
    {
        const int k_sel = static_cast<int>(selected[l].size());
        if (k_sel == 0)
        {
            continue;
        }
        const int nq = sp.b_mat[l].ncol;
        DenseMat X_sel(nq, k_sel, 0.0);
        for (int c = 0; c < k_sel; ++c)
        {
            for (int r = 0; r < nq; ++r)
            {
                X_sel(r, c) = selected[l][c][r];
            }
        }
        DenseMat P_raw = matmul(sp.b_mat[l], false, X_sel, false);
        DenseMat P_w = P_raw;
        for (int c = 0; c < k_sel; ++c)
        {
            for (int ir = 0; ir < sp.nr; ++ir)
            {
                P_w(ir, c) *= sp.r_weights[ir];
            }
        }
        DenseMat S_ovl = matmul(P_raw, true, P_w, false);
        std::vector<double> ev_s;
        sym_eigh(S_ovl, ev_s);
        DenseMat U_s = S_ovl;
        DenseMat U_sih = U_s;
        for (int j = 0; j < k_sel; ++j)
        {
            const double isq = 1.0 / std::sqrt(std::max(ev_s[j], 1.0e-30));
            for (int i = 0; i < k_sel; ++i)
            {
                U_sih(i, j) *= isq;
            }
        }
        DenseMat S_inv_half = matmul(U_sih, false, U_s, true);
        DenseMat P_orth = matmul(P_raw, false, S_inv_half, false);

        psis_T[l].resize(k_sel, std::vector<double>(sp.nr, 0.0));
        for (int c = 0; c < k_sel; ++c)
        {
            for (int ir = 0; ir < sp.nr - 1; ++ir)
            {
                psis_T[l][c][ir] = P_orth(ir, c);
            }
            psis_T[l][c][sp.nr - 1] = 0.0;
        }
    }
}

void write_abfs_file(const std::string& filename,
                     const std::string& label,
                     const std::vector<double>& r_grid,
                     const std::vector<std::vector<std::vector<double>>>& psis_T)
{
    static const char* kOrbNames[] = {
        "Sorbital-->", "Porbital-->", "Dorbital-->", "Forbital-->",
        "Gorbital-->", "Horbital-->", "Iorbital-->", "Jorbital-->",
        "Korbital-->", "Lorbital-->", "Morbital-->", "Norbital-->"
    };
    std::ofstream ofs(filename, std::ios::out | std::ios::trunc);
    if (!ofs.good())
    {
        return;
    }
    const int Lmax = static_cast<int>(psis_T.size()) - 1;
    const double dr = (r_grid.size() > 1) ? (r_grid[1] - r_grid[0]) : 0.01;
    ofs << "---------------------------------------------------------------------------\n";
    ofs << "Element                     " << label << "\n";
    ofs << "Energy Cutoff(Ry)           100\n";
    ofs << "Radius Cutoff(a.u.)         " << std::fixed << std::setprecision(1) << r_grid.back() << "\n";
    ofs << "Lmax                        " << Lmax << "\n";
    for (int l = 0; l <= Lmax && l < 12; ++l)
    {
        ofs << "Number of " << kOrbNames[l] << "       " << psis_T[l].size() << "\n";
    }
    ofs << "---------------------------------------------------------------------------\n";
    ofs << "SUMMARY  END\n\n";
    ofs << "Mesh                        " << r_grid.size() << "\n";
    ofs << "dr                          " << std::fixed << std::setprecision(6) << dr << "\n\n";
    for (int l = 0; l <= Lmax; ++l)
    {
        for (std::size_t n = 0; n < psis_T[l].size(); ++n)
        {
            ofs << "                Type                   L                   N\n";
            ofs << "                   0" << std::setw(20) << l << std::setw(20) << n << "\n";
            ofs << std::scientific << std::setprecision(14);
            for (std::size_t ir = 0; ir < r_grid.size(); ++ir)
            {
                ofs << std::setw(22) << psis_T[l][n][ir];
                if ((ir + 1) % 4 == 0 || ir + 1 == r_grid.size())
                {
                    ofs << "\n";
                }
            }
        }
    }
}

} // namespace

std::vector<std::vector<std::vector<Numerical_Orbital_Lm>>> generate_abfs(
    const UnitCell& ucell,
    const LCAO_Orbitals& orb,
    const std::vector<std::vector<std::vector<Numerical_Orbital_Lm>>>& lcaos,
    const Exx_Info::Exx_Info_RI& info,
    const int mpi_rank,
    const std::string& output_dir,
    std::ostream& log_os,
    const bool cal_force)
{
    ModuleBase::TITLE("ABFs_Construct::OTF_2cLRI", "generate_abfs");
    ModuleBase::timer::tick("OTF_2cLRI", "generate_abfs");

    Config cfg;
    cfg.eps_cut = info.otf_eps_cut;
    cfg.eta = info.otf_eta;
    cfg.w0 = info.otf_w0;
    cfg.lcap = info.otf_lcap;
    cfg.n_bessel = info.otf_nbessel;
    cfg.min_s = info.otf_min_s;
    cfg.bin_tol = info.otf_bin_tol;
    cfg.max_shells = info.otf_max_shells;
    cfg.out_abfs = info.otf_out_abfs;

    const int ntype = static_cast<int>(lcaos.size());
    std::vector<std::vector<std::vector<std::vector<double>>>> all_psis(ntype);

    if (mpi_rank == 0)
    {
        int lmax_orb_global = 0;
        for (int T = 0; T < ntype; ++T)
        {
            lmax_orb_global = std::max(lmax_orb_global, static_cast<int>(lcaos[T].size()) - 1);
        }
        const int L_cap = (cfg.lcap > 0) ? cfg.lcap : std::max(2 * lmax_orb_global + 4, 8);

        // Shared 1D k-space grid for Talman integrals
        std::vector<double> k_grid(cfg.n_k), k_weights(cfg.n_k);
        const double dk = cfg.k_max / static_cast<double>(cfg.n_k - 1);
        for (int ik = 0; ik < cfg.n_k; ++ik)
        {
            k_grid[ik] = ik * dk;
            k_weights[ik] = dk;
        }
        k_weights[0] *= 0.5;
        k_weights[cfg.n_k - 1] *= 0.5;

        std::vector<SpeciesData> sp_data(ntype);
        std::vector<double> rcut_by_type(ntype, 0.0);
        for (int T = 0; T < ntype; ++T)
        {
            sp_data[T].init(T, ucell.atoms[T].label, lcaos[T], L_cap, cfg.n_bessel, cfg.tau1, k_grid, k_weights);
            rcut_by_type[T] = sp_data[T].r_cut;
        }

        const std::vector<PairShell> shells = scan_crystal_shells(ucell, rcut_by_type, cfg.bin_tol, cfg.max_shells);

        // Initialize covariance M_accum[T][l]
        std::vector<std::vector<DenseMat>> M_accum(ntype);
        for (int T = 0; T < ntype; ++T)
        {
            M_accum[T].resize(sp_data[T].L_max + 1);
            for (int l = 0; l <= sp_data[T].L_max; ++l)
            {
                const int nq = sp_data[T].b_mat[l].ncol;
                M_accum[T][l] = DenseMat(nq, nq, 0.0);
            }
        }

        // Accumulate on-site d = 0 with weight w0
        for (int T = 0; T < ntype; ++T)
        {
            const auto& sd = sp_data[T];
            DenseMat C0 = solve_single_center_d0(sd, k_grid, k_weights);
            const double np0 = static_cast<double>(sd.n_orb * sd.n_orb);
            for (int l = 0; l <= sd.L_max; ++l)
            {
                const int nq = sd.b_mat[l].ncol;
                if (nq == 0)
                {
                    continue;
                }
                const double scale = cfg.w0 / (static_cast<double>(2 * l + 1) * np0);
                for (int m = -l; m <= l; ++m)
                {
                    const auto& idx = sd.idx_lm[l][m + l];
                    DenseMat Clm(nq, C0.ncol, 0.0);
                    for (int c = 0; c < C0.ncol; ++c)
                    {
                        for (int q = 0; q < nq; ++q)
                        {
                            Clm(q, c) = C0(idx[q], c);
                        }
                    }
                    DenseMat ccT = matmul(Clm, false, Clm, true, scale);
                    for (int j = 0; j < nq; ++j)
                    {
                        for (int i = 0; i < nq; ++i)
                        {
                            M_accum[T][l](i, j) += ccT(i, j);
                        }
                    }
                }
            }
        }

        // Solve each representative shell (homonuclear & heteronuclear) and accumulate
        for (const auto& sh : shells)
        {
            const auto& sdA = sp_data[sh.sp_a];
            const auto& sdB = sp_data[sh.sp_b];
            DenseMat Cp = solve_two_center_shell(sdA, sdB, sh.d, cfg, k_grid, k_weights);
            const double n_pairs = static_cast<double>(sdA.n_orb * sdB.n_orb);
            const int nA = sdA.n_pool;

            if (sh.sp_a == sh.sp_b)
            {
                for (int l = 0; l <= sdA.L_max; ++l)
                {
                    const int nq = sdA.b_mat[l].ncol;
                    if (nq == 0)
                    {
                        continue;
                    }
                    const double scale = 0.5 * sh.z_ab / (static_cast<double>(2 * l + 1) * n_pairs);
                    for (int m = -l; m <= l; ++m)
                    {
                        const auto& idx = sdA.idx_lm[l][m + l];
                        DenseMat CA(nq, Cp.ncol, 0.0), CB(nq, Cp.ncol, 0.0);
                        for (int c = 0; c < Cp.ncol; ++c)
                        {
                            for (int q = 0; q < nq; ++q)
                            {
                                CA(q, c) = Cp(idx[q], c);
                                CB(q, c) = Cp(nA + idx[q], c);
                            }
                        }
                        DenseMat ccA = matmul(CA, false, CA, true, scale);
                        DenseMat ccB = matmul(CB, false, CB, true, scale);
                        for (int j = 0; j < nq; ++j)
                        {
                            for (int i = 0; i < nq; ++i)
                            {
                                M_accum[sh.sp_a][l](i, j) += ccA(i, j) + ccB(i, j);
                            }
                        }
                    }
                }
            }
            else
            {
                for (int l = 0; l <= sdA.L_max; ++l)
                {
                    const int nq = sdA.b_mat[l].ncol;
                    if (nq == 0)
                    {
                        continue;
                    }
                    const double scale = sh.z_ab / (static_cast<double>(2 * l + 1) * n_pairs);
                    for (int m = -l; m <= l; ++m)
                    {
                        const auto& idx = sdA.idx_lm[l][m + l];
                        DenseMat CA(nq, Cp.ncol, 0.0);
                        for (int c = 0; c < Cp.ncol; ++c)
                        {
                            for (int q = 0; q < nq; ++q)
                            {
                                CA(q, c) = Cp(idx[q], c);
                            }
                        }
                        DenseMat ccA = matmul(CA, false, CA, true, scale);
                        for (int j = 0; j < nq; ++j)
                        {
                            for (int i = 0; i < nq; ++i)
                            {
                                M_accum[sh.sp_a][l](i, j) += ccA(i, j);
                            }
                        }
                    }
                }
                for (int l = 0; l <= sdB.L_max; ++l)
                {
                    const int nq = sdB.b_mat[l].ncol;
                    if (nq == 0)
                    {
                        continue;
                    }
                    const double scale = sh.z_ba / (static_cast<double>(2 * l + 1) * n_pairs);
                    for (int m = -l; m <= l; ++m)
                    {
                        const auto& idx = sdB.idx_lm[l][m + l];
                        DenseMat CB(nq, Cp.ncol, 0.0);
                        for (int c = 0; c < Cp.ncol; ++c)
                        {
                            for (int q = 0; q < nq; ++q)
                            {
                                CB(q, c) = Cp(nA + idx[q], c);
                            }
                        }
                        DenseMat ccB = matmul(CB, false, CB, true, scale);
                        for (int j = 0; j < nq; ++j)
                        {
                            for (int i = 0; i < nq; ++i)
                            {
                                M_accum[sh.sp_b][l](i, j) += ccB(i, j);
                            }
                        }
                    }
                }
            }
        }

        // Compress each species and log summary
        log_os << "\nOn-the-Fly 2c-LRI ABF summary (eps_cut=" << cfg.eps_cut
               << ", eta=" << cfg.eta << ", w0=" << cfg.w0 << ", L_cap=" << L_cap
               << ", shells=" << shells.size() << ")\n";
        std::cout << "\nOn-the-Fly 2c-LRI ABF summary (eps_cut=" << cfg.eps_cut
                  << ", eta=" << cfg.eta << ", w0=" << cfg.w0 << ", L_cap=" << L_cap
                  << ", shells=" << shells.size() << ")" << std::endl;
        for (int T = 0; T < ntype; ++T)
        {
            int n_ang = 0;
            compress_species(sp_data[T], M_accum[T], cfg, all_psis[T], n_ang);
            std::ostringstream ss;
            ss << "  " << sp_data[T].label << ": n_ang=" << n_ang
               << ", L_eff=" << (static_cast<int>(all_psis[T].size()) - 1)
               << ", nbessel=" << sp_data[T].n_bessel_eff << " (";
            for (std::size_t l = 0; l < all_psis[T].size(); ++l)
            {
                if (l > 0) ss << " ";
                ss << all_psis[T][l].size() << "L" << l;
            }
            ss << ")";
            log_os << ss.str() << "\n";
            std::cout << ss.str() << std::endl;
            if (cfg.out_abfs)
            {
                write_abfs_file(output_dir + sp_data[T].label + "_otf_2clri.abfs",
                                sp_data[T].label, sp_data[T].r_grid, all_psis[T]);
            }
        }
    }

#ifdef __MPI
    // Broadcast radial functions from rank 0 to all MPI ranks
    for (int T = 0; T < ntype; ++T)
    {
        int nL = (mpi_rank == 0) ? static_cast<int>(all_psis[T].size()) : 0;
        MPI_Bcast(&nL, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (mpi_rank != 0)
        {
            all_psis[T].resize(nL);
        }
        const int nr = lcaos[T][0][0].getNr();
        for (int l = 0; l < nL; ++l)
        {
            int nN = (mpi_rank == 0) ? static_cast<int>(all_psis[T][l].size()) : 0;
            MPI_Bcast(&nN, 1, MPI_INT, 0, MPI_COMM_WORLD);
            if (mpi_rank != 0)
            {
                all_psis[T][l].assign(nN, std::vector<double>(nr, 0.0));
            }
            for (int n = 0; n < nN; ++n)
            {
                MPI_Bcast(all_psis[T][l][n].data(), nr, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            }
        }
    }
#endif

    // Construct Numerical_Orbital_Lm objects on every rank
    std::vector<std::vector<std::vector<Numerical_Orbital_Lm>>> abfs(ntype);
    for (int T = 0; T < ntype; ++T)
    {
        const Numerical_Orbital_Lm& orb_info = lcaos[T][0][0];
        const int nk = static_cast<int>(orb.get_kmesh() * info.kmesh_times) | 1;
        abfs[T].resize(all_psis[T].size());
        for (std::size_t L = 0; L < all_psis[T].size(); ++L)
        {
            abfs[T][L].resize(all_psis[T][L].size());
            for (std::size_t N = 0; N < all_psis[T][L].size(); ++N)
            {
                abfs[T][L][N].set_orbital_info(
                    orb_info.getLabel(),
                    T,
                    static_cast<int>(L),
                    static_cast<int>(N),
                    orb_info.getNr(),
                    orb_info.getRab(),
                    orb_info.getRadial(),
                    Numerical_Orbital_Lm::Psi_Type::Psi,
                    ModuleBase::GlobalFunc::VECTOR_TO_PTR(all_psis[T][L][N]),
                    nk,
                    orb.get_dk(),
                    orb.get_dr_uniform(),
                    false,
                    true,
                    cal_force);
            }
        }
    }

    ModuleBase::timer::tick("OTF_2cLRI", "generate_abfs");
    return abfs;
}

} // namespace OTF_2cLRI
} // namespace ABFs_Construct
