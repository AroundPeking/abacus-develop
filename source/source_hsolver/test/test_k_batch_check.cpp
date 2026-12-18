#include "source_hsolver/k_batch_check.h"
#include <cmath>
#include <complex>
#include <iostream>
#include <limits>

int main()
{
    using Z = std::complex<double>;
    const Z invalid(std::numeric_limits<double>::quiet_NaN(), 0);
    const Z h[] = {4., invalid, Z(0., 2.), 4.};
    const Z s[] = {2., invalid, 0., 2.};
    Z c[] = {Z(0., -0.5), 0.5, Z(0., 0.5), 0.5};
    double w[] = {1., 3.};
    const auto both = hsolver::check_k_eigenpairs(2, 2, h, s, c, w);
    if (!(both.relative < 1.e-14 && both.orthogonality < 1.e-14)) return 1;
    w[1] = 2.;
    const auto partial = hsolver::check_k_eigenpairs(2, 1, h, s, c, w);
    if (!(partial.relative < 1.e-14 && partial.orthogonality < 1.e-14)) return 2;
    if (!(hsolver::check_k_eigenpairs(2, 2, h, s, c, w).relative > 0.1)) return 3;
    c[0] *= 2.;
    c[1] *= 2.;
    if (!(hsolver::check_k_eigenpairs(2, 1, h, s, c, w).orthogonality > 2.)) return 4;
    c[0] = invalid;
    if (std::isfinite(hsolver::check_k_eigenpairs(2, 1, h, s, c, w).relative)) return 5;
    std::cout << "Five complex generalized eigenpair checks passed.\n";
    return 0;
}
