#ifndef ABACUS_HSOLVER_K_BATCH_CHECK_H
#define ABACUS_HSOLVER_K_BATCH_CHECK_H

#include <complex>

namespace hsolver
{
// Column-major H and S follow the upper-triangle convention. Errors are
// maxima over all retained bands and all entries of C^H S C - I.
struct KBatchError
{
    double relative = 0;
    double orthogonality = 0;
};
KBatchError check_k_eigenpairs(int order, int bands, const std::complex<double>* h,
                               const std::complex<double>* s, const std::complex<double>* c,
                               const double* eigenvalues);
}
#endif
