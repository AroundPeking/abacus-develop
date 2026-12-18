#ifndef ABACUS_HSOLVER_K_BATCH_H
#define ABACUS_HSOLVER_K_BATCH_H

#include "source_psi/psi.h"
#include <complex>

template <typename T> class Parallel_K2D;
namespace ModuleBase
{
class matrix;
}
namespace hsolver
{
template <typename T> class HSMatrix;

// Only complex, replicated, one-rank k pools can enter this path.
template <typename T, typename Wave>
bool try_k_batch(Parallel_K2D<T>&, HSMatrix<T>&, Wave&, ModuleBase::matrix&, int, int)
{
    return false;
}

bool try_k_batch(Parallel_K2D<std::complex<double>>& layout,
                 HSMatrix<std::complex<double>>& matrices,
                 psi::Psi<std::complex<double>>& wave,
                 ModuleBase::matrix& energies,
                 int order,
                 int bands);
}
#endif
