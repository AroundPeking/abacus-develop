#ifndef HSOLVER_HS_MATRIX_H
#define HSOLVER_HS_MATRIX_H

#include "source_base/matrix_block.h"

#include <vector>

namespace hsolver
{

/**
 * @brief What a direct (dense) eigensolver needs from the generalized
 *        eigenproblem H x = e S x: the matrices H(k) and S(k) themselves.
 *
 * The code that owns the Hamiltonian implements this interface
 * (hamilt::HamiltHSMatrix in source_hamilt/hamilt_hs_adapter.h); HSolverLCAO
 * and Parallel_K2D only ever ask it for the two matrix views.
 */
template <typename T>
class HSMatrix
{
  public:
    virtual ~HSMatrix() = default;

    /// H(k) and S(k) of k point ik as non-owning views. The memory they point
    /// to belongs to the implementer and stays valid until the next call.
    virtual void hs_at_k(const int ik, ModuleBase::MatrixBlock<T>& hk, ModuleBase::MatrixBlock<T>& sk) = 0;

    /// Optional: H(k) and S(k) of the k points iks at once, each in the local layout of hs_at_k
    /// (one block of hs_at_k's size per k, in the order of iks). False when not provided.
    /// With sk_same, the caller still holds the S(k) of iks returned by an earlier call: when it
    /// is unchanged, sk is left empty and *sk_same set to true.
    virtual bool hs_at_ks(const std::vector<int>& iks, std::vector<T>& hk, std::vector<T>& sk,
                          bool* sk_same = nullptr)
    {
        return false;
    }
};

} // namespace hsolver

#endif // HSOLVER_HS_MATRIX_H
