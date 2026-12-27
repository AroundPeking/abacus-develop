#pragma once

#include <complex>
#include <cstddef>
#include <vector>

namespace hamilt
{
namespace FoldHip
{
// One atom pair of an HContainer: its R blocks are contiguous row-major rows x cols matrices
// starting at element offset of the container's data; row0/col0 place the block in the local
// 2D matrix (column-major, leading dimension nrow); R entries r0 .. r0+nR-1 of the R list.
struct Pair
{
    std::size_t offset;
    int rows;
    int cols;
    int row0;
    int col0;
    int nR;
    int r0;
};

// How unfold() writes X(R): plain or SOC (2x2 spin blocks turned into rho_0, rho_x, rho_y, rho_z
// as module_dm::xyz_to_updown does), keeping the complex value or its real part.
enum class Store
{
    real,
    complex,
    soc_real,
    soc_complex
};

// out[ik * nloc + (col0 + c) * nrow + row0 + r] = sum_R exp(2 pi i k.R) X(R)[r * cols + c] for the
// k points kvec (3 * nk, direct coordinates); elements outside all pairs are zero.
// x holds nnr values, real (x_complex false) or complex.
void fold(const std::vector<Pair>& pairs, const std::vector<int>& R, const void* x, bool x_complex,
          std::size_t nnr, const std::vector<double>& kvec, int nrow, int ncol, std::complex<double>* out);

// X(R)[r * cols + c] = sum_k exp(2 pi i k.R) D_k[(col0 + c) * nrow + row0 + r] for every pair and R,
// D_k = dk[ik] (nrow x ncol, column-major); written as store says into x (nnr values).
void unfold(const std::vector<Pair>& pairs, const std::vector<int>& R, const std::vector<const std::complex<double>*>& dk,
            const std::vector<double>& kvec, int nrow, int ncol, void* x, std::size_t nnr, Store store);

// out[k](lr, lc) = sum_b w_k(b) conj(V_k(rows[lr], b)) V_k(cols[lc], b) for the nk = out.size() matrices
// V_k (n x nb, column-major, consecutive in v), w_k = w + k * nb; out[k] column-major nrow x ncol.
void density(const std::complex<double>* v, const double* w, int n, int nb, const std::vector<int>& rows,
             const std::vector<int>& cols, const std::vector<std::complex<double>*>& out);
} // namespace FoldHip
} // namespace hamilt
