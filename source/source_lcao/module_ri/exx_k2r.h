#ifndef ABACUS_EXX_K2R_H
#define ABACUS_EXX_K2R_H

#include <array>
#include <complex>
#include <vector>

namespace ExxK2R
{
using Complex = std::complex<double>;
using Mesh = std::array<int, 3>;
using Point = std::array<double, 3>;

// Each local AO pair writes to one element in each of its image blocks.
// The caller owns the storage. Images follow centered BvK order, z fastest.
template <typename Tdata>
struct Output
{
    const std::vector<Tdata*>* images;
    std::size_t offset;
};

// Empty means the original direct summation is required.
std::vector<std::size_t> permutation(const Mesh& mesh, const std::vector<Point>& points);
// Tdata is Complex or double. A real D(R) is the real part of the sum over k, as in the
// direct summation; it is written block by block without a complex copy of D(R).
template <typename Tdata>
bool transform(const Mesh& mesh, const std::vector<std::size_t>& order,
               const std::vector<const std::vector<Complex>*>& dk,
               double spin_factor, const std::vector<Output<Tdata>>& targets);
}
#endif
