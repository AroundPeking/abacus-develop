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
struct Output
{
    const std::vector<Complex*>* images;
    std::size_t offset;
};

// Empty means the original direct summation is required.
std::vector<std::size_t> permutation(const Mesh& mesh, const std::vector<Point>& points);
bool transform(const Mesh& mesh, const std::vector<std::size_t>& order,
               const std::vector<const std::vector<Complex>*>& dk,
               double spin_factor, const std::vector<Output>& targets);
}
#endif
