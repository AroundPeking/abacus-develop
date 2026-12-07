#ifndef STERNHEIMER_FE_BASIS_H
#define STERNHEIMER_FE_BASIS_H

// Tensor-product Lagrange basis and Gauss-Legendre quadrature on the
// reference cube [0,1]^3, used by the FE Delta-Sternheimer backend.
//
// The basis is deliberately limited to a structured hexahedral mesh: for a
// periodic slab the response is smooth in-plane and needs resolution only
// along z, so a sheared-parallelogram x graded-z mesh is sufficient and keeps
// the assembly free of external FE dependencies.

#include <array>
#include <vector>

namespace ModuleRI
{
namespace fe
{

// Equispaced nodal Lagrange basis on [0,1].
struct LagrangeBasis1D
{
    explicit LagrangeBasis1D(int order_in);

    int order() const { return order_; }
    int size() const { return order_ + 1; }

    // Value and first derivative of basis function k at xi in [0,1].
    double value(int k, double xi) const;
    double derivative(int k, double xi) const;

  private:
    int order_;
};

// Gauss-Legendre rule on [0,1] with the requested number of points.
struct GaussLegendre1D
{
    explicit GaussLegendre1D(int points_in);

    int size() const { return points_; }
    double point(int i) const { return nodes_[static_cast<std::size_t>(i)]; }
    double weight(int i) const { return weights_[static_cast<std::size_t>(i)]; }

  private:
    int points_;
    std::vector<double> nodes_;
    std::vector<double> weights_;
};

} // namespace fe
} // namespace ModuleRI

#endif
