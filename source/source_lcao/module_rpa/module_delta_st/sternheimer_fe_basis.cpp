#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_basis.h"

#include <cmath>
#include <stdexcept>

namespace ModuleRI
{
namespace fe
{

LagrangeBasis1D::LagrangeBasis1D(int order_in) : order_(order_in)
{
    if (order_ < 1 || order_ > 6)
    {
        throw std::invalid_argument("LagrangeBasis1D order must be in [1,6].");
    }
}

double LagrangeBasis1D::value(int k, double xi) const
{
    if (k < 0 || k > order_)
    {
        throw std::out_of_range("LagrangeBasis1D::value index out of range.");
    }
    const double h = 1.0 / static_cast<double>(order_);
    const double xk = static_cast<double>(k) * h;
    double value = 1.0;
    for (int m = 0; m <= order_; ++m)
    {
        if (m == k) { continue; }
        const double xm = static_cast<double>(m) * h;
        value *= (xi - xm) / (xk - xm);
    }
    return value;
}

double LagrangeBasis1D::derivative(int k, double xi) const
{
    if (k < 0 || k > order_)
    {
        throw std::out_of_range("LagrangeBasis1D::derivative index out of range.");
    }
    const double h = 1.0 / static_cast<double>(order_);
    const double xk = static_cast<double>(k) * h;
    double derivative = 0.0;
    for (int m = 0; m <= order_; ++m)
    {
        if (m == k) { continue; }
        const double xm = static_cast<double>(m) * h;
        // Product over all nodes except k and m.
        double term = 1.0 / (xk - xm);
        for (int l = 0; l <= order_; ++l)
        {
            if (l == k || l == m) { continue; }
            const double xl = static_cast<double>(l) * h;
            term *= (xi - xl) / (xk - xl);
        }
        derivative += term;
    }
    return derivative;
}

GaussLegendre1D::GaussLegendre1D(int points_in) : points_(points_in)
{
    if (points_ != 2 && points_ != 3 && points_ != 4 && points_ != 5 && points_ != 6
        && points_ != 7 && points_ != 9)
    {
        throw std::invalid_argument("GaussLegendre1D supports 2, 3, 4, 5, 6, 7, or 9 points.");
    }
    // Standard rules on [-1,1], mapped to [0,1].
    static const double x2[2] = {-0.57735026918962576451, 0.57735026918962576451};
    static const double w2[2] = {1.0, 1.0};
    static const double x3[3] = {-0.77459666924148337704, 0.0, 0.77459666924148337704};
    static const double w3[3] = {0.55555555555555555556, 0.88888888888888888889,
                                 0.55555555555555555556};
    static const double x4[4] = {-0.86113631159405257522, -0.33998104358485626480,
                                 0.33998104358485626480, 0.86113631159405257522};
    static const double w4[4] = {0.34785484513745385737, 0.65214515486254614263,
                                 0.65214515486254614263, 0.34785484513745385737};
    static const double x5[5] = {-0.90617984593866399280, -0.53846931010568309104,
                                 0.0, 0.53846931010568309104, 0.90617984593866399280};
    static const double w5[5] = {0.23692688505618908751, 0.47862867049936646804,
                                 0.56888888888888888889, 0.47862867049936646804,
                                 0.23692688505618908751};
    static const double x6[6] = {-0.93246951420315202781, -0.66120938646626451366,
                                 -0.23861918608319690863, 0.23861918608319690863,
                                 0.66120938646626451366, 0.93246951420315202781};
    static const double w6[6] = {0.17132449237917034504, 0.36076157304813860757,
                                 0.46791393457269104739, 0.46791393457269104739,
                                 0.36076157304813860757, 0.17132449237917034504};
    static const double x7[7] = {-0.949107912342758486, -0.741531185599394460,
                                 -0.405845151377397184, 0.000000000000000000,
                                 0.405845151377397184, 0.741531185599394460,
                                 0.949107912342758486};
    static const double w7[7] = {0.129484966168869675, 0.279705391489276700,
                                 0.381830050505119034, 0.417959183673469403,
                                 0.381830050505119034, 0.279705391489276700,
                                 0.129484966168869675};
    static const double x9[9] = {-0.968160239507626086, -0.836031107326635881,
                                 -0.613371432700590469, -0.324253423403808916,
                                 0.000000000000000000, 0.324253423403808916,
                                 0.613371432700590469, 0.836031107326635881,
                                 0.968160239507626086};
    static const double w9[9] = {0.081274388361574634, 0.180648160694857562,
                                 0.260610696402935549, 0.312347077040002530,
                                 0.330239355001259782, 0.312347077040002530,
                                 0.260610696402935549, 0.180648160694857562,
                                 0.081274388361574634};
    const double* xs = points_ == 2 ? x2 : points_ == 3 ? x3 : points_ == 4 ? x4
                        : points_ == 5 ? x5 : points_ == 6 ? x6 : points_ == 7 ? x7 : x9;
    const double* ws = points_ == 2 ? w2 : points_ == 3 ? w3 : points_ == 4 ? w4
                        : points_ == 5 ? w5 : points_ == 6 ? w6 : points_ == 7 ? w7 : w9;
    nodes_.resize(static_cast<std::size_t>(points_));
    weights_.resize(static_cast<std::size_t>(points_));
    for (int i = 0; i < points_; ++i)
    {
        nodes_[static_cast<std::size_t>(i)] = 0.5 * (xs[i] + 1.0);
        weights_[static_cast<std::size_t>(i)] = 0.5 * ws[i];
    }
}

} // namespace fe
} // namespace ModuleRI
