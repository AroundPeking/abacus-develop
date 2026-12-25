#pragma once

#include <cmath>
#include <vector>

namespace RiAngular
{
// One displacement per worker. Store only the geometry-dependent factors,
// never references to a Gaunt table, a unit cell, or orbital data.
class Harmonics
{
  public:
    template <typename Evaluate>
    const std::vector<double>& get(int lmax, double x, double y, double z, double distance, Evaluate evaluate)
    {
        if (lmax > order_ || x != x_ || y != y_ || z != z_ || distance != distance_)
        {
            order_ = -1;
            evaluate(lmax, x, y, z, values_);
            if (distance > 1e-10)
            {
                for (int l = 1; l <= lmax; ++l)
                {
                    const double divisor = std::pow(distance, l);
                    for (int m = 0; m <= 2 * l; ++m)
                    {
                        values_[l * l + m] /= divisor;
                    }
                }
            }
            x_ = x;
            y_ = y;
            z_ = z;
            distance_ = distance;
            order_ = lmax;
        }
        return values_;
    }

  private:
    int order_ = -1;
    double x_ = 0;
    double y_ = 0;
    double z_ = 0;
    double distance_ = 0;
    std::vector<double> values_;
};
} // namespace RiAngular
