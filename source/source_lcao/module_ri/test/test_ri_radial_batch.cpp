#include "source_lcao/module_ri/ri_radial_batch.h"
#include "source_lcao/radial_simpson.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

int main()
{
    double worst = 0.0;
    for (int n : {3, 5, 127, 1001})
    {
        const double dk = 0.025;
        std::vector<double> k(n);
        std::vector<double> product(n);
        std::vector<double> pk(n);
        std::vector<double> lower(n);
        std::vector<double> mid(n);
        std::vector<double> upper(n);
        std::vector<double> values(n);
        std::vector<double> slopes(n);
        for (int l : {0, 1, 2, 7, 12})
        {
            for (int i = 0; i < n; ++i)
            {
                k[i] = i * dk;
                product[i] = std::cos(k[i] - 2.5);
                pk[i] = product[i] * k[i];
                lower[i] = std::sin(5.0 * k[i]);
                mid[i] = std::cos(k[i]);
                upper[i] = std::sin(2.0 * k[i]);
            }
            const double* lo = l == 0 ? nullptr : lower.data();
            RiRadial::pack_row(n, l, k.data(), lo, mid.data(), upper.data(), values.data(), slopes.data());
            double v = 0.0;
            double d = 0.0;
            for (int i = 0; i < n; ++i)
            {
                const double rhs = RiRadial::weight(i, n) * product[i];
                v += values[i] * rhs;
                d += slopes[i] * rhs;
            }
            double vref = 0.0;
            double dref = 0.0;
            RadialSimpson::integrate(n, dk, l, product.data(), pk.data(), lo, mid.data(), upper.data(), vref, dref);
            const double err = std::abs(v * dk / 3 - vref) + std::abs(d * dk / 3 - dref);
            if (!std::isfinite(err) || err > 1e-11)
            {
                return 1;
            }
            worst = std::max(worst, err);
        }
    }
    std::cout << "20 Simpson panel cases, max absolute error sum " << worst << std::endl;
}
