#include <algorithm>
#include "source_lcao/radial_simpson.h"
#include "source_base/math_integral.h"
#include <cmath>
#include <iostream>
#include <vector>

int main()
{
    double maximum = 0.0;
    for (int n : {3, 5, 17, 101, 1001, 4097})
    {
        for (int l : {0, 1, 2, 5, 8, 12})
        {
            std::vector<double> p(n);
            std::vector<double> pk(n);
            std::vector<double> lo(n);
            std::vector<double> mid(n);
            std::vector<double> hi(n);
            std::vector<double> v(n);
            std::vector<double> d(n);
            const double dk = 0.013;
            for (int i = 0; i < n; ++i)
            {
                const double k = i * dk;
                p[i] = std::cos(k + 0.7);
                pk[i] = p[i] * k;
                lo[i] = std::sin(0.5 * k);
                mid[i] = std::cos(k);
                hi[i] = std::sin(2 * k);
                v[i] = mid[i] * p[i];
                d[i] = (hi[i] - l / (l + 1.0) * lo[i]) * pk[i];
            }
            double ref = 0;
            double grad_ref = 0;
            double value = 0;
            double grad = 0;
            ModuleBase::Integral::Simpson_Integral(n, v.data(), dk, ref);
            ModuleBase::Integral::Simpson_Integral(n, d.data(), dk, grad_ref);
            const double* lower = l == 0 ? nullptr : lo.data();
            RadialSimpson::integrate(n, dk, l, p.data(), pk.data(), lower, mid.data(), hi.data(), value, grad);
            const double err = std::abs(value - ref) + std::abs(grad - grad_ref);
            if (!std::isfinite(err) || err > 1e-12 * (1.0 + std::abs(ref) + std::abs(grad_ref)))
            {
                std::cerr << "odd grid: " << n << " l=" << l << " error=" << err << std::endl;
                return 1;
            }
            maximum = std::max(maximum, err);
        }
    }
    std::cout << "36 radial cases, max absolute error sum " << maximum << std::endl;
}
