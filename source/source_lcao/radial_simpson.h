#pragma once

#include <cassert>

namespace RadialSimpson
{
// Uniform odd mesh, with the same accumulation order as Integral::Simpson_Integral.
// The lower Bessel order is unused for l=0. No per-radius scratch is needed.
inline void integrate(const int n,
                      const double dk,
                      const int l,
                      const double* product,
                      const double* product_k,
                      const double* lower,
                      const double* current,
                      const double* upper,
                      double& value,
                      double& derivative)
{
    assert(n >= 3 && (n & 1));
    const double factor = l / (l + 1.0);
    const auto slope = [&](const int i) -> double {
        if (l == 0)
        {
            return upper[i] * product_k[i];
        }
        return (upper[i] - factor * lower[i]) * product_k[i];
    };
    double v = 0.0;
    double d = 0.0;
    for (int i = 1; i < n - 2; i += 2)
    {
        const double odd = current[i] * product[i];
        const double grad = slope(i);
        v += odd + odd + current[i + 1] * product[i + 1];
        d += grad + grad + slope(i + 1);
    }
    const double last = current[n - 2] * product[n - 2];
    const double last_grad = slope(n - 2);
    v += last + last;
    d += last_grad + last_grad;
    v += v;
    d += d;
    v += current[0] * product[0] + current[n - 1] * product[n - 1];
    d += slope(0) + slope(n - 1);
    value = v * (dk / 3.0);
    derivative = d * (dk / 3.0);
}
} // namespace RadialSimpson
