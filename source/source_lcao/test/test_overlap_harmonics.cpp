#include "source_lcao/overlap_harmonics.h"

#include <cmath>
#include <iostream>

int main()
{
    RiAngular::Harmonics cache;
    int calls = 0;
    auto evaluate = [&](int maximum, double x, double y, double z, std::vector<double>& v) {
        ++calls;
        v.resize((maximum + 1) * (maximum + 1));
        for (int l = 0; l <= maximum; ++l)
        {
            for (int m = 0; m <= 2 * l; ++m)
            {
                v[l * l + m] = (m + 1) * std::pow(x + 2 * y - z, l);
            }
        }
    };
    auto check = [&](int l, double x, double y, double z, double distance, int expected_calls) {
        const auto& values = cache.get(l, x, y, z, distance, evaluate);
        for (int i = 0; i <= l; ++i)
        {
            for (int m = 0; m <= 2 * i; ++m)
            {
                const double divisor = distance > 1e-10 ? std::pow(distance, i) : 1.0;
                const double expected = (m + 1) * std::pow(x + 2 * y - z, i) / divisor;
                if (values.at(i * i + m) != expected)
                {
                    return false;
                }
            }
        }
        return calls == expected_calls;
    };
    if (!check(4, 2, 0, 0, 2, 1) || !check(2, 2, 0, 0, 2, 1) || !check(8, 2, 0, 0, 2, 2)
        || !check(4, -2, 0, 0, 2, 3) || !check(4, 0, 2, 0, 2, 4) || !check(4, 0, 0, 2, 2, 5)
        || !check(3, 0, 0, 0, 1e-12, 6) || !check(3, 0, 0, 1e-12, 2e-12, 7))
    {
        return 1;
    }
    std::cout << "8 harmonic cache checks passed" << std::endl;
}
