#pragma once

namespace RiRadial
{
bool enabled();

// Both the value and derivative use Simpson weights on an odd, uniform mesh.
// dk / 3 and the angular prefactors are applied when unpacking the result.
inline double weight(int i, int count)
{
    if (i == 0 || i == count - 1)
    {
        return 1.0;
    }
    return i % 2 == 0 ? 2.0 : 4.0;
}

inline void pack_row(int n, int l, const double* k, const double* lower, const double* current,
                     const double* upper, double* values, double* slopes)
{
    const double factor = l / (l + 1.0);
    for (int i = 0; i < n; ++i)
    {
        values[i] = current[i];
        const double gradient = l == 0 ? upper[i] : upper[i] - factor * lower[i];
        slopes[i] = gradient * k[i];
    }
}
} // namespace RiRadial
