#include "source_hamilt/module_gint/kernel/gint_hip.h"

#include <algorithm>
#include <cmath>
#include <iostream>

int main()
{
    using namespace ModuleGint::HipGrid;
    const int pitch = 64;
    const int points[] = {2, 0, 3, 1, 5, 4};
    // Two orbitals on atom A and one on B. Padding must not contribute.
    std::vector<double> phi(6 * pitch, 0.0);
    for (int r = 0; r < 6; ++r)
    {
        phi[r * pitch] = r - 0.25;
        phi[r * pitch + 1] = 1.0 - r * 0.5;
        phi[r * pitch + 2] = 0.125 * (r + 1);
    }
    auto plan = allocate(3, 2, pitch, 6, 9, 12);
    if (!plan || batch_size(*plan) < 2)
    {
        return 1;
    }
    for (int first : {0, 2})
    {
        const int n = first == 0 ? 2 : 1;
        std::vector<Pair> pairs;
        for (int b = 0; b < n; ++b)
        {
            pairs.push_back({b, 0, 0, 2, 2, 0, 1});
            pairs.push_back({b, 0, 2, 2, 1, 4, 1});
            pairs.push_back({b, 2, 2, 1, 1, 6, 1});
            pairs.push_back({b, 2, 0, 1, 2, 7, 0});
        }
        upload(*plan, first, n, phi.data() + first * 2 * pitch, points + first * 2, pairs);
    }

    double rho[] = {10, 20, 30, 40, 50, 60};
    double ref[6];
    std::copy(rho, rho + 6, ref);
    double hr[9] = {};
    double error = 0.0;
    auto compare = [&](double actual, double expected) {
        const double delta = std::abs(actual - expected);
        error = std::isfinite(delta) ? std::max(error, delta) : HUGE_VAL;
    };
    for (double scale : {1.0, -0.5})
    {
        double v[] = {scale, -0.125, 0.25, 2.0, -1.0, 4.0};
        // Sentinels detect reads from the wrong triangle or the reverse pair.
        const double dm[] = {scale, 99, 2, 3, 4, 5, 6, 88, 77};
        double expected[9] = {};
        for (int r = 0; r < 6; ++r)
        {
            const double x = phi[r * pitch];
            const double y = phi[r * pitch + 1];
            const double z = phi[r * pitch + 2];
            const double h[] = {x*x, x*y, y*x, y*y, x*z, y*z, z*z};
            const int k = points[r];
            for (int j = 0; j < 7; ++j)
            {
                expected[j] += h[j] * v[k] * 0.25;
            }
            ref[k] += scale*x*x + 4*x*y + 3*y*y + 8*x*z + 10*y*z + 6*z*z;
        }
        potential(*plan, v, 0.25, hr);
        density(*plan, dm, rho, true);
        // In LR the two orientations and both diagonal-block triangles differ.
        double response[6] = {};
        density(*plan, dm, response, false);
        for (int r = 0; r < 6; ++r)
        {
            const double x = phi[r * pitch];
            const double y = phi[r * pitch + 1];
            const double z = phi[r * pitch + 2];
            compare(response[points[r]], scale*x*x + 101*x*y + 3*y*y + 92*x*z + 82*y*z + 6*z*z);
        }
        for (int j = 0; j < 9; ++j)
        {
            compare(hr[j], expected[j]);
        }
        for (int j = 0; j < 6; ++j)
        {
            compare(rho[j], ref[j]);
        }
    }
    std::cout << "HIP grid potential and density, max absolute error " << error << std::endl;
    return error > 1e-12 ? 1 : 0;
}
