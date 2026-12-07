// Driver end-to-end test: grid arrays in producer layout -> FE response -> chi0.
// Uses a synthetic molecular setup (Gaussian "orbital", Gaussian channels,
// a smooth local potential) and checks that the driver reproduces the chi0
// properties already validated at the module level: reality, symmetry,
// negative diagonal and decay with frequency.

#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_molecular_driver.h"

#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

using namespace ModuleRI::fe;

int main()
{
    const int n = 32;
    const double L = 10.0;
    double cell[3][3] = {{L, 0.0, 0.0}, {0.0, L, 0.0}, {0.0, 0.0, L}};
    int dims[3] = {n, n, n};

    auto fill = [&](std::vector<double> values) {
        int d[3] = {n, n, n};
        return read_grid(d, cell, values);
    };

    // Smooth local potential (Rydberg): a shallow Gaussian well at the centre.
    std::vector<double> potential(static_cast<std::size_t>(n) * n * n);
    // Occupied "orbital": normalised 1s-like Gaussian (real).
    std::vector<double> orbital(static_cast<std::size_t>(n) * n * n);
    const double alpha = 2.0;
    double norm2 = 0.0;
    const double dv = (L / n) * (L / n) * (L / n);
    for (int i2 = 0; i2 < n; ++i2)
    {
        for (int i1 = 0; i1 < n; ++i1)
        {
            for (int i0 = 0; i0 < n; ++i0)
            {
                const double x = L * i0 / n - L / 2;
                const double y = L * i1 / n - L / 2;
                const double z = L * i2 / n - L / 2;
                const double r2 = x * x + y * y + z * z;
                const std::size_t index = static_cast<std::size_t>(i0)
                                          + static_cast<std::size_t>(n) * (static_cast<std::size_t>(i1)
                                                                           + static_cast<std::size_t>(n) * static_cast<std::size_t>(i2));
                const double g = std::exp(-alpha * r2);
                orbital[index] = g;
                norm2 += g * g * dv;
                potential[index] = -2.0 * std::exp(-0.5 * r2); // Ry
            }
        }
    }
    const double norm = std::sqrt(norm2);
    for (auto& v: orbital) { v /= norm; }

    // Three Gaussian channels (Rydberg).
    const double shift[3][3] = {{0.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {0.0, 0.0, 2.0}};
    std::vector<SternheimerFEGridArray> channels;
    for (int alpha_i = 0; alpha_i < 3; ++alpha_i)
    {
        std::vector<double> values(static_cast<std::size_t>(n) * n * n);
        for (int i2 = 0; i2 < n; ++i2)
        {
            for (int i1 = 0; i1 < n; ++i1)
            {
                for (int i0 = 0; i0 < n; ++i0)
                {
                    const double x = L * i0 / n - L / 2 - shift[alpha_i][0];
                    const double y = L * i1 / n - L / 2 - shift[alpha_i][1];
                    const double z = L * i2 / n - L / 2 - shift[alpha_i][2];
                    const std::size_t index = static_cast<std::size_t>(i0)
                                              + static_cast<std::size_t>(n) * (static_cast<std::size_t>(i1)
                                                                               + static_cast<std::size_t>(n) * static_cast<std::size_t>(i2));
                    values[index] = std::exp(-0.5 * (x * x + y * y + z * z));
                }
            }
        }
        channels.push_back(fill(values));
    }

    SternheimerFEMolecularInput input;
    input.local_potential = fill(potential);
    input.channels = channels;
    input.occupied_real = {fill(orbital)};
    input.occupied_energies_ry = {-1.0}; // arbitrary for the test
    input.occupations = {1.0};
    input.frequencies_ry = {0.2, 1.0, 2.0};
    input.elements_per_direction = 2;
    input.order = 4;
    input.box_length = L;
    input.graded = false;

    const SternheimerFEMolecularResult result = run_sternheimer_fe_molecular(input);

    int failures = 0;
    std::printf("driver: ndof=%d channels=%d converged=%d max_it=%d res=%.2e\n",
                result.ndof, result.nchannels, result.all_converged ? 1 : 0, result.max_iterations,
                result.max_relative_residual);
    double previous = 0.0;
    for (std::size_t f = 0; f < result.chi0.size(); ++f)
    {
        double max_imag = 0.0, asym = 0.0, magnitude = 0.0, diag = 0.0;
        for (int a = 0; a < result.nchannels; ++a)
        {
            for (int b = 0; b < result.nchannels; ++b)
            {
                const auto v = result.chi0[f][static_cast<std::size_t>(a)][static_cast<std::size_t>(b)];
                max_imag = std::max(max_imag, std::abs(v.imag()));
                asym = std::max(asym, std::abs(v - result.chi0[f][static_cast<std::size_t>(b)][static_cast<std::size_t>(a)]));
                magnitude += std::abs(v);
            }
            diag = std::min(diag, result.chi0[f][static_cast<std::size_t>(a)][static_cast<std::size_t>(a)].real());
        }
        std::printf("omega_ry=%.2f diag:", input.frequencies_ry[f]);
        for (int a = 0; a < result.nchannels; ++a) { std::printf(" % .4e", result.chi0[f][static_cast<std::size_t>(a)][static_cast<std::size_t>(a)].real()); }
        std::printf("  max|Im|=%.2e asym=%.2e |chi0|_1=%.3e\n", max_imag, asym, magnitude);
        bool ok = max_imag < 1e-9 && asym < 1e-9 && diag < 0.0;
        if (f > 0) { ok = ok && magnitude < previous; }
        previous = magnitude;
        if (!ok) { ++failures; }
    }

    std::printf("\nFE_DRIVER_GATE_%s (%d failure(s))\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
