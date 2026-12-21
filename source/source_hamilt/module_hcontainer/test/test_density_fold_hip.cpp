#include "../kernel/fold_hip.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace
{
using Complex = std::complex<double>;

void check(const Complex actual, const Complex expected)
{
    if (!(std::abs(actual - expected) < 1e-12))
    {
        std::cerr << "GPU " << actual << ", CPU " << expected << std::endl;
        throw std::runtime_error("GPU density mismatch");
    }
}
} // namespace

int main()
{
    // A non-square local panel with nonconsecutive global indices. Neither
    // its transpose nor the opposite sign of the Fourier phase is equivalent.
    constexpr int n = 6;
    constexpr int nb = 3;
    const std::vector<int> rows{0, 1, 4, 5};
    const std::vector<int> cols{2, 3};
    const std::vector<double> kvec{0.125, 0., 0., -0.25, 0., 0.};
    const std::vector<int> R{-1, 0, 0, 2, 0, 0};
    const std::vector<hamilt::FoldHip::Pair> pairs{{0, 2, 2, 2, 0, 2, 0}};
    const double weights[2 * nb] = {0.5, 0.25, 0.125, 0.375, 0.125, 0.};
    std::vector<Complex> vectors(2 * n * nb);
    for (int i = 0; i < 2 * n * nb; ++i)
    {
        vectors[i] = Complex((i % 7 - 2) / 8., (i % 11 - 6) / 16.);
    }
    Complex dm[2][8]{};
    hamilt::FoldHip::density(vectors.data(), weights, n, nb, rows, cols, {dm[0], dm[1]});
    for (int k = 0; k < 2; ++k)
    {
        for (int j = 0; j < 2; ++j)
        {
            for (int i = 0; i < 4; ++i)
            {
                Complex reference{};
                for (int b = k * nb; b < (k + 1) * nb; ++b)
                {
                    reference += weights[b] * vectors[b * n + rows[i]] * std::conj(vectors[b * n + cols[j]]);
                }
                check(dm[k][j * 4 + i], reference);
            }
        }
    }

    const std::vector<const Complex*> blocks{dm[0], dm[1]};
    Complex plain[8]{};
    Complex spin[8]{};
    double real_spin[8]{};
    using hamilt::FoldHip::Store;
    using hamilt::FoldHip::unfold;
    unfold(pairs, R, blocks, kvec, 4, 2, plain, 8, Store::complex);
    unfold(pairs, R, blocks, kvec, 4, 2, spin, 8, Store::soc_complex);
    unfold(pairs, R, blocks, kvec, 4, 2, real_spin, 8, Store::soc_real);
    for (int r = 0; r < 2; ++r)
    {
        Complex ref[4]{};
        for (int p = 0; p < 4; ++p)
        {
            for (int k = 0; k < 2; ++k)
            {
                const double angle = -2 * std::acos(-1.) * kvec[3 * k] * R[3 * r];
                ref[p] += std::polar(1., angle) * dm[k][(p % 2) * 4 + 2 + p / 2];
            }
            check(plain[r * 4 + p], ref[p]);
        }
        const Complex pauli[4] = {ref[0] + ref[3], ref[1] + ref[2],
                                  Complex(0., 1.) * (ref[1] - ref[2]), ref[0] - ref[3]};
        for (int p = 0; p < 4; ++p)
        {
            check(spin[r * 4 + p], pauli[p]);
            check(real_spin[r * 4 + p], pauli[p].real());
        }
    }
    Complex folded[16]{};
    hamilt::FoldHip::fold(pairs, R, plain, true, 8, kvec, 4, 2, folded);
    for (int k = 0; k < 2; ++k)
    {
        for (int p = 0; p < 4; ++p)
        {
            Complex value{};
            for (int r = 0; r < 2; ++r)
            {
                const double angle = 2 * std::acos(-1.) * kvec[3 * k] * R[3 * r];
                value += std::polar(1., angle) * plain[4 * r + p];
            }
            check(folded[k * 8 + (p % 2) * 4 + 2 + p / 2], value);
        }
        check(folded[k * 8], Complex{});
    }
    std::cout << "GPU density, Fourier phase and Pauli components passed" << std::endl;
    return 0;
}
