#include "../exx_k2r.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#ifdef _OPENMP
#include <fftw3.h>
#endif

namespace
{
using namespace ExxK2R;

// D(k) is not Hermitian under k -> -k, so a real D(R) tests that the real part is taken.
void assign(const Complex& value, Complex& element)
{
    element = value;
}

void assign(const Complex& value, double& element)
{
    element = value.real();
}

template <typename Tdata>
void check(Mesh mesh, double spin_factor)
{
    std::vector<Point> points;
    for (int i = 0; i < mesh[0]; ++i)
    {
        for (int j = 0; j < mesh[1]; ++j)
        {
            for (int k = 0; k < mesh[2]; ++k)
            {
                points.push_back({double(i)/mesh[0] - 1, double(j)/mesh[1], double(k)/mesh[2]});
            }
        }
    }
    std::reverse(points.begin(), points.end());
    const auto order = permutation(mesh, points);
    auto invalid = points;
    invalid[0] = invalid[1];
    if (!permutation(mesh, invalid).empty())
    {
        throw std::runtime_error("accepted duplicate point");
    }
    invalid[0][1] += 0.5 / mesh[1];
    if (!permutation(mesh, invalid).empty())
    {
        throw std::runtime_error("accepted shifted point");
    }
    invalid.pop_back();
    if (!permutation(mesh, invalid).empty())
    {
        throw std::runtime_error("accepted partial mesh");
    }
    const std::size_t n = points.size();
    const std::size_t width = 67;
    std::vector<std::vector<Complex>> dk(n, std::vector<Complex>(width));
    std::vector<std::vector<Tdata>> result(n, std::vector<Tdata>(width));
    std::vector<const std::vector<Complex>*> matrices;
    std::vector<Tdata*> images;
    std::vector<Output<Tdata>> outputs;
    for (std::size_t k = 0; k < n; ++k)
    {
        matrices.push_back(&dk[k]);
        images.push_back(result[k].data());
        for (std::size_t e = 0; e < width; ++e)
        {
            dk[k][e] = Complex(std::sin(k + 0.17 * e), std::cos(0.32 * k + e)) / double(n);
        }
    }
    for (std::size_t e = 0; e < width; ++e)
    {
        outputs.push_back({&images, width - 1 - e});
    }
    if (!transform(mesh, order, matrices, spin_factor, outputs))
    {
        throw std::runtime_error("rejected full mesh");
    }
    double error = 0;
    for (std::size_t r = 0; r < n; ++r)
    {
        std::vector<Complex> sum(width);
        for (std::size_t k = 0; k < n; ++k)
        {
            double phase = 0;
            std::size_t index = r;
            for (int d = 2; d >= 0; --d)
            {
                const int x = index % mesh[d];
                index /= mesh[d];
                phase += points[k][d] * (x > (mesh[d] - 1) / 2 ? x - mesh[d] : x);
            }
            const auto factor = std::polar(spin_factor, -2 * std::acos(-1.0) * phase);
            for (std::size_t e = 0; e < width; ++e)
            {
                sum[e] += factor * dk[k][e];
            }
        }
        for (std::size_t e = 0; e < width; ++e)
        {
            Tdata expected;
            assign(sum[e], expected);
            const double diff = std::abs(expected - result[r][width - 1 - e]);
            if (!(diff < 1e-12))
            {
                throw std::runtime_error("incorrect D(R)");
            }
            error = std::max(error, diff);
        }
    }
    std::cout << "points=" << n << " spin_factor=" << spin_factor << " max_error=" << error << std::endl;
}
}

int main()
{
#ifdef _OPENMP
    fftw_init_threads();
#endif
    check<Complex>({2, 3, 4}, 0.5);
    check<Complex>({9, 9, 9}, 0.5);
    check<Complex>({9, 9, 9}, 1.0);
    check<double>({2, 3, 4}, 0.5);
    check<double>({9, 9, 9}, 0.5);
}
