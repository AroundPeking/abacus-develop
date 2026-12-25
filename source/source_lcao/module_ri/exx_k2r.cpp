#include "exx_k2r.h"
#include <algorithm>
#include <cmath>
#include <fftw3.h>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ExxK2R
{
static void store(const Complex& value, Complex& element)
{
    element = value;
}

static void store(const Complex& value, double& element)
{
    element = value.real();
}

std::vector<std::size_t> permutation(const Mesh& mesh, const std::vector<Point>& points)
{
    std::size_t count = 1;
    for (const int n : mesh)
    {
        if (n <= 0 || count > points.size() / n)
        {
            return {};
        }
        count *= n;
    }
    if (count != points.size() || count == 1)
    {
        return {};
    }
    std::vector<std::size_t> order(count, count);
    for (std::size_t ik = 0; ik < count; ++ik)
    {
        std::size_t index = 0;
        for (int d = 0; d < 3; ++d)
        {
            const double x = points[ik][d] * mesh[d];
            if (!std::isfinite(x) || std::abs(x - std::round(x)) > 1e-10)
            {
                return {};
            }
            const int wrapped = static_cast<int>(std::lround(x) % mesh[d]);
            index = index * mesh[d] + (wrapped < 0 ? wrapped + mesh[d] : wrapped);
        }
        if (order[index] != count)
        {
            return {};
        }
        order[index] = ik;
    }
    return order;
}

template <typename Tdata>
bool transform(const Mesh& mesh, const std::vector<std::size_t>& order,
               const std::vector<const std::vector<Complex>*>& dk,
               double spin_factor, const std::vector<Output<Tdata>>& targets)
{
    if (order.empty() || order.size() != dk.size())
    {
        return false;
    }
    for (const auto ik : order)
    {
        if (ik >= dk.size() || !dk[ik] || dk[ik]->size() != targets.size())
        {
            return false;
        }
    }

    // No 1/N factor. Occupation weights are already included in mixed D(k).
    constexpr int width = 32;
    std::vector<Complex> scratch(width * order.size());
    auto* tmp = reinterpret_cast<fftw_complex*>(scratch.data());
#ifdef _OPENMP
    // ABACUS configures FFTW for omp_get_max_threads() in main.
    // A single-thread plan permits concurrent new-array execution.
    fftw_plan_with_nthreads(1);
#endif
    fftw_plan plan = fftw_plan_many_dft(3, mesh.data(), width, tmp, nullptr, width, 1,
                                        tmp, nullptr, width, 1, FFTW_FORWARD, FFTW_ESTIMATE | FFTW_UNALIGNED);
#ifdef _OPENMP
    fftw_plan_with_nthreads(omp_get_max_threads());
#endif
    if (!plan)
    {
        return false;
    }
#pragma omp parallel
    {
        std::vector<Complex> tile(scratch.size());
        auto* ptr = reinterpret_cast<fftw_complex*>(tile.data());
#pragma omp for schedule(static)
        for (std::size_t start = 0; start < targets.size(); start += width)
        {
            const std::size_t len = std::min<std::size_t>(width, targets.size() - start);
            for (std::size_t k = 0; k < order.size(); ++k)
            {
                const auto& matrix = *dk[order[k]];
                std::copy_n(matrix.data() + start, len, tile.data() + k * width);
            }
            fftw_execute_dft(plan, ptr, ptr);
            for (std::size_t r = 0; r < order.size(); ++r)
            {
                for (std::size_t e = 0; e < len; ++e)
                {
                    const Output<Tdata>& dst = targets[start + e];
                    store(spin_factor * tile[r * width + e], (*dst.images)[r][dst.offset]);
                }
            }
        }
    }
    fftw_destroy_plan(plan);
    return true;
}

template bool transform<double>(const Mesh&, const std::vector<std::size_t>&,
                                const std::vector<const std::vector<Complex>*>&, double,
                                const std::vector<Output<double>>&);
template bool transform<Complex>(const Mesh&, const std::vector<std::size_t>&,
                                 const std::vector<const std::vector<Complex>*>&, double,
                                 const std::vector<Output<Complex>>&);
}
