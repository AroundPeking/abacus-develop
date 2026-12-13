#include "../rpa_overlap.h"
#include "source_base/matrix3.h"
#include "source_base/parallel_comm.h"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

namespace
{
using Complex = std::complex<double>;
using Point = ModuleBase::Vector3<double>;
using ModuleRI::OverlapQ;
using ModuleRI::OverlapTensor;
using ModuleRI::RealSpaceOverlaps;
using ModuleRI::ReciprocalOverlaps;

TEST(RpaOverlap, RepeatedCoordinatesHaveRankIndependentProjection)
{
    const MPICommGroup world(MPI_COMM_WORLD);
    RealSpaceOverlaps<double> ss;
    RealSpaceOverlaps<double> sf;
    // S_ss = 2I and S_sf = 6I for every q. The third rank has no input.
    for (int i = 0; i < 2; ++i)
    {
        if (i % world.gsize != world.grank)
        {
            continue;
        }
        const auto key = std::make_pair(i, std::array<int, 3>{});
        ss[i][key] = RI::Tensor<double>({1, 1});
        sf[i][key] = RI::Tensor<double>({1, 1});
        ss[i][key](0, 0) = 2.0;
        sf[i][key](0, 0) = 6.0;
    }

    // The last point lies outside the active spin range.
    const std::vector<Point> points = {{0.25, 0, 0}, {0, 0, 0}, {0.25, 0, 0}, {0.5, 0, 0}};
    const std::vector<std::size_t> sizes = {1, 1};
    const ModuleBase::Matrix3 lattice;
    ReciprocalOverlaps ss_q;
    ReciprocalOverlaps sf_q;
    ModuleRI::assemble_overlaps(ss, sf, sizes, sizes, lattice, points, 3, world.gsize, ss_q, sf_q);
    const std::vector<int> offsets = {0, 1, 2};
    ModuleRI::invert_overlaps(ss_q, offsets, 0.001);
    for (int i = 0; i < 2; ++i)
    {
        ASSERT_EQ(ss_q.at(i).size(), 4U);
        ASSERT_EQ(sf_q.at(i).size(), 4U);
        for (int ik = 0; ik < 3; ++ik)
        {
            const OverlapQ q = {points[ik].x, 0, 0};
            for (int j = 0; j < 2; ++j)
            {
                Complex product{};
                for (int k = 0; k < 2; ++k)
                {
                    product += ss_q.at(i).at({k, q})(0, 0) * sf_q.at(k).at({j, q})(0, 0);
                }
                const double expected = i == j ? 3.0 : 0.0;
                EXPECT_NEAR(std::abs(product - expected), 0.0, 1.e-13);
            }
        }
    }
}

TEST(RpaOverlap, GammaAtomPairsAndShiftedSinglePoint)
{
    // 17^2 crosses the 256-pair queue boundary and leaves a partial batch.
    const int atoms = 17;
    const std::vector<std::size_t> small(atoms, 1);
    const std::vector<std::size_t> full(atoms, 2);
    RealSpaceOverlaps<Complex> ss;
    RealSpaceOverlaps<Complex> sf;
    const Complex value(1.5, -0.5);
    for (int i = 0; i < atoms; ++i)
    {
        const auto key = std::make_pair(i, std::array<int, 3>{1, 0, 0});
        ss[i][key] = OverlapTensor({1, 1});
        sf[i][key] = OverlapTensor({1, 2});
        sf[i][key](0, 1) = value;
    }

    const ModuleBase::Matrix3 lattice;
    for (const double x : {0.0, 0.25})
    {
        const std::vector<Point> points = {{x, 0, 0}};
        ReciprocalOverlaps ss_q;
        ReciprocalOverlaps sf_q;
        ModuleRI::assemble_overlaps(ss, sf, small, full, lattice, points, 1, 1, ss_q, sf_q);
        const OverlapQ q = {x, 0, 0};
        const Complex phase = x == 0.0 ? Complex(1, 0) : Complex(0, 1);
        for (int i = 0; i < atoms; ++i)
        {
            for (int j = 0; j < atoms; ++j)
            {
                const Complex expected = i == j ? value * phase : Complex{};
                EXPECT_EQ(ss_q.at(i).at({j, q})(0, 0), Complex{});
                EXPECT_NEAR(std::abs(sf_q.at(i).at({j, q})(0, 1) - expected), 0.0, 1.e-14);
            }
        }
    }
}

TEST(RpaOverlap, PartialTileAndDuplicateAcrossBatches)
{
    RealSpaceOverlaps<double> ss;
    RealSpaceOverlaps<double> sf;
    const auto key = std::make_pair(0, std::array<int, 3>{1, 0, 0});
    ss[0][key] = RI::Tensor<double>({33, 33});
    sf[0][key] = RI::Tensor<double>({33, 35});
    ss[0][key](32, 32) = 2;
    sf[0][key](32, 34) = 3;
    std::vector<Point> points;
    for (int i = 0; i < 35; ++i)
    {
        points.emplace_back(i / 64.0, 0, 0);
    }
    points.insert(points.begin() + 32, Point(0, 0, 0));
    const ModuleBase::Matrix3 lattice;
    ReciprocalOverlaps ss_q;
    ReciprocalOverlaps sf_q;
    const int count = static_cast<int>(points.size());
    ModuleRI::assemble_overlaps(ss, sf, {33}, {35}, lattice, points, count, 1, ss_q, sf_q);
    ASSERT_EQ(ss_q.at(0).size(), 35U);
    for (const auto& point : points)
    {
        const OverlapQ q = {point.x, 0, 0};
        const auto phase = std::polar(1.0, 2 * std::acos(-1.0) * point.x);
        EXPECT_NEAR(std::abs(ss_q.at(0).at({0, q})(32, 32) - 2.0 * phase), 0.0, 1.e-14);
        EXPECT_NEAR(std::abs(sf_q.at(0).at({0, q})(32, 34) - 3.0 * phase), 0.0, 1.e-14);
    }
}

TEST(RpaOverlap, ComplexHermitianAndStrictSpectralCutoff)
{
    ReciprocalOverlaps ss;
    const OverlapQ a = {0, 0, 0};
    const OverlapQ b = {0.25, 0, 0};
    const Complex imag(0, 1);
    auto& first = ss[0][{0, a}];
    first = OverlapTensor({2, 2});
    first(0, 0) = 2;
    first(0, 1) = imag;
    first(1, 0) = -imag;
    first(1, 1) = 2;
    auto& second = ss[0][{0, b}];
    second = OverlapTensor({2, 2});
    second(0, 0) = 2;
    second(1, 1) = 0.002;
    ModuleRI::invert_overlaps(ss, {0, 2}, 0.001);
    EXPECT_NEAR(std::abs(first(0, 0) - 2.0 / 3), 0.0, 1.e-13);
    EXPECT_NEAR(std::abs(first(0, 1) + imag / 3.0), 0.0, 1.e-13);
    EXPECT_NEAR(std::abs(first(1, 0) - imag / 3.0), 0.0, 1.e-13);
    EXPECT_NEAR(std::abs(second(0, 0) - 0.5), 0.0, 1.e-13);
    EXPECT_EQ(second(1, 1), Complex{});
}

TEST(RpaOverlap, PropagatesWorkerExceptionsAndHandlesEmptyRanges)
{
    ModuleRI::run_overlap_tasks(0, 0, [](std::size_t) { FAIL(); });
    EXPECT_THROW(ModuleRI::run_overlap_tasks(3, 1, [](std::size_t i) {
        if (i == 1)
        {
            throw std::runtime_error("worker failure");
        }
    }), std::runtime_error);
}
} // namespace
