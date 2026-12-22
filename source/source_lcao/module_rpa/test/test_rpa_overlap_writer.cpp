#include "../rpa_overlap_writer.h"
#include "source_base/matrix3.h"
#include "source_base/parallel_comm.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <limits>

namespace
{
using Complex = std::complex<double>;
using Point = ModuleBase::Vector3<double>;
using Matrix = std::vector<Complex>;
using Blocks = ModuleRI::RealSpaceOverlaps<Complex>;
using ModuleRI::OverlapFormat;
using ModuleRI::OverlapTensor;
using ModuleRI::ReciprocalOverlaps;
constexpr double tolerance = 2.e-12;

// Two atoms with 1+2 reduced functions and 2+3 full functions. Put the
// positive and negative translations on separate ranks to exercise sums
// into the same complex element. Other ranks have no local contributions.
void make_blocks(const MPICommGroup& world, bool split_translations, Blocks& ss, Blocks& sf)
{
    const int small[] = {0, 1, 3};
    const int full[] = {0, 2, 5};
    for (int i = 0; i < 2; ++i)
    {
        for (int j = 0; j < 2; ++j)
        {
            for (int r : {-2, -1, 0, 1, 2})
            {
                const int owner = split_translations ? int(r > 0) : i;
                if (owner % world.gsize != world.grank)
                {
                    continue;
                }
                const std::size_t rows = small[i + 1] - small[i];
                const std::size_t cols = small[j + 1] - small[j];
                const std::size_t wide = full[j + 1] - full[j];
                auto& a = ss[i][{j, {r, 0, 0}}];
                auto& b = sf[i][{j, {r, 0, 0}}];
                a = OverlapTensor({rows, cols});
                b = OverlapTensor({rows, wide});
                if (r == 0 && i == j)
                {
                    a(0, 0) = 3.0;
                    if (i == 1)
                    {
                        a(1, 1) = 0.25;
                    }
                }
                if (i == 0 && j == 1)
                {
                    if (r == 1) a(0, 0) = 0.5;
                    if (r == -2) a(0, 0) = Complex(0, 0.25);
                }
                if (i == 1 && j == 0)
                {
                    if (r == -1) a(0, 0) = 0.5;
                    if (r == 2) a(0, 0) = Complex(0, -0.25);
                }
                for (std::size_t u = 0; u < rows; ++u)
                {
                    for (std::size_t v = 0; v < wide; ++v)
                    {
                        if (r == 1) b(u, v) = 1.0 + small[i] + u;
                        if (r == -2) b(u, v) = Complex(0, 0.5 * (1 + full[j] + v));
                    }
                }
            }
        }
    }
}

struct Reference
{
    Matrix ss;
    Matrix sf;
    Matrix inverse;
    Matrix projection;
};

// Independent closed forms. The leading Hermitian block has eigenvalues
// 3 +/- |z|. Both survive a 0.125 relative cutoff, while 0.25 is dropped.
Reference reference(double x)
{
    const double angle = 2.0 * std::acos(-1.0) * x;
    const auto e = std::polar(1.0, angle);
    const auto f = std::polar(1.0, -2.0 * angle);
    const auto z = 0.5 * e + Complex(0, 0.25) * f;
    const double d = 9.0 - std::norm(z);
    Reference ref;
    ref.ss = {3., z, 0., std::conj(z), 3., 0., 0., 0., 0.25};
    ref.inverse = {3. / d, -z / d, 0., -std::conj(z) / d, 3. / d, 0., 0., 0., 0.};
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 5; ++j)
        {
            ref.sf.push_back((i + 1.0) * e + Complex(0, 0.5 * (j + 1)) * f);
        }
    }
    ref.projection.resize(15);
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 5; ++j)
        {
            for (int k = 0; k < 3; ++k)
            {
                ref.projection[5 * i + j] += ref.inverse[3 * i + k] * ref.sf[5 * k + j];
            }
        }
    }
    return ref;
}

void check_blocks(const ReciprocalOverlaps& blocks, double x, const Matrix& expected, int width)
{
    const ModuleRI::OverlapQ q = {x, 0., 0.};
    for (int i = 0; i < 3; ++i)
    {
        const int a = i == 0 ? 0 : 1;
        for (int j = 0; j < width; ++j)
        {
            const int first_cols = width == 3 ? 1 : 2;
            const int b = j < first_cols ? 0 : 1;
            const auto& block = blocks.at(a).at({b, q});
            const auto actual = block(i - a, j - b * first_cols);
            EXPECT_NEAR(std::abs(actual - expected[i * width + j]), 0., tolerance);
        }
    }
}

TEST(RpaOverlapWriter, SharedElementsAndBatchedComplexPhases)
{
    const MPICommGroup world(MPI_COMM_WORLD);
    Blocks ss;
    Blocks sf;
    make_blocks(world, true, ss, sf);
    std::vector<Point> points;
    for (int i = 0; i < 35; ++i)
    {
        points.emplace_back(i / 64.0, 0., 0.);
    }
    points.push_back(points[3]);
    const ModuleBase::Matrix3 lattice;
    ReciprocalOverlaps small;
    ReciprocalOverlaps cross;
    const int count = static_cast<int>(points.size());
    ModuleRI::assemble_overlaps(ss, sf, {1, 2}, {2, 3}, lattice, points, count, world.gsize, small, cross);
    ASSERT_EQ(small.at(0).size(), 70U);
    for (const auto& point : points)
    {
        const auto ref = reference(point.x);
        check_blocks(small, point.x, ref.ss, 3);
        check_blocks(cross, point.x, ref.sf, 5);
    }
    ModuleRI::invert_overlaps(small, {0, 1, 3}, 0.125);
    for (const auto& point : points)
    {
        check_blocks(small, point.x, reference(point.x).inverse, 3);
    }
}

TEST(RpaOverlapWriter, StrictCutoffAtAdjacentRepresentableValues)
{
    const ModuleRI::OverlapQ gamma{};
    ReciprocalOverlaps ss;
    auto& a = ss[0][{0, gamma}];
    a = OverlapTensor({4, 4});
    const double threshold = 0.002;
    const double above = std::nextafter(threshold, 1.);
    a(0, 0) = 2.;
    a(1, 1) = std::nextafter(threshold, 0.);
    a(2, 2) = threshold;
    a(3, 3) = above;
    ModuleRI::invert_overlaps(ss, {0, 4}, 0.001);
    EXPECT_NEAR(std::abs(a(0, 0) - 0.5), 0., tolerance);
    EXPECT_EQ(a(1, 1), Complex{});
    EXPECT_EQ(a(2, 2), Complex{});
    EXPECT_NEAR(std::abs(a(3, 3) - 1. / above), 0., tolerance);
}

template <typename T>
T read_binary(std::ifstream& file)
{
    T value{};
    file.read(reinterpret_cast<char*>(&value), sizeof(T));
    return value;
}

// Parse independently, including the different rank suffixes. Reconstruct
// the matrices from every shard and check that every entry occurs once.
void check_shards(const std::string& prefix,
                  bool binary,
                  int ranks,
                  const std::vector<int>& rows,
                  const std::vector<int>& cols,
                  const std::vector<Matrix>& expected,
                  const std::vector<double>& weights)
{
    const int nq = expected.size();
    const int size = rows.back() * cols.back();
    std::vector<Matrix> actual(nq, Matrix(size));
    std::vector<std::vector<int>> coverage(nq, std::vector<int>(size));
    for (int rank = 0; rank < ranks; ++rank)
    {
        const int shard = binary ? rank : rank + 1;
        const std::string path = prefix + std::to_string(shard) + ".txt";
        SCOPED_TRACE(path);
        std::ifstream f(path, std::ios::binary);
        ASSERT_TRUE(f.is_open());
        f.exceptions(std::ios::failbit | std::ios::badbit);
        int nrecords = 0;
        for (int i = 0; i < 2; ++i)
        {
            if (i % ranks == rank) nrecords += 2 * nq;
        }
        if (binary)
        {
            ASSERT_EQ(read_binary<std::int32_t>(f), -30241621);
            ASSERT_EQ(read_binary<std::int32_t>(f), nrecords);
        }
        else
        {
            int header;
            f >> header;
            ASSERT_EQ(header, nq);
        }

        std::int64_t payload = 8 + 44 * nrecords;
        for (int i = 0; i < 2; ++i)
        {
            if (i % ranks != rank) continue;
            for (int iq = 0; iq < nq; ++iq)
            {
                for (int j = 0; j < 2; ++j)
                {
                    int id;
                    double weight;
                    std::array<int, 6> bounds;
                    std::streampos next;
                    if (binary)
                    {
                        id = read_binary<std::int32_t>(f);
                        for (auto& v : bounds) v = read_binary<std::int32_t>(f);
                        weight = read_binary<double>(f);
                        const auto offset = read_binary<std::int64_t>(f);
                        ASSERT_EQ(offset, payload);
                        next = f.tellg();
                        f.seekg(offset);
                    }
                    else
                    {
                        for (auto& v : bounds) f >> v;
                        f >> id >> weight;
                    }
                    const std::array<int, 6> expected_bounds = {
                        rows.back(), cols.back(), rows[i] + 1, rows[i + 1], cols[j] + 1, cols[j + 1]};
                    ASSERT_EQ(bounds, expected_bounds);
                    ASSERT_EQ(id, iq + 1);
                    EXPECT_DOUBLE_EQ(weight, weights[iq]);
                    for (int u = bounds[2] - 1; u < bounds[3]; ++u)
                    {
                        for (int v = bounds[4] - 1; v < bounds[5]; ++v)
                        {
                            double real;
                            double imag;
                            if (binary)
                            {
                                real = read_binary<double>(f);
                                imag = read_binary<double>(f);
                                payload += 16;
                            }
                            else
                            {
                                f >> real >> imag;
                            }
                            const int k = u * cols.back() + v;
                            ++coverage[iq][k];
                            actual[iq][k] = Complex(real, imag);
                        }
                    }
                    if (binary) f.seekg(next);
                }
            }
        }
        if (binary)
        {
            EXPECT_EQ(f.tellg(), std::streampos(8 + 44 * nrecords));
            f.seekg(0, std::ios::end);
            EXPECT_EQ(f.tellg(), std::streampos(payload));
        }
        else
        {
            f >> std::ws;
            EXPECT_TRUE(f.eof());
        }
        f.close();
        EXPECT_EQ(std::remove(path.c_str()), 0);
    }
    for (int iq = 0; iq < nq; ++iq)
    {
        for (int k = 0; k < size; ++k)
        {
            EXPECT_EQ(coverage[iq][k], 1);
            EXPECT_NEAR(std::abs(expected[iq][k] - actual[iq][k]), 0., tolerance);
        }
    }
}

TEST(RpaOverlapWriter, LegacyAndV1ProjectionShards)
{
    const MPICommGroup world(MPI_COMM_WORLD);
    const ModuleBase::Matrix3 lattice;
    for (const bool diagonal : {true, false})
    {
        Blocks ss;
        Blocks sf;
        std::vector<std::size_t> small{1, 2};
        std::vector<std::size_t> full{2, 3};
        std::vector<int> rows{0, 1, 3};
        std::vector<int> cols{0, 2, 5};
        std::vector<Point> points;
        std::vector<double> weights;
        std::vector<Matrix> expected;
        if (diagonal)
        {
            small = full = {1, 1};
            rows = cols = {0, 1, 2};
            for (int i = 0; i < 2; ++i)
            {
                if (i % world.gsize != world.grank) continue;
                for (int j = 0; j < 2; ++j)
                {
                    auto& a = ss[i][{j, {0, 0, 0}}];
                    auto& b = sf[i][{j, {0, 0, 0}}];
                    a = OverlapTensor({1, 1});
                    b = OverlapTensor({1, 1});
                    a(0, 0) = i == j ? 2. : 0.;
                    b(0, 0) = i == j ? 6. : 0.;
                }
            }
            points = {{0.25, 0, 0}, {0.25, 0, 0}};
            weights = {0.25, 0.75};
            expected.assign(2, Matrix{3., 0., 0., 3.});
        }
        else
        {
            make_blocks(world, false, ss, sf);
            points = {{0.125, 0, 0}, {0.375, 0, 0}, {0.125, 0, 0}};
            weights = {0.125, 0.25, 0.625};
            for (const auto& point : points) expected.push_back(reference(point.x).projection);
        }
        const auto active = points.size();
        for (std::size_t k = 0; k < active; ++k)
        {
            points.push_back(points[k]);
            weights.push_back(weights[k]);
        }
        const int nks = points.size();
        const ModuleRI::OverlapOutput output{small, full, points, weights, nks, 2, world.grank};
        ReciprocalOverlaps a;
        ReciprocalOverlaps b;
        const int count = output.point_count();
        ASSERT_EQ(count, active);
        ModuleRI::assemble_overlaps(ss, sf, small, full, lattice, points, count, world.gsize, a, b);
        const double cutoff = diagonal ? 0.001 : 0.125;
        const std::string label = diagonal ? "diagonal_" : "rectangular_";
        const std::string legacy = label + "shrink_sinvS_";
        const std::string v1 = label + "v1_shrink_sinvS_";
        ModuleRI::run_local_overlap_step(world.gsize, [&]()
        {
            ModuleRI::invert_overlaps(a, rows, cutoff);
            ModuleRI::write_overlap_projection(a, b, sf, output, legacy, OverlapFormat::Legacy);
            ModuleRI::write_overlap_projection(a, b, sf, output, v1, OverlapFormat::V1);
        });
        if (world.grank == 0)
        {
            check_shards(legacy, false, world.gsize, rows, cols, expected, weights);
            check_shards(v1, true, world.gsize, rows, cols, expected, weights);
        }
    }
}

TEST(RpaOverlapWriter, DistributedGammaProjection)
{
    const MPICommGroup world(MPI_COMM_WORLD);
    if (world.gsize < 2) GTEST_SKIP();
    const std::vector<std::size_t> small{83, 176};
    const std::vector<std::size_t> full{141, 193};
    const std::vector<Point> points{Point(0., 0., 0.)};
    const std::vector<double> weights{1.5};
    const ModuleRI::OverlapOutput out{small, full, points, weights, 1, 1, world.grank};
    const std::string prefix = "distributed_gamma_";
    // A 2x2 block across the atom boundary, a discarded eigenvalue,
    // unequal atom widths and, for three ranks, one empty output shard.
    const ModuleRI::GammaPair fill = [&](int i, int j, bool cross, double* dst, int ld)
    {
        const int first = i == 0 ? 0 : 83;
        const int start = j == 0 ? 0 : (cross ? 141 : 83);
        const int cols = cross ? full[j] : small[j];
        for (int v = 0; v < cols; ++v)
        {
            for (int u = 0; u < static_cast<int>(small[i]); ++u)
            {
                const int r = first + u;
                const int c = start + v;
                double value = 0.;
                if (cross) value = r + 0.25 * c;
                else if (r == c) value = r == 258 ? 1.e-6 : 2.;
                else if ((r == 82 && c == 83) || (r == 83 && c == 82)) value = 1.;
                dst[v * ld + u] += value;
            }
        }
    };
    const bool used = ModuleRI::write_distributed_gamma(out, prefix, 0.001, MPI_COMM_WORLD, world.gsize, fill);
    ASSERT_TRUE(used);
    if (world.grank != 0) return;
    std::vector<int> seen(4);
    for (int rank = 0; rank < world.gsize; ++rank)
    {
        const std::string file = prefix + std::to_string(rank) + ".txt";
        std::ifstream f(file, std::ios::binary);
        ASSERT_TRUE(f.is_open());
        ASSERT_EQ(read_binary<int>(f), -30241621);
        const int count = read_binary<int>(f);
        std::int64_t offset = 8 + 44 * count;
        for (int k = 0; k < count; ++k)
        {
            ASSERT_EQ(read_binary<int>(f), 1);
            ASSERT_EQ(read_binary<int>(f), 259);
            ASSERT_EQ(read_binary<int>(f), 334);
            const int a = read_binary<int>(f) - 1;
            const int b = read_binary<int>(f);
            const int c = read_binary<int>(f) - 1;
            const int d = read_binary<int>(f);
            ASSERT_TRUE((a == 0 && b == 83) || (a == 83 && b == 259));
            ASSERT_TRUE((c == 0 && d == 141) || (c == 141 && d == 334));
            ++seen[2 * (a != 0) + (c != 0)];
            ASSERT_DOUBLE_EQ(read_binary<double>(f), 0.75);
            ASSERT_EQ(read_binary<std::int64_t>(f), offset);
            const std::streampos next = f.tellg();
            f.seekg(offset);
            for (int r = a; r < b; ++r)
            {
                for (int col = c; col < d; ++col)
                {
                    const double x = r + 0.25 * col;
                    double expected = x / 2.;
                    if (r == 82) expected = (x - 1.) / 3.;
                    if (r == 83) expected = (x + 1.) / 3.;
                    if (r == 258) expected = 0.;
                    const Complex actual = read_binary<Complex>(f);
                    ASSERT_NEAR(std::abs(actual - expected), 0., tolerance);
                }
            }
            ASSERT_TRUE(f.good());
            offset += (b - a) * (d - c) * sizeof(Complex);
            f.seekg(next);
        }
        f.seekg(0, std::ios::end);
        EXPECT_EQ(f.tellg(), std::streampos(offset));
        std::remove(file.c_str());
    }
    for (int count : seen) EXPECT_EQ(count, 1);
}
} // namespace
