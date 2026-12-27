#include "source_lcao/center2orb_orb11.h"
#include "source_lcao/center2orb_orb21.h"

#include <cmath>
#include <gtest/gtest.h>
#include <vector>

// The overlaps of all magnetic components in one call against the scalar functions.
namespace
{
Numerical_Orbital_Lm make_orbital(const int l, const int index, const int nr)
{
    const double dr = 0.02;
    const double cutoff = (nr - 1) * dr;
    std::vector<double> radial(nr);
    std::vector<double> rab(nr, dr);
    std::vector<double> values(nr);
    for (int ir = 0; ir < nr; ++ir)
    {
        const double r = ir * dr;
        radial[ir] = r;
        values[ir] = std::pow(r, l) * (cutoff - r) * (cutoff - r) * std::exp(-(0.7 + 0.03 * index) * r);
    }
    Numerical_Orbital_Lm orbital;
    orbital.set_orbital_info("X", 0, l, index, nr, rab.data(), radial.data(), Numerical_Orbital_Lm::Psi_Type::Psi,
                             values.data(), 65, 0.1, 0.01, false, true, true);
    return orbital;
}

struct Center2OrbComponents : testing::Test
{
    ORB_gaunt_table gaunt;
    ModuleBase::Sph_Bessel_Recursive::D2 bessel;
    std::vector<Numerical_Orbital_Lm> basis;
    std::vector<ModuleBase::Vector3<double>> positions; // on site, inside, at the edge and outside
    const ModuleBase::Vector3<double> origin{0.3, -0.2, 0.1};

    void SetUp() override
    {
        gaunt.init_Gaunt_CH(4);
        gaunt.init_Gaunt(4);
        bessel.set_dx(0.001);
        bessel.cal_jlx(7, 405, 65);
        const int angular[] = {0, 1, 2, 1};
        const int lengths[] = {81, 101, 81, 101};
        for (int i = 0; i < 4; ++i)
        {
            basis.push_back(make_orbital(angular[i], i, lengths[i]));
        }
        for (const double distance: {0.0, 0.73, 3.17, 4.5})
        {
            positions.push_back(origin + ModuleBase::Vector3<double>(0.8, 0.36, 0.48) * distance);
        }
    }
};

void compare(const double actual, const double expected)
{
    EXPECT_NEAR(actual, expected, 2e-11 * (1.0 + std::abs(expected)));
}
} // namespace

TEST_F(Center2OrbComponents, TwoCenter)
{
    std::vector<Center2_Orb::Orb11> orbitals;
    std::vector<std::pair<int, int>> shells;
    for (const Numerical_Orbital_Lm& a: basis)
    {
        for (const Numerical_Orbital_Lm& b: basis)
        {
            orbitals.emplace_back(a, b, &bessel, gaunt);
            orbitals.back().init_radial_table();
            shells.emplace_back(a.getL(), b.getL());
        }
    }
    double largest = 0.0;
    Center2_Orb::Orb11::Displacement displacement; // reused for all positions
    for (const ModuleBase::Vector3<double>& position: positions)
    {
        displacement.set(origin, position);
        for (std::size_t i = 0; i < orbitals.size(); ++i)
        {
            const int count_a = 2 * shells[i].first + 1;
            const int count_b = 2 * shells[i].second + 1;
            std::vector<double> values(count_a * count_b);
            orbitals[i].cal_overlap(displacement, values.data());
            for (int ma = 0; ma < count_a; ++ma)
            {
                for (int mb = 0; mb < count_b; ++mb)
                {
                    const double expected = orbitals[i].cal_overlap(origin, position, ma, mb);
                    compare(values[ma * count_b + mb], expected);
                    largest = std::max(largest, std::abs(expected));
                }
            }
        }
    }
    EXPECT_GT(largest, 1e-3);
}

TEST_F(Center2OrbComponents, ThreeOrbitals)
{
    const int triples[][3] = {{0, 1, 2}, {1, 2, 3}, {2, 1, 0}, {2, 2, 1}};
    double largest = 0.0;
    Center2_Orb::Orb11::Displacement displacement;
    for (const auto& triple: triples)
    {
        const Numerical_Orbital_Lm& a1 = basis[triple[0]];
        const Numerical_Orbital_Lm& a2 = basis[triple[1]];
        const Numerical_Orbital_Lm& b = basis[triple[2]];
        Center2_Orb::Orb21 orbital(a1, a2, b, &bessel, gaunt);
        orbital.init_radial_table();
        const int count_1 = 2 * a1.getL() + 1;
        const int count_2 = 2 * a2.getL() + 1;
        const int count_b = 2 * b.getL() + 1;
        std::vector<double> values;
        for (const ModuleBase::Vector3<double>& position: positions)
        {
            displacement.set(origin, position);
            orbital.cal_overlap(displacement, values);
            ASSERT_EQ(values.size(), static_cast<std::size_t>(count_1 * count_2 * count_b));
            for (int m1 = 0; m1 < count_1; ++m1)
            {
                for (int m2 = 0; m2 < count_2; ++m2)
                {
                    for (int mb = 0; mb < count_b; ++mb)
                    {
                        const double expected = orbital.cal_overlap(origin, position, m1, m2, mb);
                        compare(values[(m1 * count_2 + m2) * count_b + mb], expected);
                        largest = std::max(largest, std::abs(expected));
                    }
                }
            }
        }
    }
    EXPECT_GT(largest, 1e-3);
}
