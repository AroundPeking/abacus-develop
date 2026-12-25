#include "../rpa_gamma_elpa.h"

#include <RI/global/Tensor.h>
#include <gtest/gtest.h>

#include <cstdlib>
#include <string>

namespace
{
using ModuleRI::GammaOverlapMap;
using ModuleRI::project_gamma_elpa;
using Tensor = RI::Tensor<std::complex<double>>;
const std::array<double, 3> origin = {0, 0, 0};

TEST(RpaGammaElpa, IneligibleInputsReturnBeforeDeviceAccess)
{
    GammaOverlapMap ss;
    GammaOverlapMap sf;
    const std::array<double, 3> shifted = {0.125, 0, 0};
    ss[0][{0, shifted}] = Tensor({2, 2});
    sf[0][{0, shifted}] = Tensor({2, 3});
    EXPECT_FALSE(project_gamma_elpa(1, 1, 0.1, ss, sf));
    ss.clear();
    sf.clear();
    auto& a = ss[0][{0, origin}] = Tensor({2, 2});
    auto& b = sf[0][{0, origin}] = Tensor({2, 3});
    a(0, 0) = 4.;
    a(1, 1) = 2.;
    b(0, 1) = 3.;
    EXPECT_FALSE(project_gamma_elpa(2, 1, 0.1, ss, sf));
    EXPECT_FALSE(project_gamma_elpa(1, 2, 0.1, ss, sf));
    b(1, 2) = {1., 1.e-100};
    EXPECT_FALSE(project_gamma_elpa(1, 1, 0.1, ss, sf));
    EXPECT_EQ(b(1, 2), std::complex<double>(1., 1.e-100));
    b(1, 2) = 1.;
    a(0, 1) = 0.1;
    EXPECT_FALSE(project_gamma_elpa(1, 1, 0.1, ss, sf));
    EXPECT_EQ(a(0, 1), std::complex<double>(0.1));
    EXPECT_EQ(b(0, 1), std::complex<double>(3.));
    b = Tensor({1, 3});
    EXPECT_THROW(project_gamma_elpa(1, 1, 0.1, ss, sf), std::runtime_error);
}

TEST(RpaGammaElpa, RealProjectionWithTruncationAndMultiplePanels)
{
    const char* request = std::getenv("ABACUS_RPA_GAMMA_GPU");
    if (!request || std::string(request) != "1")
    {
        GTEST_SKIP() << "Set ABACUS_RPA_GAMMA_GPU=1 on a single AMD GPU.";
    }

    // A two-atom 3 x 3 matrix with eigenvalues 4, 2 and 0.25. The third
    // eigenvector is discarded. Two panels split the second atom's columns.
    GammaOverlapMap ss;
    GammaOverlapMap sf;
    const std::size_t rows[] = {1, 2};
    const std::size_t cols[] = {2, 3};
    for (int i = 0; i < 2; ++i)
    {
        for (int j = 0; j < 2; ++j)
        {
            ss[i][{j, origin}] = Tensor({rows[i], rows[j]});
            auto& b = sf[i][{j, origin}] = Tensor({rows[i], cols[j]});
            for (std::size_t k = 0; k < cols[j]; ++k)
            {
                b(0, k) = (i + 1) * (1. + j * 2 + k);
                if (i == 1)
                {
                    b(1, k) = 7.;
                }
            }
        }
    }
    ss[0][{0, origin}](0, 0) = 3.;
    ss[0][{1, origin}](0, 0) = 1.;
    ss[1][{0, origin}](0, 0) = 1.;
    ss[1][{1, origin}](0, 0) = 3.;
    ss[1][{1, origin}](1, 1) = 0.25;
    ASSERT_TRUE(project_gamma_elpa(1, 1, 0.125, ss, sf));
    for (int j = 0; j < 2; ++j)
    {
        const auto& top = sf.at(0).at({j, origin});
        const auto& bottom = sf.at(1).at({j, origin});
        for (std::size_t k = 0; k < cols[j]; ++k)
        {
            const double x = 1. + j * 2 + k;
            EXPECT_LT(std::abs(top(0, k) - x / 8.), 1.e-12);
            EXPECT_LT(std::abs(bottom(0, k) - 5. * x / 8.), 1.e-12);
            EXPECT_LT(std::abs(bottom(1, k)), 1.e-12);
        }
    }
}
} // namespace
