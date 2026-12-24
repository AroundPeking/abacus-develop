#include "../exx_lri.h"

#include <array>
#include <gtest/gtest.h>
#include <map>
#include <utility>
#include <vector>

using Cell = std::array<int, 3>;

TEST(AfmSpinFlip, FindsHalfTranslationAndShiftsBlocks)
{
    using RealBlocks = std::map<int, std::map<std::pair<int, Cell>, RI::Tensor<double>>>;
    const std::vector<std::array<double, 3>> frac = {
        {{0.25, 0.25, 0.25}},
        {{0.75, 0.75, 0.75}},
        {{0.0, 0.0, 0.0}},
        {{0.5, 0.5, 0.5}},
    };
    const std::vector<int> species = {0, 0, 1, 1};
    const std::vector<ExxLriDetail::AfmShift> shifts =
        ExxLriDetail::find_afm_translations(frac, species, 1e-6);
    ASSERT_EQ(shifts.size(), 1u);
    EXPECT_EQ(shifts[0].perm, (std::vector<int>{1, 0, 3, 2}));
    const Cell period{{6, 6, 6}};
    RealBlocks up;
    RI::Tensor<double> t({2, 2});
    t.ptr()[0] = 1.25;
    t.ptr()[1] = -0.5;
    t.ptr()[2] = 0.75;
    t.ptr()[3] = 2.0;
    up[2][{3, Cell{{2, 2, 2}}}] = t;
    RealBlocks shifted;
    ASSERT_TRUE(ExxLriDetail::shift_blocks_translation(up, shifts[0], period, shifted));
    // (Ni1, Ni2, (2,2,2)) -> (Ni2, Ni1, (2,2,2)+(1,1,1)) folded onto [-3,3) -> (-3,-3,-3).
    ASSERT_TRUE(shifted.count(3));
    ASSERT_TRUE(shifted.at(3).count({2, Cell{{-3, -3, -3}}}));
    double scale = 0.0;
    EXPECT_DOUBLE_EQ(ExxLriDetail::compare_block_maps(shifted, shifted, &scale), 0.0);
    EXPECT_DOUBLE_EQ(scale, 2.0);
    RealBlocks modified = shifted;
    RI::Tensor<double> t2({2, 2});
    t2.ptr()[0] = 1.30;
    t2.ptr()[1] = -0.5;
    t2.ptr()[2] = 0.75;
    t2.ptr()[3] = 2.0;
    modified[3][{2, Cell{{-3, -3, -3}}}] = t2;
    EXPECT_NEAR(ExxLriDetail::compare_block_maps(shifted, modified, &scale), 0.05, 1e-12);

    // Even MP mesh: k0 * P = (2.5, 2.5, 2.5) flips sign when a cell index wraps by P=6.
    RealBlocks mp_up;
    mp_up[1][{2, Cell{{0, 0, -3}}}] = t;
    RealBlocks mp_shifted;
    ASSERT_TRUE(ExxLriDetail::shift_blocks_translation(
        mp_up, shifts[0], period, mp_shifted, std::array<double, 3>{{2.5, 2.5, 2.5}}));
    // (O2, Ni1, (0,0,-3)) -> (O1, Ni2, (-1,-1,-4)) wrapped onto (-1,-1,2), wrap=(0,0,-1), phase=-1.
    ASSERT_TRUE(mp_shifted.count(0));
    ASSERT_TRUE(mp_shifted.at(0).count({3, Cell{{-1, -1, 2}}}));
    EXPECT_DOUBLE_EQ(mp_shifted.at(0).at({3, Cell{{-1, -1, 2}}}).ptr()[0], -1.25);
    EXPECT_DOUBLE_EQ(mp_shifted.at(0).at({3, Cell{{-1, -1, 2}}}).ptr()[3], -2.0);
    // Original tensor must remain unmodified.
    EXPECT_DOUBLE_EQ(mp_up.at(1).at({2, Cell{{0, 0, -3}}}).ptr()[0], 1.25);
}
