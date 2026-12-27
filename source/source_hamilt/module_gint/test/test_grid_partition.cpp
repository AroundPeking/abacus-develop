#include "../grid_partition.h"

#include "gtest/gtest.h"
#include <vector>

using ModuleGint::GridBox;
using ModuleGint::Vec3d;
using ModuleGint::Vec3i;

namespace
{
int cell_index(const Vec3i &dims, const int ix, const int iy, const int iz)
{
    return iz + dims.z * (iy + dims.y * ix);
}

// Every cell belongs to exactly one box and no box is empty.
void expect_cover(const std::vector<GridBox> &boxes, const Vec3i &dims)
{
    std::vector<int> owners(dims.x * dims.y * dims.z, 0);
    for (const GridBox &box : boxes)
    {
        EXPECT_GT(box.volume(), 0);
        for (int ix = box.start.x; ix < box.start.x + box.size.x; ++ix)
        {
            for (int iy = box.start.y; iy < box.start.y + box.size.y; ++iy)
            {
                for (int iz = box.start.z; iz < box.start.z + box.size.z; ++iz)
                {
                    ++owners.at(cell_index(dims, ix, iy, iz));
                }
            }
        }
    }
    for (const int count : owners)
    {
        EXPECT_EQ(count, 1);
    }
}

// A layer in the middle of a cell with vacuum above and below.
std::vector<long long> layer_costs(const Vec3i &dims, const int first, const int last)
{
    std::vector<long long> costs(dims.x * dims.y * dims.z, 0);
    for (int ix = 0; ix < dims.x; ++ix)
    {
        for (int iy = 0; iy < dims.y; ++iy)
        {
            for (int iz = first; iz <= last; ++iz)
            {
                costs[cell_index(dims, ix, iy, iz)] = ModuleGint::grid_cost(100);
            }
        }
    }
    return costs;
}
} // namespace

TEST(GridPartition, LayerInVacuumIsBalanced)
{
    const Vec3i dims(24, 24, 32);
    const Vec3d lengths(1.0, 1.0, 1.0);
    const int parts = 16;
    const std::vector<long long> costs = layer_costs(dims, 12, 19);
    const std::vector<GridBox> boxes = ModuleGint::partition_grid(costs, dims, lengths, parts);
    expect_cover(boxes, dims);

    GridBox whole;
    whole.start = Vec3i(0, 0, 0);
    whole.size = dims;
    const long long total = ModuleGint::box_cost(costs, dims, whole);
    EXPECT_EQ(ModuleGint::max_box_cost(costs, dims, boxes) * parts, total);
    // The layer is wide and thin, so that no box is cut along its normal.
    for (const GridBox &box : boxes)
    {
        EXPECT_EQ(box.size.z, dims.z);
    }
}

TEST(GridPartition, UnevenCountsAndCosts)
{
    const Vec3i dims(7, 9, 11);
    const Vec3d lengths(0.7, 1.1, 0.4);
    std::vector<long long> costs(dims.x * dims.y * dims.z);
    for (size_t i = 0; i < costs.size(); ++i)
    {
        costs[i] = (i * 7919) % 101;
    }
    for (const int parts : {1, 2, 3, 5, 8, 13, 64})
    {
        const std::vector<GridBox> boxes = ModuleGint::partition_grid(costs, dims, lengths, parts);
        EXPECT_EQ(boxes.size(), static_cast<size_t>(parts));
        expect_cover(boxes, dims);
    }
}

TEST(GridPartition, NoWorkAndOneCellPerPart)
{
    const Vec3i dims(3, 2, 2);
    const Vec3d lengths(1.0, 1.0, 1.0);
    const std::vector<long long> empty(dims.x * dims.y * dims.z, 0);
    expect_cover(ModuleGint::partition_grid(empty, dims, lengths, 5), dims);

    // All work sits in one cell, and there are as many parts as cells.
    std::vector<long long> single(empty);
    single[4] = 10;
    expect_cover(ModuleGint::partition_grid(single, dims, lengths, 12), dims);
    EXPECT_THROW(ModuleGint::partition_grid(single, dims, lengths, 13), std::invalid_argument);
}
