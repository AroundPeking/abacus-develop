#include "../grid_redistribution.h"

#include "gtest/gtest.h"
#include <complex>
#include <mpi.h>
#include <vector>

using ModuleGint::GridBox;
using ModuleGint::GridRedistribution;
using ModuleGint::Vec3d;
using ModuleGint::Vec3i;

namespace
{
const Vec3i dims(5, 6, 9);
const Vec3i mesh(2, 1, 3);

// z slabs, the last process owns none
std::vector<GridBox> make_slabs(const int nproc)
{
    std::vector<GridBox> slabs(nproc);
    int start = 0;
    for (int ip = 0; ip < nproc; ++ip)
    {
        const int workers = nproc > 1 ? nproc - 1 : 1;
        const int planes = ip < workers ? dims.z / workers + (ip < dims.z % workers ? 1 : 0) : 0;
        slabs[ip].start = Vec3i(0, 0, start);
        slabs[ip].size = Vec3i(dims.x, dims.y, planes);
        start += planes;
    }
    return slabs;
}

std::vector<GridBox> make_boxes(const int nproc)
{
    std::vector<long long> costs(dims.x * dims.y * dims.z);
    for (size_t i = 0; i < costs.size(); ++i)
    {
        costs[i] = (i * 31) % 17;
    }
    return ModuleGint::partition_grid(costs, dims, Vec3d(1.0, 1.0, 0.5), nproc);
}

// A value that names the meshgrid of the unit cell.
std::vector<double> global_values(const GridBox &block, const double shift)
{
    std::vector<double> values;
    for (int ix = block.start.x * mesh.x; ix < (block.start.x + block.size.x) * mesh.x; ++ix)
    {
        for (int iy = block.start.y * mesh.y; iy < (block.start.y + block.size.y) * mesh.y; ++iy)
        {
            for (int iz = block.start.z * mesh.z; iz < (block.start.z + block.size.z) * mesh.z; ++iz)
            {
                values.push_back(ix * 10000 + iy * 100 + iz + shift);
            }
        }
    }
    return values;
}
} // namespace

class GridRedistributionTest : public testing::Test
{
  protected:
    void SetUp() override
    {
        comm = ModuleBase::world_comm_domain();
        slabs = make_slabs(comm.size());
        boxes = make_boxes(comm.size());
        slab = slabs[comm.rank()];
        box = boxes[comm.rank()];
    }
    ModuleBase::CommunicationDomain comm;
    std::vector<GridBox> slabs;
    std::vector<GridBox> boxes;
    GridBox slab;
    GridBox box;
};

TEST_F(GridRedistributionTest, InputFields)
{
    const GridRedistribution moves(comm, slabs, boxes, mesh);
    const std::vector<double> first = global_values(slab, 0.25);
    const std::vector<double> second = global_values(slab, 0.5);
    ASSERT_EQ(first.size(), static_cast<size_t>(moves.slab_points()));
    const std::vector<const double *> fields = {first.data(), second.data()};
    const ModuleGint::BoxInput input(&moves, fields);
    const std::vector<double> expected_first = global_values(box, 0.25);
    const std::vector<double> expected_second = global_values(box, 0.5);
    ASSERT_EQ(expected_first.size(), static_cast<size_t>(moves.box_points()));
    for (size_t i = 0; i < expected_first.size(); ++i)
    {
        ASSERT_EQ(input.fields()[0][i], expected_first[i]);
        ASSERT_EQ(input.fields()[1][i], expected_second[i]);
    }
}

TEST_F(GridRedistributionTest, OutputFieldsKeepOldValuesAndAddNewOnes)
{
    const GridRedistribution moves(comm, slabs, boxes, mesh);
    std::vector<std::complex<double>> field;
    for (const double value : global_values(slab, 0.0))
    {
        field.push_back(std::complex<double>(value, -value));
    }
    const std::vector<std::complex<double> *> fields(1, field.data());
    ModuleGint::BoxOutput<std::complex<double>> output(&moves, fields);
    for (int i = 0; i < moves.box_points(); ++i)
    {
        output.fields()[0][i] += std::complex<double>(1.0, 2.0);
    }
    output.store();
    const std::vector<double> expected = global_values(slab, 0.0);
    for (size_t i = 0; i < expected.size(); ++i)
    {
        ASSERT_EQ(field[i], std::complex<double>(expected[i] + 1.0, 2.0 - expected[i]));
    }
}

TEST_F(GridRedistributionTest, NoRedistributionUsesTheOriginalMemory)
{
    std::vector<double> field(4, 1.0);
    const ModuleGint::BoxInput input(nullptr, field.data());
    EXPECT_EQ(input.fields()[0], field.data());
    ModuleGint::BoxOutput<double> output(nullptr, std::vector<double *>(1, field.data()));
    EXPECT_EQ(output.fields()[0], field.data());
    output.store();
    EXPECT_EQ(field[0], 1.0);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    testing::InitGoogleTest(&argc, argv);
    const int result = RUN_ALL_TESTS();
    MPI_Finalize();
    return result;
}
