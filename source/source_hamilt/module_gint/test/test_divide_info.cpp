#include "../divide_info.h"

#include "gtest/gtest.h"
#include <memory>
#include <mpi.h>
#include <vector>

using ModuleGint::DivideInfo;
using ModuleGint::GridBox;
using ModuleGint::UnitCellInfo;
using ModuleGint::Vec3d;
using ModuleGint::Vec3i;

namespace
{
const int nbx = 12;
const int nby = 12;
const int nbz = 16;

std::shared_ptr<const UnitCellInfo> make_cell()
{
    const Vec3d a1(12.0, 0.0, 0.0);
    const Vec3d a2(0.0, 12.0, 0.0);
    const Vec3d a3(0.0, 0.0, 16.0);
    return std::make_shared<UnitCellInfo>(a1, a2, a3, nbx, nby, nbz, 2 * nbx, 2 * nby, 3 * nbz);
}

// The uniform slabs of the FFT grid.
GridBox make_slab(const ModuleBase::CommunicationDomain &comm)
{
    const int planes = nbz / comm.size();
    GridBox slab;
    slab.start = Vec3i(0, 0, planes * comm.rank());
    slab.size = Vec3i(nbx, nby, planes);
    return slab;
}

int sum(const ModuleBase::CommunicationDomain &comm, int value)
{
    comm.sum(&value, 1);
    return value;
}

// Orbitals on the planes first <= z < last only.
std::vector<int> layer_orbitals(const int first, const int last)
{
    std::vector<int> orbitals(nbx * nby * nbz, 0);
    for (size_t i = 0; i < orbitals.size(); ++i)
    {
        const int iz = i % nbz;
        orbitals[i] = (iz >= first && iz < last) ? 50 : 0;
    }
    return orbitals;
}
} // namespace

TEST(DivideInfo, KeepsBalancedSlabs)
{
    const ModuleBase::CommunicationDomain comm = ModuleBase::world_comm_domain();
    const GridBox slab = make_slab(comm);
    const DivideInfo info(slab, layer_orbitals(0, nbz), comm, make_cell());
    EXPECT_EQ(info.get_redistribution(), nullptr);
    EXPECT_EQ(info.get_localcell_info()->get_startidx_bz(), slab.start.z);
    EXPECT_EQ(info.get_localcell_info()->get_bgrids_num(), slab.volume());
}

TEST(DivideInfo, KeepsSlabsOfSeveralPools)
{
    const ModuleBase::CommunicationDomain comm = ModuleBase::world_comm_domain();
    GridBox whole;
    whole.start = Vec3i(0, 0, 0);
    whole.size = Vec3i(nbx, nby, nbz);
    const DivideInfo info(whole, layer_orbitals(0, 4), comm, make_cell());
    EXPECT_EQ(info.get_redistribution(), nullptr);
    EXPECT_EQ(info.get_localcell_info()->get_bgrids_num(), whole.volume());
}

TEST(DivideInfo, BalancesLayerInVacuum)
{
    const ModuleBase::CommunicationDomain comm = ModuleBase::world_comm_domain();
    if (comm.size() == 1)
    {
        GTEST_SKIP() << "One process owns the whole grid.";
    }
    const std::vector<int> orbitals = layer_orbitals(6, 10);
    const std::shared_ptr<const UnitCellInfo> cell = make_cell();
    const DivideInfo info(make_slab(comm), orbitals, comm, cell);
    ASSERT_NE(info.get_redistribution(), nullptr);

    const std::shared_ptr<const ModuleGint::LocalCellInfo> local = info.get_localcell_info();
    int work = 0;
    for (int i = 0; i < local->get_bgrids_num(); ++i)
    {
        work += orbitals[local->get_bgrid_global_idx_1D(i)];
    }
    EXPECT_EQ(comm.max(work) * comm.size(), sum(comm, work));
    EXPECT_EQ(sum(comm, local->get_bgrids_num()), nbx * nby * nbz);
    EXPECT_EQ(info.get_redistribution()->box_points(), local->get_mgrids_num());

    // Every box point receives the value of the same meshgrid of the unit cell.
    const ModuleGint::GridRedistribution &moves = *info.get_redistribution();
    const ModuleGint::LocalCellInfo slab(0, 0, make_slab(comm).start.z, nbx, nby, nbz / comm.size(), cell);
    std::vector<double> source(moves.slab_points());
    for (size_t i = 0; i < source.size(); ++i)
    {
        source[i] = slab.get_mgrid_global_idx_1D(i);
    }
    const ModuleGint::BoxInput input(&moves, source.data());
    for (int i = 0; i < local->get_mgrids_num(); ++i)
    {
        ASSERT_EQ(input.fields()[0][i], local->get_mgrid_global_idx_1D(i));
    }
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    testing::InitGoogleTest(&argc, argv);
    const int result = RUN_ALL_TESTS();
    MPI_Finalize();
    return result;
}
