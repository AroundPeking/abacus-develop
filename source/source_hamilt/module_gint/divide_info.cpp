#include "divide_info.h"

namespace ModuleGint
{
namespace
{
std::vector<GridBox> gather_boxes(const GridBox &own, const ModuleBase::CommunicationDomain &comm)
{
    const int numbers = 6;
    const int nproc = comm.size();
    std::vector<int> values(numbers * nproc, 0);
    int *mine = values.data() + numbers * comm.rank();
    mine[0] = own.start.x;
    mine[1] = own.start.y;
    mine[2] = own.start.z;
    mine[3] = own.size.x;
    mine[4] = own.size.y;
    mine[5] = own.size.z;
    comm.sum(values.data(), numbers * nproc);
    std::vector<GridBox> boxes(nproc);
    for (int ip = 0; ip < nproc; ++ip)
    {
        const int *box = values.data() + numbers * ip;
        boxes[ip].start = Vec3i(box[0], box[1], box[2]);
        boxes[ip].size = Vec3i(box[3], box[4], box[5]);
    }
    return boxes;
}
} // namespace

DivideInfo::DivideInfo(
    const GridBox &slab,
    const std::vector<int> &orbitals,
    const ModuleBase::CommunicationDomain &comm,
    std::shared_ptr<const UnitCellInfo> unitcell_info)
    : unitcell_info_(unitcell_info)
{
    const GridBox box = redivide_(slab, orbitals, comm);
    localcell_info_ = std::make_shared<LocalCellInfo>(
        box.start.x, box.start.y, box.start.z, box.size.x, box.size.y, box.size.z, unitcell_info_);
}

GridBox DivideInfo::redivide_(
    const GridBox &slab, const std::vector<int> &orbitals, const ModuleBase::CommunicationDomain &comm)
{
    const int nproc = comm.size();
    const Vec3i dims(unitcell_info_->get_nbx(), unitcell_info_->get_nby(), unitcell_info_->get_nbz());
    const int cells = unitcell_info_->get_bgrids_num();
    if (nproc == 1 || cells < nproc)
    {
        return slab;
    }
    const std::vector<GridBox> slabs = gather_boxes(slab, comm);
    int covered = 0;
    for (const GridBox &other : slabs)
    {
        covered += other.volume();
    }
    if (covered != cells)
    {
        // Several process pools hold the grid. Each of them keeps its own slabs.
        return slab;
    }

    long long total = 0;
    std::vector<long long> costs(cells);
    for (int i = 0; i < cells; ++i)
    {
        costs[i] = grid_cost(orbitals[i]);
        total += costs[i];
    }
    // Up to 20 % more work than the average is not worth the extra data movement.
    const long long slab_cost = max_box_cost(costs, dims, slabs);
    if (5 * slab_cost * nproc <= 6 * total)
    {
        return slab;
    }
    const std::shared_ptr<const BigGridInfo> bgrid = unitcell_info_->get_bgrid_info();
    const Vec3d cell_length(
        bgrid->get_cartesian_coord(Vec3i(1, 0, 0)).norm(), bgrid->get_cartesian_coord(Vec3i(0, 1, 0)).norm(),
        bgrid->get_cartesian_coord(Vec3i(0, 0, 1)).norm());
    const std::vector<GridBox> boxes = partition_grid(costs, dims, cell_length, nproc);
    if (max_box_cost(costs, dims, boxes) >= slab_cost)
    {
        return slab;
    }
    const Vec3i mesh(bgrid->get_nmx(), bgrid->get_nmy(), bgrid->get_nmz());
    redistribution_ = std::make_shared<GridRedistribution>(comm, slabs, boxes, mesh);
    return boxes[comm.rank()];
}

} // namespace ModuleGint
