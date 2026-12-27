#pragma once

#include "grid_partition.h"
#include "grid_redistribution.h"
#include "localcell_info.h"
#include "source_base/parallel_cell.h"
#include "unitcell_info.h"
#include <memory>
#include <vector>

namespace ModuleGint
{

// Chooses the big grids that this process integrates. The slabs of the FFT grid are kept when
// their work is balanced. Otherwise, e.g. for a layer in vacuum, the cell is cut into boxes of
// nearly equal work.
class DivideInfo
{
  public:
    // slab is the block of big grids of this process on the FFT grid.
    // orbitals counts the orbitals on every big grid of the unit cell, the same on all processes.
    DivideInfo(
        const GridBox &slab,
        const std::vector<int> &orbitals,
        const ModuleBase::CommunicationDomain &comm,
        std::shared_ptr<const UnitCellInfo> unitcell_info);

    // getter functions
    std::shared_ptr<const LocalCellInfo> get_localcell_info() const { return localcell_info_; }

    // Null if the slabs are kept.
    std::shared_ptr<const GridRedistribution> get_redistribution() const { return redistribution_; }

  private:
    // Return the box of this process and set redistribution_, or return the slab.
    GridBox redivide_(
        const GridBox &slab, const std::vector<int> &orbitals, const ModuleBase::CommunicationDomain &comm);

    // the unitcell info
    std::shared_ptr<const UnitCellInfo> unitcell_info_;

    // the localcell info
    std::shared_ptr<const LocalCellInfo> localcell_info_;

    std::shared_ptr<const GridRedistribution> redistribution_;
};

}