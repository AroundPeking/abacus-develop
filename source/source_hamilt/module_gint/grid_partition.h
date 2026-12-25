#ifndef ABACUS_SOURCE_HAMILT_MODULE_GINT_GRID_PARTITION_H
#define ABACUS_SOURCE_HAMILT_MODULE_GINT_GRID_PARTITION_H

#include "gint_type.h"
#include <vector>

namespace ModuleGint
{

// A rectangular block of grid cells, given by its first cell and its extent.
struct GridBox
{
    Vec3i start;
    Vec3i size;

    int volume() const { return size.x * size.y * size.z; }
};

// Work of one big grid that carries this many orbitals: the pair products grow with
// the square of the number, the orbital values and the potential weights linearly.
long long grid_cost(const int orbitals);

// Sum of the costs inside one box. The cost index is z + dims.z * (y + dims.y * x).
long long box_cost(const std::vector<long long> &costs, const Vec3i &dims, const GridBox &box);

// The largest cost over the boxes.
long long max_box_cost(const std::vector<long long> &costs, const Vec3i &dims, const std::vector<GridBox> &boxes);

// Cut the whole grid into one box per part with nearly equal cost. Every cut is made across the
// longest side of the region that has work, which keeps the atoms of one box close together.
// cell_length holds the edge lengths of one cell. The grid needs at least as many cells as parts.
std::vector<GridBox> partition_grid(
    const std::vector<long long> &costs,
    const Vec3i &dims,
    const Vec3d &cell_length,
    const int parts);

} // namespace ModuleGint

#endif // ABACUS_SOURCE_HAMILT_MODULE_GINT_GRID_PARTITION_H
