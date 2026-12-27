#include "grid_partition.h"

#include <algorithm>
#include <stdexcept>

namespace ModuleGint
{
namespace
{
int component(const Vec3i &v, const int axis)
{
    if (axis == 0)
    {
        return v.x;
    }
    return axis == 1 ? v.y : v.z;
}

int &component(Vec3i &v, const int axis)
{
    if (axis == 0)
    {
        return v.x;
    }
    return axis == 1 ? v.y : v.z;
}

// Cost of every plane of the box perpendicular to each axis.
std::vector<std::vector<long long>> plane_costs(
    const std::vector<long long> &costs, const Vec3i &dims, const GridBox &box)
{
    std::vector<std::vector<long long>> planes(3);
    planes[0].assign(box.size.x, 0);
    planes[1].assign(box.size.y, 0);
    planes[2].assign(box.size.z, 0);
    for (int ix = 0; ix < box.size.x; ++ix)
    {
        for (int iy = 0; iy < box.size.y; ++iy)
        {
            const size_t row = static_cast<size_t>(box.start.x + ix) * dims.y + box.start.y + iy;
            const size_t first = row * dims.z + box.start.z;
            for (int iz = 0; iz < box.size.z; ++iz)
            {
                const long long cost = costs[first + iz];
                planes[0][ix] += cost;
                planes[1][iy] += cost;
                planes[2][iz] += cost;
            }
        }
    }
    return planes;
}

// Number of planes between the first and the last one with work. All planes count if none has any.
int working_planes(const std::vector<long long> &planes)
{
    const int count = static_cast<int>(planes.size());
    int first = 0;
    while (first < count && planes[first] == 0)
    {
        ++first;
    }
    if (first == count)
    {
        return count;
    }
    int last = count - 1;
    while (planes[last] == 0)
    {
        --last;
    }
    return last - first + 1;
}

// Pick the cut that brings both sides closest to their share. Return 0 if no cut leaves
// at least one cell for every part.
int best_cut(const std::vector<long long> &planes, const long long area, const int left_parts, const int right_parts)
{
    long long total = 0;
    for (const long long cost : planes)
    {
        total += cost;
    }
    const int count = static_cast<int>(planes.size());
    int cut = 0;
    long long best = 0;
    long long left = 0;
    for (int i = 1; i < count; ++i)
    {
        // Split regions without any work by volume.
        left += total == 0 ? area : planes[i - 1];
        const long long all = total == 0 ? area * count : total;
        if (i * area < left_parts || (count - i) * area < right_parts)
        {
            continue;
        }
        // left / left_parts and right / right_parts, both scaled by left_parts * right_parts
        const long long load = std::max(left * right_parts, (all - left) * left_parts);
        if (cut == 0 || load < best)
        {
            best = load;
            cut = i;
        }
    }
    return cut;
}

void split(
    const std::vector<long long> &costs,
    const Vec3i &dims,
    const Vec3d &cell_length,
    const GridBox &box,
    const int first,
    const int parts,
    std::vector<GridBox> &boxes)
{
    if (parts == 1)
    {
        boxes[first] = box;
        return;
    }
    const std::vector<std::vector<long long>> planes = plane_costs(costs, dims, box);
    const double lengths[3] = {cell_length.x, cell_length.y, cell_length.z};
    int axis = -1;
    double longest = 0.0;
    for (int i = 0; i < 3; ++i)
    {
        const double extent = working_planes(planes[i]) * lengths[i];
        if (planes[i].size() > 1 && (axis < 0 || extent > longest))
        {
            axis = i;
            longest = extent;
        }
    }
    const int count = component(box.size, axis);
    const int area = box.volume() / count;
    int left_parts = parts / 2;
    int cut = best_cut(planes[axis], area, left_parts, parts - left_parts);
    if (cut == 0)
    {
        // Almost as many parts as cells: hand out the parts by volume.
        cut = count / 2;
        left_parts = std::min(cut * area, parts - 1);
    }
    GridBox left = box;
    GridBox right = box;
    component(left.size, axis) = cut;
    component(right.start, axis) += cut;
    component(right.size, axis) -= cut;
    split(costs, dims, cell_length, left, first, left_parts, boxes);
    split(costs, dims, cell_length, right, first + left_parts, parts - left_parts, boxes);
}
} // namespace

long long grid_cost(const int orbitals)
{
    const long long linear_part = 64;
    return orbitals * (orbitals + linear_part);
}

long long box_cost(const std::vector<long long> &costs, const Vec3i &dims, const GridBox &box)
{
    const std::vector<std::vector<long long>> planes = plane_costs(costs, dims, box);
    long long total = 0;
    for (const long long cost : planes[0])
    {
        total += cost;
    }
    return total;
}

long long max_box_cost(const std::vector<long long> &costs, const Vec3i &dims, const std::vector<GridBox> &boxes)
{
    long long largest = 0;
    for (const GridBox &box : boxes)
    {
        largest = std::max(largest, box_cost(costs, dims, box));
    }
    return largest;
}

std::vector<GridBox> partition_grid(
    const std::vector<long long> &costs,
    const Vec3i &dims,
    const Vec3d &cell_length,
    const int parts)
{
    GridBox whole;
    whole.start = Vec3i(0, 0, 0);
    whole.size = dims;
    if (parts < 1 || whole.volume() < parts || costs.size() != static_cast<size_t>(whole.volume()))
    {
        throw std::invalid_argument("partition_grid needs one cost per cell and one cell per part.");
    }
    std::vector<GridBox> boxes(parts);
    split(costs, dims, cell_length, whole, 0, parts, boxes);
    return boxes;
}

} // namespace ModuleGint
