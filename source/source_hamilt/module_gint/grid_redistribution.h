#ifndef ABACUS_SOURCE_HAMILT_MODULE_GINT_GRID_REDISTRIBUTION_H
#define ABACUS_SOURCE_HAMILT_MODULE_GINT_GRID_REDISTRIBUTION_H

#include "grid_partition.h"
#include "source_base/parallel_cell.h"
#include <vector>

namespace ModuleGint
{

// Moves real-space fields between the slabs of the FFT grid and the boxes of the grid integration.
// Both sides store the meshgrids of their own block with z as the fastest index.
class GridRedistribution
{
  public:
    // slabs and boxes hold one block of big grids per process and each covers the whole cell once.
    // mesh is the number of meshgrids of a big grid along the three directions.
    GridRedistribution(
        const ModuleBase::CommunicationDomain &comm,
        const std::vector<GridBox> &slabs,
        const std::vector<GridBox> &boxes,
        const Vec3i &mesh);

    int slab_points() const { return slab_.own.volume(); }
    int box_points() const { return box_.own.volume(); }

    template <typename T>
    void to_boxes(const T *slab, T *box) const;

    template <typename T>
    void to_slabs(const T *box, T *slab) const;

  private:
    // The local block in units of meshgrids and the piece of it shared with every process.
    struct Side
    {
        GridBox own;
        std::vector<GridBox> pieces;
        std::vector<int> counts;
        std::vector<int> displs;
    };

    static Side make_side(const GridBox &own, const std::vector<GridBox> &others, const Vec3i &mesh);

    template <typename T>
    void exchange(const Side &from, const T *input, const Side &to, T *output) const;

    ModuleBase::CommunicationDomain comm_;
    Side slab_;
    Side box_;
};

// Read-only fields for the grid integration. The original pointers are used as they are when
// there is no redistribution.
class BoxInput
{
  public:
    BoxInput(const GridRedistribution *redistribution, const std::vector<const double *> &slabs);
    BoxInput(const GridRedistribution *redistribution, const double *slab);
    BoxInput(const BoxInput &) = delete;
    BoxInput &operator=(const BoxInput &) = delete;

    const std::vector<const double *> &fields() const { return fields_; }

  private:
    std::vector<double> buffer_;
    std::vector<const double *> fields_;
};

// Fields that the grid integration updates. store() brings them back to the slabs.
template <typename T>
class BoxOutput
{
  public:
    BoxOutput(const GridRedistribution *redistribution, const std::vector<T *> &slabs);
    BoxOutput(const BoxOutput &) = delete;
    BoxOutput &operator=(const BoxOutput &) = delete;

    // The fields are contiguous in memory if they are redistributed.
    T **fields() { return fields_.data(); }
    void store();

  private:
    const GridRedistribution *redistribution_ = nullptr;
    std::vector<T *> slabs_;
    std::vector<T> buffer_;
    std::vector<T *> fields_;
};

} // namespace ModuleGint

#endif // ABACUS_SOURCE_HAMILT_MODULE_GINT_GRID_REDISTRIBUTION_H
