#include "grid_redistribution.h"

#include "source_base/parallel_device.h"
#include "source_base/timer.h"

#include <algorithm>
#include <complex>

namespace ModuleGint
{
namespace
{
GridBox to_meshgrids(const GridBox &box, const Vec3i &mesh)
{
    GridBox result;
    result.start = Vec3i(box.start.x * mesh.x, box.start.y * mesh.y, box.start.z * mesh.z);
    result.size = Vec3i(box.size.x * mesh.x, box.size.y * mesh.y, box.size.z * mesh.z);
    return result;
}

void intersect(const int start_a, const int size_a, const int start_b, const int size_b, int &start, int &size)
{
    start = std::max(start_a, start_b);
    size = std::max(0, std::min(start_a + size_a, start_b + size_b) - start);
}

GridBox intersect(const GridBox &a, const GridBox &b)
{
    GridBox result;
    intersect(a.start.x, a.size.x, b.start.x, b.size.x, result.start.x, result.size.x);
    intersect(a.start.y, a.size.y, b.start.y, b.size.y, result.start.y, result.size.y);
    intersect(a.start.z, a.size.z, b.start.z, b.size.z, result.start.z, result.size.z);
    return result;
}

// Position of the first meshgrid of row (ix, iy) of a piece inside the local block.
size_t row_offset(const GridBox &own, const GridBox &piece, const int ix, const int iy)
{
    const size_t x = piece.start.x - own.start.x + ix;
    const size_t y = piece.start.y - own.start.y + iy;
    const size_t z = piece.start.z - own.start.z;
    return (x * own.size.y + y) * own.size.z + z;
}
} // namespace

GridRedistribution::GridRedistribution(
    const ModuleBase::CommunicationDomain &comm,
    const std::vector<GridBox> &slabs,
    const std::vector<GridBox> &boxes,
    const Vec3i &mesh)
    : comm_(comm)
{
    const int rank = comm_.rank();
    slab_ = make_side(slabs[rank], boxes, mesh);
    box_ = make_side(boxes[rank], slabs, mesh);
}

GridRedistribution::Side GridRedistribution::make_side(
    const GridBox &own, const std::vector<GridBox> &others, const Vec3i &mesh)
{
    Side side;
    side.own = to_meshgrids(own, mesh);
    int offset = 0;
    for (const GridBox &other : others)
    {
        const GridBox piece = intersect(side.own, to_meshgrids(other, mesh));
        side.pieces.push_back(piece);
        side.counts.push_back(piece.volume());
        side.displs.push_back(offset);
        offset += piece.volume();
    }
    return side;
}

template <typename T>
void GridRedistribution::exchange(const Side &from, const T *input, const Side &to, T *output) const
{
    ModuleBase::timer::start("GridRedistribution", "exchange");
    const int peers = static_cast<int>(from.pieces.size());
    std::vector<T> packed(from.own.volume());
    std::vector<T> received(to.own.volume());
#pragma omp parallel for schedule(dynamic)
    for (int ip = 0; ip < peers; ++ip)
    {
        const GridBox &piece = from.pieces[ip];
        if (piece.volume() == 0)
        {
            continue;
        }
        T *target = packed.data() + from.displs[ip];
        for (int ix = 0; ix < piece.size.x; ++ix)
        {
            for (int iy = 0; iy < piece.size.y; ++iy)
            {
                const T *row = input + row_offset(from.own, piece, ix, iy);
                target = std::copy(row, row + piece.size.z, target);
            }
        }
    }
#ifdef __MPI
    const MPI_Comm communicator = comm_.communicator();
    Parallel_Common::alltoallv_data(
        packed.data(), from.counts.data(), from.displs.data(), received.data(), to.counts.data(), to.displs.data(),
        communicator);
#else
    received.swap(packed);
#endif
#pragma omp parallel for schedule(dynamic)
    for (int ip = 0; ip < peers; ++ip)
    {
        const GridBox &piece = to.pieces[ip];
        if (piece.volume() == 0)
        {
            continue;
        }
        const T *source = received.data() + to.displs[ip];
        for (int ix = 0; ix < piece.size.x; ++ix)
        {
            for (int iy = 0; iy < piece.size.y; ++iy)
            {
                std::copy(source, source + piece.size.z, output + row_offset(to.own, piece, ix, iy));
                source += piece.size.z;
            }
        }
    }
    ModuleBase::timer::end("GridRedistribution", "exchange");
}

template <typename T>
void GridRedistribution::to_boxes(const T *slab, T *box) const
{
    exchange(slab_, slab, box_, box);
}

template <typename T>
void GridRedistribution::to_slabs(const T *box, T *slab) const
{
    exchange(box_, box, slab_, slab);
}

BoxInput::BoxInput(const GridRedistribution *redistribution, const std::vector<const double *> &slabs)
    : fields_(slabs)
{
    if (redistribution == nullptr)
    {
        return;
    }
    const size_t points = redistribution->box_points();
    buffer_.resize(points * slabs.size());
    for (size_t i = 0; i < slabs.size(); ++i)
    {
        double *box = buffer_.data() + i * points;
        redistribution->to_boxes(slabs[i], box);
        fields_[i] = box;
    }
}

BoxInput::BoxInput(const GridRedistribution *redistribution, const double *slab)
    : BoxInput(redistribution, std::vector<const double *>(1, slab))
{
}

template <typename T>
BoxOutput<T>::BoxOutput(const GridRedistribution *redistribution, const std::vector<T *> &slabs)
    : redistribution_(redistribution), slabs_(slabs), fields_(slabs)
{
    if (redistribution_ == nullptr)
    {
        return;
    }
    const size_t points = redistribution_->box_points();
    buffer_.resize(points * slabs_.size());
    for (size_t i = 0; i < slabs_.size(); ++i)
    {
        fields_[i] = buffer_.data() + i * points;
        redistribution_->to_boxes(slabs_[i], fields_[i]);
    }
}

template <typename T>
void BoxOutput<T>::store()
{
    if (redistribution_ == nullptr)
    {
        return;
    }
    for (size_t i = 0; i < slabs_.size(); ++i)
    {
        redistribution_->to_slabs(fields_[i], slabs_[i]);
    }
}

template void GridRedistribution::to_boxes(const double *slab, double *box) const;
template void GridRedistribution::to_boxes(const std::complex<double> *slab, std::complex<double> *box) const;
template void GridRedistribution::to_slabs(const double *box, double *slab) const;
template void GridRedistribution::to_slabs(const std::complex<double> *box, std::complex<double> *slab) const;
template class BoxOutput<double>;
template class BoxOutput<std::complex<double>>;

} // namespace ModuleGint
