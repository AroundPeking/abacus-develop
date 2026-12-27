#ifndef ABACUS_RPA_OVERLAP_WRITER_H
#define ABACUS_RPA_OVERLAP_WRITER_H

#include "rpa_overlap.h"
#include <string>
#ifdef __MPI
#include <mpi.h>
#endif

namespace ModuleRI
{
enum class OverlapFormat
{
    Legacy,
    V1
};

// Preserve the original spin-expanded grid for the writer, even when
// distinct input indices share a reciprocal-space tensor.
struct OverlapOutput
{
    const std::vector<std::size_t>& small_sizes;
    const std::vector<std::size_t>& full_sizes;
    const std::vector<ModuleBase::Vector3<double>>& points;
    const std::vector<double>& weights;
    int nks;
    int nspin;
    int rank;

    int point_count() const
    {
        return nspin == 2 ? nks / 2 : nks;
    }
};

#ifdef __MPI
// Accumulate one atom pair into a zeroed column-major tile. The boolean
// selects the cross overlap (true) or the reduced metric (false).
using GammaPair = std::function<void(int, int, bool, double*, int)>;
bool write_distributed_gamma(const OverlapOutput& output, const std::string& prefix, double cutoff,
                             MPI_Comm comm, int nproc, const GammaPair& fill);
#endif

template <typename T>
void write_overlap_projection(const ReciprocalOverlaps& inverse,
                              const ReciprocalOverlaps& cross,
                              const RealSpaceOverlaps<T>& owned,
                              const OverlapOutput& output,
                              const std::string& prefix,
                              OverlapFormat format,
                              bool preprojected = false);
} // namespace ModuleRI
#endif
