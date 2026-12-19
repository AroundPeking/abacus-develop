#ifndef ABACUS_RPA_OVERLAP_WRITER_H
#define ABACUS_RPA_OVERLAP_WRITER_H

#include "rpa_overlap.h"
#include <string>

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
