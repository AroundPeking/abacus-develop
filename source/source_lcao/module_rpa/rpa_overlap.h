#ifndef ABACUS_RPA_OVERLAP_H
#define ABACUS_RPA_OVERLAP_H

#include "source_base/vector3.h"
#include <RI/global/Tensor.h>

#include <array>
#include <complex>
#include <cstddef>
#include <exception>
#include <functional>
#include <map>
#include <utility>
#include <vector>

namespace ModuleBase
{
class Matrix3;
}

namespace ModuleRI
{
template <typename T>
using RealSpaceOverlaps = std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<T>>>;
using OverlapQ = std::array<double, 3>;
using OverlapTensor = RI::Tensor<std::complex<double>>;
using ReciprocalOverlaps = std::map<int, std::map<std::pair<int, OverlapQ>, OverlapTensor>>;

// All ranks run local work, then agree on failure before the next collective.
// The callable itself must not contain collectives.
void check_overlap_error(int nproc, const std::exception_ptr& error);

template <typename Work>
void run_local_overlap_step(int nproc, const Work& work)
{
    std::exception_ptr error;
    try
    {
        work();
    }
    catch (...)
    {
        error = std::current_exception();
    }
    check_overlap_error(nproc, error);
}

// Matrix keys use exact Cartesian coordinates. Keep the first input index
// for computation, and keep all indices and weights for serialization.
std::vector<int> distinct_overlap_indices(const std::vector<ModuleBase::Vector3<double>>& points, int count);

template <typename T>
void assemble_overlaps(const RealSpaceOverlaps<T>& ss,
                       const RealSpaceOverlaps<T>& sf,
                       const std::vector<std::size_t>& small_sizes,
                       const std::vector<std::size_t>& full_sizes,
                       const ModuleBase::Matrix3& lattice,
                       const std::vector<ModuleBase::Vector3<double>>& points,
                       int count,
                       int nproc,
                       ReciprocalOverlaps& ss_q,
                       ReciprocalOverlaps& sf_q);

// Offsets include the total reduced basis size as the last entry.
void invert_overlaps(ReciprocalOverlaps& ss_q, const std::vector<int>& offsets, double cutoff, int nproc = 1);
void run_overlap_tasks(std::size_t count, std::size_t scratch_bytes, const std::function<void(std::size_t)>& task);
} // namespace ModuleRI
#endif
