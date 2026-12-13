#include "rpa_overlap.h"

#include "source_base/constants.h"
#include "source_base/matrix3.h"
#include "source_base/parallel_reduce.h"
#include "module_delta_st/sternheimer_weak_q_dispatch.h"
#include "source_lcao/module_ri/invmat_ri.h"

#include <algorithm>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>

namespace ModuleRI
{
namespace
{
OverlapQ key(const ModuleBase::Vector3<double>& q)
{
    return {q.x, q.y, q.z};
}

// One ordered list of translations per atom pair. The real-space tensors
// outlive the transform. Never modify a map from an OpenMP worker.
template <typename T>
struct OverlapTerm
{
    ModuleBase::Vector3<double> displacement;
    const T* ss;
    const T* s;
};

void reduce_overlap(OverlapTensor& block)
{
    const std::size_t count = block.get_shape_all();
    const std::size_t limit = std::numeric_limits<int>::max();
    for (std::size_t pos = 0; pos < count; )
    {
        const int chunk = static_cast<int>(std::min(limit, count - pos));
        Parallel_Reduce::reduce_all(block.ptr() + pos, chunk);
        pos += chunk;
    }
}

// Reuse an input tile across several q points. Each (q, element) has one
// writer and sees exactly the original translation order. No BLAS or MPI here.
template <typename T>
void accumulate_overlap(const std::vector<OverlapTerm<T>>& terms,
                        const std::vector<std::complex<double>>& phases,
                        const std::vector<OverlapTensor*>& blocks,
                        const bool small_small)
{
    const std::size_t count = blocks.front()->get_shape_all();
    const std::size_t tile = 1024;
    const int width = 4;
    const int nq = static_cast<int>(blocks.size());
#pragma omp parallel for collapse(2) schedule(static) if (count * nq >= 4096)
    for (int first = 0; first < nq; first += width)
    {
        for (std::size_t start = 0; start < count; start += tile)
        {
            const std::size_t end = std::min(start + tile, count);
            const int last = std::min(first + width, nq);
            for (std::size_t r = 0; r < terms.size(); ++r)
            {
                const T* src = small_small ? terms[r].ss : terms[r].s;
                for (int k = first; k < last; ++k)
                {
                    const auto phase = phases[r * nq + k];
                    auto* dst = blocks[k]->ptr();
                    for (std::size_t i = start; i < end; ++i)
                    {
                        dst[i] += src[i] * phase;
                    }
                }
            }
        }
    }
}

// At Gamma every phase is one. A worker owns both outputs of an atom
// pair, including zero initialization. Keep the translation order intact.
template <typename T>
struct GammaOverlapPair
{
    std::size_t rows;
    std::size_t small_cols;
    std::size_t full_cols;
    OverlapTensor* ss;
    OverlapTensor* s;
    std::vector<OverlapTerm<T>> terms;
};

template <typename T>
void accumulate_gamma_overlap(const std::vector<GammaOverlapPair<T>>& pairs)
{
    run_overlap_tasks(pairs.size(), 0, [&](std::size_t p)
    {
        const auto& pair = pairs[p];
        *pair.ss = OverlapTensor({pair.rows, pair.small_cols});
        *pair.s = OverlapTensor({pair.rows, pair.full_cols});
        const auto add = [](OverlapTensor& block, const T* src)
        {
            const std::size_t size = block.get_shape_all();
            const auto zero = [](const T& value) { return value == T{}; };
            if (std::all_of(src, src + size, zero))
            {
                return;
            }
            auto* dst = block.ptr();
            for (std::size_t i = 0; i < size; ++i)
            {
                dst[i] += src[i];
            }
        };
        for (const auto& term : pair.terms)
        {
            add(*pair.ss, term.ss);
            add(*pair.s, term.s);
        }
    });
}

struct OverlapBlock
{
    int row;
    int col;
    int rows;
    int cols;
    std::complex<double>* data;
};
} // namespace

std::vector<int> distinct_overlap_indices(const std::vector<ModuleBase::Vector3<double>>& points, int count)
{
    if (count < 0 || static_cast<std::size_t>(count) > points.size())
    {
        throw std::invalid_argument("Invalid number of active overlap q points.");
    }
    std::set<OverlapQ> seen;
    std::vector<int> indices;
    for (int ik = 0; ik < count; ++ik)
    {
        if (seen.insert(key(points[ik])).second)
        {
            indices.push_back(ik);
        }
    }
    return indices;
}

void check_overlap_error(int nproc, const std::exception_ptr& error)
{
    int failures = error ? 1 : 0;
    if (nproc > 1)
    {
        Parallel_Reduce::reduce_all(failures);
    }
    if (error)
    {
        std::rethrow_exception(error);
    }
    if (failures)
    {
        throw std::runtime_error("Auxiliary overlap computation failed on another MPI rank.");
    }
}

template <typename Tdata>
static void assemble_local(const RealSpaceOverlaps<Tdata>& local_ss,
                           const RealSpaceOverlaps<Tdata>& local_sf,
                           const std::vector<std::size_t>& small_sizes,
                           const std::vector<std::size_t>& full_sizes,
                           const ModuleBase::Matrix3& lattice,
                           const std::vector<ModuleBase::Vector3<double>>& points,
                           int count,
                           std::vector<OverlapTensor*>& reductions,
                           ReciprocalOverlaps& ss_q,
                           ReciprocalOverlaps& sf_q)
{
    if (small_sizes.size() != full_sizes.size())
    {
        throw std::invalid_argument("Inconsistent atom counts for auxiliary overlaps.");
    }
    // Validate both directions before taking raw pointers. Empty owners are valid.
    const auto valid_atom = [&](int i) { return i >= 0 && static_cast<std::size_t>(i) < small_sizes.size(); };
    if (local_ss.size() != local_sf.size())
    {
        throw std::invalid_argument("Inconsistent real-space overlap rows.");
    }
    for (const auto& row : local_ss)
    {
        if (!valid_atom(row.first) || row.second.size() != local_sf.at(row.first).size())
        {
            throw std::invalid_argument("Inconsistent real-space overlap row.");
        }
        for (const auto& item : row.second)
        {
            if (!valid_atom(item.first.first))
            {
                throw std::invalid_argument("Invalid real-space overlap column.");
            }
        }
    }
    ss_q.clear();
    sf_q.clear();
    // Use atom pairs for Gamma supercells. Few pairs still benefit from
    // tiling within each matrix. A lone nonzero q needs the full phase.
    const auto unique_q = distinct_overlap_indices(points, count);
    const int nq_unique = static_cast<int>(unique_q.size());
    const int nat = static_cast<int>(small_sizes.size());
    const OverlapQ gamma{};
    const bool gamma_pairs = nq_unique == 1 && nat >= 4 && key(points[0]) == gamma;
    std::vector<GammaOverlapPair<Tdata>> pending;
    // Allocate a zero contribution even on ranks without this atom pair.
    // Insert serially, then give workers pointers to independent tensors.
    for (int I = 0; I < nat; ++I)
    {
        const auto mu = small_sizes[I];
        for (int J = 0; J < nat; ++J)
        {
            const auto ns = small_sizes[J];
            const auto nl = full_sizes[J];
            std::vector<OverlapTerm<Tdata>> terms;
            const auto ip = local_ss.find(I);
            if (ip != local_ss.end())
            {
                const auto& row = ip->second;
                std::array<int, 3> lowest;
                lowest.fill(std::numeric_limits<int>::lowest());
                for (auto jt = row.lower_bound({J, lowest}); jt != row.end() && jt->first.first == J; ++jt)
                {
                    const auto& ss = jt->second;
                    const auto& s = local_sf.at(I).at(jt->first);
                    if (ss.shape.size() != 2 || s.shape.size() != 2 || ss.shape[0] != mu || ss.shape[1] != ns
                        || s.shape[0] != mu || s.shape[1] != nl || !ss.data || !s.data
                        || ss.data->size() != mu * ns || s.data->size() != mu * nl)
                    {
                        throw std::runtime_error("Inconsistent real-space overlap shape.");
                    }
                    const auto& cell = jt->first.second;
                    const ModuleBase::Vector3<int> shift(cell[0], cell[1], cell[2]);
                    terms.push_back({shift * lattice, ss.ptr(), s.ptr()});
                }
            }

            if (gamma_pairs)
            {
                // Bound the queued metadata independently of supercell size.
                pending.push_back({mu, ns, nl, &ss_q[I][{J, gamma}], &sf_q[I][{J, gamma}], std::move(terms)});
                reductions.push_back(pending.back().ss);
                reductions.push_back(pending.back().s);
                if (pending.size() == 256)
                {
                    accumulate_gamma_overlap(pending);
                    pending.clear();
                }
                continue;
            }

            // Drop only translations for which BOTH matrices are exactly zero.
            const auto zero = [](const Tdata& x) { return x == Tdata{}; };
            std::vector<unsigned char> keep(terms.size());
#pragma omp parallel for schedule(static) if (terms.size() > 32)
            for (std::size_t r = 0; r < terms.size(); ++r)
            {
                keep[r] = !std::all_of(terms[r].ss, terms[r].ss + mu * ns, zero)
                          || !std::all_of(terms[r].s, terms[r].s + mu * nl, zero);
            }
            std::size_t active = 0;
            for (std::size_t r = 0; r < terms.size(); ++r)
            {
                if (keep[r])
                {
                    terms[active++] = terms[r];
                }
            }
            terms.resize(active);

            // Only a bounded panel of phases is live at any time.
            for (int begin = 0; begin < nq_unique; )
            {
                std::vector<OverlapTensor*> ss;
                std::vector<OverlapTensor*> s;
                for (int ik = begin; ik < nq_unique && ik - begin < 32; ++ik)
                {
                    const auto q = key(points[unique_q[ik]]);
                    ss.push_back(&ss_q[I][{J, q}]);
                    s.push_back(&sf_q[I][{J, q}]);
                    reductions.push_back(ss.back());
                    reductions.push_back(s.back());
                }
                const int nq = static_cast<int>(ss.size());
                std::vector<std::complex<double>> phases(terms.size() * nq);
                const auto initialize = [&](std::size_t k)
                {
                    *ss[k] = OverlapTensor({mu, ns});
                    *s[k] = OverlapTensor({mu, nl});
                    for (std::size_t r = 0; r < terms.size(); ++r)
                    {
                        const double arg = (points[unique_q[begin + k]] * terms[r].displacement) * ModuleBase::TWO_PI;
                        phases[r * nq + k] = {cos(arg), sin(arg)};
                    }
                };
                if (mu * (ns + nl) * nq >= 4096)
                {
                    run_overlap_tasks(nq, 0, initialize);
                }
                else
                {
                    for (int k = 0; k < nq; ++k)
                    {
                        initialize(k);
                    }
                }
                if (!terms.empty())
                {
                    accumulate_overlap(terms, phases, ss, true);
                    accumulate_overlap(terms, phases, s, false);
                }
                begin += nq;
            }
        }
    }

    if (!pending.empty())
    {
        accumulate_gamma_overlap(pending);
    }
}

template <typename Tdata>
void assemble_overlaps(const RealSpaceOverlaps<Tdata>& local_ss,
                       const RealSpaceOverlaps<Tdata>& local_sf,
                       const std::vector<std::size_t>& small_sizes,
                       const std::vector<std::size_t>& full_sizes,
                       const ModuleBase::Matrix3& lattice,
                       const std::vector<ModuleBase::Vector3<double>>& points,
                       int count,
                       int nproc,
                       ReciprocalOverlaps& ss_q,
                       ReciprocalOverlaps& sf_q)
{
    // Finish all allocations and map lookups before the single status
    // reduction. Map nodes stay valid through the subsequent ordered sums.
    std::vector<OverlapTensor*> reductions;
    run_local_overlap_step(nproc, [&]()
    {
        assemble_local(local_ss, local_sf, small_sizes, full_sizes, lattice, points, count, reductions, ss_q, sf_q);
    });
    if (nproc > 1)
    {
        for (auto* block : reductions)
        {
            reduce_overlap(*block);
        }
    }
}

template void assemble_overlaps(const RealSpaceOverlaps<double>&,
                                const RealSpaceOverlaps<double>&,
                                const std::vector<std::size_t>&,
                                const std::vector<std::size_t>&,
                                const ModuleBase::Matrix3&,
                                const std::vector<ModuleBase::Vector3<double>>&,
                                int,
                                int,
                                ReciprocalOverlaps&,
                                ReciprocalOverlaps&);

template void assemble_overlaps(const RealSpaceOverlaps<std::complex<double>>&,
                                const RealSpaceOverlaps<std::complex<double>>&,
                                const std::vector<std::size_t>&,
                                const std::vector<std::size_t>&,
                                const ModuleBase::Matrix3&,
                                const std::vector<ModuleBase::Vector3<double>>&,
                                int,
                                int,
                                ReciprocalOverlaps&,
                                ReciprocalOverlaps&);

void run_overlap_tasks(std::size_t count, std::size_t scratch_bytes, const std::function<void(std::size_t)>& task)
{
    // Limit additional parallel scratch. One large solve may itself need more.
    std::size_t workers = 1;
#ifdef _OPENMP
    if (!omp_in_parallel() && count > 1)
    {
        const std::size_t budget = 512ULL * 1024 * 1024;
        const std::size_t available = std::min(omp_get_thread_limit(), omp_get_max_threads());
        const std::size_t by_memory = budget / std::max<std::size_t>(1, scratch_bytes);
        workers = std::min(count, std::min(available, by_memory));
    }
#endif
    if (workers <= 1)
    {
        for (std::size_t i = 0; i < count; ++i)
        {
            task(i);
        }
        return;
    }

    // The runtime may supply fewer workers, even just one. Worksharing
    // uses the actual team. Only the calling thread rethrows after the join.
    const int team = static_cast<int>(workers);
    std::exception_ptr failure;
#pragma omp parallel num_threads(team)
    {
        sternheimer_weak_q_detail::InnerThreadsGuard inner_threads(1);
#pragma omp for schedule(dynamic, 1)
        for (std::size_t i = 0; i < count; ++i)
        {
            try
            {
                task(i);
            }
            catch (...)
            {
#pragma omp critical(rpa_overlap_failure)
                {
                    if (!failure)
                    {
                        failure = std::current_exception();
                    }
                }
            }
        }
    }
    if (failure)
    {
        std::rethrow_exception(failure);
    }
}

void invert_overlaps(ReciprocalOverlaps& ss_q, const std::vector<int>& offsets, double cutoff)
{
    using Complex = std::complex<double>;
    if (offsets.empty() || offsets.front() != 0 || !std::is_sorted(offsets.begin(), offsets.end()))
    {
        throw std::invalid_argument("Invalid auxiliary overlap offsets.");
    }
    // Each coordinate has one set of blocks, even for repeated input points.
    std::map<OverlapQ, std::size_t> index;
    std::vector<std::vector<OverlapBlock>> jobs;
    for (auto& row : ss_q)
    {
        const int i = row.first;
        for (auto& col : row.second)
        {
            const int j = col.first.first;
            const auto entry = index.emplace(col.first.second, jobs.size());
            if (entry.second)
            {
                jobs.emplace_back();
            }
            const int rows = offsets.at(i + 1) - offsets.at(i);
            const int cols = offsets.at(j + 1) - offsets.at(j);
            if (col.second.shape.size() != 2 || col.second.shape[0] != rows || col.second.shape[1] != cols
                || !col.second.data || col.second.data->size() != static_cast<std::size_t>(rows) * cols)
            {
                throw std::runtime_error("Invalid auxiliary overlap block shape.");
            }
            jobs[entry.first->second].push_back({offsets[i], offsets[j], rows, cols, col.second.ptr()});
        }
    }
    const int size = offsets.back();
    const std::size_t n = size;
    std::vector<double> defects(jobs.size(), 0.0);
    // Dense input, eigensolver copy, scaled eigenvectors and workspace.
    const std::size_t scratch = 4 * n * n * sizeof(Complex);
    run_overlap_tasks(jobs.size(), scratch, [&](std::size_t iq)
    {
        const auto& job = jobs[iq];
        double defect = 0.0;
        RI::Tensor<Complex> dense({n, n});
        for (const auto& b : job)
        {
            for (int i = 0; i < b.rows; ++i)
            {
                const auto* src = b.data + std::size_t(i) * b.cols;
                auto* dst = dense.ptr() + (b.row + i) * n + b.col;
                std::copy_n(src, b.cols, dst);
            }
        }
        for (int i = 0; i < size; ++i)
        {
            for (int j = i; j < size; ++j)
            {
                const double delta = std::abs(dense(i, j) - std::conj(dense(j, i)));
                defect = std::max(defect, delta);
            }
        }
        Inverse_Matrix<Complex> inv;
        inv.input(dense);
        inv.cal_inverse(Inverse_Matrix<Complex>::Method::syev, cutoff);
        auto result = inv.output();
        for (int i = 0; i < size; ++i)
        {
            for (int j = i; j < size; ++j)
            {
                result(j, i) = std::conj(result(i, j));
            }
        }
        for (const auto& b : job)
        {
            for (int i = 0; i < b.rows; ++i)
            {
                const auto* src = result.ptr() + (b.row + i) * n + b.col;
                auto* dst = b.data + std::size_t(i) * b.cols;
                std::copy_n(src, b.cols, dst);
            }
        }
        defects[iq] = defect;
    });
    for (std::size_t i = 0; i < defects.size(); ++i)
    {
        if (defects[i] > 1e-10)
        {
            std::cout << "Warning: non-Hermitian auxiliary overlap at unique q " << i
                      << ", maximum defect " << defects[i] << std::endl;
        }
    }
}
} // namespace ModuleRI
