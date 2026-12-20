#include "gint_info.h"
#include "kernel/gint_hip.h"
#include "phi_operator.h"
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ModuleGint
{
namespace
{
// Reuse the CPU basis convention, including the image translation and radial cutoff.
// Orbital sampling and the pair lookup occur only once per grid geometry.
void pack(const BigGrid& grid, int index, const HContainer<double>& shape, int pitch, bool directed,
          double* phi, int* points, std::vector<HipGrid::Pair>& pairs)
{
    std::vector<int> indices;
    grid.set_mgrids_local_idx(indices);
    std::copy(indices.begin(), indices.end(), points);
    const int atoms = grid.get_atoms_num();
    if (!atoms)
    {
        return;
    }
    std::vector<int> starts;
    grid.set_atoms_startidx(starts);
    std::vector<Vec3d> coords;
    for (int i = 0; i < atoms; ++i)
    {
        const auto* a = grid.get_atom(i);
        grid.set_atom_relative_coords(a, coords);
        a->set_phi(coords, pitch, phi + starts[i]);
        for (int j = 0; j < atoms; ++j)
        {
            const auto* b = grid.get_atom(j);
            // H uses global atom order. Symmetric D uses the local order of the images.
            const bool upper = a->get_iat() <= b->get_iat();
            if (!directed && !upper && i > j)
            {
                continue;
            }
            const auto image = a->get_R() - b->get_R();
            const int off = shape.find_matrix_offset(a->get_iat(), b->get_iat(), image);
            if (off >= 0)
            {
                HipGrid::Pair pair{index, starts[i], starts[j], a->get_nw(), b->get_nw(), off, upper};
                pairs.push_back(pair);
            }
        }
    }
}

std::shared_ptr<HipGrid::Plan> build_plan(GintInfo& info)
{
    const auto& grids = info.get_biggrids();
    const int count = info.get_bgrids_num();
    const int rows = grids.front()->get_mgrids_num();
    const int points = info.get_local_mgrid_num();
    int width = 0;
    size_t max_pairs = 0;
    for (const auto& grid : grids)
    {
        const size_t atoms = grid->get_atoms_num();
        width = std::max(width, grid->get_phi_len());
        max_pairs += atoms * atoms;
    }
    if (width <= 0 || width > 4096 || rows <= 0 || rows > 4096
        || static_cast<long long>(count) * rows != points || max_pairs > INT_MAX)
    {
        return {};
    }
    const int pitch = ((width + 63) / 64) * 64;
    auto shape = info.get_hr<double>();
    if (!shape.get_nnr() || shape.get_nnr() > INT_MAX)
    {
        return {};
    }
    const int nnr = shape.get_nnr();
    const int capacity = static_cast<int>(max_pairs);
    auto plan = HipGrid::allocate(count, rows, pitch, points, nnr, capacity);
    if (!plan)
    {
        return {};
    }
    // Gamma transition densities use both orientations. HContainer maps
    // every periodic image onto the same zero-cell block for this geometry.
    const bool directed = info.get_nspin() == 2;
    const int batch = HipGrid::batch_size(*plan);
    for (int first = 0; first < count; first += batch)
    {
        const int n = std::min(count - first, batch);
        std::vector<double> phi(static_cast<size_t>(n) * rows * pitch, 0.0);
        std::vector<int> indices(n * rows);
        std::vector<std::vector<HipGrid::Pair>> per_grid(n);
#pragma omp parallel for schedule(static)
        for (int b = 0; b < n; ++b)
        {
            pack(*grids[first + b], b, shape, pitch, directed, phi.data() + b * rows * pitch,
                 indices.data() + b * rows, per_grid[b]);
        }
        std::vector<HipGrid::Pair> pairs;
        for (const auto& list : per_grid)
        {
            pairs.insert(pairs.end(), list.begin(), list.end());
        }
        HipGrid::upload(*plan, first, n, phi.data(), indices.data(), pairs);
    }
    std::fprintf(stdout, "HIP Gint FP64 ready: grids=%d rows=%d pitch=%d batch=%d\n", count, rows, pitch, batch);
    return plan;
}
} // namespace

HipGrid::Plan* GintInfo::hip_grid()
{
    if (!hip_grid_checked_)
    {
        hip_grid_checked_ = true;
        const char* enabled = std::getenv("ABACUS_HIP_GINT");
        const bool supported = gamma_only_ ? nspin_ == 2 : (nspin_ == 1 || nspin_ == 4);
        if (enabled && std::strcmp(enabled, "1") == 0 && use_gpu_ && supported && !biggrids_.empty())
        {
            hip_grid_ = build_plan(*this);
            if (!hip_grid_)
            {
                std::fprintf(stderr, "HIP Gint: unsupported grid or insufficient workspace. Using CPU.\n");
            }
        }
    }
    return hip_grid_.get();
}

HipGrid::Plan* GintInfo::hip_force_grid()
{
    const char* request = std::getenv("ABACUS_HIP_GINT_FORCE");
    if (!request || std::strcmp(request, "1") != 0 || !gamma_only_ || nspin_ != 2)
    {
        return nullptr;
    }
    HipGrid::Plan* plan = hip_grid();
    int pitch = 0;
    if (!plan || !HipGrid::reserve_force(*plan, pitch))
    {
        return nullptr;
    }
    if (pitch == 0)
    {
        return plan;
    }
    // Use exactly the same interpolation as the host force path and keep
    // the four fields only for this geometry. The ordinary density and
    // potential paths can continue to use their original samples.
    const int rows = biggrids_.front()->get_mgrids_num();
    const int batch = HipGrid::batch_size(*plan);
    const int count = get_bgrids_num();
    for (int first = 0; first < count; first += batch)
    {
        const int n = std::min(count - first, batch);
        const size_t stride = static_cast<size_t>(n) * rows * pitch;
        std::vector<double> values(4 * stride, 0.);
        std::vector<int> owners(n * pitch, -1);
#pragma omp parallel for schedule(static)
        for (int b = 0; b < n; ++b)
        {
            const BigGrid& grid = *biggrids_[first + b];
            std::vector<Vec3d> coords;
            int col = 0;
            for (int i = 0; i < grid.get_atoms_num(); ++i)
            {
                const GintAtom* atom = grid.get_atom(i);
                grid.set_atom_relative_coords(atom, coords);
                double* phi = values.data() + static_cast<size_t>(b) * rows * pitch + col;
                atom->set_phi_dphi(coords, pitch, phi, phi + stride, phi + 2 * stride, phi + 3 * stride);
                std::fill_n(owners.data() + b * pitch + col, atom->get_nw(), atom->get_iat());
                col += atom->get_nw();
            }
        }
        HipGrid::upload_force(*plan, first, n, values.data(), owners.data());
    }
    std::fprintf(stdout, "HIP Gint force FP64 ready: grids=%d rows=%d pitch=%d\n", count, rows, pitch);
    return plan;
}
} // namespace ModuleGint
