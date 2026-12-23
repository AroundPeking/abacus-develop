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
// Copy the radial functions and the orbital order of every atom type for the device.
HipGrid::Orbitals pack_orbitals(const UnitCell& ucell, const std::vector<Numerical_Orbital>& orbs,
                                const BigGridInfo& bgrid)
{
    HipGrid::Orbitals result;
    for (int it = 0; it < ucell.ntype; ++it)
    {
        const Atom& atom = ucell.atoms[it];
        result.max_orbitals = std::max(result.max_orbitals, atom.nw);
        result.rcut.push_back(orbs[it].getRcut());
        result.dr.push_back(orbs[it].PhiLN(0, 0).dr_uniform);
        result.counts.push_back(atom.nw);
        result.lmax.push_back(atom.nwl);
        for (int iw = 0; iw < atom.nw; ++iw)
        {
            const Numerical_Orbital_Lm& radial = orbs[it].PhiLN(atom.iw2l[iw], atom.iw2n[iw]);
            result.radial_points = std::max(result.radial_points, static_cast<int>(radial.psi_uniform.size()));
        }
    }
    const size_t entries = static_cast<size_t>(ucell.ntype) * result.max_orbitals;
    result.radial.assign(entries, 0);
    result.ylm.assign(entries, 0);
    result.psi.assign(entries * result.radial_points, 0.0);
    result.dpsi.assign(entries * result.radial_points, 0.0);
    for (int it = 0; it < ucell.ntype; ++it)
    {
        const Atom& atom = ucell.atoms[it];
        for (int iw = 0; iw < atom.nw; ++iw)
        {
            const size_t entry = static_cast<size_t>(it) * result.max_orbitals + iw;
            const size_t offset = entry * result.radial_points;
            const Numerical_Orbital_Lm& radial = orbs[it].PhiLN(atom.iw2l[iw], atom.iw2n[iw]);
            result.radial[entry] = atom.iw2_new[iw] ? 1 : 0;
            result.ylm[entry] = atom.iw2_ylm[iw];
            std::copy(radial.psi_uniform.begin(), radial.psi_uniform.end(), result.psi.begin() + offset);
            std::copy(radial.dpsi_uniform.begin(), radial.dpsi_uniform.end(), result.dpsi.begin() + offset);
        }
    }
    for (const Vec3d& point : bgrid.get_mgrids_coord())
    {
        result.mesh.push_back(point.x);
        result.mesh.push_back(point.y);
        result.mesh.push_back(point.z);
    }
    return result;
}

// The atom images and the pairs of one big grid. They are looked up once per geometry.
void pack(const BigGrid& grid, int index, const HContainer<double>& shape, bool directed, int* points,
          std::vector<HipGrid::Image>& images, std::vector<HipGrid::Pair>& pairs)
{
    std::vector<int> indices;
    grid.set_mgrids_local_idx(indices);
    std::copy(indices.begin(), indices.end(), points);
    const int atoms = grid.get_atoms_num();
    std::vector<int> starts;
    grid.set_atoms_startidx(starts);
    for (int i = 0; i < atoms; ++i)
    {
        const GintAtom* a = grid.get_atom(i);
        const Vec3d position = grid.get_bgrid_atom_rcoord(a);
        const HipGrid::Image image{index, starts[i], a->get_type(), position.x, position.y, position.z};
        images.push_back(image);
        for (int j = 0; j < atoms; ++j)
        {
            const GintAtom* b = grid.get_atom(j);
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
                const HipGrid::Pair pair{index, starts[i], starts[j], a->get_nw(), b->get_nw(), off, upper};
                pairs.push_back(pair);
            }
        }
    }
}

int padded(const int width)
{
    return ((width + 63) / 64) * 64;
}

bool wider(const BigGrid* a, const BigGrid* b)
{
    return a->get_phi_len() > b->get_phi_len();
}

// Big grids with orbitals, the widest first, so that the grids of one batch need little padding.
std::vector<const BigGrid*> order_grids(const std::vector<std::shared_ptr<BigGrid>>& grids)
{
    std::vector<const BigGrid*> order;
    for (const std::shared_ptr<BigGrid>& grid : grids)
    {
        if (grid->get_atoms_num() > 0)
        {
            order.push_back(grid.get());
        }
    }
    std::stable_sort(order.begin(), order.end(), wider);
    return order;
}

std::shared_ptr<HipGrid::Plan> build_plan(const GintInfo& info, const std::vector<const BigGrid*>& grids,
                                          const HipGrid::Orbitals& orbitals)
{
    const int count = static_cast<int>(grids.size());
    const int rows = grids.front()->get_mgrids_num();
    const int points = info.get_local_mgrid_num();
    const int width = grids.front()->get_phi_len();
    size_t max_images = 0;
    size_t max_pairs = 0;
    for (const BigGrid* grid : grids)
    {
        const size_t atoms = grid->get_atoms_num();
        max_images += atoms;
        max_pairs += atoms * atoms;
    }
    const int lmax = *std::max_element(orbitals.lmax.begin(), orbitals.lmax.end());
    if (width > 4096 || rows > 4096 || max_pairs > INT_MAX || lmax > HipGrid::max_l)
    {
        return {};
    }
    const HContainer<double> shape = info.get_hr<double>();
    if (!shape.get_nnr() || shape.get_nnr() > INT_MAX)
    {
        return {};
    }
    const int nnr = static_cast<int>(shape.get_nnr());
    const int pitch = padded(width);
    const int pair_capacity = static_cast<int>(max_pairs);
    const int image_capacity = static_cast<int>(max_images);
    const std::shared_ptr<HipGrid::Plan> plan
        = HipGrid::allocate(count, rows, pitch, points, nnr, pair_capacity, image_capacity, orbitals);
    if (!plan)
    {
        return {};
    }
    // Two-spin transition densities use both orientations. With gamma_only,
    // HContainer maps every periodic image onto the same zero-cell block.
    const bool directed = info.get_nspin() == 2;
    const int batch = HipGrid::batch_size(*plan);
    for (int first = 0; first < count; first += batch)
    {
        const int n = std::min(count - first, batch);
        std::vector<int> indices(n * rows);
        std::vector<std::vector<HipGrid::Image>> grid_images(n);
        std::vector<std::vector<HipGrid::Pair>> grid_pairs(n);
#pragma omp parallel for schedule(dynamic)
        for (int b = 0; b < n; ++b)
        {
            pack(*grids[first + b], b, shape, directed, indices.data() + b * rows, grid_images[b], grid_pairs[b]);
        }
        std::vector<HipGrid::Image> images;
        std::vector<HipGrid::Pair> pairs;
        for (int b = 0; b < n; ++b)
        {
            images.insert(images.end(), grid_images[b].begin(), grid_images[b].end());
            pairs.insert(pairs.end(), grid_pairs[b].begin(), grid_pairs[b].end());
        }
        const int batch_pitch = padded(grids[first]->get_phi_len());
        HipGrid::upload(*plan, n, batch_pitch, indices, images, pairs);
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
        const char* request = std::getenv("ABACUS_HIP_GINT");
        const bool disabled = request != nullptr && std::strcmp(request, "0") == 0;
        const bool supported = nspin_ == 2 || (!gamma_only_ && (nspin_ == 1 || nspin_ == 4));
        if (use_gpu_ && supported && !disabled)
        {
            hip_order_ = order_grids(biggrids_);
            if (hip_order_.empty())
            {
                return nullptr;
            }
            const HipGrid::Orbitals orbitals = pack_orbitals(*ucell_, orbs_, *biggrid_info_);
            hip_grid_ = build_plan(*this, hip_order_, orbitals);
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
    // the four fields only for this geometry. The density and potential
    // paths evaluate the orbitals on the device batch by batch instead.
    const int rows = biggrids_.front()->get_mgrids_num();
    const int batch = HipGrid::batch_size(*plan);
    const int count = static_cast<int>(hip_order_.size());
    for (int first = 0; first < count; first += batch)
    {
        const int n = std::min(count - first, batch);
        const size_t stride = static_cast<size_t>(n) * rows * pitch;
        std::vector<double> values(4 * stride, 0.);
        std::vector<int> owners(n * pitch, -1);
#pragma omp parallel for schedule(static)
        for (int b = 0; b < n; ++b)
        {
            const BigGrid& grid = *hip_order_[first + b];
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
