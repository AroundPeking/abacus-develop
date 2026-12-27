#include "source_lcao/module_rpa/module_delta_st/sternheimer_abfs_perturbation.h"

#include "source_base/constants.h"
#include "source_base/math_integral.h"
#include "source_base/math_ylmreal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <fftw3.h>
#include <memory>
#include <new>
#include <stdexcept>

extern "C" {
void zgemm_(const char* transa, const char* transb, const int* m, const int* n, const int* k,
            const std::complex<double>* alpha, const std::complex<double>* a, const int* lda,
            const std::complex<double>* b, const int* ldb, const std::complex<double>* beta,
            std::complex<double>* c, const int* ldc);
}

#ifdef _OPENMP
#include <omp.h>
#endif

namespace
{

int grid_size(const ModuleRI::SternheimerFDHamiltonian::Grid& grid)
{
    return grid.nx * grid.ny * grid.nz;
}

int grid_index(const ModuleRI::SternheimerFDHamiltonian::Grid& grid, const int ix, const int iy, const int iz)
{
    return (ix * grid.ny + iy) * grid.nz + iz;
}

void validate_grid(const ModuleRI::SternheimerFDHamiltonian::Grid& grid)
{
    if (grid.nx <= 0 || grid.ny <= 0 || grid.nz <= 0)
    {
        throw std::invalid_argument("Sternheimer ABFS perturbation requires positive grid dimensions.");
    }
    if (grid.hx <= 0.0 || grid.hy <= 0.0 || grid.hz <= 0.0)
    {
        throw std::invalid_argument("Sternheimer ABFS perturbation requires positive grid spacings.");
    }
}

struct PeriodicImageRange
{
    int first = 0;
    int last = 0;
};

std::array<PeriodicImageRange, 3> periodic_image_ranges(
    const std::array<double, 3>& displacement,
    const ModuleRI::SternheimerFDHamiltonian::Grid& grid,
    const double cutoff)
{
    std::array<PeriodicImageRange, 3> ranges{};
    if (!grid.periodic)
    {
        return ranges;
    }
    const ModuleRI::SternheimerFDLatticeVectors dual = ModuleRI::sternheimer_fd_grid_dual_vectors(grid);
    for (int direction = 0; direction != 3; ++direction)
    {
        double reduced_displacement = 0.0;
        double dual_norm_squared = 0.0;
        for (int component = 0; component != 3; ++component)
        {
            reduced_displacement += dual[direction][component] * displacement[component];
            dual_norm_squared += dual[direction][component] * dual[direction][component];
        }
        const double reduced_cutoff = std::sqrt(dual_norm_squared) * cutoff;
        ranges[direction].first = static_cast<int>(std::ceil(reduced_displacement - reduced_cutoff));
        ranges[direction].last = static_cast<int>(std::floor(reduced_displacement + reduced_cutoff));
    }
    return ranges;
}

void validate_qpoint(const ModuleRI::SternheimerReducedKPoint& qpoint, const bool periodic)
{
    bool has_nonzero_qpoint = false;
    for (const double coordinate: qpoint)
    {
        if (!std::isfinite(coordinate))
        {
            throw std::invalid_argument("Sternheimer ABFS perturbation requires a finite reduced q point.");
        }
        has_nonzero_qpoint = has_nonzero_qpoint || coordinate != 0.0;
    }
    if (!periodic && has_nonzero_qpoint)
    {
        throw std::invalid_argument("Sternheimer ABFS nonperiodic grids cannot use a Bloch q point.");
    }
}

double interpolate_radial(const std::vector<double>& radial_grid, const std::vector<double>& values, const double radius)
{
    if (radial_grid.size() != values.size() || radial_grid.size() < 2)
    {
        throw std::invalid_argument("Sternheimer ABFS radial interpolation found an invalid radial function.");
    }
    if (radius < radial_grid.front() || radius > radial_grid.back())
    {
        return 0.0;
    }
    if (radius == radial_grid.front())
    {
        return values.front();
    }

    const auto upper = std::upper_bound(radial_grid.begin(), radial_grid.end(), radius);
    if (upper == radial_grid.end())
    {
        return values.back();
    }
    const int hi = static_cast<int>(upper - radial_grid.begin());
    const int lo = hi - 1;
    const double width = radial_grid[hi] - radial_grid[lo];
    const double t = (radius - radial_grid[lo]) / width;
    return (1.0 - t) * values[lo] + t * values[hi];
}

int signed_fft_index(const int index, const int count)
{
    return index < (count + 1) / 2 ? index : index - count;
}

bool is_gamma_qpoint(const ModuleRI::SternheimerReducedKPoint& qpoint)
{
    constexpr double tolerance = 1.0e-14;
    return std::all_of(qpoint.begin(), qpoint.end(), [](const double value) {
        return std::abs(value) <= tolerance;
    });
}

void evaluate_real_spherical_harmonics(const int lmax,
                                       const double x,
                                       const double y,
                                       const double z,
                                       std::vector<double>& ylm)
{
    ylm.assign((lmax + 1) * (lmax + 1), 0.0);
    if (lmax == 0 || x * x + y * y + z * z > 1.0e-28)
    {
        ModuleBase::YlmReal::rlylm(lmax, x, y, z, ylm.data());
    }
    else
    {
        ylm[0] = 0.28209479177387814347;
    }
}

void validate_radial(const ModuleRI::SternheimerRadialPerturbation& radial)
{
    if (radial.angular_momentum < 0)
    {
        throw std::invalid_argument("Sternheimer ABFS perturbation found negative angular momentum.");
    }
    if (radial.radial_grid.size() != radial.radial_values.size() || radial.radial_grid.size() < 2)
    {
        throw std::invalid_argument("Sternheimer ABFS perturbation found inconsistent radial data.");
    }
    for (std::size_t ir = 1; ir != radial.radial_grid.size(); ++ir)
    {
        if (radial.radial_grid[ir] <= radial.radial_grid[ir - 1])
        {
            throw std::invalid_argument("Sternheimer ABFS perturbation radial grid is not strictly increasing.");
        }
    }
}

} // namespace

namespace ModuleRI
{

void set_sternheimer_coulomb_tail_from_charge(SternheimerRadialPerturbation& potential,
                                              const Numerical_Orbital_Lm& charge)
{
    validate_radial(potential);
    if (charge.getNr() < 3 || charge.getNr() % 2 == 0 || charge.getL() != potential.angular_momentum
        || charge.getType() != potential.type_index || charge.getChi() != potential.radial_index
        || charge.get_r_radial().back() > potential.radial_grid.back() + 1.e-12 || potential.radial_grid.back() <= 0.0)
    {
        throw std::invalid_argument("Coulomb tail requires a matching compact charge within the potential table.");
    }
    std::vector<double> integrand(charge.getNr());
    for (int ir = 0; ir < charge.getNr(); ++ir)
    {
        const double radius = charge.getRadial(ir);
        if (!std::isfinite(radius) || radius < 0.0 || !std::isfinite(charge.getPsi(ir))
            || !std::isfinite(charge.getRab(ir)) || charge.getRab(ir) <= 0.0
            || (ir > 0 && radius <= charge.getRadial(ir - 1)))
        {
            throw std::invalid_argument("Invalid auxiliary charge radial quadrature for Coulomb tail.");
        }
        integrand[ir] = charge.getPsi(ir) * std::pow(radius, charge.getL() + 2);
    }
    double moment = 0.0;
    ModuleBase::Integral::Simpson_Integral(charge.getNr(), integrand.data(), charge.get_rab().data(), moment);
    const double coefficient = ModuleBase::FOUR_PI * moment / (2 * charge.getL() + 1);
    if (!std::isfinite(coefficient))
    {
        throw std::invalid_argument("Nonfinite auxiliary Coulomb multipole moment.");
    }
    potential.coulomb_tail_coefficient = coefficient;
    potential.continue_coulomb_tail = true;
}

std::vector<std::vector<SternheimerRadialPerturbation>> make_sternheimer_radial_perturbations_from_orbitals(
    const std::vector<std::vector<std::vector<Numerical_Orbital_Lm>>>& orbitals)
{
    std::vector<std::vector<SternheimerRadialPerturbation>> radials_by_type(orbitals.size());
    for (std::size_t type = 0; type != orbitals.size(); ++type)
    {
        for (std::size_t l = 0; l != orbitals[type].size(); ++l)
        {
            for (std::size_t n = 0; n != orbitals[type][l].size(); ++n)
            {
                const Numerical_Orbital_Lm& orbital = orbitals[type][l][n];
                SternheimerRadialPerturbation radial;
                radial.type_index = static_cast<int>(type);
                radial.angular_momentum = orbital.getL();
                radial.radial_index = orbital.getChi();
                radial.label = orbital.getLabel();
                radial.radial_grid = orbital.get_r_radial();
                radial.radial_values = orbital.get_psi();
                validate_radial(radial);
                radials_by_type[type].push_back(std::move(radial));
            }
        }
    }
    return radials_by_type;
}

std::vector<SternheimerABFBlochGridChannel> sample_sternheimer_abf_bloch_grid_channels(
    const std::vector<std::vector<SternheimerRadialPerturbation>>& radials_by_type,
    const std::vector<int>& atom_types,
    const std::vector<ModuleBase::Vector3<double>>& atom_positions,
    const SternheimerFDHamiltonian::Grid& grid,
    const SternheimerReducedKPoint& qpoint,
    const int max_channels,
    const int start_channel)
{
    validate_grid(grid);
    validate_qpoint(qpoint, grid.periodic);
    if (start_channel < 0)
    {
        throw std::invalid_argument("Sternheimer ABFS sampling start channel must be nonnegative.");
    }
    if (atom_types.size() != atom_positions.size())
    {
        throw std::invalid_argument("Sternheimer ABFS perturbation atom type/position count mismatch.");
    }

    std::vector<SternheimerABFBlochGridChannel> channels;
    const int size = grid_size(grid);
    int channel_index = 0;

    for (std::size_t iat = 0; iat != atom_types.size(); ++iat)
    {
        const int type = atom_types[iat];
        if (type < 0 || type >= static_cast<int>(radials_by_type.size()))
        {
            throw std::invalid_argument("Sternheimer ABFS perturbation atom type is out of range.");
        }
        struct ActiveRadialGroup
        {
            const SternheimerRadialPerturbation* radial = nullptr;
            double cutoff = 0.0;
            std::vector<std::pair<std::size_t, int>> ch_and_ylm;
        };
        std::vector<ActiveRadialGroup> active_radials;
        const std::size_t atom_ch_begin = channels.size();
        int atom_max_l = 0;
        double atom_max_cutoff = 0.0;
        bool atom_any_coulomb_tail = false;
        bool reached_max = false;
        int atom_local_index = 0;

        for (const SternheimerRadialPerturbation& radial: radials_by_type[type])
        {
            validate_radial(radial);
            if (radial.continue_coulomb_tail
                && (grid.periodic || radial.radial_grid.back() <= 0.0
                    || !std::isfinite(radial.coulomb_tail_coefficient)))
            {
                throw std::invalid_argument(
                    "Coulomb multipole tails require an isolated grid and a charge-derived coefficient.");
            }
            ActiveRadialGroup grp;
            grp.radial = &radial;
            grp.cutoff = radial.radial_grid.back();
            for (int m_index = 0; m_index != 2 * radial.angular_momentum + 1; ++m_index)
            {
                if (max_channels > 0 && static_cast<int>(channels.size()) >= max_channels)
                {
                    reached_max = true;
                    break;
                }
                if (channel_index < start_channel)
                {
                    ++channel_index;
                    ++atom_local_index;
                    continue;
                }
                SternheimerABFBlochGridChannel channel;
                channel.channel_index = channel_index++;
                channel.atom_index = static_cast<int>(iat);
                channel.atom_local_index = atom_local_index++;
                channel.type_index = type;
                channel.angular_momentum = radial.angular_momentum;
                channel.radial_index = radial.radial_index;
                channel.magnetic_index = m_index;
                channel.label = radial.label;
                channel.potential_r.assign(size, std::complex<double>(0.0, 0.0));
                const std::size_t ch_idx = channels.size();
                channels.push_back(std::move(channel));
                grp.ch_and_ylm.emplace_back(ch_idx, radial.angular_momentum * radial.angular_momentum + m_index);
            }
            if (!grp.ch_and_ylm.empty())
            {
                atom_max_l = std::max(atom_max_l, radial.angular_momentum);
                atom_max_cutoff = std::max(atom_max_cutoff, grp.cutoff);
                atom_any_coulomb_tail = atom_any_coulomb_tail || radial.continue_coulomb_tail;
                active_radials.push_back(std::move(grp));
            }
            if (reached_max)
            {
                break;
            }
        }

        const std::size_t atom_nch = channels.size() - atom_ch_begin;
        if (atom_nch > 0)
        {
            std::vector<double> max_abs_by_ch(atom_nch, 0.0);
#pragma omp parallel
            {
                std::vector<double> ylm;
                std::vector<double> local_max(atom_nch, 0.0);
#pragma omp for collapse(3) schedule(static)
                for (int iz = 0; iz != grid.nz; ++iz)
                {
                    for (int iy = 0; iy != grid.ny; ++iy)
                    {
                        for (int ix = 0; ix != grid.nx; ++ix)
                        {
                            const std::array<double, 3> position
                                = sternheimer_fd_grid_cartesian_position(grid, ix, iy, iz);
                            const std::array<double, 3> displacement{position[0] - atom_positions[iat].x,
                                                                     position[1] - atom_positions[iat].y,
                                                                     position[2] - atom_positions[iat].z};
                            const std::array<PeriodicImageRange, 3> image_ranges
                                = periodic_image_ranges(displacement, grid, atom_max_cutoff);
                            const int ir = grid_index(grid, ix, iy, iz);

                            for (int rz = image_ranges[2].first; rz <= image_ranges[2].last; ++rz)
                            {
                                for (int ry = image_ranges[1].first; ry <= image_ranges[1].last; ++ry)
                                {
                                    for (int rx = image_ranges[0].first; rx <= image_ranges[0].last; ++rx)
                                    {
                                        const std::array<int, 3> image{rx, ry, rz};
                                        const std::array<double, 3> translation
                                            = sternheimer_fd_grid_lattice_translation(grid, image);
                                        const double dx = displacement[0] - translation[0];
                                        const double dy = displacement[1] - translation[1];
                                        const double dz = displacement[2] - translation[2];
                                        const double radius = std::sqrt(dx * dx + dy * dy + dz * dz);
                                        if (radius > atom_max_cutoff && !atom_any_coulomb_tail)
                                        {
                                            continue;
                                        }
                                        evaluate_real_spherical_harmonics(atom_max_l, dx, dy, dz, ylm);
                                        const std::complex<double> phase = sternheimer_bloch_phase(qpoint, image);

                                        for (const auto& grp : active_radials)
                                        {
                                            const auto& radial = *grp.radial;
                                            if (radius > grp.cutoff && !radial.continue_coulomb_tail)
                                            {
                                                continue;
                                            }
                                            const double radial_value
                                                = radius > grp.cutoff
                                                      ? radial.coulomb_tail_coefficient
                                                            / std::pow(radius, radial.angular_momentum + 1)
                                                      : interpolate_radial(radial.radial_grid,
                                                                           radial.radial_values,
                                                                           radius);
                                            const std::complex<double> scaled = phase * radial_value;
                                            for (const auto& cy : grp.ch_and_ylm)
                                            {
                                                channels[cy.first].potential_r[ir] += scaled * ylm[cy.second];
                                            }
                                        }
                                    }
                                }
                            }
                            for (std::size_t k = 0; k < atom_nch; ++k)
                            {
                                local_max[k] = std::max(local_max[k], std::abs(channels[atom_ch_begin + k].potential_r[ir]));
                            }
                        }
                    }
                }
#pragma omp critical
                {
                    for (std::size_t k = 0; k < atom_nch; ++k)
                    {
                        max_abs_by_ch[k] = std::max(max_abs_by_ch[k], local_max[k]);
                    }
                }
            }
            for (std::size_t k = 0; k < atom_nch; ++k)
            {
                channels[atom_ch_begin + k].max_abs = max_abs_by_ch[k];
            }
        }
        if (reached_max)
        {
            return channels;
        }
    }
    return channels;
}

std::vector<SternheimerABFGridChannel> describe_sternheimer_abf_grid_channels(
    const std::vector<std::vector<SternheimerRadialPerturbation>>& radials_by_type,
    const std::vector<int>& atom_types,
    const std::vector<ModuleBase::Vector3<double>>& atom_positions,
    const int max_channels)
{
    if (atom_types.size() != atom_positions.size())
    {
        throw std::invalid_argument("Sternheimer ABFS perturbation atom type/position count mismatch.");
    }

    std::vector<SternheimerABFGridChannel> channels;
    int channel_index = 0;
    for (std::size_t iat = 0; iat != atom_types.size(); ++iat)
    {
        const int type = atom_types[iat];
        if (type < 0 || type >= static_cast<int>(radials_by_type.size()))
        {
            throw std::invalid_argument("Sternheimer ABFS perturbation atom type is out of range.");
        }
        int atom_local_index = 0;
        for (const SternheimerRadialPerturbation& radial: radials_by_type[static_cast<std::size_t>(type)])
        {
            validate_radial(radial);
            for (int m_index = 0; m_index != 2 * radial.angular_momentum + 1; ++m_index)
            {
                if (max_channels > 0 && static_cast<int>(channels.size()) >= max_channels)
                {
                    return channels;
                }
                SternheimerABFGridChannel channel;
                channel.channel_index = channel_index++;
                channel.atom_index = static_cast<int>(iat);
                channel.atom_local_index = atom_local_index++;
                channel.type_index = type;
                channel.angular_momentum = radial.angular_momentum;
                channel.radial_index = radial.radial_index;
                channel.magnetic_index = m_index;
                channel.label = radial.label;
                channels.push_back(std::move(channel));
            }
        }
    }
    return channels;
}

std::vector<SternheimerABFGridChannel> sample_sternheimer_abf_grid_channels(
    const std::vector<std::vector<SternheimerRadialPerturbation>>& radials_by_type,
    const std::vector<int>& atom_types,
    const std::vector<ModuleBase::Vector3<double>>& atom_positions,
    const SternheimerFDHamiltonian::Grid& grid,
    const int max_channels)
{
    const std::vector<SternheimerABFBlochGridChannel> bloch_channels
        = sample_sternheimer_abf_bloch_grid_channels(
            radials_by_type, atom_types, atom_positions, grid, {0.0, 0.0, 0.0}, max_channels);

    std::vector<SternheimerABFGridChannel> channels;
    channels.reserve(bloch_channels.size());
    for (const SternheimerABFBlochGridChannel& bloch: bloch_channels)
    {
        SternheimerABFGridChannel channel;
        channel.channel_index = bloch.channel_index;
        channel.atom_index = bloch.atom_index;
        channel.atom_local_index = bloch.atom_local_index;
        channel.type_index = bloch.type_index;
        channel.angular_momentum = bloch.angular_momentum;
        channel.radial_index = bloch.radial_index;
        channel.magnetic_index = bloch.magnetic_index;
        channel.label = bloch.label;
        channel.max_abs = bloch.max_abs;
        channel.potential_r.reserve(bloch.potential_r.size());
        for (const std::complex<double>& value: bloch.potential_r)
        {
            if (std::abs(value.imag()) > 1.0e-13 * std::max(1.0, channel.max_abs))
            {
                throw std::runtime_error("Sternheimer ABFS Gamma potential acquired an unexpected imaginary part.");
            }
            channel.potential_r.push_back(value.real());
        }
        channels.push_back(std::move(channel));
    }
    return channels;
}

std::vector<std::vector<double>> sample_sternheimer_abf_grid_channel_transform(
    const std::vector<std::vector<SternheimerRadialPerturbation>>& radials_by_type,
    const std::vector<int>& atom_types,
    const std::vector<ModuleBase::Vector3<double>>& atom_positions,
    const SternheimerFDHamiltonian::Grid& grid,
    std::vector<SternheimerABFGridChannel>& channel_metadata,
    const std::vector<double>& raw_to_output_transform,
    const int output_channels)
{
    validate_grid(grid);
    if (channel_metadata.empty() || output_channels <= 0)
    {
        throw std::invalid_argument("Sternheimer ABFS channel transform requires positive input and output dimensions.");
    }
    const std::size_t raw_channels = channel_metadata.size();
    const std::size_t expected_transform_size
        = raw_channels * static_cast<std::size_t>(output_channels);
    if (raw_to_output_transform.size() != expected_transform_size)
    {
        throw std::invalid_argument("Sternheimer ABFS channel transform has inconsistent dimensions.");
    }

    const std::size_t size = static_cast<std::size_t>(grid_size(grid));
    std::vector<std::vector<double>> transformed(
        static_cast<std::size_t>(output_channels), std::vector<double>(size, 0.0));
    for (std::size_t raw_index = 0; raw_index != raw_channels; ++raw_index)
    {
        const std::vector<SternheimerABFBlochGridChannel> sampled
            = sample_sternheimer_abf_bloch_grid_channels(radials_by_type,
                                                          atom_types,
                                                          atom_positions,
                                                          grid,
                                                          {0.0, 0.0, 0.0},
                                                          1,
                                                          static_cast<int>(raw_index));
        if (sampled.size() != 1)
        {
            throw std::runtime_error("Sternheimer ABFS channel transform could not sample a raw channel.");
        }
        SternheimerABFGridChannel& metadata = channel_metadata[raw_index];
        const SternheimerABFBlochGridChannel& raw_channel = sampled.front();
        if (metadata.channel_index != raw_channel.channel_index || metadata.atom_index != raw_channel.atom_index
            || metadata.atom_local_index != raw_channel.atom_local_index || metadata.type_index != raw_channel.type_index
            || metadata.angular_momentum != raw_channel.angular_momentum
            || metadata.radial_index != raw_channel.radial_index || metadata.magnetic_index != raw_channel.magnetic_index
            || metadata.label != raw_channel.label || raw_channel.potential_r.size() != size)
        {
            throw std::runtime_error("Sternheimer ABFS channel transform metadata does not match sampled channels.");
        }
        metadata.max_abs = raw_channel.max_abs;

        for (std::size_t grid_begin = 0; grid_begin != size;
             grid_begin += static_cast<std::size_t>(sternheimer_abfs_transform_grid_chunk))
        {
            const std::size_t grid_end
                = std::min(size, grid_begin + static_cast<std::size_t>(sternheimer_abfs_transform_grid_chunk));
            for (std::size_t ir = grid_begin; ir != grid_end; ++ir)
            {
                const std::complex<double>& value = raw_channel.potential_r[ir];
                if (std::abs(value.imag()) > 1.0e-13 * std::max(1.0, raw_channel.max_abs))
                {
                    throw std::runtime_error("Sternheimer ABFS Gamma potential acquired an unexpected imaginary part.");
                }
                for (int output = 0; output != output_channels; ++output)
                {
                    transformed[static_cast<std::size_t>(output)][ir]
                        += value.real()
                           * raw_to_output_transform[raw_index * static_cast<std::size_t>(output_channels)
                                                     + static_cast<std::size_t>(output)];
                }
            }
        }
    }
    return transformed;
}

void solve_sternheimer_abf_periodic_full_coulomb_in_place(std::vector<SternheimerABFBlochGridChannel>& density_channels,
                                                          const SternheimerFDHamiltonian::Grid& grid,
                                                          const SternheimerReducedKPoint& qpoint,
                                                          const double gamma_inverse_k2)
{
    validate_grid(grid);
    validate_qpoint(qpoint, grid.periodic);
    if (!grid.periodic)
    {
        throw std::invalid_argument("Sternheimer periodic Poisson solve requires a periodic grid.");
    }
    if (!std::isfinite(gamma_inverse_k2) || gamma_inverse_k2 < 0.0)
    {
        throw std::invalid_argument("Sternheimer periodic Poisson Gamma factor must be finite and nonnegative.");
    }
    const bool gamma_qpoint = is_gamma_qpoint(qpoint);
    if (!gamma_qpoint && gamma_inverse_k2 != 0.0)
    {
        throw std::invalid_argument("A non-Gamma periodic Poisson solve cannot use a Gamma zero-mode factor.");
    }
    const int size = grid_size(grid);
    for (const SternheimerABFBlochGridChannel& density: density_channels)
    {
        if (density.potential_r.size() != static_cast<std::size_t>(size))
        {
            throw std::invalid_argument(
                "Sternheimer periodic Poisson density size does not match the grid.");
        }
    }
    if (density_channels.empty())
    {
        return;
    }
    const SternheimerFDLatticeVectors dual = sternheimer_fd_grid_dual_vectors(grid);
    std::vector<std::complex<double>> bloch_phase(static_cast<std::size_t>(size));
    std::vector<double> coulomb_factor(static_cast<std::size_t>(size), 0.0);
#pragma omp parallel for collapse(3) schedule(static)
    for (int ix = 0; ix != grid.nx; ++ix)
    {
        for (int iy = 0; iy != grid.ny; ++iy)
        {
            for (int iz = 0; iz != grid.nz; ++iz)
            {
                const int ig = grid_index(grid, ix, iy, iz);
                const double phase_angle
                    = ModuleBase::TWO_PI
                      * (qpoint[0] * static_cast<double>(ix) / grid.nx + qpoint[1] * static_cast<double>(iy) / grid.ny
                         + qpoint[2] * static_cast<double>(iz) / grid.nz);
                bloch_phase[static_cast<std::size_t>(ig)] = std::exp(std::complex<double>(0.0, phase_angle));
                const std::array<double, 3> reduced_wavevector{
                    static_cast<double>(signed_fft_index(ix, grid.nx)) + qpoint[0],
                    static_cast<double>(signed_fft_index(iy, grid.ny)) + qpoint[1],
                    static_cast<double>(signed_fft_index(iz, grid.nz)) + qpoint[2]};
                std::array<double, 3> wavevector{};
                for (int direction = 0; direction != 3; ++direction)
                {
                    for (int component = 0; component != 3; ++component)
                    {
                        wavevector[component]
                            += ModuleBase::TWO_PI * reduced_wavevector[direction] * dual[direction][component];
                    }
                }
                const double wavevector_squared
                    = wavevector[0] * wavevector[0] + wavevector[1] * wavevector[1] + wavevector[2] * wavevector[2];
                if (wavevector_squared <= 1.0e-28)
                {
                    if (!gamma_qpoint)
                    {
                        throw std::runtime_error(
                            "Sternheimer periodic Poisson solve encountered an unexpected zero G+q vector.");
                    }
                    coulomb_factor[static_cast<std::size_t>(ig)]
                        = ModuleBase::FOUR_PI * gamma_inverse_k2 / static_cast<double>(size);
                }
                else
                {
                    coulomb_factor[static_cast<std::size_t>(ig)]
                        = ModuleBase::FOUR_PI / (wavevector_squared * static_cast<double>(size));
                }
            }
        }
    }

    struct FFTWorkspace
    {
        explicit FFTWorkspace(const SternheimerFDHamiltonian::Grid& workspace_grid)
        {
            buffer = fftw_alloc_complex(static_cast<std::size_t>(workspace_grid.size()));
            if (buffer == nullptr)
            {
                throw std::bad_alloc();
            }
            forward = fftw_plan_dft_3d(workspace_grid.nx,
                                       workspace_grid.ny,
                                       workspace_grid.nz,
                                       buffer,
                                       buffer,
                                       FFTW_FORWARD,
                                       FFTW_ESTIMATE);
            backward = fftw_plan_dft_3d(workspace_grid.nx,
                                        workspace_grid.ny,
                                        workspace_grid.nz,
                                        buffer,
                                        buffer,
                                        FFTW_BACKWARD,
                                        FFTW_ESTIMATE);
            if (forward == nullptr || backward == nullptr)
            {
                if (forward != nullptr)
                {
                    fftw_destroy_plan(forward);
                    forward = nullptr;
                }
                if (backward != nullptr)
                {
                    fftw_destroy_plan(backward);
                    backward = nullptr;
                }
                fftw_free(buffer);
                buffer = nullptr;
                throw std::runtime_error("Failed to initialize the Sternheimer periodic Poisson FFT.");
            }
        }
        ~FFTWorkspace()
        {
            if (forward != nullptr)
                fftw_destroy_plan(forward);
            if (backward != nullptr)
                fftw_destroy_plan(backward);
            if (buffer != nullptr)
                fftw_free(buffer);
        }
        fftw_complex* buffer = nullptr;
        fftw_plan forward = nullptr;
        fftw_plan backward = nullptr;
    };

    int worker_count = 1;
#ifdef _OPENMP
    worker_count = std::min(static_cast<int>(density_channels.size()), omp_get_max_threads());
#endif
    std::vector<std::unique_ptr<FFTWorkspace>> workspaces;
    workspaces.reserve(static_cast<std::size_t>(worker_count));
    for (int worker = 0; worker != worker_count; ++worker)
    {
        workspaces.emplace_back(new FFTWorkspace(grid));
    }

#pragma omp parallel for schedule(dynamic) num_threads(worker_count)
    for (std::size_t ichannel = 0; ichannel < density_channels.size(); ++ichannel)
    {
        int worker = 0;
#ifdef _OPENMP
        worker = omp_get_thread_num();
#endif
        FFTWorkspace& workspace = *workspaces[static_cast<std::size_t>(worker)];
        auto& channel = density_channels[ichannel];
        for (int ir = 0; ir != size; ++ir)
        {
            const std::complex<double> periodic_value = std::conj(bloch_phase[static_cast<std::size_t>(ir)])
                                                        * channel.potential_r[static_cast<std::size_t>(ir)];
            workspace.buffer[ir][0] = periodic_value.real();
            workspace.buffer[ir][1] = periodic_value.imag();
        }
        fftw_execute(workspace.forward);
        for (int ig = 0; ig != size; ++ig)
        {
            const double factor = coulomb_factor[static_cast<std::size_t>(ig)];
            workspace.buffer[ig][0] *= factor;
            workspace.buffer[ig][1] *= factor;
        }
        fftw_execute(workspace.backward);
        double max_abs = 0.0;
        for (int ir = 0; ir != size; ++ir)
        {
            const std::complex<double> periodic_potential(workspace.buffer[ir][0], workspace.buffer[ir][1]);
            channel.potential_r[static_cast<std::size_t>(ir)]
                = bloch_phase[static_cast<std::size_t>(ir)] * periodic_potential;
            max_abs = std::max(max_abs, std::abs(channel.potential_r[static_cast<std::size_t>(ir)]));
        }
        channel.max_abs = max_abs;
    }
}

std::vector<SternheimerABFBlochGridChannel> solve_sternheimer_abf_periodic_full_coulomb(
    const std::vector<SternheimerABFBlochGridChannel>& density_channels,
    const SternheimerFDHamiltonian::Grid& grid,
    const SternheimerReducedKPoint& qpoint,
    const double gamma_inverse_k2)
{
    std::vector<SternheimerABFBlochGridChannel> potentials = density_channels;
    solve_sternheimer_abf_periodic_full_coulomb_in_place(potentials, grid, qpoint, gamma_inverse_k2);
    return potentials;
}

std::vector<std::complex<double>> sternheimer_grid_projected_matrix(
    const std::vector<SternheimerABFBlochGridChannel>& densities,
    const std::vector<SternheimerABFBlochGridChannel>& potentials,
    const double volume_element)
{
    if (!(volume_element > 0.0) || !std::isfinite(volume_element))
    {
        throw std::invalid_argument("Sternheimer grid projection requires a positive finite volume element.");
    }
    if (densities.size() != potentials.size())
    {
        throw std::invalid_argument("Sternheimer grid projection channel counts differ.");
    }
    const std::size_t size = densities.size();
    std::vector<std::complex<double>> matrix(size * size, std::complex<double>(0.0, 0.0));
    if (size == 0)
    {
        return matrix;
    }
    const std::size_t ngrid = densities[0].potential_r.size();
    for (std::size_t idx = 0; idx != size; ++idx)
    {
        if (densities[idx].potential_r.size() != ngrid || potentials[idx].potential_r.size() != ngrid)
        {
            throw std::invalid_argument("Sternheimer grid projection vector sizes differ.");
        }
    }
    if (ngrid == 0)
    {
        return matrix;
    }
    // Chunked column-major (blk x size) BLAS zgemm_ to evaluate volume_element * D^H * P
    // with bounded memory on large supercell grids.
    const std::size_t blk_max = 4096;
    const std::size_t n_blocks = (ngrid + blk_max - 1) / blk_max;
    std::vector<std::complex<double>> col_major(size * size, std::complex<double>(0.0, 0.0));
    const int n_i = static_cast<int>(size);
    const std::complex<double> alpha(volume_element, 0.0);
    const std::complex<double> beta(1.0, 0.0);
    const char transC = 'C';
    const char transN = 'N';
#pragma omp parallel
    {
        const std::size_t blk_cap = std::min(ngrid, blk_max);
        std::vector<std::complex<double>> d_mat(blk_cap * size);
        std::vector<std::complex<double>> p_mat(blk_cap * size);
        std::vector<std::complex<double>> local_cm(size * size, std::complex<double>(0.0, 0.0));
#pragma omp for schedule(static)
        for (std::size_t ib = 0; ib < n_blocks; ++ib)
        {
            const std::size_t ir0 = ib * blk_max;
            const std::size_t blk = std::min(blk_max, ngrid - ir0);
            const int k_i = static_cast<int>(blk);
            for (std::size_t idx = 0; idx < size; ++idx)
            {
                const auto* dsrc = densities[idx].potential_r.data() + ir0;
                const auto* psrc = potentials[idx].potential_r.data() + ir0;
                std::copy(dsrc, dsrc + blk, d_mat.data() + idx * blk);
                std::copy(psrc, psrc + blk, p_mat.data() + idx * blk);
            }
            zgemm_(&transC, &transN, &n_i, &n_i, &k_i, &alpha, d_mat.data(), &k_i,
                   p_mat.data(), &k_i, &beta, local_cm.data(), &n_i);
        }
#pragma omp critical
        {
            for (std::size_t idx = 0; idx < size * size; ++idx)
            {
                col_major[idx] += local_cm[idx];
            }
        }
    }
    // Scatter column-major Fortran output into caller-expected row-major [row * size + col].
    for (std::size_t row = 0; row != size; ++row)
    {
        for (std::size_t col = 0; col != size; ++col)
        {
            matrix[row * size + col] = col_major[col * size + row];
        }
    }
    return matrix;
}

SternheimerCoulombProjectionDiagnostic compare_sternheimer_periodic_coulomb_projection(
    const std::vector<SternheimerABFBlochGridChannel>& densities,
    const std::vector<SternheimerABFBlochGridChannel>& potentials,
    const std::vector<std::complex<double>>& target_coulomb,
    const double volume_element)
{
    const std::size_t size = densities.size();
    const std::size_t matrix_size = size * size;
    if (size == 0 || potentials.size() != size || target_coulomb.size() != matrix_size)
    {
        throw std::invalid_argument("Sternheimer Coulomb projection comparison received inconsistent dimensions.");
    }

    const std::vector<std::complex<double>> current
        = sternheimer_grid_projected_matrix(densities, potentials, volume_element);
    double target_norm_squared = 0.0;
    double difference_norm_squared = 0.0;
    for (std::size_t index = 0; index != matrix_size; ++index)
    {
        target_norm_squared += std::norm(target_coulomb[index]);
        difference_norm_squared += std::norm(target_coulomb[index] - current[index]);
    }
    if (!(target_norm_squared > 0.0))
    {
        throw std::invalid_argument("Sternheimer target Coulomb matrix has zero norm.");
    }

    return {std::sqrt(difference_norm_squared / target_norm_squared)};
}

} // namespace ModuleRI
