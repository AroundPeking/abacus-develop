#include <cstring>
#include <chrono>
#include <cstdio>
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_molecular_driver.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_chi0.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_delta.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_mesh.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_transfer.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace ModuleRI
{
namespace fe
{

namespace
{

// Rydberg -> Hartree for energies and potentials.
constexpr double kRyToHa = 0.5;

SternheimerFEGridArray halved(const SternheimerFEGridArray& grid)
{
    SternheimerFEGridArray out = grid;
    for (auto& v: out.values) { v *= kRyToHa; }
    return out;
}

SternheimerFEGridFunction to_transfer_grid(const SternheimerFEGridArray& grid)
{
    SternheimerFEGridFunction function;
    function.dims[0] = grid.dims[0];
    function.dims[1] = grid.dims[1];
    function.dims[2] = grid.dims[2];
    for (int d = 0; d < 3; ++d) { for (int e = 0; e < 3; ++e) { function.cell[d][e] = grid.cell[d][e]; } }
    function.values = grid.values;
    function.z_fastest = grid.z_fastest;
    return function;
}

// Center-refined geometric element partition on [0, 1].
// Places n_core uniform fine elements across [0.5 - half_width, 0.5 + half_width]
// and n_side = (n - n_core) / 2 geometrically graded elements on each side
// growing smoothly from h_core toward the periodic cell boundary.
std::vector<double> mesh_fractions(int n, double half_width)
{
    std::vector<double> fractions(static_cast<std::size_t>(n) + 1);
    for (int i = 0; i <= n; ++i) { fractions[static_cast<std::size_t>(i)] = static_cast<double>(i) / n; }
    if (n < 3 || half_width <= 0.0 || half_width >= 0.5) { return fractions; }

    int n_side = (n >= 7) ? 2 : 1;
    if (const char* nside_env = std::getenv("ABACUS_STERNHEIMER_FE_NSIDE"))
    {
        const int parsed = std::atoi(nside_env);
        if (parsed >= 1 && n - 2 * parsed >= 1) { n_side = parsed; }
    }
    const int n_core = n - 2 * n_side;
    const double left = 0.5 - half_width;
    const double right = 0.5 + half_width;
    const double h_core = (right - left) / static_cast<double>(n_core);

    std::vector<double> side_widths(static_cast<std::size_t>(n_side), left / static_cast<double>(n_side));
    if (n_side > 1 && left > static_cast<double>(n_side) * h_core)
    {
        // Solve sum_{k=1}^{n_side} h_core * r^k = left for r > 1.
        double lo = 1.0, hi = 20.0;
        for (int it = 0; it < 50; ++it)
        {
            const double mid = 0.5 * (lo + hi);
            double sum = 0.0, rk = mid;
            for (int k = 0; k < n_side; ++k) { sum += h_core * rk; rk *= mid; }
            if (sum < left) { lo = mid; } else { hi = mid; }
        }
        const double r = 0.5 * (lo + hi);
        double rk = r, sum = 0.0;
        for (int k = 0; k < n_side; ++k)
        {
            side_widths[static_cast<std::size_t>(k)] = h_core * rk;
            sum += side_widths[static_cast<std::size_t>(k)];
            rk *= r;
        }
        const double scale = left / sum;
        for (double& w: side_widths) { w *= scale; }
    }

    fractions[0] = 0.0;
    for (int k = 0; k < n_side; ++k)
    {
        // Outermost element first: side_widths[n_side - 1 - k]
        fractions[static_cast<std::size_t>(k + 1)]
            = fractions[static_cast<std::size_t>(k)] + side_widths[static_cast<std::size_t>(n_side - 1 - k)];
    }
    for (int i = 1; i <= n_core; ++i)
    {
        fractions[static_cast<std::size_t>(n_side + i)] = left + h_core * static_cast<double>(i);
    }
    for (int k = 0; k < n_side; ++k)
    {
        fractions[static_cast<std::size_t>(n_side + n_core + k + 1)]
            = fractions[static_cast<std::size_t>(n_side + n_core + k)] + side_widths[static_cast<std::size_t>(k)];
    }
    fractions[static_cast<std::size_t>(n)] = 1.0;
    return fractions;
}

std::complex<double> vec_dot(const std::vector<std::complex<double>>& a,
                             const std::vector<std::complex<double>>& b)
{
    std::complex<double> sum(0.0, 0.0);
    const std::size_t n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) { sum += std::conj(a[i]) * b[i]; }
    return sum;
}

} // namespace

SternheimerFEGridArray read_grid(const int dims[3], const double cell[3][3],
                                 const std::vector<double>& values)
{
    SternheimerFEGridArray grid;
    for (int d = 0; d < 3; ++d)
    {
        grid.dims[d] = dims[d];
        for (int e = 0; e < 3; ++e) { grid.cell[d][e] = cell[d][e]; }
    }
    grid.values = values;
    return grid;
}

SternheimerFEMolecularResult run_sternheimer_fe_molecular(const SternheimerFEMolecularInput& input)
{
    const bool use_streaming_channels = static_cast<bool>(input.channel_values_provider);
    const int nchannel = use_streaming_channels ? input.num_channels_override : static_cast<int>(input.channels.size());
    if (nchannel <= 0 || input.occupied_real.empty())
    {
        throw std::invalid_argument("FE molecular driver needs at least one channel and one occupied state.");
    }
    // Box geometry comes from the producer cell vectors, not from a cube of the
    // diagonal length.  Using sqrt(Lx^2+Ly^2+Lz^2) as the side of a cube (the
    // earlier form) built a box 1.73x too wide in every direction, so the FE
    // mesh extended outside the periodic DFT cell and the grid interpolation
    // wrapped inside it: the FE operator then had nothing to do with the DFT
    // data it was supposed to represent.
    SternheimerFEMeshSpec spec;
    if (input.box_length > 0.0)
    {
        spec.a1[0] = input.box_length;
        spec.a2[1] = input.box_length;
        spec.a3[2] = input.box_length;
    }
    else
    {
        for (int d = 0; d < 3; ++d)
        {
            spec.a1[d] = input.local_potential.cell[d][0];
            spec.a2[d] = input.local_potential.cell[d][1];
            spec.a3[d] = input.local_potential.cell[d][2];
        }
        const double va = spec.a1[0] * (spec.a2[1] * spec.a3[2] - spec.a2[2] * spec.a3[1])
                          - spec.a1[1] * (spec.a2[0] * spec.a3[2] - spec.a2[2] * spec.a3[0])
                          + spec.a1[2] * (spec.a2[0] * spec.a3[1] - spec.a2[1] * spec.a3[0]);
        if (std::abs(va) < 1e-12) { throw std::invalid_argument("FE molecular driver: singular cell."); }
    }
    spec.n1 = spec.n2 = spec.nz = input.elements_per_direction;
    spec.order = input.order;
    spec.periodic_x = input.periodic;
    spec.periodic_y = input.periodic;
    spec.periodic_z = input.periodic;
    if (!input.periodic)
    {
        // A non-periodic response mesh needs the Dirichlet degrees of freedom
        // eliminated from every operator application (P H P, not P H).  That is
        // not implemented: a multiplicative mask was tried and it broke
        // Hermiticity, and the correct confined operator has not been defined.
        // Refuse rather than silently solve an unconstrained box.
        throw std::invalid_argument(
            "FE molecular driver: a non-periodic (Dirichlet) response mesh is not supported yet; "
            "the boundary condition is not implemented. Keep the mesh periodic.");
    }
    if (input.graded)
    {
        spec.x_fractions = mesh_fractions(spec.n1, input.graded_fraction);
        spec.y_fractions = mesh_fractions(spec.n2, input.graded_fraction);
        spec.z_fractions = mesh_fractions(spec.nz, input.graded_fraction);
    }

    SternheimerFEMesh mesh(spec);
    const int ndof = mesh.ndof();
    const SternheimerFESystem system = assemble_sternheimer_fe_system(mesh, input.quadrature_points);
    const SternheimerFEQuadratureCache quad_cache
        = build_sternheimer_fe_quadrature_cache(mesh, input.quadrature_points);
    const std::size_t nquad_total = quad_cache.points.size();

    // Local potential in Hartree on the FE mesh.
    const SternheimerFEGridFunction local_ha = to_transfer_grid(halved(input.local_potential));
    SternheimerFEHamiltonian hamiltonian(mesh, system, &local_ha,
                                         input.atoms.empty() ? nullptr : &input.atoms,
                                         input.quadrature_points);
    const double k[3] = {0.0, 0.0, 0.0};

    // Occupied states: interpolate each orbital once onto FE quadrature points
    // and reuse those samples for both L2 projection and channel source products.
    const std::size_t nocc = input.occupied_real.size();
    std::vector<std::vector<std::complex<double>>> occupied_quad(
        nocc, std::vector<std::complex<double>>(nquad_total, std::complex<double>(0.0, 0.0)));
    std::vector<std::vector<std::complex<double>>> occupied;
    occupied.reserve(nocc);
    {
        std::vector<double> re_quad, im_quad;
        for (std::size_t n = 0; n < nocc; ++n)
        {
            const SternheimerFEGridFunction real_part = to_transfer_grid(input.occupied_real[n]);
            interpolate_sternheimer_fe_grid(real_part, quad_cache.points, re_quad);
            const bool has_imag = n < input.occupied_imag.size();
            if (has_imag)
            {
                const SternheimerFEGridFunction imag_part = to_transfer_grid(input.occupied_imag[n]);
                interpolate_sternheimer_fe_grid(imag_part, quad_cache.points, im_quad);
            }
            for (std::size_t q = 0; q < nquad_total; ++q)
            {
                occupied_quad[n][q] = std::complex<double>(re_quad[q], has_imag ? im_quad[q] : 0.0);
            }
            std::vector<std::complex<double>> rhs;
            project_sternheimer_fe_quadrature_values(quad_cache, occupied_quad[n], rhs);
            std::vector<std::complex<double>> solution;
            solve_sternheimer_fe_overlap_cg(system, rhs, solution, 1e-12, 4000, nullptr);
            occupied.push_back(std::move(solution));
        }
    }
    orthonormalize_sternheimer_fe_block(system, occupied);

    std::vector<std::vector<std::complex<double>>> retained_raw;
    retained_raw.reserve(input.retained_real.size());
    {
        std::vector<double> re_quad, im_quad;
        std::vector<std::complex<double>> psi_quad(nquad_total);
        for (std::size_t a = 0; a < input.retained_real.size(); ++a)
        {
            const SternheimerFEGridFunction real_part = to_transfer_grid(input.retained_real[a]);
            interpolate_sternheimer_fe_grid(real_part, quad_cache.points, re_quad);
            const bool has_imag = a < input.retained_imag.size();
            if (has_imag)
            {
                const SternheimerFEGridFunction imag_part = to_transfer_grid(input.retained_imag[a]);
                interpolate_sternheimer_fe_grid(imag_part, quad_cache.points, im_quad);
            }
            for (std::size_t q = 0; q < nquad_total; ++q)
            {
                psi_quad[q] = std::complex<double>(re_quad[q], has_imag ? im_quad[q] : 0.0);
            }
            std::vector<std::complex<double>> rhs;
            project_sternheimer_fe_quadrature_values(quad_cache, psi_quad, rhs);
            std::vector<std::complex<double>> solution;
            solve_sternheimer_fe_overlap_cg(system, rhs, solution, 1e-12, 4000, nullptr);
            retained_raw.push_back(std::move(solution));
        }
    }

    std::vector<std::vector<std::complex<double>>> retained = retained_raw;
    std::vector<double> retained_energies;
    if (!retained.empty())
    {
        // Re-orthonormalize against the occupied states and make the retained
        // block a Ritz block of H; the elimination requires <a_i|H-eps S|a_j>=0.
        std::vector<std::vector<std::complex<double>>> combined = occupied;
        for (const auto& v: retained) { combined.push_back(v); }
        orthonormalize_sternheimer_fe_block(system, combined);
        retained.assign(combined.begin() + static_cast<std::ptrdiff_t>(occupied.size()), combined.end());
        ritz_rotate_sternheimer_fe_block(system, hamiltonian, k, retained, retained_energies);
    }

    if (std::getenv("ABACUS_STERNHEIMER_FE_DIAG") != nullptr && input.channel_begin <= 0)
    {
        std::fprintf(stderr, "[FE_DIAG] ndof=%d nocc=%zu nret=%zu atoms=%zu\n",
                     ndof, occupied.size(), retained.size(), input.atoms.size());
        for (std::size_t n = 0; n < occupied.size(); ++n)
        {
            std::vector<std::complex<double>> t_v(static_cast<std::size_t>(ndof), 0.0);
            std::vector<std::complex<double>> vl_v(static_cast<std::size_t>(ndof), 0.0);
            std::vector<std::complex<double>> nl_v(static_cast<std::size_t>(ndof), 0.0);
            std::vector<std::complex<double>> h_v(static_cast<std::size_t>(ndof), 0.0);
            apply_sternheimer_fe_bloch_hamiltonian(system, k, occupied[n], t_v);
            if (hamiltonian.has_local_potential()) { hamiltonian.apply_local(occupied[n], vl_v); }
            hamiltonian.add_nonlocal(occupied[n], nl_v);
            hamiltonian.apply(k, occupied[n], h_v);
            const double e_pbe = n < input.occupied_energies_ry.size() ? kRyToHa * input.occupied_energies_ry[n] : 0.0;
            std::fprintf(stderr, "[FE_DIAG] occ[%zu]: pbe=%.6f Ha  <H>=%.6f (T=%.6f Vloc=%.6f Vnl=%.6f)\n",
                         n, e_pbe, vec_dot(occupied[n], h_v).real(),
                         vec_dot(occupied[n], t_v).real(),
                         vec_dot(occupied[n], vl_v).real(),
                         vec_dot(occupied[n], nl_v).real());
        }
        if (!retained_energies.empty())
        {
            std::fprintf(stderr, "[FE_DIAG] ritz_virt[%zu]: first5=%.6f %.6f %.6f %.6f %.6f  last=%.6f Ha\n",
                         retained_energies.size(),
                         retained_energies[0],
                         retained_energies.size() > 1 ? retained_energies[1] : 0.0,
                         retained_energies.size() > 2 ? retained_energies[2] : 0.0,
                         retained_energies.size() > 3 ? retained_energies[3] : 0.0,
                         retained_energies.size() > 4 ? retained_energies[4] : 0.0,
                         retained_energies.back());
        }
        // S-orthonormal Lanczos lowest-eigenvalue audit on H_FE and P_occ^H H_FE P_occ
        // to detect any spurious bound states below HOMO.
        auto run_lanczos_lowest = [&](const char* tag, bool project_out_occ) {
            std::vector<std::vector<std::complex<double>>> occ_s(occupied.size(),
                std::vector<std::complex<double>>(static_cast<std::size_t>(ndof), 0.0));
            if (project_out_occ)
            {
                for (std::size_t j = 0; j < occupied.size(); ++j) { apply_sternheimer_fe_overlap(system, occupied[j], occ_s[j]); }
            }
            auto proj = [&](std::vector<std::complex<double>>& v) {
                if (!project_out_occ) { return; }
                for (std::size_t j = 0; j < occupied.size(); ++j)
                {
                    const std::complex<double> c = vec_dot(occ_s[j], v);
                    for (int i = 0; i < ndof; ++i) { v[static_cast<std::size_t>(i)] -= c * occupied[j][static_cast<std::size_t>(i)]; }
                }
            };
            auto proj_adj = [&](std::vector<std::complex<double>>& v) {
                if (!project_out_occ) { return; }
                for (std::size_t j = 0; j < occupied.size(); ++j)
                {
                    const std::complex<double> c = vec_dot(occupied[j], v);
                    for (int i = 0; i < ndof; ++i) { v[static_cast<std::size_t>(i)] -= c * occ_s[j][static_cast<std::size_t>(i)]; }
                }
            };
            const int m_steps = std::min(120, std::max(10, ndof - static_cast<int>(occupied.size()) - 2));
            std::vector<std::vector<std::complex<double>>> Q;
            std::vector<std::vector<std::complex<double>>> SQ;
            Q.reserve(static_cast<std::size_t>(m_steps));
            SQ.reserve(static_cast<std::size_t>(m_steps));
            std::vector<std::complex<double>> q0(static_cast<std::size_t>(ndof));
            for (int i = 0; i < ndof; ++i) { q0[static_cast<std::size_t>(i)] = std::sin(0.317 * (i + 1)) + 0.5 * std::cos(0.731 * (i + 1)); }
            proj(q0);
            std::vector<std::complex<double>> sq0(static_cast<std::size_t>(ndof));
            apply_sternheimer_fe_overlap(system, q0, sq0);
            double nrm = std::sqrt(std::max(0.0, vec_dot(q0, sq0).real()));
            if (nrm > 1e-14) { for (int i = 0; i < ndof; ++i) { q0[i] /= nrm; sq0[i] /= nrm; } }
            Q.push_back(std::move(q0));
            SQ.push_back(std::move(sq0));

            std::vector<double> alpha(static_cast<std::size_t>(m_steps), 0.0);
            std::vector<double> beta(static_cast<std::size_t>(m_steps), 0.0);
            int actual = 0;
            for (int j = 0; j < m_steps; ++j)
            {
                std::vector<std::complex<double>> hq(static_cast<std::size_t>(ndof));
                hamiltonian.apply(k, Q[static_cast<std::size_t>(j)], hq);
                proj_adj(hq);
                alpha[static_cast<std::size_t>(j)] = vec_dot(Q[static_cast<std::size_t>(j)], hq).real();
                actual = j + 1;
                if (j + 1 == m_steps) { break; }
                std::vector<std::complex<double>> w;
                solve_sternheimer_fe_overlap_cg(system, hq, w, 1e-10, 400, nullptr);
                proj(w);
                // Full S-reorthogonalization (twice for stability)
                for (int pass = 0; pass < 2; ++pass)
                {
                    for (int p = 0; p <= j; ++p)
                    {
                        const std::complex<double> c = vec_dot(SQ[static_cast<std::size_t>(p)], w);
                        for (int i = 0; i < ndof; ++i) { w[static_cast<std::size_t>(i)] -= c * Q[static_cast<std::size_t>(p)][static_cast<std::size_t>(i)]; }
                    }
                    proj(w);
                }
                std::vector<std::complex<double>> sw(static_cast<std::size_t>(ndof));
                apply_sternheimer_fe_overlap(system, w, sw);
                const double b = std::sqrt(std::max(0.0, vec_dot(w, sw).real()));
                if (b < 1e-12) { break; }
                beta[static_cast<std::size_t>(j)] = b;
                for (int i = 0; i < ndof; ++i) { w[i] /= b; sw[i] /= b; }
                Q.push_back(std::move(w));
                SQ.push_back(std::move(sw));
            }
            // Symmetric Jacobi on tridiagonal T
            std::vector<std::vector<double>> T(static_cast<std::size_t>(actual), std::vector<double>(static_cast<std::size_t>(actual), 0.0));
            for (int i = 0; i < actual; ++i)
            {
                T[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)] = alpha[static_cast<std::size_t>(i)];
                if (i + 1 < actual)
                {
                    T[static_cast<std::size_t>(i)][static_cast<std::size_t>(i + 1)] = beta[static_cast<std::size_t>(i)];
                    T[static_cast<std::size_t>(i + 1)][static_cast<std::size_t>(i)] = beta[static_cast<std::size_t>(i)];
                }
            }
            for (int sw = 0; sw < 60; ++sw)
            {
                double off = 0.0;
                for (int p = 0; p < actual; ++p)
                    for (int q = p + 1; q < actual; ++q) off += T[p][q] * T[p][q];
                if (off < 1e-24) { break; }
                for (int p = 0; p < actual; ++p)
                {
                    for (int q = p + 1; q < actual; ++q)
                    {
                        const double apq = T[p][q];
                        if (std::abs(apq) < 1e-15) { continue; }
                        const double theta = 0.5 * std::atan2(2.0 * apq, T[q][q] - T[p][p]);
                        const double c = std::cos(theta), s = std::sin(theta);
                        const double app = c * c * T[p][p] - 2.0 * s * c * apq + s * s * T[q][q];
                        const double aqq = s * s * T[p][p] + 2.0 * s * c * apq + c * c * T[q][q];
                        T[p][p] = app; T[q][q] = aqq; T[p][q] = T[q][p] = 0.0;
                        for (int r = 0; r < actual; ++r)
                        {
                            if (r == p || r == q) { continue; }
                            const double arp = T[r][p], arq = T[r][q];
                            T[r][p] = T[p][r] = c * arp - s * arq;
                            T[r][q] = T[q][r] = s * arp + c * arq;
                        }
                    }
                }
            }
            std::vector<double> eigs(static_cast<std::size_t>(actual));
            for (int i = 0; i < actual; ++i) { eigs[static_cast<std::size_t>(i)] = T[i][i]; }
            std::sort(eigs.begin(), eigs.end());
            std::fprintf(stderr, "[FE_DIAG] %s (quad=%d, m=%d) lowest8:", tag, input.quadrature_points, actual);
            for (int i = 0; i < std::min(8, actual); ++i) { std::fprintf(stderr, " %.6f", eigs[static_cast<std::size_t>(i)]); }
            std::fprintf(stderr, " Ha (max=%.2f)\n", eigs.back());
        };
        if (!retained_energies.empty())
        {
            std::vector<double> sorted_re = retained_energies;
            std::sort(sorted_re.begin(), sorted_re.end());
            std::fprintf(stderr, "[FE_DIAG] ritz_virt[%zu] sorted lowest10:", sorted_re.size());
            for (std::size_t i = 0; i < std::min<std::size_t>(10, sorted_re.size()); ++i)
            {
                std::fprintf(stderr, " %.6f", sorted_re[i]);
            }
            std::fprintf(stderr, " ... max=%.6f Ha\n", sorted_re.back());
        }
        if (std::getenv("ABACUS_STERNHEIMER_FE_DIAG_CH") == nullptr)
        {
            run_lanczos_lowest("H_full", false);
            run_lanczos_lowest("P_occ_H_P_occ", true);
        }
        std::fflush(stderr);
    }
    if (const char* diag_ch_env = std::getenv("ABACUS_STERNHEIMER_FE_DIAG_CH"))
    {
        const int alpha = std::atoi(diag_ch_env);
        if (input.channel_begin <= 0 && alpha >= 0 && alpha < nchannel && !input.frequencies_ry.empty())
        {
            SternheimerFEGridFunction chan_grid;
            chan_grid.dims[0] = input.local_potential.dims[0];
            chan_grid.dims[1] = input.local_potential.dims[1];
            chan_grid.dims[2] = input.local_potential.dims[2];
            chan_grid.z_fastest = input.local_potential.z_fastest;
            for (int d = 0; d < 3; ++d)
                for (int e = 0; e < 3; ++e) { chan_grid.cell[d][e] = input.local_potential.cell[d][e]; }
            std::vector<double> chan_quad;
            if (use_streaming_channels)
            {
                chan_grid.values = *input.channel_values_provider(alpha);
                interpolate_sternheimer_fe_grid(chan_grid, quad_cache.points, chan_quad);
            }
            else
            {
                const SternheimerFEGridFunction cg = to_transfer_grid(input.channels[static_cast<std::size_t>(alpha)]);
                interpolate_sternheimer_fe_grid(cg, quad_cache.points, chan_quad);
            }
            const double omega_ha = kRyToHa * input.frequencies_ry[0];
            SternheimerFESolveOptions dopt;
            dopt.tolerance = input.solver_tolerance;
            dopt.max_iterations = input.solver_max_iterations;
            std::vector<std::complex<double>> product_quad(nquad_total);
            std::fprintf(stderr, "[FE_DIAG_CH] alpha=%d omega=%.6f Ha tol=%.1e\n", alpha, omega_ha, dopt.tolerance);
            for (std::size_t n = 0; n < occupied.size(); ++n)
            {
                const double eps_ha = kRyToHa * input.occupied_energies_ry[n];
                const double occ_w = n < input.occupations.size() ? input.occupations[n] : 2.0;
                for (std::size_t q = 0; q < nquad_total; ++q)
                    product_quad[q] = (-kRyToHa * chan_quad[q]) * occupied_quad[n][q];
                std::vector<std::complex<double>> src;
                project_sternheimer_fe_quadrature_values(quad_cache, product_quad, src);
                auto prep = prepare_sternheimer_fe_delta(hamiltonian, k, eps_ha, occupied, retained, retained_energies);
                auto sol = solve_sternheimer_fe_delta_prepared(hamiltonian, k, prep, omega_ha, src, dopt);
                // Reconstruct internal vs external diagonal contribution to M_{alpha,alpha}
                const double chi_ext = 2.0 * occ_w * vec_dot(src, sol.external).real();
                const double chi_tot = 2.0 * occ_w * vec_dot(src, sol.solution).real();
                const double chi_int = chi_tot - chi_ext;
                std::vector<std::complex<double>> h_ext(static_cast<std::size_t>(ndof)), s_ext(static_cast<std::size_t>(ndof));
                hamiltonian.apply(k, sol.external, h_ext);
                apply_sternheimer_fe_overlap(system, sol.external, s_ext);
                const double s_norm2 = vec_dot(sol.external, s_ext).real();
                const double ray_ext = s_norm2 > 1e-30 ? (vec_dot(sol.external, h_ext).real() / s_norm2) : 0.0;
                std::fprintf(stderr,
                    "[FE_DIAG_CH] n=%zu eps=%.6f conv=%d it=%4d res=%.2e | chi_tot=%+.6f (int=%+.6f ext=%+.6f) | <ext|H|ext>/<ext|S|ext>=%+.6f Ha (|ext|_S^2=%.3e)\n",
                    n, eps_ha, sol.converged ? 1 : 0, sol.iterations, sol.relative_residual,
                    chi_tot, chi_int, chi_ext, ray_ext, s_norm2);
            }
            std::fflush(stderr);
        }
        SternheimerFEMolecularResult diag_res;
        diag_res.ndof = ndof;
        diag_res.nchannels = nchannel;
        diag_res.chi0.assign(
            input.frequencies_ry.size(),
            std::vector<std::vector<std::complex<double>>>(
                static_cast<std::size_t>(nchannel),
                std::vector<std::complex<double>>(static_cast<std::size_t>(nchannel), 0.0)));
        diag_res.all_converged = true;
        return diag_res;
    }
    if (std::getenv("ABACUS_STERNHEIMER_FE_DIAG_ONLY") != nullptr)
    {
        SternheimerFEMolecularResult diag_res;
        diag_res.ndof = ndof;
        diag_res.nchannels = nchannel;
        diag_res.chi0.assign(
            input.frequencies_ry.size(),
            std::vector<std::vector<std::complex<double>>>(
                static_cast<std::size_t>(nchannel),
                std::vector<std::complex<double>>(static_cast<std::size_t>(nchannel), 0.0)));
        diag_res.all_converged = true;
        return diag_res;
    }

    // Streaming channel projection: interpolate each channel potential ONCE onto
    // FE quadrature points, then multiply by cached occupied_quad[n] and project.
    std::vector<std::vector<std::vector<std::complex<double>>>> sources(
        occupied.size(), std::vector<std::vector<std::complex<double>>>(static_cast<std::size_t>(nchannel)));
    {
        SternheimerFEGridFunction chan_grid;
        chan_grid.dims[0] = input.local_potential.dims[0];
        chan_grid.dims[1] = input.local_potential.dims[1];
        chan_grid.dims[2] = input.local_potential.dims[2];
        chan_grid.z_fastest = input.local_potential.z_fastest;
        for (int d = 0; d < 3; ++d)
        {
            for (int e = 0; e < 3; ++e) { chan_grid.cell[d][e] = input.local_potential.cell[d][e]; }
        }
        std::vector<double> chan_quad;
        std::vector<std::complex<double>> product_quad(nquad_total);
        for (int alpha = 0; alpha < nchannel; ++alpha)
        {
            if (use_streaming_channels)
            {
                const std::vector<double>* ptr = input.channel_values_provider(alpha);
                if (ptr == nullptr)
                {
                    throw std::invalid_argument("FE molecular driver: channel_values_provider returned null.");
                }
                chan_grid.values = *ptr;
                interpolate_sternheimer_fe_grid(chan_grid, quad_cache.points, chan_quad);
            }
            else
            {
                const SternheimerFEGridFunction cg = to_transfer_grid(input.channels[static_cast<std::size_t>(alpha)]);
                interpolate_sternheimer_fe_grid(cg, quad_cache.points, chan_quad);
            }
            for (std::size_t n = 0; n < occupied.size(); ++n)
            {
                const auto& psi_q = occupied_quad[n];
                for (std::size_t q = 0; q < nquad_total; ++q)
                {
                    product_quad[q] = (-kRyToHa * chan_quad[q]) * psi_q[q];
                }
                project_sternheimer_fe_quadrature_values(quad_cache, product_quad,
                                                         sources[n][static_cast<std::size_t>(alpha)]);
            }
        }
    }

    SternheimerFEChi0Input chi0_input;
    chi0_input.occupied = occupied;
    chi0_input.occupied_energies.clear();
    for (double energy_ry: input.occupied_energies_ry) { chi0_input.occupied_energies.push_back(kRyToHa * energy_ry); }
    chi0_input.occupations = input.occupations;
    chi0_input.retained = retained;
    chi0_input.retained_energies = retained_energies;
    chi0_input.channel_sources = std::move(sources);
    chi0_input.channel_begin = input.channel_begin;
    chi0_input.channel_end = input.channel_end;
    for (double omega_ry: input.frequencies_ry) { chi0_input.frequencies.push_back(kRyToHa * omega_ry); }

    // If isolated_ri analytic AO couplings are provided (in the input retained
    // basis, Hartree units), rotate them into the FE Ritz retained basis:
    //   v_{n, alpha, a} = -<a_a | V_alpha | psi_n> = -sum_j (a_a^dagger S u_j^raw) V_ao[n][alpha][j].
    if (!input.analytic_ao_couplings_ha.empty() && !retained.empty())
    {
        const std::size_t n_raw = retained_raw.size();
        const std::size_t n_ritz = retained.size();
        std::vector<std::vector<std::complex<double>>> s_raw(
            n_raw, std::vector<std::complex<double>>(static_cast<std::size_t>(ndof)));
        for (std::size_t j = 0; j < n_raw; ++j)
        {
            apply_sternheimer_fe_overlap(system, retained_raw[j], s_raw[j]);
        }
        // overlap_transform[a][j] = a_a^dagger S u_j^raw
        std::vector<std::vector<std::complex<double>>> overlap_transform(
            n_ritz, std::vector<std::complex<double>>(n_raw, std::complex<double>(0.0, 0.0)));
        for (std::size_t a = 0; a < n_ritz; ++a)
        {
            for (std::size_t j = 0; j < n_raw; ++j)
            {
                overlap_transform[a][j] = vec_dot(retained[a], s_raw[j]);
            }
        }
        chi0_input.channel_v_override.assign(
            occupied.size(),
            std::vector<std::vector<std::complex<double>>>(
                static_cast<std::size_t>(nchannel),
                std::vector<std::complex<double>>(n_ritz, std::complex<double>(0.0, 0.0))));
        for (std::size_t n = 0; n < occupied.size(); ++n)
        {
            for (int alpha = 0; alpha < nchannel; ++alpha)
            {
                const auto& v_raw = input.analytic_ao_couplings_ha[n][static_cast<std::size_t>(alpha)];
                auto& v_out = chi0_input.channel_v_override[n][static_cast<std::size_t>(alpha)];
                for (std::size_t a = 0; a < n_ritz; ++a)
                {
                    std::complex<double> sum(0.0, 0.0);
                    for (std::size_t j = 0; j < n_raw; ++j)
                    {
                        sum += overlap_transform[a][j] * v_raw[j];
                    }
                    // v_a = a_a^dagger b = -<a_a | V_alpha | psi_n>
                    v_out[a] = -sum;
                }
            }
        }
    }

    SternheimerFESolveOptions options;
    options.tolerance = input.solver_tolerance;
    options.max_iterations = input.solver_max_iterations;
    const SternheimerFEChi0Result chi0 = assemble_sternheimer_fe_chi0(hamiltonian, k, chi0_input, options);

    SternheimerFEMolecularResult result;
    result.ndof = ndof;
    result.nchannels = nchannel;
    result.chi0 = std::move(chi0.chi0);
    result.max_iterations = chi0.max_iterations;
    result.max_relative_residual = chi0.max_relative_residual;
    result.all_converged = chi0.all_converged;
    return result;
}

namespace
{

// Smooth periodic equidistribution partition on [0, 1] refined around atom
// fractional positions along one crystal axis.  Monitor density:
//   rho(s) = 1 + strength * sum_I exp(-d_per(s, s_I)^2 / (2 * sigma^2)).
// Guaranteed strictly increasing with f[0] = 0, f[n] = 1, smooth across the
// periodic wrap s=0 ~ s=1.
std::vector<double> atom_aware_periodic_fractions(int n,
                                                  const std::vector<double>& atom_fracs,
                                                  double strength,
                                                  double sigma)
{
    std::vector<double> fractions(static_cast<std::size_t>(n) + 1);
    for (int i = 0; i <= n; ++i) { fractions[static_cast<std::size_t>(i)] = static_cast<double>(i) / n; }
    if (n < 2 || strength <= 0.0 || sigma <= 0.0 || atom_fracs.empty()) { return fractions; }

    constexpr int M = 4096;
    const double ds = 1.0 / static_cast<double>(M);
    const double inv_2sig2 = 0.5 / (sigma * sigma);
    std::vector<double> cdf(static_cast<std::size_t>(M) + 1, 0.0);
    for (int j = 0; j < M; ++j)
    {
        const double s = (static_cast<double>(j) + 0.5) * ds;
        double rho = 1.0;
        for (double sa: atom_fracs)
        {
            double diff = s - sa;
            diff -= std::round(diff);
            rho += strength * std::exp(-(diff * diff) * inv_2sig2);
        }
        cdf[static_cast<std::size_t>(j) + 1] = cdf[static_cast<std::size_t>(j)] + rho * ds;
    }
    const double total = cdf[static_cast<std::size_t>(M)];
    fractions[0] = 0.0;
    for (int i = 1; i < n; ++i)
    {
        const double target = total * static_cast<double>(i) / static_cast<double>(n);
        auto it = std::lower_bound(cdf.begin(), cdf.end(), target);
        int idx = static_cast<int>(it - cdf.begin());
        if (idx <= 0) { fractions[static_cast<std::size_t>(i)] = 0.0; continue; }
        if (idx >= M) { fractions[static_cast<std::size_t>(i)] = 1.0; continue; }
        const double c0 = cdf[static_cast<std::size_t>(idx - 1)];
        const double c1 = cdf[static_cast<std::size_t>(idx)];
        const double t = (c1 > c0) ? (target - c0) / (c1 - c0) : 0.0;
        fractions[static_cast<std::size_t>(i)] = (static_cast<double>(idx - 1) + t) * ds;
    }
    fractions[static_cast<std::size_t>(n)] = 1.0;
    return fractions;
}

// Geometric slab-centered partition along z (a3) centered at s_center in (0, 1).
std::vector<double> slab_centered_z_fractions(int nz, double s_center, double half_width)
{
    if (nz < 3 || half_width <= 0.0 || half_width >= 0.49)
    {
        std::vector<double> f(static_cast<std::size_t>(nz) + 1);
        for (int i = 0; i <= nz; ++i) { f[static_cast<std::size_t>(i)] = static_cast<double>(i) / nz; }
        return f;
    }
    // If centered at 0.5, use exact symmetric mesh_fractions directly.
    if (std::abs(s_center - 0.5) < 1e-4)
    {
        return mesh_fractions(nz, half_width);
    }
    // Otherwise shift symmetric mesh_fractions around s_center modulo 1, clamped cleanly.
    const double clamped_hw = std::min({half_width, s_center - 1e-3, 1.0 - s_center - 1e-3});
    if (clamped_hw <= 0.02)
    {
        return atom_aware_periodic_fractions(nz, {s_center}, 4.0, half_width);
    }
    // Build asymmetric geometric left/right around [s_center - clamped_hw, s_center + clamped_hw].
    int n_side = (nz >= 7) ? 2 : 1;
    if (const char* nside_env = std::getenv("ABACUS_STERNHEIMER_FE_NSIDE"))
    {
        const int parsed = std::atoi(nside_env);
        if (parsed >= 1 && nz - 2 * parsed >= 1) { n_side = parsed; }
    }
    const int n_core = nz - 2 * n_side;
    const double left = s_center - clamped_hw;
    const double right = s_center + clamped_hw;
    const double h_core = (right - left) / static_cast<double>(n_core);
    auto solve_side = [&](double span) {
        std::vector<double> w(static_cast<std::size_t>(n_side), span / static_cast<double>(n_side));
        if (n_side > 1 && span > static_cast<double>(n_side) * h_core)
        {
            double lo = 1.0, hi = 20.0;
            for (int it = 0; it < 50; ++it)
            {
                const double mid = 0.5 * (lo + hi);
                double sum = 0.0, rk = mid;
                for (int k = 0; k < n_side; ++k) { sum += h_core * rk; rk *= mid; }
                if (sum < span) { lo = mid; } else { hi = mid; }
            }
            const double r = 0.5 * (lo + hi);
            double rk = r, sum = 0.0;
            for (int k = 0; k < n_side; ++k) { w[static_cast<std::size_t>(k)] = h_core * rk; sum += w[static_cast<std::size_t>(k)]; rk *= r; }
            const double sc = span / sum;
            for (double& v: w) { v *= sc; }
        }
        return w;
    };
    const std::vector<double> w_left = solve_side(left);
    const std::vector<double> w_right = solve_side(1.0 - right);
    std::vector<double> fractions(static_cast<std::size_t>(nz) + 1, 0.0);
    for (int k = 0; k < n_side; ++k)
    {
        fractions[static_cast<std::size_t>(k + 1)]
            = fractions[static_cast<std::size_t>(k)] + w_left[static_cast<std::size_t>(n_side - 1 - k)];
    }
    for (int i = 1; i <= n_core; ++i)
    {
        fractions[static_cast<std::size_t>(n_side + i)] = left + h_core * static_cast<double>(i);
    }
    for (int k = 0; k < n_side; ++k)
    {
        fractions[static_cast<std::size_t>(n_side + n_core + k + 1)]
            = fractions[static_cast<std::size_t>(n_side + n_core + k)] + w_right[static_cast<std::size_t>(k)];
    }
    fractions[static_cast<std::size_t>(nz)] = 1.0;
    return fractions;
}

// Compute reciprocal dual matrix B (rows b_0, b_1, b_2 with a_i . b_j = delta_{ij})
// from column-major cell matrix cell[comp][dir] = a_{dir, comp}.
void compute_dual_rows(const double cell[3][3], double dual[3][3])
{
    const double det = cell[0][0] * (cell[1][1] * cell[2][2] - cell[1][2] * cell[2][1])
                       - cell[0][1] * (cell[1][0] * cell[2][2] - cell[1][2] * cell[2][0])
                       + cell[0][2] * (cell[1][0] * cell[2][1] - cell[1][1] * cell[2][0]);
    if (std::abs(det) < 1e-12) { throw std::invalid_argument("FE periodic driver: singular cell."); }
    const double inv_det = 1.0 / det;
    // dual = cell^{-1}: dual[dir][comp] = b_{dir, comp}
    dual[0][0] = (cell[1][1] * cell[2][2] - cell[1][2] * cell[2][1]) * inv_det;
    dual[0][1] = (cell[0][2] * cell[2][1] - cell[0][1] * cell[2][2]) * inv_det;
    dual[0][2] = (cell[0][1] * cell[1][2] - cell[0][2] * cell[1][1]) * inv_det;
    dual[1][0] = (cell[1][2] * cell[2][0] - cell[1][0] * cell[2][2]) * inv_det;
    dual[1][1] = (cell[0][0] * cell[2][2] - cell[0][2] * cell[2][0]) * inv_det;
    dual[1][2] = (cell[0][2] * cell[1][0] - cell[0][0] * cell[1][2]) * inv_det;
    dual[2][0] = (cell[1][0] * cell[2][1] - cell[1][1] * cell[2][0]) * inv_det;
    dual[2][1] = (cell[0][1] * cell[2][0] - cell[0][0] * cell[2][1]) * inv_det;
    dual[2][2] = (cell[0][0] * cell[1][1] - cell[0][1] * cell[1][0]) * inv_det;
}

// Strip Bloch phase exp(-i 2*pi * k_red . s) from a full-Bloch field stored in
// z_fastest order on dims[0] x dims[1] x dims[2], splitting into real/imag
// cell-periodic SternheimerFEGridFunction buffers for smooth periodic interpolation.
void strip_bloch_phase_to_cell_periodic(const std::vector<std::complex<double>>& bloch_field,
                                        const int dims[3],
                                        const double cell[3][3],
                                        const std::array<double, 3>& k_reduced,
                                        SternheimerFEGridFunction& out_re,
                                        SternheimerFEGridFunction& out_im)
{
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const int nx = dims[0], ny = dims[1], nz = dims[2];
    const std::size_t nxyz = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) * static_cast<std::size_t>(nz);
    if (bloch_field.size() != nxyz)
    {
        throw std::invalid_argument("FE periodic driver: Bloch field size mismatch.");
    }
    out_re.dims[0] = out_im.dims[0] = nx;
    out_re.dims[1] = out_im.dims[1] = ny;
    out_re.dims[2] = out_im.dims[2] = nz;
    out_re.z_fastest = out_im.z_fastest = true;
    for (int d = 0; d < 3; ++d)
    {
        for (int e = 0; e < 3; ++e) { out_re.cell[d][e] = out_im.cell[d][e] = cell[d][e]; }
    }
    out_re.values.resize(nxyz);
    out_im.values.resize(nxyz);

    const bool has_k = (std::abs(k_reduced[0]) > 1e-14 || std::abs(k_reduced[1]) > 1e-14 || std::abs(k_reduced[2]) > 1e-14);
    if (!has_k)
    {
        for (std::size_t idx = 0; idx < nxyz; ++idx)
        {
            out_re.values[idx] = bloch_field[idx].real();
            out_im.values[idx] = bloch_field[idx].imag();
        }
        return;
    }

    // Precompute 1D phase factors exp(-i 2*pi * k_d * i_d / n_d).
    std::vector<std::complex<double>> px(static_cast<std::size_t>(nx));
    std::vector<std::complex<double>> py(static_cast<std::size_t>(ny));
    std::vector<std::complex<double>> pz(static_cast<std::size_t>(nz));
    for (int i = 0; i < nx; ++i)
    {
        const double arg = -kTwoPi * k_reduced[0] * (static_cast<double>(i) / static_cast<double>(nx));
        px[static_cast<std::size_t>(i)] = std::complex<double>(std::cos(arg), std::sin(arg));
    }
    for (int j = 0; j < ny; ++j)
    {
        const double arg = -kTwoPi * k_reduced[1] * (static_cast<double>(j) / static_cast<double>(ny));
        py[static_cast<std::size_t>(j)] = std::complex<double>(std::cos(arg), std::sin(arg));
    }
    for (int k = 0; k < nz; ++k)
    {
        const double arg = -kTwoPi * k_reduced[2] * (static_cast<double>(k) / static_cast<double>(nz));
        pz[static_cast<std::size_t>(k)] = std::complex<double>(std::cos(arg), std::sin(arg));
    }

    for (int ix = 0; ix < nx; ++ix)
    {
        for (int iy = 0; iy < ny; ++iy)
        {
            const std::complex<double> pxy = px[static_cast<std::size_t>(ix)] * py[static_cast<std::size_t>(iy)];
            const std::size_t base = static_cast<std::size_t>(nz)
                                     * (static_cast<std::size_t>(iy) + static_cast<std::size_t>(ny) * static_cast<std::size_t>(ix));
            for (int iz = 0; iz < nz; ++iz)
            {
                const std::complex<double> val = bloch_field[base + static_cast<std::size_t>(iz)] * pxy * pz[static_cast<std::size_t>(iz)];
                out_re.values[base + static_cast<std::size_t>(iz)] = val.real();
                out_im.values[base + static_cast<std::size_t>(iz)] = val.imag();
            }
        }
    }
}

} // namespace

SternheimerFEMolecularResult run_sternheimer_fe_periodic(const SternheimerFEPeriodicInput& input)
{
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    if (input.num_channels <= 0 || input.kq_pairs.empty() || input.frequencies_ha.empty())
    {
        throw std::invalid_argument("FE periodic driver requires channels, kq_pairs, and frequencies.");
    }
    if (!input.channel_potentials_ha_provider)
    {
        throw std::invalid_argument("FE periodic driver requires channel_potentials_ha_provider.");
    }

    SternheimerFEMeshSpec spec;
    for (int d = 0; d < 3; ++d)
    {
        spec.a1[d] = input.local_potential.cell[d][0];
        spec.a2[d] = input.local_potential.cell[d][1];
        spec.a3[d] = input.local_potential.cell[d][2];
    }
    double dual[3][3];
    compute_dual_rows(input.local_potential.cell, dual);

    spec.n1 = input.n1;
    spec.n2 = input.n2;
    spec.nz = input.nz;
    spec.order = input.order;
    spec.periodic_x = true;
    spec.periodic_y = true;
    spec.periodic_z = true;

    // Collect atom fractional coordinates along each axis for 3D non-uniform grading.
    std::vector<double> ax, ay, az;
    for (const auto& f: input.atom_fractional_coords)
    {
        ax.push_back(f[0] - std::floor(f[0]));
        ay.push_back(f[1] - std::floor(f[1]));
        az.push_back(f[2] - std::floor(f[2]));
    }
    if (input.grade_xy_strength > 0.0 && !ax.empty())
    {
        spec.x_fractions = atom_aware_periodic_fractions(spec.n1, ax, input.grade_xy_strength, input.grade_xy_sigma);
        spec.y_fractions = atom_aware_periodic_fractions(spec.n2, ay, input.grade_xy_strength, input.grade_xy_sigma);
    }
    if (input.graded_z_half_width > 0.0)
    {
        double z_center = 0.5;
        if (input.graded_z_center > 0.0 && input.graded_z_center < 1.0)
        {
            z_center = input.graded_z_center;
        }
        else if (!az.empty())
        {
            double z_sum = 0.0;
            for (double zf: az) { z_sum += zf; }
            z_center = z_sum / static_cast<double>(az.size());
        }
        spec.z_fractions = slab_centered_z_fractions(spec.nz, z_center, input.graded_z_half_width);
    }
    else if (input.grade_z_strength > 0.0 && !az.empty())
    {
        spec.z_fractions = atom_aware_periodic_fractions(spec.nz, az, input.grade_z_strength, input.grade_z_sigma);
    }

    SternheimerFEMesh mesh(spec);
    const int ndof = mesh.ndof();
    const SternheimerFESystem system = assemble_sternheimer_fe_system(mesh, input.quadrature_points);
    const SternheimerFEQuadratureCache quad_cache
        = build_sternheimer_fe_quadrature_cache(mesh, input.quadrature_points);
    const std::size_t nquad_total = quad_cache.points.size();

    if (std::getenv("ABACUS_STERNHEIMER_FE_DIAG") != nullptr)
    {
        std::fprintf(stderr, "[FE_PERIODIC] mesh=%dx%dx%d order=%d ndof=%d nquad=%zu nch=%d nkpairs=%zu nfreq=%zu\n",
                     spec.n1, spec.n2, spec.nz, spec.order, ndof, nquad_total,
                     input.num_channels, input.kq_pairs.size(), input.frequencies_ha.size());
        if (!spec.x_fractions.empty())
        {
            std::fprintf(stderr, "[FE_PERIODIC] x_frac:");
            for (double v: spec.x_fractions) { std::fprintf(stderr, " %.4f", v); }
            std::fprintf(stderr, "\n");
        }
        if (!spec.y_fractions.empty())
        {
            std::fprintf(stderr, "[FE_PERIODIC] y_frac:");
            for (double v: spec.y_fractions) { std::fprintf(stderr, " %.4f", v); }
            std::fprintf(stderr, "\n");
        }
        if (!spec.z_fractions.empty())
        {
            std::fprintf(stderr, "[FE_PERIODIC] z_frac:");
            for (double v: spec.z_fractions) { std::fprintf(stderr, " %.4f", v); }
            std::fprintf(stderr, "\n");
        }
        std::fflush(stderr);
    }

    const SternheimerFEGridFunction local_ha = to_transfer_grid(halved(input.local_potential));
    SternheimerFEHamiltonian hamiltonian(mesh, system, &local_ha,
                                         input.atoms.empty() ? nullptr : &input.atoms,
                                         input.quadrature_points);

    const int nchannel = input.num_channels;
    std::vector<std::vector<std::complex<double>>> vtilde_quad(
        static_cast<std::size_t>(nchannel),
        std::vector<std::complex<double>>(nquad_total, std::complex<double>(0.0, 0.0)));
    {
        std::vector<const std::vector<std::complex<double>>*> chan_ptrs(static_cast<std::size_t>(nchannel), nullptr);
        for (int alpha = 0; alpha < nchannel; ++alpha)
        {
            chan_ptrs[static_cast<std::size_t>(alpha)] = input.channel_potentials_ha_provider(alpha);
            if (chan_ptrs[static_cast<std::size_t>(alpha)] == nullptr)
            {
                throw std::invalid_argument("FE periodic driver: channel provider returned null.");
            }
        }
#pragma omp parallel
        {
            SternheimerFEGridFunction v_re, v_im;
            std::vector<double> re_q, im_q;
#pragma omp for schedule(static)
            for (int alpha = 0; alpha < nchannel; ++alpha)
            {
                strip_bloch_phase_to_cell_periodic(*chan_ptrs[static_cast<std::size_t>(alpha)],
                                                   input.local_potential.dims, input.local_potential.cell,
                                                   input.qpoint_reduced, v_re, v_im);
                interpolate_sternheimer_fe_grid(v_re, quad_cache.points, re_q);
                interpolate_sternheimer_fe_grid(v_im, quad_cache.points, im_q);
                auto& dst = vtilde_quad[static_cast<std::size_t>(alpha)];
                for (std::size_t q = 0; q < nquad_total; ++q) { dst[q] = std::complex<double>(re_q[q], im_q[q]); }
            }
        }
    }

    const std::size_t nfreq = input.frequencies_ha.size();
    SternheimerFEMolecularResult total_result;
    total_result.ndof = ndof;
    total_result.nchannels = nchannel;
    total_result.chi0.assign(
        nfreq,
        std::vector<std::vector<std::complex<double>>>(
            static_cast<std::size_t>(nchannel),
            std::vector<std::complex<double>>(static_cast<std::size_t>(nchannel), std::complex<double>(0.0, 0.0))));
    total_result.all_converged = true;

    SternheimerFESolveOptions solve_options;
    solve_options.tolerance = input.solver_tolerance;
    solve_options.max_iterations = input.solver_max_iterations;

    auto reduced_to_cart = [&](const std::array<double, 3>& k_red, double k_cart[3]) {
        for (int c = 0; c < 3; ++c)
        {
            k_cart[c] = kTwoPi * (k_red[0] * dual[0][c] + k_red[1] * dual[1][c] + k_red[2] * dual[2][c]);
        }
    };

    const bool is_gamma_q = (std::abs(input.qpoint_reduced[0]) < 1e-9
                             && std::abs(input.qpoint_reduced[1]) < 1e-9
                             && std::abs(input.qpoint_reduced[2]) < 1e-9);
    const char* trs_env = std::getenv("ABACUS_STERNHEIMER_FE_TRS_GAMMA");
    const bool use_trs_gamma = input.allow_trs_pair_reduction && is_gamma_q && (trs_env == nullptr || std::strcmp(trs_env, "0") != 0);
    auto wrap_k = [](double v) {
        double w = v - std::floor(v + 1e-9);
        if (w >= 1.0 - 1e-9 || w < 1e-9) { w = 0.0; }
        return w;
    };
    bool custom_pair_weights = false;
    std::vector<int> pair_trs_mult(input.kq_pairs.size(), 1);
    if (use_trs_gamma)
    {
        std::vector<bool> visited(input.kq_pairs.size(), false);
        for (std::size_t i = 0; i < input.kq_pairs.size(); ++i)
        {
            if (visited[i]) { pair_trs_mult[i] = 0; continue; }
            visited[i] = true;
            const auto& ki = input.kq_pairs[i].source_k_reduced;
            const double mk0 = wrap_k(-ki[0]);
            const double mk1 = wrap_k(-ki[1]);
            const double mk2 = wrap_k(-ki[2]);
            for (std::size_t j = i + 1; j < input.kq_pairs.size(); ++j)
            {
                if (visited[j]) { continue; }
                const auto& kj = input.kq_pairs[j].source_k_reduced;
                if (std::abs(wrap_k(kj[0]) - mk0) < 1e-6
                    && std::abs(wrap_k(kj[1]) - mk1) < 1e-6
                    && std::abs(wrap_k(kj[2]) - mk2) < 1e-6)
                {
                    visited[j] = true;
                    pair_trs_mult[i] = 2;
                    pair_trs_mult[j] = 0;
                    break;
                }
            }
        }
    }

    if (const char* pw_file = std::getenv("ABACUS_STERNHEIMER_FE_PAIR_WEIGHTS_FILE"))
    {
        if (pw_file[0] != '\0')
        {
            std::ifstream pifs(pw_file);
            if (!pifs)
            {
                throw std::runtime_error(std::string("Failed to open ABACUS_STERNHEIMER_FE_PAIR_WEIGHTS_FILE: ") + pw_file);
            }
            std::vector<int> w_in;
            int wv = 0;
            while (pifs >> wv) { w_in.push_back(wv); }
            if (w_in.size() != input.kq_pairs.size())
            {
                throw std::runtime_error("ABACUS_STERNHEIMER_FE_PAIR_WEIGHTS_FILE size mismatch with kq_pairs.");
            }
            pair_trs_mult = std::move(w_in);
            custom_pair_weights = true;
            int n_active = 0;
            long long w_sum = 0;
            for (int w : pair_trs_mult) { if (w > 0) { ++n_active; w_sum += w; } }
            std::fprintf(stderr, "[FE-PERIODIC] Loaded custom pair weights (%s): active=%d/%zu sum_w=%lld\n",
                         pw_file, n_active, input.kq_pairs.size(), w_sum);
            std::fflush(stderr);
        }
    }

    int prof_max_pairs = static_cast<int>(input.kq_pairs.size());
    if (const char* pmp = std::getenv("ABACUS_STERNHEIMER_FE_PROFILE_MAX_PAIRS")) { const int v = std::atoi(pmp); if (v > 0 && v < prof_max_pairs) prof_max_pairs = v; }
    int pairs_done = 0;
    for (std::size_t pair_idx = 0; pair_idx < input.kq_pairs.size(); ++pair_idx)
    {
        if (pair_trs_mult[pair_idx] == 0) { continue; }
        if (pairs_done >= prof_max_pairs) { break; }
        ++pairs_done;
        const auto& pair = input.kq_pairs[pair_idx];
        const auto t_pair_start = std::chrono::steady_clock::now();
        double target_k_cart[3];
        reduced_to_cart(pair.target_k_reduced, target_k_cart);
        hamiltonian.rebuild_nonlocal_for_k(target_k_cart);

        std::vector<std::vector<std::complex<double>>> target_occ_fe(pair.target_occupied.size());
#pragma omp parallel
        {
            SternheimerFEGridFunction w_re, w_im;
            std::vector<double> re_q, im_q;
            std::vector<std::complex<double>> u_quad(nquad_total);
            std::vector<std::complex<double>> rhs;
#pragma omp for schedule(dynamic)
            for (std::size_t i = 0; i < pair.target_occupied.size(); ++i)
            {
                strip_bloch_phase_to_cell_periodic(pair.target_occupied[i], input.local_potential.dims,
                                                   input.local_potential.cell, pair.target_k_reduced, w_re, w_im);
                interpolate_sternheimer_fe_grid(w_re, quad_cache.points, re_q);
                interpolate_sternheimer_fe_grid(w_im, quad_cache.points, im_q);
                for (std::size_t q = 0; q < nquad_total; ++q) { u_quad[q] = std::complex<double>(re_q[q], im_q[q]); }
                project_sternheimer_fe_quadrature_values(quad_cache, u_quad, rhs);
                solve_sternheimer_fe_overlap_cg(system, rhs, target_occ_fe[i], 1e-12, 4000, nullptr);
            }
        }
        orthonormalize_sternheimer_fe_block(system, target_occ_fe);

        std::size_t n_target_ret = pair.target_retained.size();
        if (const char* mr_env = std::getenv("ABACUS_STERNHEIMER_FE_MAX_RETAINED"))
        {
            const int parsed = std::atoi(mr_env);
            if (parsed >= 0 && static_cast<std::size_t>(parsed) < n_target_ret)
            {
                n_target_ret = static_cast<std::size_t>(parsed);
            }
        }
        std::vector<std::vector<std::complex<double>>> target_ret_fe(n_target_ret);
#pragma omp parallel
        {
            SternheimerFEGridFunction w_re, w_im;
            std::vector<double> re_q, im_q;
            std::vector<std::complex<double>> u_quad(nquad_total);
            std::vector<std::complex<double>> rhs;
#pragma omp for schedule(dynamic)
            for (std::size_t i = 0; i < n_target_ret; ++i)
            {
                strip_bloch_phase_to_cell_periodic(pair.target_retained[i], input.local_potential.dims,
                                                   input.local_potential.cell, pair.target_k_reduced, w_re, w_im);
                interpolate_sternheimer_fe_grid(w_re, quad_cache.points, re_q);
                interpolate_sternheimer_fe_grid(w_im, quad_cache.points, im_q);
                for (std::size_t q = 0; q < nquad_total; ++q) { u_quad[q] = std::complex<double>(re_q[q], im_q[q]); }
                project_sternheimer_fe_quadrature_values(quad_cache, u_quad, rhs);
                solve_sternheimer_fe_overlap_cg(system, rhs, target_ret_fe[i], 1e-12, 4000, nullptr);
            }
        }
        std::vector<double> retained_energies_ha;
        if (!target_ret_fe.empty())
        {
            std::vector<std::vector<std::complex<double>>> combined = target_occ_fe;
            for (const auto& v: target_ret_fe) { combined.push_back(v); }
            orthonormalize_sternheimer_fe_block(system, combined);
            target_ret_fe.assign(combined.begin() + static_cast<std::ptrdiff_t>(target_occ_fe.size()), combined.end());
            ritz_rotate_sternheimer_fe_block(system, hamiltonian, target_k_cart, target_ret_fe, retained_energies_ha);
        }

        // Fold reciprocal vector G_fold = source_k + q - target_k (integer reduced coords).
        std::array<double, 3> g_fold_red = {
            pair.source_k_reduced[0] + input.qpoint_reduced[0] - pair.target_k_reduced[0],
            pair.source_k_reduced[1] + input.qpoint_reduced[1] - pair.target_k_reduced[1],
            pair.source_k_reduced[2] + input.qpoint_reduced[2] - pair.target_k_reduced[2]
        };
        double g_fold_cart[3];
        reduced_to_cart(g_fold_red, g_fold_cart);
        const bool has_g_fold = (std::abs(g_fold_cart[0]) > 1e-12 || std::abs(g_fold_cart[1]) > 1e-12 || std::abs(g_fold_cart[2]) > 1e-12);
        std::vector<std::complex<double>> g_fold_phase;
        if (has_g_fold)
        {
            g_fold_phase.resize(nquad_total);
            for (std::size_t q = 0; q < nquad_total; ++q)
            {
                const auto& r = quad_cache.points[q];
                const double arg = g_fold_cart[0] * r[0] + g_fold_cart[1] * r[1] + g_fold_cart[2] * r[2];
                g_fold_phase[q] = std::complex<double>(std::cos(arg), std::sin(arg));
            }
        }

        // Interpolate cell-periodic source occupied states onto FE quadrature points,
        // multiply by -exp(i G_fold . r) * V_tilde_alpha^q(r), and project to FE dual RHS.
        const std::size_t n_src_occ = pair.source_occupied.size();
        std::vector<std::vector<std::complex<double>>> src_u_quad(
            n_src_occ, std::vector<std::complex<double>>(nquad_total));
#pragma omp parallel
        {
            SternheimerFEGridFunction w_re, w_im;
            std::vector<double> re_q, im_q;
#pragma omp for schedule(static)
            for (std::size_t n = 0; n < n_src_occ; ++n)
            {
                strip_bloch_phase_to_cell_periodic(pair.source_occupied[n], input.local_potential.dims,
                                                   input.local_potential.cell, pair.source_k_reduced, w_re, w_im);
                interpolate_sternheimer_fe_grid(w_re, quad_cache.points, re_q);
                interpolate_sternheimer_fe_grid(w_im, quad_cache.points, im_q);
                for (std::size_t q = 0; q < nquad_total; ++q)
                {
                    const std::complex<double> uval(re_q[q], im_q[q]);
                    src_u_quad[n][q] = has_g_fold ? (g_fold_phase[q] * uval) : uval;
                }
            }
        }

        // Assemble chi0 for this (k, k+q) pair using on-demand per-band RHS projection
        // to avoid materializing sources[nocc][nchannel][ndof] (which can exceed 150-200 GB).
        if (n_src_occ == 0 || target_occ_fe.empty())
        {
            throw std::runtime_error("FE periodic driver requires nonempty source and target projector states.");
        }
        SternheimerFEChi0Input chi0_input;
        chi0_input.occupied = std::move(target_occ_fe);
        chi0_input.occupied_energies.reserve(n_src_occ);
        for (double e_ry: pair.source_energies_ry) { chi0_input.occupied_energies.push_back(kRyToHa * e_ry); }
        chi0_input.occupations = pair.source_occupations;
        chi0_input.retained = std::move(target_ret_fe);
        chi0_input.retained_energies = std::move(retained_energies_ha);
        chi0_input.num_channels_override = nchannel;
        chi0_input.channel_sources_band_provider = [&](int n, std::complex<double>* out_b_flat) {
            const auto& sq = src_u_quad[static_cast<std::size_t>(n)];
#pragma omp parallel
            {
                std::vector<std::complex<double>> prod_quad(nquad_total);
                std::vector<std::complex<double>> col_buf;
#pragma omp for schedule(static)
                for (int alpha = 0; alpha < nchannel; ++alpha)
                {
                    const auto& vq = vtilde_quad[static_cast<std::size_t>(alpha)];
                    for (std::size_t q = 0; q < nquad_total; ++q) { prod_quad[q] = -vq[q] * sq[q]; }
                    project_sternheimer_fe_quadrature_values(quad_cache, prod_quad, col_buf);
                    std::memcpy(out_b_flat + static_cast<std::size_t>(alpha) * static_cast<std::size_t>(ndof),
                                col_buf.data(),
                                static_cast<std::size_t>(ndof) * sizeof(std::complex<double>));
                }
            }
        };
        chi0_input.quad_weights_ptr = &quad_cache.weights;
        chi0_input.vtilde_quad_ptr = &vtilde_quad;
        chi0_input.src_u_quad_ptr = &src_u_quad;
        chi0_input.channel_begin = input.channel_begin;
        chi0_input.channel_end = input.channel_end;
        chi0_input.frequencies = input.frequencies_ha;

        const SternheimerFEChi0Result pair_res
            = assemble_sternheimer_fe_chi0(hamiltonian, target_k_cart, chi0_input, solve_options);

        total_result.all_converged = total_result.all_converged && pair_res.all_converged;
        total_result.max_iterations = std::max(total_result.max_iterations, pair_res.max_iterations);
        total_result.max_relative_residual = std::max(total_result.max_relative_residual, pair_res.max_relative_residual);

        const int trs_m = pair_trs_mult[pair_idx];
        for (std::size_t f = 0; f < nfreq; ++f)
        {
            for (int r = 0; r < nchannel; ++r)
            {
                for (int c = 0; c < nchannel; ++c)
                {
                    const auto val = pair_res.chi0[f][static_cast<std::size_t>(r)][static_cast<std::size_t>(c)];
                    total_result.chi0[f][static_cast<std::size_t>(r)][static_cast<std::size_t>(c)]
                        += custom_pair_weights ? (static_cast<double>(trs_m) * val)
                                               : ((trs_m == 2) ? (val + std::conj(val)) : val);
                }
            }
        }
        const double pair_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pair_start).count();
        std::fprintf(stderr, "[FE-PERIODIC] pair %zu/%zu mult=%d max_iter=%d max_res=%.2e elapsed_s=%.2f%c",
                     pair_idx + 1, input.kq_pairs.size(), trs_m, pair_res.max_iterations, pair_res.max_relative_residual, pair_s, 10);
        std::fflush(stderr);
    }

    return total_result;
}

} // namespace fe
} // namespace ModuleRI
