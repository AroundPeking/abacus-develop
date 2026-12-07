// FE chi0 assembly test: imaginary-frequency response matrix in the channel
// basis must be real, symmetric in (alpha, beta) and negative on the diagonal
// for repulsive channels, with a magnitude that decreases with frequency.

#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_assembly.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_chi0.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_delta.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_hamiltonian.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_mesh.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_transfer.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

using namespace ModuleRI::fe;

int main()
{
    const double L = 10.0;
    SternheimerFEMeshSpec spec;
    spec.a1[0] = L;
    spec.a2[1] = L;
    spec.a3[2] = L;
    spec.n1 = spec.n2 = spec.nz = 2;
    spec.order = 4;
    spec.periodic_x = spec.periodic_y = spec.periodic_z = false;

    SternheimerFEMesh mesh(spec);
    double cell[3][3];
    mesh.cell(cell);
    const int ndof = mesh.ndof();
    const SternheimerFESystem system = assemble_sternheimer_fe_system(mesh, 5);

    SternheimerFEGridFunction constant;
    constant.dims[0] = constant.dims[1] = constant.dims[2] = 8;
    for (int d = 0; d < 3; ++d) { for (int e = 0; e < 3; ++e) { constant.cell[d][e] = (d == e ? L : 0.0); } }
    constant.values.assign(8 * 8 * 8, 1.0);
    SternheimerFEHamiltonian hamiltonian(mesh, system, &constant, nullptr, 5);
    const double k[3] = {0.0, 0.0, 0.0};

    // Occupied state.
    std::vector<std::vector<std::complex<double>>> occupied(1);
    occupied[0].assign(static_cast<std::size_t>(ndof), std::complex<double>(1.0, 0.0));
    orthonormalize_sternheimer_fe_block(system, occupied);
    std::vector<std::complex<double>> hx;
    hamiltonian.apply(k, occupied[0], hx);
    std::complex<double> num(0.0, 0.0);
    for (int i = 0; i < ndof; ++i) { num += std::conj(occupied[0][static_cast<std::size_t>(i)]) * hx[static_cast<std::size_t>(i)]; }
    const double epsilon_occupied = num.real();

    // Retained Ritz block from a short Krylov chain.
    std::vector<std::vector<std::complex<double>>> block;
    {
        std::vector<std::complex<double>> current(static_cast<std::size_t>(ndof), std::complex<double>(1.0, 0.0));
        for (int a = 0; a < 3; ++a)
        {
            block.push_back(current);
            std::vector<std::complex<double>> next;
            hamiltonian.apply(k, current, next);
            current = std::move(next);
        }
    }
    std::vector<double> energies;
    ritz_rotate_sternheimer_fe_block(system, hamiltonian, k, block, energies);
    std::vector<std::vector<std::complex<double>>> retained;
    std::vector<double> retained_energies;
    for (std::size_t a = 1; a < block.size(); ++a)
    {
        retained.push_back(block[a]);
        retained_energies.push_back(energies[a]);
    }

    // Three Gaussian channels sampled on the DFT-style grid, then projected.
    const int n = 32;
    std::vector<SternheimerFEGridFunction> channels(3);
    const double centers[3][3] = {{L / 2, L / 2, L / 2}, {L / 2 + 2.0, L / 2, L / 2}, {L / 2, L / 2, L / 2 + 2.0}};
    for (int alpha = 0; alpha < 3; ++alpha)
    {
        SternheimerFEGridFunction& f = channels[static_cast<std::size_t>(alpha)];
        f.dims[0] = f.dims[1] = f.dims[2] = n;
        for (int d = 0; d < 3; ++d) { for (int e = 0; e < 3; ++e) { f.cell[d][e] = (d == e ? L : 0.0); } }
        f.values.resize(static_cast<std::size_t>(n) * n * n);
        for (int i2 = 0; i2 < n; ++i2)
        {
            for (int i1 = 0; i1 < n; ++i1)
            {
                for (int i0 = 0; i0 < n; ++i0)
                {
                    const double x = L * i0 / n - centers[alpha][0];
                    const double y = L * i1 / n - centers[alpha][1];
                    const double z = L * i2 / n - centers[alpha][2];
                    const double r2 = x * x + y * y + z * z;
                    const std::size_t index = static_cast<std::size_t>(i0)
                                              + static_cast<std::size_t>(n) * (static_cast<std::size_t>(i1)
                                                                               + static_cast<std::size_t>(n) * static_cast<std::size_t>(i2));
                    f.values[index] = std::exp(-0.5 * r2);
                }
            }
        }
    }

    // Channel sources b_{n alpha} = -Q V_alpha psi_n (Delta convention).
    std::vector<std::vector<std::vector<std::complex<double>>>> sources(1);
    sources[0].resize(3);
    for (int alpha = 0; alpha < 3; ++alpha)
    {
        std::vector<std::complex<double>> projected;
        project_sternheimer_fe_grid_function(mesh, channels[static_cast<std::size_t>(alpha)], nullptr, 5, projected);
        // b = -project(V psi) with psi = 1.
        for (auto& v: projected) { v = -v; }
        sources[0][static_cast<std::size_t>(alpha)] = std::move(projected);
    }

    SternheimerFEChi0Input input;
    input.occupied = occupied;
    input.occupied_energies = {epsilon_occupied};
    input.retained = retained;
    input.retained_energies = retained_energies;
    input.channel_sources = sources;
    input.frequencies = {0.1, 0.5, 1.0};

    SternheimerFESolveOptions options;
    options.tolerance = 1e-11;
    options.max_iterations = 4000;
    const SternheimerFEChi0Result result = assemble_sternheimer_fe_chi0(hamiltonian, k, input, options);

    int failures = 0;
    std::printf("ndof=%d channels=%d converged=%d max_it=%d max_res=%.2e\n", ndof, result.nchannels,
                result.all_converged ? 1 : 0, result.max_iterations, result.max_relative_residual);
    double previous_magnitude = 0.0;
    for (std::size_t f = 0; f < input.frequencies.size(); ++f)
    {
        double max_imag = 0.0, max_asym = 0.0, diag = 0.0, magnitude = 0.0;
        for (int a = 0; a < result.nchannels; ++a)
        {
            for (int b = 0; b < result.nchannels; ++b)
            {
                const std::complex<double> v = result.chi0[f][static_cast<std::size_t>(a)][static_cast<std::size_t>(b)];
                max_imag = std::max(max_imag, std::abs(v.imag()));
                max_asym = std::max(max_asym, std::abs(v - result.chi0[f][static_cast<std::size_t>(b)][static_cast<std::size_t>(a)]));
                magnitude += std::abs(v);
            }
            diag = std::min(diag, result.chi0[f][static_cast<std::size_t>(a)][static_cast<std::size_t>(a)].real());
        }
        std::printf("omega=%.2f chi0 diag:", input.frequencies[f]);
        for (int a = 0; a < result.nchannels; ++a)
        {
            std::printf(" % .6e", result.chi0[f][static_cast<std::size_t>(a)][static_cast<std::size_t>(a)].real());
        }
        std::printf("  max|Im|=%.2e asym=%.2e  |chi0|_1=%.3e\n", max_imag, max_asym, magnitude);
        bool ok = max_imag < 1e-10 && max_asym < 1e-10 && diag < 0.0;
        if (f > 0) { ok = ok && (magnitude < previous_magnitude); }
        previous_magnitude = magnitude;
        if (!ok) { ++failures; }
    }

    // Multi-occupied regression test (nocc = 2):
    // When solving for occupied state n = 1 (eps1 > eps0), the projector must
    // remove ALL occupied states (including deeper state n = 0). Otherwise a
    // source overlapping occ[0] sees a negative energy denominator
    // (eps0 - eps1 < 0) and produces a spurious positive response in chi0.
    {
        std::vector<std::vector<std::complex<double>>> ritz_basis;
        {
            std::vector<std::complex<double>> v0(static_cast<std::size_t>(ndof), std::complex<double>(1.0, 0.0));
            std::vector<std::complex<double>> v1(static_cast<std::size_t>(ndof), std::complex<double>(0.0, 0.0));
            std::vector<std::complex<double>> v2(static_cast<std::size_t>(ndof), std::complex<double>(0.0, 0.0));
            const double pi = std::acos(-1.0);
            for (int i = 0; i < ndof; ++i)
            {
                double pos[3] = {0.0, 0.0, 0.0};
                mesh.dof_position(i, pos);
                v1[static_cast<std::size_t>(i)] = std::complex<double>(std::cos(pi * pos[0] / L), 0.0);
                v2[static_cast<std::size_t>(i)] = std::complex<double>(std::cos(pi * pos[1] / L), 0.0);
            }
            ritz_basis.push_back(std::move(v0));
            ritz_basis.push_back(std::move(v1));
            ritz_basis.push_back(std::move(v2));
        }
        std::vector<double> ritz_e;
        ritz_rotate_sternheimer_fe_block(system, hamiltonian, k, ritz_basis, ritz_e);
        std::vector<std::size_t> order(ritz_basis.size());
        for (std::size_t i = 0; i < order.size(); ++i) { order[i] = i; }
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return ritz_e[a] < ritz_e[b]; });

        std::vector<std::vector<std::complex<double>>> multi_occ = {ritz_basis[order[0]], ritz_basis[order[1]]};
        std::vector<double> multi_occ_e = {ritz_e[order[0]], ritz_e[order[1]]};
        std::vector<std::vector<std::complex<double>>> multi_ret = {ritz_basis[order[2]]};
        std::vector<double> multi_ret_e = {ritz_e[order[2]]};

        std::vector<std::complex<double>> s_occ0(static_cast<std::size_t>(ndof), std::complex<double>(0.0, 0.0));
        apply_sternheimer_fe_overlap(system, multi_occ[0], s_occ0);
        std::vector<std::complex<double>> mixed = sources[0][0];
        for (int i = 0; i < ndof; ++i) { mixed[static_cast<std::size_t>(i)] += s_occ0[static_cast<std::size_t>(i)]; }

        SternheimerFEChi0Input multi_in;
        multi_in.occupied = multi_occ;
        multi_in.occupied_energies = multi_occ_e;
        multi_in.retained = multi_ret;
        multi_in.retained_energies = multi_ret_e;
        multi_in.frequencies = {0.1};
        multi_in.channel_sources = {
            {std::vector<std::complex<double>>(static_cast<std::size_t>(ndof), std::complex<double>(0.0, 0.0)),
             sources[0][0]},
            {s_occ0, mixed},
        };

        const SternheimerFEChi0Result multi_res = assemble_sternheimer_fe_chi0(hamiltonian, k, multi_in, options);
        const double c00 = multi_res.chi0[0][0][0].real();
        const double c11 = multi_res.chi0[0][1][1].real();
        const double c01 = std::abs(multi_res.chi0[0][0][1]);
        std::printf("multi_occ(nocc=2, eps0=%.4f, eps1=%.4f): converged=%d chi0[0,0]=%.2e chi0[1,1]=%.6e |chi0[0,1]|=%.2e\n",
                    multi_occ_e[0], multi_occ_e[1], multi_res.all_converged ? 1 : 0, c00, c11, c01);
        if (!multi_res.all_converged || std::abs(c00) > 1e-10 || c01 > 1e-10 || c11 >= 0.0)
        {
            ++failures;
        }
    }

    std::printf("\nFE_CHI0_GATE_%s (%d failure(s))\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
