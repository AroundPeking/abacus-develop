// M1b validation: transfer operators and the FE Hamiltonian with local and
// nonlocal potentials.
//
// Gates:
//   1. periodic-grid interpolation of a smooth analytic function,
//   2. a constant local potential reproduces the overlap matrix exactly,
//   3. Hermiticity of the total FE operator for random complex vectors,
//   4. the l=0 projector partition-of-unity sum equals the analytic integral
//      of the Gaussian projector,
//   5. an l=1 projector centered in the cell has a vanishing constant-mode
//      projection by parity.

#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_assembly.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_hamiltonian.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_mesh.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_transfer.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <random>
#include <vector>

using ModuleRI::fe::SternheimerFEHamiltonian;
using ModuleRI::fe::SternheimerFEGridFunction;
using ModuleRI::fe::SternheimerFEMesh;
using ModuleRI::fe::SternheimerFEMeshSpec;
using ModuleRI::fe::SternheimerFENonlocalAtom;
using ModuleRI::fe::SternheimerFEProjectorSet;
using ModuleRI::fe::SternheimerFESystem;
using ModuleRI::fe::assemble_sternheimer_fe_system;
using ModuleRI::fe::interpolate_sternheimer_fe_grid;
using ModuleRI::fe::sternheimer_fe_dense;

namespace
{

int failures = 0;

void check(const char* name, double value, double tolerance, bool relative = false)
{
    const bool ok = relative ? (std::abs(value) < tolerance) : (std::abs(value) < tolerance);
    std::printf("  %-52s value=%.3e tol=%.1e %s\n", name, value, tolerance, ok ? "PASS" : "FAIL");
    if (!ok) { ++failures; }
}

} // namespace

int main()
{
    const double sq3 = std::sqrt(3.0) / 2.0;
    SternheimerFEMeshSpec spec;
    spec.a1[0] = 1.0;
    spec.a2[0] = 0.5;
    spec.a2[1] = sq3;
    spec.a3[2] = 1.0;
    spec.n1 = 2;
    spec.n2 = 2;
    spec.nz = 2;
    spec.order = 4;
    spec.periodic_z = false; // slab-like: open z

    SternheimerFEMesh mesh(spec);
    double cell[3][3];
    mesh.cell(cell);
    const int ndof = mesh.ndof();
    std::printf("mesh: ndof=%d elements=%d\n", ndof, mesh.num_elements());

    // ---------------------------------------------------------- 1. transfer
    {
        const int n = 32;
        SternheimerFEGridFunction function;
        function.dims[0] = n;
        function.dims[1] = n;
        function.dims[2] = n;
        for (int d = 0; d < 3; ++d)
        {
            for (int e = 0; e < 3; ++e) { function.cell[d][e] = cell[d][e]; }
        }
        function.values.resize(static_cast<std::size_t>(n) * n * n);
        for (int i2 = 0; i2 < n; ++i2)
        {
            for (int i1 = 0; i1 < n; ++i1)
            {
                for (int i0 = 0; i0 < n; ++i0)
                {
                    const double s0 = static_cast<double>(i0) / n;
                    const double s1 = static_cast<double>(i1) / n;
                    const std::size_t index = static_cast<std::size_t>(i0)
                                              + static_cast<std::size_t>(n)
                                                    * (static_cast<std::size_t>(i1)
                                                       + static_cast<std::size_t>(n) * static_cast<std::size_t>(i2));
                    function.values[index] = std::cos(2.0 * 3.14159265358979323846 * s0)
                                             + std::sin(2.0 * 3.14159265358979323846 * s1);
                }
            }
        }
        std::mt19937 generator(7);
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        std::vector<std::array<double, 3>> points(200);
        double worst = 0.0;
        for (std::size_t q = 0; q < points.size(); ++q)
        {
            const double s[3] = {uniform(generator), uniform(generator), uniform(generator)};
            for (int d = 0; d < 3; ++d) { points[q][d] = s[0] * cell[d][0] + s[1] * cell[d][1] + s[2] * cell[d][2]; }
        }
        std::vector<double> values;
        interpolate_sternheimer_fe_grid(function, points, values);
        for (std::size_t q = 0; q < points.size(); ++q)
        {
            // Recover the fractional coordinates by solving the cell system.
            const double r[3] = {points[q][0], points[q][1], points[q][2]};
            const double det = cell[0][0] * (cell[1][1] * cell[2][2] - cell[1][2] * cell[2][1])
                               - cell[0][1] * (cell[1][0] * cell[2][2] - cell[1][2] * cell[2][0])
                               + cell[0][2] * (cell[1][0] * cell[2][1] - cell[1][1] * cell[2][0]);
            const double s0 = (r[0] * (cell[1][1] * cell[2][2] - cell[1][2] * cell[2][1])
                               - cell[0][1] * (r[1] * cell[2][2] - cell[1][2] * r[2])
                               + cell[0][2] * (r[1] * cell[2][1] - cell[1][1] * r[2]))
                              / det;
            const double s1 = (cell[0][0] * (r[1] * cell[2][2] - cell[1][2] * r[2])
                               - r[0] * (cell[1][0] * cell[2][2] - cell[1][2] * cell[2][0])
                               + cell[0][2] * (cell[1][0] * r[2] - r[1] * cell[2][0]))
                              / det;
            const double exact = std::cos(2.0 * 3.14159265358979323846 * s0)
                                 + std::sin(2.0 * 3.14159265358979323846 * s1);
            worst = std::max(worst, std::abs(values[q] - exact));
        }
        std::printf("[1] interpolation of a smooth analytic function\n");
        check("max absolute error (32^3 grid, 4th order)", worst, 1e-4);
    }

    // ------------------------------------------------------- 2/3. operator
    const SternheimerFESystem system = assemble_sternheimer_fe_system(mesh, 5);

    SternheimerFEGridFunction constant;
    constant.dims[0] = 8;
    constant.dims[1] = 8;
    constant.dims[2] = 8;
    for (int d = 0; d < 3; ++d)
    {
        for (int e = 0; e < 3; ++e) { constant.cell[d][e] = cell[d][e]; }
    }
    constant.values.assign(8 * 8 * 8, 1.0);

    SternheimerFEHamiltonian h_const(mesh, system, &constant, nullptr, 5);
    {
        const std::vector<double> vs = sternheimer_fe_dense(h_const.local_matrix());
        const std::vector<double> ss = sternheimer_fe_dense(system.overlap);
        double worst = 0.0;
        for (std::size_t k = 0; k < vs.size(); ++k) { worst = std::max(worst, std::abs(vs[k] - ss[k])); }
        std::printf("[2] constant local potential reproduces the overlap\n");
        check("max |V(1) - S|", worst, 1e-12);
    }

    // 4/5. projectors
    SternheimerFEProjectorSet projector_l0;
    projector_l0.radial_grid.resize(401);
    for (int i = 0; i <= 400; ++i) { projector_l0.radial_grid[static_cast<std::size_t>(i)] = 0.005 * i; }
    projector_l0.beta_radials.resize(1);
    projector_l0.beta_radials[0].resize(401);
    const double a_gauss = 4.0;
    for (int i = 0; i <= 400; ++i)
    {
        const double r = projector_l0.radial_grid[static_cast<std::size_t>(i)];
        projector_l0.beta_radials[0][static_cast<std::size_t>(i)] = std::exp(-a_gauss * r * r);
    }
    projector_l0.angular_momenta = {0};

    SternheimerFEProjectorSet projector_l1;
    projector_l1.radial_grid = projector_l0.radial_grid;
    projector_l1.beta_radials.resize(1);
    projector_l1.beta_radials[0].resize(401);
    for (int i = 0; i <= 400; ++i)
    {
        const double r = projector_l1.radial_grid[static_cast<std::size_t>(i)];
        projector_l1.beta_radials[0][static_cast<std::size_t>(i)] = r * std::exp(-a_gauss * r * r);
    }
    projector_l1.angular_momenta = {1};

    std::vector<SternheimerFENonlocalAtom> atoms(1);
    atoms[0].center[0] = 0.5 * cell[0][0] + 0.5 * cell[0][1] + 0.0;
    atoms[0].center[1] = 0.5 * cell[1][0] + 0.5 * cell[1][1] + 0.0;
    atoms[0].center[2] = 0.5;
    atoms[0].set = projector_l0;
    atoms[0].d_matrix = {{1.0}};

    SternheimerFEHamiltonian h_nl(mesh, system, nullptr, &atoms, 5);
    {
        const std::vector<double> sums = h_nl.nonlocal_channel_sums();
        // In-plane images make the in-plane integral complete; z is open
        // (Dirichlet) over [0,1] with the projector at z = 0.5.
        const double pi = 3.14159265358979323846;
        const double gauss_1d = std::sqrt(pi / a_gauss);
        const double z_half = 0.5 * 1.0;
        const double erf_z = std::erf(std::sqrt(a_gauss) * z_half);
        const double y00 = 0.28209479177387814347;
        const double analytic = y00 * gauss_1d * gauss_1d * gauss_1d * erf_z;
        std::printf("[4] l=0 projector partition-of-unity sum\n");
        std::printf("    computed=%.10f analytic=%.10f\n", sums[0], analytic);
        check("relative error vs analytic cell integral",
              std::abs(sums[0] - analytic) / analytic, 5e-3);
    }

    {
        // Parity: an l=1 projector at the cell center has zero constant-mode
        // projection (the sum over its three channels cancels to zero).
        std::vector<SternheimerFENonlocalAtom> atoms_l1 = atoms;
        atoms_l1[0].set = projector_l1;
        atoms_l1[0].d_matrix = {{1.0}};
        SternheimerFEHamiltonian h_l1(mesh, system, nullptr, &atoms_l1, 5);
        const std::vector<double> sums = h_l1.nonlocal_channel_sums();
        double total = 0.0;
        for (double s: sums) { total += std::abs(s); }
        std::printf("[5] l=1 constant-mode projection magnitude\n");
        check("|sum over m of B| (parity cancellation)", total, 1e-10);
    }

    // 3. Hermiticity of the full operator.
    {
        std::mt19937 generator(11);
        std::normal_distribution<double> normal(0.0, 1.0);
        std::vector<std::complex<double>> x(ndof), y(ndof);
        for (int i = 0; i < ndof; ++i)
        {
            x[static_cast<std::size_t>(i)] = {normal(generator), normal(generator)};
            y[static_cast<std::size_t>(i)] = {normal(generator), normal(generator)};
        }
        std::vector<ModuleRI::fe::SternheimerFENonlocalAtom> atoms_both(2);
        atoms_both[0] = atoms[0];
        atoms_both[1] = atoms[0];
        atoms_both[1].center[0] += 0.3;
        SternheimerFEHamiltonian h(mesh, system, &constant, &atoms_both, 5);
        const double k[3] = {0.17, -0.23, 0.11};
        std::vector<std::complex<double>> hx, hy;
        h.apply(k, x, hx);
        h.apply(k, y, hy);
        std::complex<double> xhy(0.0, 0.0), yhx(0.0, 0.0);
        for (int i = 0; i < ndof; ++i)
        {
            xhy += std::conj(x[static_cast<std::size_t>(i)]) * hy[static_cast<std::size_t>(i)];
            yhx += std::conj(y[static_cast<std::size_t>(i)]) * hx[static_cast<std::size_t>(i)];
        }
        std::printf("[3] Hermiticity of H(k) = T(k) + V_local + V_nonlocal\n");
        check("|<x|Hy> - conj(<y|Hx>)|", std::abs(xhy - std::conj(yhx)), 1e-10);
    }

    std::printf("\nM1B_GATE_%s (%d failure(s))\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
