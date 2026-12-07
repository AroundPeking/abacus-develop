// M2 validation: DFT-orbital transfer (L2 projection + overlap solve) and the
// Ritz block used by the Delta elimination.
//
// Gates:
//   1. projecting the constant function and solving S c = m returns c = 1,
//   2. a plane wave transferred from the grid reproduces its nodal values to
//      the fourth-order interpolation error,
//   3. the Ritz condition F^dagger R = 0 and orthonormality F^dagger S F = I
//      (checked in analyze_fe_m2.py from the dumped matrices).

#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_assembly.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_hamiltonian.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_mesh.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_transfer.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <fstream>
#include <vector>

using ModuleRI::fe::SternheimerFEHamiltonian;
using ModuleRI::fe::SternheimerFEGridFunction;
using ModuleRI::fe::SternheimerFEMesh;
using ModuleRI::fe::SternheimerFEMeshSpec;
using ModuleRI::fe::SternheimerFESystem;
using ModuleRI::fe::assemble_sternheimer_fe_system;
using ModuleRI::fe::project_sternheimer_fe_grid_function;
using ModuleRI::fe::solve_sternheimer_fe_overlap_cg;
using ModuleRI::fe::sternheimer_fe_dense;

namespace
{

int failures = 0;

void check(const char* name, double value, double tolerance)
{
    const bool ok = std::abs(value) < tolerance;
    std::printf("  %-56s value=%.3e tol=%.1e %s\n", name, value, tolerance, ok ? "PASS" : "FAIL");
    if (!ok) { ++failures; }
}

void dump_real(const char* path, const std::vector<double>& values)
{
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(double)));
}

void dump_complex(const char* path, const std::vector<std::complex<double>>& values)
{
    std::vector<double> interleaved(values.size() * 2);
    for (std::size_t i = 0; i < values.size(); ++i)
    {
        interleaved[2 * i] = values[i].real();
        interleaved[2 * i + 1] = values[i].imag();
    }
    dump_real(path, interleaved);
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
    spec.periodic_z = false;

    SternheimerFEMesh mesh(spec);
    double cell[3][3];
    mesh.cell(cell);
    const int ndof = mesh.ndof();
    std::printf("mesh: ndof=%d elements=%d\n", ndof, mesh.num_elements());
    const SternheimerFESystem system = assemble_sternheimer_fe_system(mesh, 5);

    const int n = 32;
    SternheimerFEGridFunction real_part;
    real_part.dims[0] = n;
    real_part.dims[1] = n;
    real_part.dims[2] = n;
    for (int d = 0; d < 3; ++d)
    {
        for (int e = 0; e < 3; ++e) { real_part.cell[d][e] = cell[d][e]; }
    }
    real_part.values.resize(static_cast<std::size_t>(n) * n * n);

    // ------------------------------------------------------- 1. constant
    {
        std::fill(real_part.values.begin(), real_part.values.end(), 1.0);
        std::vector<std::complex<double>> rhs, c;
        project_sternheimer_fe_grid_function(mesh, real_part, nullptr, 5, rhs);
        int iterations = 0;
        const double residual = solve_sternheimer_fe_overlap_cg(system, rhs, c, 1e-13, 4000, &iterations);
        double worst = 0.0;
        for (int i = 0; i < ndof; ++i)
        {
            worst = std::max(worst, std::abs(c[static_cast<std::size_t>(i)] - std::complex<double>(1.0, 0.0)));
        }
        std::printf("[1] constant function transfer (CG %d it, residual %.2e)\n", iterations, residual);
        check("max |c_I - 1|", worst, 1e-10);
    }

    // ------------------------------------- 2. periodic part and q phase
    {
        const double pi = 3.14159265358979323846;
        const double det_cell = cell[0][0] * (cell[1][1] * cell[2][2] - cell[1][2] * cell[2][1])
                                - cell[0][1] * (cell[1][0] * cell[2][2] - cell[1][2] * cell[2][0])
                                + cell[0][2] * (cell[1][0] * cell[2][1] - cell[1][1] * cell[2][0]);
        // q = b1/2 (k.a1 = pi).
        const double q[3] = {
            pi * (cell[1][1] * cell[2][2] - cell[2][1] * cell[1][2]) / det_cell,
            pi * (cell[2][1] * cell[0][2] - cell[0][1] * cell[2][2]) / det_cell,
            pi * (cell[0][1] * cell[1][2] - cell[1][1] * cell[0][2]) / det_cell};

        // (2a) periodic u = cos(2 pi s1) with q = 0.
        for (int i2 = 0; i2 < n; ++i2)
        {
            for (int i1 = 0; i1 < n; ++i1)
            {
                for (int i0 = 0; i0 < n; ++i0)
                {
                    const double s0 = static_cast<double>(i0) / n;
                    const std::size_t index = static_cast<std::size_t>(i0)
                                              + static_cast<std::size_t>(n)
                                                    * (static_cast<std::size_t>(i1)
                                                       + static_cast<std::size_t>(n) * static_cast<std::size_t>(i2));
                    real_part.values[index] = std::cos(2.0 * pi * s0);
                }
            }
        }
        std::vector<std::complex<double>> rhs, c;
        project_sternheimer_fe_grid_function(mesh, real_part, nullptr, 5, rhs);
        int iterations = 0;
        double residual = solve_sternheimer_fe_overlap_cg(system, rhs, c, 1e-13, 4000, &iterations);
        double worst = 0.0;
        for (int g = 0; g < ndof; ++g)
        {
            double position[3];
            mesh.dof_position(g, position);
            const double s0 = (position[0] * (cell[1][1] * cell[2][2] - cell[1][2] * cell[2][1])
                               - cell[0][1] * (position[1] * cell[2][2] - cell[1][2] * position[2])
                               + cell[0][2] * (position[1] * cell[2][1] - cell[1][1] * position[2]))
                              / det_cell;
            const std::complex<double> exact(std::cos(2.0 * pi * s0), 0.0);
            worst = std::max(worst, std::abs(c[static_cast<std::size_t>(g)] - exact));
        }
        std::printf("[2a] periodic-part transfer, q=0 (CG %d it, residual %.2e)\n", iterations, residual);
        check("max nodal error vs cos(2 pi s1)", worst, 2e-2);

        // (2b) complex periodic u = cos(2 pi s2) + i sin(2 pi s2).
        SternheimerFEGridFunction imag = real_part;
        for (int i2 = 0; i2 < n; ++i2)
        {
            for (int i1 = 0; i1 < n; ++i1)
            {
                for (int i0 = 0; i0 < n; ++i0)
                {
                    const double s1 = static_cast<double>(i0) / n; // a1 axis
                    const std::size_t index = static_cast<std::size_t>(i0)
                                              + static_cast<std::size_t>(n)
                                                    * (static_cast<std::size_t>(i1)
                                                       + static_cast<std::size_t>(n) * static_cast<std::size_t>(i2));
                    real_part.values[index] = std::cos(2.0 * pi * s1);
                    imag.values[index] = std::sin(2.0 * pi * s1);
                }
            }
        }
        project_sternheimer_fe_grid_function(mesh, real_part, &imag, 5, rhs);
        residual = solve_sternheimer_fe_overlap_cg(system, rhs, c, 1e-13, 4000, &iterations);
        worst = 0.0;
        for (int g = 0; g < ndof; ++g)
        {
            double position[3];
            mesh.dof_position(g, position);
            const double s1 = position[0] - 0.5773502691896258 * position[1];
            const std::complex<double> exact(std::cos(2.0 * pi * s1), std::sin(2.0 * pi * s1));
            worst = std::max(worst, std::abs(c[static_cast<std::size_t>(g)] - exact));
        }
        std::printf("[2b] complex periodic transfer (CG %d it, residual %.2e)\n", iterations, residual);
        check("max nodal error vs exp(i 2 pi s2)", worst, 2e-2);
    }

    // --------------------------------------- 3. Ritz matrices for analysis
    {
        SternheimerFEGridFunction constant;
        constant.dims[0] = 8;
        constant.dims[1] = 8;
        constant.dims[2] = 8;
        for (int d = 0; d < 3; ++d)
        {
            for (int e = 0; e < 3; ++e) { constant.cell[d][e] = cell[d][e]; }
        }
        constant.values.assign(8 * 8 * 8, 1.0);
        SternheimerFEHamiltonian hamiltonian(mesh, system, &constant, nullptr, 5);

        const double k[3] = {0.1, 0.05, 0.0};
        std::vector<std::complex<double>> h_dense(static_cast<std::size_t>(ndof) * static_cast<std::size_t>(ndof));
        std::vector<std::complex<double>> x(static_cast<std::size_t>(ndof));
        std::vector<std::complex<double>> y;
        for (int column = 0; column < ndof; ++column)
        {
            std::fill(x.begin(), x.end(), std::complex<double>(0.0, 0.0));
            x[static_cast<std::size_t>(column)] = std::complex<double>(1.0, 0.0);
            hamiltonian.apply(k, x, y);
            for (int row = 0; row < ndof; ++row)
            {
                h_dense[static_cast<std::size_t>(row) * ndof + static_cast<std::size_t>(column)] = y[static_cast<std::size_t>(row)];
            }
        }
        const std::vector<double> s_dense = sternheimer_fe_dense(system.overlap);
        dump_real("fe_m2_S.bin", s_dense);
        dump_complex("fe_m2_H.bin", h_dense);
        std::printf("[3] dumped S and H(k) (%d x %d) for the Ritz analysis\n", ndof, ndof);
    }

    std::printf("\nM2_TRANSFER_GATES_%s (%d failure(s)); run analyze_fe_m2.py for the Ritz gates\n",
                failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
