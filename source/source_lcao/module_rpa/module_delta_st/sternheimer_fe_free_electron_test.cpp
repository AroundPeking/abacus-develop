// Free-electron validation of the in-tree FE assembly (M1 gate).
//
// Two periodic-slab meshes are assembled with the in-tree tensor-product
// assembly:
//   case A: all-periodic rhombic cell (analytic plane-wave spectrum),
//   case B: 2D-periodic rhombic cell with z Dirichlet (analytic spectrum
//           eps = |k+G|^2/2 + (pi n / c)^2 / 2).
// Matrices are dumped as binary float64 (row-major); analyze_fe_probe.py
// solves the generalized eigenproblem and compares with the analytics.

#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_assembly.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_mesh.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using ModuleRI::fe::SternheimerFEMesh;
using ModuleRI::fe::SternheimerFEMeshSpec;
using ModuleRI::fe::SternheimerFESystem;
using ModuleRI::fe::assemble_sternheimer_fe_system;
using ModuleRI::fe::sternheimer_fe_dense;

namespace
{

void dump_binary(const std::string& path, const std::vector<double>& values)
{
    std::ofstream out(path.c_str(), std::ios::binary);
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(double)));
}

double sum_all(const std::vector<double>& dense)
{
    double sum = 0.0;
    for (double v: dense) { sum += v; }
    return sum;
}

// Max |sum_j M_ij| over rows (zero for constant functions for A and D).
double max_row_sum(const std::vector<double>& dense, int ndof)
{
    double worst = 0.0;
    for (int i = 0; i < ndof; ++i)
    {
        double sum = 0.0;
        for (int j = 0; j < ndof; ++j)
        {
            sum += dense[static_cast<std::size_t>(i) * ndof + j];
        }
        worst = std::max(worst, std::abs(sum));
    }
    return worst;
}

double max_asymmetry(const std::vector<double>& dense, int ndof)
{
    double worst = 0.0;
    for (int i = 0; i < ndof; ++i)
    {
        for (int j = i + 1; j < ndof; ++j)
        {
            const double a = dense[static_cast<std::size_t>(i) * ndof + j];
            const double b = dense[static_cast<std::size_t>(j) * ndof + i];
            worst = std::max(worst, std::abs(a - b));
        }
    }
    return worst;
}

int run_case(const std::string& tag, const SternheimerFEMeshSpec& spec)
{
    SternheimerFEMesh mesh(spec);
    const int ndof = mesh.ndof();
    int fixed = 0;
    for (int g = 0; g < ndof; ++g)
    {
        if (mesh.fixed_dof(g)) { ++fixed; }
    }
    const SternheimerFESystem system = assemble_sternheimer_fe_system(mesh, 5);

    const std::vector<double> s = sternheimer_fe_dense(system.overlap);
    const std::vector<double> a = sternheimer_fe_dense(system.kinetic);
    std::vector<double> d[3];
    for (int j = 0; j < 3; ++j) { d[j] = sternheimer_fe_dense(system.derivative[j]); }

    // Cell volume from the lattice vectors.
    const SternheimerFEMeshSpec& sp = spec;
    const double volume
        = std::abs(sp.a1[0] * (sp.a2[1] * sp.a3[2] - sp.a2[2] * sp.a3[1])
                   - sp.a1[1] * (sp.a2[0] * sp.a3[2] - sp.a2[2] * sp.a3[0])
                   + sp.a1[2] * (sp.a2[0] * sp.a3[1] - sp.a2[1] * sp.a3[0]));

    std::printf("[%s] ndof=%d fixed=%d volume=%.10f sum(S)=%.10f sum(S)/V=%.10f\n",
                tag.c_str(), ndof, fixed, volume, sum_all(s), sum_all(s) / volume);
    std::printf("[%s] max asym S=%.3e A=%.3e D0=%.3e D1=%.3e D2=%.3e\n", tag.c_str(),
                max_asymmetry(s, ndof), max_asymmetry(a, ndof), max_asymmetry(d[0], ndof),
                max_asymmetry(d[1], ndof), max_asymmetry(d[2], ndof));
    std::printf("[%s] max |row sum| A=%.3e D0=%.3e D1=%.3e D2=%.3e (should be ~0)\n", tag.c_str(),
                max_row_sum(a, ndof), max_row_sum(d[0], ndof), max_row_sum(d[1], ndof),
                max_row_sum(d[2], ndof));

    dump_binary("fe_" + tag + "_S.bin", s);
    dump_binary("fe_" + tag + "_A.bin", a);
    for (int j = 0; j < 3; ++j)
    {
        dump_binary("fe_" + tag + "_D" + std::to_string(j) + ".bin", d[j]);
    }
    std::vector<double> mask(static_cast<std::size_t>(ndof), 0.0);
    for (int g = 0; g < ndof; ++g)
    {
        if (mesh.fixed_dof(g)) { mask[static_cast<std::size_t>(g)] = 1.0; }
    }
    dump_binary("fe_" + tag + "_fixed.bin", mask);
    return ndof;
}

} // namespace

int main(int argc, char* argv[])
{
    int n1 = 2, n2 = 2, nz = 2, order = 4;
    if (argc > 1) { n1 = n2 = std::atoi(argv[1]); }
    if (argc > 2) { nz = std::atoi(argv[2]); }
    if (argc > 3) { order = std::atoi(argv[3]); }

    const double sq3 = std::sqrt(3.0) / 2.0;

    SternheimerFEMeshSpec periodic;
    periodic.a1[0] = 1.0;
    periodic.a2[0] = 0.5;
    periodic.a2[1] = sq3;
    periodic.a3[2] = 1.0;
    periodic.n1 = n1;
    periodic.n2 = n2;
    periodic.nz = nz;
    periodic.order = order;
    periodic.periodic_z = true;
    run_case("allp", periodic);

    SternheimerFEMeshSpec slab = periodic;
    slab.periodic_z = false;
    run_case("slab", slab);

    // Graded-z variant: geometric refinement in the lower half, coarse vacuum.
    SternheimerFEMeshSpec graded = slab;
    graded.z_fractions = {0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 0.65, 0.85, 1.0};
    graded.nz = static_cast<int>(graded.z_fractions.size()) - 1;
    run_case("graded", graded);

    // Fully periodic graded mesh.  The graded periodic expansion must keep the
    // cell closed (node 0 stays at fraction 0) and must integrate the kinetic
    // bilinear form as accurately as the uniform mesh.  Both are checked
    // without an eigen-solve so the probe stays cheap.
    for (int do_graded = 0; do_graded < 2; ++do_graded)
    {
        // A cubic unit cell is needed here: the analytic reference
        // int|grad u|^2 = 3 pi^2/2 assumes orthogonal unit axes, while the
        // production probe above uses a rhombic (hexagonal) cell whose metric is
        // not the identity.  Reusing that cell made this check report a 14%
        // "error" that was nothing but the wrong reference.
        SternheimerFEMeshSpec pbc;
        pbc.a1[0] = 1.0;
        pbc.a2[1] = 1.0;
        pbc.a3[2] = 1.0;
        pbc.n1 = 3;
        pbc.n2 = 3;
        pbc.nz = 3;
        pbc.order = order;
        pbc.periodic_x = true;
        pbc.periodic_y = true;
        pbc.periodic_z = true;
        if (do_graded)
        {
            pbc.x_fractions = {0.0, 0.35, 0.65, 1.0};
            pbc.y_fractions = {0.0, 0.35, 0.65, 1.0};
            pbc.z_fractions = {0.0, 0.35, 0.65, 1.0};
        }
        SternheimerFEMesh mesh(pbc);
        const SternheimerFESystem system = assemble_sternheimer_fe_system(mesh, 6);
        const int ndof = mesh.ndof();
        double volume = 0.0;
        for (int e = 0; e < mesh.num_elements(); ++e) { volume += mesh.element_volume(e); }
        double origin[3];
        mesh.dof_position(0, origin);
        // u = cos(2 pi x) cos(2 pi y) cos(2 pi z) on the unit cell:
        // int |grad u|^2 = 3 pi^2 / 2 exactly.
        std::vector<double> u(static_cast<std::size_t>(ndof));
        for (int g = 0; g < ndof; ++g)
        {
            double p[3];
            mesh.dof_position(g, p);
            u[static_cast<std::size_t>(g)] = std::cos(2.0 * M_PI * p[0]) * std::cos(2.0 * M_PI * p[1])
                                             * std::cos(2.0 * M_PI * p[2]);
        }
        double quadratic = 0.0;
        for (int i = 0; i < ndof; ++i)
        {
            for (int p = system.kinetic.row_ptr[static_cast<std::size_t>(i)];
                 p < system.kinetic.row_ptr[static_cast<std::size_t>(i) + 1]; ++p)
            {
                quadratic += u[static_cast<std::size_t>(i)] * system.kinetic.val[static_cast<std::size_t>(p)]
                             * u[static_cast<std::size_t>(system.kinetic.col[static_cast<std::size_t>(p)])];
            }
        }
        const double exact = 1.5 * M_PI * M_PI;
        const double relative = std::abs(quadratic - exact) / exact;
        std::printf("[pbc-graded=%d] ndof=%d sum(vol)/V=%.8f node0=(%.2e,%.2e,%.2e) "
                    "int|grad u|^2=%.6f exact=%.6f rel=%.2e\n",
                    do_graded, ndof, volume, origin[0], origin[1], origin[2], quadratic, exact, relative);
        // Gate: cell closed to 1e-10, origin intact, kinetic form within the
        // fourth-order discretisation error of a 3^3 mesh (2%).
        if (std::abs(volume - 1.0) > 1e-10
            || std::abs(origin[0]) > 1e-12 || std::abs(origin[1]) > 1e-12 || std::abs(origin[2]) > 1e-12
            || relative > 2e-2)
        {
            std::printf("PBC_GRADED_GATE_FAIL (graded=%d)\n", do_graded);
            return 1;
        }
    }
    std::printf("PBC_GRADED_GATE_PASS\n");

    return 0;
}
