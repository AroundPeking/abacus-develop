// Molecular-box validation: the FE mesh must work in a three-dimensionally
// non-uniform box with Dirichlet conditions on all six faces, because the
// molecular chi0/EcRPA tests use exactly that geometry (DFT stays on the
// uniform grid; only the Delta-ST response is graded).
//
// Gates:
//   1. free-electron spectrum in a uniform Dirichlet box versus analytics,
//   2. a graded box reproduces the uniform-box spectrum at similar resolution,
//   3. transfer of a smooth Dirichlet function and Hermiticity of H(k).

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

using namespace ModuleRI::fe;

namespace
{

int failures = 0;

void check(const char* name, double value, double tolerance)
{
    const bool ok = std::abs(value) < tolerance;
    std::printf("  %-56s value=%.3e tol=%.1e %s\n", name, value, tolerance, ok ? "PASS" : "FAIL");
    if (!ok) { ++failures; }
}

// Lowest free-electron eigenvalues in a Dirichlet box of side L.
std::vector<double> analytic_box(double L, int n)
{
    const double pi = 3.14159265358979323846;
    std::vector<double> values;
    for (int a = 1; a <= 6; ++a)
    {
        for (int b = 1; b <= 6; ++b)
        {
            for (int c = 1; c <= 6; ++c)
            {
                values.push_back(0.5 * std::pow(pi / L, 2) * (a * a + b * b + c * c));
            }
        }
    }
    std::sort(values.begin(), values.end());
    values.resize(static_cast<std::size_t>(n));
    return values;
}

void dump_complex(const char* path, const std::vector<std::complex<double>>& values)
{
    std::vector<double> interleaved(values.size() * 2);
    for (std::size_t i = 0; i < values.size(); ++i)
    {
        interleaved[2 * i] = values[i].real();
        interleaved[2 * i + 1] = values[i].imag();
    }
    FILE* file = std::fopen(path, "wb");
    std::fwrite(interleaved.data(), sizeof(double), interleaved.size(), file);
    std::fclose(file);
}

double max_asymmetry(const std::vector<double>& dense, int ndof)
{
    double worst = 0.0;
    for (int i = 0; i < ndof; ++i)
    {
        for (int j = i + 1; j < ndof; ++j)
        {
            worst = std::max(worst, std::abs(dense[static_cast<std::size_t>(i) * ndof + j]
                                             - dense[static_cast<std::size_t>(j) * ndof + i]));
        }
    }
    return worst;
}

} // namespace

int main()
{
    const double L = 10.0; // Bohr box
    SternheimerFEMeshSpec spec;
    spec.a1[0] = L;
    spec.a2[1] = L;
    spec.a3[2] = L;
    spec.n1 = 2;
    spec.n2 = 2;
    spec.nz = 2;
    spec.order = 4;
    spec.periodic_x = false;
    spec.periodic_y = false;
    spec.periodic_z = false;

    // -------------------------------------------------- 1. uniform box
    SternheimerFEMesh uniform(spec);
    const int ndof = uniform.ndof();
    std::printf("molecular box: L=%.1f Bohr, ndof=%d, elements=%d\n", L, ndof, uniform.num_elements());
    int fixed = 0;
    for (int g = 0; g < ndof; ++g) { if (uniform.fixed_dof(g)) { ++fixed; } }
    std::printf("  Dirichlet dofs on the six faces: %d\n", fixed);

    const SternheimerFESystem system = assemble_sternheimer_fe_system(uniform, 5);
    const std::vector<double> s_dense = sternheimer_fe_dense(system.overlap);
    std::printf("[1] uniform Dirichlet box\n");
    check("max |S - S^T|", max_asymmetry(s_dense, ndof), 1e-14);

    // Eigenvalues from the dumped matrices (analyzed by analyze_fe_box.py).
    {
        std::vector<double> s_out = s_dense;
        FILE* file = std::fopen("fe_box_S.bin", "wb");
        std::fwrite(s_out.data(), sizeof(double), s_out.size(), file);
        std::fclose(file);
        // Kinetic matrix for the free electron (no potential).
        const std::vector<double> a_dense = sternheimer_fe_dense(system.kinetic);
        file = std::fopen("fe_box_A.bin", "wb");
        std::fwrite(a_dense.data(), sizeof(double), a_dense.size(), file);
        std::fclose(file);
        std::printf("  dumped fe_box_S.bin / fe_box_A.bin for the spectrum analysis\n");
    }

    // --------------------------- 2. graded box versus uniform consistency
    {
        SternheimerFEMeshSpec graded = spec;
        // Three elements per direction with a finer central element.
        graded.n1 = graded.n2 = graded.nz = 3;
        graded.x_fractions = {0.0, 0.35, 0.65, 1.0};
        graded.y_fractions = {0.0, 0.35, 0.65, 1.0};
        graded.z_fractions = {0.0, 0.35, 0.65, 1.0};
        SternheimerFEMesh mesh(graded);
        const SternheimerFESystem gsystem = assemble_sternheimer_fe_system(mesh, 5);
        const std::vector<double> gs = sternheimer_fe_dense(gsystem.overlap);
        std::printf("[2] graded Dirichlet box (ndof=%d, fractions 0/0.35/0.65/1)\n", mesh.ndof());
        check("max |S - S^T|", max_asymmetry(gs, mesh.ndof()), 1e-14);
        // Cell volume from sum(S) must equal L^3.
        double sum = 0.0;
        for (double v: gs) { sum += v; }
        check("|sum(S) - L^3| / L^3", std::abs(sum - L * L * L) / (L * L * L), 1e-12);
        FILE* file = std::fopen("fe_box_graded_S.bin", "wb");
        std::fwrite(gs.data(), sizeof(double), gs.size(), file);
        std::fclose(file);
        const std::vector<double> ga = sternheimer_fe_dense(gsystem.kinetic);
        file = std::fopen("fe_box_graded_A.bin", "wb");
        std::fwrite(ga.data(), sizeof(double), ga.size(), file);
        std::fclose(file);
    }

    // ------------------------------------- 3. transfer and Hermiticity
    {
        const int n = 32;
        SternheimerFEGridFunction function;
        function.dims[0] = function.dims[1] = function.dims[2] = n;
        for (int d = 0; d < 3; ++d) { for (int e = 0; e < 3; ++e) { function.cell[d][e] = (d == e ? L : 0.0); } }
        function.values.resize(static_cast<std::size_t>(n) * n * n);
        const double pi = 3.14159265358979323846;
        for (int i2 = 0; i2 < n; ++i2)
        {
            for (int i1 = 0; i1 < n; ++i1)
            {
                for (int i0 = 0; i0 < n; ++i0)
                {
                    const double x = L * static_cast<double>(i0) / n;
                    const double y = L * static_cast<double>(i1) / n;
                    const double z = L * static_cast<double>(i2) / n;
                    const std::size_t index = static_cast<std::size_t>(i0)
                                              + static_cast<std::size_t>(n)
                                                    * (static_cast<std::size_t>(i1)
                                                       + static_cast<std::size_t>(n) * static_cast<std::size_t>(i2));
                    function.values[index] = std::sin(pi * x / L) * std::sin(pi * y / L) * std::sin(pi * z / L);
                }
            }
        }
        std::vector<std::complex<double>> rhs, c;
        project_sternheimer_fe_grid_function(uniform, function, nullptr, 5, rhs);
        const double residual = solve_sternheimer_fe_overlap_cg(system, rhs, c, 1e-13, 4000, nullptr);
        double worst = 0.0;
        for (int g = 0; g < ndof; ++g)
        {
            double position[3];
            uniform.dof_position(g, position);
            const double exact = std::sin(pi * position[0] / L) * std::sin(pi * position[1] / L)
                                 * std::sin(pi * position[2] / L);
            worst = std::max(worst, std::abs(c[static_cast<std::size_t>(g)] - std::complex<double>(exact, 0.0)));
        }
        std::printf("[3] transfer of sin(pi x/L) sin(pi y/L) sin(pi z/L) (CG residual %.2e)\n", residual);
        check("max nodal error", worst, 2e-2);

        // Hermiticity of H(k) with a synthetic local potential.
        SternheimerFEGridFunction constant;
        constant.dims[0] = constant.dims[1] = constant.dims[2] = 8;
        for (int d = 0; d < 3; ++d) { for (int e = 0; e < 3; ++e) { constant.cell[d][e] = (d == e ? L : 0.0); } }
        constant.values.assign(8 * 8 * 8, 1.0);
        SternheimerFEHamiltonian hamiltonian(uniform, system, &constant, nullptr, 5);
        std::mt19937 generator(5);
        std::normal_distribution<double> normal(0.0, 1.0);
        std::vector<std::complex<double>> x(static_cast<std::size_t>(ndof)), y(static_cast<std::size_t>(ndof));
        for (int i = 0; i < ndof; ++i)
        {
            x[static_cast<std::size_t>(i)] = {normal(generator), normal(generator)};
            y[static_cast<std::size_t>(i)] = {normal(generator), normal(generator)};
        }
        const double k[3] = {0.13, -0.21, 0.07};
        std::vector<std::complex<double>> hx, hy;
        hamiltonian.apply(k, x, hx);
        hamiltonian.apply(k, y, hy);
        std::complex<double> xhy(0.0, 0.0), yhx(0.0, 0.0);
        for (int i = 0; i < ndof; ++i)
        {
            xhy += std::conj(x[static_cast<std::size_t>(i)]) * hy[static_cast<std::size_t>(i)];
            yhx += std::conj(y[static_cast<std::size_t>(i)]) * hx[static_cast<std::size_t>(i)];
        }
        check("|<x|Hy> - conj(<y|Hx>)|", std::abs(xhy - std::conj(yhx)), 1e-10);
    }

    std::printf("\nMOLECULAR_BOX_GATE_%s (%d failure(s))\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
