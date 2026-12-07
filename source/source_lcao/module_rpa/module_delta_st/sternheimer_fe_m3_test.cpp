// M3 validation: the matrix-free Delta-Sternheimer solve must reproduce the
// full projected Sternheimer solution exactly, for every retained-block size,
// because the finite-block elimination is an algebraic identity.

#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_assembly.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_delta.h"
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

double s_norm(const SternheimerFESystem& system, const std::vector<std::complex<double>>& x)
{
    std::vector<std::complex<double>> sx;
    const SternheimerFESparseMatrix& m = system.overlap;
    sx.assign(static_cast<std::size_t>(system.ndof), 0.0);
    for (int i = 0; i < system.ndof; ++i)
    {
        for (int p = m.row_ptr[static_cast<std::size_t>(i)]; p < m.row_ptr[static_cast<std::size_t>(i) + 1]; ++p)
        {
            sx[static_cast<std::size_t>(i)] += m.val[static_cast<std::size_t>(p)]
                                               * x[static_cast<std::size_t>(m.col[static_cast<std::size_t>(p)])];
        }
    }
    std::complex<double> sum(0.0, 0.0);
    for (int i = 0; i < system.ndof; ++i) { sum += std::conj(x[static_cast<std::size_t>(i)]) * sx[static_cast<std::size_t>(i)]; }
    return std::sqrt(std::max(0.0, sum.real()));
}

double rayleigh(const SternheimerFEHamiltonian& hamiltonian, const double k[3],
                const std::vector<std::complex<double>>& x)
{
    std::vector<std::complex<double>> hx;
    hamiltonian.apply(k, x, hx);
    std::complex<double> num(0.0, 0.0);
    for (std::size_t i = 0; i < x.size(); ++i) { num += std::conj(x[i]) * hx[i]; }
    return num.real() / std::pow(s_norm(hamiltonian.system(), x), 2.0);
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
    const SternheimerFESystem system = assemble_sternheimer_fe_system(mesh, 5);

    SternheimerFEGridFunction constant;
    constant.dims[0] = 8;
    constant.dims[1] = 8;
    constant.dims[2] = 8;
    for (int d = 0; d < 3; ++d) { for (int e = 0; e < 3; ++e) { constant.cell[d][e] = cell[d][e]; } }
    constant.values.assign(8 * 8 * 8, 1.0);

    SternheimerFEHamiltonian hamiltonian(mesh, system, &constant, nullptr, 5);
    const double k[3] = {0.11, -0.07, 0.0};
    const double omega = 0.35;

    std::mt19937 generator(19);
    std::normal_distribution<double> normal(0.0, 1.0);

    auto random_vector = [&]() {
        std::vector<std::complex<double>> v(static_cast<std::size_t>(ndof));
        for (auto& value: v) { value = {normal(generator), normal(generator)}; }
        return v;
    };

    // Build one five-vector Ritz block: the occupied state is its lowest Ritz
    // pair, and the retained virtuals are the next ones.  The finite-block
    // elimination requires a Ritz block: <a_j|H - eps_i S|a_i> = 0.
    // Krylov block from the constant vector: its Ritz pairs sit in the low
    // part of the spectrum, as in the physical response problem.
    std::vector<std::vector<std::complex<double>>> ritz_block;
    {
        std::vector<std::complex<double>> current(static_cast<std::size_t>(ndof),
                                                 std::complex<double>(1.0, 0.0));
        for (int a = 0; a < 5; ++a)
        {
            ritz_block.push_back(current);
            std::vector<std::complex<double>> next;
            hamiltonian.apply(k, current, next);
            current = std::move(next);
        }
    }
    std::vector<double> ritz_energies;
    ritz_rotate_sternheimer_fe_block(system, hamiltonian, k, ritz_block, ritz_energies);
    // Sort by energy.
    {
        std::vector<std::size_t> order(ritz_block.size());
        for (std::size_t i = 0; i < order.size(); ++i) { order[i] = i; }
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return ritz_energies[a] < ritz_energies[b]; });
        std::vector<std::vector<std::complex<double>>> sorted_block;
        std::vector<double> sorted_energies;
        for (std::size_t i: order) { sorted_block.push_back(ritz_block[i]); sorted_energies.push_back(ritz_energies[i]); }
        ritz_block = std::move(sorted_block);
        ritz_energies = std::move(sorted_energies);
    }
    std::vector<std::vector<std::complex<double>>> occupied(1);
    occupied[0] = ritz_block[0];
    const double epsilon_occupied = ritz_energies[0];
    std::printf("Ritz energies:");
    for (double e: ritz_energies) { std::printf(" %.4f", e); }
    std::printf("\n");
    // Ritz quality: F^dagger H F must be diagonal.
    {
        double worst = 0.0;
        for (std::size_t i = 0; i < ritz_block.size(); ++i)
        {
            std::vector<std::complex<double>> hx;
            hamiltonian.apply(k, ritz_block[i], hx);
            for (std::size_t j = 0; j < ritz_block.size(); ++j)
            {
                if (i == j) { continue; }
                std::complex<double> element(0.0, 0.0);
                for (std::size_t q = 0; q < hx.size(); ++q) { element += std::conj(ritz_block[j][q]) * hx[q]; }
                worst = std::max(worst, std::abs(element));
            }
        }
        std::printf("Ritz off-diagonal max |<a_i|H|a_j>| = %.3e\n", worst);
    }

    // Source.
    std::vector<std::complex<double>> source = random_vector();
    const double source_norm = std::sqrt([&]() {
        double s = 0.0;
        for (const auto& v: source) { s += std::norm(v); }
        return s;
    }());
    for (auto& v: source) { v /= source_norm; }
    // The derivation assumes b = -Q_K V|u>, i.e. a source already projected
    // onto the complement of the occupied block.  Project explicitly.
    {
        std::vector<std::complex<double>> sb(static_cast<std::size_t>(ndof));
        apply_sternheimer_fe_overlap(system, source, sb);
        for (const auto& f: occupied)
        {
            std::complex<double> coeff(0.0, 0.0);
            for (int i = 0; i < ndof; ++i) { coeff += std::conj(f[static_cast<std::size_t>(i)]) * sb[static_cast<std::size_t>(i)]; }
            for (int i = 0; i < ndof; ++i) { source[static_cast<std::size_t>(i)] -= coeff * f[static_cast<std::size_t>(i)]; }
        }
    }

    const SternheimerFESolveOptions options;
    std::printf("mesh ndof=%d  eps_occ=%.6f  omega=%.2f\n", ndof, epsilon_occupied, omega);

    const SternheimerFESolveResult reference
        = solve_sternheimer_fe_projected(hamiltonian, k, epsilon_occupied, omega, occupied, source, options);
    const double reference_norm = std::sqrt([&]() {
        double s = 0.0;
        for (const auto& v: reference.solution) { s += std::norm(v); }
        return s;
    }());
    std::printf("reference: converged=%d it=%d residual=%.2e |delta u|=%.6e\n",
                reference.converged ? 1 : 0, reference.iterations, reference.relative_residual, reference_norm);

    int failures = 0;
    for (int n_retained: {0, 2, 4})
    {
        std::vector<std::vector<std::complex<double>>> retained;
        std::vector<double> energies;
        for (int a = 1; a <= n_retained; ++a)
        {
            retained.push_back(ritz_block[static_cast<std::size_t>(a)]);
            energies.push_back(ritz_energies[static_cast<std::size_t>(a)]);
        }

        const SternheimerFESolveResult delta
            = solve_sternheimer_fe_delta(hamiltonian, k, epsilon_occupied, omega, occupied, retained, energies,
                                         source, options);
        double diff = 0.0;
        for (int i = 0; i < ndof; ++i)
        {
            diff += std::norm(delta.solution[static_cast<std::size_t>(i)] - reference.solution[static_cast<std::size_t>(i)]);
        }
        const double relative = std::sqrt(diff) / reference_norm;
        // Does the Delta response satisfy the full projected equation?
        {
            std::vector<std::complex<double>> hx(static_cast<std::size_t>(ndof)), sx(static_cast<std::size_t>(ndof)), sb(static_cast<std::size_t>(ndof)), full(static_cast<std::size_t>(ndof), 0.0);
            hamiltonian.apply(k, delta.solution, hx);
            apply_sternheimer_fe_overlap(system, delta.solution, sx);
            apply_sternheimer_fe_overlap(system, source, sb);
            for (int i = 0; i < ndof; ++i)
            {
                full[static_cast<std::size_t>(i)] = hx[static_cast<std::size_t>(i)]
                                                    - std::complex<double>(epsilon_occupied, -omega) * sx[static_cast<std::size_t>(i)];
            }
            // P_occ^dagger applied to (full - b).
            std::vector<std::complex<double>> residual_full = full;
            for (const auto& f: occupied)
            {
                std::complex<double> coeff(0.0, 0.0);
                for (int i = 0; i < ndof; ++i) { coeff += std::conj(f[static_cast<std::size_t>(i)]) * (full[static_cast<std::size_t>(i)] - source[static_cast<std::size_t>(i)]); }
                std::vector<std::complex<double>> sf(static_cast<std::size_t>(ndof));
                apply_sternheimer_fe_overlap(system, f, sf);
                for (int i = 0; i < ndof; ++i) { residual_full[static_cast<std::size_t>(i)] -= coeff * sf[static_cast<std::size_t>(i)]; }
            }
            for (int i = 0; i < ndof; ++i) { residual_full[static_cast<std::size_t>(i)] -= source[static_cast<std::size_t>(i)]; }
            double rn = 0.0, bn = 0.0;
            for (int i = 0; i < ndof; ++i)
            {
                rn += std::norm(residual_full[static_cast<std::size_t>(i)]);
                bn += std::norm(source[static_cast<std::size_t>(i)]);
            }
            std::printf("    [diag] full-equation residual of delta response = %.3e\n", std::sqrt(rn / bn));
            // Compare the external part with P(ref) and c_a with a_a^dagger S ref.
            std::vector<std::complex<double>> p_ref = reference.solution;
            {
                std::vector<std::complex<double>> sref(static_cast<std::size_t>(ndof));
                apply_sternheimer_fe_overlap(system, reference.solution, sref);
                for (const auto& f: occupied)
                {
                    std::complex<double> coeff(0.0, 0.0);
                    for (int i = 0; i < ndof; ++i) { coeff += std::conj(f[static_cast<std::size_t>(i)]) * sref[static_cast<std::size_t>(i)]; }
                    for (int i = 0; i < ndof; ++i) { p_ref[static_cast<std::size_t>(i)] -= coeff * f[static_cast<std::size_t>(i)]; }
                }
            }
            double ext_diff = 0.0, ext_norm = 0.0;
            for (int i = 0; i < ndof; ++i)
            {
                ext_diff += std::norm(delta.external[static_cast<std::size_t>(i)] - p_ref[static_cast<std::size_t>(i)]);
                ext_norm += std::norm(p_ref[static_cast<std::size_t>(i)]);
            }
            std::printf("    [diag] |x_delta - P(ref)|/|P(ref)| = %.3e\n", std::sqrt(ext_diff / ext_norm));
            if (!delta.coefficients.empty())
            {
                std::vector<std::complex<double>> sref2(static_cast<std::size_t>(ndof));
                apply_sternheimer_fe_overlap(system, reference.solution, sref2);
                const auto& a1 = retained[0];
                std::complex<double> c_metric(0.0, 0.0);
                for (int i = 0; i < ndof; ++i) { c_metric += std::conj(a1[static_cast<std::size_t>(i)]) * sref2[static_cast<std::size_t>(i)]; }
                std::printf("    [diag] c_1 delta=(%.6f,%.6f) metric=(%.6f,%.6f)\n",
                            delta.coefficients[0].real(), delta.coefficients[0].imag(),
                            c_metric.real(), c_metric.imag());
            }
        }
        const bool ok = relative < 1e-8;
        std::printf("retained=%d (used %zu): converged=%d it=%d residual=%.2e |du-du_ref|/|du_ref|=%.3e %s\n",
                    n_retained, retained.size(), delta.converged ? 1 : 0, delta.iterations,
                    delta.relative_residual, relative, ok ? "PASS" : "FAIL");
        if (!ok) { ++failures; }
    }

    std::printf("\nM3_DELTA_GATE_%s (%d failure(s))\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
