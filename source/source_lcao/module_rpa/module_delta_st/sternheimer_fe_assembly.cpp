#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_assembly.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_basis.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>

namespace ModuleRI
{
namespace fe
{

namespace
{

struct TripletBuilder
{
    int rows = 0;
    std::map<std::pair<int, int>, double> entries;

    explicit TripletBuilder(int rows_in) : rows(rows_in) {}

    void add(int i, int j, double value)
    {
        entries[std::make_pair(i, j)] += value;
    }

    SternheimerFESparseMatrix compress() const
    {
        SternheimerFESparseMatrix matrix;
        matrix.rows = rows;
        matrix.row_ptr.assign(static_cast<std::size_t>(rows) + 1, 0);
        for (const auto& entry: entries)
        {
            matrix.row_ptr[static_cast<std::size_t>(entry.first.first) + 1] += 1;
        }
        for (int i = 0; i < rows; ++i)
        {
            matrix.row_ptr[static_cast<std::size_t>(i) + 1] += matrix.row_ptr[static_cast<std::size_t>(i)];
        }
        matrix.col.resize(entries.size());
        matrix.val.resize(entries.size());
        std::size_t cursor = 0;
        // std::map is already ordered by (row, column), matching CSR ordering.
        for (const auto& entry: entries)
        {
            matrix.col[cursor] = entry.first.second;
            matrix.val[cursor] = entry.second;
            ++cursor;
        }
        return matrix;
    }
};

void invert3x3(const double matrix[3][3], double inverse[3][3], double& determinant)
{
    determinant = matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
                  - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
                  + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0]);
    if (std::abs(determinant) < 1e-300)
    {
        throw std::runtime_error("FE element Jacobian is singular.");
    }
    const double inv_det = 1.0 / determinant;
    inverse[0][0] = (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1]) * inv_det;
    inverse[0][1] = (matrix[0][2] * matrix[2][1] - matrix[0][1] * matrix[2][2]) * inv_det;
    inverse[0][2] = (matrix[0][1] * matrix[1][2] - matrix[0][2] * matrix[1][1]) * inv_det;
    inverse[1][0] = (matrix[1][2] * matrix[2][0] - matrix[1][0] * matrix[2][2]) * inv_det;
    inverse[1][1] = (matrix[0][0] * matrix[2][2] - matrix[0][2] * matrix[2][0]) * inv_det;
    inverse[1][2] = (matrix[0][2] * matrix[1][0] - matrix[0][0] * matrix[1][2]) * inv_det;
    inverse[2][0] = (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0]) * inv_det;
    inverse[2][1] = (matrix[0][1] * matrix[2][0] - matrix[0][0] * matrix[2][1]) * inv_det;
    inverse[2][2] = (matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]) * inv_det;
}

} // namespace

double SternheimerFESparseMatrix::at(int i, int j) const
{
    for (int p = row_ptr[static_cast<std::size_t>(i)]; p < row_ptr[static_cast<std::size_t>(i) + 1]; ++p)
    {
        if (col[static_cast<std::size_t>(p)] == j) { return val[static_cast<std::size_t>(p)]; }
    }
    return 0.0;
}

SternheimerFESystem assemble_sternheimer_fe_system(const SternheimerFEMesh& mesh,
                                                   int quadrature_points)
{
    const int order = mesh.order();
    const int p = order + 1;
    const int ndof = mesh.ndof();
    const int local = p * p * p;

    const LagrangeBasis1D basis(order);
    const GaussLegendre1D rule(quadrature_points);

    TripletBuilder overlap(ndof);
    TripletBuilder kinetic(ndof);
    TripletBuilder derivative[3] = {TripletBuilder(ndof), TripletBuilder(ndof), TripletBuilder(ndof)};

    std::vector<double> values(static_cast<std::size_t>(local));
    std::vector<double> gradients(static_cast<std::size_t>(3 * local));
    std::vector<double> local_overlap(static_cast<std::size_t>(local * local));
    std::vector<double> local_kinetic(static_cast<std::size_t>(local * local));
    std::vector<double> local_derivative[3];
    for (int j = 0; j < 3; ++j)
    {
        local_derivative[j].assign(static_cast<std::size_t>(local * local), 0.0);
    }
    std::vector<int> dofs;

    for (int e = 0; e < mesh.num_elements(); ++e)
    {
        double origin[3];
        double jacobian[3][3];
        double determinant = 0.0;
        mesh.element_geometry(e, origin, jacobian, determinant);
        double inverse[3][3];
        invert3x3(jacobian, inverse, determinant);
        const double abs_det = std::abs(determinant);

        std::fill(local_overlap.begin(), local_overlap.end(), 0.0);
        std::fill(local_kinetic.begin(), local_kinetic.end(), 0.0);
        for (int j = 0; j < 3; ++j)
        {
            std::fill(local_derivative[j].begin(), local_derivative[j].end(), 0.0);
        }

        for (int q3 = 0; q3 < rule.size(); ++q3)
        {
            for (int q2 = 0; q2 < rule.size(); ++q2)
            {
                for (int q1 = 0; q1 < rule.size(); ++q1)
                {
                    const double xi[3] = {rule.point(q1), rule.point(q2), rule.point(q3)};
                    const double weight = rule.weight(q1) * rule.weight(q2) * rule.weight(q3) * abs_det;

                    // Basis values and reference gradients.
                    for (int k3 = 0; k3 < p; ++k3)
                    {
                        const double v3 = basis.value(k3, xi[2]);
                        const double d3 = basis.derivative(k3, xi[2]);
                        for (int k2 = 0; k2 < p; ++k2)
                        {
                            const double v2 = basis.value(k2, xi[1]);
                            const double d2 = basis.derivative(k2, xi[1]);
                            for (int k1 = 0; k1 < p; ++k1)
                            {
                                const int index = k1 + p * (k2 + p * k3);
                                const double v1 = basis.value(k1, xi[0]);
                                const double d1 = basis.derivative(k1, xi[0]);
                                values[static_cast<std::size_t>(index)] = v1 * v2 * v3;
                                const double g[3] = {d1 * v2 * v3, v1 * d2 * v3, v1 * v2 * d3};
                                for (int d = 0; d < 3; ++d)
                                {
                                    // grad_x = J^{-T} grad_xi
                                    gradients[static_cast<std::size_t>(3 * index + d)]
                                        = inverse[0][d] * g[0] + inverse[1][d] * g[1] + inverse[2][d] * g[2];
                                }
                            }
                        }
                    }

                    for (int i = 0; i < local; ++i)
                    {
                        const double vi = values[static_cast<std::size_t>(i)];
                        const double* gi = &gradients[static_cast<std::size_t>(3 * i)];
                        for (int j = 0; j < local; ++j)
                        {
                            const int ij = i * local + j;
                            const double vj = values[static_cast<std::size_t>(j)];
                            const double* gj = &gradients[static_cast<std::size_t>(3 * j)];
                            local_overlap[static_cast<std::size_t>(ij)] += weight * vi * vj;
                            local_kinetic[static_cast<std::size_t>(ij)]
                                += weight * (gi[0] * gj[0] + gi[1] * gj[1] + gi[2] * gj[2]);
                            for (int d = 0; d < 3; ++d)
                            {
                                local_derivative[d][static_cast<std::size_t>(ij)]
                                    += weight * vi * gj[d];
                            }
                        }
                    }
                }
            }
        }

        mesh.element_dofs(e, dofs);
        for (int i = 0; i < local; ++i)
        {
            for (int j = 0; j < local; ++j)
            {
                const int ij = i * local + j;
                overlap.add(dofs[static_cast<std::size_t>(i)], dofs[static_cast<std::size_t>(j)],
                            local_overlap[static_cast<std::size_t>(ij)]);
                kinetic.add(dofs[static_cast<std::size_t>(i)], dofs[static_cast<std::size_t>(j)],
                            local_kinetic[static_cast<std::size_t>(ij)]);
                for (int d = 0; d < 3; ++d)
                {
                    derivative[d].add(dofs[static_cast<std::size_t>(i)],
                                      dofs[static_cast<std::size_t>(j)],
                                      local_derivative[d][static_cast<std::size_t>(ij)]);
                }
            }
        }
    }

    SternheimerFESystem system;
    system.ndof = ndof;
    system.overlap = overlap.compress();
    system.kinetic = kinetic.compress();
    for (int d = 0; d < 3; ++d)
    {
        system.derivative[d] = derivative[d].compress();
    }
    return system;
}

void apply_sternheimer_fe_overlap(const SternheimerFESystem& system,
                                  const std::vector<std::complex<double>>& x,
                                  std::vector<std::complex<double>>& y)
{
    if (static_cast<int>(x.size()) != system.ndof || static_cast<int>(y.size()) != system.ndof)
    {
        throw std::invalid_argument("FE overlap apply dimension mismatch.");
    }
    const SternheimerFESparseMatrix& matrix = system.overlap;
    for (int i = 0; i < system.ndof; ++i)
    {
        std::complex<double> sum(0.0, 0.0);
        for (int p = matrix.row_ptr[static_cast<std::size_t>(i)];
             p < matrix.row_ptr[static_cast<std::size_t>(i) + 1]; ++p)
        {
            sum += matrix.val[static_cast<std::size_t>(p)] * x[static_cast<std::size_t>(matrix.col[static_cast<std::size_t>(p)])];
        }
        y[static_cast<std::size_t>(i)] = sum;
    }
}

void apply_sternheimer_fe_bloch_hamiltonian(const SternheimerFESystem& system,
                                            const double k[3],
                                            const std::vector<std::complex<double>>& x,
                                            std::vector<std::complex<double>>& y)
{
    if (static_cast<int>(x.size()) != system.ndof || static_cast<int>(y.size()) != system.ndof)
    {
        throw std::invalid_argument("FE Hamiltonian apply dimension mismatch.");
    }
    const double k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
    const int ndof = system.ndof;

    // A x and S x.
    for (int i = 0; i < ndof; ++i)
    {
        std::complex<double> la(0.0, 0.0);
        const SternheimerFESparseMatrix& amat = system.kinetic;
        for (int p = amat.row_ptr[static_cast<std::size_t>(i)];
             p < amat.row_ptr[static_cast<std::size_t>(i) + 1]; ++p)
        {
            la += amat.val[static_cast<std::size_t>(p)] * x[static_cast<std::size_t>(amat.col[static_cast<std::size_t>(p)])];
        }
        std::complex<double> ls(0.0, 0.0);
        const SternheimerFESparseMatrix& smat = system.overlap;
        for (int p = smat.row_ptr[static_cast<std::size_t>(i)];
             p < smat.row_ptr[static_cast<std::size_t>(i) + 1]; ++p)
        {
            ls += smat.val[static_cast<std::size_t>(p)] * x[static_cast<std::size_t>(smat.col[static_cast<std::size_t>(p)])];
        }
        y[static_cast<std::size_t>(i)] = 0.5 * (la + k2 * ls);
    }

    // i k.(D^T - D) x, accumulated in place.
    for (int d = 0; d < 3; ++d)
    {
        if (k[d] == 0.0) { continue; }
        const SternheimerFESparseMatrix& dmat = system.derivative[d];
        // D x
        for (int i = 0; i < ndof; ++i)
        {
            std::complex<double> sum(0.0, 0.0);
            for (int p = dmat.row_ptr[static_cast<std::size_t>(i)];
                 p < dmat.row_ptr[static_cast<std::size_t>(i) + 1]; ++p)
            {
                sum += dmat.val[static_cast<std::size_t>(p)] * x[static_cast<std::size_t>(dmat.col[static_cast<std::size_t>(p)])];
            }
            y[static_cast<std::size_t>(i)] -= 0.5 * std::complex<double>(0.0, k[d]) * sum;
        }
        // D^T x
        for (int i = 0; i < ndof; ++i)
        {
            for (int p = dmat.row_ptr[static_cast<std::size_t>(i)];
                 p < dmat.row_ptr[static_cast<std::size_t>(i) + 1]; ++p)
            {
                const int j = dmat.col[static_cast<std::size_t>(p)];
                y[static_cast<std::size_t>(j)] += 0.5 * std::complex<double>(0.0, k[d])
                                                   * dmat.val[static_cast<std::size_t>(p)]
                                                   * x[static_cast<std::size_t>(i)];
            }
        }
    }
}

namespace
{

double complex_norm(const std::vector<std::complex<double>>& x)
{
    double sum = 0.0;
    for (const auto& v: x) { sum += std::norm(v); }
    return std::sqrt(sum);
}

} // namespace

double solve_sternheimer_fe_overlap_cg(const SternheimerFESystem& system,
                                       const std::vector<std::complex<double>>& rhs,
                                       std::vector<std::complex<double>>& x,
                                       double tolerance,
                                       int max_iterations,
                                       int* iterations_used)
{
    const int ndof = system.ndof;
    if (static_cast<int>(rhs.size()) != ndof)
    {
        throw std::invalid_argument("FE overlap CG: rhs dimension mismatch.");
    }
    const SternheimerFESparseMatrix& matrix = system.overlap;

    auto apply = [&](const std::vector<std::complex<double>>& in, std::vector<std::complex<double>>& out) {
        out.assign(static_cast<std::size_t>(ndof), std::complex<double>(0.0, 0.0));
        for (int i = 0; i < ndof; ++i)
        {
            std::complex<double> sum(0.0, 0.0);
            for (int p = matrix.row_ptr[static_cast<std::size_t>(i)];
                 p < matrix.row_ptr[static_cast<std::size_t>(i) + 1]; ++p)
            {
                sum += matrix.val[static_cast<std::size_t>(p)]
                       * in[static_cast<std::size_t>(matrix.col[static_cast<std::size_t>(p)])];
            }
            out[static_cast<std::size_t>(i)] = sum;
        }
    };

    x.assign(static_cast<std::size_t>(ndof), std::complex<double>(0.0, 0.0));
    std::vector<std::complex<double>> r = rhs;
    const double rhs_norm = complex_norm(rhs);
    if (rhs_norm == 0.0)
    {
        if (iterations_used != nullptr) { *iterations_used = 0; }
        return 0.0;
    }

    // Jacobi (diagonal) preconditioner for the SPD mass matrix S: greatly
    // reduces CG iterations on graded meshes where diag(S) spans orders of
    // magnitude.
    std::vector<double> inv_diag(static_cast<std::size_t>(ndof), 1.0);
    for (int i = 0; i < ndof; ++i)
    {
        const double d = matrix.at(i, i);
        inv_diag[static_cast<std::size_t>(i)] = (d > 1e-30) ? (1.0 / d) : 1.0;
    }

    std::vector<std::complex<double>> z(static_cast<std::size_t>(ndof));
    for (int i = 0; i < ndof; ++i)
    {
        z[static_cast<std::size_t>(i)] = inv_diag[static_cast<std::size_t>(i)] * r[static_cast<std::size_t>(i)];
    }
    std::vector<std::complex<double>> p = z;
    std::vector<std::complex<double>> ap;

    double rz = 0.0;
    for (int i = 0; i < ndof; ++i)
    {
        rz += std::real(std::conj(r[static_cast<std::size_t>(i)]) * z[static_cast<std::size_t>(i)]);
    }
    double residual = complex_norm(r) / rhs_norm;
    int iteration = 0;
    while (iteration < max_iterations && residual > tolerance)
    {
        apply(p, ap);
        double p_ap = 0.0;
        for (int i = 0; i < ndof; ++i)
        {
            p_ap += std::real(std::conj(p[static_cast<std::size_t>(i)]) * ap[static_cast<std::size_t>(i)]);
        }
        if (p_ap <= 0.0) { break; }
        const double alpha = rz / p_ap;
        for (int i = 0; i < ndof; ++i)
        {
            x[static_cast<std::size_t>(i)] += alpha * p[static_cast<std::size_t>(i)];
            r[static_cast<std::size_t>(i)] -= alpha * ap[static_cast<std::size_t>(i)];
        }
        residual = complex_norm(r) / rhs_norm;
        if (residual <= tolerance)
        {
            ++iteration;
            break;
        }
        double rz_new = 0.0;
        for (int i = 0; i < ndof; ++i)
        {
            const std::complex<double> zi = inv_diag[static_cast<std::size_t>(i)] * r[static_cast<std::size_t>(i)];
            z[static_cast<std::size_t>(i)] = zi;
            rz_new += std::real(std::conj(r[static_cast<std::size_t>(i)]) * zi);
        }
        if (rz_new <= 0.0) { ++iteration; break; }
        const double beta = rz_new / rz;
        rz = rz_new;
        for (int i = 0; i < ndof; ++i)
        {
            p[static_cast<std::size_t>(i)] = z[static_cast<std::size_t>(i)] + beta * p[static_cast<std::size_t>(i)];
        }
        ++iteration;
    }
    if (iterations_used != nullptr) { *iterations_used = iteration; }
    return residual;
}

std::vector<double> sternheimer_fe_dense(const SternheimerFESparseMatrix& matrix)
{
    std::vector<double> dense(static_cast<std::size_t>(matrix.rows) * static_cast<std::size_t>(matrix.rows), 0.0);
    for (int i = 0; i < matrix.rows; ++i)
    {
        for (int p = matrix.row_ptr[static_cast<std::size_t>(i)];
             p < matrix.row_ptr[static_cast<std::size_t>(i) + 1]; ++p)
        {
            dense[static_cast<std::size_t>(i) * static_cast<std::size_t>(matrix.rows)
                  + static_cast<std::size_t>(matrix.col[static_cast<std::size_t>(p)])]
                = matrix.val[static_cast<std::size_t>(p)];
        }
    }
    return dense;
}

} // namespace fe
} // namespace ModuleRI
