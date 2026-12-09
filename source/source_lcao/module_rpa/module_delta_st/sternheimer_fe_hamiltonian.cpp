#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_hamiltonian.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_basis.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <utility>

namespace ModuleRI
{
namespace fe
{

namespace
{

void invert3x3_local(const double matrix[3][3], double inverse[3][3], double& determinant)
{
    determinant = matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
                  - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
                  + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0]);
    if (std::abs(determinant) < 1e-300)
    {
        throw std::runtime_error("FE Hamiltonian element Jacobian is singular.");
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

SternheimerFEHamiltonian::SternheimerFEHamiltonian(const SternheimerFEMesh& mesh,
                                                   const SternheimerFESystem& system,
                                                   const SternheimerFEGridFunction* local_potential,
                                                   const std::vector<SternheimerFENonlocalAtom>* atoms,
                                                   int quadrature_points)
    : mesh_(mesh),
      system_(system),
      ndof_(mesh.ndof()),
      order_(mesh.order()),
      p_(mesh.order() + 1),
      qn_(quadrature_points),
      num_elements_(mesh.num_elements())
{
    const int order = order_;
    const int p = p_;
    const int local_size = p * p * p;
    const LagrangeBasis1D basis(order);
    const GaussLegendre1D rule(quadrature_points);
    qn_ = rule.size();

    double cell[3][3];
    mesh.cell(cell);
    std::vector<double> values(static_cast<std::size_t>(local_size));
    std::vector<int> dofs;

    const int qn = qn_;
    const int nq3 = qn * qn * qn;

    // Precompute compact 1D basis/derivative tables, 3D quadrature weights,
    // element DOF connectivity, and affine element metrics for matrix-free
    // sum-factorization.
    b1d_.resize(static_cast<std::size_t>(qn * p));
    d1d_.resize(static_cast<std::size_t>(qn * p));
    for (int q = 0; q < qn; ++q)
    {
        const double xi = rule.point(q);
        for (int k = 0; k < p; ++k)
        {
            b1d_[static_cast<std::size_t>(q * p + k)] = basis.value(k, xi);
            d1d_[static_cast<std::size_t>(q * p + k)] = basis.derivative(k, xi);
        }
    }
    w3d_.resize(static_cast<std::size_t>(nq3));
    {
        std::size_t qidx = 0;
        for (int q3 = 0; q3 < qn; ++q3)
        {
            for (int q2 = 0; q2 < qn; ++q2)
            {
                for (int q1 = 0; q1 < qn; ++q1)
                {
                    w3d_[qidx++] = rule.weight(q1) * rule.weight(q2) * rule.weight(q3);
                }
            }
        }
    }
    elem_dofs_.resize(static_cast<std::size_t>(num_elements_) * static_cast<std::size_t>(local_size));
    elem_metrics_.resize(static_cast<std::size_t>(num_elements_));
    elem_vloc_w_.assign(static_cast<std::size_t>(num_elements_) * static_cast<std::size_t>(nq3), 0.0);
    for (int e = 0; e < num_elements_; ++e)
    {
        mesh.element_dofs(e, dofs);
        std::copy(dofs.begin(), dofs.end(),
                  elem_dofs_.begin() + static_cast<std::ptrdiff_t>(e) * local_size);
        double origin[3];
        double jacobian[3][3];
        double determinant = 0.0;
        mesh.element_geometry(e, origin, jacobian, determinant);
        double inverse[3][3];
        invert3x3_local(jacobian, inverse, determinant);
        ElementMetric& m = elem_metrics_[static_cast<std::size_t>(e)];
        m.abs_det = std::abs(determinant);
        for (int a = 0; a < 3; ++a)
        {
            for (int d = 0; d < 3; ++d) { m.inv_j[a][d] = inverse[a][d]; }
        }
        auto dot3 = [&](int a, int b) {
            return 0.5 * (inverse[a][0] * inverse[b][0] + inverse[a][1] * inverse[b][1] + inverse[a][2] * inverse[b][2]);
        };
        m.half_g[0] = dot3(0, 0);
        m.half_g[1] = dot3(0, 1);
        m.half_g[2] = dot3(0, 2);
        m.half_g[3] = dot3(1, 1);
        m.half_g[4] = dot3(1, 2);
        m.half_g[5] = dot3(2, 2);
    }
    const char* force_csr_env = std::getenv("ABACUS_STERNHEIMER_FE_CSR");
    const bool force_csr = (force_csr_env != nullptr && std::atoi(force_csr_env) != 0);
    matrix_free_ready_ = !force_csr && (num_elements_ > 0);
    // Precompute 3D basis values at all reference quadrature points once.
    std::vector<std::vector<double>> basis_at_quad(static_cast<std::size_t>(nq3),
                                                   std::vector<double>(static_cast<std::size_t>(local_size)));
    {
        std::size_t qidx = 0;
        for (int q3 = 0; q3 < qn; ++q3)
        {
            for (int q2 = 0; q2 < qn; ++q2)
            {
                for (int q1 = 0; q1 < qn; ++q1)
                {
                    const double xi[3] = {rule.point(q1), rule.point(q2), rule.point(q3)};
                    auto& bq = basis_at_quad[qidx];
                    for (int k3 = 0; k3 < p; ++k3)
                    {
                        const double v3 = basis.value(k3, xi[2]);
                        for (int k2 = 0; k2 < p; ++k2)
                        {
                            const double v2 = basis.value(k2, xi[1]);
                            for (int k1 = 0; k1 < p; ++k1)
                            {
                                const int index = k1 + p * (k2 + p * k3);
                                bq[static_cast<std::size_t>(index)] = basis.value(k1, xi[0]) * v2 * v3;
                            }
                        }
                    }
                    ++qidx;
                }
            }
        }
    }

    // ---------------------------------------------------------------- local
    if (local_potential != nullptr)
    {
        has_local_ = true;
        std::map<std::pair<int, int>, double> entries;
        std::vector<std::array<double, 3>> points(static_cast<std::size_t>(nq3));
        std::vector<double> weights(static_cast<std::size_t>(nq3));
        std::vector<double> point_values;
        std::vector<double> local_mat(static_cast<std::size_t>(local_size * local_size));

        for (int e = 0; e < mesh.num_elements(); ++e)
        {
            double origin[3];
            double jacobian[3][3];
            double determinant = 0.0;
            mesh.element_geometry(e, origin, jacobian, determinant);
            const double abs_det = std::abs(determinant);

            // Quadrature points of this element.
            std::size_t counter = 0;
            for (int q3 = 0; q3 < qn; ++q3)
            {
                for (int q2 = 0; q2 < qn; ++q2)
                {
                    for (int q1 = 0; q1 < qn; ++q1)
                    {
                        const double xi[3] = {rule.point(q1), rule.point(q2), rule.point(q3)};
                        std::array<double, 3>& x = points[counter];
                        for (int d = 0; d < 3; ++d)
                        {
                            x[d] = origin[d] + jacobian[d][0] * xi[0] + jacobian[d][1] * xi[1]
                                   + jacobian[d][2] * xi[2];
                        }
                        weights[counter] = rule.weight(q1) * rule.weight(q2) * rule.weight(q3) * abs_det;
                        ++counter;
                    }
                }
            }
            interpolate_sternheimer_fe_grid(*local_potential, points, point_values);

            // Save weighted local potential at quadrature points for matrix-free path.
            double* evw = &elem_vloc_w_[static_cast<std::size_t>(e) * static_cast<std::size_t>(nq3)];
            for (int q = 0; q < nq3; ++q)
            {
                evw[q] = weights[static_cast<std::size_t>(q)] * point_values[static_cast<std::size_t>(q)];
            }

            // Accumulate into a dense element-local matrix first (avoids nq3 * local^2 std::map lookups).
            std::fill(local_mat.begin(), local_mat.end(), 0.0);
            for (int q = 0; q < nq3; ++q)
            {
                const double wv = evw[q];
                const double* bq = basis_at_quad[static_cast<std::size_t>(q)].data();
                for (int i = 0; i < local_size; ++i)
                {
                    const double wvi = wv * bq[i];
                    double* row_ptr = &local_mat[static_cast<std::size_t>(i * local_size)];
                    for (int j = 0; j < local_size; ++j)
                    {
                        row_ptr[j] += wvi * bq[j];
                    }
                }
            }

            mesh.element_dofs(e, dofs);
            for (int i = 0; i < local_size; ++i)
            {
                const int gi = dofs[static_cast<std::size_t>(i)];
                const double* row_ptr = &local_mat[static_cast<std::size_t>(i * local_size)];
                for (int j = 0; j < local_size; ++j)
                {
                    entries[std::make_pair(gi, dofs[static_cast<std::size_t>(j)])] += row_ptr[j];
                }
            }
        }

        local_.rows = ndof_;
        local_.row_ptr.assign(static_cast<std::size_t>(ndof_) + 1, 0);
        for (const auto& entry: entries) { local_.row_ptr[static_cast<std::size_t>(entry.first.first) + 1] += 1; }
        for (int i = 0; i < ndof_; ++i) { local_.row_ptr[static_cast<std::size_t>(i) + 1] += local_.row_ptr[static_cast<std::size_t>(i)]; }
        local_.col.resize(entries.size());
        local_.val.resize(entries.size());
        std::size_t cursor = 0;
        for (const auto& entry: entries)
        {
            local_.col[cursor] = entry.first.second;
            local_.val[cursor] = entry.second;
            ++cursor;
        }
    }

    // Build merged real static operator values (0.5 * kinetic + local) if CSR
    // sparsity patterns match system_.overlap (always true for same-mesh FE).
    if (system_.kinetic.row_ptr == system_.overlap.row_ptr && system_.kinetic.col == system_.overlap.col
        && (!has_local_ || (local_.row_ptr == system_.overlap.row_ptr && local_.col == system_.overlap.col)))
    {
        const std::size_t nnz = system_.overlap.val.size();
        static_real_val_.resize(nnz);
        if (has_local_)
        {
            for (std::size_t p = 0; p < nnz; ++p)
            {
                static_real_val_[p] = 0.5 * system_.kinetic.val[p] + local_.val[p];
            }
        }
        else
        {
            for (std::size_t p = 0; p < nnz; ++p)
            {
                static_real_val_[p] = 0.5 * system_.kinetic.val[p];
            }
        }
        fused_csr_ready_ = true;
    }

    overlap_diag_.resize(static_cast<std::size_t>(ndof_), 0.0);
    kinetic_diag_.resize(static_cast<std::size_t>(ndof_), 0.0);
    local_diag_.assign(static_cast<std::size_t>(ndof_), 0.0);
    for (int i = 0; i < ndof_; ++i)
    {
        overlap_diag_[static_cast<std::size_t>(i)] = system_.overlap.at(i, i);
        kinetic_diag_[static_cast<std::size_t>(i)] = system_.kinetic.at(i, i);
        if (has_local_) { local_diag_[static_cast<std::size_t>(i)] = local_.at(i, i); }
    }

    // --------------------------------------------------------- coarse p=1
    if (order_ > 1 && num_elements_ > 0)
    {
        const int corner_k[2] = {0, order_};
        std::vector<int> corner_dofs;
        corner_dofs.reserve(static_cast<std::size_t>(num_elements_) * 8);
        for (int e = 0; e < num_elements_; ++e)
        {
            const int* edofs = &elem_dofs_[static_cast<std::size_t>(e) * static_cast<std::size_t>(local_size)];
            for (int c3 = 0; c3 < 2; ++c3)
            {
                for (int c2 = 0; c2 < 2; ++c2)
                {
                    for (int c1 = 0; c1 < 2; ++c1)
                    {
                        const int loc = corner_k[c1] + p * (corner_k[c2] + p * corner_k[c3]);
                        corner_dofs.push_back(edofs[loc]);
                    }
                }
            }
        }
        std::sort(corner_dofs.begin(), corner_dofs.end());
        corner_dofs.erase(std::unique(corner_dofs.begin(), corner_dofs.end()), corner_dofs.end());
        coarse_ndof_ = static_cast<int>(corner_dofs.size());

        std::vector<int> fine_to_coarse(static_cast<std::size_t>(ndof_), -1);
        for (int c = 0; c < coarse_ndof_; ++c) { fine_to_coarse[static_cast<std::size_t>(corner_dofs[static_cast<std::size_t>(c)])] = c; }

        // Prolongation P (coarse -> fine): exact trilinear nodal interpolation.
        prolong_idx_.assign(static_cast<std::size_t>(ndof_) * 8, 0);
        prolong_w_.assign(static_cast<std::size_t>(ndof_) * 8, 0.0);
        std::vector<char> fine_seen(static_cast<std::size_t>(ndof_), 0);
        const double inv_ord = 1.0 / static_cast<double>(order_);

        // Coarse p=1 basis values and reference gradients at the qn^3 quadrature points.
        std::vector<double> c_val(static_cast<std::size_t>(nq3) * 8, 0.0);
        std::vector<double> c_gx(static_cast<std::size_t>(nq3) * 8, 0.0);
        std::vector<double> c_gy(static_cast<std::size_t>(nq3) * 8, 0.0);
        std::vector<double> c_gz(static_cast<std::size_t>(nq3) * 8, 0.0);
        {
            std::size_t qidx = 0;
            for (int q3 = 0; q3 < qn; ++q3)
            {
                const double x3 = rule.point(q3);
                const double n3[2] = {1.0 - x3, x3};
                const double d3[2] = {-1.0, 1.0};
                for (int q2 = 0; q2 < qn; ++q2)
                {
                    const double x2 = rule.point(q2);
                    const double n2[2] = {1.0 - x2, x2};
                    const double d2[2] = {-1.0, 1.0};
                    for (int q1 = 0; q1 < qn; ++q1)
                    {
                        const double x1 = rule.point(q1);
                        const double n1[2] = {1.0 - x1, x1};
                        const double d1[2] = {-1.0, 1.0};
                        for (int c3 = 0; c3 < 2; ++c3)
                        {
                            for (int c2 = 0; c2 < 2; ++c2)
                            {
                                for (int c1 = 0; c1 < 2; ++c1)
                                {
                                    const int ci = c1 + 2 * (c2 + 2 * c3);
                                    c_val[qidx * 8 + static_cast<std::size_t>(ci)] = n1[c1] * n2[c2] * n3[c3];
                                    c_gx[qidx * 8 + static_cast<std::size_t>(ci)] = d1[c1] * n2[c2] * n3[c3];
                                    c_gy[qidx * 8 + static_cast<std::size_t>(ci)] = n1[c1] * d2[c2] * n3[c3];
                                    c_gz[qidx * 8 + static_cast<std::size_t>(ci)] = n1[c1] * n2[c2] * d3[c3];
                                }
                            }
                        }
                        ++qidx;
                    }
                }
            }
        }

        std::map<std::pair<int, int>, std::pair<double, double>> c_entries;
        coarse_k_diag_.assign(static_cast<std::size_t>(coarse_ndof_), 0.0);
        for (int e = 0; e < num_elements_; ++e)
        {
            const int* edofs = &elem_dofs_[static_cast<std::size_t>(e) * static_cast<std::size_t>(local_size)];
            int cdofs[8];
            for (int c3 = 0; c3 < 2; ++c3)
            {
                for (int c2 = 0; c2 < 2; ++c2)
                {
                    for (int c1 = 0; c1 < 2; ++c1)
                    {
                        const int ci = c1 + 2 * (c2 + 2 * c3);
                        const int loc = corner_k[c1] + p * (corner_k[c2] + p * corner_k[c3]);
                        cdofs[ci] = fine_to_coarse[static_cast<std::size_t>(edofs[loc])];
                    }
                }
            }
            for (int k3 = 0; k3 < p; ++k3)
            {
                const double zf = static_cast<double>(k3) * inv_ord;
                const double wz[2] = {1.0 - zf, zf};
                for (int k2 = 0; k2 < p; ++k2)
                {
                    const double yf = static_cast<double>(k2) * inv_ord;
                    const double wy[2] = {1.0 - yf, yf};
                    for (int k1 = 0; k1 < p; ++k1)
                    {
                        const int g = edofs[k1 + p * (k2 + p * k3)];
                        if (fine_seen[static_cast<std::size_t>(g)]) { continue; }
                        fine_seen[static_cast<std::size_t>(g)] = 1;
                        const double xf = static_cast<double>(k1) * inv_ord;
                        const double wx[2] = {1.0 - xf, xf};
                        int* pidx = &prolong_idx_[static_cast<std::size_t>(g) * 8];
                        double* pw = &prolong_w_[static_cast<std::size_t>(g) * 8];
                        for (int c3 = 0; c3 < 2; ++c3)
                        {
                            for (int c2 = 0; c2 < 2; ++c2)
                            {
                                for (int c1 = 0; c1 < 2; ++c1)
                                {
                                    const int ci = c1 + 2 * (c2 + 2 * c3);
                                    pidx[ci] = cdofs[ci];
                                    pw[ci] = wx[c1] * wy[c2] * wz[c3];
                                }
                            }
                        }
                    }
                }
            }

            const ElementMetric& m = elem_metrics_[static_cast<std::size_t>(e)];
            const double abs_det = m.abs_det;
            const double g00 = m.half_g[0], g01 = m.half_g[1], g02 = m.half_g[2];
            const double g11 = m.half_g[3], g12 = m.half_g[4], g22 = m.half_g[5];
            const double* evw = &elem_vloc_w_[static_cast<std::size_t>(e) * static_cast<std::size_t>(nq3)];
            double loc_h0[64] = {0.0};
            double loc_s[64] = {0.0};
            double loc_kdiag[8] = {0.0};
            for (int q = 0; q < nq3; ++q)
            {
                const double w_eff = w3d_[static_cast<std::size_t>(q)] * abs_det;
                const double wv = evw[q];
                const double* nv = &c_val[static_cast<std::size_t>(q) * 8];
                const double* gx = &c_gx[static_cast<std::size_t>(q) * 8];
                const double* gy = &c_gy[static_cast<std::size_t>(q) * 8];
                const double* gz = &c_gz[static_cast<std::size_t>(q) * 8];
                for (int i = 0; i < 8; ++i)
                {
                    const double mx = g00 * gx[i] + g01 * gy[i] + g02 * gz[i];
                    const double my = g01 * gx[i] + g11 * gy[i] + g12 * gz[i];
                    const double mz = g02 * gx[i] + g12 * gy[i] + g22 * gz[i];
                    loc_kdiag[i] += w_eff * (mx * gx[i] + my * gy[i] + mz * gz[i]);
                    for (int j = 0; j < 8; ++j)
                    {
                        const double k_ij = w_eff * (mx * gx[j] + my * gy[j] + mz * gz[j]);
                        const double nv_ij = nv[i] * nv[j];
                        loc_h0[i * 8 + j] += k_ij;
                        loc_s[i * 8 + j] += w_eff * nv_ij;
                    }
                }
            }
            for (int i = 0; i < 8; ++i)
            {
                coarse_k_diag_[static_cast<std::size_t>(cdofs[i])] += loc_kdiag[i];
                for (int j = 0; j < 8; ++j)
                {
                    auto& pair = c_entries[std::make_pair(cdofs[i], cdofs[j])];
                    pair.first += loc_h0[i * 8 + j];
                    pair.second += loc_s[i * 8 + j];
                }
            }
        }
        coarse_row_ptr_.assign(static_cast<std::size_t>(coarse_ndof_) + 1, 0);
        for (const auto& kv: c_entries) { coarse_row_ptr_[static_cast<std::size_t>(kv.first.first) + 1] += 1; }
        for (int i = 0; i < coarse_ndof_; ++i)
        {
            coarse_row_ptr_[static_cast<std::size_t>(i) + 1] += coarse_row_ptr_[static_cast<std::size_t>(i)];
        }
        coarse_col_.resize(c_entries.size());
        coarse_h0_val_.resize(c_entries.size());
        coarse_s_val_.resize(c_entries.size());
        coarse_h0_diag_.assign(static_cast<std::size_t>(coarse_ndof_), 0.0);
        coarse_s_diag_.assign(static_cast<std::size_t>(coarse_ndof_), 0.0);
        std::size_t cur = 0;
        for (const auto& kv: c_entries)
        {
            coarse_col_[cur] = kv.first.second;
            coarse_h0_val_[cur] = kv.second.first;
            coarse_s_val_[cur] = kv.second.second;
            if (kv.first.first == kv.first.second)
            {
                coarse_h0_diag_[static_cast<std::size_t>(kv.first.first)] = kv.second.first;
                coarse_s_diag_[static_cast<std::size_t>(kv.first.first)] = kv.second.second;
            }
            ++cur;
        }
    }

    // ------------------------------------------------------------- nonlocal
    if (atoms != nullptr)
    {
        source_atoms_ = *atoms;
        const double zero_k[3] = {0.0, 0.0, 0.0};
        rebuild_nonlocal_for_k(zero_k);
    }
}

void SternheimerFEHamiltonian::rebuild_nonlocal_for_k(const double k_cart[3])
{
    nonlocal_atoms_.clear();
    if (source_atoms_.empty())
    {
        nonlocal_is_complex_ = false;
        return;
    }
    const bool has_k = (std::abs(k_cart[0]) > 1e-14 || std::abs(k_cart[1]) > 1e-14 || std::abs(k_cart[2]) > 1e-14);
    nonlocal_is_complex_ = has_k;

    const int order = order_;
    const int p = p_;
    const int local_size = p * p * p;
    const LagrangeBasis1D basis(order);
    const GaussLegendre1D rule(qn_);
    const int nq3 = qn_ * qn_ * qn_;

    double cell[3][3];
    mesh_.cell(cell);
    std::vector<double> values(static_cast<std::size_t>(local_size));
    std::vector<int> dofs;
    std::vector<std::array<double, 3>> points(static_cast<std::size_t>(nq3));
    std::vector<double> weights(static_cast<std::size_t>(nq3));
    std::vector<double> channel_values_real;
    std::vector<Complex> channel_values_complex;
    std::vector<SternheimerFEProjectorChannel> channels;

    // Precompute 3D basis values at all quadrature points once.
    std::vector<std::vector<double>> basis_at_quad(static_cast<std::size_t>(nq3),
                                                   std::vector<double>(static_cast<std::size_t>(local_size)));
    {
        std::size_t qidx = 0;
        for (int q3 = 0; q3 < qn_; ++q3)
        {
            for (int q2 = 0; q2 < qn_; ++q2)
            {
                for (int q1 = 0; q1 < qn_; ++q1)
                {
                    const double xi[3] = {rule.point(q1), rule.point(q2), rule.point(q3)};
                    auto& bq = basis_at_quad[qidx++];
                    for (int k3 = 0; k3 < p; ++k3)
                    {
                        const double v3 = basis.value(k3, xi[2]);
                        for (int k2 = 0; k2 < p; ++k2)
                        {
                            const double v2 = basis.value(k2, xi[1]);
                            for (int k1 = 0; k1 < p; ++k1)
                            {
                                bq[static_cast<std::size_t>(k1 + p * (k2 + p * k3))] = basis.value(k1, xi[0]) * v2 * v3;
                            }
                        }
                    }
                }
            }
        }
    }

    for (const SternheimerFENonlocalAtom& atom: source_atoms_)
    {
        AtomNonlocal nonlocal;
        std::vector<std::map<int, double>> rows_real;
        std::vector<std::map<int, Complex>> rows_complex;

        for (int e = 0; e < mesh_.num_elements(); ++e)
        {
            double origin[3];
            double jacobian[3][3];
            double determinant = 0.0;
            mesh_.element_geometry(e, origin, jacobian, determinant);
            const double abs_det = std::abs(determinant);

            std::size_t counter = 0;
            for (int q3 = 0; q3 < qn_; ++q3)
            {
                for (int q2 = 0; q2 < qn_; ++q2)
                {
                    for (int q1 = 0; q1 < qn_; ++q1)
                    {
                        const double xi[3] = {rule.point(q1), rule.point(q2), rule.point(q3)};
                        std::array<double, 3>& x = points[counter];
                        for (int d = 0; d < 3; ++d)
                        {
                            x[d] = origin[d] + jacobian[d][0] * xi[0] + jacobian[d][1] * xi[1]
                                   + jacobian[d][2] * xi[2];
                        }
                        weights[counter] = rule.weight(q1) * rule.weight(q2) * rule.weight(q3) * abs_det;
                        ++counter;
                    }
                }
            }

            if (!has_k)
            {
                evaluate_sternheimer_fe_projectors(atom.set, atom.center, cell, mesh_.periodic_x(),
                                                   mesh_.periodic_y(), mesh_.periodic_z(), points,
                                                   channel_values_real, channels);
            }
            else
            {
                evaluate_sternheimer_fe_projectors_bloch(atom.set, atom.center, cell, mesh_.periodic_x(),
                                                         mesh_.periodic_y(), mesh_.periodic_z(), k_cart,
                                                         points, channel_values_complex, channels);
            }
            if (nonlocal.channels.empty())
            {
                nonlocal.channels = channels;
                if (!has_k) { rows_real.assign(channels.size(), std::map<int, double>()); }
                else { rows_complex.assign(channels.size(), std::map<int, Complex>()); }
            }
            else if (nonlocal.channels.size() != channels.size())
            {
                throw std::runtime_error("FE nonlocal channel count changed between elements.");
            }

            mesh_.element_dofs(e, dofs);
            for (int q = 0; q < nq3; ++q)
            {
                const double* bq = basis_at_quad[static_cast<std::size_t>(q)].data();
                if (!has_k)
                {
                    for (std::size_t c = 0; c < channels.size(); ++c)
                    {
                        const double beta = channel_values_real[c * points.size() + static_cast<std::size_t>(q)];
                        if (std::abs(beta) < 1e-16) { continue; }
                        const double wbeta = weights[static_cast<std::size_t>(q)] * beta;
                        for (int i = 0; i < local_size; ++i)
                        {
                            const double vi = bq[i];
                            if (vi == 0.0) { continue; }
                            rows_real[c][dofs[static_cast<std::size_t>(i)]] += wbeta * vi;
                        }
                    }
                }
                else
                {
                    for (std::size_t c = 0; c < channels.size(); ++c)
                    {
                        const Complex beta = channel_values_complex[c * points.size() + static_cast<std::size_t>(q)];
                        if (std::abs(beta) < 1e-16) { continue; }
                        const Complex wbeta = weights[static_cast<std::size_t>(q)] * beta;
                        for (int i = 0; i < local_size; ++i)
                        {
                            const double vi = bq[i];
                            if (vi == 0.0) { continue; }
                            rows_complex[c][dofs[static_cast<std::size_t>(i)]] += wbeta * vi;
                        }
                    }
                }
            }
        }

        nonlocal.rows.resize(channels.size());
        for (std::size_t c = 0; c < channels.size(); ++c)
        {
            if (!has_k)
            {
                nonlocal.rows[c].indices.reserve(rows_real[c].size());
                nonlocal.rows[c].values.reserve(rows_real[c].size());
                for (const auto& entry: rows_real[c])
                {
                    nonlocal.rows[c].indices.push_back(entry.first);
                    nonlocal.rows[c].values.push_back(entry.second);
                }
            }
            else
            {
                nonlocal.rows[c].indices.reserve(rows_complex[c].size());
                nonlocal.rows[c].values_c.reserve(rows_complex[c].size());
                for (const auto& entry: rows_complex[c])
                {
                    nonlocal.rows[c].indices.push_back(entry.first);
                    nonlocal.rows[c].values_c.push_back(entry.second);
                }
            }
        }
        nonlocal.d_matrix.assign(channels.size(), std::vector<double>(channels.size(), 0.0));
        for (std::size_t c = 0; c < channels.size(); ++c)
        {
            for (std::size_t c2 = 0; c2 < channels.size(); ++c2)
            {
                if (channels[c].m != channels[c2].m) { continue; }
                nonlocal.d_matrix[c][c2]
                    = atom.d_matrix[static_cast<std::size_t>(channels[c].radial_index)]
                                   [static_cast<std::size_t>(channels[c2].radial_index)];
            }
        }
        nonlocal_atoms_.push_back(std::move(nonlocal));
    }
}

void SternheimerFEHamiltonian::apply_local(const std::vector<Complex>& x, std::vector<Complex>& y) const
{
    if (!has_local_) { throw std::runtime_error("FE Hamiltonian has no local potential matrix."); }
    y.assign(static_cast<std::size_t>(ndof_), Complex(0.0, 0.0));
    for (int i = 0; i < ndof_; ++i)
    {
        Complex sum(0.0, 0.0);
        for (int p = local_.row_ptr[static_cast<std::size_t>(i)];
             p < local_.row_ptr[static_cast<std::size_t>(i) + 1]; ++p)
        {
            sum += local_.val[static_cast<std::size_t>(p)]
                   * x[static_cast<std::size_t>(local_.col[static_cast<std::size_t>(p)])];
        }
        y[static_cast<std::size_t>(i)] = sum;
    }
}

void SternheimerFEHamiltonian::add_nonlocal(const std::vector<Complex>& x, std::vector<Complex>& y) const
{
    for (const AtomNonlocal& atom: nonlocal_atoms_)
    {
        const int nchannel = static_cast<int>(atom.rows.size());
        Complex proj_stack[64]; std::vector<Complex> proj_heap; Complex* projected = (nchannel <= 64) ? proj_stack : (proj_heap.assign(static_cast<std::size_t>(nchannel), Complex(0.0, 0.0)), proj_heap.data());
        if (!nonlocal_is_complex_)
        {
            for (int c = 0; c < nchannel; ++c)
            {
                Complex sum(0.0, 0.0);
                const SparseChannel& row = atom.rows[static_cast<std::size_t>(c)];
                for (std::size_t k = 0; k < row.indices.size(); ++k)
                {
                    sum += row.values[k] * x[static_cast<std::size_t>(row.indices[k])];
                }
                projected[static_cast<std::size_t>(c)] = sum;
            }
        }
        else
        {
            for (int c = 0; c < nchannel; ++c)
            {
                Complex sum(0.0, 0.0);
                const SparseChannel& row = atom.rows[static_cast<std::size_t>(c)];
                for (std::size_t k = 0; k < row.indices.size(); ++k)
                {
                    sum += std::conj(row.values_c[k]) * x[static_cast<std::size_t>(row.indices[k])];
                }
                projected[static_cast<std::size_t>(c)] = sum;
            }
        }
        // Combine through the channel-resolved D matrix, then scatter.
        Complex comb_stack[64]; std::vector<Complex> comb_heap; Complex* combined = (nchannel <= 64) ? comb_stack : (comb_heap.assign(static_cast<std::size_t>(nchannel), Complex(0.0, 0.0)), comb_heap.data());
        for (int c2 = 0; c2 < nchannel; ++c2)
        {
            Complex sum(0.0, 0.0);
            for (int c = 0; c < nchannel; ++c)
            {
                const double d = atom.d_matrix[static_cast<std::size_t>(c)][static_cast<std::size_t>(c2)];
                if (d != 0.0) { sum += d * projected[static_cast<std::size_t>(c)]; }
            }
            combined[static_cast<std::size_t>(c2)] = sum;
        }
        if (!nonlocal_is_complex_)
        {
            for (int c2 = 0; c2 < nchannel; ++c2)
            {
                const SparseChannel& row = atom.rows[static_cast<std::size_t>(c2)];
                for (std::size_t k = 0; k < row.indices.size(); ++k)
                {
                    y[static_cast<std::size_t>(row.indices[k])] += row.values[k] * combined[static_cast<std::size_t>(c2)];
                }
            }
        }
        else
        {
            for (int c2 = 0; c2 < nchannel; ++c2)
            {
                const SparseChannel& row = atom.rows[static_cast<std::size_t>(c2)];
                for (std::size_t k = 0; k < row.indices.size(); ++k)
                {
                    y[static_cast<std::size_t>(row.indices[k])] += row.values_c[k] * combined[static_cast<std::size_t>(c2)];
                }
            }
        }
    }
}

void SternheimerFEHamiltonian::apply_shifted_matrix_free(const double k[3], Complex shift_s,
                                                         const std::vector<Complex>& x,
                                                         std::vector<Complex>& y) const
{
    y.assign(static_cast<std::size_t>(ndof_), Complex(0.0, 0.0));
    const int p = p_;
    const int qn = qn_;
    const int p2 = p * p;
    const int p3 = p2 * p;
    const int q2 = qn * qn;
    const int q3 = q2 * qn;
    const double k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
    const Complex eff_s = shift_s + Complex(0.5 * k2, 0.0);
    const bool has_k = (k[0] != 0.0 || k[1] != 0.0 || k[2] != 0.0);
    const double* b1d = b1d_.data();
    const double* d1d = d1d_.data();
    const double* w3d = w3d_.data();
    const Complex* x_ptr = x.data();
    Complex* y_ptr = y.data();

    // Stack scratch buffers for the standard p <= 5, qn <= 5 path (zero heap alloc).
    constexpr int kMaxStack = 125;
    const bool use_stack = (p3 <= kMaxStack && q3 <= kMaxStack && qn * p2 <= kMaxStack && q2 * p <= kMaxStack);
    std::vector<Complex> heap_buf;
    Complex stack_buf[11 * kMaxStack];
    const int stride = std::max({p3, q3, qn * p2, q2 * p});
    Complex* base_ptr = stack_buf;
    if (!use_stack)
    {
        heap_buf.resize(static_cast<std::size_t>(11 * stride));
        base_ptr = heap_buf.data();
    }
    Complex* u = base_ptr;
    Complex* t1 = u + stride;
    Complex* d1 = t1 + stride;
    Complex* t2 = d1 + stride;
    Complex* gx2 = t2 + stride;
    Complex* gy2 = gx2 + stride;
    Complex* uq = gy2 + stride;
    Complex* gx = uq + stride;
    Complex* gy = gx + stride;
    Complex* gz = gy + stride;
    Complex* a3 = gz + stride;
    // Reuse t1, d1, t2, gx2 as adjoint scratch buffers.
    Complex* bx3 = t1;
    Complex* by3 = d1;
    Complex* a2 = t2;
    Complex* bx2 = gx2;

    for (int e = 0; e < num_elements_; ++e)
    {
        const int* edofs = &elem_dofs_[static_cast<std::size_t>(e) * static_cast<std::size_t>(p3)];
        for (int idx = 0; idx < p3; ++idx) { u[idx] = x_ptr[edofs[idx]]; }

        // Forward Stage 1: k1 -> q1 (shape [qn, p, p]).
        for (int k3 = 0; k3 < p; ++k3)
        {
            for (int k2 = 0; k2 < p; ++k2)
            {
                const Complex* u_row = &u[p * (k2 + p * k3)];
                const int out_base = qn * (k2 + p * k3);
                for (int i1 = 0; i1 < qn; ++i1)
                {
                    const double* br = &b1d[i1 * p];
                    const double* dr = &d1d[i1 * p];
                    Complex s_val(0.0, 0.0);
                    Complex s_der(0.0, 0.0);
                    for (int k1 = 0; k1 < p; ++k1)
                    {
                        const Complex uk = u_row[k1];
                        s_val += br[k1] * uk;
                        s_der += dr[k1] * uk;
                    }
                    t1[out_base + i1] = s_val;
                    d1[out_base + i1] = s_der;
                }
            }
        }

        // Forward Stage 2: k2 -> q2 (shape [qn, qn, p]).
        for (int k3 = 0; k3 < p; ++k3)
        {
            for (int i2 = 0; i2 < qn; ++i2)
            {
                const double* br = &b1d[i2 * p];
                const double* dr = &d1d[i2 * p];
                const int out_base = qn * (i2 + qn * k3);
                for (int i1 = 0; i1 < qn; ++i1)
                {
                    Complex sv(0.0, 0.0), sgx(0.0, 0.0), sgy(0.0, 0.0);
                    for (int k2 = 0; k2 < p; ++k2)
                    {
                        const int in_idx = i1 + qn * (k2 + p * k3);
                        const Complex tv = t1[in_idx];
                        const Complex dv = d1[in_idx];
                        const double bk = br[k2];
                        sv += bk * tv;
                        sgx += bk * dv;
                        sgy += dr[k2] * tv;
                    }
                    t2[out_base + i1] = sv;
                    gx2[out_base + i1] = sgx;
                    gy2[out_base + i1] = sgy;
                }
            }
        }

        // Forward Stage 3: k3 -> q3 (shape [qn, qn, qn]).
        for (int i3 = 0; i3 < qn; ++i3)
        {
            const double* br = &b1d[i3 * p];
            const double* dr = &d1d[i3 * p];
            for (int i2 = 0; i2 < qn; ++i2)
            {
                const int out_base = qn * (i2 + qn * i3);
                for (int i1 = 0; i1 < qn; ++i1)
                {
                    Complex sv(0.0, 0.0), sgx(0.0, 0.0), sgy(0.0, 0.0), sgz(0.0, 0.0);
                    for (int k3 = 0; k3 < p; ++k3)
                    {
                        const int in_idx = i1 + qn * (i2 + qn * k3);
                        const Complex tv = t2[in_idx];
                        const double bk = br[k3];
                        sv += bk * tv;
                        sgx += bk * gx2[in_idx];
                        sgy += bk * gy2[in_idx];
                        sgz += dr[k3] * tv;
                    }
                    uq[out_base + i1] = sv;
                    gx[out_base + i1] = sgx;
                    gy[out_base + i1] = sgy;
                    gz[out_base + i1] = sgz;
                }
            }
        }

        // Pointwise physics at quadrature points.
        const ElementMetric& m = elem_metrics_[static_cast<std::size_t>(e)];
        const double abs_det = m.abs_det;
        const double g00 = m.half_g[0], g01 = m.half_g[1], g02 = m.half_g[2];
        const double g11 = m.half_g[3], g12 = m.half_g[4], g22 = m.half_g[5];
        const double* evw = &elem_vloc_w_[static_cast<std::size_t>(e) * static_cast<std::size_t>(q3)];

        if (!has_k)
        {
            for (int q = 0; q < q3; ++q)
            {
                const double w_eff = w3d[q] * abs_det;
                const Complex ux = gx[q];
                const Complex uy = gy[q];
                const Complex uz = gz[q];
                uq[q] = (evw[q] + eff_s * w_eff) * uq[q];
                gx[q] = w_eff * (g00 * ux + g01 * uy + g02 * uz);
                gy[q] = w_eff * (g01 * ux + g11 * uy + g12 * uz);
                gz[q] = w_eff * (g02 * ux + g12 * uy + g22 * uz);
            }
        }
        else
        {
            Complex ik_ref[3];
            for (int a = 0; a < 3; ++a)
            {
                const double kj = k[0] * m.inv_j[a][0] + k[1] * m.inv_j[a][1] + k[2] * m.inv_j[a][2];
                ik_ref[a] = Complex(0.0, 0.5 * kj);
            }
            for (int q = 0; q < q3; ++q)
            {
                const double w_eff = w3d[q] * abs_det;
                const Complex uv = uq[q];
                const Complex ux = gx[q];
                const Complex uy = gy[q];
                const Complex uz = gz[q];
                uq[q] = (evw[q] + eff_s * w_eff) * uv - w_eff * (ik_ref[0] * ux + ik_ref[1] * uy + ik_ref[2] * uz);
                gx[q] = w_eff * (g00 * ux + g01 * uy + g02 * uz + ik_ref[0] * uv);
                gy[q] = w_eff * (g01 * ux + g11 * uy + g12 * uz + ik_ref[1] * uv);
                gz[q] = w_eff * (g02 * ux + g12 * uy + g22 * uz + ik_ref[2] * uv);
            }
        }

        // Adjoint Stage 3T: q3 -> k3 (shape [qn, qn, p]).
        for (int k3 = 0; k3 < p; ++k3)
        {
            for (int i2 = 0; i2 < qn; ++i2)
            {
                const int out_base = qn * (i2 + qn * k3);
                for (int i1 = 0; i1 < qn; ++i1)
                {
                    Complex sa(0.0, 0.0), sbx(0.0, 0.0), sby(0.0, 0.0);
                    for (int i3 = 0; i3 < qn; ++i3)
                    {
                        const int in_idx = i1 + qn * (i2 + qn * i3);
                        const double bk = b1d[i3 * p + k3];
                        const double dk = d1d[i3 * p + k3];
                        sa += bk * uq[in_idx] + dk * gz[in_idx];
                        sbx += bk * gx[in_idx];
                        sby += bk * gy[in_idx];
                    }
                    a3[out_base + i1] = sa;
                    bx3[out_base + i1] = sbx;
                    by3[out_base + i1] = sby;
                }
            }
        }

        // Adjoint Stage 2T: q2 -> k2 (shape [qn, p, p]).
        for (int k3 = 0; k3 < p; ++k3)
        {
            for (int k2 = 0; k2 < p; ++k2)
            {
                const int out_base = qn * (k2 + p * k3);
                for (int i1 = 0; i1 < qn; ++i1)
                {
                    Complex sa(0.0, 0.0), sbx(0.0, 0.0);
                    for (int i2 = 0; i2 < qn; ++i2)
                    {
                        const int in_idx = i1 + qn * (i2 + qn * k3);
                        const double bk = b1d[i2 * p + k2];
                        const double dk = d1d[i2 * p + k2];
                        sa += bk * a3[in_idx] + dk * by3[in_idx];
                        sbx += bk * bx3[in_idx];
                    }
                    a2[out_base + i1] = sa;
                    bx2[out_base + i1] = sbx;
                }
            }
        }

        // Adjoint Stage 1T: q1 -> k1 (shape [p, p, p]) and scatter-add.
        for (int k3 = 0; k3 < p; ++k3)
        {
            for (int k2 = 0; k2 < p; ++k2)
            {
                const int in_base = qn * (k2 + p * k3);
                const int dof_base = p * (k2 + p * k3);
                for (int k1 = 0; k1 < p; ++k1)
                {
                    Complex sum(0.0, 0.0);
                    for (int i1 = 0; i1 < qn; ++i1)
                    {
                        sum += b1d[i1 * p + k1] * a2[in_base + i1] + d1d[i1 * p + k1] * bx2[in_base + i1];
                    }
                    y_ptr[edofs[dof_base + k1]] += sum;
                }
            }
        }
    }
    add_nonlocal(x, y);
}

void SternheimerFEHamiltonian::apply_shifted(const double k[3], Complex shift_s,
                                             const std::vector<Complex>& x,
                                             std::vector<Complex>& y) const
{
    if (static_cast<int>(x.size()) != ndof_)
    {
        throw std::invalid_argument("FE Hamiltonian apply_shifted dimension mismatch.");
    }
    if (matrix_free_ready_)
    {
        apply_shifted_matrix_free(k, shift_s, x, y);
        return;
    }
    y.resize(static_cast<std::size_t>(ndof_));
    if (fused_csr_ready_)
    {
        const double k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
        const Complex eff_s = shift_s + Complex(0.5 * k2, 0.0);
        const auto& row_ptr = system_.overlap.row_ptr;
        const auto& col = system_.overlap.col;
        const auto& s_val = system_.overlap.val;
        const auto& h0_val = static_real_val_;
        const Complex* x_ptr = x.data();
        Complex* y_ptr = y.data();
        const bool nonzero_s = (eff_s.real() != 0.0 || eff_s.imag() != 0.0);
        if (nonzero_s)
        {
            for (int i = 0; i < ndof_; ++i)
            {
                Complex sum(0.0, 0.0);
                const int p_end = row_ptr[static_cast<std::size_t>(i) + 1];
                for (int p = row_ptr[static_cast<std::size_t>(i)]; p < p_end; ++p)
                {
                    sum += (h0_val[static_cast<std::size_t>(p)] + eff_s * s_val[static_cast<std::size_t>(p)])
                           * x_ptr[col[static_cast<std::size_t>(p)]];
                }
                y_ptr[i] = sum;
            }
        }
        else
        {
            for (int i = 0; i < ndof_; ++i)
            {
                Complex sum(0.0, 0.0);
                const int p_end = row_ptr[static_cast<std::size_t>(i) + 1];
                for (int p = row_ptr[static_cast<std::size_t>(i)]; p < p_end; ++p)
                {
                    sum += h0_val[static_cast<std::size_t>(p)] * x_ptr[col[static_cast<std::size_t>(p)]];
                }
                y_ptr[i] = sum;
            }
        }

        // Bloch i k.(D^T - D) x (skipped at Gamma).
        for (int d = 0; d < 3; ++d)
        {
            if (k[d] == 0.0) { continue; }
            const SternheimerFESparseMatrix& dmat = system_.derivative[d];
            const Complex half_ik(0.0, 0.5 * k[d]);
            for (int i = 0; i < ndof_; ++i)
            {
                Complex sum(0.0, 0.0);
                const int p_end = dmat.row_ptr[static_cast<std::size_t>(i) + 1];
                for (int p = dmat.row_ptr[static_cast<std::size_t>(i)]; p < p_end; ++p)
                {
                    sum += dmat.val[static_cast<std::size_t>(p)] * x_ptr[dmat.col[static_cast<std::size_t>(p)]];
                }
                y_ptr[i] -= half_ik * sum;
            }
            for (int i = 0; i < ndof_; ++i)
            {
                const Complex xi = half_ik * x_ptr[i];
                const int p_end = dmat.row_ptr[static_cast<std::size_t>(i) + 1];
                for (int p = dmat.row_ptr[static_cast<std::size_t>(i)]; p < p_end; ++p)
                {
                    y_ptr[dmat.col[static_cast<std::size_t>(p)]] += dmat.val[static_cast<std::size_t>(p)] * xi;
                }
            }
        }
        add_nonlocal(x, y);
        return;
    }

    y.assign(static_cast<std::size_t>(ndof_), Complex(0.0, 0.0));
    apply_sternheimer_fe_bloch_hamiltonian(system_, k, x, y);
    if (has_local_)
    {
        std::vector<Complex> local_part;
        apply_local(x, local_part);
        for (int i = 0; i < ndof_; ++i) { y[static_cast<std::size_t>(i)] += local_part[static_cast<std::size_t>(i)]; }
    }
    if (shift_s.real() != 0.0 || shift_s.imag() != 0.0)
    {
        std::vector<Complex> sx(static_cast<std::size_t>(ndof_));
        apply_sternheimer_fe_overlap(system_, x, sx);
        for (int i = 0; i < ndof_; ++i) { y[static_cast<std::size_t>(i)] += shift_s * sx[static_cast<std::size_t>(i)]; }
    }
    add_nonlocal(x, y);
}

void SternheimerFEHamiltonian::apply(const double k[3], const std::vector<Complex>& x,
                                     std::vector<Complex>& y) const
{
    apply_shifted(k, Complex(0.0, 0.0), x, y);
}

void SternheimerFEHamiltonian::add_coarse_p1_correction(Complex eff_s, const std::vector<Complex>& r,
                                                        std::vector<Complex>& z, int max_coarse_iters,
                                                        double coarse_tol) const
{
    if (coarse_ndof_ <= 0) { return; }
    const int nc = coarse_ndof_;
    // Restrict: rc = P^T r.
    std::vector<Complex> rc(static_cast<std::size_t>(nc), Complex(0.0, 0.0));
    const int* pidx = prolong_idx_.data();
    const double* pw = prolong_w_.data();
    const Complex* r_ptr = r.data();
    for (int g = 0; g < ndof_; ++g)
    {
        const Complex rg = r_ptr[g];
        const int base = g * 8;
        for (int c = 0; c < 8; ++c)
        {
            rc[static_cast<std::size_t>(pidx[base + c])] += pw[base + c] * rg;
        }
    }
    double rcnorm2 = 0.0;
    for (int i = 0; i < nc; ++i) { rcnorm2 += std::norm(rc[static_cast<std::size_t>(i)]); }
    const double rcnorm = std::sqrt(rcnorm2);
    if (rcnorm == 0.0) { return; }

    // Floored Jacobi inverse diagonal on the coarse p=1 operator.
    std::vector<Complex> inv_d(static_cast<std::size_t>(nc));
    const double abs_eff_s = std::abs(eff_s);
    for (int i = 0; i < nc; ++i)
    {
        Complex d = coarse_h0_diag_[static_cast<std::size_t>(i)] + eff_s * coarse_s_diag_[static_cast<std::size_t>(i)];
        const double scale = std::max(std::abs(coarse_k_diag_[static_cast<std::size_t>(i)])
                                          + abs_eff_s * std::abs(coarse_s_diag_[static_cast<std::size_t>(i)]),
                                      1e-30);
        const double floor = 1.0e-2 * scale;
        if (std::abs(d) < floor) { d = Complex(floor, 0.0); }
        inv_d[static_cast<std::size_t>(i)] = Complex(1.0, 0.0) / d;
    }

    // Complex-symmetric Jacobi-preconditioned COCG on the tiny coarse p=1 mesh.
    std::vector<Complex> xc(static_cast<std::size_t>(nc), Complex(0.0, 0.0));
    std::vector<Complex> zc(static_cast<std::size_t>(nc));
    std::vector<Complex> pc(static_cast<std::size_t>(nc));
    std::vector<Complex> ap(static_cast<std::size_t>(nc));
    Complex rho(0.0, 0.0);
    for (int i = 0; i < nc; ++i)
    {
        zc[static_cast<std::size_t>(i)] = inv_d[static_cast<std::size_t>(i)] * rc[static_cast<std::size_t>(i)];
        pc[static_cast<std::size_t>(i)] = zc[static_cast<std::size_t>(i)];
        rho += rc[static_cast<std::size_t>(i)] * zc[static_cast<std::size_t>(i)];
    }
    const int* row_ptr = coarse_row_ptr_.data();
    const int* col = coarse_col_.data();
    const double* h0_val = coarse_h0_val_.data();
    const double* s_val = coarse_s_val_.data();
    const double tol_abs = coarse_tol * rcnorm;
    for (int it = 0; it < max_coarse_iters; ++it)
    {
        Complex denom(0.0, 0.0);
        for (int i = 0; i < nc; ++i)
        {
            Complex sum(0.0, 0.0);
            const int pend = row_ptr[i + 1];
            for (int q = row_ptr[i]; q < pend; ++q)
            {
                sum += (h0_val[q] + eff_s * s_val[q]) * pc[static_cast<std::size_t>(col[q])];
            }
            ap[static_cast<std::size_t>(i)] = sum;
            denom += pc[static_cast<std::size_t>(i)] * sum;
        }
        if (std::abs(denom) <= 1e-30) { break; }
        const Complex alpha = rho / denom;
        double res2 = 0.0;
        for (int i = 0; i < nc; ++i)
        {
            xc[static_cast<std::size_t>(i)] += alpha * pc[static_cast<std::size_t>(i)];
            rc[static_cast<std::size_t>(i)] -= alpha * ap[static_cast<std::size_t>(i)];
            res2 += std::norm(rc[static_cast<std::size_t>(i)]);
        }
        if (std::sqrt(res2) <= tol_abs) { break; }
        Complex rho_new(0.0, 0.0);
        for (int i = 0; i < nc; ++i)
        {
            const Complex zi = inv_d[static_cast<std::size_t>(i)] * rc[static_cast<std::size_t>(i)];
            zc[static_cast<std::size_t>(i)] = zi;
            rho_new += rc[static_cast<std::size_t>(i)] * zi;
        }
        if (std::abs(rho) <= 1e-30) { break; }
        const Complex beta = rho_new / rho;
        rho = rho_new;
        for (int i = 0; i < nc; ++i)
        {
            pc[static_cast<std::size_t>(i)] = zc[static_cast<std::size_t>(i)] + beta * pc[static_cast<std::size_t>(i)];
        }
    }

    // Prolongate and add: z += P xc.
    Complex* z_ptr = z.data();
    const Complex* xc_ptr = xc.data();
    for (int g = 0; g < ndof_; ++g)
    {
        const int base = g * 8;
        Complex sum(0.0, 0.0);
        for (int c = 0; c < 8; ++c) { sum += pw[base + c] * xc_ptr[pidx[base + c]]; }
        z_ptr[g] += sum;
    }
}

std::vector<double> SternheimerFEHamiltonian::nonlocal_channel_sums() const
{
    std::vector<double> sums;
    for (const AtomNonlocal& atom: nonlocal_atoms_)
    {
        for (const SparseChannel& row: atom.rows)
        {
            double sum = 0.0;
            for (double value: row.values) { sum += value; }
            sums.push_back(sum);
        }
    }
    return sums;
}

} // namespace fe
} // namespace ModuleRI
