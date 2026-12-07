#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_transfer.h"
#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_basis.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace ModuleRI
{
namespace fe
{

namespace
{

void invert3x3(const double matrix[3][3], double inverse[3][3])
{
    const double det = matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
                       - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
                       + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0]);
    if (std::abs(det) < 1e-300) { throw std::runtime_error("FE transfer cell is singular."); }
    const double inv_det = 1.0 / det;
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

// Four-point Lagrange weights at x in [1,2), nodes 0,1,2,3.
void lagrange4(double x, double w[4])
{
    const double dx[4] = {x, x - 1.0, x - 2.0, x - 3.0};
    for (int k = 0; k < 4; ++k)
    {
        double w_k = 1.0;
        for (int m = 0; m < 4; ++m)
        {
            if (m == k) { continue; }
            w_k *= dx[m] / (static_cast<double>(k) - static_cast<double>(m));
        }
        w[k] = w_k;
    }
}

int wrap_index(int index, int size)
{
    return ((index % size) + size) % size;
}

// Four-point radial interpolation (linear clamping outside the table).
double interpolate_radial(const std::vector<double>& grid, const std::vector<double>& values, double r)
{
    const int n = static_cast<int>(grid.size());
    if (n < 2) { return 0.0; }
    if (r > grid.back()) { return 0.0; }
    if (r <= grid.front()) { return values.front(); }
    // Binary search for the interval.
    int lo = 0, hi = n - 1;
    while (hi - lo > 1)
    {
        const int mid = (lo + hi) / 2;
        if (grid[static_cast<std::size_t>(mid)] <= r) { lo = mid; }
        else { hi = mid; }
    }
    const double dx = grid[static_cast<std::size_t>(lo) + 1] - grid[static_cast<std::size_t>(lo)];
    if (dx <= 0.0) { return values[static_cast<std::size_t>(lo)]; }
    // Unit-spaced stencil around the interval start; clamp at the table ends.
    const int first = std::max(0, lo - 1);
    const int last = std::min(n - 1, first + 3);
    const int span = last - first + 1;
    double result = 0.0;
    for (int i = 0; i < span; ++i)
    {
        const int idx = first + i;
        double w = 1.0;
        for (int j = 0; j < span; ++j)
        {
            if (j == i) { continue; }
            const double xi = r - grid[static_cast<std::size_t>(first + i)];
            const double xj = r - grid[static_cast<std::size_t>(first + j)];
            w *= xj / (xi - xj) * -1.0;
        }
        result += w * values[static_cast<std::size_t>(idx)];
    }
    return result;
}

} // namespace

void interpolate_sternheimer_fe_grid(const SternheimerFEGridFunction& function,
                                     const std::vector<std::array<double, 3>>& points,
                                     std::vector<double>& values_at_points)
{
    const int n0 = function.dims[0];
    const int n1 = function.dims[1];
    const int n2 = function.dims[2];
    if (n0 < 4 || n1 < 4 || n2 < 4)
    {
        throw std::invalid_argument("FE grid interpolation needs at least 4 points per direction.");
    }
    if (static_cast<int>(function.values.size()) != n0 * n1 * n2)
    {
        throw std::invalid_argument("FE grid interpolation: value count does not match dims.");
    }
    double inverse[3][3];
    invert3x3(function.cell, inverse);

    values_at_points.assign(points.size(), 0.0);
    for (std::size_t q = 0; q < points.size(); ++q)
    {
        const std::array<double, 3>& r = points[q];
        // Fractional coordinates s = A^{-1} r with A columns = cell vectors.
        double s[3];
        for (int d = 0; d < 3; ++d)
        {
            s[d] = inverse[d][0] * r[0] + inverse[d][1] * r[1] + inverse[d][2] * r[2];
            s[d] -= std::floor(s[d]);
        }
        const double g[3] = {s[0] * n0, s[1] * n1, s[2] * n2};
        int first[3];
        double w[3][4];
        for (int d = 0; d < 3; ++d)
        {
            const int base = static_cast<int>(std::floor(g[d]));
            first[d] = base - 1;
            const double t = g[d] - static_cast<double>(first[d]); // in [1,2)
            lagrange4(t, w[d]);
        }
        double sum = 0.0;
        for (int k2 = 0; k2 < 4; ++k2)
        {
            const int i2 = wrap_index(first[2] + k2, n2);
            for (int k1 = 0; k1 < 4; ++k1)
            {
                const int i1 = wrap_index(first[1] + k1, n1);
                for (int k0 = 0; k0 < 4; ++k0)
                {
                    const int i0 = wrap_index(first[0] + k0, n0);
                    const std::size_t index
                        = function.z_fastest
                              ? (static_cast<std::size_t>(i2)
                                 + static_cast<std::size_t>(n2)
                                       * (static_cast<std::size_t>(i1)
                                          + static_cast<std::size_t>(n1) * static_cast<std::size_t>(i0)))
                              : (static_cast<std::size_t>(i0)
                                 + static_cast<std::size_t>(n0)
                                       * (static_cast<std::size_t>(i1)
                                          + static_cast<std::size_t>(n1) * static_cast<std::size_t>(i2)));
                    sum += w[0][k0] * w[1][k1] * w[2][k2] * function.values[index];
                }
            }
        }
        values_at_points[q] = sum;
    }
}

void project_sternheimer_fe_grid_function(const SternheimerFEMesh& mesh,
                                          const SternheimerFEGridFunction& real_part,
                                          const SternheimerFEGridFunction* imaginary_part,
                                          int quadrature_points,
                                          std::vector<std::complex<double>>& rhs)
{
    const int order = mesh.order();
    const int p = order + 1;
    const int local = p * p * p;
    const LagrangeBasis1D basis(order);
    const GaussLegendre1D rule(quadrature_points);

    rhs.assign(static_cast<std::size_t>(mesh.ndof()), std::complex<double>(0.0, 0.0));
    std::vector<double> values(static_cast<std::size_t>(local));
    std::vector<std::array<double, 3>> points(static_cast<std::size_t>(rule.size() * rule.size() * rule.size()));
    std::vector<double> real_values, imag_values;
    std::vector<int> dofs;

    for (int e = 0; e < mesh.num_elements(); ++e)
    {
        double origin[3];
        double jacobian[3][3];
        double determinant = 0.0;
        mesh.element_geometry(e, origin, jacobian, determinant);
        const double abs_det = std::abs(determinant);

        std::size_t counter = 0;
        double weights[216];
        for (int q3 = 0; q3 < rule.size(); ++q3)
        {
            for (int q2 = 0; q2 < rule.size(); ++q2)
            {
                for (int q1 = 0; q1 < rule.size(); ++q1)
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
        interpolate_sternheimer_fe_grid(real_part, points, real_values);
        if (imaginary_part != nullptr)
        {
            interpolate_sternheimer_fe_grid(*imaginary_part, points, imag_values);
        }

        mesh.element_dofs(e, dofs);
        counter = 0;
        for (int q3 = 0; q3 < rule.size(); ++q3)
        {
            for (int q2 = 0; q2 < rule.size(); ++q2)
            {
                for (int q1 = 0; q1 < rule.size(); ++q1)
                {
                    const double xi[3] = {rule.point(q1), rule.point(q2), rule.point(q3)};
                    for (int k3 = 0; k3 < p; ++k3)
                    {
                        const double v3 = basis.value(k3, xi[2]);
                        for (int k2 = 0; k2 < p; ++k2)
                        {
                            const double v2 = basis.value(k2, xi[1]);
                            for (int k1 = 0; k1 < p; ++k1)
                            {
                                const int index = k1 + p * (k2 + p * k3);
                                values[static_cast<std::size_t>(index)]
                                    = basis.value(k1, xi[0]) * v2 * v3;
                            }
                        }
                    }
                    const std::complex<double> psi(real_values[counter],
                                                   imaginary_part != nullptr ? imag_values[counter] : 0.0);
                    const double w = weights[counter];
                    ++counter;
                    for (int i = 0; i < local; ++i)
                    {
                        const double vi = values[static_cast<std::size_t>(i)];
                        if (vi == 0.0) { continue; }
                        rhs[static_cast<std::size_t>(dofs[static_cast<std::size_t>(i)])] += w * vi * psi;
                    }
                }
            }
        }
    }
}

SternheimerFEQuadratureCache build_sternheimer_fe_quadrature_cache(const SternheimerFEMesh& mesh,
                                                                   int quadrature_points)
{
    const int order = mesh.order();
    const int p = order + 1;
    const int local = p * p * p;
    const LagrangeBasis1D basis(order);
    const GaussLegendre1D rule(quadrature_points);
    const int qn = rule.size();
    const int nq3 = qn * qn * qn;

    SternheimerFEQuadratureCache cache;
    cache.ndof = mesh.ndof();
    cache.num_elements = mesh.num_elements();
    cache.local_size = local;
    cache.nq3 = nq3;
    cache.points.resize(static_cast<std::size_t>(cache.num_elements) * static_cast<std::size_t>(nq3));
    cache.weights.resize(static_cast<std::size_t>(cache.num_elements) * static_cast<std::size_t>(nq3));
    cache.element_dofs.resize(static_cast<std::size_t>(cache.num_elements) * static_cast<std::size_t>(local));
    cache.basis_at_quad.resize(static_cast<std::size_t>(nq3) * static_cast<std::size_t>(local));

    {
        std::size_t qidx = 0;
        for (int q3 = 0; q3 < qn; ++q3)
        {
            for (int q2 = 0; q2 < qn; ++q2)
            {
                for (int q1 = 0; q1 < qn; ++q1)
                {
                    const double xi[3] = {rule.point(q1), rule.point(q2), rule.point(q3)};
                    double* bq = &cache.basis_at_quad[qidx * static_cast<std::size_t>(local)];
                    for (int k3 = 0; k3 < p; ++k3)
                    {
                        const double v3 = basis.value(k3, xi[2]);
                        for (int k2 = 0; k2 < p; ++k2)
                        {
                            const double v2 = basis.value(k2, xi[1]);
                            for (int k1 = 0; k1 < p; ++k1)
                            {
                                const int index = k1 + p * (k2 + p * k3);
                                bq[index] = basis.value(k1, xi[0]) * v2 * v3;
                            }
                        }
                    }
                    ++qidx;
                }
            }
        }
    }

    std::vector<int> dofs;
    for (int e = 0; e < cache.num_elements; ++e)
    {
        double origin[3];
        double jacobian[3][3];
        double determinant = 0.0;
        mesh.element_geometry(e, origin, jacobian, determinant);
        const double abs_det = std::abs(determinant);
        const std::size_t base_q = static_cast<std::size_t>(e) * static_cast<std::size_t>(nq3);
        std::size_t counter = 0;
        for (int q3 = 0; q3 < qn; ++q3)
        {
            for (int q2 = 0; q2 < qn; ++q2)
            {
                for (int q1 = 0; q1 < qn; ++q1)
                {
                    const double xi[3] = {rule.point(q1), rule.point(q2), rule.point(q3)};
                    std::array<double, 3>& x = cache.points[base_q + counter];
                    for (int d = 0; d < 3; ++d)
                    {
                        x[d] = origin[d] + jacobian[d][0] * xi[0] + jacobian[d][1] * xi[1]
                               + jacobian[d][2] * xi[2];
                    }
                    cache.weights[base_q + counter] = rule.weight(q1) * rule.weight(q2) * rule.weight(q3) * abs_det;
                    ++counter;
                }
            }
        }
        mesh.element_dofs(e, dofs);
        const std::size_t base_d = static_cast<std::size_t>(e) * static_cast<std::size_t>(local);
        for (int i = 0; i < local; ++i)
        {
            cache.element_dofs[base_d + static_cast<std::size_t>(i)] = dofs[static_cast<std::size_t>(i)];
        }
    }
    return cache;
}

void project_sternheimer_fe_quadrature_values(const SternheimerFEQuadratureCache& cache,
                                              const std::vector<std::complex<double>>& values_at_points,
                                              std::vector<std::complex<double>>& rhs)
{
    if (values_at_points.size() != cache.points.size())
    {
        throw std::invalid_argument("FE quadrature projection: value count does not match cache.");
    }
    rhs.assign(static_cast<std::size_t>(cache.ndof), std::complex<double>(0.0, 0.0));
    const int local = cache.local_size;
    const int nq3 = cache.nq3;
    for (int e = 0; e < cache.num_elements; ++e)
    {
        const std::size_t base_q = static_cast<std::size_t>(e) * static_cast<std::size_t>(nq3);
        const int* dofs = &cache.element_dofs[static_cast<std::size_t>(e) * static_cast<std::size_t>(local)];
        for (int q = 0; q < nq3; ++q)
        {
            const std::complex<double> wf = cache.weights[base_q + static_cast<std::size_t>(q)]
                                            * values_at_points[base_q + static_cast<std::size_t>(q)];
            if (wf.real() == 0.0 && wf.imag() == 0.0) { continue; }
            const double* bq = &cache.basis_at_quad[static_cast<std::size_t>(q) * static_cast<std::size_t>(local)];
            for (int i = 0; i < local; ++i)
            {
                const double vi = bq[i];
                if (vi != 0.0) { rhs[static_cast<std::size_t>(dofs[i])] += vi * wf; }
            }
        }
    }
}

double real_spherical_harmonic(int l, int m, const double direction[3])
{
    const double x = direction[0], y = direction[1], z = direction[2];
    const double r2 = x * x + y * y + z * z;
    const double r = std::sqrt(r2);
    constexpr double pi = 3.14159265358979323846;
    if (l == 0 && m == 0) { return 0.28209479177387814347; } // 1/sqrt(4 pi)
    if (l == 1)
    {
        const double pref = 0.48860251190291992159; // sqrt(3/(4 pi))
        if (m == -1) { return r > 0.0 ? pref * y / r : 0.0; }
        if (m == 0) { return r > 0.0 ? pref * z / r : 0.0; }
        if (m == 1) { return r > 0.0 ? pref * x / r : 0.0; }
    }
    if (l == 2)
    {
        const double p15 = 1.09254843059207907054;  // sqrt(15/(4 pi))
        const double p5 = 0.31539156525252000213;   // sqrt(5/(16 pi))
        const double p15b = 0.54627421529603953527; // sqrt(15/(16 pi))
        if (r2 <= 0.0) { return 0.0; }
        if (m == -2) { return p15 * x * y / r2; }
        if (m == -1) { return p15 * y * z / r2; }
        if (m == 0) { return p5 * (3.0 * z * z - r2) / r2; }
        if (m == 1) { return p15 * x * z / r2; }
        if (m == 2) { return p15b * (x * x - y * y) / r2; }
    }
    (void)pi;
    throw std::invalid_argument("Real spherical harmonic supports l <= 2.");
}

void evaluate_sternheimer_fe_projectors(const SternheimerFEProjectorSet& set,
                                        const double center[3],
                                        const double cell[3][3],
                                        bool periodic_x,
                                        bool periodic_y,
                                        bool periodic_z,
                                        const std::vector<std::array<double, 3>>& points,
                                        std::vector<double>& out,
                                        std::vector<SternheimerFEProjectorChannel>& channels)
{
    const int nproj = static_cast<int>(set.beta_radials.size());
    if (nproj == 0 || static_cast<int>(set.angular_momenta.size()) != nproj)
    {
        throw std::invalid_argument("FE projector evaluation: inconsistent projector set.");
    }
    // Expand every radial projector to its 2l+1 angular channels.  The GTH
    // nonlocal operator is diagonal in m, so the channel matrix couples only
    // channels with equal m.
    channels.clear();
    for (int ip = 0; ip < nproj; ++ip)
    {
        const int l = set.angular_momenta[static_cast<std::size_t>(ip)];
        for (int m = -l; m <= l; ++m)
        {
            channels.push_back(SternheimerFEProjectorChannel{ip, m});
        }
    }
    const std::size_t npoints = points.size();
    const std::size_t nchannel = channels.size();
    out.assign(nchannel * npoints, 0.0);

    // Periodic images: the nonlocal projector of one atom is the lattice sum
    // of the localized radial functions.  A single nearest image would
    // systematically under-count the projection.
    const double cutoff = set.radial_grid.back();
    const double volume = std::abs(cell[0][0] * (cell[1][1] * cell[2][2] - cell[1][2] * cell[2][1])
                                   - cell[0][1] * (cell[1][0] * cell[2][2] - cell[1][2] * cell[2][0])
                                   + cell[0][2] * (cell[1][0] * cell[2][1] - cell[1][1] * cell[2][0]));
    auto plane_spacing = [&](int d) {
        // Distance between lattice planes normal to reciprocal vector b_d.
        double normal[3];
        const int d1 = (d + 1) % 3;
        const int d2 = (d + 2) % 3;
        normal[0] = cell[1][d1] * cell[2][d2] - cell[1][d2] * cell[2][d1];
        normal[1] = cell[2][d1] * cell[0][d2] - cell[2][d2] * cell[0][d1];
        normal[2] = cell[0][d1] * cell[1][d2] - cell[0][d2] * cell[1][d1];
        const double length = std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
        return volume / length;
    };
    const int nimg_x = periodic_x ? static_cast<int>(std::ceil(cutoff / plane_spacing(0))) : 0;
    const int nimg_y = periodic_y ? static_cast<int>(std::ceil(cutoff / plane_spacing(1))) : 0;
    const int nimg_z = periodic_z ? static_cast<int>(std::ceil(cutoff / plane_spacing(2))) : 0;

    for (std::size_t q = 0; q < npoints; ++q)
    {
        const double base[3] = {points[q][0] - center[0], points[q][1] - center[1],
                                points[q][2] - center[2]};
        for (int ix = -nimg_x; ix <= nimg_x; ++ix)
        {
          for (int iy = -nimg_y; iy <= nimg_y; ++iy)
          {
            for (int iz = -nimg_z; iz <= nimg_z; ++iz)
            {
                double dr[3];
                for (int c = 0; c < 3; ++c)
                {
                    dr[c] = base[c] + static_cast<double>(ix) * cell[c][0]
                            + static_cast<double>(iy) * cell[c][1]
                            + static_cast<double>(iz) * cell[c][2];
                }
                const double r = std::sqrt(dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]);
                if (r > cutoff) { continue; }
                double direction[3] = {0.0, 0.0, 0.0};
                if (r > 0.0)
                {
                    direction[0] = dr[0] / r;
                    direction[1] = dr[1] / r;
                    direction[2] = dr[2] / r;
                }
                for (std::size_t c = 0; c < nchannel; ++c)
                {
                    const SternheimerFEProjectorChannel& channel = channels[c];
                    const double radial = interpolate_radial(
                        set.radial_grid, set.beta_radials[static_cast<std::size_t>(channel.radial_index)], r);
                    const int l = set.angular_momenta[static_cast<std::size_t>(channel.radial_index)];
                    out[c * npoints + q] += radial * real_spherical_harmonic(l, channel.m, direction);
                }
            }
          }
        }
    }
}

void evaluate_sternheimer_fe_projectors_bloch(const SternheimerFEProjectorSet& set,
                                              const double center[3],
                                              const double cell[3][3],
                                              bool periodic_x,
                                              bool periodic_y,
                                              bool periodic_z,
                                              const double k_cart[3],
                                              const std::vector<std::array<double, 3>>& points,
                                              std::vector<std::complex<double>>& out,
                                              std::vector<SternheimerFEProjectorChannel>& channels)
{
    const int nproj = static_cast<int>(set.beta_radials.size());
    if (nproj == 0 || static_cast<int>(set.angular_momenta.size()) != nproj)
    {
        throw std::invalid_argument("FE Bloch projector evaluation: inconsistent projector set.");
    }
    channels.clear();
    for (int ip = 0; ip < nproj; ++ip)
    {
        const int l = set.angular_momenta[static_cast<std::size_t>(ip)];
        for (int m = -l; m <= l; ++m)
        {
            channels.push_back(SternheimerFEProjectorChannel{ip, m});
        }
    }
    const std::size_t npoints = points.size();
    const std::size_t nchannel = channels.size();
    out.assign(nchannel * npoints, std::complex<double>(0.0, 0.0));

    const double cutoff = set.radial_grid.back();
    const double volume = std::abs(cell[0][0] * (cell[1][1] * cell[2][2] - cell[1][2] * cell[2][1])
                                   - cell[0][1] * (cell[1][0] * cell[2][2] - cell[1][2] * cell[2][0])
                                   + cell[0][2] * (cell[1][0] * cell[2][1] - cell[1][1] * cell[2][0]));
    auto plane_spacing = [&](int d) {
        double normal[3];
        const int d1 = (d + 1) % 3;
        const int d2 = (d + 2) % 3;
        normal[0] = cell[1][d1] * cell[2][d2] - cell[1][d2] * cell[2][d1];
        normal[1] = cell[2][d1] * cell[0][d2] - cell[2][d2] * cell[0][d1];
        normal[2] = cell[0][d1] * cell[1][d2] - cell[0][d2] * cell[1][d1];
        const double length = std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
        return volume / length;
    };
    const int nimg_x = periodic_x ? static_cast<int>(std::ceil(cutoff / plane_spacing(0))) : 0;
    const int nimg_y = periodic_y ? static_cast<int>(std::ceil(cutoff / plane_spacing(1))) : 0;
    const int nimg_z = periodic_z ? static_cast<int>(std::ceil(cutoff / plane_spacing(2))) : 0;

    for (std::size_t q = 0; q < npoints; ++q)
    {
        const double px = points[q][0], py = points[q][1], pz = points[q][2];
        const double base[3] = {px - center[0], py - center[1], pz - center[2]};
        for (int ix = -nimg_x; ix <= nimg_x; ++ix)
        {
          for (int iy = -nimg_y; iy <= nimg_y; ++iy)
          {
            for (int iz = -nimg_z; iz <= nimg_z; ++iz)
            {
                const double shift[3] = {
                    static_cast<double>(ix) * cell[0][0] + static_cast<double>(iy) * cell[0][1] + static_cast<double>(iz) * cell[0][2],
                    static_cast<double>(ix) * cell[1][0] + static_cast<double>(iy) * cell[1][1] + static_cast<double>(iz) * cell[1][2],
                    static_cast<double>(ix) * cell[2][0] + static_cast<double>(iy) * cell[2][1] + static_cast<double>(iz) * cell[2][2]
                };
                const double dr[3] = {base[0] + shift[0], base[1] + shift[1], base[2] + shift[2]};
                const double r = std::sqrt(dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]);
                if (r > cutoff) { continue; }
                double direction[3] = {0.0, 0.0, 0.0};
                if (r > 0.0)
                {
                    direction[0] = dr[0] / r;
                    direction[1] = dr[1] / r;
                    direction[2] = dr[2] / r;
                }
                const double arg = -(k_cart[0] * (px + shift[0]) + k_cart[1] * (py + shift[1]) + k_cart[2] * (pz + shift[2]));
                const std::complex<double> phase(std::cos(arg), std::sin(arg));
                for (std::size_t c = 0; c < nchannel; ++c)
                {
                    const SternheimerFEProjectorChannel& channel = channels[c];
                    const double radial = interpolate_radial(
                        set.radial_grid, set.beta_radials[static_cast<std::size_t>(channel.radial_index)], r);
                    const int l = set.angular_momenta[static_cast<std::size_t>(channel.radial_index)];
                    out[c * npoints + q] += phase * (radial * real_spherical_harmonic(l, channel.m, direction));
                }
            }
          }
        }
    }
}

} // namespace fe
} // namespace ModuleRI
