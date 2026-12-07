#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_mesh.h"

#include <cmath>
#include <stdexcept>

namespace ModuleRI
{
namespace fe
{

namespace
{

int wrap_index(int index, int size, bool periodic)
{
    if (periodic) { return ((index % size) + size) % size; }
    return index;
}

// Expand n+1 element fractions into the nn nodal fractions of a direction.
// A periodic direction must be uniform: the wrap identifies the closing face
// with node 0, so a graded fraction there would move node 0 instead of closing
// the cell.
std::vector<double> expand_nodal_fractions(const std::vector<double>& element_fractions, int n, int order,
                                           bool periodic, int nn)
{
    // Periodic directions MAY be graded: the closing face (fraction 1) is
    // identified with node 0 (fraction 0), so the identity holds by
    // construction.  The only thing that must not happen is writing the
    // closing node's fraction 1.0 onto node 0, which would move node 0 off the
    // cell origin; the loop below skips exactly that write.
    if (periodic && element_fractions.empty())
    {
        std::vector<double> nodes(static_cast<std::size_t>(nn), 0.0);
        for (int i = 0; i < nn; ++i) { nodes[static_cast<std::size_t>(i)] = static_cast<double>(i) / nn; }
        return nodes;
    }
    std::vector<double> fractions(static_cast<std::size_t>(n) + 1);
    if (element_fractions.empty())
    {
        for (int i = 0; i <= n; ++i) { fractions[static_cast<std::size_t>(i)] = static_cast<double>(i) / n; }
    }
    else
    {
        if (static_cast<int>(element_fractions.size()) != n + 1)
        {
            throw std::invalid_argument("FE mesh fractions must have n+1 entries.");
        }
        fractions = element_fractions;
        if (std::abs(fractions.front() - 0.0) > 1e-12 || std::abs(fractions.back() - 1.0) > 1e-12)
        {
            throw std::invalid_argument("FE mesh fractions must start at 0 and end at 1.");
        }
        for (int i = 0; i < n; ++i)
        {
            if (!(fractions[static_cast<std::size_t>(i)] < fractions[static_cast<std::size_t>(i) + 1]))
            {
                throw std::invalid_argument("FE mesh fractions must be strictly increasing.");
            }
        }
    }

    std::vector<double> nodes(static_cast<std::size_t>(nn), 0.0);
    for (int ie = 0; ie < n; ++ie)
    {
        const double f0 = fractions[static_cast<std::size_t>(ie)];
        const double f1 = fractions[static_cast<std::size_t>(ie) + 1];
        for (int a = 0; a <= order; ++a)
        {
            // The closing face of the last element wraps onto node 0; node 0
            // already carries fraction 0.  Writing 1.0 there would displace the
            // origin, so skip it.
            if (periodic && ie == n - 1 && a == order) { continue; }
            const double t = static_cast<double>(a) / static_cast<double>(order);
            const int g = wrap_index(order * ie + a, nn, periodic);
            nodes[static_cast<std::size_t>(g)] = f0 + t * (f1 - f0);
        }
    }
    return nodes;
}

} // namespace

SternheimerFEMesh::SternheimerFEMesh(const SternheimerFEMeshSpec& spec) : spec_(spec)
{
    order_ = spec_.order;
    p_ = order_ + 1;
    if (order_ < 1 || order_ > 6) { throw std::invalid_argument("FE mesh order must be in [1,6]."); }
    if (spec_.n1 < 1 || spec_.n2 < 1 || spec_.nz < 1)
    {
        throw std::invalid_argument("FE mesh needs at least one element per direction.");
    }
    n1_ = spec_.n1;
    n2_ = spec_.n2;
    nz_ = spec_.nz;
    periodic_x_ = spec_.periodic_x;
    periodic_y_ = spec_.periodic_y;
    periodic_z_ = spec_.periodic_z;
    // A single periodic element folds its two faces onto the same nodes, which
    // makes the basis discontinuous.  Require at least two elements.
    if (periodic_x_ && n1_ < 2) { throw std::invalid_argument("periodic x needs n1 >= 2."); }
    if (periodic_y_ && n2_ < 2) { throw std::invalid_argument("periodic y needs n2 >= 2."); }
    if (periodic_z_ && nz_ < 2) { throw std::invalid_argument("periodic z needs nz >= 2."); }

    // Nodal grids share their interface nodes: the stride is the element
    // order, while each element owns order+1 nodes along each direction.
    // Non-periodic directions keep the closing face node (Dirichlet).
    nn1_ = periodic_x_ ? order_ * n1_ : order_ * n1_ + 1;
    nn2_ = periodic_y_ ? order_ * n2_ : order_ * n2_ + 1;
    nnz_ = periodic_z_ ? order_ * nz_ : order_ * nz_ + 1;
    ndof_ = nn1_ * nn2_ * nnz_;

    // Expand the caller's fractions first: an empty vector means uniform, and a
    // graded periodic direction is rejected by the expansion itself.
    node_fraction_x_ = expand_nodal_fractions(spec_.x_fractions, n1_, order_, periodic_x_, nn1_);
    node_fraction_y_ = expand_nodal_fractions(spec_.y_fractions, n2_, order_, periodic_y_, nn2_);
    node_fraction_z_ = expand_nodal_fractions(spec_.z_fractions, nz_, order_, periodic_z_, nnz_);

    // Store the element fractions explicitly (uniform case filled here) so the
    // element Jacobian does not depend on wrapped node indices.
    if (spec_.x_fractions.empty())
    {
        element_fraction_x_.resize(static_cast<std::size_t>(n1_) + 1);
        for (int i = 0; i <= n1_; ++i) { element_fraction_x_[static_cast<std::size_t>(i)] = static_cast<double>(i) / n1_; }
    }
    else { element_fraction_x_ = spec_.x_fractions; }
    if (spec_.y_fractions.empty())
    {
        element_fraction_y_.resize(static_cast<std::size_t>(n2_) + 1);
        for (int i = 0; i <= n2_; ++i) { element_fraction_y_[static_cast<std::size_t>(i)] = static_cast<double>(i) / n2_; }
    }
    else { element_fraction_y_ = spec_.y_fractions; }
    if (spec_.z_fractions.empty())
    {
        element_fraction_z_.resize(static_cast<std::size_t>(nz_) + 1);
        for (int i = 0; i <= nz_; ++i) { element_fraction_z_[static_cast<std::size_t>(i)] = static_cast<double>(i) / nz_; }
    }
    else { element_fraction_z_ = spec_.z_fractions; }
}

int SternheimerFEMesh::elem_index(int i1, int i2, int iz) const
{
    return i1 + n1_ * (i2 + n2_ * iz);
}

int SternheimerFEMesh::node_grid_index(int gx, int gy, int gz) const
{
    return gx + nn1_ * (gy + nn2_ * gz);
}

void SternheimerFEMesh::unwrap_node_index(int g, int& gx, int& gy, int& gz) const
{
    gx = g % nn1_;
    const int rest = g / nn1_;
    gy = rest % nn2_;
    gz = rest / nn2_;
}

void SternheimerFEMesh::node_position(int gx, int gy, int gz, double position[3]) const
{
    const double fx = node_fraction_x_[static_cast<std::size_t>(gx)];
    const double fy = node_fraction_y_[static_cast<std::size_t>(gy)];
    const double fz = node_fraction_z_[static_cast<std::size_t>(gz)];
    for (int d = 0; d < 3; ++d)
    {
        position[d] = fx * spec_.a1[d] + fy * spec_.a2[d] + fz * spec_.a3[d];
    }
}

void SternheimerFEMesh::element_dofs(int e, std::vector<int>& dofs) const
{
    const int i1 = e % n1_;
    const int rest = e / n1_;
    const int i2 = rest % n2_;
    const int iz = rest / n2_;
    dofs.resize(static_cast<std::size_t>(p_ * p_ * p_));
    for (int k3 = 0; k3 <= order_; ++k3)
    {
        const int gz = wrap_index(order_ * iz + k3, nnz_, periodic_z_);
        for (int k2 = 0; k2 <= order_; ++k2)
        {
            const int gy = wrap_index(order_ * i2 + k2, nn2_, periodic_y_);
            for (int k1 = 0; k1 <= order_; ++k1)
            {
                const int gx = wrap_index(order_ * i1 + k1, nn1_, periodic_x_);
                dofs[static_cast<std::size_t>(k1 + p_ * (k2 + p_ * k3))]
                    = node_grid_index(gx, gy, gz);
            }
        }
    }
}

void SternheimerFEMesh::element_geometry(int e, double origin[3], double jacobian[3][3],
                                         double& det_jacobian) const
{
    const int i1 = e % n1_;
    const int rest = e / n1_;
    const int i2 = rest % n2_;
    const int iz = rest / n2_;

    const int gx0 = wrap_index(order_ * i1, nn1_, periodic_x_);
    const int gy0 = wrap_index(order_ * i2, nn2_, periodic_y_);
    const int gz0 = wrap_index(order_ * iz, nnz_, periodic_z_);
    node_position(gx0, gy0, gz0, origin);

    // The reference cube spans [0,1] over the element, so each Jacobian column
    // is the full fraction extent of that element times the cell vector.
    const double dx = element_fraction_x_[static_cast<std::size_t>(i1) + 1]
                      - element_fraction_x_[static_cast<std::size_t>(i1)];
    const double dy = element_fraction_y_[static_cast<std::size_t>(i2) + 1]
                      - element_fraction_y_[static_cast<std::size_t>(i2)];
    const double dz = element_fraction_z_[static_cast<std::size_t>(iz) + 1]
                      - element_fraction_z_[static_cast<std::size_t>(iz)];
    for (int d = 0; d < 3; ++d)
    {
        jacobian[d][0] = dx * spec_.a1[d];
        jacobian[d][1] = dy * spec_.a2[d];
        jacobian[d][2] = dz * spec_.a3[d];
    }
    const double det
        = jacobian[0][0] * (jacobian[1][1] * jacobian[2][2] - jacobian[1][2] * jacobian[2][1])
          - jacobian[0][1] * (jacobian[1][0] * jacobian[2][2] - jacobian[1][2] * jacobian[2][0])
          + jacobian[0][2] * (jacobian[1][0] * jacobian[2][1] - jacobian[1][1] * jacobian[2][0]);
    det_jacobian = det;
}

bool SternheimerFEMesh::fixed_dof(int g) const
{
    int gx = 0, gy = 0, gz = 0;
    unwrap_node_index(g, gx, gy, gz);
    if (!periodic_x_ && (gx == 0 || gx == nn1_ - 1)) { return true; }
    if (!periodic_y_ && (gy == 0 || gy == nn2_ - 1)) { return true; }
    if (!periodic_z_ && (gz == 0 || gz == nnz_ - 1)) { return true; }
    return false;
}

void SternheimerFEMesh::dof_position(int g, double position[3]) const
{
    int gx = 0, gy = 0, gz = 0;
    unwrap_node_index(g, gx, gy, gz);
    node_position(gx, gy, gz, position);
}

void SternheimerFEMesh::cell(double cell[3][3]) const
{
    for (int d = 0; d < 3; ++d)
    {
        cell[d][0] = spec_.a1[d];
        cell[d][1] = spec_.a2[d];
        cell[d][2] = spec_.a3[d];
    }
}

double SternheimerFEMesh::element_volume(int e) const
{
    double origin[3];
    double jacobian[3][3];
    double det = 0.0;
    element_geometry(e, origin, jacobian, det);
    return std::abs(det);
}

} // namespace fe
} // namespace ModuleRI
