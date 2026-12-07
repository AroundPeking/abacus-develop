#ifndef STERNHEIMER_FE_MESH_H
#define STERNHEIMER_FE_MESH_H

// Structured sheared-hexahedron x graded-z mesh for the FE Delta-Sternheimer
// backend.
//
// Each direction is independently periodic or Dirichlet, and each direction
// may be graded.  For a slab the in-plane grid stays uniform over the lattice
// cell, so the point group of the crystal acts on it exactly and the
// symmetry-weighted q reconstruction used by the reader stays valid; grading
// along z is where a layered system actually needs resolution.
//
// A periodic direction may be graded too: the closing face is identified with
// node 0, so the identity is maintained without displacing the origin.  (An
// earlier version rejected that combination; the rejected implementation was
// a node-bookkeeping bug that overwrote node 0 with fraction 1.0.)

#include <vector>

namespace ModuleRI
{
namespace fe
{

struct SternheimerFEMeshSpec
{
    // Cell vectors in atomic units.  a3 is expected to be the vacuum
    // direction for a slab, but the code does not assume a Cartesian a3.
    double a1[3] = {1.0, 0.0, 0.0};
    double a2[3] = {0.0, 1.0, 0.0};
    double a3[3] = {0.0, 0.0, 1.0};

    int n1 = 1;
    int n2 = 1;
    int nz = 1;
    int order = 4;

    bool periodic_x = true;
    bool periodic_y = true;
    bool periodic_z = false;

    // Monotone element fractions in [0,1] of length n+1 per direction.  Empty
    // means uniform spacing.  Any direction may be graded, periodic or not;
    // for a periodic direction the closing fraction 1.0 must not be written
    // onto node 0, which the expansion handles.
    std::vector<double> x_fractions;
    std::vector<double> y_fractions;
    std::vector<double> z_fractions;
};

class SternheimerFEMesh
{
  public:
    explicit SternheimerFEMesh(const SternheimerFEMeshSpec& spec);

    int order() const { return order_; }
    int ndof() const { return ndof_; }
    int num_elements() const { return n1_ * n2_ * nz_; }
    int n1() const { return n1_; }
    int n2() const { return n2_; }
    int nz() const { return nz_; }
    int nn1() const { return nn1_; }
    int nn2() const { return nn2_; }
    int nnz() const { return nnz_; }
    bool periodic_x() const { return periodic_x_; }
    bool periodic_y() const { return periodic_y_; }
    bool periodic_z() const { return periodic_z_; }
    const std::vector<double>& element_fraction_x() const { return element_fraction_x_; }
    const std::vector<double>& element_fraction_y() const { return element_fraction_y_; }
    const std::vector<double>& element_fraction_z() const { return element_fraction_z_; }

    int elem_index(int i1, int i2, int iz) const;
    void element_dofs(int e, std::vector<int>& dofs) const;

    // Element geometry: position of the reference-cube origin and the
    // Jacobian columns (dx/dxi1, dx/dxi2, dx/dxi3).
    void element_geometry(int e, double origin[3], double jacobian[3][3], double& det_jacobian) const;

    // True for degrees of freedom removed by the z Dirichlet condition.
    // True for degrees of freedom removed by the Dirichlet condition on any
    // non-periodic face.
    bool fixed_dof(int g) const;

    // Physical position of a degree of freedom (useful for diagnostics).
    void dof_position(int g, double position[3]) const;

    // Cell vectors as columns: cell[d][0..2] = a1, a2, a3 components.
    void cell(double cell[3][3]) const;

    // Volume of one in-plane element times the z extent (diagnostics).
    double element_volume(int e) const;

  private:
    int nodes_per_direction() const { return order_ + 1; }
    int node_grid_index(int gx, int gy, int gz) const;
    void unwrap_node_index(int g, int& gx, int& gy, int& gz) const;
    void node_position(int gx, int gy, int gz, double position[3]) const;
    int wrap(int index, int size, bool periodic) const;

    SternheimerFEMeshSpec spec_;
    int order_ = 4;
    int p_ = 5;
    int n1_ = 1, n2_ = 1, nz_ = 1;
    int nn1_ = 0, nn2_ = 0, nnz_ = 0; // node counts per direction
    int ndof_ = 0;
    bool periodic_x_ = true, periodic_y_ = true, periodic_z_ = false;
    std::vector<double> element_fraction_x_; // n1+1 element fractions along a1
    std::vector<double> element_fraction_y_;
    std::vector<double> element_fraction_z_;
    std::vector<double> node_fraction_x_; // fraction of each node along a1
    std::vector<double> node_fraction_y_; // fraction of each node along a2
    std::vector<double> node_fraction_z_; // fraction of each node along a3
};

} // namespace fe
} // namespace ModuleRI

#endif
