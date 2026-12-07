#ifndef STERNHEIMER_FE_TRANSFER_H
#define STERNHEIMER_FE_TRANSFER_H

// Transfer operators from the uniform DFT grid to the FE quadrature points.
//
// DFT stays on ABACUS's uniform FFT grid: only the Delta-Sternheimer response
// equation is discretized on the FE mesh.  Two quantities therefore have to be
// evaluated off the DFT grid:
//   * the local effective potential, sampled from the periodic FFT grid with a
//     high-order stencil;
//   * the nonlocal pseudopotential projectors, which are smooth localized
//     radial functions and are evaluated analytically at the quadrature
//     points rather than interpolated.
// The DFT orbitals themselves are transferred by the L2 projection in M2.

#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_mesh.h"

#include <array>
#include <complex>
#include <vector>

namespace ModuleRI
{
namespace fe
{

struct SternheimerFEGridFunction
{
    int dims[3] = {1, 1, 1};   // periodic grid points per direction
    double cell[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
    std::vector<double> values; // linear storage order controlled by z_fastest
    // false -> x fastest: i0 + n0 * (i1 + n1 * i2) (standalone FE tests)
    // true  -> z fastest: i2 + n2 * (i1 + n1 * i0) (ABACUS SternheimerFDHamiltonian)
    bool z_fastest = false;
};

// Fourth-order tensor-product Lagrange interpolation on the periodic grid.
void interpolate_sternheimer_fe_grid(const SternheimerFEGridFunction& function,
                                     const std::vector<std::array<double, 3>>& points,
                                     std::vector<double>& values_at_points);

struct SternheimerFEProjectorSet
{
    std::vector<double> radial_grid;                 // increasing, Bohr
    std::vector<std::vector<double>> beta_radials;   // beta_mu(r) on radial_grid
    std::vector<int> angular_momenta;                // l_mu
};

// One angular channel of a radial projector.
struct SternheimerFEProjectorChannel
{
    SternheimerFEProjectorChannel() = default;
    SternheimerFEProjectorChannel(int radial_index_in, int m_in)
        : radial_index(radial_index_in), m(m_in) {}
    int radial_index = 0;
    int m = 0;
};

// Evaluate every angular channel of one atom's projectors at the given points.
// Periodic images are summed in each direction that is periodic: in-plane for a
// slab, all three for a periodic molecule cell (which is what the DFT cell is).
// Output: out[channel * npoints + q].
void evaluate_sternheimer_fe_projectors(const SternheimerFEProjectorSet& set,
                                        const double center[3],
                                        const double cell[3][3],
                                        bool periodic_x,
                                        bool periodic_y,
                                        bool periodic_z,
                                        const std::vector<std::array<double, 3>>& points,
                                        std::vector<double>& out,
                                        std::vector<SternheimerFEProjectorChannel>& channels);

// Cell-periodic Bloch projector evaluation at Cartesian wavevector k (Bohr^-1):
//   beta_tilde_{I,c}^k(r) = sum_R exp(-i k.(r + R_shift)) beta_{I,c}(r - R_I + R_shift).
// Matches ABACUS FD's exp(+i k.T) convention after stripping exp(-i k.r).
void evaluate_sternheimer_fe_projectors_bloch(const SternheimerFEProjectorSet& set,
                                              const double center[3],
                                              const double cell[3][3],
                                              bool periodic_x,
                                              bool periodic_y,
                                              bool periodic_z,
                                              const double k_cart[3],
                                              const std::vector<std::array<double, 3>>& points,
                                              std::vector<std::complex<double>>& out,
                                              std::vector<SternheimerFEProjectorChannel>& channels);

// L2-projection right-hand side m_I = sum_q w_q N_I(r_q) f(r_q) for a periodic
// function f given as real/imaginary parts (the imaginary part may be null).
// The input must be periodic: transfer the cell-periodic part u = psi e^{-ik.r}
// of a Bloch state, never the bare Bloch function, because the periodic
// interpolation stencil would flip its sign across the cell boundary for
// k.a != 0.  The response-sector phase is carried by the perturbation's own
// periodic part, not by a phase factor on the orbital.
void project_sternheimer_fe_grid_function(const SternheimerFEMesh& mesh,
                                          const SternheimerFEGridFunction& real_part,
                                          const SternheimerFEGridFunction* imaginary_part,
                                          int quadrature_points,
                                          std::vector<std::complex<double>>& rhs);

// Precomputed FE quadrature points, weights, element DOFs, and reference basis
// values.  Allows streaming channel/orbital interpolation directly at the FE
// quadrature points (n_elem * q^3) instead of multiplying and interpolating
// full nocc * naux 3D FFT grids.
struct SternheimerFEQuadratureCache
{
    int ndof = 0;
    int num_elements = 0;
    int local_size = 0;
    int nq3 = 0;
    std::vector<std::array<double, 3>> points;      // num_elements * nq3
    std::vector<double> weights;                    // num_elements * nq3
    std::vector<int> element_dofs;                  // num_elements * local_size
    std::vector<double> basis_at_quad;              // nq3 * local_size
};

SternheimerFEQuadratureCache build_sternheimer_fe_quadrature_cache(const SternheimerFEMesh& mesh,
                                                                   int quadrature_points);

// Project a complex function already sampled at cache.points into the FE dual
// space: rhs_I = sum_q w_q N_I(r_q) f(r_q).
void project_sternheimer_fe_quadrature_values(const SternheimerFEQuadratureCache& cache,
                                              const std::vector<std::complex<double>>& values_at_points,
                                              std::vector<std::complex<double>>& rhs);

// Real spherical harmonic for l <= 2, component index m_linear = l*l + l + m
// (m from -l to l).  Used by the projector evaluation.
//
// The labelling is NOT the one ABACUS's YlmReal::rlylm uses (that routine emits
// m = 0, +1, -1, +2, -2, ... and multiplies the +m / -m pair by (-1)^m).  This
// is harmless here and the reason is worth stating: the nonlocal D matrix is
// diagonal in m, so any orthonormal relabelling inside one l shell leaves the
// operator V_NL = sum_{mu nu} |beta_mu> D_{mu nu} <beta_nu| invariant.  The set
// implemented here was verified orthonormal to 1.2e-13 by quadrature over the
// unit sphere, so the relabelling is exactly a basis change.  If a future
// projector ever couples different m, this convention must be reconciled with
// rlylm first.
double real_spherical_harmonic(int l, int m, const double direction[3]);

} // namespace fe
} // namespace ModuleRI

#endif
