#ifndef STERNHEIMER_FE_MOLECULAR_DRIVER_H
#define STERNHEIMER_FE_MOLECULAR_DRIVER_H

// Standalone FE molecular response driver.
//
// It takes the producer's uniform-grid arrays (local potential, occupied
// orbitals, channel potentials, retained AO virtual block) for a molecule in a
// Dirichlet box, solves the Delta-Sternheimer equation on a graded FE mesh, and
// returns the chi0 matrix in the channel basis.  This is the FE counterpart of
// the grid-based response loop in sternheimer_abacus_st_smoke.cpp.
//
// Units: the producer works in Rydberg; the FE assembly is in Hartree.  All
// energies and potentials are therefore halved at the boundary, while the
// wavefunctions and channel functions keep the grid normalization (they are
// multiplied by the grid volume element consistently on both sides).

#include "source_lcao/module_rpa/module_delta_st/sternheimer_fe_hamiltonian.h"

#include <array>
#include <complex>
#include <functional>
#include <vector>

namespace ModuleRI
{
namespace fe
{

struct SternheimerFEGridArray
{
    int dims[3] = {1, 1, 1};
    double cell[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
    std::vector<double> values; // linear storage order controlled by z_fastest
    bool z_fastest = false;     // true for ABACUS FD grid (ix*ny*nz + iy*nz + iz)
};

struct SternheimerFEMolecularInput
{
    SternheimerFEGridArray local_potential;              // Rydberg
    std::vector<SternheimerFEGridArray> channels;        // V_alpha, Rydberg (optional if channel_values_provider is set)
    // Optional zero-copy streaming channel provider: returns pointer to the
    // Rydberg grid values (matching local_potential.dims/cell) for channel alpha.
    std::function<const std::vector<double>*(int)> channel_values_provider;
    int num_channels_override = 0;

    std::vector<SternheimerFEGridArray> occupied_real;   // psi_n real part
    std::vector<SternheimerFEGridArray> occupied_imag;   // psi_n imaginary part
    std::vector<double> occupied_energies_ry;
    std::vector<double> occupations;
    std::vector<SternheimerFEGridArray> retained_real;   // Delta virtual block
    std::vector<SternheimerFEGridArray> retained_imag;
    std::vector<double> retained_energies_ry;
    // Optional isolated_ri analytic AO couplings: [n][alpha][a] = <eta_a|V_alpha|psi_n> in Hartree.
    std::vector<std::vector<std::vector<std::complex<double>>>> analytic_ao_couplings_ha;
    std::vector<double> frequencies_ry;                  // positive imaginary
    // MPI channel shard for this rank; negative values mean all channels.
    int channel_begin = -1;
    int channel_end = -1;

    // FE mesh controls.
    int elements_per_direction = 2;
    int order = 4;
    double box_length = 0.0; // 0 -> take it from the cell
    bool graded = false;
    // Half-width of the center refined region [0.5 - graded_fraction, 0.5 + graded_fraction]
    // when graded=true (e.g. 0.15 puts fine elements in [0.35, 0.65] around the molecule center).
    double graded_fraction = 0.15;
    // Periodic response mesh (the default).  The reference finite-difference
    // Hamiltonian is periodic in all three directions because the DFT cell is
    // periodic; a Dirichlet box would change the operator and make an FE-versus-
    // FD comparison compare two different problems.  Set false only to study a
    // genuinely isolated box.
    bool periodic = true;

    // Nonlocal pseudopotential (optional, Hartree units already).
    std::vector<SternheimerFENonlocalAtom> atoms;
    int quadrature_points = 5;

    // Linear solver controls.
    double solver_tolerance = 1e-7;
    int solver_max_iterations = 5000;
};

struct SternheimerFEMolecularResult
{
    int ndof = 0;
    int nchannels = 0;
    // chi0[ifrequency][row][column]
    std::vector<std::vector<std::vector<std::complex<double>>>> chi0;
    int max_iterations = 0;
    double max_relative_residual = 0.0;
    bool all_converged = true;
};

// Interpolate a periodic grid array at arbitrary points (helper exposed for the
// driver and for tests).
SternheimerFEGridArray read_grid(const int dims[3], const double cell[3][3],
                                 const std::vector<double>& values);

SternheimerFEMolecularResult run_sternheimer_fe_molecular(const SternheimerFEMolecularInput& input);

// Periodic finite-q 3D non-uniform FE response driver.
// Supports arbitrary non-orthogonal cells (e.g. hexagonal 2D hBN), independent
// per-axis element counts (n1, n2, nz), 3D non-uniform grading along all three
// crystal axes (atom-aware equidistribution along a1/a2 and slab-centered
// geometric grading along a3), complex Bloch (k, k+q) pairs, and complex
// Bloch nonlocal projectors.
struct SternheimerFEPeriodicKQPair
{
    std::array<double, 3> source_k_reduced = {0.0, 0.0, 0.0};
    std::array<double, 3> target_k_reduced = {0.0, 0.0, 0.0};
    // Full Bloch wavefunctions on the uniform ABACUS grid (z_fastest = true).
    std::vector<std::vector<std::complex<double>>> source_occupied;
    std::vector<double> source_energies_ry;
    std::vector<double> source_occupations;
    std::vector<std::vector<std::complex<double>>> target_occupied;
    std::vector<std::vector<std::complex<double>>> target_retained;
    std::vector<double> target_retained_energies_ry;
};

struct SternheimerFEPeriodicInput
{
    SternheimerFEGridArray local_potential; // Rydberg, z_fastest = true, cell[comp][dir] = a_{dir,comp}
    std::array<double, 3> qpoint_reduced = {0.0, 0.0, 0.0};
    // Complex full-Bloch perturbation channels V_alpha^q(r) in Hartree on the uniform grid.
    std::function<const std::vector<std::complex<double>>*(int)> channel_potentials_ha_provider;
    int num_channels = 0;
    std::vector<SternheimerFEPeriodicKQPair> kq_pairs;
    std::vector<double> frequencies_ha; // positive imaginary frequencies in Hartree
    // Atom fractional coordinates in [0, 1)^3 for atom-aware 3D non-uniform grading.
    std::vector<std::array<double, 3>> atom_fractional_coords;
    // MPI channel shard for this rank; negative values mean all channels.
    int channel_begin = -1;
    int channel_end = -1;

    // 3D FE mesh controls (independent per axis).
    int n1 = 4;
    int n2 = 4;
    int nz = 8;
    int order = 4;
    // Out-of-plane (a3) geometric grading around slab center (<=0 -> uniform).
    double graded_z_half_width = 0.0;
    double graded_z_center = -1.0;
    // In-plane (a1, a2) atom-aware equidistribution strength (<=0 -> uniform).
    double grade_xy_strength = 0.0;
    double grade_xy_sigma = 0.12;
    // Optional explicit z equidistribution strength (used if graded_z_half_width <= 0).
    double grade_z_strength = 0.0;
    double grade_z_sigma = 0.10;

    // Nonlocal pseudopotential (Hartree units).
    std::vector<SternheimerFENonlocalAtom> atoms;
    int quadrature_points = 5;

    // Linear solver controls.
    double solver_tolerance = 1e-7;
    int solver_max_iterations = 5000;
};

SternheimerFEMolecularResult run_sternheimer_fe_periodic(const SternheimerFEPeriodicInput& input);

} // namespace fe
} // namespace ModuleRI

#endif
