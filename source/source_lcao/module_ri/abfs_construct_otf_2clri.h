#ifndef ABFS_CONSTRUCT_OTF_2CLRI_H
#define ABFS_CONSTRUCT_OTF_2CLRI_H

#include "source_basis/module_ao/orb_atomic_lm.h"
#include "source_basis/module_ao/orb_read.h"
#include "source_cell/unitcell.h"
#include "source_hamilt/module_xc/exx_info.h"

#include <ostream>
#include <vector>

namespace ABFs_Construct
{
namespace OTF_2cLRI
{

struct Config
{
    double eps_cut = 5.0e-7;     ///< Global single-center Coulomb-metric energy threshold (Ha/pair)
    double eta = 3.0e-3;         ///< Dimensionless Coulomb-metric Tikhonov regularization for d > 0
    double w0 = 4.0;             ///< On-site (d = 0) weight relative to raw_z shell coordination numbers
    int lcap = 0;                ///< Candidate-pool L ceiling (0 = auto max(2*lmax_orb + 4, 8))
    int n_bessel = 22;           ///< Number of truncated spherical Bessel candidates per L channel
    int min_s = 12;              ///< Adaptive minimum l=0 functions: min(min_s, N_pool_s)
    double bin_tol = 0.20;       ///< Neighbor shell clustering tolerance (bohr)
    int max_shells = 6;          ///< Max representative shells kept per unordered species pair
    double tau1 = 1.0e-10;       ///< Pivoted Cholesky #1 tolerance on single-center Coulomb matrix
    int n_r_panel = 28;          ///< Radial Gauss-Legendre points per panel for 2D three-center A
    int n_theta = 36;            ///< Polar Gauss-Legendre points for 2D three-center A
    double k_max = 60.0;         ///< 1D k-space Talman upper limit (bohr^-1)
    int n_k = 3001;              ///< 1D k-space Talman grid points
    bool out_abfs = false;       ///< Whether to write generated .abfs files to output_dir
};

/**
 * @brief Generate crystal-adaptive homonuclear & heteronuclear 2c-LRI auxiliary basis functions
 *        on the fly from the unit cell geometry and LCAO numerical atomic orbitals.
 *
 * Runs the linear-algebra / quadrature generation on rank 0 (with OpenMP if enabled) and
 * broadcasts the resulting radial functions to all MPI ranks so every rank constructs
 * bit-identical Numerical_Orbital_Lm objects.
 */
std::vector<std::vector<std::vector<Numerical_Orbital_Lm>>> generate_abfs(
    const UnitCell& ucell,
    const LCAO_Orbitals& orb,
    const std::vector<std::vector<std::vector<Numerical_Orbital_Lm>>>& lcaos,
    const Exx_Info::Exx_Info_RI& info,
    const int mpi_rank,
    const std::string& output_dir,
    std::ostream& log_os,
    const bool cal_force);

} // namespace OTF_2cLRI
} // namespace ABFs_Construct

#endif // ABFS_CONSTRUCT_OTF_2CLRI_H
