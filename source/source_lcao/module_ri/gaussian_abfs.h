//=======================
// AUTHOR : jiyy
// DATE :   2024-02-27
//=======================

#ifndef GAUSSIAN_ABFS_H
#define GAUSSIAN_ABFS_H

#include "conv_coulomb_pot_k.h"
#include "ewald_gaussian_cutoff.h"
#include "source_basis/module_ao/orb_atomic_lm.h"
#include "source_basis/module_ao/orb_gaunt_table.h"
//#include "source_basis/module_pw/pw_basis_k.h"
#include "source_cell/klist.h"

#include <RI/global/Tensor.h>
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <stdexcept>
#include <vector>

class Gaussian_Abfs
{
/**
     * @brief Calculating bare Coulomb integrals in reciprocal space, using Gaussians.
    */


/* Gaussian integral
 (f_{l_am_a}|f_{l_bm_b})=\sum_{LM}A_{LM}\sum_{\bfG}\largebra{k^{l_a+l_b-L}G_{LM}(\bfk)\tilde{v}(\bfk)e^{-\ci\bfk\cdot\tau}}\Bigg|_{\bfk=\bfq-\bfG}
  
  A_{LM}=\ci^{(l_a-l_b)}\tilde{N}_{l_a}^*\tilde{N}_{l_b}C^{LM}_{l_am_al_bm_b}
  
  G_{LM}(\bfk)=k^Le^{-\frac{k^2}{\gamma}}\tilde{Y}_{L}^{M}(\hat{\bfk})

  N_l=\frac{\gamma^{l+3/2}}{\sqrt{\pi/2}(2l-1)!!}

  \tilde{N}_l=\frac{N_l}{\gamma^{l+3/2}}=\frac{1}{\sqrt{\pi/2}(2l-1)!!}

  C^{LM}_{lm,l'm'}： Gaunt coefficient
*/
  public:
    static double radial_cutoff(const double lambda, const int angular_momentum)
    {
        // The real-space Gaussian subtraction must stay strictly inside the
        // support of the bare auxiliary orbital, otherwise V_bare - V_gauss
        // stops cancelling and the Ewald split becomes wrong away from the
        // origin.  The angular-momentum-aware radius returns e = lambda r^2/2
        // up to 54.7 (l = 8), i.e. r = sqrt(2*54.7/lambda) = 10.46 bohr at
        // lambda = 1, which exceeds the 10 bohr support of the ABFS orbitals
        // used here for l >= 6.
        //
        // Keeping the historical angular-momentum-independent value
        // sqrt(35/lambda) (e = 17.5) keeps every channel inside the support.
        // Measured on MoS2 k12 the Gamma s-s element is 12624.06 with this
        // cutoff, and the independent direct mixed-Fourier construction, which
        // never subtracts a Gaussian, gives 12628.52 there (+0.035%).  The
        // l-aware path instead gives 14096.07 (+11.7%) and breaks the 1/q
        // positive-definite asymptotics of the 2D Coulomb kernel at q != 0.
        //
        // The reciprocal-space cutoff stays angular-momentum aware on purpose:
        // it only controls how many G vectors enter the sum, and that was
        // verified to be converged independently of this choice.
        (void)angular_momentum;
        if (lambda <= 0.0)
        {
            throw std::invalid_argument("Ewald Gaussian lambda must be positive");
        }
        return std::sqrt(35.0 / lambda);
    }

    void init(const UnitCell& ucell,
              const int& Lmax,
              const std::vector<ModuleBase::Vector3<double>>& kvec_c,
              const ModuleBase::Matrix3& G,
              const double& lambda);

    RI::Tensor<std::complex<double>> get_Vq(const int& lp_max,
                                            const int& lq_max, // Maximum L for which to calculate interaction.
                                            const size_t& ik,
                                            const double& chi, // Singularity corrected value at q=0.
                                            const ModuleBase::Vector3<double>& tau,
                                            const ModuleBase::realArray& gaunt);
    RI::Tensor<std::complex<double>> get_Vq_2d(const int& lp_max,
                                               const int& lq_max,
                                               const size_t& ik,
                                               const double& chi2d,
                                               const ModuleBase::Vector3<double>& tau,
                                               const ModuleBase::realArray& gaunt);

    std::array<RI::Tensor<std::complex<double>>, 3> get_dVq(
        const int& lp_max,
        const int& lq_max, // Maximum L for which to calculate interaction.
        const size_t& ik,
        const double& chi, // Singularity corrected value at q=0.
        const ModuleBase::Vector3<double>& tau,
        const ModuleBase::realArray& gaunt);

    /*
Calculate the lattice sum over a Gaussian:
  S(k) := \sum_G |k+G|^{power+L} \exp(-lambda*|k+G|^2) Y_{LM}(k+G) * \exp(i(k+G)\tau) 
 d_S(k) := S(k) * i * (k+G)
*/
    std::vector<std::complex<double>> get_lattice_sum(
        const double& tpiba,
        const size_t& ik,
        const double& power, // Will be 0. for straight GTOs and -2. for Coulomb
                             // interaction
        const double& exponent,
        const bool& exclude_Gamma, // The R==0. can be excluded by this flag.
        const int& lmax,           // Maximum angular momentum the sum is needed for.
        const ModuleBase::Vector3<double>& tau);
    std::vector<std::complex<double>> get_lattice_sum_2d(const double& tpiba,
                                                         const size_t& ik,
                                                         const double& power,
                                                         const double& exponent,
                                                         const bool& exclude_Gamma,
                                                         const int& lmax,
                                                         const ModuleBase::Vector3<double>& tau);

    std::vector<std::array<std::complex<double>, 3>> get_d_lattice_sum(
        const double& tpiba,
        const size_t& ik,
        const double& power, // Will be 0. for straight GTOs and -2. for Coulomb
                             // interaction
        const double& exponent,
        const bool& exclude_Gamma, // The R==0. can be excluded by this flag.
        const int& lmax,           // Maximum angular momentum the sum is needed for.
        const ModuleBase::Vector3<double>& tau);

    // construct gaussian basis based on original NAO
    Numerical_Orbital_Lm Gauss(const Numerical_Orbital_Lm& orb, const double& lambda);

  private:
    double lambda;
    double tpiba;
    double lat0;
    double omega;
    double area_parallel_bohr2;
    double lz_bohr;
    std::vector<ModuleBase::Vector3<double>> kvec_c;
    std::vector<std::vector<ModuleBase::Vector3<double>>> qGvecs;
    std::vector<ModuleBase::Vector3<double>> gvecs_direct;
    std::vector<int> n_cells;
    std::vector<std::array<int, 2>> n_supercells_2d;
    std::vector<std::vector<bool>> check_gamma;
    std::vector<ModuleBase::matrix> ylm;
    template <typename Tresult>
    using T_func_DPcal_phase = std::function<Tresult(const ModuleBase::Vector3<double>& vec)>;
    template <typename Tresult>
    using T_func_DPcal_lattice_sum
        = std::function<std::vector<Tresult>(const double& power, // Will be 0. for straight GTOs and -2. for Coulomb
                                                                  // interaction
                                             const double& exponent,
                                             const bool& exclude_Gamma, // The R==0. can be excluded by this flag.
                                             const int& lmax)>;

    template <typename Tout, typename Tin>
    Tout DPcal_Vq_dVq(const double& omega,
                      const int& lp_max,
                      const int& lq_max, // Maximum L for which to calculate interaction.
                      const size_t& ik,
                      const double& chi, // Singularity corrected value at q=0.
                      const ModuleBase::Vector3<double>& tau,
                      const ModuleBase::realArray& gaunt,
                      const T_func_DPcal_lattice_sum<Tin>& func_DPcal_lattice_sum);
    RI::Tensor<std::complex<double>> DPcal_Vq_2d(const int& lp_max,
                                                 const int& lq_max,
                                                 const size_t& ik,
                                                 const double& chi2d,
                                                 const ModuleBase::Vector3<double>& tau,
                                                 const ModuleBase::realArray& gaunt);
    std::complex<double> K_LM_2d(const int& L,
                                 const int& M,
                                 const double& power,
                                 const ModuleBase::Vector3<double>& q_parallel_cart,
                                 const double& tau_z,
                                 const double& beta) const;
    double I2_2d(const double& q_parallel_abs, const double& tau_z, const double& beta) const;
    double C_reg_2d(const double& tau_z, const double& beta) const;

    template <typename Tresult>
    std::vector<Tresult> DPcal_lattice_sum(const double& tpiba,
                                           const size_t& ik,
                                           const double& power, // Will be 0. for straight GTOs and -2. for Coulomb
                                                                // interaction
                                           const double& exponent,
                                           const bool& exclude_Gamma, // The R==0. can be excluded by this flag.
                                           const int& lmax,           // Maximum angular momentum the sum is needed for.
                                           const T_func_DPcal_phase<Tresult>& func_DPcal_phase);

    // calculates the double factorial n!! of n
    static double double_factorial(const int& n);
    static std::vector<int> get_n_supercells(const double& lat0, const ModuleBase::Matrix3& G, const double& Gmax);
};

#endif
