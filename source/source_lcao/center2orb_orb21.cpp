//=========================================================
// AUTHOR : Peize Lin
#include "source_io/module_parameter/parameter.h"
// DATE : 2016-01-24
//=========================================================

#include "center2orb_orb21.h"

#include "source_base/constants.h"
#include "source_base/ylm.h"

#include <cmath>

Center2_Orb::Orb21::Orb21(const Numerical_Orbital_Lm& nA1_in,
                          const Numerical_Orbital_Lm& nA2_in,
                          const Numerical_Orbital_Lm& nB_in,
                          const ModuleBase::Sph_Bessel_Recursive::D2* psb,
                          const ORB_gaunt_table& MGT_in)
    : nA1(nA1_in), nA2(nA2_in), nB(nB_in), psb_(psb), MGT(MGT_in)
{
}

void Center2_Orb::Orb21::build_product()
{
    const Numerical_Orbital_Lm& nA_short = (this->nA1.getNr() <= this->nA2.getNr()) ? this->nA1 : this->nA2;

    std::vector<double> nA_tmp(nA_short.getNr());
    for (size_t ir = 0; ir != nA_tmp.size(); ++ir)
    {
        nA_tmp[ir] = this->nA1.getPsi(ir) * this->nA2.getPsi(ir);
    }

    const int LA1 = this->nA1.getL();
    const int LA2 = this->nA2.getL();
    for (int LA = std::abs(LA1 - LA2); LA <= LA1 + LA2; ++LA)
    {
        if ((LA - std::abs(LA1 - LA2)) % 2 == 1) // if LA+LB-LAB == odd, then Gaunt_Coefficients = 0
        {
            continue;
        }

        this->nA[LA].set_orbital_info(nA_short.getLabel(),
                                      nA_short.getType(),
                                      LA,
                                      1, // N?
                                      nA_short.getNr(),
                                      nA_short.getRab(),
                                      nA_short.getRadial(),
                                      Numerical_Orbital_Lm::Psi_Type::Psi,
                                      nA_tmp.data(),
                                      nA_short.getNk(),
                                      nA_short.getDk(),
                                      nA_short.getDruniform(),
                                      false,
                                      true,
                                      PARAM.inp.cal_force); // mohan add 2021-05-07

    }
}

void Center2_Orb::Orb21::init_radial_table()
{
    build_product();
    for (auto& entry : nA)
    {
        const int l = entry.first;
        orb11s.emplace(l, Orb11(entry.second, nB, psb_, MGT));
        orb11s.at(l).init_radial_table();
    }
}

void Center2_Orb::Orb21::init_radial_table(const std::set<size_t>& radials)
{
    build_product();
    for (auto& entry : nA)
    {
        const int l = entry.first;
        orb11s.emplace(l, Orb11(entry.second, nB, psb_, MGT));
        orb11s.at(l).init_radial_table(radials);
    }
}

#ifdef __ROCM
void Center2_Orb::Orb21::prepare_radial_batch(const Orb21* previous, std::vector<Orb11*>& pairs)
{
    // The Fourier transform of A1*A2 is independent of B. Own the copy so
    // Orb11 references remain valid when another shell is destroyed.
    if (previous && &previous->nA1 == &nA1 && &previous->nA2 == &nA2 && nA.empty())
    {
        nA = previous->nA;
    }
    else
    {
        build_product();
    }
    for (auto& entry : nA)
    {
        const int l = entry.first;
        const auto inserted = orb11s.emplace(l, Orb11(entry.second, nB, psb_, MGT));
        pairs.push_back(&inserted.first->second);
    }
}
#endif

double Center2_Orb::Orb21::cal_overlap(const ModuleBase::Vector3<double>& RA,
                                       const ModuleBase::Vector3<double>& RB,
                                       const int& mA1,
                                       const int& mA2,
                                       const int& mB) const
{
    const int LA1 = this->nA1.getL();
    const int LA2 = this->nA2.getL();
    const int idx1 = this->MGT.get_lm_index(LA1, mA1);
    const int idx2 = this->MGT.get_lm_index(LA2, mA2);
    const double* Gaunt_Coefficients_ptr = &(this->MGT.Gaunt_Coefficients(idx1, idx2, 0));

    double overlap = 0.0;

    for (const auto& orb11: this->orb11s)
    {
        const int LA = orb11.first;

        for (int mA = 0; mA != 2 * LA + 1; ++mA)
        // const int mA=mA1+mA2;
        {
            const double Gaunt_real_A1_A2_A12 = *(Gaunt_Coefficients_ptr + this->MGT.get_lm_index(LA, mA));
            if (0 == Gaunt_real_A1_A2_A12)
            {
                continue;
            }

            overlap += Gaunt_real_A1_A2_A12 * orb11.second.cal_overlap(RA, RB, mA, mB);
        }
    }

    return overlap;
}

ModuleBase::Vector3<double> Center2_Orb::Orb21::cal_grad_overlap(const ModuleBase::Vector3<double>& RA,
                                                                 const ModuleBase::Vector3<double>& RB,
                                                                 const int& mA1,
                                                                 const int& mA2,
                                                                 const int& mB) const
{
    const int LA1 = this->nA1.getL();
    const int LA2 = this->nA2.getL();
    const int idx1 = this->MGT.get_lm_index(LA1, mA1);
    const int idx2 = this->MGT.get_lm_index(LA2, mA2);
    const double* Gaunt_Coefficients_ptr = &(this->MGT.Gaunt_Coefficients(idx1, idx2, 0));

    ModuleBase::Vector3<double> grad_overlap(0.0, 0.0, 0.0);

    for (const auto& orb11: this->orb11s)
    {
        const int LA = orb11.first;

        for (int mA = 0; mA != 2 * LA + 1; ++mA)
        // const int mA=mA1+mA2;
        {
            const double Gaunt_real_A1_A2_A12 = *(Gaunt_Coefficients_ptr + this->MGT.get_lm_index(LA, mA));
            if (0 == Gaunt_real_A1_A2_A12)
            {
                continue;
            }

            grad_overlap += Gaunt_real_A1_A2_A12 * orb11.second.cal_grad_overlap(RA, RB, mA, mB);
        }
    }

    return grad_overlap;
}

void Center2_Orb::Orb21::cal_overlap(Orb11::Displacement& displacement, std::vector<double>& values) const
{
    const int LA1 = this->nA1.getL();
    const int LA2 = this->nA2.getL();
    const int count_A1 = 2 * LA1 + 1;
    const int count_A2 = 2 * LA2 + 1;
    const int count_B = 2 * this->nB.getL() + 1;
    values.assign(count_A1 * count_A2 * count_B, 0.0);
    static thread_local std::vector<double> overlaps;
    for (const std::pair<const int, Center2_Orb::Orb11>& orbital: this->orb11s)
    {
        const int LA = orbital.first;
        const int count_A = 2 * LA + 1;
        // These two-center overlaps are shared by all ways to couple the
        // magnetic components of the two original orbitals on center A.
        overlaps.resize(count_A * count_B);
        orbital.second.cal_overlap(displacement, overlaps.data());
        for (int ma1 = 0; ma1 < count_A1; ++ma1)
        {
            const int idx1 = this->MGT.get_lm_index(LA1, ma1);
            for (int ma2 = 0; ma2 < count_A2; ++ma2)
            {
                const int idx2 = this->MGT.get_lm_index(LA2, ma2);
                double* result = values.data() + (ma1 * count_A2 + ma2) * count_B;
                for (int ma = 0; ma < count_A; ++ma)
                {
                    const double coefficient
                        = this->MGT.Gaunt_Coefficients(idx1, idx2, this->MGT.get_lm_index(LA, ma));
                    if (coefficient == 0.0)
                    {
                        continue;
                    }
                    for (int mb = 0; mb < count_B; ++mb)
                    {
                        result[mb] += coefficient * overlaps[ma * count_B + mb];
                    }
                }
            }
        }
    }
}
