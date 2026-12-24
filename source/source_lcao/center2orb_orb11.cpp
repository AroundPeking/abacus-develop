//=========================================================
// AUTHOR : Peize Lin
// DATE : 2016-01-24
//=========================================================

#include "center2orb_orb11.h"
#include "overlap_harmonics.h"

#include "center2orb.h"
#include "source_base/constants.h"
#include "source_base/math_polyint.h"
#include "source_base/sph_bessel_recursive.h"
#include "source_base/ylm.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace
{
bool cache_harmonics()
{
    const char* flag = std::getenv("ABACUS_RI_ANGULAR");
    const bool enabled = flag && std::strcmp(flag, "1") == 0;
    if (enabled)
    {
        std::fprintf(stdout, "RI angular cache enabled\n");
    }
    return enabled;
}
} // namespace

Center2_Orb::Orb11::Orb11(const Numerical_Orbital_Lm& nA_in,
                          const Numerical_Orbital_Lm& nB_in,
                          const ModuleBase::Sph_Bessel_Recursive::D2* psb,
                          const ORB_gaunt_table& MGT_in)
    : nA(nA_in), nB(nB_in), psb_(psb), MGT(MGT_in)
{
}

void Center2_Orb::Orb11::init_radial_table()
{
    const int rmesh = Center2_Orb::get_rmesh(this->nA.getRcut(), this->nB.getRcut(), dr_);

    const int LA = this->nA.getL();
    const int LB = this->nB.getL();
    for (int LAB = std::abs(LA - LB); LAB <= LA + LB; ++LAB)
    {
        if ((LAB - std::abs(LA - LB)) % 2 == 1) // if LA+LB-LAB == odd, then Gaunt_Coefficients = 0
        {
            continue;
        }

        this->Table_r[LAB].resize(rmesh, 0);
        this->Table_dr[LAB].resize(rmesh, 0);

        Center2_Orb::cal_ST_Phi12_R(1,
                                    LAB,
                                    this->nA,
                                    this->nB,
                                    rmesh,
                                    this->Table_r[LAB],
                                    this->Table_dr[LAB],
                                    psb_);
    }
    return;
}

void Center2_Orb::Orb11::init_radial_table(const std::set<size_t>& radials)
{
    const int LA = this->nA.getL();
    const int LB = this->nB.getL();

    const size_t rmesh = Center2_Orb::get_rmesh(this->nA.getRcut(), this->nB.getRcut(), dr_);

    std::set<size_t> radials_used;
    for (const size_t& ir: radials)
    {
        if (ir < rmesh)
        {
            radials_used.insert(ir);
        }
    }

    for (int LAB = std::abs(LA - LB); LAB <= LA + LB; ++LAB)
    {
        if ((LAB - std::abs(LA - LB)) % 2 == 1) // if LA+LB-LAB == odd, then Gaunt_Coefficients = 0
        { 
            continue;
        }

        this->Table_r[LAB].resize(rmesh, 0);
        this->Table_dr[LAB].resize(rmesh, 0);

        Center2_Orb::cal_ST_Phi12_R(1,
                                    LAB,
                                    this->nA,
                                    this->nB,
                                    radials_used,
                                    this->Table_r[LAB],
                                    this->Table_dr[LAB],
                                    psb_);
    }
}

double Center2_Orb::Orb11::cal_overlap(const ModuleBase::Vector3<double>& RA,
                                       const ModuleBase::Vector3<double>& RB,
                                       const int& mA,
                                       const int& mB) const
{
    const double tiny1 = 1e-12; // why 1e-12?
    const double tiny2 = 1e-10; // why 1e-10?

    const ModuleBase::Vector3<double> delta_R = RB - RA;
    const double distance_true = delta_R.norm();
    const double distance = (distance_true >= tiny1) ? distance_true : distance_true + tiny1;
    const double RcutA = this->nA.getRcut();
    const double RcutB = this->nB.getRcut();
    if (distance > (RcutA + RcutB))
    {
        return 0.0;
    }

    const int LA = this->nA.getL();
    const int LB = this->nB.getL();

    static const bool reuse = cache_harmonics();
    std::vector<double> local;
    const int degree = LA + LB;
    const std::vector<double>* harmonics = &local;
    if (reuse)
    {
        static thread_local RiAngular::Harmonics cache;
        harmonics = &cache.get(degree, delta_R.x, delta_R.y, delta_R.z, distance,
                               ModuleBase::Ylm::rl_sph_harm);
    }
    else
    {
        ModuleBase::Ylm::rl_sph_harm(degree, delta_R.x, delta_R.y, delta_R.z, local);
    }
    const auto& rly = *harmonics;

    double overlap = 0.0;
    const int idx1 = this->MGT.get_lm_index(LA, mA);
    const int idx2 = this->MGT.get_lm_index(LB, mB);
    const double* Gaunt_Coefficients_ptr = &(this->MGT.Gaunt_Coefficients(idx1, idx2, 0));

    for (const auto& tb_r: this->Table_r)
    {
        const int LAB = tb_r.first;
        double radial = 0.0;
        bool interpolated = false;

        for (int mAB = 0; mAB != 2 * LAB + 1; ++mAB)
        // const int mAB = mA + mB;
        {
            const int idx3 = this->MGT.get_lm_index(LAB, mAB);
            const double Gaunt_real_A_B_AB = *(Gaunt_Coefficients_ptr + idx3);
            if (0 == Gaunt_real_A_B_AB)
            {
                continue;
            }

            const double ylm_solid = rly[idx3];
            if (0 == ylm_solid)
            {
                continue;
            }
            double ylm_real = ylm_solid;
            if (!reuse && distance > tiny2)
            {
                ylm_real /= std::pow(distance, LAB);
            }
            if (!interpolated)
            {
                const double phase = ((LA - LB - LAB) / 2) % 2 == 0 ? 1.0 : -1.0;
                const int length = static_cast<int>(tb_r.second.size());
                const double value = distance > tiny2
                    ? ModuleBase::PolyInt::Polynomial_Interpolation(tb_r.second.data(), length, dr_, distance)
                    : tb_r.second.at(0);
                radial = phase * value;
                interpolated = true;
            }
            overlap += Gaunt_real_A_B_AB * radial * ylm_real;
        }
    }

    return overlap;
}

ModuleBase::Vector3<double> Center2_Orb::Orb11::cal_grad_overlap( // caoyu add 2021-11-19
    const ModuleBase::Vector3<double>& RA,
    const ModuleBase::Vector3<double>& RB,
    const int& mA,
    const int& mB) const
{
    const double tiny1 = 1e-12; // same as `cal_overlap`
    const double tiny2 = 1e-10; // same as `cal_overlap`

    const ModuleBase::Vector3<double> delta_R = RB - RA;
    const double distance_true = delta_R.norm();
    const double distance = (distance_true >= tiny1) ? distance_true : distance_true + tiny1;
    const double RcutA = this->nA.getRcut();
    const double RcutB = this->nB.getRcut();
    if (distance > (RcutA + RcutB))
    {
        return ModuleBase::Vector3<double>(0.0, 0.0, 0.0);
    }

    const int LA = this->nA.getL();
    const int LB = this->nB.getL();
    const int idx1 = this->MGT.get_lm_index(LA, mA);
    const int idx2 = this->MGT.get_lm_index(LB, mB);
    const double* Gaunt_Coefficients_ptr = &(this->MGT.Gaunt_Coefficients(idx1, idx2, 0));

    const int LAB2 = (LA + LB + 1) * (LA + LB + 1);
    std::vector<double> rly(LAB2);
    std::vector<ModuleBase::Vector3<double>> grly;
    std::vector<double> tmp_grly(LAB2 * 3);
    ModuleBase::Ylm::grad_rl_sph_harm(LA + LB, delta_R.x, delta_R.y, delta_R.z, rly.data(), tmp_grly.data());
    grly.reserve(LAB2);
    for (int i=0; i<LAB2; ++i)
    {
        grly.emplace_back(tmp_grly[i*3], tmp_grly[i*3+1], tmp_grly[i*3+2]);
    }

    ModuleBase::Vector3<double> grad_overlap(0.0, 0.0, 0.0);

    for (const auto& tb_r: this->Table_r)
    {
        const int LAB = tb_r.first;
        for (int mAB = 0; mAB != 2 * LAB + 1; ++mAB)
        // const int mAB = mA + mB;
        {
            const int idx3 = this->MGT.get_lm_index(LAB, mAB);
            const double Gaunt_real_A_B_AB = *(Gaunt_Coefficients_ptr + idx3);
            if (0 == Gaunt_real_A_B_AB)
            {
                continue;
            }

            const double ylm_solid = rly[idx3];
            const double ylm_real = (distance > tiny2) ? ylm_solid / pow(distance, LAB) : ylm_solid;

            const ModuleBase::Vector3<double> gylm_solid = grly[idx3];
            const ModuleBase::Vector3<double> gylm_real
                = (distance > tiny2) ? gylm_solid / pow(distance, LAB) : gylm_solid;

            const double i_exp = std::pow(-1.0, (LA - LB - LAB) / 2);

            const double Interp_Tlm
                = (distance > tiny2)
                      ? ModuleBase::PolyInt::Polynomial_Interpolation(tb_r.second.data(),
                                                                      Center2_Orb::get_rmesh(RcutA, RcutB, dr_),
                                                                      dr_,
                                                                      distance)
                      : tb_r.second.at(0);

            const double grad_Interp_Tlm
                = (distance > tiny2)
                      ? ModuleBase::PolyInt::Polynomial_Interpolation(this->Table_dr.at(LAB).data(),
                                                                      Center2_Orb::get_rmesh(RcutA, RcutB, dr_),
                                                                      dr_,
                                                                      distance) // Interp(Table_dr)
                            - Interp_Tlm * LAB / distance
                      : 0.0;

            grad_overlap += i_exp //			pow(2*PI,1.5)
                            * Gaunt_real_A_B_AB
                            * (Interp_Tlm * gylm_real + grad_Interp_Tlm * ylm_real * delta_R / distance);
        }
    }

    return grad_overlap;
}

void Center2_Orb::Orb11::Displacement::set(const ModuleBase::Vector3<double>& RA,
                                           const ModuleBase::Vector3<double>& RB)
{
    const double tiny1 = 1e-12; // same as the scalar `cal_overlap`
    this->delta_R_ = RB - RA;
    const double distance_true = this->delta_R_.norm();
    this->distance_ = distance_true >= tiny1 ? distance_true : distance_true + tiny1;
    this->lmax_ = -1;
    this->coupling_.clear();
    for (std::vector<long>& row : this->offsets_)
    {
        row.clear();
    }
}

const double* Center2_Orb::Orb11::Displacement::coupling(const int LA, const int LB, const ORB_gaunt_table& gaunt)
{
    if (this->offsets_.size() <= static_cast<std::size_t>(LA))
    {
        this->offsets_.resize(LA + 1);
    }
    std::vector<long>& offsets = this->offsets_[LA];
    if (offsets.size() <= static_cast<std::size_t>(LB))
    {
        offsets.resize(LB + 1, -1);
    }
    if (offsets[LB] >= 0)
    {
        return this->coupling_.data() + offsets[LB];
    }

    const int last_l = LA + LB;
    if (this->lmax_ < last_l)
    {
        const double tiny2 = 1e-10; // same as the scalar `cal_overlap`
        ModuleBase::Ylm::rl_sph_harm(last_l, this->delta_R_.x, this->delta_R_.y, this->delta_R_.z, this->ylm_);
        for (int l = 1; l <= last_l && this->distance_ > tiny2; ++l)
        {
            const double distance_power = std::pow(this->distance_, l);
            for (int index = l * l; index < (l + 1) * (l + 1); ++index)
            {
                this->ylm_[index] /= distance_power;
            }
        }
        this->lmax_ = last_l;
    }

    const int first_l = std::abs(LA - LB);
    const int count_A = 2 * LA + 1;
    const int count_B = 2 * LB + 1;
    const std::size_t offset = this->coupling_.size();
    const std::size_t channels = (last_l - first_l) / 2 + 1;
    this->coupling_.resize(offset + channels * count_A * count_B);
    double* block = this->coupling_.data() + offset;
    for (int l = first_l; l <= last_l; l += 2)
    {
        const double phase = ((LA - LB - l) / 2) % 2 == 0 ? 1.0 : -1.0;
        for (int mA = 0; mA < count_A; ++mA)
        {
            for (int mB = 0; mB < count_B; ++mB)
            {
                const double* coefficients
                    = &gaunt.Gaunt_Coefficients(gaunt.get_lm_index(LA, mA), gaunt.get_lm_index(LB, mB), l * l);
                const double* harmonics = this->ylm_.data() + l * l;
                double sum = 0.0;
                for (int m = 0; m <= 2 * l; ++m)
                {
                    sum += coefficients[m] * harmonics[m];
                }
                *block++ = phase * sum;
            }
        }
    }
    offsets[LB] = static_cast<long>(offset);
    return this->coupling_.data() + offset;
}

void Center2_Orb::Orb11::cal_overlap(Displacement& displacement, double* values) const
{
    const double tiny2 = 1e-10; // same as the scalar `cal_overlap`
    const int LA = this->nA.getL();
    const int LB = this->nB.getL();
    const int count = (2 * LA + 1) * (2 * LB + 1);
    std::fill_n(values, count, 0.0);
    const double RcutA = this->nA.getRcut();
    const double RcutB = this->nB.getRcut();
    const double distance = displacement.distance_;
    if (distance > RcutA + RcutB)
    {
        return;
    }
    const double* block = displacement.coupling(LA, LB, this->MGT);
    const int rmesh = Center2_Orb::get_rmesh(RcutA, RcutB, this->dr_);
    for (int l = std::abs(LA - LB); l <= LA + LB; l += 2, block += count)
    {
        const double* table = this->Table_r.at(l).data();
        const double radial = distance > tiny2
            ? ModuleBase::PolyInt::Polynomial_Interpolation(table, rmesh, this->dr_, distance)
            : table[0];
        for (int i = 0; i < count; ++i)
        {
            values[i] += radial * block[i];
        }
    }
}
