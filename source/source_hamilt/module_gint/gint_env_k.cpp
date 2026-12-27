#include "gint_env_k.h"

#include "gint_common.h"
#include "grid_redistribution.h"
#include "phi_operator.h"

#include <algorithm>
#include <cassert>

namespace ModuleGint
{

Gint_env_k::Gint_env_k(const std::complex<double>* psid,
                       const Parallel_Orbitals* pv,
                       const std::vector<Vec3d>& kvec_d,
                       const int nbands,
                       const int nlocal,
                       const int ik,
                       const int npol,
                       std::complex<double>* wfc)
    : kvec_d_(kvec_d), ik_(ik), npol_(npol), wfc_(wfc)
{
    assert(npol_ == 1 || npol_ == 2);
    assert(wfc_ != nullptr);
    wfc_gint_.resize(nbands * gint_info_->get_lgd());
    wfc_2d_to_gint(psid, nbands, nlocal, *pv, wfc_gint_.data(), *gint_info_);
}

void Gint_env_k::cal_env_band(const int iband)
{
    ModuleBase::TITLE("Gint", "cal_gint_env");
    ModuleBase::timer::start("Gint", "cal_gint_env");
    const int local_mgrid_num = gint_info_->get_local_mgrid_num();
    const GridRedistribution *redistribution = gint_info_->get_redistribution();
    const int slab_mgrid_num = redistribution == nullptr ? local_mgrid_num : redistribution->slab_points();
    std::vector<std::complex<double> *> components(npol_);
    for (int ip = 0; ip < npol_; ++ip)
    {
        components[ip] = wfc_ + ip * slab_mgrid_num;
    }
    // Both spinor components are contiguous on either side.
    BoxOutput<std::complex<double>> out(redistribution, components);
    std::complex<double> *wfc = out.fields()[0];
    std::fill(wfc, wfc + npol_ * local_mgrid_num, std::complex<double>(0.0, 0.0));
    const std::complex<double> *wfc_gint_band = &wfc_gint_[iband * gint_info_->get_lgd()];
#pragma omp parallel
    {
        PhiOperator phi_op;
        std::vector<double> phi;
#pragma omp for schedule(dynamic)
        for (int i = 0; i < gint_info_->get_bgrids_num(); i++)
        {
            const auto& biggrid = gint_info_->get_biggrids()[i];
            if (biggrid->get_atoms().size() == 0)
            {
                continue;
            }
            phi_op.set_bgrid(biggrid);
            const int phi_len = phi_op.get_rows() * phi_op.get_cols();
            phi.resize(phi_len);
            phi_op.set_phi(phi.data());
            phi_op.cal_env_k(
                phi.data(), wfc_gint_band, gint_info_->get_trace_lo(), ik_, npol_, kvec_d_, local_mgrid_num, wfc);
        }
    }
    out.store();
    ModuleBase::timer::end("Gint", "cal_gint_env");
}

} // namespace ModuleGint
