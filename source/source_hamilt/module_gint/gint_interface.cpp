#include "gint_interface.h"
#include "source_base/timer.h"
#include "gint_vl.h"
#include "gint_vl_metagga.h"
#include "gint_vl_nspin4.h"
#include "gint_vl_mgga_n4.h"
#include "gint_fvl.h"
#include "gint_fvl_meta.h"
#include "gint_rho.h"
#include "gint_drho.h"
#include "gint_tau.h"
#include "gint_dvlocal.h"
#include "grid_redistribution.h"
#include "source_base/timer.h"

#ifdef __CUDA
#include "gint_vl_gpu.h"
#include "gint_rho_gpu.h"
#include "gint_fvl_gpu.h"
#include "gint_vl_nspin4_gpu.h"
#include "gint_vl_metagga_gpu.h"
#include "gint_vl_mgga_n4_gpu.h"
#include "gint_tau_gpu.h"
#include "gint_fvl_meta_gpu.h"
#endif

namespace ModuleGint
{
namespace
{
const GridRedistribution *redistribution()
{
    return Gint::get_gint_info().get_redistribution();
}

// One field per spin channel on the FFT slabs.
std::vector<double *> channels(double **fields, const int nspin)
{
    return std::vector<double *>(fields, fields + nspin);
}
} // namespace

void cal_gint_vl(
    const double* vr_eff,
    HContainer<double>* hR)
{
    const BoxInput v(redistribution(), vr_eff);
#ifdef __CUDA
    if(Gint::get_gint_info().use_gpu())
    {
        Gint_vl_gpu gint_vl(v.fields()[0], hR);
        gint_vl.cal_gint();
    } else
#endif
    {
        Gint_vl gint_vl(v.fields()[0], hR);
        gint_vl.cal_gint();
    }
}

// nspin == 4 case
void cal_gint_vl(
    std::vector<const double*> vr_eff,
    HContainer<std::complex<double>>* hR)
{
    const BoxInput v(redistribution(), vr_eff);
#ifdef __CUDA
    if (Gint::get_gint_info().use_gpu())
    {
        Gint_vl_nspin4_gpu gint_vl_nspin4(v.fields(), hR);
        gint_vl_nspin4.cal_gint();
    } else
    #endif
    {
        Gint_vl_nspin4 gint_vl_nspin4(v.fields(), hR);
        gint_vl_nspin4.cal_gint();
    }
}

void cal_gint_vl_metagga(const double *vr_eff, const double *vofk, HContainer<double> *hR)
{
    const BoxInput v(redistribution(), vr_eff);
    const BoxInput tau_v(redistribution(), vofk);
#ifdef __CUDA
    if(Gint::get_gint_info().use_gpu())
    {
        Gint_vl_metagga_gpu gint_vl_metagga(v.fields()[0], tau_v.fields()[0], hR);
        gint_vl_metagga.cal_gint();
    } else
#endif
    {
        Gint_vl_metagga gint_vl_metagga(v.fields()[0], tau_v.fields()[0], hR);
        gint_vl_metagga.cal_gint();
    }
}

// nspin == 4 case
void cal_gint_vl_metagga(
    std::vector<const double*> vr_eff,
    std::vector<const double*> vofk,
    HContainer<std::complex<double>>* hR)
{
    const BoxInput v(redistribution(), vr_eff);
    const BoxInput tau_v(redistribution(), vofk);
#ifdef __CUDA
    if(Gint::get_gint_info().use_gpu())
    {
        Gint_vl_metagga_nspin4_gpu gint_vl_metagga_nspin4(v.fields(), tau_v.fields(), hR);
        gint_vl_metagga_nspin4.cal_gint();
    } else
#endif
    {
        Gint_vl_metagga_nspin4 gint_vl_metagga_nspin4(v.fields(), tau_v.fields(), hR);
        gint_vl_metagga_nspin4.cal_gint();
    }
}

void cal_gint_rho(
    const std::vector<HContainer<double>*>& dm_vec,
    const int nspin,
    double **rho,
    bool is_dm_symm)
{
    BoxOutput<double> out(redistribution(), channels(rho, nspin));
#ifdef __CUDA
    if (Gint::get_gint_info().use_gpu())
    {
        Gint_rho_gpu gint_rho(dm_vec, nspin, out.fields(), is_dm_symm);
        gint_rho.cal_gint();
    } else
#endif
    {
        Gint_rho gint_rho(dm_vec, nspin, out.fields(), is_dm_symm);
        gint_rho.cal_gint();
    }
    out.store();
}

void cal_gint_drho(
    const std::vector<HContainer<double>*>& dm_vec,
    const int nspin,
    double** drho_x,
    double** drho_y,
    double** drho_z)
{
    // CPU/fp64 only: set_phi_dphi provides double-precision gradients (no GPU/fp32 path).
    BoxOutput<double> out_x(redistribution(), channels(drho_x, nspin));
    BoxOutput<double> out_y(redistribution(), channels(drho_y, nspin));
    BoxOutput<double> out_z(redistribution(), channels(drho_z, nspin));
    Gint_drho gint_drho(dm_vec, nspin, out_x.fields(), out_y.fields(), out_z.fields());
    gint_drho.cal_gint();
    out_x.store();
    out_y.store();
    out_z.store();
}

void cal_gint_tau(        
    const std::vector<HContainer<double>*>& dm_vec,
    const int nspin,
    double** tau)
{
    BoxOutput<double> out(redistribution(), channels(tau, nspin));
#ifdef __CUDA
    if (Gint::get_gint_info().use_gpu())
    {
        Gint_tau_gpu gint_tau(dm_vec, nspin, out.fields());
        gint_tau.cal_gint();
    } else
    #endif
    {
        Gint_tau gint_tau(dm_vec, nspin, out.fields());
        gint_tau.cal_gint();
    }
    out.store();
}

void cal_gint_fvl(
    const int nspin,
    const std::vector<const double*>& vr_eff,
    const std::vector<HContainer<double>*>& dm_vec,
    const bool isforce,
    const bool isstress,
    ModuleBase::matrix* fvl,
    ModuleBase::matrix* svl)
{
    const BoxInput v(redistribution(), vr_eff);
#ifdef __CUDA
    if(Gint::get_gint_info().use_gpu())
    {
        Gint_fvl_gpu gint_fvl_gpu(nspin, v.fields(), dm_vec, isforce, isstress, fvl, svl);
        gint_fvl_gpu.cal_gint();
    } else
#endif
    {
        Gint_fvl gint_fvl(nspin, v.fields(), dm_vec, isforce, isstress, fvl, svl);
        gint_fvl.cal_gint();
    }
}

void cal_gint_fvl_meta(
    const int nspin,
    const std::vector<const double*>& vr_eff,
    const std::vector<const double*>& vofk,
    const std::vector<HContainer<double>*>& dm_vec,
    const bool isforce,
    const bool isstress,
    ModuleBase::matrix* fvl,
    ModuleBase::matrix* svl)
{
    const BoxInput v(redistribution(), vr_eff);
    const BoxInput tau_v(redistribution(), vofk);
#ifdef __CUDA
    if(Gint::get_gint_info().use_gpu())
    {
        Gint_fvl_meta_gpu gint_fvl_meta(nspin, v.fields(), tau_v.fields(), dm_vec, isforce, isstress, fvl, svl);
        gint_fvl_meta.cal_gint();
    } else
#endif
    {
        Gint_fvl_meta gint_fvl_meta(nspin, v.fields(), tau_v.fields(), dm_vec, isforce, isstress, fvl, svl);
        gint_fvl_meta.cal_gint();
    }
}

void cal_dvlocal_R_sparse(
    const int nspin,
    const int npol,
    const int current_spin,
    const int nlocal,
    const double sparse_thr,
    const double* vr_eff,
    const Parallel_Orbitals& pv,
    const UnitCell& ucell,
    const Grid_Driver& gdriver,
    LCAO_HS_Arrays& hs_arrays)
{
    Gint_dvlocal gint_dvlocal(vr_eff, nspin, npol);
    gint_dvlocal.cal_dvlocal();
    gint_dvlocal.cal_dvlocal_R_sparse(
        nspin, current_spin, nlocal, sparse_thr,
        pv, ucell, gdriver, hs_arrays);
}

} // namespace ModuleGint
