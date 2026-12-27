#include "cal_r_overlap_r.h"

#include "rr_sparse_writer.h"
#include "single_r_io.h"
#include "source_base/mathzone_add1.h"
#include "source_base/parallel_reduce.h"
#include "source_base/timer.h"
#include "source_base/tool_quit.h"
#include "source_cell/module_neighbor/sltk_grid_driver.h"
#include "source_io/module_parameter/parameter.h"
#include "source_cell/nonlocal_info_base.h"

cal_r_overlap_R::cal_r_overlap_R()
{
}

cal_r_overlap_R::~cal_r_overlap_R()
{
}

void cal_r_overlap_R::initialize_orb_table(const UnitCell& ucell, const LCAO_Orbitals& orb)
{
    const int ntype = orb.get_ntype();
    int lmax_orb = -1;
    for (int it = 0; it < ntype; it++)
    {
        lmax_orb = std::max(lmax_orb, orb.Phi[it].getLmax());
    }
    const double dr = orb.get_dR();
    const double dk = orb.get_dk();
    const int kmesh = orb.get_kmesh() * 4 + 1;
    int Rmesh = static_cast<int>(orb.get_Rmax() / dr) + 4;
    Rmesh += 1 - Rmesh % 2;

    const int Lmax = lmax_orb + 1;
    const int Lmax_used = 2 * lmax_orb + 1;
    Center2_Orb::init_Table_Spherical_Bessel(Lmax_used, dr, dk, kmesh, Rmesh, psb_);
    ModuleBase::Ylm::set_coefficients();
    MGT.init_Gaunt_CH(Lmax);
    MGT.init_Gaunt(Lmax);
}

void cal_r_overlap_R::construct_orbs_and_orb_r(const UnitCell& ucell, const LCAO_Orbitals& orb)
{
    int orb_r_ntype = 0;
    int mat_Nr = orb.Phi[0].PhiLN(0, 0).getNr();
    int count_Nr = 0;

    orbs.resize(orb.get_ntype());
    for (int T = 0; T < orb.get_ntype(); ++T)
    {
        count_Nr = orb.Phi[T].PhiLN(0, 0).getNr();
        if (count_Nr > mat_Nr)
        {
            mat_Nr = count_Nr;
            orb_r_ntype = T;
        }

        orbs[T].resize(orb.Phi[T].getLmax() + 1);
        for (int L = 0; L <= orb.Phi[T].getLmax(); ++L)
        {
            orbs[T][L].resize(orb.Phi[T].getNchi(L));
            for (int N = 0; N < orb.Phi[T].getNchi(L); ++N)
            {
                const auto& orb_origin = orb.Phi[T].PhiLN(L, N);
                orbs[T][L][N].set_orbital_info(orb_origin.getLabel(),
                                               orb_origin.getType(),
                                               orb_origin.getL(),
                                               orb_origin.getChi(),
                                               orb_origin.getNr(),
                                               orb_origin.getRab(),
                                               orb_origin.getRadial(),
                                               Numerical_Orbital_Lm::Psi_Type::Psi,
                                               orb_origin.getPsi(),
                                               static_cast<int>(orb_origin.getNk() * kmesh_times) | 1,
                                               orb_origin.getDk(),
                                               orb_origin.getDruniform(),
                                               false,
                                               true,
                                               PARAM.inp.cal_force);
            }
        }
    }

    orb_r.set_orbital_info(orbs[orb_r_ntype][0][0].getLabel(),  // atom label
                           orb_r_ntype,                         // atom type
                           1,                                   // angular momentum L
                           1,                                   // number of orbitals of this L , just N
                           orbs[orb_r_ntype][0][0].getNr(),     // number of radial mesh
                           orbs[orb_r_ntype][0][0].getRab(),    // the mesh interval in radial mesh
                           orbs[orb_r_ntype][0][0].getRadial(), // radial mesh value(a.u.)
                           Numerical_Orbital_Lm::Psi_Type::Psi,
                           orbs[orb_r_ntype][0][0].getRadial(), // radial wave function
                           orbs[orb_r_ntype][0][0].getNk(),
                           orbs[orb_r_ntype][0][0].getDk(),
                           orbs[orb_r_ntype][0][0].getDruniform(),
                           false,
                           true,
                           PARAM.inp.cal_force);

    for (int TA = 0; TA < orb.get_ntype(); ++TA)
    {
        for (int TB = 0; TB < orb.get_ntype(); ++TB)
        {
            for (int LA = 0; LA <= orb.Phi[TA].getLmax(); ++LA)
            {
                for (int NA = 0; NA < orb.Phi[TA].getNchi(LA); ++NA)
                {
                    for (int LB = 0; LB <= orb.Phi[TB].getLmax(); ++LB)
                    {
                        for (int NB = 0; NB < orb.Phi[TB].getNchi(LB); ++NB)
                        {
                            center2_orb11[TA][TB][LA][NA][LB].insert(
                                std::make_pair(NB, Center2_Orb::Orb11(orbs[TA][LA][NA], orbs[TB][LB][NB], psb_, MGT)));
                        }
                    }
                }
            }
        }
    }

    for (int TA = 0; TA < orb.get_ntype(); ++TA)
    {
        for (int TB = 0; TB < orb.get_ntype(); ++TB)
        {
            for (int LA = 0; LA <= orb.Phi[TA].getLmax(); ++LA)
            {
                for (int NA = 0; NA < orb.Phi[TA].getNchi(LA); ++NA)
                {
                    for (int LB = 0; LB <= orb.Phi[TB].getLmax(); ++LB)
                    {
                        for (int NB = 0; NB < orb.Phi[TB].getNchi(LB); ++NB)
                        {
                            center2_orb21_r[TA][TB][LA][NA][LB].insert(
                                std::make_pair(NB, Center2_Orb::Orb21(orbs[TA][LA][NA], orb_r, orbs[TB][LB][NB], psb_, MGT)));
                        }
                    }
                }
            }
        }
    }

    for (auto& co1: center2_orb11)
    {
        for (auto& co2: co1.second)
        {
            for (auto& co3: co2.second)
            {
                for (auto& co4: co3.second)
                {
                    for (auto& co5: co4.second)
                    {
                        for (auto& co6: co5.second)
                        {
                            co6.second.init_radial_table();
                        }
                    }
                }
            }
        }
    }

    for (auto& co1: center2_orb21_r)
    {
        for (auto& co2: co1.second)
        {
            for (auto& co3: co2.second)
            {
                for (auto& co4: co3.second)
                {
                    for (auto& co5: co4.second)
                    {
                        for (auto& co6: co5.second)
                        {
                            co6.second.init_radial_table();
                        }
                    }
                }
            }
        }
    }

    int map_size = PARAM.globalv.nlocal;
    int required_orbitals = 0;
    for (int it = 0; it < ucell.ntype; ++it)
    {
        required_orbitals += ucell.atoms[it].nw * ucell.atoms[it].na;
    }
    map_size = std::max(map_size, required_orbitals);

    iw2it.resize(map_size);
    iw2ia.resize(map_size);
    iw2iL.resize(map_size);
    iw2iN.resize(map_size);
    iw2im.resize(map_size);

    int iw = 0;
    for (int it = 0; it < ucell.ntype; it++)
    {
        for (int ia = 0; ia < ucell.atoms[it].na; ia++)
        {
            for (int iL = 0; iL < ucell.atoms[it].nwl + 1; iL++)
            {
                for (int iN = 0; iN < ucell.atoms[it].l_nchi[iL]; iN++)
                {
                    for (int im = 0; im < (2 * iL + 1); im++)
                    {
                        iw2it[iw] = it;
                        iw2ia[iw] = ia;
                        iw2iL[iw] = iL;
                        iw2iN[iw] = iN;
                        iw2im[iw] = im;
                        iw++;
                    }
                }
            }
        }
    }
}

void cal_r_overlap_R::construct_orbs_and_nonlocal_and_orb_r(const UnitCell& ucell, const LCAO_Orbitals& orb)
{
    const NonlocalInfoBase& infoNL_ = *ucell.infoNL;

    int orb_r_ntype = 0;
    int mat_Nr = orb.Phi[0].PhiLN(0, 0).getNr();
    int count_Nr = 0;

    orbs.resize(orb.get_ntype());
    for (int T = 0; T < orb.get_ntype(); ++T)
    {
        count_Nr = orb.Phi[T].PhiLN(0, 0).getNr();
        if (count_Nr > mat_Nr)
        {
            mat_Nr = count_Nr;
            orb_r_ntype = T;
        }

        orbs[T].resize(orb.Phi[T].getLmax() + 1);
        for (int L = 0; L <= orb.Phi[T].getLmax(); ++L)
        {
            orbs[T][L].resize(orb.Phi[T].getNchi(L));
            for (int N = 0; N < orb.Phi[T].getNchi(L); ++N)
            {
                const auto& orb_origin = orb.Phi[T].PhiLN(L, N);
                orbs[T][L][N].set_orbital_info(orb_origin.getLabel(),
                                               orb_origin.getType(),
                                               orb_origin.getL(),
                                               orb_origin.getChi(),
                                               orb_origin.getNr(),
                                               orb_origin.getRab(),
                                               orb_origin.getRadial(),
                                               Numerical_Orbital_Lm::Psi_Type::Psi,
                                               orb_origin.getPsi(),
                                               static_cast<int>(orb_origin.getNk() * kmesh_times) | 1,
                                               orb_origin.getDk(),
                                               orb_origin.getDruniform(),
                                               false,
                                               true,
                                               PARAM.inp.cal_force);
            }
        }
    }

    orb_r.set_orbital_info(orbs[orb_r_ntype][0][0].getLabel(),  // atom label
                           orb_r_ntype,                         // atom type
                           1,                                   // angular momentum L
                           1,                                   // number of orbitals of this L , just N
                           orbs[orb_r_ntype][0][0].getNr(),     // number of radial mesh
                           orbs[orb_r_ntype][0][0].getRab(),    // the mesh interval in radial mesh
                           orbs[orb_r_ntype][0][0].getRadial(), // radial mesh value(a.u.)
                           Numerical_Orbital_Lm::Psi_Type::Psi,
                           orbs[orb_r_ntype][0][0].getRadial(), // radial wave function
                           orbs[orb_r_ntype][0][0].getNk(),
                           orbs[orb_r_ntype][0][0].getDk(),
                           orbs[orb_r_ntype][0][0].getDruniform(),
                           false,
                           true,
                           PARAM.inp.cal_force);

    orbs_nonlocal.resize(orb.get_ntype());
    for (int T = 0; T < orb.get_ntype(); ++T)
    {
        const int nproj = infoNL_.get_nproj(T);
        orbs_nonlocal[T].resize(nproj);
        for (int ip = 0; ip < nproj; ip++)
        {
            int nr = infoNL_.get_proj_Nr(T, ip);
            double dr_uniform = 0.01;
            int nr_uniform
                = static_cast<int>((infoNL_.get_proj_radial(T, ip)[nr - 1] - infoNL_.get_proj_radial(T, ip)[0]) / dr_uniform) + 1;
            double* rad = new double[nr_uniform];
            double* rab = new double[nr_uniform];
            for (int ir = 0; ir < nr_uniform; ir++)
            {
                rad[ir] = ir * dr_uniform;
                rab[ir] = dr_uniform;
            }
            double* y2 = new double[nr];
            double* Beta_r_uniform = new double[nr_uniform];
            double* dbeta_uniform = new double[nr_uniform];
            ModuleBase::Mathzone_Add1::SplineD2(infoNL_.get_proj_radial(T, ip),
                                                infoNL_.get_proj_beta_r(T, ip),
                                                nr,
                                                0.0,
                                                0.0,
                                                y2);
            ModuleBase::Mathzone_Add1::Cubic_Spline_Interpolation(infoNL_.get_proj_radial(T, ip),
                                                                  infoNL_.get_proj_beta_r(T, ip),
                                                                  y2,
                                                                  nr,
                                                                  rad,
                                                                  nr_uniform,
                                                                  Beta_r_uniform,
                                                                  dbeta_uniform);

            // linear extrapolation at the zero point
            if (infoNL_.get_proj_radial(T, ip)[0] > 1e-10)
            {
                double slope = (infoNL_.get_proj_beta_r(T, ip)[1] - infoNL_.get_proj_beta_r(T, ip)[0])
                               / (infoNL_.get_proj_radial(T, ip)[1] - infoNL_.get_proj_radial(T, ip)[0]);
                Beta_r_uniform[0] = infoNL_.get_proj_beta_r(T, ip)[0] - slope * infoNL_.get_proj_radial(T, ip)[0];
            }

            // Here, the operation beta_r / r is performed. To avoid divergence at r=0, beta_r(0) is set to beta_r(1).
            // However, this may introduce issues, so caution is needed.
            for (int ir = 1; ir < nr_uniform; ir++)
            {
                Beta_r_uniform[ir] = Beta_r_uniform[ir] / rad[ir];
            }
            Beta_r_uniform[0] = Beta_r_uniform[1];

            orbs_nonlocal[T][ip].set_orbital_info(infoNL_.get_label(T),
                                                  infoNL_.get_type(T),
                                                  infoNL_.get_proj_L(T, ip),
                                                  1,
                                                  nr_uniform,
                                                  rab,
                                                  rad,
                                                  Numerical_Orbital_Lm::Psi_Type::Psi,
                                                  Beta_r_uniform,
                                                  static_cast<int>(infoNL_.get_proj_Nk(T, ip) * kmesh_times) | 1,
                                                  infoNL_.get_proj_dk(T, ip),
                                                  infoNL_.get_proj_dr_uniform(T, ip),
                                                  false,
                                                  true,
                                                  PARAM.inp.cal_force);

            delete[] rad;
            delete[] rab;
            delete[] y2;
            delete[] Beta_r_uniform;
            delete[] dbeta_uniform;
        }
    }

    for (int TA = 0; TA < orb.get_ntype(); ++TA)
    {
        for (int TB = 0; TB < orb.get_ntype(); ++TB)
        {
            for (int LA = 0; LA <= orb.Phi[TA].getLmax(); ++LA)
            {
                for (int NA = 0; NA < orb.Phi[TA].getNchi(LA); ++NA)
                {
                    for (int ip = 0; ip < infoNL_.get_nproj(TB); ip++)
                    {
                        center2_orb11_nonlocal[TA][TB][LA][NA].insert(
                            std::make_pair(ip, Center2_Orb::Orb11(orbs[TA][LA][NA], orbs_nonlocal[TB][ip], psb_, MGT)));
                    }
                }
            }
        }
    }

    for (int TA = 0; TA < orb.get_ntype(); ++TA)
    {
        for (int TB = 0; TB < orb.get_ntype(); ++TB)
        {
            for (int LA = 0; LA <= orb.Phi[TA].getLmax(); ++LA)
            {
                for (int NA = 0; NA < orb.Phi[TA].getNchi(LA); ++NA)
                {
                    for (int ip = 0; ip < infoNL_.get_nproj(TB); ip++)
                    {
                        center2_orb21_r_nonlocal[TA][TB][LA][NA].insert(
                            std::make_pair(ip, Center2_Orb::Orb21(orbs[TA][LA][NA], orb_r, orbs_nonlocal[TB][ip], psb_, MGT)));
                    }
                }
            }
        }
    }

    for (auto& co1: center2_orb11_nonlocal)
    {
        for (auto& co2: co1.second)
        {
            for (auto& co3: co2.second)
            {
                for (auto& co4: co3.second)
                {
                    for (auto& co5: co4.second)
                    {
                        co5.second.init_radial_table();
                    }
                }
            }
        }
    }

    for (auto& co1: center2_orb21_r_nonlocal)
    {
        for (auto& co2: co1.second)
        {
            for (auto& co3: co2.second)
            {
                for (auto& co4: co3.second)
                {
                    for (auto& co5: co4.second)
                    {
                        co5.second.init_radial_table();
                    }
                }
            }
        }
    }

    int map_size = PARAM.globalv.nlocal;
    int required_orbitals = 0;
    for (int it = 0; it < ucell.ntype; ++it)
    {
        required_orbitals += ucell.atoms[it].nw * ucell.atoms[it].na;
    }
    map_size = std::max(map_size, required_orbitals);

    iw2it.resize(map_size);
    iw2ia.resize(map_size);
    iw2iL.resize(map_size);
    iw2iN.resize(map_size);
    iw2im.resize(map_size);

    int iw = 0;
    for (int it = 0; it < ucell.ntype; it++)
    {
        for (int ia = 0; ia < ucell.atoms[it].na; ia++)
        {
            for (int iL = 0; iL < ucell.atoms[it].nwl + 1; iL++)
            {
                for (int iN = 0; iN < ucell.atoms[it].l_nchi[iL]; iN++)
                {
                    for (int im = 0; im < (2 * iL + 1); im++)
                    {
                        iw2it[iw] = it;
                        iw2ia[iw] = ia;
                        iw2iL[iw] = iL;
                        iw2iN[iw] = iN;
                        iw2im[iw] = im;
                        iw++;
                    }
                }
            }
        }
    }
}

void cal_r_overlap_R::init(const UnitCell& ucell, const Parallel_Orbitals& pv, const LCAO_Orbitals& orb)
{
    ModuleBase::TITLE("cal_r_overlap_R", "init");
    ModuleBase::timer::start("cal_r_overlap_R", "init");
    this->ParaV = &pv;

    initialize_orb_table(ucell, orb);
    construct_orbs_and_orb_r(ucell, orb);

    ModuleBase::timer::end("cal_r_overlap_R", "init");
    return;
}

void cal_r_overlap_R::init_nonlocal(const UnitCell& ucell, const Parallel_Orbitals& pv, const LCAO_Orbitals& orb)
{
    ModuleBase::TITLE("cal_r_overlap_R", "init_nonlocal");
    ModuleBase::timer::start("cal_r_overlap_R", "init_nonlocal");
    this->ParaV = &pv;

    initialize_orb_table(ucell, orb);
    construct_orbs_and_nonlocal_and_orb_r(ucell, orb);

    ModuleBase::timer::end("cal_r_overlap_R", "init_nonlocal");
    return;
}

ModuleBase::Vector3<double> cal_r_overlap_R::get_psi_r_psi(const ModuleBase::Vector3<double>& R1,
                                                           const int& T1,
                                                           const int& L1,
                                                           const int& m1,
                                                           const int& N1,
                                                           const ModuleBase::Vector3<double>& R2,
                                                           const int& T2,
                                                           const int& L2,
                                                           const int& m2,
                                                           const int& N2)
{
    ModuleBase::Vector3<double> origin_point(0.0, 0.0, 0.0);
    double factor = sqrt(ModuleBase::FOUR_PI / 3.0);
    const ModuleBase::Vector3<double>& distance = R2 - R1;

    double overlap_o = center2_orb11[T1][T2][L1][N1][L2].at(N2).cal_overlap(origin_point, distance, m1, m2);

    double overlap_x = -1 * factor * center2_orb21_r[T1][T2][L1][N1][L2].at(N2).cal_overlap(origin_point, distance, m1, 1,
                                                                                            m2); // m =  1

    double overlap_y = -1 * factor * center2_orb21_r[T1][T2][L1][N1][L2].at(N2).cal_overlap(origin_point, distance, m1, 2,
                                                                                            m2); // m = -1

    double overlap_z = factor * center2_orb21_r[T1][T2][L1][N1][L2].at(N2).cal_overlap(origin_point, distance, m1, 0,
                                                                                       m2); // m =  0

    ModuleBase::Vector3<double> temp_prp = ModuleBase::Vector3<double>(overlap_x, overlap_y, overlap_z) + R1 * overlap_o;

    return temp_prp;
}
ModuleBase::Vector3<double> cal_r_overlap_R::get_psi_r_gradpsi(const ModuleBase::Vector3<double>& R1,
                                                               const int& T1,
                                                               const int& L1,
                                                               const int& m1,
                                                               const int& N1,
                                                               const ModuleBase::Vector3<double>& R2,
                                                               const int& T2,
                                                               const int& L2,
                                                               const int& m2,
                                                               const int& N2,
                                                               const ModuleBase::Vector3<double>& Efield,
                                                               const ModuleBase::Vector3<double>& dR)
{
    ModuleBase::Vector3<double> origin_point(0.0, 0.0, 0.0);
    double factor = sqrt(ModuleBase::FOUR_PI / 3.0);
    const ModuleBase::Vector3<double>& distance = R2 - R1;

    ModuleBase::Vector3<double> grad_o = center2_orb11[T1][T2][L1][N1][L2].at(N2).cal_grad_overlap(origin_point, distance, m1, m2);

    ModuleBase::Vector3<double> grad_rx = -1 * factor
                                          * center2_orb21_r[T1][T2][L1][N1][L2].at(N2).cal_grad_overlap(origin_point,
                                                                                                        distance,
                                                                                                        m1,
                                                                                                        1,
                                                                                                        m2); // m =  1

    ModuleBase::Vector3<double> grad_ry = -1 * factor
                                          * center2_orb21_r[T1][T2][L1][N1][L2].at(N2).cal_grad_overlap(origin_point,
                                                                                                        distance,
                                                                                                        m1,
                                                                                                        2,
                                                                                                        m2); // m = -1

    ModuleBase::Vector3<double> grad_rz = factor
                                          * center2_orb21_r[T1][T2][L1][N1][L2].at(N2).cal_grad_overlap(origin_point,
                                                                                                        distance,
                                                                                                        m1,
                                                                                                        0,
                                                                                                        m2); // m =  0

    ModuleBase::Vector3<double> temp_prp = Efield[0] * grad_rx + Efield[1] * grad_ry + Efield[2] * grad_rz + (Efield * (R1 - dR)) * grad_o;

    return temp_prp;
}
void cal_r_overlap_R::get_psi_r_beta(const UnitCell& ucell,
                                     std::vector<std::vector<double>>& nlm,
                                     const ModuleBase::Vector3<double>& R1,
                                     const int& T1,
                                     const int& L1,
                                     const int& m1,
                                     const int& N1,
                                     const ModuleBase::Vector3<double>& R2,
                                     const int& T2)
{
    ModuleBase::Vector3<double> origin_point(0.0, 0.0, 0.0);
    double factor = sqrt(ModuleBase::FOUR_PI / 3.0);
    const ModuleBase::Vector3<double>& distance = R2 - R1;
    const NonlocalInfoBase& infoNL_ = *ucell.infoNL;
    const int nproj = infoNL_.get_nproj(T2);
    nlm.resize(4);
    if (nproj == 0)
    {
        for (int i = 0; i < 4; i++)
        {
            nlm[i].resize(1);
        }
        return;
    }

    int natomwfc = 0;
    for (int ip = 0; ip < nproj; ip++)
    {
        const int L2 = infoNL_.get_proj_L(T2, ip); // mohan add 2021-05-07
        natomwfc += 2 * L2 + 1;
    }
    for (int i = 0; i < 4; i++)
    {
        nlm[i].resize(natomwfc);
    }
    int index = 0;
    for (int ip = 0; ip < nproj; ip++)
    {
        const int L2 = infoNL_.get_proj_L(T2, ip);
        for (int m2 = 0; m2 < 2 * L2 + 1; m2++)
        {
            double overlap_o = center2_orb11_nonlocal[T1][T2][L1][N1].at(ip).cal_overlap(origin_point, distance, m1, m2);

            double overlap_x = -1 * factor
                               * center2_orb21_r_nonlocal[T1][T2][L1][N1].at(ip).cal_overlap(origin_point,
                                                                                             distance,
                                                                                             m1,
                                                                                             1,
                                                                                             m2); // m =  1

            double overlap_y = -1 * factor
                               * center2_orb21_r_nonlocal[T1][T2][L1][N1].at(ip).cal_overlap(origin_point,
                                                                                             distance,
                                                                                             m1,
                                                                                             2,
                                                                                             m2); // m = -1

            double overlap_z = factor
                               * center2_orb21_r_nonlocal[T1][T2][L1][N1].at(ip).cal_overlap(origin_point,
                                                                                             distance,
                                                                                             m1,
                                                                                             0,
                                                                                             m2); // m =  0

            // nlm[index] = ModuleBase::Vector3<double>(overlap_x, overlap_y, overlap_z) + R1 * overlap_o;

            // nlm[index] = ModuleBase::Vector3<double>(overlap_o, overlap_y, overlap_z);// + R1 * overlap_o;
            nlm[0][index] = overlap_o;
            nlm[1][index] = overlap_x + (R1 * overlap_o).x;
            nlm[2][index] = overlap_y + (R1 * overlap_o).y;
            nlm[3][index] = overlap_z + (R1 * overlap_o).z;
            index++;
        }
    }
}

void cal_r_overlap_R::cal_psi_r_psi_sparse(const UnitCell& ucell,
                                           const ModuleBase::Vector3<double>& R_car,
                                           std::map<size_t, std::map<size_t, double>> (&sparse)[3]) const
{
    const int npol = PARAM.globalv.npol;
    // Radial functions with the local rows or columns of their orbitals.
    struct Shell
    {
        int it, ia, iL, iN;
        int first; // orbital with m = 0, without spin
        std::vector<int> local;
    };
    const auto add_orbital = [this, npol](const int iw, std::vector<Shell>& shells) {
        const int orbital = iw / npol;
        const int first = orbital - iw2im[orbital];
        if (shells.empty() || shells.back().first != first)
        {
            shells.push_back({iw2it[orbital], iw2ia[orbital], iw2iL[orbital], iw2iN[orbital], first, {}});
        }
        shells.back().local.push_back(iw);
    };
    std::vector<Shell> row_shells;
    std::vector<Shell> col_shells;
    for (int irow = 0; irow < this->ParaV->get_row_size(); ++irow)
    {
        const int iw = this->ParaV->local2global_row(irow);
        add_orbital(iw, row_shells);
        for (std::map<size_t, std::map<size_t, double>>& component: sparse)
        {
            component[iw];
        }
    }
    for (int icol = 0; icol < this->ParaV->get_col_size(); ++icol)
    {
        add_orbital(this->ParaV->local2global_col(icol), col_shells);
    }

    const double factor = sqrt(ModuleBase::FOUR_PI / 3.0);
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        Center2_Orb::Orb11::Displacement displacement;
        std::vector<double> overlap_o;
        std::vector<double> overlap_r; // [m1][m][m2], m = 0, 1, -1 for z, x, y
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
        for (int ishell1 = 0; ishell1 < static_cast<int>(row_shells.size()); ++ishell1)
        {
            const Shell& shell1 = row_shells[ishell1];
            const ModuleBase::Vector3<double> tau1 = ucell.atoms[shell1.it].tau[shell1.ia] * ucell.lat0;
            for (std::size_t ishell2 = 0; ishell2 < col_shells.size(); ++ishell2)
            {
                const Shell& shell2 = col_shells[ishell2];
                if (ishell2 == 0 || shell2.it != col_shells[ishell2 - 1].it || shell2.ia != col_shells[ishell2 - 1].ia)
                {
                    displacement.set(tau1, (ucell.atoms[shell2.it].tau[shell2.ia] + R_car) * ucell.lat0);
                }
                const int count_2 = 2 * shell2.iL + 1;
                overlap_o.resize((2 * shell1.iL + 1) * count_2);
                center2_orb11.at(shell1.it).at(shell2.it).at(shell1.iL).at(shell1.iN).at(shell2.iL).at(shell2.iN)
                    .cal_overlap(displacement, overlap_o.data());
                center2_orb21_r.at(shell1.it).at(shell2.it).at(shell1.iL).at(shell1.iN).at(shell2.iL).at(shell2.iN)
                    .cal_overlap(displacement, overlap_r);
                for (const int iw1: shell1.local)
                {
                    for (const int iw2: shell2.local)
                    {
                        // The spin-off-diagonal terms are zero and the two diagonal ones are equal.
                        if (iw1 % npol != iw2 % npol)
                        {
                            continue;
                        }
                        const int m1 = iw1 / npol - shell1.first;
                        const int m2 = iw2 / npol - shell2.first;
                        const double* r_z = overlap_r.data() + 3 * m1 * count_2;
                        const ModuleBase::Vector3<double> value
                            = ModuleBase::Vector3<double>(-factor * r_z[count_2 + m2],
                                                          -factor * r_z[2 * count_2 + m2],
                                                          factor * r_z[m2])
                              + tau1 * overlap_o[m1 * count_2 + m2];
                        for (int direction = 0; direction < 3; ++direction)
                        {
                            if (std::abs(value[direction]) > sparse_threshold)
                            {
                                sparse[direction].at(iw1)[iw2] = value[direction];
                            }
                        }
                    }
                }
            }
        }
    }
}

void cal_r_overlap_R::out_rR(const UnitCell& ucell, const Grid_Driver& gd, const int& istep, const int precision)
{
    ModuleBase::TITLE("cal_r_overlap_R", "out_rR");
    ModuleBase::timer::start("cal_r_overlap_R", "out_rR");

    int step = istep;
    // set R coor range
    int R_minX = int(-gd.getGlayerX_minus());
    int R_minY = int(-gd.getGlayerY_minus());
    int R_minZ = int(-gd.getGlayerZ_minus());

    int R_x = gd.getGlayerX() + gd.getGlayerX_minus();
    int R_y = gd.getGlayerY() + gd.getGlayerY_minus();
    int R_z = gd.getGlayerZ() + gd.getGlayerZ_minus();

    std::set<Abfs::Vector3_Order<int>> all_R_coor;
    for (int ix = 0; ix < R_x; ix++)
    {
        for (int iy = 0; iy < R_y; iy++)
        {
            for (int iz = 0; iz < R_z; iz++)
            {
                Abfs::Vector3_Order<int> temp_R(ix + R_minX, iy + R_minY, iz + R_minZ);
                all_R_coor.insert(temp_R);
            }
        }
    }

    // calculate rR matrix
    int output_R_number = 0;
    ModuleIO::SparseWriteOptions single_R_options;
    single_R_options.threshold = sparse_threshold;
    single_R_options.binary = binary;
    single_R_options.precision = precision;
    single_R_options.reduce = true;
    single_R_options.temp_dir = PARAM.globalv.global_out_dir;

    std::stringstream tem1;
    tem1 << PARAM.globalv.global_out_dir << "tmp-rr.csr";
    std::ofstream ofs_tem1;

    if (GlobalV::DRANK == 0)
    {
        if (binary)
        {
            ofs_tem1.open(tem1.str().c_str(), std::ios::binary);
        }
        else
        {
            ofs_tem1.open(tem1.str().c_str());
        }
        if (!ofs_tem1.is_open())
        {
            ModuleBase::WARNING_QUIT("cal_r_overlap_R::out_rR", "Cannot open temporary sparse matrix file: " + tem1.str());
        }
    }

    for (auto& R_coor: all_R_coor)
    {
        std::map<size_t, std::map<size_t, double>> psi_r_psi_sparse[3];

        int dRx = R_coor.x;
        int dRy = R_coor.y;
        int dRz = R_coor.z;

        ModuleBase::Vector3<double> R_car = ModuleBase::Vector3<double>(dRx, dRy, dRz) * ucell.latvec;

        this->cal_psi_r_psi_sparse(ucell, R_car, psi_r_psi_sparse);

        int rR_nonzero_num[3] = {0, 0, 0};
        for (int direction = 0; direction < 3; ++direction)
        {
            for (auto& row_loop: psi_r_psi_sparse[direction])
            {
                rR_nonzero_num[direction] += row_loop.second.size();
            }
        }

        Parallel_Reduce::reduce_all(rR_nonzero_num, 3);

        if (ModuleIO::detail::rr_sparse_has_payload(rR_nonzero_num))
        {
            output_R_number++;

            if (GlobalV::DRANK == 0)
            {
                if (binary)
                {
                    ofs_tem1.write(reinterpret_cast<char*>(&dRx), sizeof(int));
                    ofs_tem1.write(reinterpret_cast<char*>(&dRy), sizeof(int));
                    ofs_tem1.write(reinterpret_cast<char*>(&dRz), sizeof(int));
                }
                else
                {
                    ofs_tem1 << dRx << " " << dRy << " " << dRz << std::endl;
                }
            }

            for (int direction = 0; direction < 3; ++direction)
            {
                if (GlobalV::DRANK == 0)
                {
                    if (binary)
                    {
                        ofs_tem1.write(reinterpret_cast<char*>(&rR_nonzero_num[direction]), sizeof(int));
                    }
                    else
                    {
                        ofs_tem1 << rR_nonzero_num[direction] << std::endl;
                    }
                }

                if (rR_nonzero_num[direction])
                {
                    ModuleIO::output_single_R(ofs_tem1, psi_r_psi_sparse[direction], *(this->ParaV), single_R_options);
                }
                else
                {
                    // do nothing
                }
            }
        }
    }

    if (GlobalV::DRANK == 0)
    {
        std::stringstream ssr;
        if (PARAM.inp.calculation == "md" && !PARAM.inp.out_app_flag)
        {
            ssr << PARAM.globalv.global_matrix_dir << "rrg" << step << ".csr";
        }
        else
        {
            ssr << PARAM.globalv.global_out_dir << "rr.csr";
        }

        ofs_tem1.close();
        ModuleIO::detail::finalize_rr_sparse_file(ssr.str(),
                                                  tem1.str(),
                                                  step,
                                                  PARAM.globalv.nlocal,
                                                  output_R_number,
                                                  binary,
                                                  PARAM.inp.calculation == "md" && PARAM.inp.out_app_flag && step,
                                                  "cal_r_overlap_R::out_rR");

        std::remove(tem1.str().c_str());
    }

    ModuleBase::timer::end("cal_r_overlap_R", "out_rR");
    return;
}

void cal_r_overlap_R::out_rR_other(const UnitCell& ucell,
                                   const int& istep,
                                   const std::set<Abfs::Vector3_Order<int>>& output_R_coor,
                                   const int precision)
{
    ModuleBase::TITLE("cal_r_overlap_R", "out_rR_other");
    ModuleBase::timer::start("cal_r_overlap_R", "out_rR_other");

    // calculate rR matrix
    int output_R_number = 0;
    int step = istep;
    ModuleIO::SparseWriteOptions single_R_options;
    single_R_options.threshold = sparse_threshold;
    single_R_options.binary = binary;
    single_R_options.precision = precision;
    single_R_options.reduce = true;
    single_R_options.temp_dir = PARAM.globalv.global_out_dir;

    std::stringstream tem1;
    tem1 << PARAM.globalv.global_out_dir << "tmp-rr-other.csr";
    std::ofstream ofs_tem1;
    if (GlobalV::DRANK == 0)
    {
        if (binary)
        {
            ofs_tem1.open(tem1.str().c_str(), std::ios::binary);
        }
        else
        {
            ofs_tem1.open(tem1.str().c_str());
        }
        if (!ofs_tem1.is_open())
        {
            ModuleBase::WARNING_QUIT("cal_r_overlap_R::out_rR_other", "Cannot open temporary sparse matrix file: " + tem1.str());
        }
    }

    std::stringstream ssr;
    if (PARAM.inp.calculation == "md" && !PARAM.inp.out_app_flag)
    {
        ssr << PARAM.globalv.global_matrix_dir << "rrg" << step << ".csr";
    }
    else
    {
        ssr << PARAM.globalv.global_out_dir << "rr.csr";
    }

    for (auto& R_coor: output_R_coor)
    {
        std::map<size_t, std::map<size_t, double>> psi_r_psi_sparse[3];

        int dRx = R_coor.x;
        int dRy = R_coor.y;
        int dRz = R_coor.z;

        ModuleBase::Vector3<double> R_car = ModuleBase::Vector3<double>(dRx, dRy, dRz) * ucell.latvec;

        this->cal_psi_r_psi_sparse(ucell, R_car, psi_r_psi_sparse);

        int rR_nonzero_num[3] = {0, 0, 0};
        for (int direction = 0; direction < 3; ++direction)
        {
            for (auto& row_loop: psi_r_psi_sparse[direction])
            {
                rR_nonzero_num[direction] += row_loop.second.size();
            }
        }

        Parallel_Reduce::reduce_all(rR_nonzero_num, 3);

        if (!ModuleIO::detail::rr_sparse_has_payload(rR_nonzero_num))
        {
            continue;
        }
        output_R_number++;

        if (GlobalV::DRANK == 0)
        {
            if (binary) // .dat
            {
                ofs_tem1.write(reinterpret_cast<char*>(&dRx), sizeof(int));
                ofs_tem1.write(reinterpret_cast<char*>(&dRy), sizeof(int));
                ofs_tem1.write(reinterpret_cast<char*>(&dRz), sizeof(int));
            }
            else // .txt
            {
                ofs_tem1 << dRx << " " << dRy << " " << dRz << std::endl;
            }
        }

        for (int direction = 0; direction < 3; ++direction)
        {
            if (GlobalV::DRANK == 0)
            {
                if (binary)
                {
                    ofs_tem1.write(reinterpret_cast<char*>(&rR_nonzero_num[direction]), sizeof(int));
                }
                else
                {
                    ofs_tem1 << rR_nonzero_num[direction] << std::endl;
                }
            }

            if (rR_nonzero_num[direction])
            {
                ModuleIO::output_single_R(ofs_tem1, psi_r_psi_sparse[direction], *(this->ParaV), single_R_options);
            }
            else
            {
                // do nothing
            }
        }
    }

    if (GlobalV::DRANK == 0)
    {
        ofs_tem1.close();
        ModuleIO::detail::finalize_rr_sparse_file(ssr.str(),
                                                  tem1.str(),
                                                  step,
                                                  PARAM.globalv.nlocal,
                                                  output_R_number,
                                                  binary,
                                                  PARAM.inp.calculation == "md" && PARAM.inp.out_app_flag && step,
                                                  "cal_r_overlap_R::out_rR_other");
        std::remove(tem1.str().c_str());
    }

    ModuleBase::timer::end("cal_r_overlap_R", "out_rR_other");
    return;
}
