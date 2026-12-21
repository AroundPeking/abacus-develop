#include "source_lcao/hamilt_lcao.h"
#include "source_lcao/hamilt_lcao_factory.h"
#include "source_base/memory_recorder.h"
#include "source_base/timer.h"
#include "source_pw/module_pwdft/dftu_base.h"
#include "source_lcao/setup_exx.h"
#include "source_lcao/setup_deepks.h"
#include "source_estate/module_dm/density_matrix.h"
#include "source_estate/module_pot/potential_new.h"
#include "source_hamilt/module_hcontainer/hcontainer_funcs.h"
#include <vector>
#ifdef __MLALGO
#include "source_lcao/module_deepks/lcao_deepks.h"
#endif
#ifdef __EXX
#include "source_lcao/module_ri/exx_lri_interface.h"
#include "module_operator_lcao/op_exx_lcao.h"
#endif

#include "module_operator_lcao/operator_lcao.h"
#include "module_operator_lcao/overlap.h"
#if defined(__ROCM) || defined(__CUDA)
#include "source_hamilt/module_hcontainer/hcontainer_fold.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>


namespace hamilt
{

template <typename TK, typename TR>
HamiltLCAO<TK, TR>::HamiltLCAO(const UnitCell& ucell,
                               const Grid_Driver& grid_d,
                               const Parallel_Orbitals* paraV,
                               const K_Vectors& kv_in,
                               const TwoCenterIntegrator& intor_overlap_orb,
                               const std::vector<double>& orb_cutoff)
{
    this->classname = "HamiltLCAO";

    this->kv = &kv_in;

    // initialize the overlap matrix;
    // hR is also allocated so the Overlap node never receives a null hR_in
    // (hsk stays null: this vacuum path has no k-space matrix and never calls init())
    this->hR.reset(new HContainer<TR>(paraV));
    this->sR.reset(new HContainer<TR>(paraV));

    this->getOperator() = new Overlap<OperatorLCAO<TK, TR>>(this->hsk.get(),
                                                               this->kv->kvec_d, this->hR.get(), this->sR.get(),
                                                               &ucell, orb_cutoff, &grid_d,
                                                               &intor_overlap_orb);
}

template <typename TK, typename TR>
HamiltLCAO<TK, TR>::HamiltLCAO(const UnitCell& ucell,
                               const Grid_Driver& grid_d,
                               const Parallel_Orbitals* paraV,
                               elecstate::Potential* pot_in,
                               const K_Vectors& kv_in,
                               const TwoCenterBundle& two_center_bundle,
                               const LCAO_Orbitals& orb,
                               module_dm::DensityMatrix<TK, double>* DM_in,
                               Plus_U_Base* p_dftu, // mohan add 2025-11-05
                               Setup_DeePKS<TK> &deepks,
                               const int istep,
                               Exx_NAO<TK> &exx_nao,
                               const Exx_Info& exx_info,
                               const Input_para& inp,
                               const bool load_exx_flag)
{
    this->classname = "HamiltLCAO";

    this->kv = &kv_in;

    // snapshot INPUT flags used later by getHR_vector/updateHk/refresh,
    // so those methods do not read global PARAM
    this->nspin = inp.nspin;
    this->vl_in_h = inp.vl_in_h;

    // Real space Hamiltonian is inited with template TR
    this->hR.reset(new HContainer<TR>(paraV));
    this->sR.reset(new HContainer<TR>(paraV));
    this->hsk.reset(new HS_Matrix_K<TK>(paraV));

    // Effective potential term (\sum_r <psi(r)|Veff(r)|psi(r)>) is registered without template
    std::vector<std::string> pot_register_in;
    if (inp.vl_in_h)
    {
        if (inp.vion_in_h) { pot_register_in.push_back("local"); }
        if (inp.vh_in_h)   { pot_register_in.push_back("hartree"); }
        pot_register_in.push_back("xc");
        if (inp.imp_sol)     { pot_register_in.push_back("surchem"); }
        if (inp.efield_flag) { pot_register_in.push_back("efield"); }
        if (inp.gate_flag)   { pot_register_in.push_back("gatefield"); }
        if (inp.esolver_type == "tddft") { pot_register_in.push_back("tddft"); }
        if (inp.ml_exx) { pot_register_in.push_back("ml_exx"); } // sunliang
    }

    // Gamma_only case to initialize HamiltLCAO
    LcaoOpsBundle<TK, TR> bundle;
    if (std::is_same<TK, double>::value)
    {
        bundle = build_gamma_ops<TK, TR>(ucell, grid_d, paraV, pot_in, two_center_bundle,
                                         orb, DM_in, p_dftu, deepks, inp, pot_register_in,
                                         this->kv, this->hsk.get(), this->hR.get(), this->sR.get());
    }
    // multi-k-points case to initialize HamiltLCAO, ops will be used
    else if (std::is_same<TK, std::complex<double>>::value)
    {
        bundle = build_multik_ops<TK, TR>(ucell, grid_d, paraV, pot_in, two_center_bundle,
                                          orb, DM_in, p_dftu, deepks, inp, pot_register_in,
                                          this->kv, this->hsk.get(), this->hR.get(), this->sR.get());
    }
    this->getOperator() = bundle.ops;
#ifdef __MLALGO
    this->V_delta_R = bundle.v_delta_R;
#endif

#ifdef __EXX
    if (exx_info.info_global.cal_exx)
    {
        // Peize Lin add 2016-12-03
        // set xc type before the first cal of xc in pelec->init_scf
        // and calculate Cs, Vs
        // Keep exact exchange in H(R) for every workflow. For RT-TDDFT the
        // factory selects complex H(R) when EXX is active, so the operator
        // chain folds the complete Hamiltonian with one common TD phase.
        const std::vector<int> orbital_ijr = this->hR->get_ijr_info();
        const size_t orbital_nnr = this->hR->get_nnr();
        Operator<TK>* exx = new OperatorEXX<OperatorLCAO<TK, TR>>(this->hsk.get(),
                                                                  this->hR.get(), ucell, *this->kv,
                                                                  exx_nao.exd.get(), exx_nao.exc.get(),
                                                                  exx_info, Add_Hexx_Type::R, istep,
                                                                  load_exx_flag);
        this->getOperator()->add(exx);
        if (this->hR->get_nnr() != orbital_nnr)
        {
            this->orbital_ijr_ = orbital_ijr;
        }
    }
#endif

    // if NSPIN==2, HR should be separated into two parts, save HR into this->hRS2
    int memory_fold = 1;
    if (this->nspin == 2)
    {
        this->hRS2.resize(this->hR->get_nnr() * 2);
        this->hR->allocate(this->hRS2.data(), 0);
        memory_fold = 2;
    }

    ModuleBase::Memory::record("HamiltLCAO::hR", this->hR->get_memory_size() * memory_fold);
    ModuleBase::Memory::record("HamiltLCAO::sR", this->sR->get_memory_size());
}

template <typename TK, typename TR>
std::vector<HContainer<TR>*> HamiltLCAO<TK, TR>::getHR_vector()
{
    if (this->nspin == 2)
    {
        const int nnr = this->hRS2.size() / 2;
        this->hr_spin_up_.reset(new HContainer<TR>(*this->hR, this->hRS2.data()));
        this->hr_spin_dn_.reset(new HContainer<TR>(*this->hR, this->hRS2.data() + nnr));
        return {this->hr_spin_up_.get(), this->hr_spin_dn_.get()};
    }
    else
    {
        return {this->hR.get()};
    }
}

template <typename TK, typename TR>
OperatorLCAO<TK, TR>* HamiltLCAO<TK, TR>::getOperatorLCAO()
{
    if (this->ops_lcao_ == nullptr)
    {
        this->ops_lcao_ = dynamic_cast<OperatorLCAO<TK, TR>*>(this->ops);
    }
    return this->ops_lcao_;
}

// case for multi-k-points
template <typename TK, typename TR>
void HamiltLCAO<TK, TR>::matrix(MatrixBlock<TK>& hk_in, MatrixBlock<TK>& sk_in)
{
    OperatorLCAO<TK, TR>* const op = this->getOperatorLCAO();
    assert(op != nullptr);
    op->matrixHk(hk_in, sk_in);
}

template <typename TK, typename TR>
void HamiltLCAO<TK, TR>::updateHk(const int ik)
{
    ModuleBase::TITLE("HamiltLCAO", "updateHk");
    ModuleBase::timer::start("HamiltLCAO", "updateHk");

    // update global spin index
    if (this->nspin == 2)
    {
        // if Veff is added and current_spin is changed, refresh HR
        if (this->vl_in_h && this->kv->isk[ik] != this->current_spin)
        {
            // change data pointer of HR
            this->hR->allocate(this->hRS2.data() + this->hRS2.size() / 2 * this->kv->isk[ik], 0);
            if (this->refresh_times > 0)
            {
                this->refresh_times--;
                this->getOperatorLCAO()->set_hr_done(false);
            }
        }
        this->current_spin = this->kv->isk[ik];
        this->getOperatorLCAO()->set_current_spin(this->kv->isk[ik]);
    }
    this->getOperator()->init(ik);
    ModuleBase::timer::end("HamiltLCAO", "updateHk");
}

template <typename TK, typename TR>
void HamiltLCAO<TK, TR>::refresh(bool yes)
{
    ModuleBase::TITLE("HamiltLCAO", "refresh");
    if(yes)
    {
        this->getOperatorLCAO()->set_hr_done(false);
        if (this->nspin == 2)
        {
            this->refresh_times = 1;
            this->current_spin = 0;
            if (this->hR->get_nnr() != this->hRS2.size() / 2)
            {
                // operator has changed, resize hRS2
                this->hRS2.resize(this->hR->get_nnr() * 2);
            }
            this->hR->allocate(this->hRS2.data(), 0);
        }
    }
    else {
        this->getOperatorLCAO()->set_hr_done(true);
        this->refresh_times = 0;
        if (this->nspin == 2)
        {
            // HR has been loaded from file into both halves of hRS2.
            // Reset to spin-up; updateHk will switch pointers as needed.
            this->current_spin = 0;
            this->hR->allocate(this->hRS2.data(), 0);
        }
    }
}

namespace
{
#if defined(__ROCM) || defined(__CUDA)
inline bool holds_complex(const double*)
{
    return false;
}
inline bool holds_complex(const std::complex<double>*)
{
    return true;
}

// X(k) = sum_R exp(2 pi i k.R) X(R) for every k of kvec on the GPU, local column-major blocks.
template <typename TR>
bool fold_to_k(const HContainer<TR>& c, const std::vector<double>& kvec, const int nrow, const int ncol,
               std::complex<double>* out)
{
    std::vector<FoldHip::Pair> pairs;
    std::vector<int> R;
    if (!fold_layout(c, pairs, R))
    {
        return false;
    }
    FoldHip::fold(pairs, R, c.get_wrapper(), holds_complex(c.get_wrapper()), c.get_nnr(), kvec, nrow, ncol, out);
    return true;
}

// Gamma-only H(k) is real; that path keeps updateHk.
template <typename TR>
bool fold_to_k(const HContainer<TR>&, const std::vector<double>&, const int, const int, double*)
{
    return false;
}

template <typename T>
double max_difference(const T* a, const T* b, const size_t n, double* scale)
{
    double diff = 0.0;
    for (size_t i = 0; i < n; ++i)
    {
        diff = std::max(diff, static_cast<double>(std::abs(a[i] - b[i])));
        *scale = std::max(*scale, static_cast<double>(std::abs(b[i])));
    }
    return diff;
}
#endif
} // namespace

template <typename TK, typename TR>
bool HamiltLCAO<TK, TR>::updateHks(const std::vector<int>& iks, std::vector<TK>& hk, std::vector<TK>& sk,
                                   bool* sk_same)
{
#if defined(__ROCM) || defined(__CUDA)
    if (iks.empty() || !gpu_fold_enabled() || (this->nspin != 1 && this->nspin != 4) || !this->hR || !this->sR || !this->hsk)
    {
        return false;
    }
    ModuleBase::timer::start("HamiltLCAO", "updateHks");
    // H(R) and the reference H(k), S(k) of the first k point, as every operator builds them
    this->updateHk(iks[0]);
    const Parallel_Orbitals* pv = this->hsk->get_pv();
    const int nrow = pv->get_row_size();
    const int ncol = pv->get_col_size();
    const size_t nloc = static_cast<size_t>(nrow) * ncol;
    std::vector<double> kvec;
    kvec.reserve(3 * iks.size());
    for (const int ik: iks)
    {
        const ModuleBase::Vector3<double>& k = this->kv->kvec_d[ik];
        kvec.push_back(k.x);
        kvec.push_back(k.y);
        kvec.push_back(k.z);
    }
    hk.resize(nloc * iks.size());
    if (sk_same != nullptr)
    {
        *sk_same = false;
    }
    // S(R) does not change while this Hamiltonian lives: a caller that still holds the S(k) of iks
    // returned before gets none, once the S(k) of the first k point matches what was returned.
    bool reuse_sk = false;
    const auto returned = this->sk_returned_.find(iks);
    if (sk_same != nullptr && returned != this->sk_returned_.end() && returned->second.size() == nloc)
    {
        double scale = 0.0;
        const double diff = max_difference(returned->second.data(), this->hsk->get_sk(), nloc, &scale);
        reuse_sk = diff <= 1e-10 * std::max(1.0, scale);
    }
    if (reuse_sk)
    {
        std::vector<TK>().swap(sk);
    }
    else
    {
        sk.resize(nloc * iks.size());
    }
    bool ok = false;
    try
    {
        ModuleBase::timer::start("HamiltLCAO", "fold_hk");
        ok = fold_to_k(*this->hR, kvec, nrow, ncol, hk.data());
        // Terms kept apart from H(R) (exact exchange on the BvK cells) change only between
        // outer steps: fold them once per change and k-point list, keep at most their own size.
        for (OperatorLCAO<TK, TR>* op = this->getOperatorLCAO(); ok && op != nullptr;
             op = dynamic_cast<OperatorLCAO<TK, TR>*>(op->next_op))
        {
            int version = -1;
            const HContainer<TR>* term = op->separate_hR(&version);
            if (term == nullptr || version < 0)
            {
                continue;
            }
            if (version != this->separate_version_)
            {
                this->separate_hk_.clear();
                this->separate_version_ = version;
            }
            std::vector<TK> folded;
            const std::vector<TK>* add = nullptr;
            const auto found = this->separate_hk_.find(iks);
            if (found != this->separate_hk_.end())
            {
                add = &found->second;
            }
            else
            {
                folded.resize(hk.size());
                ok = fold_to_k(*term, kvec, nrow, ncol, folded.data());
                size_t held = folded.size();
                for (const auto& entry: this->separate_hk_)
                {
                    held += entry.second.size();
                }
                if (ok && held * sizeof(TK) <= term->get_memory_size())
                {
                    add = &(this->separate_hk_[iks] = std::move(folded));
                }
                else
                {
                    add = &folded;
                }
            }
            for (size_t i = 0; ok && i < hk.size(); ++i)
            {
                hk[i] += (*add)[i];
            }
        }
        ModuleBase::timer::end("HamiltLCAO", "fold_hk");
        if (ok && !reuse_sk)
        {
            ModuleBase::timer::start("HamiltLCAO", "fold_sk");
            ok = fold_to_k(*this->sR, kvec, nrow, ncol, sk.data());
            ModuleBase::timer::end("HamiltLCAO", "fold_sk");
        }
    }
    catch (const std::exception& error)
    {
        std::fprintf(stderr, "%s\n", error.what());
        ok = false;
    }
    if (ok)
    {
        // Operators that add to H(k) itself, or another H(k) layout, show up here.
        double scale = 0.0;
        double diff = max_difference(hk.data(), this->hsk->get_hk(), nloc, &scale);
        if (!reuse_sk)
        {
            diff = std::max(diff, max_difference(sk.data(), this->hsk->get_sk(), nloc, &scale));
        }
        ok = diff <= 1e-10 * std::max(1.0, scale);
        if (!ok)
        {
            std::fprintf(stderr, "GPU fold: H(k) differs from updateHk by %.3e, using updateHk\n", diff);
        }
        else if (reuse_sk)
        {
            *sk_same = true;
        }
        else if ((this->sk_returned_.size() + 1) * nloc * sizeof(TK) <= this->sR->get_memory_size())
        {
            this->sk_returned_[iks].assign(sk.begin(), sk.begin() + nloc);
        }
    }
    ModuleBase::timer::end("HamiltLCAO", "updateHks");
    return ok;
#else
    return false;
#endif
}

// get Operator base class pointer
template <typename TK, typename TR>
Operator<TK>*& HamiltLCAO<TK, TR>::getOperator()
{
    return this->ops;
}

template <typename TK, typename TR>
void HamiltLCAO<TK, TR>::updateSk(
    const int ik,
    const int hk_type)
{
    ModuleBase::TITLE("HamiltLCAO", "updateSk");
    ModuleBase::timer::start("HamiltLCAO", "updateSk");

    ModuleBase::GlobalFunc::ZEROS(this->getSk(), this->hsk->get_size());

    if (hk_type == 1) // collumn-major matrix for SK
    {
        const int nrow = this->hsk->get_pv()->get_row_size();
        hamilt::folding_HR(*this->sR, this->getSk(), this->kv->kvec_d[ik], nrow, 1);
    }
    else if (hk_type == 0) // row-major matrix for SK
    {
        const int ncol = this->hsk->get_pv()->get_col_size();
        hamilt::folding_HR(*this->sR, this->getSk(), this->kv->kvec_d[ik], ncol, 0);
    }
    else
    {
        ModuleBase::WARNING_QUIT("updateSk", "the value of hk_type is incorrect.");
    }

    ModuleBase::timer::end("HamiltLCAO", "updateSk");
}

// case for nspin<4, gamma-only k-point
template class HamiltLCAO<double, double>;
// case for nspin<4, multi-k-points
template class HamiltLCAO<std::complex<double>, double>;
// case for nspin == 4, non-collinear spin case
template class HamiltLCAO<std::complex<double>, std::complex<double>>;
} // namespace hamilt
