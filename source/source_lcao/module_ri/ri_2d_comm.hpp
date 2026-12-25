//=======================
// AUTHOR : Peize Lin
// DATE :   2022-08-17
//=======================

#ifndef RI_2D_COMM_HPP
#define RI_2D_COMM_HPP
#include "ri_2d_comm.h"
#include "ri_util.h"
#include "source_base/tool_title.h"
#include "source_base/timer.h"
#include "source_lcao/lcao_domain.h"
#include "source_io/module_parameter/parameter.h"
#include <Comm/Comm_Assemble/Comm_Assemble.h>
#include <Comm/example/Communicate_Map-1.h>
#include <Comm/example/Communicate_Map-2.h>
#include <RI/comm/example/Communicate_Map_Period.h>
#include <RI/comm/mix/Communicate_Tensors_Map.h>
#include <RI/comm/mix/Communicate_Tensors_Map_Judge.h>
#include <RI/global/Global_Func-2.h>

#include <climits>
#include <cmath>
#include <string>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

inline RI::Tensor<double> tensor_conj(const RI::Tensor<double>& t) { return t; }
inline RI::Tensor<std::complex<double>> tensor_conj(const RI::Tensor<std::complex<double>>& t)
{
    RI::Tensor<std::complex<double>> r(t.shape);
    for (int i = 0; i < t.data->size(); ++i) {
        (*r.data)[i] = std::conj((*t.data)[i]);
    }
    return r;
}
template<typename Tdata, typename Tmatrix>
auto RI_2D_Comm::split_m2D_ktoR(const UnitCell& ucell,
                                const K_Vectors & kv,
                                const std::vector<const Tmatrix*>&mks_2D,
                                const Parallel_2D & pv,
                                const int nspin,
                                const bool spgsym)
-> std::vector<std::map<TA,std::map<TAC,RI::Tensor<Tdata>>>>
{
    return split_m2D_ktoR<Tdata>(ucell, kv, mks_2D, pv, nspin, spgsym, false);
}

template <typename Tdata, typename Tmatrix>
auto RI_2D_Comm::split_m2D_ktoR(const UnitCell& ucell, const K_Vectors& kv,
                                const std::vector<const Tmatrix*>& mks_2D,
                                const Parallel_2D& pv, int nspin, bool spgsym, bool use_fft)
    -> std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>>
{
    if (use_fft)
    {
        std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>> result;
        const bool column_major = ModuleBase::GlobalFunc::IS_COLUMN_MAJOR_KS_SOLVER(PARAM.inp.ks_solver);
        const bool ok = try_exx_fft(ucell, kv, mks_2D, pv, nspin, spgsym, column_major, result);
        if (ok)
        {
            return result;
        }
    }
	ModuleBase::TITLE("RI_2D_Comm","split_m2D_ktoR");
	ModuleBase::timer::start("RI_2D_Comm", "split_m2D_ktoR");
	const TC period = RI_Util::get_Born_vonKarmen_period(kv);
    std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>> mRs_a2D
        = (period == TC{1, 1, 1})
              ? RI_2D_Comm::split_m2D_ktoR_gamma<Tdata, Tmatrix>(ucell, mks_2D, pv, nspin)
              : RI_2D_Comm::split_m2D_ktoR_k<Tdata, Tmatrix>(ucell, kv, mks_2D, pv, nspin, spgsym);
	ModuleBase::timer::end("RI_2D_Comm", "split_m2D_ktoR");
	return mRs_a2D;
}

template<typename Tdata, typename Tmatrix>
auto RI_2D_Comm::split_m2D_ktoR_gamma(const UnitCell& ucell,
                                        const std::vector<const Tmatrix*>& mks_2D,
                                        const Parallel_2D& pv,
                                        const int nspin)
-> std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>>
{
	ModuleBase::TITLE("RI_2D_Comm","split_m2D_ktoR_gamma");
	ModuleBase::timer::start("RI_2D_Comm", "split_m2D_ktoR_gamma");

	const bool column_major = ModuleBase::GlobalFunc::IS_COLUMN_MAJOR_KS_SOLVER(PARAM.inp.ks_solver);
    const std::map<int,int> nspin_k = {{1,1}, {2,2}, {4,1}};
    const double SPIN_multiple = std::map<int, double>{ {1,0.5}, {2,1}, {4,1} }.at(nspin);							// why?
    const TC cell = {0, 0, 0};

    std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>> mRs_a2D(nspin);

    #ifdef _OPENMP
        // pre-init all outer maps mRs_a2D[is_b][iat] to avoid concurrent std::map rebalancing
        for (int is_b = 0; is_b < nspin; ++is_b)
            for (int iat0 = 0; iat0 < ucell.nat; ++iat0)
                mRs_a2D[is_b][iat0];

        std::vector<omp_lock_t> locks(ucell.nat);
        for (auto& l : locks)
            omp_init_lock(&l);
    #endif

    for (int is_k = 0; is_k < nspin_k.at(nspin); ++is_k)
    {
        using Tdata_m = typename Tmatrix::value_type;
        RI::Tensor<Tdata_m> mk_2D
            = RI_Util::Vector_to_Tensor<Tdata_m>(*mks_2D[is_k], pv.get_col_size(), pv.get_row_size());
        const Tdata_m frac = RI::Global_Func::convert<Tdata_m>(SPIN_multiple);
        RI::Tensor<Tdata> mR_2D = RI::Global_Func::convert<Tdata>(mk_2D * frac);

        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
        #endif
        for (int iwt0_2D = 0; iwt0_2D != mR_2D.shape[0]; ++iwt0_2D)
        {
            const int iwt0 = column_major
                ? pv.local2global_col(iwt0_2D)
                : pv.local2global_row(iwt0_2D);
            int iat0, iw0_b, is0_b;
            std::tie(iat0, iw0_b, is0_b) = RI_2D_Comm::get_iat_iw_is_block(ucell, iwt0);
            const int it0 = ucell.iat2it[iat0];
            for (int iwt1_2D = 0; iwt1_2D != mR_2D.shape[1]; ++iwt1_2D)
            {
                const int iwt1 = column_major
                    ? pv.local2global_row(iwt1_2D)
                    : pv.local2global_col(iwt1_2D);
                int iat1, iw1_b, is1_b;
                std::tie(iat1, iw1_b, is1_b) = RI_2D_Comm::get_iat_iw_is_block(ucell, iwt1);
                const int it1 = ucell.iat2it[iat1];

                const int is_b = RI_2D_Comm::get_is_block(is_k, is0_b, is1_b);
              #ifdef _OPENMP
                omp_set_lock(&locks[iat0]);
              #endif
                RI::Tensor<Tdata>& mR_a2D = mRs_a2D[is_b][iat0][{iat1, cell}];
                if (mR_a2D.empty())
                {
                    mR_a2D = RI::Tensor<Tdata>(
                        {static_cast<size_t>(ucell.atoms[it0].nw),
                         static_cast<size_t>(ucell.atoms[it1].nw)});
                }
                mR_a2D(iw0_b, iw1_b) = mR_2D(iwt0_2D, iwt1_2D);
              #ifdef _OPENMP
                omp_unset_lock(&locks[iat0]);
              #endif
            }
        }
    }

    #ifdef _OPENMP
        for (auto& l : locks)
            omp_destroy_lock(&l);

        // prune empty inner maps created by pre-init
        for (int is_b = 0; is_b < nspin; ++is_b)
            for (auto it = mRs_a2D[is_b].begin(); it != mRs_a2D[is_b].end();)
            {
                if (it->second.empty())
                    it = mRs_a2D[is_b].erase(it);
                else
                    ++it;
            }
    #endif

	ModuleBase::timer::end("RI_2D_Comm", "split_m2D_ktoR_gamma");
	return mRs_a2D;
}

template<typename Tdata, typename Tmatrix>
auto RI_2D_Comm::split_m2D_ktoR_k(const UnitCell& ucell,
                                        const K_Vectors& kv,
                                        const std::vector<const Tmatrix*>& mks_2D,
                                        const Parallel_2D& pv,
                                        const int nspin,
                                        const bool spgsym)
-> std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>>
{
	ModuleBase::TITLE("RI_2D_Comm","split_m2D_ktoR_k");
	ModuleBase::timer::start("RI_2D_Comm", "split_m2D_ktoR_k");

	const TC period = RI_Util::get_Born_vonKarmen_period(kv);
	const bool column_major = ModuleBase::GlobalFunc::IS_COLUMN_MAJOR_KS_SOLVER(PARAM.inp.ks_solver);
    const std::map<int,int> nspin_k = {{1,1}, {2,2}, {4,1}};
    const double SPIN_multiple = std::map<int, double>{ {1,0.5}, {2,1}, {4,1} }.at(nspin);							// why?

    std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>> mRs_a2D(nspin);
    #ifdef _OPENMP
    #pragma omp parallel
    #endif
    {
        std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>> mRs_a2D_thread(nspin);
        for (int is_k = 0; is_k < nspin_k.at(nspin); ++is_k)
        {
            const std::vector<int> ik_list = RI_2D_Comm::get_ik_list(kv, is_k);
            const auto cells = RI_Util::get_Born_von_Karmen_cells(period);
            #pragma omp for schedule(dynamic)
            for (size_t icell = 0; icell < cells.size(); ++icell)
            {
                const TC& cell = cells[icell];
                RI::Tensor<Tdata> mR_2D;
                int ik_full = 0;
                for (const int ik : ik_list)
                {
                    auto set_mR_2D = [&mR_2D](auto&& mk_frac)
                    {
                        if (mR_2D.empty())
                            { mR_2D = RI::Global_Func::convert<Tdata>(mk_frac); }
                        else
                            { mR_2D = mR_2D + RI::Global_Func::convert<Tdata>(mk_frac); }
                    };
                    using Tdata_m = typename Tmatrix::value_type;
                    if (!spgsym)
                    {
                        RI::Tensor<Tdata_m> mk_2D = RI_Util::Vector_to_Tensor<Tdata_m>(*mks_2D[ik], pv.get_col_size(), pv.get_row_size());
                        const Tdata_m frac = SPIN_multiple
                            * RI::Global_Func::convert<Tdata_m>(std::exp(
                                -ModuleBase::TWO_PI * ModuleBase::IMAG_UNIT * (kv.kvec_c[ik] * (RI_Util::array3_to_Vector3(cell) * ucell.latvec))));
                        if (static_cast<int>(std::round(SPIN_multiple * kv.wk[ik] * kv.get_nkstot_nospin())) == 2)
                            { set_mR_2D(mk_2D * (frac * 0.5) + tensor_conj(mk_2D * (frac * 0.5))); }
                        else
                            { set_mR_2D(mk_2D * frac); }
                    }
                    else
                    { // traverse kstar, ik means ik_ibz
                        for (auto& isym_kvd : kv.kstars[ik % ik_list.size()])
                        {
                            RI::Tensor<Tdata_m> mk_2D = RI_Util::Vector_to_Tensor<Tdata_m>(*mks_2D[ik_full + is_k * kv.get_nkstot_nospin()], pv.get_col_size(), pv.get_row_size());
                            const Tdata_m frac = SPIN_multiple
                                * RI::Global_Func::convert<Tdata_m>(std::exp(
                                    -ModuleBase::TWO_PI * ModuleBase::IMAG_UNIT * ((isym_kvd.second * ucell.G) * (RI_Util::array3_to_Vector3(cell) * ucell.latvec))));
                            set_mR_2D(mk_2D * frac);
                            ++ik_full;
                        }
                    }
                } // end for ik
                for(int iwt0_2D=0; iwt0_2D!=mR_2D.shape[0]; ++iwt0_2D)
                {
                    const int iwt0 =column_major
                        ? pv.local2global_col(iwt0_2D)
                        : pv.local2global_row(iwt0_2D);
                    int iat0, iw0_b, is0_b;
                    std::tie(iat0,iw0_b,is0_b) = RI_2D_Comm::get_iat_iw_is_block(ucell,iwt0);
                    const int it0 = ucell.iat2it[iat0];
                    for(int iwt1_2D=0; iwt1_2D!=mR_2D.shape[1]; ++iwt1_2D)
                    {
                        const int iwt1 =column_major
                            ? pv.local2global_row(iwt1_2D)
                            : pv.local2global_col(iwt1_2D);
                        int iat1, iw1_b, is1_b;
                        std::tie(iat1,iw1_b,is1_b) = RI_2D_Comm::get_iat_iw_is_block(ucell,iwt1);
                        const int it1 = ucell.iat2it[iat1];

                        const int is_b = RI_2D_Comm::get_is_block(is_k, is0_b, is1_b);
                        RI::Tensor<Tdata>& mR_a2D = mRs_a2D_thread[is_b][iat0][{iat1, cell}];
                        if (mR_a2D.empty())
                        {
                            mR_a2D = RI::Tensor<Tdata>(
                                {static_cast<size_t>(ucell.atoms[it0].nw),
                                 static_cast<size_t>(ucell.atoms[it1].nw)});
                        }
                        mR_a2D(iw0_b, iw1_b) = mR_2D(iwt0_2D, iwt1_2D);
                    } // for iwt1_2D
                } // end for iwt0_2D
            } // end for icell
        } // end for is_k

        #ifdef _OPENMP
        #pragma omp critical
        #endif
        {
            for(int is=0; is<nspin; ++is)
                for(auto &mRs_A : mRs_a2D_thread[is])
                    for(auto &mRs_B : mRs_A.second)
                    {
                        assert(mRs_a2D[is][mRs_A.first][mRs_B.first].empty());
                        mRs_a2D[is][mRs_A.first][mRs_B.first] = std::move(mRs_B.second);
                    }
        }
    } // end #pragma omp parallel
	ModuleBase::timer::end("RI_2D_Comm", "split_m2D_ktoR_k");
	return mRs_a2D;
}


template<typename Tdata, typename TK>
void RI_2D_Comm::add_Hexx(
    const UnitCell &ucell,
	const K_Vectors &kv,
	const int ik,
    const double alpha,
	const std::vector<std::map<TA,std::map<TAC,RI::Tensor<Tdata>>>> &Hs,
    const Parallel_Orbitals& pv,
    TK* hk)
{
	ModuleBase::TITLE("RI_2D_Comm","add_Hexx");
	ModuleBase::timer::start("RI_2D_Comm", "add_Hexx");

	const std::map<int, std::vector<int>> is_list = {{1,{0}}, {2,{kv.isk[ik]}}, {4,{0,1,2,3}}};
	for(const int is_b : is_list.at(PARAM.inp.nspin))
	{
		int is0_b, is1_b;
		std::tie(is0_b,is1_b) = RI_2D_Comm::split_is_block(is_b);
		for(const auto &Hs_tmpA : Hs[is_b])
		{
			const TA &iat0 = Hs_tmpA.first;
			for(const auto &Hs_tmpB : Hs_tmpA.second)
			{
				const TA &iat1 = Hs_tmpB.first.first;
				const TC &cell1 = Hs_tmpB.first.second;
                const std::complex<double> frac = alpha
					* std::exp( ModuleBase::TWO_PI*ModuleBase::IMAG_UNIT * (kv.kvec_c[ik] * (RI_Util::array3_to_Vector3(cell1)*ucell.latvec)) );
				const RI::Tensor<Tdata> &H = Hs_tmpB.second;
				for(size_t iw0_b=0; iw0_b<H.shape[0]; ++iw0_b)
				{
					const int iwt0 = RI_2D_Comm::get_iwt(ucell,iat0, iw0_b, is0_b);
                    if (pv.global2local_row(iwt0) < 0) {
                        continue;
                    }
                    for(size_t iw1_b=0; iw1_b<H.shape[1]; ++iw1_b)
					{
						const int iwt1 = RI_2D_Comm::get_iwt(ucell,iat1, iw1_b, is1_b);
                        if (pv.global2local_col(iwt1) < 0) {
                            continue;
                        }
                        LCAO_domain::set_mat2d(iwt0, iwt1, RI::Global_Func::convert<TK>(H(iw0_b, iw1_b)) * RI::Global_Func::convert<TK>(frac), pv, hk);
					}
				}
			}
		}
	}
	ModuleBase::timer::end("RI_2D_Comm", "add_Hexx");
}


std::tuple<int,int,int>
RI_2D_Comm::get_iat_iw_is_block(const UnitCell& ucell,const int& iwt)
{
	const int iat = ucell.iwt2iat[iwt];
	const int iw = ucell.iwt2iw[iwt];
	switch(PARAM.inp.nspin)
	{
		case 1: case 2:
			return std::make_tuple(iat, iw, 0);
		case 4:
			return std::make_tuple(iat, iw/2, iw%2);
		default:
			throw std::invalid_argument(std::string(__FILE__)+" line "+std::to_string(__LINE__));
	}
}

int RI_2D_Comm::get_is_block(const int is_k, const int is_row_b, const int is_col_b)
{
	switch(PARAM.inp.nspin)
	{
		case 1:		return 0;
		case 2:		return is_k;
		case 4:		return is_row_b*2+is_col_b;
		default:	throw std::invalid_argument(std::string(__FILE__)+" line "+std::to_string(__LINE__));
	}
}

std::tuple<int,int>
RI_2D_Comm::split_is_block(const int is_b)
{
	switch(PARAM.inp.nspin)
	{
		case 1:	case 2:
			return std::make_tuple(0, 0);
		case 4:
			return std::make_tuple(is_b/2, is_b%2);
		default:
			throw std::invalid_argument(std::string(__FILE__)+" line "+std::to_string(__LINE__));
	}
}



int RI_2D_Comm::get_iwt(const UnitCell& ucell,
                        const int iat, 
                        const int iw_b, 
                        const int is_b)
{
	const int it = ucell.iat2it[iat];
	const int ia = ucell.iat2ia[iat];
	int iw=-1;
	switch(PARAM.inp.nspin)
	{
		case 1: case 2:
			iw = iw_b;			break;
		case 4:
			iw = iw_b*2+is_b;	break;
		default:
			throw std::invalid_argument(std::string(__FILE__)+" line "+std::to_string(__LINE__));
	}
	const int iwt = ucell.itiaiw2iwt(it,ia,iw);
	return iwt;
}

template<typename Tdata, typename TR>
void RI_2D_Comm::add_HexxR(
    const int current_spin,
    const double alpha,
    const std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>>& Hs,
    const Parallel_Orbitals& pv,
    const int npol,
    hamilt::HContainer<TR>& hR,
    const RI::Cell_Nearest<int, int, 3, double, 3>* const cell_nearest)
{
    ModuleBase::TITLE("RI_2D_Comm", "add_HexxR");
    ModuleBase::timer::start("RI_2D_Comm", "add_HexxR");
    const std::map<int, std::vector<int>> is_list = { {1,{0}}, {2,{current_spin}}, {4,{0,1,2,3}} };
    // Every (iat0, iat1, cell) block of one spin channel lands in its own BaseMatrix, so the
    // blocks of a channel are added in parallel. Channels stay sequential: with npol 2 they
    // interleave in the same matrices. The products alpha*H are formed element by element,
    // in the same order and with the same rounding as the former scaled tensor copy.
    using Block = std::pair<const TA, std::map<TAC, RI::Tensor<Tdata>>>;
    std::vector<std::pair<const Block*, const std::pair<const TAC, RI::Tensor<Tdata>>*>> blocks;
    for (const int is_hs : is_list.at(PARAM.inp.nspin))
    {
        int is0_b = 0, is1_b = 0;
        std::tie(is0_b, is1_b) = RI_2D_Comm::split_is_block(is_hs);
        blocks.clear();
        for (const auto& Hs_tmpA : Hs[is_hs])
        {
            for (const auto& Hs_tmpB : Hs_tmpA.second)
            {
                blocks.emplace_back(&Hs_tmpA, &Hs_tmpB);
            }
        }
        const Tdata scale = static_cast<Tdata>(alpha);
        #pragma omp parallel for schedule(dynamic)
        for (long ib = 0; ib < static_cast<long>(blocks.size()); ++ib)
        {
            const TA& iat0 = blocks[ib].first->first;
            const TA& iat1 = blocks[ib].second->first.first;
            const TC& cell = blocks[ib].second->first.second;
            const RI::Tensor<Tdata>& H = blocks[ib].second->second;
            const Abfs::Vector3_Order<int> R = RI_Util::array3_to_Vector3(
                (cell_nearest ?
                    cell_nearest->get_cell_nearest_discrete(iat0, iat1, cell)
                    : cell));
            hamilt::BaseMatrix<TR>* HlocR = hR.find_matrix(iat0, iat1, R.x, R.y, R.z);
            const std::vector<int> row_indexes = pv.get_indexes_row(iat0);
            const std::vector<int> col_indexes = pv.get_indexes_col(iat1);
            const std::size_t ncol_h = H.shape[1];
            const Tdata* const h = H.ptr();
            for (int lw0_b = 0;lw0_b < row_indexes.size();lw0_b += npol)    // block
            {
                const int gw0 = row_indexes[lw0_b] / npol;
                const int lw0 = (npol == 2) ? (lw0_b + is0_b) : lw0_b;
                const Tdata* const hrow = h + static_cast<std::size_t>(gw0) * ncol_h;
                for (int lw1_b = 0;lw1_b < col_indexes.size();lw1_b += npol)
                {
                    const int gw1 = col_indexes[lw1_b] / npol;
                    const int lw1 = (npol == 2) ? (lw1_b + is1_b) : lw1_b;
                    HlocR->add_element(lw0, lw1, RI::Global_Func::convert<TR>(scale * hrow[gw1]));
                }
            }
        }
    }

    ModuleBase::timer::end("RI_2D_Comm", "add_HexxR");
}

// DM(R) format conversion: HContainer<TR> -> Ds (atom-pair / cell map).
// This is the real-space (DM(R)) counterpart of split_m2D_ktoR (which converts DM(k)),
// and the inverse of add_HexxR (which converts Ds -> HContainer); it therefore reuses the
// exact same atom/orbital/spin-block index mapping as add_HexxR.
// dm_container is the DM(R) vector returned by DensityMatrix::get_DMR_vector():
//   nspin==1 : size 1 (container 0  -> spin-block 0)
//   nspin==2 : size 2 (container is -> spin-block is)
//   nspin==4 : size 1 (container 0 holds the 2x2 npol blocks -> spin-blocks 0,1,2,3)
template <typename TR, typename Tdata>
auto RI_2D_Comm::dm_container_to_Ds(
    const std::vector<hamilt::HContainer<TR>*>& dm_container,
    const UnitCell& ucell,
    const Parallel_Orbitals& pv,
    const int nspin)
-> std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>>
{
    ModuleBase::TITLE("RI_2D_Comm", "dm_container_to_Ds");
    ModuleBase::timer::start("RI_2D_Comm", "dm_container_to_Ds");

    const int npol = (nspin == 4) ? 2 : 1;
    // same spin prefactor as split_m2D_ktoR: DM(R) carries the full (spin-summed) occupation,
    // while Ds is the single-spin-channel density matrix
    const double SPIN_multiple = std::map<int, double>{ {1, 0.5}, {2, 1}, {4, 1} }.at(nspin);

    std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>> Ds(nspin);

    for (int ic = 0; ic < static_cast<int>(dm_container.size()); ++ic)
    {
        const hamilt::HContainer<TR>& dmR = *dm_container[ic];
        // spin-blocks carried by this container (cf. add_HexxR's is_list)
        const std::vector<int> is_list = (nspin == 4)
            ? std::vector<int>{ 0, 1, 2, 3 }
            : std::vector<int>{ ic };
        for (int iap = 0; iap < static_cast<int>(dmR.size_atom_pairs()); ++iap)
        {
            const hamilt::AtomPair<TR>& ap = dmR.get_atom_pair(iap);
            const int iat0 = ap.get_atom_i();
            const int iat1 = ap.get_atom_j();
            const int it0 = ucell.iat2it[iat0];
            const int it1 = ucell.iat2it[iat1];
            const std::vector<int> row_indexes = pv.get_indexes_row(iat0);
            const std::vector<int> col_indexes = pv.get_indexes_col(iat1);
            for (int iR = 0; iR < ap.get_R_size(); ++iR)
            {
                const ModuleBase::Vector3<int> R_index = ap.get_R_index(iR);
                const TC cell = { R_index.x, R_index.y, R_index.z };
                const hamilt::BaseMatrix<TR>* const dm_mat = ap.find_matrix(R_index);
                if (dm_mat == nullptr) { continue; }
                for (const int is_b : is_list)
                {
                    int is0_b = 0, is1_b = 0;
                    std::tie(is0_b, is1_b) = RI_2D_Comm::split_is_block(is_b);
                    RI::Tensor<Tdata>& D = Ds[is_b][iat0][{iat1, cell}];
                    if (D.empty())
                    {
                        D = RI::Tensor<Tdata>(
                            { static_cast<size_t>(ucell.atoms[it0].nw),
                              static_cast<size_t>(ucell.atoms[it1].nw) });
                    }
                    for (int lw0_b = 0; lw0_b < static_cast<int>(row_indexes.size()); lw0_b += npol)
                    {
                        const int gw0 = row_indexes[lw0_b] / npol;
                        const int lw0 = (npol == 2) ? (lw0_b + is0_b) : lw0_b;
                        for (int lw1_b = 0; lw1_b < static_cast<int>(col_indexes.size()); lw1_b += npol)
                        {
                            const int gw1 = col_indexes[lw1_b] / npol;
                            const int lw1 = (npol == 2) ? (lw1_b + is1_b) : lw1_b;
                            D(gw0, gw1) = RI::Global_Func::convert<Tdata>(
                                SPIN_multiple * dm_mat->get_value(lw0, lw1));
                        }
                    }
                }
            }
        }
    }

    ModuleBase::timer::end("RI_2D_Comm", "dm_container_to_Ds");
    return Ds;
}

template <typename TA, typename TAC, typename T>
std::map<TA, std::map<TAC, T>> RI_2D_Comm::comm_map2_first(const MPI_Comm& mpi_comm,
                                                           const std::map<TA, std::map<TAC, T>>& Ds_in,
                                                           const std::set<TA>& s0,
                                                           const std::set<TA>& s1)
{
    RI::Communicate_Map_Period::Judge_Map2_First<TA> judge;
    judge.s0 = s0;
    judge.s1 = s1;
    return comm_map2(mpi_comm, Ds_in, judge);
}

template <typename Tdata>
std::map<RI_2D_Comm::TA, std::map<RI_2D_Comm::TAC, RI::Tensor<Tdata>>> RI_2D_Comm::comm_tensors_map2_first(
    const MPI_Comm& mpi_comm,
    std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>&& Ds_in,
    const std::set<TA>& s0,
    const std::set<TA>& s1)
{
    static_assert(sizeof(Tdata) % sizeof(double) == 0, "blocks are sent as doubles");
    constexpr std::size_t words = sizeof(Tdata) / sizeof(double);
    constexpr int header = 9; // a0, a1, cell[3], rank of the shape, shape[3]
    using Tensor = RI::Tensor<Tdata>;
    using Map = std::map<TA, std::map<TAC, Tensor>>;
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(mpi_comm, &rank);
    MPI_Comm_size(mpi_comm, &size);

    // The atoms every rank needs, as one flag per atom and rank.
    int natoms = 0;
    for (const TA a: s0) { natoms = std::max(natoms, a + 1); }
    for (const TA a: s1) { natoms = std::max(natoms, a + 1); }
    for (const auto& row: Ds_in)
    {
        natoms = std::max(natoms, row.first + 1);
        for (const auto& block: row.second) { natoms = std::max(natoms, block.first.first + 1); }
    }
    MPI_Allreduce(MPI_IN_PLACE, &natoms, 1, MPI_INT, MPI_MAX, mpi_comm);
    std::vector<char> mine(2 * static_cast<std::size_t>(natoms), 0);
    for (const TA a: s0) { mine[a] = 1; }
    for (const TA a: s1) { mine[natoms + a] = 1; }
    std::vector<char> need(mine.size() * size);
    MPI_Allgather(mine.data(), static_cast<int>(mine.size()), MPI_CHAR, need.data(), static_cast<int>(mine.size()),
                  MPI_CHAR, mpi_comm);

    // Lay out the send buffers rank by rank in key order, then copy the blocks in parallel.
    struct Item
    {
        const Tensor* tensor;
        std::size_t offset;
    };
    std::vector<std::vector<Item>> items(size);
    std::vector<std::vector<int>> heads(size);
    std::vector<std::size_t> counts(size, 0);
    for (const auto& row: Ds_in)
    {
        for (const auto& block: row.second)
        {
            const Tensor& t = block.second;
            if (t.shape.size() > 3) { throw std::invalid_argument("comm_tensors_map2_first: rank above 3"); }
            const std::size_t n = t.empty() ? 0 : t.get_shape_all();
            for (int r = 0; r < size; ++r)
            {
                const char* flags = need.data() + r * mine.size();
                if (!flags[row.first] || !flags[natoms + block.first.first]) { continue; }
                std::vector<int>& h = heads[r];
                h.insert(h.end(), {row.first, block.first.first, block.first.second[0], block.first.second[1],
                                   block.first.second[2], static_cast<int>(t.shape.size()), 0, 0, 0});
                for (std::size_t d = 0; d < t.shape.size(); ++d) { h[h.size() - 3 + d] = static_cast<int>(t.shape[d]); }
                items[r].push_back({&t, counts[r]});
                counts[r] += n * words;
            }
        }
    }
    // MPI counts are int: fall back to LibComm when any message is too large.
    int large = 0;
    for (int r = 0; r < size; ++r)
    {
        large = large || counts[r] > static_cast<std::size_t>(INT_MAX) || heads[r].size() > static_cast<std::size_t>(INT_MAX);
    }
    MPI_Allreduce(MPI_IN_PLACE, &large, 1, MPI_INT, MPI_MAX, mpi_comm);
    if (large)
    {
        return RI::Communicate_Tensors_Map_Judge::comm_map2_first(mpi_comm, Ds_in, s0, s1);
    }
    std::vector<int> send_heads(size), send_data(size), recv_heads(size), recv_data(size);
    std::vector<int> head_offsets(size + 1, 0), data_offsets(size + 1, 0);
    for (int r = 0; r < size; ++r)
    {
        send_heads[r] = static_cast<int>(heads[r].size());
        send_data[r] = static_cast<int>(counts[r]);
    }
    MPI_Alltoall(send_heads.data(), 1, MPI_INT, recv_heads.data(), 1, MPI_INT, mpi_comm);
    MPI_Alltoall(send_data.data(), 1, MPI_INT, recv_data.data(), 1, MPI_INT, mpi_comm);
    std::vector<int> send_head_off(size, 0), send_data_off(size, 0), recv_head_off(size, 0), recv_data_off(size, 0);
    std::size_t send_head_total = 0, send_data_total = 0, recv_head_total = 0, recv_data_total = 0;
    for (int r = 0; r < size; ++r)
    {
        send_head_off[r] = static_cast<int>(send_head_total);
        send_data_off[r] = static_cast<int>(send_data_total);
        recv_head_off[r] = static_cast<int>(recv_head_total);
        recv_data_off[r] = static_cast<int>(recv_data_total);
        send_head_total += send_heads[r];
        send_data_total += send_data[r];
        recv_head_total += recv_heads[r];
        recv_data_total += recv_data[r];
    }
    large = send_head_total > INT_MAX || send_data_total > INT_MAX || recv_head_total > INT_MAX
            || recv_data_total > INT_MAX;
    MPI_Allreduce(MPI_IN_PLACE, &large, 1, MPI_INT, MPI_MAX, mpi_comm);
    if (large)
    {
        return RI::Communicate_Tensors_Map_Judge::comm_map2_first(mpi_comm, Ds_in, s0, s1);
    }
    std::vector<int> send_head_buf(send_head_total);
    std::vector<double> send_data_buf(send_data_total);
    std::vector<std::pair<const Item*, double*>> copies;
    for (int r = 0; r < size; ++r)
    {
        std::copy(heads[r].begin(), heads[r].end(), send_head_buf.begin() + send_head_off[r]);
        std::vector<int>().swap(heads[r]);
        for (const Item& item: items[r])
        {
            copies.emplace_back(&item, send_data_buf.data() + send_data_off[r] + item.offset);
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64)
#endif
    for (long i = 0; i < static_cast<long>(copies.size()); ++i)
    {
        const Tensor& t = *copies[i].first->tensor;
        if (!t.empty())
        {
            const double* from = reinterpret_cast<const double*>(t.ptr());
            std::copy(from, from + t.get_shape_all() * words, copies[i].second);
        }
    }
    std::vector<std::pair<const Item*, double*>>().swap(copies);
    std::vector<std::vector<Item>>().swap(items);
    Map().swap(Ds_in);

    std::vector<int> recv_head_buf(recv_head_total);
    std::vector<double> recv_data_buf(recv_data_total);
    MPI_Alltoallv(send_head_buf.data(), send_heads.data(), send_head_off.data(), MPI_INT, recv_head_buf.data(),
                  recv_heads.data(), recv_head_off.data(), MPI_INT, mpi_comm);
    std::vector<int>().swap(send_head_buf);
    MPI_Alltoallv(send_data_buf.data(), send_data.data(), send_data_off.data(), MPI_DOUBLE, recv_data_buf.data(),
                  recv_data.data(), recv_data_off.data(), MPI_DOUBLE, mpi_comm);
    std::vector<double>().swap(send_data_buf);

    // Rebuild the blocks in parallel, then insert (or add) them serially in rank order.
    struct Received
    {
        const int* head;
        const double* data;
    };
    std::vector<Received> received;
    received.reserve(recv_head_total / header);
    for (int r = 0; r < size; ++r)
    {
        const int* h = recv_head_buf.data() + recv_head_off[r];
        const double* d = recv_data_buf.data() + recv_data_off[r];
        for (int i = 0; i < recv_heads[r]; i += header)
        {
            received.push_back({h + i, d});
            std::size_t n = h[i + 5] ? 1 : 0;
            for (int k = 0; k < h[i + 5]; ++k) { n *= static_cast<std::size_t>(h[i + 6 + k]); }
            d += n * words;
        }
    }
    std::vector<Tensor> blocks(received.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64)
#endif
    for (long i = 0; i < static_cast<long>(received.size()); ++i)
    {
        const int* h = received[i].head;
        if (h[5] == 0) { continue; }
        std::vector<std::size_t> dims(h + 6, h + 6 + h[5]);
        Tensor t{RI::Shape_Vector(dims)};
        std::copy(received[i].data, received[i].data + t.get_shape_all() * words, reinterpret_cast<double*>(t.ptr()));
        blocks[i] = std::move(t);
    }
    Map out;
    for (std::size_t i = 0; i < received.size(); ++i)
    {
        const int* h = received[i].head;
        const TAC key{h[1], TC{h[2], h[3], h[4]}};
        auto& row = out[h[0]];
        auto found = row.find(key);
        if (found == row.end())
        {
            row.emplace_hint(found, key, std::move(blocks[i]));
        }
        else if (found->second.empty())
        {
            found->second = std::move(blocks[i]);
        }
        else if (!blocks[i].empty())
        {
            found->second = found->second + blocks[i];
        }
    }
    return out;
}

template <typename TA, typename TAC, typename T, typename Tjudge>
std::map<TA, std::map<TAC, T>> RI_2D_Comm::comm_map2(const MPI_Comm& mpi_comm,
                                                     const std::map<TA, std::map<TAC, T>>& Ds_in,
                                                     const Tjudge& judge)
{
    Comm::Comm_Assemble<std::tuple<TA, TAC>, T, std::map<TA, std::map<TAC, T>>, Tjudge, std::map<TA, std::map<TAC, T>>>
        com(mpi_comm);

    com.traverse_keys_provide = Comm::Communicate_Map::traverse_keys<TA, TAC, T>;
    com.get_value_provide = Comm::Communicate_Map::get_value<TA, TAC, T>;
    com.set_value_require = set_value_add<TA, TAC, T>;
    com.flag_lock_set_value = Comm::Comm_Tools::Lock_Type::Copy_merge;
    com.init_datas_local = Comm::Communicate_Map::init_datas_local<TA, TAC, T>;
    com.add_datas = add_datas<TA, TAC, T>;

    std::map<TA, std::map<TAC, T>> Ds_out;
    com.communicate(Ds_in, judge, Ds_out);
    return Ds_out;
}

template <typename Tkey, typename Tvalue>
void RI_2D_Comm::set_value_add(Tkey&& key, Tvalue&& value, std::map<Tkey, Tvalue>& data)
{
    using namespace RI::Array_Operator;
    auto ptr = data.find(key);
    if (ptr == data.end())
        data[key] = std::move(value);
    else
        ptr->second = ptr->second + std::move(value);
}

template <typename Tkey0, typename Tkey1, typename Tvalue>
void RI_2D_Comm::set_value_add(std::tuple<Tkey0, Tkey1>&& key,
                               Tvalue&& value,
                               std::map<Tkey0, std::map<Tkey1, Tvalue>>& data)
{
    set_value_add(std::move(std::get<1>(key)), std::move(value), data[std::get<0>(key)]);
}

template <typename Tkey, typename Tvalue>
void RI_2D_Comm::add_datas(std::map<Tkey, Tvalue>&& data_local, std::map<Tkey, Tvalue>& data_recv)
{
    using namespace RI::Array_Operator;
    auto ptr_local = data_local.begin();
    auto ptr_recv = data_recv.begin();
    for (; ptr_local != data_local.end() && ptr_recv != data_recv.end();)
    {
        const Tkey& key_local = ptr_local->first;
        const Tkey& key_recv = ptr_recv->first;
        if (key_local == key_recv)
        {
            ptr_recv->second = ptr_recv->second + std::move(ptr_local->second);
            ++ptr_local;
            ++ptr_recv;
        }
        else if (key_local < key_recv)
        {
            ptr_recv = data_recv.emplace_hint(ptr_recv, key_local, std::move(ptr_local->second));
            ++ptr_local;
        }
        else
        {
            ++ptr_recv;
        }
    }
    for (; ptr_local != data_local.end(); ++ptr_local)
    {
        ptr_recv = data_recv.emplace_hint(ptr_recv, ptr_local->first, std::move(ptr_local->second));
    }
}

template <typename Tkey0, typename Tkey1, typename Tvalue>
void RI_2D_Comm::add_datas(std::map<Tkey0, std::map<Tkey1, Tvalue>>&& data_local,
                           std::map<Tkey0, std::map<Tkey1, Tvalue>>& data_recv)
{
    auto ptr_local = data_local.begin();
    auto ptr_recv = data_recv.begin();
    for (; ptr_local != data_local.end() && ptr_recv != data_recv.end();)
    {
        const Tkey0& key_local = ptr_local->first;
        const Tkey0& key_recv = ptr_recv->first;
        if (key_local == key_recv)
        {
            add_datas(std::move(ptr_local->second), ptr_recv->second);
            ++ptr_local;
            ++ptr_recv;
        }
        else if (key_local < key_recv)
        {
            ptr_recv = data_recv.emplace_hint(ptr_recv, key_local, std::move(ptr_local->second));
            ++ptr_local;
        }
        else
        {
            ++ptr_recv;
        }
    }
    for (; ptr_local != data_local.end(); ++ptr_local)
    {
        ptr_recv = data_recv.emplace_hint(ptr_recv, ptr_local->first, std::move(ptr_local->second));
    }
}

#endif
