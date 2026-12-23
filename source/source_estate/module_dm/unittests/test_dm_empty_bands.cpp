#include "gtest/gtest.h"
#include "source_basis/module_ao/parallel_orbitals.h"
#include "source_cell/klist.h"
#include "source_estate/module_dm/density_matrix.h"
#include "source_estate/module_dm/dm_from_psi.h"

#include <algorithm>
#include <complex>
#include <fstream>
#include <mpi.h>
#include <vector>

/************************************************
 *  unit test of dm_from_psi with empty bands
 ***********************************************/

/**
 * D(k) from dm_from_psi() must equal the direct sum over all bands,
 *     D(iw1, iw2) = sum_ib wg(ik, ib) conj(C(ib, iw1)) C(ib, iw2).
 * The weights have empty bands at the end, which the GEMM leaves out, an empty
 * band between occupied ones, and one k-point without any occupied band.
 */

namespace
{
using Complex = std::complex<double>;

Complex wfc_value(const int ik, const int ib, const int iw)
{
    const int key = 131 * ik + 37 * ib + 11 * iw;
    return Complex((key % 23) / 23.0 - 0.4, (key % 29) / 29.0 - 0.3);
}

double weight(const int ik, const int ib, const int nbands)
{
    const int occupied = ik == 2 ? 0 : nbands / (ik + 2) + 1;
    return ib < occupied && ib != 1 ? (2.0 - 2.0 * ib / nbands) / (ik + 1) : 0.0;
}
} // namespace

TEST(DmFromPsi, EmptyBandsAddNothing)
{
    const int nlocal = 29;
    const int nbands = 23;
    const int nk = 3;
    std::ofstream log;
    Parallel_Orbitals pv;
    pv.init(nlocal, nlocal, 4, MPI_COMM_WORLD);
    ASSERT_EQ(pv.set_nloc_wfc_Eij(nbands, log, log), 0);
    pv.set_desc_wfc_Eij(nlocal, nbands, pv.get_row_size());

    psi::Psi<Complex> wfc(nk, pv.ncol_bands, pv.get_row_size(), pv.get_row_size(), true);
    ModuleBase::matrix wg(nk, nbands);
    for (int ik = 0; ik < nk; ++ik)
    {
        wfc.fix_k(ik);
        for (int ib = 0; ib < nbands; ++ib)
        {
            wg(ik, ib) = weight(ik, ib, nbands);
        }
        for (int ib = 0; ib < pv.ncol_bands; ++ib)
        {
            for (int iw = 0; iw < pv.get_row_size(); ++iw)
            {
                wfc(ib, iw) = wfc_value(ik, pv.local2global_col(ib), pv.local2global_row(iw));
            }
        }
    }

    K_Vectors kv;
    kv.set_nks(nk);
    kv.kvec_d.resize(nk);
    module_dm::DensityMatrix<Complex, double> dm(&kv, &pv, 1);
    const int nrow = pv.get_row_size();
    const int ncol = pv.get_col_size();
    for (int ik = 0; ik < nk; ++ik)
    {
        std::fill_n(dm.get_dmk_ptr(ik), nrow * ncol, Complex(7.0, -3.0));
    }
    module_dm::dm_from_psi(&pv, wg, wfc, dm);

    for (int ik = 0; ik < nk; ++ik)
    {
        for (int col = 0; col < ncol; ++col)
        {
            for (int row = 0; row < nrow; ++row)
            {
                Complex expected = 0.0;
                for (int ib = 0; ib < nbands; ++ib)
                {
                    expected += weight(ik, ib, nbands) * std::conj(wfc_value(ik, ib, pv.local2global_row(row)))
                                * wfc_value(ik, ib, pv.local2global_col(col));
                }
                EXPECT_LT(std::abs(dm.get_dmk_ptr(ik)[col * nrow + row] - expected), 1e-12);
            }
        }
    }
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    testing::InitGoogleTest(&argc, argv);
    const int result = RUN_ALL_TESTS();
    MPI_Finalize();
    return result;
}
