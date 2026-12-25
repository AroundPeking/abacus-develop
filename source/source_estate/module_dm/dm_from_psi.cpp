#include "dm_from_psi.h"

#include <cassert>
#include <complex>
#include <vector>

#include "source_base/module_external/blas_connector.h"
#include "source_base/module_external/scalapack_connector.h"
#include "source_base/timer.h"
#include "source_psi/psi.h"

#ifdef __MPI
#include <mpi.h>
#endif

#if (defined(__ROCM) || defined(__CUDA)) && defined(__MPI)
#include "source_hamilt/module_hcontainer/hcontainer_fold.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#endif

namespace module_dm
{
namespace
{
/**
 * @brief Conjugation wrapper with an exact TK return type
 *
 * std::conj(double) is an additional overload whose availability/return type
 * differs across standard libraries; these helpers guarantee that the Gamma-only
 * (TK = double) instantiation stays real instead of promoting to complex.
 */
inline double conj_value(const double x)
{
    return x;
}

inline std::complex<double> conj_value(const std::complex<double> x)
{
    return std::conj(x);
}

/**
 * @brief Build the weighted (and conjugated) left factor of the DM GEMM for one k-point
 *
 * wg_wfc(ib, iw) = factor_ib * conj(wfc(ib, iw)); for TK = double std::conj is
 * the identity, so the same template covers the Gamma-only case.
 *
 * The local-to-global band mapping is taken verbatim from the historical
 * cal_dm implementation: ib_global advances monotonically while scanning
 * ParaV->global2local_col(). A local band whose global index does not fall
 * into the columns of wg keeps the legacy factor 1.0 instead of 0.0.
 *
 * @param ParaV orbital distribution, provides global2local_col()
 * @param wg band weights for the current k-point
 * @param ik k-point index; wfc must already be fixed to it
 * @param wfc wavefunction block of the current k-point
 * @param wg_wfc preallocated buffer of the same (nbands_local, nbasis_local) shape
 */
template <typename TK>
void fill_weighted_wfc(const Parallel_Orbitals* ParaV,
                       const ModuleBase::matrix& wg,
                       const int ik,
                       const psi::Psi<TK>& wfc,
                       psi::Psi<TK>& wg_wfc)
{
    const int nbands_local = wfc.get_nbands();
    const int nbasis_local = wfc.get_nbasis();

    // Resolve every per-band factor first: the global-band scan is serial.
    std::vector<double> factor(nbands_local, 1.0);
    int ib_global = 0;
    for (int ib_local = 0; ib_local < nbands_local; ++ib_local)
    {
        while (ib_local != ParaV->global2local_col(ib_global))
        {
            ++ib_global;
            if (ib_global >= wg.nc)
            {
                break;
            }
        }
        if (ib_global < wg.nc)
        {
            factor[ib_local] = wg(ik, ib_global);
        }
    }

    // Fuse the copy, the conjugation (complex case) and the weighting into one pass.
    // get_pointer() addresses the block selected by the caller's fix_k(); using the
    // three-argument operator() here would always address k-point block 0.
    const TK* wfc_block = wfc.get_pointer();
    TK* wg_wfc_block = wg_wfc.get_pointer();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int ib_local = 0; ib_local < nbands_local; ++ib_local)
    {
        const int offset = ib_local * nbasis_local;
        const double factor_ib = factor[ib_local];
        for (int iw = 0; iw < nbasis_local; ++iw)
        {
            wg_wfc_block[offset + iw] = factor_ib * conj_value(wfc_block[offset + iw]);
        }
    }
}

/**
 * @brief Number of leading bands that the GEMM of k-point ik has to include
 *
 * The bands behind the last nonzero weight are empty and add nothing to
 * C W C^H. At least one band is kept, so that the GEMM still overwrites its
 * output, and all of them when wg has fewer columns than there are bands (the
 * legacy factor 1.0 of fill_weighted_wfc()). Collective over the grid of ParaV.
 *
 * @param nbands number of bands of the wavefunctions, over all processes
 */
int bands_in_dm(const Parallel_Orbitals* ParaV, const ModuleBase::matrix& wg, const int ik, const int nbands)
{
    int count = nbands;
    while (nbands <= wg.nc && count > 1 && wg(ik, count - 1) == 0.0)
    {
        --count;
    }
#ifdef __MPI
    // The GEMM needs the same count everywhere, also if the weights differ by roundoff.
    MPI_Allreduce(MPI_IN_PLACE, &count, 1, MPI_INT, MPI_MAX, ParaV->comm());
#else
    (void)ParaV;
#endif
    return count;
}

#ifdef __MPI
/**
 * @brief Distributed GEMM: dmk = wg_wfc * wfc^T (column-major perspective)
 *
 * The row-major wavefunction wfc(ib, iw) is seen by the column-major BLAS as
 * its transpose. Using 'N' on the pre-conjugated wg_wfc and 'T' on wfc yields
 *     dmk(iw1, iw2) = sum_ib wg_wfc(ib, iw1) * wfc(ib, iw2),
 * i.e. the conjugation lives on the first index. 'C' must not be substituted
 * for 'T': 'T' and 'C' give identical operand dimensions, but 'C' additionally
 * conjugates the transposed operand, moving the conjugation to the second
 * index and producing the transpose of the stored conj-first DM block.
 *
 * @param nbands number of leading bands to include, see bands_in_dm()
 */
void gemm_dm(const psi::Psi<double>& psi1,
             const psi::Psi<double>& psi2,
             double* dm_out,
             const int* desc_psi,
             const int* desc_dm,
             const int nbands)
{
    ModuleBase::timer::start("dmk_from_psi", "pdgemm");
    const double one_float = 1.0;
    const double zero_float = 0.0;
    const int one_int = 1;
    const char n_char = 'N';
    const char t_char = 'T';
    const int nlocal = desc_dm[2];
    ScalapackConnector::gemm(n_char,
                             t_char,
                             nlocal,
                             nlocal,
                             nbands,
                             one_float,
                             psi1.get_pointer(),
                             one_int,
                             one_int,
                             desc_psi,
                             psi2.get_pointer(),
                             one_int,
                             one_int,
                             desc_psi,
                             zero_float,
                             dm_out,
                             one_int,
                             one_int,
                             desc_dm);
    ModuleBase::timer::end("dmk_from_psi", "pdgemm");
}

void gemm_dm(const psi::Psi<std::complex<double>>& psi1,
             const psi::Psi<std::complex<double>>& psi2,
             std::complex<double>* dm_out,
             const int* desc_psi,
             const int* desc_dm,
             const int nbands)
{
    ModuleBase::timer::start("dmk_from_psi", "pzgemm");
    const std::complex<double> one_complex = {1.0, 0.0};
    const std::complex<double> zero_complex = {0.0, 0.0};
    const int one_int = 1;
    const char n_char = 'N';
    const char t_char = 'T';
    const int nlocal = desc_dm[2];
    ScalapackConnector::gemm(n_char,
                             t_char,
                             nlocal,
                             nlocal,
                             nbands,
                             one_complex,
                             psi1.get_pointer(),
                             one_int,
                             one_int,
                             desc_psi,
                             psi2.get_pointer(),
                             one_int,
                             one_int,
                             desc_psi,
                             zero_complex,
                             dm_out,
                             one_int,
                             one_int,
                             desc_dm);
    ModuleBase::timer::end("dmk_from_psi", "pzgemm");
}
#else
/**
 * @brief Serial GEMM: dmk = wg_wfc * wfc^T, see the MPI overload for the 'T' rationale
 */
void gemm_dm(const psi::Psi<double>& psi1, const psi::Psi<double>& psi2, double* dm_out, const int nbands)
{
    const double one_float = 1.0;
    const double zero_float = 0.0;
    const int one_int = 1;
    const char n_char = 'N';
    const char t_char = 'T';
    const int nlocal = psi1.get_nbasis();
    BlasConnector::gemm_cm(n_char,
                           t_char,
                           nlocal,
                           nlocal,
                           nbands,
                           one_float,
                           psi1.get_pointer(),
                           nlocal,
                           psi2.get_pointer(),
                           nlocal,
                           zero_float,
                           dm_out,
                           nlocal);
}

void gemm_dm(const psi::Psi<std::complex<double>>& psi1,
             const psi::Psi<std::complex<double>>& psi2,
             std::complex<double>* dm_out,
             const int nbands)
{
    const std::complex<double> one_complex = {1.0, 0.0};
    const std::complex<double> zero_complex = {0.0, 0.0};
    const int one_int = 1;
    const char n_char = 'N';
    const char t_char = 'T';
    const int nlocal = psi1.get_nbasis();
    BlasConnector::gemm_cm(n_char,
                           t_char,
                           nlocal,
                           nlocal,
                           nbands,
                           one_complex,
                           psi1.get_pointer(),
                           nlocal,
                           psi2.get_pointer(),
                           nlocal,
                           zero_complex,
                           dm_out,
                           nlocal);
}
#endif

/**
 * @brief Fill the weighted wavefunction buffer and run the DM GEMM for one k-point
 *
 * @param wg_wfc reusable scratch buffer, shape (1, nbands_local, nbasis_local)
 */
template <typename TK>
void dmk_from_psi_impl(const Parallel_Orbitals* ParaV,
                      const ModuleBase::matrix& wg,
                      const int ik,
                      const psi::Psi<TK>& wfc,
                      TK* dmk_out,
                      psi::Psi<TK>& wg_wfc)
{
    wfc.fix_k(ik);
    fill_weighted_wfc(ParaV, wg, ik, wfc, wg_wfc);
#ifdef __MPI
    const int nbands = bands_in_dm(ParaV, wg, ik, ParaV->desc_wfc[3]);
    gemm_dm(wg_wfc, wfc, dmk_out, ParaV->desc_wfc, ParaV->desc, nbands);
#else
    gemm_dm(wg_wfc, wfc, dmk_out, bands_in_dm(ParaV, wg, ik, wfc.get_nbands()));
#endif
}
} // namespace

// for Gamma-Only case where DMK is double
void dm_from_psi(const Parallel_Orbitals* ParaV,
                const ModuleBase::matrix& wg,
                const psi::Psi<double>& wfc,
                module_dm::DensityMatrix<double, double>& DM)
{
    assert(ParaV != nullptr);
    ModuleBase::TITLE("elecstate", "dm_from_psi");
    ModuleBase::timer::start("elecstate", "dm_from_psi");

    const int nbands_local = wfc.get_nbands();
    const int nbasis_local = wfc.get_nbasis();

    // Allocate the weighted-wavefunction scratch once and reuse it for every k-point.
    psi::Psi<double> wg_wfc(1, nbands_local, nbasis_local, nbasis_local, true);

    for (int ik = 0; ik < wfc.get_nk(); ++ik)
    {
        double* dmk_pointer = DM.get_dmk_ptr(ik);
        dmk_from_psi_impl(ParaV, wg, ik, wfc, dmk_pointer, wg_wfc);
    }
    ModuleBase::timer::end("elecstate", "dm_from_psi");
}

#if (defined(__ROCM) || defined(__CUDA)) && defined(__MPI)
namespace
{
/**
 * @brief dm_from_psi on the GPU (ABACUS_GPU_FOLD=1)
 *
 * Every process gathers all eigenvectors whole (they are small next to D(k)) and then builds its
 * own block of every D(k) in one batched product. Returns false on every process, with D(k)
 * untouched, when any of them cannot.
 */
template <typename TR>
bool dm_from_psi_hip(const Parallel_Orbitals* pv,
                     const ModuleBase::matrix& wg,
                     const psi::Psi<std::complex<double>>& wfc,
                     module_dm::DensityMatrix<std::complex<double>, TR>& DM)
{
    using Z = std::complex<double>;
    const MPI_Comm comm = pv->comm();
    int nproc = 1;
    MPI_Comm_size(comm, &nproc);
    const int nk = wfc.get_nk();
    const int n = pv->get_global_row_size();
    const int nb = pv->desc_wfc[3];
    const int nrow = wfc.get_nbasis();
    const int nband = wfc.get_nbands();
    int failed = nk == 0 || nb > wg.nc || nk > wg.nr || nrow != pv->get_row_size() || nband > pv->get_col_size()
                 || 2.0 * nk * n * nb > static_cast<double>(std::numeric_limits<int>::max());
    MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, comm);
    if (failed)
    {
        return false;
    }

    // every process's rows (basis) and columns (bands) of the eigenvectors, and its values
    std::vector<int> mine(nrow + nband);
    for (int i = 0; i < nrow; ++i)
    {
        mine[i] = pv->local2global_row(i);
    }
    for (int b = 0; b < nband; ++b)
    {
        mine[nrow + b] = pv->local2global_col(b);
    }
    const int sizes[2] = {nrow, nband};
    std::vector<int> all_sizes(2 * nproc);
    MPI_Allgather(sizes, 2, MPI_INT, all_sizes.data(), 2, MPI_INT, comm);
    std::vector<int> index_count(nproc), index_begin(nproc, 0), value_count(nproc), value_begin(nproc, 0);
    for (int q = 0; q < nproc; ++q)
    {
        index_count[q] = all_sizes[2 * q] + all_sizes[2 * q + 1];
        value_count[q] = 2 * nk * all_sizes[2 * q] * all_sizes[2 * q + 1];
        if (q > 0)
        {
            index_begin[q] = index_begin[q - 1] + index_count[q - 1];
            value_begin[q] = value_begin[q - 1] + value_count[q - 1];
        }
    }
    std::vector<int> indices(index_begin.back() + index_count.back());
    MPI_Allgatherv(mine.data(), nrow + nband, MPI_INT, indices.data(), index_count.data(), index_begin.data(),
                   MPI_INT, comm);
    std::vector<Z> local(static_cast<size_t>(nk) * nband * nrow);
    for (int ik = 0; ik < nk; ++ik)
    {
        for (int b = 0; b < nband; ++b)
        {
            std::copy_n(&wfc(ik, b, 0), nrow, &local[(static_cast<size_t>(ik) * nband + b) * nrow]);
        }
    }
    std::vector<double> values(static_cast<size_t>(value_begin.back()) + value_count.back());
    MPI_Allgatherv(reinterpret_cast<double*>(local.data()), 2 * static_cast<int>(local.size()), MPI_DOUBLE,
                   values.data(), value_count.data(), value_begin.data(), MPI_DOUBLE, comm);
    std::vector<Z>().swap(local);

    // V_k (n x nb) of every k point, and the band weights
    std::vector<Z> v(static_cast<size_t>(nk) * n * nb, Z(0.0, 0.0));
    for (int q = 0; q < nproc; ++q)
    {
        const int qrow = all_sizes[2 * q];
        const int qband = all_sizes[2 * q + 1];
        const int* rows = &indices[index_begin[q]];
        const int* bands = rows + qrow;
        const Z* src = reinterpret_cast<const Z*>(values.data() + value_begin[q]);
        for (int ik = 0; ik < nk; ++ik)
        {
            for (int b = 0; b < qband; ++b)
            {
                if (bands[b] >= nb)
                {
                    continue;
                }
                Z* dst = &v[(static_cast<size_t>(ik) * nb + bands[b]) * n];
                const Z* column = src + (static_cast<size_t>(ik) * qband + b) * qrow;
                for (int r = 0; r < qrow; ++r)
                {
                    dst[rows[r]] = column[r];
                }
            }
        }
    }
    std::vector<double>().swap(values);
    std::vector<double> w(static_cast<size_t>(nk) * nb);
    for (int ik = 0; ik < nk; ++ik)
    {
        for (int b = 0; b < nb; ++b)
        {
            w[static_cast<size_t>(ik) * nb + b] = wg(ik, b);
        }
    }
    std::vector<int> rows(pv->get_row_size());
    std::vector<int> cols(pv->get_col_size());
    for (size_t i = 0; i < rows.size(); ++i)
    {
        rows[i] = pv->local2global_row(static_cast<int>(i));
    }
    for (size_t j = 0; j < cols.size(); ++j)
    {
        cols[j] = pv->local2global_col(static_cast<int>(j));
    }
    std::vector<Z*> out(nk);
    for (int ik = 0; ik < nk; ++ik)
    {
        out[ik] = DM.get_dmk_ptr(ik);
    }
    try
    {
        hamilt::FoldHip::density(v.data(), w.data(), n, nb, rows, cols, out);
    }
    catch (const std::exception& error)
    {
        std::fprintf(stderr, "%s\n", error.what());
        failed = 1;
    }
    MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, comm);
    return !failed;
}
} // namespace
#endif

template <typename TR>
void dm_from_psi(const Parallel_Orbitals* ParaV,
                const ModuleBase::matrix& wg,
                const psi::Psi<std::complex<double>>& wfc,
                module_dm::DensityMatrix<std::complex<double>, TR>& DM)
{
    assert(ParaV != nullptr);
    ModuleBase::TITLE("elecstate", "dm_from_psi");
    ModuleBase::timer::start("elecstate", "dm_from_psi");
#if (defined(__ROCM) || defined(__CUDA)) && defined(__MPI)
    if (hamilt::gpu_fold_enabled() && dm_from_psi_hip(ParaV, wg, wfc, DM))
    {
        static const int announced = std::fprintf(stdout, "GPU fold: dm_from_psi active\n");
        (void)announced;
        ModuleBase::timer::end("elecstate", "dm_from_psi");
        return;
    }
#endif

    const int nbands_local = wfc.get_nbands();
    const int nbasis_local = wfc.get_nbasis();

    // Allocate the weighted-wavefunction scratch once and reuse it for every k-point.
    psi::Psi<std::complex<double>> wg_wfc(1, nbands_local, nbasis_local, nbasis_local, true);

    for (int ik = 0; ik < wfc.get_nk(); ++ik)
    {
        std::complex<double>* dmk_pointer = DM.get_dmk_ptr(ik);
        dmk_from_psi_impl(ParaV, wg, ik, wfc, dmk_pointer, wg_wfc);
    }

    ModuleBase::timer::end("elecstate", "dm_from_psi");
}

void dmk_from_psi(const Parallel_Orbitals* ParaV,
                 const ModuleBase::matrix& wg,
                 const int ik,
                 const psi::Psi<double>& wfc,
                 double* dmk_out)
{
    assert(ParaV != nullptr);
    assert(dmk_out != nullptr);
    assert(ik >= 0 && ik < wfc.get_nk());

    psi::Psi<double> wg_wfc(1, wfc.get_nbands(), wfc.get_nbasis(), wfc.get_nbasis(), true);
    dmk_from_psi_impl(ParaV, wg, ik, wfc, dmk_out, wg_wfc);
}

void dmk_from_psi(const Parallel_Orbitals* ParaV,
                 const ModuleBase::matrix& wg,
                 const int ik,
                 const psi::Psi<std::complex<double>>& wfc,
                 std::complex<double>* dmk_out)
{
    assert(ParaV != nullptr);
    assert(dmk_out != nullptr);
    assert(ik >= 0 && ik < wfc.get_nk());

    psi::Psi<std::complex<double>> wg_wfc(1,
                                          wfc.get_nbands(),
                                          wfc.get_nbasis(),
                                          wfc.get_nbasis(),
                                          true);
    dmk_from_psi_impl(ParaV, wg, ik, wfc, dmk_out, wg_wfc);
}

template void dm_from_psi(const Parallel_Orbitals* ParaV,
                         const ModuleBase::matrix& wg,
                         const psi::Psi<std::complex<double>>& wfc,
                         module_dm::DensityMatrix<std::complex<double>, std::complex<double>>& DM);
template void dm_from_psi(const Parallel_Orbitals* ParaV,
                         const ModuleBase::matrix& wg,
                         const psi::Psi<std::complex<double>>& wfc,
                         module_dm::DensityMatrix<std::complex<double>, double>& DM);
} // namespace module_dm
