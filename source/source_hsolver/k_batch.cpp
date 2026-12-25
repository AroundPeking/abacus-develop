#include "k_batch.h"
#include "k_batch_panel.h"
#ifdef ABACUS_DDLA_K_BATCH
#include "k_batch_ddla.h"
#endif
#include "parallel_k2d.h"
#include "k_batch_check.h"
#include "hs_matrix.h"
#include "source_base/matrix.h"
#include "source_base/module_external/scalapack_connector.h"
#include "source_base/parallel_common.h"
#include "source_base/parallel_reduce.h"
#include "source_base/timer.h"
#include "source_base/tool_quit.h"

#include <mpi.h>
#ifdef ABACUS_ROCSOLVER_K_BATCH
#include <hip/hip_runtime_api.h>
#include <rocsolver/rocsolver.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <cstdlib>
#include <string>
#include <vector>

namespace hsolver
{
namespace
{
using Z = std::complex<double>;
using Panel = KBatchPanel;
#ifdef ABACUS_ROCSOLVER_K_BATCH
using RZ = rocblas_double_complex;
static_assert(sizeof(Z) == sizeof(RZ), "complex ABI mismatch");

// Cholesky factor U (S = U^H U) of the S of a panel, kept on the device between SCF steps while
// that S is kept unchanged (Panel::s_id). Lives as long as the process.
struct Factor
{
    RZ* u = nullptr;
    size_t capacity = 0;
    long id = 0;
    int count = 0;
    int n = 0;
};

Factor& kept_factor()
{
    static Factor* factor = new Factor;
    return *factor;
}

struct DevicePanel
{
    rocblas_handle handle = nullptr;
    void* storage = nullptr;
    RZ* h = nullptr;
    double* w = nullptr;
    int* info = nullptr;

    DevicePanel() = default;
    DevicePanel(const DevicePanel&) = delete;
    DevicePanel& operator=(const DevicePanel&) = delete;
    ~DevicePanel()
    {
        if (handle) rocblas_destroy_handle(handle);
        if (storage && hipFree(storage) != hipSuccess)
        {
            std::fprintf(stderr, "K batch device buffer release failed\n");
        }
    }

    bool prepare(const Panel& p)
    {
        const size_t span = p.values.size();
        const size_t bytes = p.h.size() * sizeof(Z) + span * sizeof(double) + p.status.size() * sizeof(int);
        Factor& f = kept_factor();
        const size_t grow = f.capacity < p.s.size() ? p.s.size() * sizeof(Z) : 0;
        size_t available = 0;
        size_t total = 0;
        if (hipMemGetInfo(&available, &total) != hipSuccess || bytes + grow > available / 4) return false;
        if (grow > 0)
        {
            if (f.u != nullptr && hipFree(f.u) != hipSuccess) return false;
            f = Factor();
            if (hipMalloc(&f.u, grow) != hipSuccess)
            {
                f.u = nullptr;
                return false;
            }
            f.capacity = p.s.size();
        }
        if (rocblas_create_handle(&handle) != rocblas_status_success || hipMalloc(&storage, bytes) != hipSuccess)
        {
            return false;
        }
        h = static_cast<RZ*>(storage);
        w = reinterpret_cast<double*>(h + p.h.size());
        info = reinterpret_cast<int*>(w + span);
        return true;
    }

    // statuses of the panel; false when any is not zero
    bool statuses(Panel& p, const int offset)
    {
        if (hipMemcpy(p.status.data(), info, p.count * sizeof(int), hipMemcpyDeviceToHost) != hipSuccess)
        {
            p.status.assign(p.status.size(), -1);
            return false;
        }
        bool fine = true;
        for (int j = 0; j < p.count; ++j)
        {
            if (p.status[j] != 0)
            {
                p.status[j] += offset;
                fine = false;
            }
        }
        return fine;
    }

    // The generalized problem H x = e S x as rocsolver_zhegvdj solves it (S = U^H U, reduce,
    // solve, x = U^-1 y), with U kept while S is, and x formed for the lowest bands only.
    int run(Panel& p)
    {
        const int n = p.n;
        const int m = p.count;
        const int ld = n * n;
        const int lz = n * p.bands;
        const size_t bytes = m * ld * sizeof(Z);
        Factor& f = kept_factor();
        if (p.s_id == 0 || f.id != p.s_id || f.count != m || f.n != n)
        {
            f.id = 0;
            if (hipMemcpy(f.u, p.s_data(), bytes, hipMemcpyHostToDevice) != hipSuccess) return -2;
            const auto rc = rocsolver_zpotrf_strided_batched(handle, rocblas_fill_upper, n, f.u, n, ld, info, m);
            if (rc != rocblas_status_success) return 100 + static_cast<int>(rc);
            // S not positive definite: hegvdj reports n + the potrf info
            if (!statuses(p, n)) return 0;
            f.id = p.s_id;
            f.count = m;
            f.n = n;
        }
        if (hipMemcpy(h, p.h.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) return -2;
        auto rc = rocsolver_zhegst_strided_batched(handle, rocblas_eform_ax, rocblas_fill_upper, n, h, n, ld, f.u, n,
                                                   ld, m);
        if (rc != rocblas_status_success) return 200 + static_cast<int>(rc);
        // heevd (divide and conquer) is 2x faster at n = 536, but on the Mo2C SOC panels it gave
        // eigenvectors with residual 2e-3 (rocSOLVER 3.20, DTK 25.04): keep heevdj.
        rc = rocsolver_zheevdj_strided_batched(handle, rocblas_evect_original, rocblas_fill_upper, n, h, n, ld, w, n,
                                               info, m);
        if (rc != rocblas_status_success) return 300 + static_cast<int>(rc);
        if (!statuses(p, 0)) return 0;
        const RZ one{1.0, 0.0};
        if (rocblas_ztrsm_strided_batched(handle, rocblas_side_left, rocblas_fill_upper, rocblas_operation_none,
                                          rocblas_diagonal_non_unit, n, p.bands, &one, f.u, n, ld, h, n, ld, m)
            != rocblas_status_success)
        {
            return -4;
        }
        if (hipMemcpy(p.values.data(), w, m * n * sizeof(double), hipMemcpyDeviceToHost) != hipSuccess)
        {
            return -3;
        }
        // Keep the lowest bands from each matrix, skipping the unused trailing columns.
        const size_t row = lz * sizeof(Z);
        if (hipMemcpy2D(p.vectors.data(), row, h, ld * sizeof(Z), row, m, hipMemcpyDeviceToHost) != hipSuccess)
        {
            return -5;
        }
        return 0;
    }
};

int solve_dcu(DevicePanel& device, Panel& p)
{
    ModuleBase::timer::start("KBatch", "solve_dcu");
    const int status = device.run(p);
    ModuleBase::timer::end("KBatch", "solve_dcu");
    return status;
}

#endif

// The global 2D layout of every process (its local rows and columns) and the pool it is in.
struct Layouts
{
    std::vector<int> nrow;
    std::vector<int> ncol;
    std::vector<int> row_begin;
    std::vector<int> col_begin;
    std::vector<int> rows;
    std::vector<int> cols;
    std::vector<int> pool;
};

std::vector<int> gather_ints(const std::vector<int>& mine, const std::vector<int>& counts, std::vector<int>& begin)
{
    begin.assign(counts.size(), 0);
    for (size_t q = 1; q < counts.size(); ++q)
    {
        begin[q] = begin[q - 1] + counts[q - 1];
    }
    std::vector<int> all(begin.back() + counts.back());
    MPI_Allgatherv(mine.data(), static_cast<int>(mine.size()), MPI_INT, all.data(), counts.data(), begin.data(),
                   MPI_INT, MPI_COMM_WORLD);
    return all;
}

Layouts gather_layouts(const Parallel_2D& global, int my_pool)
{
    int nproc = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &nproc);
    Layouts lay;
    std::vector<int> rows(global.get_row_size());
    std::vector<int> cols(global.get_col_size());
    for (size_t i = 0; i < rows.size(); ++i)
    {
        rows[i] = global.local2global_row(static_cast<int>(i));
    }
    for (size_t i = 0; i < cols.size(); ++i)
    {
        cols[i] = global.local2global_col(static_cast<int>(i));
    }
    const int sizes[3] = {static_cast<int>(rows.size()), static_cast<int>(cols.size()), my_pool};
    std::vector<int> all(3 * nproc);
    MPI_Allgather(sizes, 3, MPI_INT, all.data(), 3, MPI_INT, MPI_COMM_WORLD);
    for (int q = 0; q < nproc; ++q)
    {
        lay.nrow.push_back(all[3 * q]);
        lay.ncol.push_back(all[3 * q + 1]);
        lay.pool.push_back(all[3 * q + 2]);
    }
    lay.rows = gather_ints(rows, lay.nrow, lay.row_begin);
    lay.cols = gather_ints(cols, lay.ncol, lay.col_begin);
    return lay;
}

// H(k) and S(k) of the panel's k points iks (grouped by pool, owner[j] the pool of iks[j]) built
// together on every process from H(R), S(R), then sent whole to the process of their pool, which
// stores its own in slot order. False on every process when any of them cannot build them so.
bool gather_panel(HSMatrix<Z>& matrices, const Layouts& lay, const std::vector<int>& iks,
                  const std::vector<int>& owner, int me, int order, Panel& p)
{
    int nproc = 1;
    int rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &nproc);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const size_t nloc = static_cast<size_t>(lay.nrow[rank]) * lay.ncol[rank];
    std::vector<Z> hk;
    std::vector<Z> sk;
    // S(k) does not change during the SCF: keep this panel's S, ordered as in p.s, by its k points
    // and their pools, and build and send it again only when the Hamiltonian reports a change.
    struct Held
    {
        std::vector<Z> s;
        long id = 0;
    };
    static std::map<std::vector<int>, Held> held;
    static long next_id = 0;
    std::vector<int> key(iks);
    key.push_back(-1);
    key.insert(key.end(), owner.begin(), owner.end());
    const auto found = held.find(key);
    bool same = false;
    int flags[3] = {0, 0, 0}; // failed, S unchanged, S rebuilt
    flags[0] = !matrices.hs_at_ks(iks, hk, sk, found != held.end() ? &same : nullptr) || hk.size() != nloc * iks.size()
               || 2 * hk.size() > static_cast<size_t>(std::numeric_limits<int>::max());
    flags[1] = same ? 1 : 0;
    flags[2] = same ? 0 : 1;
    MPI_Allreduce(MPI_IN_PLACE, flags, 3, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (flags[1] && flags[2])
    {
        held.erase(key); // the processes disagree: rebuild everything next time
        flags[0] = 1;
    }
    if (flags[0])
    {
        return false;
    }
    ModuleBase::timer::start("KBatch", "gather_panel");
    std::vector<int> send_count(nproc, 0);
    std::vector<int> send_begin(nproc, 0);
    std::vector<int> recv_count(nproc, 0);
    std::vector<int> recv_begin(nproc, 0);
    const int mine = static_cast<int>(std::count(owner.begin(), owner.end(), me));
    for (int q = 0; q < nproc; ++q)
    {
        const auto first = std::find(owner.begin(), owner.end(), lay.pool[q]);
        const int count = static_cast<int>(std::count(owner.begin(), owner.end(), lay.pool[q]));
        send_begin[q] = static_cast<int>(2 * nloc * (first - owner.begin()));
        send_count[q] = static_cast<int>(2 * nloc * count);
        recv_count[q] = 2 * lay.nrow[q] * lay.ncol[q] * mine;
        recv_begin[q] = q == 0 ? 0 : recv_begin[q - 1] + recv_count[q - 1];
    }
    const size_t total = static_cast<size_t>(recv_begin[nproc - 1]) + recv_count[nproc - 1];
    const int ld = order * order;
    for (int which = 0; which < (same ? 1 : 2); ++which)
    {
        std::vector<Z>& local = which == 0 ? hk : sk;
        std::vector<Z>& full = which == 0 ? p.h : p.s;
        std::vector<double> received(total);
        MPI_Alltoallv(reinterpret_cast<double*>(local.data()), send_count.data(), send_begin.data(), MPI_DOUBLE,
                      received.data(), recv_count.data(), recv_begin.data(), MPI_DOUBLE, MPI_COMM_WORLD);
        std::vector<Z>().swap(local);
        for (int q = 0; q < nproc; ++q)
        {
            const int nr = lay.nrow[q];
            const int nc = lay.ncol[q];
            const int* rows = &lay.rows[lay.row_begin[q]];
            const int* cols = &lay.cols[lay.col_begin[q]];
            const Z* block = reinterpret_cast<const Z*>(received.data() + recv_begin[q]);
            for (int m = 0; m < mine; ++m)
            {
                Z* dst = &full[static_cast<size_t>(m) * ld];
                const Z* src = block + static_cast<size_t>(m) * nr * nc;
                for (int c = 0; c < nc; ++c)
                {
                    for (int r = 0; r < nr; ++r)
                    {
                        dst[static_cast<size_t>(cols[c]) * order + rows[r]] = src[static_cast<size_t>(c) * nr + r];
                    }
                }
            }
        }
    }
    p.count = mine;
    if (same)
    {
        p.s_held = found->second.s.data();
        p.s_id = found->second.id;
    }
    else
    {
        // keep at most one panel's worth of S
        held.erase(key);
        const size_t size = static_cast<size_t>(mine) * ld;
        size_t kept = size;
        for (const auto& entry: held)
        {
            kept += entry.second.s.size();
        }
        if (kept <= p.s.size())
        {
            Held& entry = held[key];
            entry.s.assign(p.s.begin(), p.s.begin() + size);
            entry.id = ++next_id;
            p.s_id = entry.id; // p.s holds it too: the solver may keep its factor
        }
    }
    ModuleBase::timer::end("KBatch", "gather_panel");
    return true;
}

bool valid(const Panel& p)
{
    for (int j = 0; j < p.count; ++j)
    {
        if (p.status[j] != 0)
        {
            std::fprintf(stderr, "K batch slot %d info=%d\n", j, p.status[j]);
            return false;
        }
        const double* w = &p.values[j * p.n];
        for (int i = 0; i < p.bands; ++i)
        {
            if (!std::isfinite(w[i]) || (i > 0 && w[i] < w[i-1])) return false;
        }
    }
    for (int i = 0; i < p.count * p.n * p.bands; ++i)
    {
        if (!std::isfinite(p.vectors[i].real()) || !std::isfinite(p.vectors[i].imag())) return false;
    }
    return true;
}
} // namespace

bool try_k_batch(Parallel_K2D<Z>& layout, HSMatrix<Z>& matrices, psi::Psi<Z>& wave,
                 ModuleBase::matrix& energies, int order, int bands)
{
    const char* option = std::getenv("ABACUS_K_BATCH");
    std::string mode = option ? option : "";
    Parallel_Common::bcast_string(mode);
    if (mode.empty() || mode == "off") return false;
    bool supported = false;
#ifdef ABACUS_ROCSOLVER_K_BATCH
    supported = mode == "jacobi";
#endif
#ifdef ABACUS_DDLA_K_BATCH
    supported = supported || mode == "ddla";
#endif
    if (!supported)
    {
        ModuleBase::WARNING_QUIT("KBatch", "Unknown ABACUS_K_BATCH mode");
    }
    const auto* kp = layout.get_pKpoints();
    const int me = layout.get_my_pool();
    const int max_count = layout.get_pKpoints()->get_max_nks_pool();
    const int nk = wave.get_nk();
    if (order <= 0 || order > 1024 || bands < 1 || bands > order || max_count < 2
        || nk > std::numeric_limits<int>::max() / bands || nk < layout.get_kpar()
        || energies.nc < bands || energies.nr < nk)
    {
        return false;
    }
    const char* setting = std::getenv("ABACUS_K_WIDTH");
    char* endptr = nullptr;
    const long requested = setting ? std::strtol(setting, &endptr, 10) : 32;
    const bool valid_width = requested >= 1 && requested <= 32 && (!endptr || !*endptr);
    int width = valid_width ? static_cast<int>(requested) : 0;
    Parallel_Common::bcast_int(width);
    if (width < 1 || width > 32)
    {
        ModuleBase::WARNING_QUIT("KBatch", "ABACUS_K_WIDTH must be between 1 and 32");
    }
    width = std::min(width, max_count);
    // Reuse one host workspace across SCF calls. H, eigenvectors and
    // statuses are overwritten for every active slot. Only the separately
    // validated overlap cache can supply numerical data from an earlier call.
    static thread_local std::unique_ptr<Panel> workspace;
    if (!workspace || workspace->n != order || workspace->bands != bands
        || workspace->status.size() != static_cast<std::size_t>(width))
    {
        workspace.reset();
        workspace.reset(new Panel(order, bands, width));
    }
    Panel& p = *workspace;
    p.s_held = nullptr;
    p.s_id = 0;
    p.count = 0;
    int error = 0;
#ifdef ABACUS_ROCSOLVER_K_BATCH
    DevicePanel device;
    if (mode == "jacobi") error = !device.prepare(p);
#endif
#ifdef ABACUS_DDLA_K_BATCH
    if (mode == "ddla") error = !prepare_ddla_batch(p);
#endif
    Parallel_Reduce::reduce_max(error);
    if (error)
    {
        std::fprintf(stderr, "K batch allocation failed, using original solver\n");
        return false;
    }
    const char* diagnostic = std::getenv("ABACUS_K_CHECK");
    const bool verify = diagnostic && std::string(diagnostic) == "1";
    static const bool announce = [&]() {
        std::fprintf(stdout, "K batch solver=%s width=%d pool=%d nk=%d n=%d bands=%d\n",
                     mode.c_str(), width, me, kp->nks_pool[me], order, bands);
        return true;
    }();
    (void)announce;
    const int ld = order * order;
    const int lz = order * bands;
    std::vector<double> spectrum(static_cast<size_t>(nk) * bands, 0.);
    double residual = 0;
    double orthogonality = 0;
    // Build each panel's H(k), S(k) together and move them in one exchange when the
    // Hamiltonian can (ABACUS_GPU_FOLD); otherwise one k point at a time.
    bool together = true;
    const Layouts lay = gather_layouts(*layout.get_p2D_global(), me);
    for (int first = 0; first < max_count; first += width)
    {
        p.s_held = nullptr;
        p.s_id = 0;
        const int end = std::min(max_count, first + width);
        p.count = 0;
        std::vector<int> iks;
        std::vector<int> owner;
        for (int pool = 0; pool < layout.get_kpar(); ++pool)
        {
            for (int slot = first; slot < std::min(end, kp->nks_pool[pool]); ++slot)
            {
                iks.push_back(kp->startk_pool[pool] + slot);
                owner.push_back(pool);
            }
        }
        together = together && gather_panel(matrices, lay, iks, owner, me, order, p);
        for (int slot = first; slot < end && !together; ++slot)
        {
            std::vector<int> points;
            for (int pool = 0; pool < layout.get_kpar(); ++pool)
            {
                if (slot < kp->nks_pool[pool]) points.push_back(kp->startk_pool[pool] + slot);
            }
            // Each distribution overwrites the pool buffers. Retain private
            // column-major copies for the destructive generalized solve.
            layout.distribute_hsk(matrices, points, order);
            if (slot < kp->nks_pool[me])
            {
                std::copy_n(layout.hk_pool.data(), ld, &p.h[p.count * ld]);
                std::copy_n(layout.sk_pool.data(), ld, &p.s[p.count * ld]);
                ++p.count;
            }
        }
        int status = 0;
        if (p.count > 0)
        {
#ifdef ABACUS_ROCSOLVER_K_BATCH
            if (mode == "jacobi") status = solve_dcu(device, p);
#endif
#ifdef ABACUS_DDLA_K_BATCH
            if (mode == "ddla") status = solve_ddla_batch(p);
#endif
        }
        error = status != 0 || !valid(p);
        if (!error && verify)
        {
            for (int j = 0; j < p.count; ++j)
            {
                const auto check = check_k_eigenpairs(order, bands, &p.h[j * ld], p.s_data() + j * ld,
                                                      &p.vectors[j * lz], &p.values[j * order]);
                residual = std::max(residual, check.relative);
                orthogonality = std::max(orthogonality, check.orthogonality);
            }
            if (residual > 1.e-8 || orthogonality > 1.e-8)
            {
                std::fprintf(stderr, "K batch check failed residual=%g orthogonality=%g\n", residual, orthogonality);
                error = 1;
            }
        }
        if (error) std::fprintf(stderr, "K batch error pool=%d first=%d status=%d\n", me, first, status);
        Parallel_Reduce::reduce_max(error);
        if (error) ModuleBase::WARNING_QUIT("KBatch", "Generalized eigensolve failed");
        for (int j = 0; j < p.count; ++j)
        {
            const int ik = kp->startk_pool[me] + first + j;
            std::copy_n(&p.values[j * order], bands, &spectrum[ik * bands]);
        }
        // All ranks participate, including ranks with a shorter final panel.
        auto* global = layout.get_p2D_global();
        for (int slot = first; slot < end; ++slot)
        {
            for (int pool = 0; pool < layout.get_kpar(); ++pool)
            {
                if (slot >= kp->nks_pool[pool]) continue;
                int desc[9];
                const int* local = layout.get_p2D_pool()->desc;
                std::copy_n(local, 9, desc);
                if (pool != me) desc[1] = -1;
                const int ik = kp->startk_pool[pool] + slot;
                wave.fix_k(ik);
                Z* src = &p.vectors[(slot - first) * lz];
                Cpxgemr2d(order, bands, src, 1, 1, desc, wave.get_pointer(), 1, 1,
                          global->desc, global->blacs_ctxt);
            }
        }
    }
    if (verify)
    {
        std::fprintf(stdout, "K check pool=%d count=%d residual=%.9e orthogonality=%.9e\n",
                     me, kp->nks_pool[me], residual, orthogonality);
    }
    Parallel_Reduce::reduce_all(spectrum.data(), nk * bands);
    for (int ik = 0; ik < nk; ++ik)
    {
        std::copy_n(&spectrum[ik * bands], bands, &energies(ik, 0));
    }
    return true;
}
} // namespace hsolver
