#include "k_batch.h"
#include "parallel_k2d.h"
#include "k_batch_check.h"
#include "source_base/matrix.h"
#include "source_base/module_external/scalapack_connector.h"
#include "source_base/parallel_common.h"
#include "source_base/parallel_reduce.h"
#include "source_base/timer.h"
#include "source_base/tool_quit.h"

#include <hip/hip_runtime_api.h>
#include <rocsolver/rocsolver.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <cstdlib>
#include <string>
#include <vector>

namespace hsolver
{
namespace
{
using Z = std::complex<double>;
using RZ = rocblas_double_complex;
static_assert(sizeof(Z) == sizeof(RZ), "complex ABI mismatch");

struct Panel
{
    int n;
    int bands;
    int count;
    std::vector<Z> h;
    std::vector<Z> s;
    std::vector<Z> vectors;
    std::vector<double> values;
    std::vector<int> status;

    Panel(int order, int nev, int capacity) : n(order), bands(nev), count(0)
    {
        h.resize(n * n * capacity);
        s.resize(h.size());
        vectors.resize(n * bands * capacity);
        values.resize(n * capacity);
        status.resize(capacity);
    }
};

struct DevicePanel
{
    rocblas_handle handle = nullptr;
    void* storage = nullptr;
    RZ* h = nullptr;
    RZ* s = nullptr;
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
        const size_t bytes = 2 * p.h.size() * sizeof(Z) + span * sizeof(double) + p.status.size() * sizeof(int);
        size_t available = 0;
        size_t total = 0;
        if (hipMemGetInfo(&available, &total) != hipSuccess || bytes > available / 4) return false;
        if (rocblas_create_handle(&handle) != rocblas_status_success || hipMalloc(&storage, bytes) != hipSuccess)
        {
            return false;
        }
        h = static_cast<RZ*>(storage);
        s = h + p.h.size();
        w = reinterpret_cast<double*>(s + p.s.size());
        info = reinterpret_cast<int*>(w + span);
        return true;
    }

    int run(Panel& p)
    {
        const int n = p.n;
        const int m = p.count;
        const int ld = n * n;
        const int lz = n * p.bands;
        const size_t bytes = m * ld * sizeof(Z);
        if (hipMemcpy(h, p.h.data(), bytes, hipMemcpyHostToDevice) != hipSuccess
            || hipMemcpy(s, p.s.data(), bytes, hipMemcpyHostToDevice) != hipSuccess)
        {
            return -2;
        }
        const auto rc = rocsolver_zhegvdj_strided_batched(handle, rocblas_eform_ax, rocblas_evect_original,
                                                         rocblas_fill_upper, n, h, n, ld, s, n, ld, w, n, info, m);
        if (rc != rocblas_status_success) return 100 + static_cast<int>(rc);
        if (hipMemcpy(p.status.data(), info, m * sizeof(int), hipMemcpyDeviceToHost) != hipSuccess
            || hipMemcpy(p.values.data(), w, m * n * sizeof(double), hipMemcpyDeviceToHost) != hipSuccess)
        {
            return -3;
        }
        // rocSOLVER overwrites H with the full basis. Keep the lowest
        // bands from each matrix, skipping the unused trailing columns.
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
    if (mode != "jacobi")
    {
        ModuleBase::WARNING_QUIT("KBatch", "Unknown ABACUS_K_BATCH mode");
    }
    const auto* kp = layout.get_pKpoints();
    const int me = layout.get_my_pool();
    const int max_count = layout.get_pKpoints()->get_max_nks_pool();
    const int nk = wave.get_nk();
    if (order <= 0 || order > 512 || bands < 1 || bands > order || max_count < 2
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
    Panel p(order, bands, width);
    DevicePanel device;
    int error = !device.prepare(p);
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
    for (int first = 0; first < max_count; first += width)
    {
        const int end = std::min(max_count, first + width);
        p.count = 0;
        for (int slot = first; slot < end; ++slot)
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
            status = solve_dcu(device, p);
        }
        error = status != 0 || !valid(p);
        if (!error && verify)
        {
            for (int j = 0; j < p.count; ++j)
            {
                const auto check = check_k_eigenpairs(order, bands, &p.h[j * ld], &p.s[j * ld],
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
