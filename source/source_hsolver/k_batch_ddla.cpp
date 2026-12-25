#include "k_batch_ddla.h"
#include "source_base/module_device/device.h"
#include "source_base/timer.h"

#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#include <cstdio>
#include <memory>
#include <complex>
#include <stdexcept>
#if defined(__CUDA)
#include <cuda_runtime_api.h>
#else
#include <hip/hip_runtime_api.h>
#endif

namespace hsolver
{
namespace
{
using Z = std::complex<double>;
using ddla::DDLA_CHECK;

// Each pool owns complete matrices. Only the host redistribution uses MPI.
// A local DDLA handle avoids setting up a second inter-GPU communicator.
struct Handle
{
    ddla::DdlaHandle_t value = nullptr;
    Handle() = default;
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle() { ddla::ddlaDestroy(value); }

    void init()
    {
        DDLA_CHECK(ddla::ddlaInit(value, ddla::DdlaBackend::GPU));
        DDLA_CHECK(ddla::ddlaSet(value, MPI_COMM_SELF));
        int device = -1;
#if defined(__CUDA)
        const bool ok = cudaGetDevice(&device) == cudaSuccess;
#else
        const bool ok = hipGetDevice(&device) == hipSuccess;
#endif
        const int expected = base_device::DeviceContext::instance().get_device_id();
        if (!ok || device != expected)
        {
            throw std::runtime_error("LibDDLA and ABACUS selected different devices");
        }
    }
};

template <typename T>
void addresses(ddla::vector<T*>& pointers, ddla::vector<T>& data, const int stride)
{
    std::vector<T*> host(pointers.size());
    for (std::size_t j = 0; j < host.size(); ++j)
    {
        host[j] = data.data() + j * stride;
    }
    DDLA_CHECK(ddla::ddlaMemcpy(data.handle(), pointers.data(), host.data(), host.size() * sizeof(T*)));
    DDLA_CHECK(ddla::ddlaSynchronize(data.handle()));
}

struct Buffers
{
    int n;
    int nev;
    long factor_id = 0;
    int factored = 0;
    ddla::vector<Z> h;
    ddla::vector<Z> u;
    ddla::vector<double> w;
    ddla::vector<int> status;
    ddla::vector<Z*> a;
    ddla::vector<Z*> b;
    ddla::vector<double*> eigenvalues;

    Buffers(ddla::DdlaHandle_t handle, int order, int bands, int capacity)
        : n(order), nev(bands), h(handle), u(handle), w(handle), status(handle),
          a(handle), b(handle), eigenvalues(handle)
    {
        h.resize(n * n * capacity);
        u.resize(h.size());
        w.resize(n * capacity);
        status.resize(capacity);
        a.resize(capacity);
        b.resize(capacity);
        eigenvalues.resize(capacity);
        addresses(a, h, n * n);
        addresses(b, u, n * n);
        addresses(eigenvalues, w, n);
    }

    bool check(KBatchPanel& panel, int offset)
    {
        DDLA_CHECK(ddla::ddlaMemcpy(h.handle(), panel.status.data(), status.data(), panel.count * sizeof(int)));
        DDLA_CHECK(ddla::ddlaSynchronize(h.handle()));
        for (int j = 0; j < panel.count; ++j)
        {
            if (panel.status[j] != 0)
            {
                if (panel.status[j] > 0) panel.status[j] += offset;
                return false;
            }
        }
        return true;
    }

    void run(KBatchPanel& panel)
    {
        const int m = panel.count;
        const std::size_t bytes = n * n * sizeof(Z);
        const ddla::DdlaHandle_t q = h.handle();
        if (!panel.s_id || factor_id != panel.s_id || factored != m)
        {
            factor_id = 0;
            DDLA_CHECK(ddla::ddlaMemcpy(q, u.data(), panel.s_data(), m * bytes));
            ddla::potrfBatched<Z>(q, 'U', n, b.data(), n, status.data(), m);
            if (!check(panel, n)) return;
            factor_id = panel.s_id;
            factored = m;
        }
        DDLA_CHECK(ddla::ddlaMemcpy(q, h.data(), panel.h.data(), m * bytes));
        // S = U^H U. Complete the authoritative upper triangle before both solves.
        const Z one(1, 0);
        ddla::hermBatched<Z>(q, 'U', n, a.data(), n, m);
        ddla::trsmBatched<Z>(q, 'L', 'U', 'C', 'N', n, n, one, b.data(), n, a.data(), n, m);
        ddla::trsmBatched<Z>(q, 'R', 'U', 'N', 'N', n, n, one, b.data(), n, a.data(), n, m);
        ddla::heevdBatched<Z>(q, 'V', 'U', n, nev, a.data(), n, eigenvalues.data(), a.data(), n, status.data(), m);
        if (!check(panel, 0)) return;
        ddla::trsmBatched<Z>(q, 'L', 'U', 'N', 'N', n, nev, one, b.data(), n, a.data(), n, m);
        const std::size_t kept = n * nev * sizeof(Z);
        DDLA_CHECK(ddla::ddlaMemcpy2D(q, panel.vectors.data(), kept, h.data(), bytes, kept, m));
        DDLA_CHECK(ddla::ddlaMemcpy(q, panel.values.data(), w.data(), m * n * sizeof(double)));
        DDLA_CHECK(ddla::ddlaSynchronize(q));
    }
};

struct Workspace
{
    Handle handle;
    std::unique_ptr<Buffers> buffers;
};
std::unique_ptr<Workspace> workspace;
}

void release_ddla_batch()
{
    workspace.reset();
}

bool prepare_ddla_batch(const KBatchPanel& panel)
{
    try
    {
        if (!workspace)
        {
            workspace.reset(new Workspace);
            workspace->handle.init();
        }
        std::unique_ptr<Buffers>& data = workspace->buffers;
        const int capacity = static_cast<int>(panel.status.size());
        if (!data || data->n != panel.n || data->nev != panel.bands || data->status.size() != panel.status.size())
        {
            data.reset();
            data.reset(new Buffers(workspace->handle.value, panel.n, panel.bands, capacity));
        }
        return true;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "DDLA k batch setup failed: %s\n", e.what());
        release_ddla_batch();
        return false;
    }
}

int solve_ddla_batch(KBatchPanel& panel)
{
    ModuleBase::timer::start("KBatch", "solve_ddla_batch");
    int result = 0;
    try
    {
        workspace->buffers->run(panel);
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "DDLA k batch solve failed: %s\n", e.what());
        result = -1;
    }
    ModuleBase::timer::end("KBatch", "solve_ddla_batch");
    return result;
}
}
