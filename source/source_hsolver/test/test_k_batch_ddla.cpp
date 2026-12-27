#include "source_base/module_device/device.h"
#include "source_base/parallel_global.h"
#include "source_hsolver/k_batch_check.h"
#include "source_hsolver/k_batch_ddla.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <stdexcept>

namespace
{
using Z = std::complex<double>;
using hsolver::KBatchPanel;

void check(bool ok)
{
    if (!ok) throw std::runtime_error("DDLA k batch test failed");
}

void run(KBatchPanel& panel, int count, long id, double shift)
{
    panel.count = count;
    panel.s_id = id;
    const int n = panel.n;
    const int nev = panel.bands;
    for (int k = 0; k < count; ++k)
    {
        for (int col = 0; col < n; ++col)
        {
            for (int row = 0; row < n; ++row)
            {
                const int i = (k * n + col) * n + row;
                if (row == col)
                {
                    panel.h[i] = 1.0 + k + row * 0.1 + shift;
                    panel.s[i] = 2.0 + id * 0.2 + row * 0.01;
                }
                else if (row < col)
                {
                    panel.h[i] = Z(0.02, -0.04) / double(col - row);
                    panel.s[i] = Z(-0.01, 0.03) / double(col - row);
                }
                else
                {
                    panel.h[i] = Z(42.0, 12.0);
                    panel.s[i] = Z(-5.0, 23.0);
                }
            }
        }
    }
    const std::vector<Z> before_h = panel.h;
    const std::vector<Z> before_s = panel.s;
    check(hsolver::prepare_ddla_batch(panel));
    check(hsolver::solve_ddla_batch(panel) == 0);
    check(before_h == panel.h && before_s == panel.s);
    for (int k = 0; k < count; ++k)
    {
        check(panel.status[k] == 0);
        const double* w = panel.values.data() + k * n;
        check(std::is_sorted(w, w + n));
        const hsolver::KBatchError e = hsolver::check_k_eigenpairs(n, nev, &panel.h[k * n * n],
            &panel.s[k * n * n], &panel.vectors[k * n * nev], w);
        check(e.relative < 1e-10 && e.orthogonality < 1e-10);
    }
}
}

int main(int argc, char** argv)
{
    int nproc = 0;
    int nthread = 0;
    int rank = 0;
    Parallel_Global::read_pal_param(argc, argv, nproc, nthread, rank);
    POOL_WORLD = MPI_COMM_NULL;
    KP_WORLD = MPI_COMM_NULL;
    INT_BGROUP = MPI_COMM_NULL;
    BP_WORLD = MPI_COMM_NULL;
    GRID_WORLD = MPI_COMM_NULL;
    DIAG_WORLD = MPI_COMM_NULL;
    int result = 0;
    try
    {
        base_device::DeviceContext::instance().init();
        KBatchPanel panel(67, 13, 3);
        run(panel, 3, 1, 0.);
        run(panel, 3, 1, 1.);
        run(panel, 2, 2, 0.);
        run(panel, 2, 3, 0.);
        panel.s_id = 0;
        panel.s[67 * 67] = -1.;
        check(hsolver::solve_ddla_batch(panel) == 0);
        check(panel.status[1] == 68);
        run(panel, 1, 0, 0.);
        std::cout << "DDLA k batch checks passed" << std::endl;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << std::endl;
        result = 1;
    }
    hsolver::release_ddla_batch();
    Parallel_Global::finalize_mpi();
    return result;
}
