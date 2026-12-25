#include "../gdla_exchange.h"
#include "source_base/parallel_global.h"
#include <cmath>
#include <complex>
#include <iostream>
#include <stdexcept>

namespace
{
template <typename T>
void check(T value)
{
    using Exchange = GdlaExchange<T>;
    using Cell = typename Exchange::Cell;
    using Blocks = typename Exchange::Blocks;
    const typename Exchange::Basis basis{{0, 1}};
    const std::map<int, typename Exchange::Position> positions{{0, {0., 0., 0.}}};
    const std::array<typename Exchange::Position, 3> lattice{{{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}}};
    Exchange engine(basis, basis, false, MPI_COMM_SELF, positions, lattice, Cell{3, 1, 1});
    const auto site = std::make_pair(0, Cell{});
    Blocks c;
    Blocks v;
    Blocks d;
    c[0][site] = RI::Tensor<T>({1, 1, 1});
    c[0][site].ptr()[0] = 0.5;
    v[0][site] = RI::Tensor<T>({1, 1});
    v[0][site].ptr()[0] = 2.;
    d[0][site] = RI::Tensor<T>({1, 1});
    engine.set_Cs(c, 0.);
    engine.set_Vs(v, 0.);
    typename Exchange::Sectors sectors;
    sectors[{0, 0}].insert(Cell{});
    for (int step = 0; step < 6; ++step)
    {
        engine.set_sectors(step == 0 || step == 5 ? nullptr : &sectors);
        const T density = (step + 1.) * value;
        d[0][site].ptr()[0] = density;
        const auto h = engine.contract(d, 0.);
        // The four contractions coincide for a single on-site orbital.
        const auto error = std::abs(h.at(0).at(site).ptr()[0] - 4. * 0.5 * 0.5 * 2. * density);
        if (!(error < 1e-13))
        {
            throw std::runtime_error("incorrect raw HSE exchange or stale density");
        }
    }
}
}

int main(int argc, char** argv)
{
    int size = 0;
    int threads = 0;
    int rank = 0;
    Parallel_Global::read_pal_param(argc, argv, size, threads, rank);
    POOL_WORLD = MPI_COMM_NULL;
    KP_WORLD = MPI_COMM_NULL;
    INT_BGROUP = MPI_COMM_NULL;
    BP_WORLD = MPI_COMM_NULL;
    GRID_WORLD = MPI_COMM_NULL;
    DIAG_WORLD = MPI_COMM_NULL;
    check(0.2);
    check(std::complex<double>(0.2, -0.3));
    std::cout << "GDLA real and complex HSE channels passed" << std::endl;
    Parallel_Global::finalize_mpi();
}
