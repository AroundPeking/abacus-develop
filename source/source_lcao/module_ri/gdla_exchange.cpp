#include "gdla_exchange.h"
#include <gdla/contractions/periodic_gw.hpp>

template <typename T>
GdlaExchange<T>::GdlaExchange(const Basis& ao, const Basis& aux, bool gpu, MPI_Comm comm,
                              const std::map<int, Position>& positions,
                              const std::array<Position, 3>& lattice, Cell period)
    : engine_(new gdla::contractions::PeriodicGW<T>(ao, aux))
{
    engine_->use_gpu(gpu);
    engine_->prefer_compact_gpu(gpu);
    engine_->set_parallel(comm, positions, lattice, period);
}

template <typename T>
GdlaExchange<T>::~GdlaExchange() = default;

template <typename T>
bool GdlaExchange<T>::compact() const
{
    return engine_->uses_compact_gpu();
}

template <typename T>
void GdlaExchange<T>::set_Vs(const Blocks& v, double threshold)
{
    engine_->set_Ws(v, threshold);
}

template <typename T>
void GdlaExchange<T>::set_Cs(const Blocks& c, double threshold)
{
    engine_->set_Cs(c, threshold);
}

template <typename T>
void GdlaExchange<T>::set_sectors(const Sectors* sectors)
{
    // Changing sectors invalidates the periodic execution plan.
    const bool reduced = sectors != nullptr;
    if (reduced == reduced_ && (!reduced || *sectors == sectors_))
    {
        return;
    }
    sectors_ = reduced ? *sectors : Sectors{};
    engine_->set_symmetry(reduced, sectors_);
    reduced_ = reduced;
}

template <typename T>
typename GdlaExchange<T>::Blocks GdlaExchange<T>::contract(const Blocks& d, double threshold)
{
    // Consume each spin channel before reusing the same device storage.
    engine_->set_Gs(d, threshold);
    engine_->cal_Sigmas();
    return std::move(engine_->Sigmas);
}

template class GdlaExchange<double>;
template class GdlaExchange<std::complex<double>>;
