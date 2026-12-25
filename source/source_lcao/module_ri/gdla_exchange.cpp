#include "gdla_exchange.h"
#include <gdla/contractions/periodic_gw.hpp>
#include <cstdlib>
#include <cstring>

namespace
{
// The spin blocks of one SCF step (uu and ud with SOC) are screened differently, and
// blocks cross the threshold as the density converges. Each change of the G directory
// makes the engine rebuild its execution plan (about 10 s per call for Mo2C SOC on a 9^3
// mesh). With retained screening the directory only grows; admitting blocks from a lower
// threshold makes it settle within the first step, after which every call reuses the plan.
// Keeping more blocks only adds accuracy. ABACUS_GDLA_RETAIN_G=0 restores plain screening;
// ABACUS_GDLA_G_ADMIT (default 0.1) scales the admission threshold. LibGDLA builds without
// retain_screened_Gs keep plain screening.
bool retain_requested()
{
    const char* env = std::getenv("ABACUS_GDLA_RETAIN_G");
    return !(env && std::strcmp(env, "0") == 0);
}
template <class Engine>
auto retain_screened(Engine& engine, int) -> decltype(engine.retain_screened_Gs(true), bool())
{
    const bool on = retain_requested();
    engine.retain_screened_Gs(on);
    return on;
}
template <class Engine>
bool retain_screened(Engine&, long)
{
    return false;
}
double admission(bool retained)
{
    if (!retained)
    {
        return 1.0;
    }
    const char* env = std::getenv("ABACUS_GDLA_G_ADMIT");
    const double f = env ? std::atof(env) : 0.1;
    return f > 0.0 && f <= 1.0 ? f : 0.1;
}
} // namespace

template <typename T>
GdlaExchange<T>::GdlaExchange(const Basis& ao, const Basis& aux, bool gpu, MPI_Comm comm,
                              const std::map<int, Position>& positions,
                              const std::array<Position, 3>& lattice, Cell period)
    : engine_(new gdla::contractions::PeriodicGW<T>(ao, aux))
{
    engine_->use_gpu(gpu);
    engine_->prefer_compact_gpu(gpu);
    engine_->set_parallel(comm, positions, lattice, period);
    admit_ = admission(retain_screened(*engine_, 0));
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
    engine_->set_Gs(d, threshold * admit_);
    engine_->cal_Sigmas();
    return std::move(engine_->Sigmas);
}

template class GdlaExchange<double>;
template class GdlaExchange<std::complex<double>>;
