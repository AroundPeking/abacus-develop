#ifndef ABACUS_GDLA_EXCHANGE_H
#define ABACUS_GDLA_EXCHANGE_H

#include <RI/global/Tensor.h>
#include <array>
#include <map>
#include <memory>
#include <mpi.h>
#include <set>

namespace gdla
{
namespace contractions
{
template <class T> class PeriodicGW;
}
}

// HSE has the same four C-W-C-G contractions with W=V_short and G=D.
// Keep the engine across SCF iterations. ABACUS owns spin, signs and energy.
template <typename T>
class GdlaExchange
{
  public:
    using Basis = std::map<int, std::size_t>;
    using Cell = std::array<int, 3>;
    using Position = std::array<double, 3>;
    using Blocks = std::map<int, std::map<std::pair<int, Cell>, RI::Tensor<T>>>;
    using Sectors = std::map<std::pair<int, int>, std::set<Cell>>;

    GdlaExchange(const Basis& ao, const Basis& aux, bool gpu, MPI_Comm comm,
                 const std::map<int, Position>& positions,
                 const std::array<Position, 3>& lattice, Cell period);
    ~GdlaExchange();
    bool compact() const;
    void set_Vs(const Blocks& v, double threshold);
    void set_Cs(const Blocks& c, double threshold);
    void set_sectors(const Sectors* sectors);
    Blocks contract(const Blocks& d, double threshold);

  private:
    std::unique_ptr<gdla::contractions::PeriodicGW<T>> engine_;
    bool reduced_ = false;
    double admit_ = 1.0; // scales the G screening threshold
    Sectors sectors_;
};

#endif
