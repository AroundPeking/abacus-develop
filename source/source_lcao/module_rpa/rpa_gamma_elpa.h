#ifndef ABACUS_RPA_GAMMA_ELPA_H
#define ABACUS_RPA_GAMMA_ELPA_H

#include <array>
#include <complex>
#include <map>
#include <utility>

namespace RI
{
template <typename T>
class Tensor;
}

namespace ModuleRI
{
using GammaOverlapMap = std::map<int, std::map<std::pair<int, std::array<double, 3>>, RI::Tensor<std::complex<double>>>>;

// Single-rank, single real Gamma only. On success replace sf with ss^+ sf.
// A false return leaves both maps intact for the CPU path. Device failures throw.
bool project_gamma_elpa(int nproc, int nq, double cutoff, const GammaOverlapMap& ss, GammaOverlapMap& sf);
} // namespace ModuleRI
#endif
