#ifndef ABACUS_GAMMA_COULOMB_H
#define ABACUS_GAMMA_COULOMB_H

#include "lri_cv.h"
#include <algorithm>
#include <array>
#include <map>
#include <utility>
#include <vector>

namespace ExxLriDetail
{
// Match RI_Tools::cal_period's order. The first image may alias the integral
// cache or a different atom pair, so never accumulate into its shared buffer.
template <class T>
void add_gamma_image(RI::Tensor<T>& sum, const RI::Tensor<T>& image)
{
    sum = sum.empty() ? image : sum + image;
}

template <class T>
void add_gamma_image(std::array<RI::Tensor<T>, 3>& sum, const std::array<RI::Tensor<T>, 3>& image)
{
    for (int axis = 0; axis < 3; ++axis)
    {
        add_gamma_image(sum[axis], image[axis]);
    }
}

template <class T, class U>
void add_gamma_image(std::pair<T, U>& sum, const std::pair<T, U>& image)
{
    add_gamma_image(sum.first, image.first);
    add_gamma_image(sum.second, image.second);
}

using GammaNeighbor = std::pair<int, std::array<int, 3>>;
template <class Block>
using GammaRows = std::map<int, std::map<GammaNeighbor, Block>>;

template <class Block>
void fold_gamma_rows(const GammaRows<Block>& batch, GammaRows<Block>& output)
{
    for (const typename GammaRows<Block>::value_type& row : batch)
    {
        std::map<GammaNeighbor, Block>& folded = output[row.first];
        for (const std::pair<const GammaNeighbor, Block>& item : row.second)
        {
            add_gamma_image(folded[{item.first.first, {0, 0, 0}}], item.second);
        }
    }
}

// Only for single-point Gamma with a single short-range channel. The images of
// an atom pair are added up as they are computed. Screening and inter-rank
// reduction are still the consumers' responsibility. Raw image values needed
// for the three-centre fit can be regenerated from the radial tables.
template <class T>
void gamma_coulomb(LRI_CV<T>& cv, const UnitCell& cell, const std::vector<int>& rows,
                   const std::vector<GammaNeighbor>& neighbors, bool derivatives,
                   GammaRows<RI::Tensor<T>>& v, GammaRows<std::array<RI::Tensor<T>, 3>>& dv)
{
    v = cv.cal_Vs(cell, rows, neighbors, {{"writable_Vws", false}, {"sum_images", true}});
    if (derivatives)
    {
        dv = cv.cal_dVs(cell, rows, neighbors, {{"writable_dVws", false}, {"sum_images", true}});
    }
}

// Export-only Gamma: all images of each ordered atom pair must be on
// its owner. Keep the short-range V cache only for the current batch.
template <class T>
void gamma_coefficients(LRI_CV<T>& cv, const UnitCell& cell, const std::vector<int>& rows,
                        const std::vector<GammaNeighbor>& neighbors, GammaRows<RI::Tensor<T>>& result)
{
    const std::map<std::string, bool> flags{{"cal_dC", false}, {"writable_Cws", true},
                                             {"writable_dCws", false}, {"writable_Vws", true},
                                             {"writable_dVws", false}, {"sum_images", true}};
    constexpr std::size_t chunk = 4;
    for (std::size_t begin = 0; begin < rows.size(); begin += chunk)
    {
        const std::size_t end = std::min(begin + chunk, rows.size());
        const std::vector<int> batch(rows.begin() + begin, rows.begin() + end);
        fold_gamma_rows(cv.cal_Cs_dCs(cell, batch, neighbors, flags).first, result);
        cv.clear_cache();
    }
}
} // namespace ExxLriDetail
#endif
