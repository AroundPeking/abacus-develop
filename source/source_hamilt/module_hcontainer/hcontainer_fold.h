#pragma once

#if defined(__ROCM) || defined(__CUDA)
#include "hcontainer.h"
#include "kernel/fold_hip.h"

#include <cstdlib>
#include <cstring>
#include <vector>

namespace hamilt
{
/// ABACUS_GPU_FOLD=1 folds H(R), S(R) and DM between real and k space on the GPU.
inline bool gpu_fold_enabled()
{
    const char* setting = std::getenv("ABACUS_GPU_FOLD");
#ifdef __ROCM
    if (!setting) setting = std::getenv("ABACUS_HIP_FOLD");
#endif
    return setting && std::strcmp(setting, "1") == 0;
}

/// The atom pairs of c and their R vectors in the form FoldHip works on. False when the
/// storage is not the container's one array with each pair's R blocks back to back.
template <typename T>
bool fold_layout(const HContainer<T>& c, std::vector<FoldHip::Pair>& pairs, std::vector<int>& R)
{
    pairs.clear();
    R.clear();
    const T* base = c.get_wrapper();
    if (base == nullptr)
    {
        return false;
    }
    for (size_t i = 0; i < c.size_atom_pairs(); ++i)
    {
        const AtomPair<T>& ap = c.get_atom_pair(static_cast<int>(i));
        const int rows = ap.get_row_size();
        const int cols = ap.get_col_size();
        const int nR = static_cast<int>(ap.get_R_size());
        if (rows * cols == 0 || nR == 0)
        {
            continue;
        }
        const T* first = ap.get_pointer(0);
        if (first < base || static_cast<size_t>(first - base) >= c.get_nnr())
        {
            return false;
        }
        FoldHip::Pair p;
        p.offset = static_cast<size_t>(first - base);
        p.rows = rows;
        p.cols = cols;
        p.row0 = ap.get_begin_row();
        p.col0 = ap.get_begin_col();
        p.nR = nR;
        p.r0 = static_cast<int>(R.size() / 3);
        for (int ir = 0; ir < nR; ++ir)
        {
            if (ap.get_pointer(ir) != first + static_cast<size_t>(ir) * rows * cols)
            {
                return false;
            }
            const ModuleBase::Vector3<int> r = ap.get_R_index(ir);
            R.push_back(r.x);
            R.push_back(r.y);
            R.push_back(r.z);
        }
        pairs.push_back(p);
    }
    return true;
}
} // namespace hamilt
#endif
