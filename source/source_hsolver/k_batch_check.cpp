#include "k_batch_check.h"
#include "source_base/module_external/blas_connector.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace hsolver
{
KBatchError check_k_eigenpairs(int n, int bands, const std::complex<double>* h,
                               const std::complex<double>* s, const std::complex<double>* c,
                               const double* eigenvalues)
{
    using Z = std::complex<double>;
    const Z one(1, 0);
    const Z zero(0, 0);
    std::vector<Z> hc(n * bands);
    std::vector<Z> sc(n * bands);
    std::vector<Z> gram(bands * bands);
    zhemm_("L", "U", &n, &bands, &one, h, &n, c, &n, &zero, hc.data(), &n);
    zhemm_("L", "U", &n, &bands, &one, s, &n, c, &n, &zero, sc.data(), &n);
    zgemm_("C", "N", &bands, &bands, &n, &one, c, &n, sc.data(), &n, &zero, gram.data(), &bands);
    KBatchError result;
    for (int j = 0; j < bands; ++j)
    {
        double norm_h = 0;
        double norm_es = 0;
        double diff = 0;
        for (int i = 0; i < n; ++i)
        {
            const int index = j * n + i;
            const Z rhs = eigenvalues[j] * sc[index];
            norm_h += std::norm(hc[index]);
            norm_es += std::norm(rhs);
            diff += std::norm(hc[index] - rhs);
        }
        const double scale = std::sqrt(norm_h) + std::sqrt(norm_es);
        const double err = std::sqrt(diff) / std::max(1.e-14, scale);
        if (!std::isfinite(err) || !std::isfinite(scale))
        {
            result.relative = std::numeric_limits<double>::infinity();
            return result;
        }
        result.relative = std::max(result.relative, err);
        gram[j * bands + j] -= one;
        for (int i = 0; i < bands; ++i)
        {
            const double dev = std::abs(gram[j * bands + i]);
            if (!std::isfinite(dev))
            {
                result.orthogonality = std::numeric_limits<double>::infinity();
                return result;
            }
            result.orthogonality = std::max(result.orthogonality, dev);
        }
    }
    return result;
}
}
