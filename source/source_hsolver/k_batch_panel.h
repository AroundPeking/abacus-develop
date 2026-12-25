#ifndef ABACUS_K_BATCH_PANEL_H
#define ABACUS_K_BATCH_PANEL_H

#include <complex>
#include <vector>

namespace hsolver
{
struct KBatchPanel
{
    int n;
    int bands;
    int count;
    std::vector<std::complex<double>> h;
    std::vector<std::complex<double>> s;
    std::vector<std::complex<double>> vectors;
    std::vector<double> values;
    std::vector<int> status;
    const std::complex<double>* s_held = nullptr; // S of this panel kept from an earlier SCF step, used instead of s
    long s_id = 0;             // id of the kept S that s_data() holds, 0 if it is not kept

    const std::complex<double>* s_data() const
    {
        return s_held != nullptr ? s_held : s.data();
    }

    KBatchPanel(int order, int nev, int capacity) : n(order), bands(nev), count(0)
    {
        h.resize(n * n * capacity);
        s.resize(h.size());
        vectors.resize(n * bands * capacity);
        values.resize(n * capacity);
        status.resize(capacity);
    }
};

}
#endif
