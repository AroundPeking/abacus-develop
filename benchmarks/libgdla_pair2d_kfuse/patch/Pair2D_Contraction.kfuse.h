// Adapted from the LibRI loop3-2d-contractions branch for LibGDLA.
// See licenses/LibRI-NOTICE.md and licenses/LibRI-LGPL-3.0.txt.
#pragma once

#include "Pair2D_Grid.h"
#include <RI/global/Blas_Interface.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <omp.h>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gdla::contractions::detail {
namespace Pair2D {

using Grid = Pair2D_Grid;
using Map = Grid::Map;
using Atoms = Grid::Atoms;
using Scope = Grid::Scope;
using Tile = Tensor<double>;
using Sizes = std::map<int, std::size_t>;

// GDLA_STAGE_TIMING: per-stage wall time, GEMM call count and FLOP count for the
// contraction passes. Zero cost when the variable is unset.
inline bool stage_timing() {
    static const bool on = std::getenv("GDLA_STAGE_TIMING") != nullptr;
    return on;
}
inline constexpr int stage_max_threads = 512;
inline unsigned long long gemm_calls_by_thread[stage_max_threads] = {};
inline double gemm_flops_by_thread[stage_max_threads] = {};

// One slot per OpenMP thread id, written only by that thread and never reset, so
// the running sum stays monotonic even when team membership changes.
inline void count_gemm(double flops) {
    const int slot = omp_get_thread_num() < stage_max_threads ? omp_get_thread_num() : 0;
    ++gemm_calls_by_thread[slot];
    gemm_flops_by_thread[slot] += flops;
}

inline std::pair<unsigned long long, double> take_gemm_counters() {
    unsigned long long calls = 0;
    double flops = 0.0;
    for (int i = 0; i < stage_max_threads; ++i) {
        calls += gemm_calls_by_thread[i];
        flops += gemm_flops_by_thread[i];
    }
    return {calls, flops};
}

struct Meter {
    bool on;
    double mark = 0.0;
    unsigned long long calls = 0;
    double flops = 0.0;
    int rank = 0;
    int index = 0;
    const char* tag = "?";
    explicit Meter(int rank_) : on(stage_timing()), rank(rank_) {
        if (!on) return;
        if (const char* t = std::getenv("GDLA_STAGE_TAG")) tag = t;
        static int calls_total = 0;
        index = ++calls_total;
        const auto counters = take_gemm_counters();
        calls = counters.first; flops = counters.second;
        mark = MPI_Wtime();
        if (rank == 0) {
            std::printf("stage-timing tag=%s call=%d threads=%d\n", tag, index, omp_get_max_threads());
            std::fflush(stdout);
        }
    }
    void lap(const char* label) {
        if (!on) return;
        const double now = MPI_Wtime();
        const auto counters = take_gemm_counters();
        if (rank == 0) {
            std::printf("stage[%s#%d] %-9s dt=%8.3f s  gemm_calls=%9llu  tflop=%7.3f\n",
                        tag, index, label, now - mark, counters.first - calls,
                        (counters.second - flops) / 1e12);
            std::fflush(stdout);
        }
        mark = now; calls = counters.first; flops = counters.second;
    }
};

inline const Tile* tensor(const Map& source, int first, int second) {
    auto entry = source.find({first, second});
    return entry == source.end() || entry->second.empty() ? nullptr : &entry->second;
}

// All pointers are contiguous, row-major arrays. BLAS_Interface handles Fortran storage.
inline void gemm(bool trans_a, bool trans_b, int m, int n, int k,
                 const double* a, const double* b, double* c, double beta = 0.0) {
    if (stage_timing()) count_gemm(2.0 * m * n * k);
    RI::Blas_Interface::gemm(trans_a ? 'T' : 'N', trans_b ? 'T' : 'N', m, n, k,
                         1.0, a, trans_a ? m : k, b, trans_b ? k : n, beta, c, n);
}

namespace detail {

struct Scratch {
    std::vector<double> first, second;
};

template<class Function>
void for_cells(const Grid& grid, const Function& work) {
    const Atoms& rows = grid.row_atoms();
    const Atoms& cols = grid.col_atoms();
    #pragma omp parallel
    {
        Scratch scratch;
        #pragma omp for schedule(static)
        for (std::size_t index = 0; index < rows.size() * cols.size(); ++index) {
            const auto x = index / cols.size(), y = index % cols.size();
            work(index, x, y, rows[x], cols[y], scratch);
        }
    }
}

inline std::vector<const Tile*> strip(const Map& source, const Atoms& atoms, int k, bool k_first) {
    std::vector<const Tile*> result;
    result.reserve(atoms.size());
    for (int a : atoms) result.push_back(k_first ? tensor(source, k, a) : tensor(source, a, k));
    return result;
}

inline std::vector<Tile> slots(const Grid& grid) {
    return std::vector<Tile>(grid.row_atoms().size() * grid.col_atoms().size());
}

inline Map release(const Grid& grid, std::vector<Tile>& blocks) {
    Map result;
    std::size_t index = 0;
    for (int row : grid.row_atoms()) for (int col : grid.col_atoms()) {
        if (!blocks[index].empty()) result.emplace(std::make_pair(row,col), std::move(blocks[index]));
        ++index;
    }
    blocks.clear();
    return result;
}

// Swap the first two axes of a rank-three tensor. Only a single contiguous AO row is copied at a time.
inline void swap01(const double* source, double* destination, int n0, int n1, int n2) {
    for (int a = 0; a < n0; ++a) for (int b = 0; b < n1; ++b)
        std::copy_n(source + (std::size_t(a) * n1 + b) * n2, n2, destination + (std::size_t(b) * n0 + a) * n2);
}

inline void allocate(Tile& tile, const Shape_Vector& dims) {
    if (tile.empty()) tile = Tile(dims);
}

inline void check_basis(const Grid& grid, const Sizes& ao, const Sizes& aux) {
    // All three replica tables must agree before a rank uses panel shapes from its peers.
    const auto& atoms = grid.atoms();
    const unsigned long long count = atoms.size();
    unsigned long long min_count = 0, max_count = 0;
    MPI_Allreduce(&count, &min_count, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, grid.comm());
    MPI_Allreduce(&count, &max_count, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, grid.comm());
    if (min_count != max_count || max_count > std::numeric_limits<int>::max() / 3)
        throw std::invalid_argument("Inconsistent or unsupported distributed atom count");
    std::vector<long long> dims, lower, upper;
    std::size_t largest = 0, largest_ao = 0;
    bool invalid = ao.size() != count || aux.size() != count;
    for (int atom : atoms) {
        const auto a = ao.find(atom), u = aux.find(atom);
        const std::size_t n = a == ao.end() ? 0 : a->second, m = u == aux.end() ? 0 : u->second;
        invalid = invalid || !n || !m || n > std::numeric_limits<int>::max() || m > std::numeric_limits<int>::max();
        largest_ao = std::max(largest_ao,n);
        largest = std::max({largest,n,m});
        dims.insert(dims.end(), {atom, static_cast<long long>(n), static_cast<long long>(m)});
    }
    invalid = invalid || (largest_ao && largest > std::numeric_limits<int>::max() / largest_ao);
    int bad = invalid, any_bad = 0;
    MPI_Allreduce(&bad, &any_bad, 1, MPI_INT, MPI_MAX, grid.comm());
    if (any_bad) throw std::invalid_argument("Invalid atom basis or LP64 GEMM dimension");
    lower.resize(dims.size()); upper.resize(dims.size());
    MPI_Allreduce(dims.data(),lower.data(),static_cast<int>(dims.size()),MPI_LONG_LONG_INT,MPI_MIN,grid.comm());
    MPI_Allreduce(dims.data(),upper.data(),static_cast<int>(dims.size()),MPI_LONG_LONG_INT,MPI_MAX,grid.comm());
    if (lower != upper) throw std::invalid_argument("Ranks disagree on atom IDs or sizes");
}

inline void check_field(const Grid& grid, const Map& field, const Sizes& ao, const Sizes& aux, char kind) {
    bool invalid = false;
    for (const auto& item : field) {
        const int i = item.first.first, j = item.first.second;
        if (!ao.count(i) || !ao.count(j) || !aux.count(i) || !aux.count(j)) { invalid = true; continue; }
        const auto& dims = item.second.shape;
        bool valid = grid.owner(i,j) == grid.rank() && item.second.data
            && dims.size() == (kind == 'C' ? 3u : 2u);
        if (valid && kind == 'C') valid = dims[0] == aux.at(i) && dims[1] == ao.at(i) && dims[2] == ao.at(j);
        if (valid && kind == 'G') valid = dims[0] == ao.at(i) && dims[1] == ao.at(j);
        if (valid && kind == 'W') valid = dims[0] == aux.at(i) && dims[1] == aux.at(j);
        if (!valid || dims.get_shape_all() != item.second.data->size()) invalid = true;
    }
    int bad = invalid, any_bad = 0;
    MPI_Allreduce(&bad, &any_bad, 1, MPI_INT, MPI_MAX, grid.comm());
    if (any_bad) throw std::invalid_argument("Invalid owner or dimensions for 2D tensor");
}

// Scratch that is never zero-initialized: fused pack loops overwrite every
// element, and per-column/per-row groups made the repeated memset dominate
// (256x 43 MB = 11 GB per sweep measured 1.8 s).
struct RawBuf {
    double* p = nullptr;
    std::size_t n = 0;
    RawBuf() = default;
    RawBuf(const RawBuf&) = delete;
    RawBuf& operator=(const RawBuf&) = delete;
    ~RawBuf() { std::free(p); }
    double* get(std::size_t need) {
        if (need > n) {
            std::free(p);
            p = static_cast<double*>(std::malloc(need * sizeof(double)));
            n = need;
        }
        return p;
    }
};

} // namespace detail

// X[A,B](mu,p,s) = sum_I,i C[A,I](mu,p,i) G[I,B](i,s).
inline Map make_x(const Grid& grid, const Sizes& ao, const Sizes& aux, const Map& c, const Map& g) {
    auto result = detail::slots(grid);
    for (int k : grid.atoms()) {
        const auto left = grid.panel(c, grid.row_atoms(), Atoms{k}, Scope::Row);
        const auto right = grid.panel(g, Atoms{k}, grid.col_atoms(), Scope::Column);
        const auto l = detail::strip(left, grid.row_atoms(), k, false);
        const auto r = detail::strip(right, grid.col_atoms(), k, true);
        detail::for_cells(grid, [&](std::size_t index, std::size_t x, std::size_t y, int a, int b, detail::Scratch&) {
            if (!l[x] || !r[y]) return;
            auto& block = result[index];
            detail::allocate(block, {aux.at(a), ao.at(a), ao.at(b)});
            gemm(false, false, aux.at(a)*ao.at(a), ao.at(b), ao.at(k), l[x]->ptr(), r[y]->ptr(), block.ptr(), 1);
        });
    }
    return detail::release(grid, result);
}

// Fused make_x: reassociate X[A,B] = sum_k C[A,k] G[k,B] into one GEMM per row
// atom, so each X block is written once instead of accumulated over every k.
inline bool kfuse_mklfree() {
    static const bool on = std::getenv("GDLA_KFUSE_MKLFREE") != nullptr;
    return on;
}
extern "C" void mkl_free_buffers(void);
inline void rss_probe(const char* tag) {
    static const bool on = std::getenv("GDLA_RSS") != nullptr;
    if (!on) return;
    if (std::FILE* f = std::fopen("/proc/self/status", "r")) {
        char line[256];
        while (std::fgets(line, sizeof line, f))
            if (!std::strncmp(line, "VmRSS:", 6) || !std::strncmp(line, "VmHWM:", 6) ||
                !std::strncmp(line, "AnonHugePages:", 14))
                std::printf("rss[%s] %s", tag, line);
        std::fclose(f);
    }
}
inline Map make_x_fused(const Grid& grid, const Sizes& ao, const Sizes& aux,
                        const Map& c, const Map& g) {
    const Atoms& rows = grid.row_atoms();
    const Atoms& cols = grid.col_atoms();
    int s = 0;
    bool uniform = true;
    for (int a : grid.atoms()) {
        if (!s) s = static_cast<int>(ao.at(a));
        else if (static_cast<int>(ao.at(a)) != s) uniform = false;
    }
    if (!uniform) return make_x(grid, ao, aux, c, g);
    Map result;
    if (rows.empty() || cols.empty() || !s) return result;
    const int nb = static_cast<int>(cols.size()) * s;

    // G strips over the column atoms, shared by every row atom.
    std::map<int, Map> gp;
    std::map<int, std::vector<double>> mg;
    for (int k : grid.atoms()) {
        gp.emplace(k, grid.panel(g, Atoms{k}, cols, Scope::Column));
        mg.emplace(k, std::vector<double>());
    }
    // Mg[k](i, b*s+s') holds G[k,b](i,s') with missing tiles zero-filled.
    #pragma omp parallel for schedule(static)
    for (std::size_t kk = 0; kk < grid.atoms().size(); ++kk) {
        const int k = grid.atoms()[kk];
        auto& m = mg.find(k)->second;
        m.assign(static_cast<std::size_t>(s) * nb, 0.0);
        const Map& panel = gp.find(k)->second;
        for (std::size_t y = 0; y < cols.size(); ++y)
            if (const Tile* t = tensor(panel, k, cols[y]))
                for (int i = 0; i < s; ++i)
                    std::copy_n(t->ptr() + static_cast<std::size_t>(i) * s, s,
                                m.data() + static_cast<std::size_t>(i) * nb + y * s);
    }

    auto blocks = detail::slots(grid);
    detail::RawBuf acat;
    std::vector<double> bcat, xrow;
    std::vector<int> sup, last_sup;
    double t_pack = 0.0, t_gemm = 0.0, t_dist = 0.0;
    for (std::size_t x = 0; x < rows.size(); ++x) {
        const int a = rows[x];
        const auto cp = grid.panel(c, Atoms{a}, rows, Scope::RowShared);
        sup.clear();
        for (int k : grid.atoms())
            if (tensor(cp, a, k)) sup.push_back(k);
        if (sup.empty()) continue;
        const std::size_t m = aux.at(a) * s;
        const int KK = static_cast<int>(sup.size()) * s;
        const double t0 = stage_timing() ? MPI_Wtime() : 0.0;
        // Acat[r, t*s+..]: pack the k axis of each C row side by side.
        // Every element is overwritten, so the scratch is not zeroed.
        double* ap = acat.get(m * KK);
        #pragma omp parallel for schedule(static)
        for (std::size_t t = 0; t < sup.size(); ++t) {
            const Tile* blk = tensor(cp, a, sup[t]);
            for (std::size_t r = 0; r < m; ++r)
                std::copy_n(blk->ptr() + r * s, s, ap + r * KK + t * s);
        }
        if (sup != last_sup) {
            bcat.resize(static_cast<std::size_t>(KK) * nb);
            #pragma omp parallel for schedule(static)
            for (std::size_t t = 0; t < sup.size(); ++t)
                std::memcpy(bcat.data() + t * s * nb, mg.find(sup[t])->second.data(),
                            static_cast<std::size_t>(s) * nb * sizeof(double));
            last_sup = sup;
        }
        t_pack += (stage_timing() ? MPI_Wtime() : 0.0) - t0;
        const double t1 = stage_timing() ? MPI_Wtime() : 0.0;
        xrow.resize(m * nb);
        gemm(false, false, static_cast<int>(m), nb, KK, ap, bcat.data(), xrow.data(), 0);
        t_gemm += (stage_timing() ? MPI_Wtime() : 0.0) - t1;
        const double t2 = stage_timing() ? MPI_Wtime() : 0.0;
        #pragma omp parallel for schedule(static)
        for (std::size_t y = 0; y < cols.size(); ++y)
            detail::allocate(blocks[x * cols.size() + y], {aux.at(a), ao.at(a), ao.at(cols[y])});
        // Two-level copy: stage an (RB rows x YB slices) chunk in an L2-resident tile so
        // both the DRAM reads and the block writes become multi-KB runs instead of
        // 104-byte runs with a 26 KB stride (the naive scatter measured ~1.2 GB/s).
        constexpr std::size_t RB = 32, YB = 32;
        const std::size_t rch = (m + RB - 1) / RB, ych = (cols.size() + YB - 1) / YB;
        #pragma omp parallel
        {
            std::vector<double> tile(RB * YB * s);
            #pragma omp for schedule(static)
            for (std::size_t task = 0; task < rch * ych; ++task) {
                const std::size_t rc = task / ych, yc = task % ych;
                const std::size_t r0 = rc * RB, rn = std::min(RB, m - r0);
                const std::size_t y0 = yc * YB, yn = std::min(YB, cols.size() - y0);
                const std::size_t cw = yn * static_cast<std::size_t>(s);
                for (std::size_t r = 0; r < rn; ++r)
                    std::memcpy(tile.data() + r * cw, xrow.data() + (r0 + r) * nb + y0 * s,
                                cw * sizeof(double));
                for (std::size_t y = 0; y < yn; ++y) {
                    double* dst = blocks[x * cols.size() + y0 + y].ptr() + r0 * s;
                    const double* src = tile.data() + y * s;
                    for (std::size_t r = 0; r < rn; ++r)
                        std::memcpy(dst + r * s, src + r * cw, s * sizeof(double));
                }
            }
        }
        t_dist += (stage_timing() ? MPI_Wtime() : 0.0) - t2;
    }
    if (stage_timing() && grid.rank() == 0)
        std::printf("kfuse_x: pack=%.3f gemm=%.3f dist=%.3f s\n", t_pack, t_gemm, t_dist);
    if (kfuse_mklfree()) mkl_free_buffers();
    return detail::release(grid, blocks);
}

inline bool kfuse_x() {
    static const bool on = std::getenv("GDLA_KFUSE_X") != nullptr;
    return on;
}

// Y[A,B](nu,s,p) = sum_J,j C[B,J](nu,s,j) G[A,J](p,j).
inline Map make_y(const Grid& grid, const Sizes& ao, const Sizes& aux, const Map& g, const Map& c) {
    auto result = detail::slots(grid);
    for (int k : grid.atoms()) {
        const auto left = grid.panel(g, grid.row_atoms(), Atoms{k}, Scope::Row);
        const auto right = grid.panel(c, grid.col_atoms(), Atoms{k}, Scope::ColumnShared);
        const auto l = detail::strip(left, grid.row_atoms(), k, false);
        const auto r = detail::strip(right, grid.col_atoms(), k, false);
        detail::for_cells(grid, [&](std::size_t index, std::size_t x, std::size_t y, int a, int b, detail::Scratch&) {
            if (!l[x] || !r[y]) return;
            auto& block = result[index];
            detail::allocate(block, {aux.at(b), ao.at(b), ao.at(a)});
            gemm(false, true, aux.at(b)*ao.at(b), ao.at(a), ao.at(k), r[y]->ptr(), l[x]->ptr(), block.ptr(), 1);
        });
    }
    return detail::release(grid, result);
}

// Fused make_y: one k=1625 GEMM per (A,B) against a per-row-atom transposed G
// stack, writing each Y block once instead of accumulating over every k.
inline Map make_y_fused(const Grid& grid, const Sizes& ao, const Sizes& aux,
                        const Map& g, const Map& c) {
    const Atoms& rows = grid.row_atoms();
    const Atoms& cols = grid.col_atoms();
    int s = 0;
    bool uniform = true;
    for (int a : grid.atoms()) {
        if (!s) s = static_cast<int>(ao.at(a));
        else if (static_cast<int>(ao.at(a)) != s) uniform = false;
    }
    if (!uniform) return make_y(grid, ao, aux, g, c);
    Map out;
    if (rows.empty() || cols.empty() || !s) return out;
    const std::size_t ss = static_cast<std::size_t>(s) * s;

    // Shallow panels: C[B,*] and G[A,*] strips (single-rank replay).
    std::vector<Map> cpan, gpan;
    cpan.reserve(cols.size());
    gpan.reserve(rows.size());
    for (int b : cols) cpan.push_back(grid.panel(c, Atoms{b}, grid.atoms(), Scope::ColumnShared));
    for (int a : rows) gpan.push_back(grid.panel(g, Atoms{a}, grid.atoms(), Scope::RowShared));

    // C stack per column atom over its own support list.
    std::vector<std::vector<int>> sup(cols.size());
    std::vector<std::vector<double>> cstk(cols.size());
    #pragma omp parallel for schedule(static)
    for (std::size_t y = 0; y < cols.size(); ++y) {
        const int b = cols[y];
        auto& list = sup[y];
        for (int k : grid.atoms())
            if (tensor(cpan[y], b, k)) list.push_back(k);
        if (list.empty()) continue;
        const std::size_t m = aux.at(b) * s;
        const int KK = static_cast<int>(list.size()) * s;
        cstk[y].assign(m * KK, 0.0);
        for (std::size_t t = 0; t < list.size(); ++t) {
            const Tile* blk = tensor(cpan[y], b, list[t]);
            for (std::size_t r = 0; r < m; ++r)
                std::copy_n(blk->ptr() + r * s, s, cstk[y].data() + r * KK + t * s);
        }
    }

    // G blocks per row atom, stacked over the shared k-atom order, each stored TRANSPOSED:
    // gt[x][kpos*ss + p*s + i] = G[a,k](i, p). The fused flat gemm indexes B by
    // row (k-atom, p) and column i, so bt must be the transpose of tile (a,k).
    std::map<int, std::size_t> kpos;
    for (std::size_t kk = 0; kk < grid.atoms().size(); ++kk) kpos[grid.atoms()[kk]] = kk;
    std::vector<std::vector<double>> gt(rows.size());
    #pragma omp parallel for schedule(static)
    for (std::size_t x = 0; x < rows.size(); ++x) {
        gt[x].assign(grid.atoms().size() * ss, 0.0);
        for (std::size_t kk = 0; kk < grid.atoms().size(); ++kk)
            if (const Tile* t = tensor(gpan[x], rows[x], grid.atoms()[kk]))
                for (int i = 0; i < s; ++i)
                    for (int p = 0; p < s; ++p)
                        gt[x][kk * ss + p * s + i] = t->ptr()[i * s + p];
    }

    // Column atoms grouped by support list share the G stack of a row atom.
    std::map<std::vector<int>, std::vector<std::size_t>> groups;
    for (std::size_t y = 0; y < cols.size(); ++y) groups[sup[y]].push_back(y);

    auto blocks = detail::slots(grid);
    std::vector<double> bt, yrow;
    double t_pack = 0.0, t_gemm = 0.0, t_dist = 0.0;
    for (std::size_t x = 0; x < rows.size(); ++x) {
        for (const auto& grp : groups) {
            const auto& list = grp.first;
            if (list.empty()) continue;
            const int KK = static_cast<int>(list.size()) * s;
            const double t0 = stage_timing() ? MPI_Wtime() : 0.0;
            bt.assign(static_cast<std::size_t>(KK) * s, 0.0);
            #pragma omp parallel for schedule(static)
            for (std::size_t t = 0; t < list.size(); ++t)
                std::memcpy(bt.data() + t * ss, gt[x].data() + kpos.find(list[t])->second * ss,
                            ss * sizeof(double));
            t_pack += (stage_timing() ? MPI_Wtime() : 0.0) - t0;
            for (std::size_t yy : grp.second) {
                const int b = cols[yy];
                const std::size_t m = aux.at(b) * s;
                const double t1 = stage_timing() ? MPI_Wtime() : 0.0;
                yrow.resize(m * s);
                gemm(false, false, static_cast<int>(m), s, KK, cstk[yy].data(), bt.data(), yrow.data(), 0);
                t_gemm += (stage_timing() ? MPI_Wtime() : 0.0) - t1;
                const double t2 = stage_timing() ? MPI_Wtime() : 0.0;
                auto& block = blocks[x * cols.size() + yy];
                detail::allocate(block, {aux.at(b), ao.at(b), ao.at(rows[x])});
                std::memcpy(block.ptr(), yrow.data(), m * s * sizeof(double));
                t_dist += (stage_timing() ? MPI_Wtime() : 0.0) - t2;
            }
        }
    }
    if (stage_timing() && grid.rank() == 0)
        std::printf("kfuse_y: pack=%.3f gemm=%.3f dist=%.3f s\n", t_pack, t_gemm, t_dist);
    return detail::release(grid, blocks);
}

inline bool kfuse_y() {
    static const int mode = std::getenv("GDLA_KFUSE_Y")
        ? std::atoi(std::getenv("GDLA_KFUSE_Y")) : 0;
    return mode != 0;
}
inline int kfuse_y_mode() {
    static const int mode = std::getenv("GDLA_KFUSE_Y")
        ? std::atoi(std::getenv("GDLA_KFUSE_Y")) : 0;
    return mode;
}

// V2 loop order: b-outer / x-inner. The column-atom C stack stays L3-resident while
// every row atom's transposed-G stack is applied, and each Y block is written once.
inline Map make_y_fused_v2(const Grid& grid, const Sizes& ao, const Sizes& aux,
                           const Map& g, const Map& c) {
    const Atoms& rows = grid.row_atoms();
    const Atoms& cols = grid.col_atoms();
    int s = 0;
    bool uniform = true;
    for (int a : grid.atoms()) {
        if (!s) s = static_cast<int>(ao.at(a));
        else if (static_cast<int>(ao.at(a)) != s) uniform = false;
    }
    if (!uniform) return make_y(grid, ao, aux, g, c);
    Map out;
    if (rows.empty() || cols.empty() || !s) return out;
    const std::size_t ss = static_cast<std::size_t>(s) * s;

    std::map<int, std::size_t> kpos;
    for (std::size_t kk = 0; kk < grid.atoms().size(); ++kk) kpos[grid.atoms()[kk]] = kk;
    std::vector<std::vector<double>> gt(rows.size());
    std::vector<Map> gpan;
    gpan.reserve(rows.size());
    for (int a : rows) gpan.push_back(grid.panel(g, Atoms{a}, grid.atoms(), Scope::RowShared));
    #pragma omp parallel for schedule(static)
    for (std::size_t x = 0; x < rows.size(); ++x) {
        gt[x].assign(grid.atoms().size() * ss, 0.0);
        for (std::size_t kk = 0; kk < grid.atoms().size(); ++kk)
            if (const Tile* t = tensor(gpan[x], rows[x], grid.atoms()[kk]))
                for (int i = 0; i < s; ++i)
                    for (int p = 0; p < s; ++p)
                        gt[x][kk * ss + p * s + i] = t->ptr()[i * s + p];
    }

    std::vector<Map> cpan;
    cpan.reserve(cols.size());
    for (int b : cols) cpan.push_back(grid.panel(c, Atoms{b}, grid.atoms(), Scope::ColumnShared));

    std::vector<std::vector<int>> sup(cols.size());
    for (std::size_t y = 0; y < cols.size(); ++y)
        for (int k : grid.atoms())
            if (tensor(cpan[y], cols[y], k)) sup[y].push_back(k);
    std::map<std::vector<int>, std::vector<std::size_t>> groups;
    for (std::size_t y = 0; y < cols.size(); ++y)
        if (!sup[y].empty()) groups[sup[y]].push_back(y);

    auto blocks = detail::slots(grid);
    std::vector<double> cstk, btg;
    double t_pack = 0.0, t_gemm = 0.0;
    for (const auto& grp : groups) {
        const auto& list = grp.first;
        const int KK = static_cast<int>(list.size()) * s;
        const double t0 = stage_timing() ? MPI_Wtime() : 0.0;
        btg.assign(rows.size() * static_cast<std::size_t>(KK) * s, 0.0);
        #pragma omp parallel for schedule(static)
        for (std::size_t x = 0; x < rows.size(); ++x)
            for (std::size_t t = 0; t < list.size(); ++t)
                std::memcpy(btg.data() + (x * list.size() + t) * ss,
                            gt[x].data() + kpos.find(list[t])->second * ss, ss * sizeof(double));
        t_pack += (stage_timing() ? MPI_Wtime() : 0.0) - t0;
        for (std::size_t yy : grp.second) {
            const int b = cols[yy];
            const std::size_t m = aux.at(b) * s;
            const double t1 = stage_timing() ? MPI_Wtime() : 0.0;
            cstk.assign(m * KK, 0.0);
            for (std::size_t t = 0; t < list.size(); ++t) {
                const Tile* blk = tensor(cpan[yy], b, list[t]);
                for (std::size_t r = 0; r < m; ++r)
                    std::copy_n(blk->ptr() + r * s, s, cstk.data() + r * KK + t * s);
            }
            for (std::size_t x = 0; x < rows.size(); ++x) {
                auto& block = blocks[x * cols.size() + yy];
                detail::allocate(block, {aux.at(b), ao.at(b), ao.at(rows[x])});
                gemm(false, false, static_cast<int>(m), s, KK, cstk.data(),
                     btg.data() + x * static_cast<std::size_t>(KK) * s, block.ptr(), 0);
            }
            t_gemm += (stage_timing() ? MPI_Wtime() : 0.0) - t1;
        }
    }
    if (stage_timing() && grid.rank() == 0)
        std::printf("kfuse_y2: pack=%.3f gemm=%.3f s\n", t_pack, t_gemm);
    return detail::release(grid, blocks);
}

// Wide-n mirror of make_x_fused: stack the row-atom axis into the B columns so
// each column atom costs one (m x KK) * (KK x nr*s) gemm instead of nr skinny
// n=s calls. B[(t,p),(x,j)] = G(a_x,k_t)(j,p); block (x,b) receives rows r=(mu,i_b)
// and columns j of C, i.e. the stored layout [aux_b, ao_b, ao_x] directly.
inline Map make_y_fused_v3(const Grid& grid, const Sizes& ao, const Sizes& aux,
                           const Map& g, const Map& c) {
    const Atoms& rows = grid.row_atoms();
    const Atoms& cols = grid.col_atoms();
    int s = 0;
    bool uniform = true;
    for (int a : grid.atoms()) {
        if (!s) s = static_cast<int>(ao.at(a));
        else if (static_cast<int>(ao.at(a)) != s) uniform = false;
    }
    if (!uniform) return make_y(grid, ao, aux, g, c);
    Map result;
    if (rows.empty() || cols.empty() || !s) return result;
    const std::size_t ss = static_cast<std::size_t>(s) * s;
    const std::size_t nr = rows.size(), nc = cols.size();

    std::map<int, std::size_t> kpos;
    for (std::size_t kk = 0; kk < grid.atoms().size(); ++kk) kpos[grid.atoms()[kk]] = kk;
    std::vector<std::vector<double>> gt(nr);
    std::vector<Map> gpan;
    gpan.reserve(nr);
    for (int a : rows) gpan.push_back(grid.panel(g, Atoms{a}, grid.atoms(), Scope::RowShared));
    #pragma omp parallel for schedule(static)
    for (std::size_t x = 0; x < nr; ++x) {
        gt[x].assign(grid.atoms().size() * ss, 0.0);
        for (std::size_t kk = 0; kk < grid.atoms().size(); ++kk)
            if (const Tile* t = tensor(gpan[x], rows[x], grid.atoms()[kk]))
                for (int j = 0; j < s; ++j)
                    for (int p = 0; p < s; ++p)
                        gt[x][kk * ss + p * s + j] = t->ptr()[j * s + p];
    }

    std::vector<Map> cpan;
    cpan.reserve(nc);
    for (int b : cols) cpan.push_back(grid.panel(c, Atoms{b}, grid.atoms(), Scope::ColumnShared));

    std::vector<std::vector<int>> sup(nc);
    for (std::size_t y = 0; y < nc; ++y)
        for (int k : grid.atoms())
            if (tensor(cpan[y], cols[y], k)) sup[y].push_back(k);
    std::map<std::vector<int>, std::vector<std::size_t>> groups;
    for (std::size_t y = 0; y < nc; ++y)
        if (!sup[y].empty()) groups[sup[y]].push_back(y);

    auto blocks = detail::slots(grid);
    detail::RawBuf ball, cstk, yrow;
    double t_pack = 0.0, t_gemm = 0.0, t_dist = 0.0, t_assign = 0.0;
    const std::size_t nbc = nr * static_cast<std::size_t>(s);
    std::size_t dbg_groups = 0, dbg_cols = 0;
    for (const auto& grp : groups) {
        ++dbg_groups; dbg_cols += grp.second.size();
        const auto& list = grp.first;
        const int KK = static_cast<int>(list.size()) * s;
        const double t0 = stage_timing() ? MPI_Wtime() : 0.0;
        // Global k position of each support entry: gt[x] is indexed by the
        // global atom order, the support list only by its own rank.
        std::vector<std::size_t> kidx(list.size());
        for (std::size_t t = 0; t < list.size(); ++t) kidx[t] = kpos.find(list[t])->second;
        const double tassign0 = stage_timing() ? MPI_Wtime() : 0.0;
        double* b = ball.get(static_cast<std::size_t>(KK) * nbc);
        const double tassign = (stage_timing() ? MPI_Wtime() : 0.0) - tassign0;
        t_assign += tassign;
        // Cache-blocked (t,p)-row x x-column transpose. Source rows live in
        // gt[x] at 169-double k-blocks; every element of the buffer is
        // overwritten, so no zero-initialization is needed.
        constexpr std::size_t KB = 32, XB = 32;
        const std::size_t kch = (static_cast<std::size_t>(KK) + KB - 1) / KB;
        const std::size_t xch = (nr + XB - 1) / XB;
        #pragma omp parallel
        {
            std::vector<double> tile(KB * XB * s);
            #pragma omp for schedule(static)
            for (std::size_t task = 0; task < kch * xch; ++task) {
                const std::size_t kc = task / xch, xc = task % xch;
                const std::size_t k0 = kc * KB, kn = std::min(KB, static_cast<std::size_t>(KK) - k0);
                const std::size_t x0 = xc * XB, xn = std::min(XB, nr - x0);
                for (std::size_t xi = 0; xi < xn; ++xi)
                    for (std::size_t kk2 = 0; kk2 < kn; ++kk2) {
                        const std::size_t r = k0 + kk2;
                        const std::size_t t = r / s, p = r % s;
                        std::memcpy(tile.data() + (xi * kn + kk2) * s,
                                    gt[x0 + xi].data() + kidx[t] * ss + p * s,
                                    s * sizeof(double));
                    }
                for (std::size_t kk2 = 0; kk2 < kn; ++kk2) {
                    double* dst = b + (k0 + kk2) * nbc + x0 * s;
                    const double* src = tile.data() + kk2 * s;
                    for (std::size_t xi = 0; xi < xn; ++xi)
                        std::memcpy(dst + xi * s, src + xi * kn * s, s * sizeof(double));
                }
            }
        }
        t_pack += (stage_timing() ? MPI_Wtime() : 0.0) - t0;
        for (std::size_t yy : grp.second) {
            const int bcol = cols[yy];
            const std::size_t m = aux.at(bcol) * s;
            const double t1 = stage_timing() ? MPI_Wtime() : 0.0;
            double* a = cstk.get(m * KK);
            for (std::size_t t = 0; t < list.size(); ++t) {
                const Tile* blk = tensor(cpan[yy], bcol, list[t]);
                for (std::size_t r = 0; r < m; ++r)
                    std::copy_n(blk->ptr() + r * s, s, a + r * KK + t * s);
            }
            double* y = yrow.get(m * nbc);
            gemm(false, false, static_cast<int>(m), static_cast<int>(nbc), KK,
                 a, b, y, 0);
            t_gemm += (stage_timing() ? MPI_Wtime() : 0.0) - t1;
            const double t2 = stage_timing() ? MPI_Wtime() : 0.0;
            #pragma omp parallel for schedule(static)
            for (std::size_t x = 0; x < nr; ++x)
                detail::allocate(blocks[x * nc + yy],
                                 {aux.at(bcol), ao.at(bcol), ao.at(rows[x])});
            constexpr std::size_t RB = 32, SB = 32;
            const std::size_t rch = (m + RB - 1) / RB, sch = (nr + SB - 1) / SB;
            #pragma omp parallel
            {
                std::vector<double> tile(RB * SB * s);
                #pragma omp for schedule(static)
                for (std::size_t task = 0; task < rch * sch; ++task) {
                    const std::size_t rc = task / sch, sc = task % sch;
                    const std::size_t r0 = rc * RB, rn = std::min(RB, m - r0);
                    const std::size_t x0 = sc * SB, xn = std::min(SB, nr - x0);
                    const std::size_t cw = xn * static_cast<std::size_t>(s);
                    for (std::size_t r = 0; r < rn; ++r)
                        std::memcpy(tile.data() + r * cw,
                                    y + (r0 + r) * nbc + x0 * s,
                                    cw * sizeof(double));
                    for (std::size_t x = 0; x < xn; ++x) {
                        double* dst = blocks[(x0 + x) * nc + yy].ptr() + r0 * s;
                        const double* src = tile.data() + x * s;
                        for (std::size_t r = 0; r < rn; ++r)
                            std::memcpy(dst + r * s, src + r * cw, s * sizeof(double));
                    }
                }
            }
            t_dist += (stage_timing() ? MPI_Wtime() : 0.0) - t2;
        }
    }
    if (stage_timing() && grid.rank() == 0)
        std::printf("kfuse_y3: pack=%.3f gemm=%.3f dist=%.3f s (groups=%zu cols=%zu assign=%.3f)\n",
                    t_pack, t_gemm, t_dist, dbg_groups, dbg_cols, t_assign);
    return detail::release(grid, blocks);
}

// The W-weighted contractions preserve the auxiliary center of each AO.
// Both the atom-pair and dense block-cyclic drivers reuse these local stages.
inline std::vector<const Tile*> local_weights(const Grid& grid, const Map& w) {
    std::vector<const Tile*> local_w;
    for (int a : grid.row_atoms()) for (int b : grid.col_atoms()) local_w.push_back(tensor(w,a,b));
    return local_w;
}

inline Map weight_x_metered(const Grid& grid, const Sizes& ao, const Sizes& aux,
                    const Map& c, const Map& w, const Map& g,
                    const std::vector<const Tile*>& local_w,
                    Map xmap, std::vector<Tile>& result, Meter* meter) {
    // a0b0_a2b2: W[A,B] remains at its owner while X[A,J] and C[B,J] pass through.
    for (int j : grid.atoms()) {
        const auto left = grid.panel(xmap, grid.row_atoms(), Atoms{j}, Scope::Row);
        const auto right = grid.panel(c, grid.col_atoms(), Atoms{j}, Scope::ColumnShared);
        const auto l = detail::strip(left, grid.row_atoms(), j, false);
        const auto r = detail::strip(right, grid.col_atoms(), j, false);
        // Repack the shared right-C panel once per J, not once per (A,B,J).
        std::vector<Tile> packed(r.size());
        #pragma omp parallel for schedule(static)
        for (std::size_t y = 0; y < r.size(); ++y) {
            if (!r[y]) continue;
            const int b = grid.col_atoms()[y];
            packed[y] = Tile({ao.at(b),aux.at(b),ao.at(j)});
            detail::swap01(r[y]->ptr(), packed[y].ptr(), aux.at(b), ao.at(b), ao.at(j));
        }
        detail::for_cells(grid, [&](std::size_t index, std::size_t ix, std::size_t iy, int a, int b, detail::Scratch& scratch) {
            const auto* weight = local_w[index];
            if (!weight || !l[ix] || !r[iy]) return;
            const int u = aux.at(a), v = aux.at(b), p = ao.at(a), s = ao.at(b), q = ao.at(j);
            const std::size_t elements = std::size_t(v) * p * q;
            scratch.first.resize(elements);
            scratch.second.resize(elements);
            gemm(true, false, v, p*q, u, weight->ptr(), l[ix]->ptr(), scratch.first.data());
            detail::swap01(scratch.first.data(), scratch.second.data(), v, p, q);
            detail::allocate(result[index], {ao.at(a),ao.at(b)});
            gemm(false,true,p,s,v*q,scratch.second.data(),packed[iy].ptr(),result[index].ptr(),1);
        });
    }
    if (meter) meter->lap("wa2b2");

    // a0b0_a2b1: replace X[A,B] by H[A,B](p,nu,s) = W[A,B]^T X[A,B].
    auto h = detail::slots(grid);
    {
        std::size_t n = 0;
        for (int a : grid.row_atoms()) for (int b : grid.col_atoms()) {
            auto it = xmap.find({a,b});
            if (it != xmap.end()) h[n] = std::move(it->second);
            ++n;
        }
        xmap.clear();
    }
    detail::for_cells(grid, [&](std::size_t index,std::size_t,std::size_t,int a,int b,detail::Scratch& scratch) {
        auto& block = h[index];
        if (block.empty() || !local_w[index]) { block = Tile(); return; }
        const int u = aux.at(a), v = aux.at(b), p = ao.at(a), s = ao.at(b);
        scratch.first.resize(std::size_t(v) * p * s);
        gemm(true,false,v,p*s,u,local_w[index]->ptr(),block.ptr(),scratch.first.data());
        block = Tile({ao.at(a),aux.at(b),ao.at(b)});
        detail::swap01(scratch.first.data(),block.ptr(),v,p,s);
    });
    if (meter) meter->lap("wa2b1");

    // a0b0_a1b1: add sum_A C[A,I]*W[A,B]*G[A,B] into H[I,B] with the same (i,nu,s) axes.
    for (int a : grid.atoms()) {
        const auto cp = grid.panel(c, Atoms{a}, grid.row_atoms(), Scope::RowShared);
        const auto wp = grid.panel(w, Atoms{a}, grid.col_atoms(), Scope::Column);
        const auto gp = grid.panel(g, Atoms{a}, grid.col_atoms(), Scope::Column);
        const auto cs = detail::strip(cp,grid.row_atoms(),a,true);
        const auto ws = detail::strip(wp,grid.col_atoms(),a,true);
        const auto gs = detail::strip(gp,grid.col_atoms(),a,true);
        detail::for_cells(grid, [&](std::size_t index,std::size_t ix,std::size_t iy,int i,int b,detail::Scratch& scratch) {
            if (!cs[ix] || !ws[iy] || !gs[iy]) return;
            const int p = ao.at(a), n = ao.at(i), v = aux.at(b), s = ao.at(b);
            // scratch[p,i,nu] = C[mu,p,i]^T W[mu,nu].
            scratch.first.resize(std::size_t(p) * n * v);
            gemm(true,false,p*n,v,aux.at(a), cs[ix]->ptr(), ws[iy]->ptr(), scratch.first.data());
            detail::allocate(h[index], {ao.at(i),aux.at(b),ao.at(b)});
            gemm(true,false,n*v,s,p,scratch.first.data(),gs[iy]->ptr(), h[index].ptr(),1);
        });
    }
    if (meter) meter->lap("wa1b1");
    return detail::release(grid, h);
}

inline Map weight_x(const Grid& grid, const Sizes& ao, const Sizes& aux,
                    const Map& c, const Map& w, const Map& g,
                    const std::vector<const Tile*>& local_w,
                    Map xmap, std::vector<Tile>& result) {
    return weight_x_metered(grid, ao, aux, c, w, g, local_w, std::move(xmap), result, nullptr);
}

inline void weight_y(const Grid& grid, const Sizes& ao, const Sizes& aux,
                     const std::vector<const Tile*>& local_w, Map& tmap) {
    detail::for_cells(grid, [&](std::size_t index,std::size_t,std::size_t,int a,int b,detail::Scratch& scratch) {
        auto it = tmap.find({a,b});
        if (it == tmap.end()) return;
        auto& block = it->second;
        if (!local_w[index]) { block = Tile(); return; }
        const int u = aux.at(a), v = aux.at(b), p = ao.at(a), s = ao.at(b);
        scratch.first.resize(std::size_t(u) * s * p);
        gemm(false,false,u,s*p,v,local_w[index]->ptr(),block.ptr(),scratch.first.data());
        block = Tile({aux.at(a),ao.at(a),ao.at(b)});
        for (int mu = 0; mu < u; ++mu) for (int first = 0; first < p; ++first)
            for (int second = 0; second < s; ++second)
                block.ptr()[(std::size_t(mu) * p + first) * s + second] = scratch.first[(std::size_t(mu) * s + second) * p + first];
    });
    for (auto it = tmap.begin(); it != tmap.end();) {
        if (it->second.empty()) it = tmap.erase(it); else ++it;
    }
}

inline void contract(const Grid& grid, const Sizes& ao, const Sizes& aux,
                     const Map& c, const Map& w, const Map& g, Map& sigma) {
    detail::check_basis(grid, ao, aux);
    detail::check_field(grid, c, ao, aux, 'C');
    detail::check_field(grid, w, ao, aux, 'W');
    detail::check_field(grid, g, ao, aux, 'G');
    auto result = detail::slots(grid);
    Meter meter(grid.rank());
    const auto local_w = local_weights(grid, w);
    meter.lap("local_w");
    rss_probe("before_make_x");
    {
        auto xmap = kfuse_x() ? make_x_fused(grid, ao, aux, c, g)
                              : make_x(grid, ao, aux, c, g);
        meter.lap("make_x");
        rss_probe("after_make_x");
        auto hmap = weight_x_metered(grid, ao, aux, c, w, g, local_w, std::move(xmap), result, &meter);
        // a0b0_a1b1 + a0b0_a2b1: their last contraction with C[B,J] is identical.
        for (int b : grid.atoms()) {
            const auto left = grid.panel(hmap,grid.row_atoms(),Atoms{b},Scope::Row);
            const auto right = grid.panel(c,Atoms{b},grid.col_atoms(),Scope::Column);
            const auto l = detail::strip(left,grid.row_atoms(),b,false);
            const auto r = detail::strip(right,grid.col_atoms(),b,true);
            detail::for_cells(grid, [&](std::size_t index,std::size_t ix,std::size_t iy,int i,int j,detail::Scratch&) {
                if (!l[ix] || !r[iy]) return;
                detail::allocate(result[index], {ao.at(i),ao.at(j)});
                gemm(false,false,ao.at(i),ao.at(j),aux.at(b)*ao.at(b),l[ix]->ptr(),r[iy]->ptr(),result[index].ptr(),1);
            });
        }
    }
    meter.lap("fin1");

    // a0b0_a1b2: Y[A,B](nu,s,p) -> T[A,B](mu,p,s), then sum_A C[A,I]^T T[A,B].
    auto tmap = !kfuse_y() ? make_y(grid, ao, aux, g, c)
              : (kfuse_y_mode() == 3 ? make_y_fused_v3(grid, ao, aux, g, c)
              : (kfuse_y_mode() == 2 ? make_y_fused_v2(grid, ao, aux, g, c)
                                     : make_y_fused(grid, ao, aux, g, c)));
    meter.lap("make_y");
    rss_probe("after_make_y");
    weight_y(grid, ao, aux, local_w, tmap);
    meter.lap("weight_y");
    for (int a : grid.atoms()) {
        const auto left = grid.panel(c,Atoms{a},grid.row_atoms(),Scope::RowShared);
        const auto right = grid.panel(tmap,Atoms{a},grid.col_atoms(),Scope::Column);
        const auto l = detail::strip(left,grid.row_atoms(),a,true);
        const auto r = detail::strip(right,grid.col_atoms(),a,true);
        detail::for_cells(grid, [&](std::size_t index,std::size_t ix,std::size_t iy,int i,int b,detail::Scratch&) {
            if (!l[ix] || !r[iy]) return;
            detail::allocate(result[index], {ao.at(i),ao.at(b)});
            gemm(true,false,ao.at(i),ao.at(b),aux.at(a)*ao.at(a),l[ix]->ptr(),r[iy]->ptr(),result[index].ptr(),1);
        });
    }
    meter.lap("fin2");
    sigma = detail::release(grid, result);
    meter.lap("total");
}

} // namespace Pair2D
} // namespace gdla::contractions::detail
