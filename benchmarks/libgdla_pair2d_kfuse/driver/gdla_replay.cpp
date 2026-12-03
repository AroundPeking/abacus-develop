// Replay a dumped ABACUS/LibRI EXX cal_Hs trace through LibGDLA and compare.
//
//   gdla_replay <trace_dir> [--channel=full|short|long] [--layout=atom|block]
//               [--block=64] [--gpu] [--repeat=N] [--no-check] [--thr=auto|c,v,dm]
//
// --thr components may be '-' to keep the value recorded in trace_meta.json,
// e.g. --thr=-,50,- scans the Vs threshold only.
// --aux_trunc=N keeps only the first N auxiliary functions per atom (multipole
// truncation of the rotated ABFS, ordered L=0,1,2,...), to probe how many
// moments the long-range sector really needs at a given energy accuracy.
//
// The trace directory must contain trace_meta.json, trace_Cs__<channel>.cereal,
// trace_Vs__<channel>.cereal and trace_Ds__spin0.cereal, plus
// trace_Hs__<channel>__spin0.cereal unless --no-check. The maps were written
// by ABACUS exx_trace_io.h before any threshold screening, so the thresholds
// recorded in trace_meta.json (or --thr) are re-applied here in the setters.
#include <gdla/contractions.hpp>

#include <RI/global/Tensor.h>

#include <cereal/archives/binary.hpp>
#include <cereal/types/array.hpp>
#include <cereal/types/map.hpp>
#include <cereal/types/memory.hpp>
#include <cereal/types/string.hpp>
#include <cereal/types/utility.hpp>
#include <cereal/types/valarray.hpp>
#include <cereal/types/vector.hpp>

#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using Cell = std::array<int, 3>;
using PairKey = std::pair<int, Cell>;
using Native = std::map<int, std::map<PairKey, RI::Tensor<double>>>;
using Folded = std::map<std::pair<int, int>, RI::Tensor<double>>;

static_assert(std::is_same<Native, gdla::contractions::Native>::value,
              "ABACUS trace map type differs from gdla::contractions::Native");

double seconds(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

std::string slurp(const std::string& fn) {
    std::ifstream ifs(fn);
    if (!ifs) throw std::runtime_error("cannot open " + fn);
    std::ostringstream os;
    os << ifs.rdbuf();
    return os.str();
}

std::vector<double> numbers_in(const std::string& s, std::size_t begin) {
    std::vector<double> out;
    const char* p = s.c_str() + begin;
    int depth = 0;
    for (;;) {
        if (*p == '[') { ++depth; ++p; }
        else if (*p == ']') { if (--depth == 0) break; ++p; }
        else if (*p == ',' || std::isspace(static_cast<unsigned char>(*p))) ++p;
        else {
            char* end = nullptr;
            const double v = std::strtod(p, &end);
            if (end == p) throw std::runtime_error("malformed JSON array");
            out.push_back(v);
            p = end;
        }
    }
    return out;
}

std::size_t key_pos(const std::string& s, const std::string& key, std::size_t from) {
    const auto p = s.find("\"" + key + "\"", from);
    if (p == std::string::npos) throw std::runtime_error("missing JSON key " + key);
    return p;
}

double number_after(const std::string& s, const std::string& key, std::size_t from) {
    auto p = key_pos(s, key, from);
    p = s.find(':', p);
    return std::strtod(s.c_str() + p + 1, nullptr);
}

struct Meta {
    int nat = 0;
    bool split = false;
    std::array<std::array<double, 3>, 3> latvec{};
    std::array<int, 3> period{1, 1, 1};
    std::vector<std::array<double, 3>> pos;
    double c = 0.0, v_short = 0.0, v_long = 0.0, dm = 0.0;
};

Meta parse_meta(const std::string& dir) {
    const std::string s = slurp(dir + "/trace_meta.json");
    Meta m;
    m.nat = static_cast<int>(number_after(s, "nat", 0));
    m.split = s.find("\"split_channels\" : true") != std::string::npos;
    const std::size_t th = key_pos(s, "thresholds", 0);
    m.c = number_after(s, "c", th);
    m.v_short = number_after(s, "v_short", th);
    m.v_long = number_after(s, "v_long", th);
    m.dm = number_after(s, "dm", th);
    {
        const std::vector<double> v = numbers_in(s, s.find('[', key_pos(s, "latvec", 0)));
        if (v.size() != 9) throw std::runtime_error("latvec must have 9 numbers");
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) m.latvec[i][j] = v[3 * i + j];
    }
    {
        const std::vector<double> v = numbers_in(s, s.find('[', key_pos(s, "period", 0)));
        if (v.size() != 3) throw std::runtime_error("period must have 3 numbers");
        for (int i = 0; i < 3; ++i) m.period[i] = static_cast<int>(v[i]);
    }
    {
        const std::vector<double> v = numbers_in(s, s.find('[', key_pos(s, "atoms_pos", 0)));
        for (std::size_t k = 0; k + 2 < v.size(); k += 3) m.pos.push_back({v[k], v[k + 1], v[k + 2]});
    }
    return m;
}

Native load_native(const std::string& fn) {
    std::ifstream ifs(fn, std::ios::binary);
    if (!ifs) throw std::runtime_error("cannot open " + fn);
    Native m;
    cereal::BinaryInputArchive ar(ifs);
    ar(m);
    return m;
}

struct MapStats {
    long long blocks = 0;
    double mbytes = 0.0;
};

MapStats stats(const Native& m) {
    MapStats s;
    for (const auto& row : m)
        for (const auto& el : row.second) {
            if (el.second.empty()) continue;
            ++s.blocks;
            s.mbytes += static_cast<double>(el.second.shape.get_shape_all()) * sizeof(double) / 1e6;
        }
    return s;
}

void note_size(std::map<int, std::size_t>& m, int id, std::size_t n) {
    const auto it = m.find(id);
    if (it == m.end()) m.emplace(id, n);
    else if (it->second != n)
        throw std::runtime_error("inconsistent basis size for atom " + std::to_string(id));
}

void sizes_from_cs(const Native& cs, std::map<int, std::size_t>& ao, std::map<int, std::size_t>& aux) {
    for (const auto& row : cs)
        for (const auto& el : row.second) {
            const auto& t = el.second;
            if (t.empty()) continue;
            if (t.shape.size() != 3) throw std::runtime_error("Cs block is not rank 3");
            note_size(aux, row.first, t.shape[0]);
            note_size(ao, row.first, t.shape[1]);
            note_size(ao, el.first.first, t.shape[2]);
        }
}

Folded fold(const Native& m) {
    Folded r;
    for (const auto& row : m)
        for (const auto& el : row.second) {
            const auto& t = el.second;
            if (t.empty()) continue;
            const auto key = std::make_pair(row.first, el.first.first);
            const auto it = r.find(key);
            if (it == r.end()) { r.emplace(key, t.copy()); continue; }
            auto& cur = it->second;
            if (cur.shape.size() != t.shape.size() ||
                !std::equal(cur.shape.begin(), cur.shape.end(), t.shape.begin()))
                throw std::runtime_error("shape mismatch while folding cells");
            for (std::size_t q = 0; q < cur.shape.get_shape_all(); ++q) cur.ptr()[q] += t.ptr()[q];
        }
    return r;
}

struct Diff {
    double max_abs = 0.0, max_ref = 0.0;
    long long cmp = 0, missing = 0, extra = 0;
};

Diff compare_folded(const Folded& ref, const Folded& out, double sign, MPI_Comm comm) {
    Diff d;
    for (const auto& [key, rt] : ref) {
        for (std::size_t q = 0; q < rt.shape.get_shape_all(); ++q)
            d.max_ref = std::max(d.max_ref, std::abs(rt.ptr()[q]));
        const auto it = out.find(key);
        if (it == out.end()) {
            ++d.missing;
            for (std::size_t q = 0; q < rt.shape.get_shape_all(); ++q)
                d.max_abs = std::max(d.max_abs, std::abs(rt.ptr()[q]));
            continue;
        }
        const auto& gt = it->second;
        if (gt.shape.size() != rt.shape.size() ||
            !std::equal(gt.shape.begin(), gt.shape.end(), rt.shape.begin()))
            throw std::runtime_error("reference and replay block shapes differ");
        ++d.cmp;
        for (std::size_t q = 0; q < rt.shape.get_shape_all(); ++q)
            d.max_abs = std::max(d.max_abs, std::abs(rt.ptr()[q] - sign * gt.ptr()[q]));
    }
    for (const auto& [key, gt] : out) {
        if (ref.count(key)) continue;
        ++d.extra;
        for (std::size_t q = 0; q < gt.shape.get_shape_all(); ++q)
            d.max_abs = std::max(d.max_abs, std::abs(gt.ptr()[q]));
    }
    double x[2] = {d.max_abs, d.max_ref};
    MPI_Allreduce(MPI_IN_PLACE, x, 2, MPI_DOUBLE, MPI_MAX, comm);
    d.max_abs = x[0];
    d.max_ref = x[1];
    long long c[3] = {d.cmp, d.missing, d.extra};
    MPI_Allreduce(MPI_IN_PLACE, c, 3, MPI_LONG_LONG, MPI_SUM, comm);
    d.cmp = c[0];
    d.missing = c[1];
    d.extra = c[2];
    return d;
}

double energy_pairs(const Native& a, const Native& b) {
    double e = 0.0;
    for (const auto& row : a) {
        const auto brow = b.find(row.first);
        if (brow == b.end()) continue;
        for (const auto& el : row.second) {
            const auto bit = brow->second.find(el.first);
            if (bit == brow->second.end()) continue;
            const auto& t = el.second;
            const auto& u = bit->second;
            if (t.empty() || u.empty() || t.shape.get_shape_all() != u.shape.get_shape_all()) continue;
            for (std::size_t q = 0; q < t.shape.get_shape_all(); ++q) e += t.ptr()[q] * u.ptr()[q];
        }
    }
    return e;
}

double energy_folded(const Folded& a, const Folded& b) {
    double e = 0.0;
    for (const auto& [key, t] : a) {
        const auto it = b.find(key);
        if (it == b.end()) continue;
        const auto& u = it->second;
        if (t.shape.get_shape_all() != u.shape.get_shape_all()) continue;
        for (std::size_t q = 0; q < t.shape.get_shape_all(); ++q) e += t.ptr()[q] * u.ptr()[q];
    }
    return e;
}

// Zero auxiliary components >= keep. Cs blocks are (aux_i, ao_i, ao_j); Vs
// blocks are (aux_i, aux_j). Components are ordered by multipole (L, m), so
// keep=1 is the s-only (monopole) truncation, keep=4 adds p, keep=9 adds d.
void truncate_aux(Native& m, std::size_t keep, bool vs_like) {
    for (auto& row : m)
        for (auto& el : row.second) {
            auto& t = el.second;
            if (t.empty()) continue;
            const std::size_t n1 = t.shape[0];
            if (n1 <= keep) {
                if (!vs_like || t.shape[1] <= keep) continue;
            }
            if (t.shape.size() == 2) {
                const std::size_t n2 = t.shape[1];
                for (std::size_t i = 0; i < n1; ++i)
                    for (std::size_t j = 0; j < n2; ++j)
                        if (i >= keep || (vs_like && j >= keep))
                            t.ptr()[i * n2 + j] = 0.0;
            } else if (t.shape.size() == 3) {
                const std::size_t n2 = t.shape[1], n3 = t.shape[2];
                for (std::size_t i = keep; i < n1; ++i)
                    for (std::size_t j = 0; j < n2; ++j)
                        for (std::size_t k = 0; k < n3; ++k)
                            t.ptr()[(i * n2 + j) * n3 + k] = 0.0;
            }
        }
}

double block_distance(const std::pair<int, std::pair<int, Cell>>& key,
                      const std::vector<std::array<double, 3>>& pos,
                      const std::array<std::array<double, 3>, 3>& latvec) {
    const int i = key.first;
    const int j = key.second.first;
    const Cell& R = key.second.second;
    double d2 = 0.0;
    for (int c = 0; c < 3; ++c) {
        double x = pos[j][c] - pos[i][c];
        for (int r = 0; r < 3; ++r) x += static_cast<double>(R[r]) * latvec[r][c];
        d2 += x * x;
    }
    return std::sqrt(d2);
}

// Far-field multipole compression probe: for atom pairs farther than cut,
// keep only the first keep auxiliary components (Cs axis 0; Vs both axes).
void truncate_far(Native& m, double cut, std::size_t keep, bool vs_like,
                  const std::vector<std::array<double, 3>>& pos,
                  const std::array<std::array<double, 3>, 3>& latvec, long long& touched) {
    for (auto& row : m)
        for (auto& el : row.second) {
            auto& t = el.second;
            if (t.empty()) continue;
            if (t.shape[0] <= keep && (!vs_like || t.shape[1] <= keep)) continue;
            if (block_distance({row.first, el.first}, pos, latvec) <= cut) continue;
            ++touched;
            const std::size_t n1 = t.shape[0];
            if (t.shape.size() == 2) {
                const std::size_t n2 = t.shape[1];
                for (std::size_t i = 0; i < n1; ++i)
                    for (std::size_t j = 0; j < n2; ++j)
                        if (i >= keep || (vs_like && j >= keep))
                            t.ptr()[i * n2 + j] = 0.0;
            } else if (t.shape.size() == 3) {
                const std::size_t n2 = t.shape[1], n3 = t.shape[2];
                for (std::size_t i = keep; i < n1; ++i)
                    for (std::size_t j = 0; j < n2; ++j)
                        for (std::size_t k = 0; k < n3; ++k)
                            t.ptr()[(i * n2 + j) * n3 + k] = 0.0;
            }
        }
}

// Mirror of ABACUS prune_map_by_cell_support (exx_lri.hpp:887+): keep a Vs
// block (A,(B,R)) only if cell R is a C cell support of atom A. LibRI applies
// this to the split long-range Vs after the trace dump point, so the replay
// must prune the same way to measure the same work.
void prune_cells(Native& vs, const Native& cs) {
    std::map<int, std::set<std::array<int, 3>>> cells;
    for (const auto& row : cs)
        for (const auto& el : row.second) cells[row.first].insert(el.first.second);
    for (auto it = vs.begin(); it != vs.end();) {
        const auto c = cells.find(it->first);
        if (c == cells.end()) { it = vs.erase(it); continue; }
        auto& row = it->second;
        for (auto jt = row.begin(); jt != row.end();)
            jt = c->second.count(jt->first.second) ? std::next(jt) : row.erase(jt);
        it = row.empty() ? vs.erase(it) : std::next(it);
    }
}

} // namespace

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    try {
        if (argc < 2) throw std::runtime_error("usage: gdla_replay <trace_dir> [options]");
        const std::string dir = argv[1];
        std::string channel = "full", layout = "atom", thr_spec = "auto";
        int block = 64, repeat = 1, aux_trunc = 0, far_keep = 4;
        double far_cut = 0.0;
        bool gpu = false, check = true;
        for (int a = 2; a < argc; ++a) {
            const std::string s = argv[a];
            if (s == "--gpu") gpu = true;
            else if (s == "--no-check") check = false;
            else if (s.rfind("--channel=", 0) == 0) channel = s.substr(10);
            else if (s.rfind("--layout=", 0) == 0) layout = s.substr(9);
            else if (s.rfind("--block=", 0) == 0) block = std::atoi(s.c_str() + 8);
            else if (s.rfind("--repeat=", 0) == 0) repeat = std::max(1, std::atoi(s.c_str() + 9));
            else if (s.rfind("--thr=", 0) == 0) thr_spec = s.substr(6);
            else if (s.rfind("--aux_trunc=", 0) == 0) aux_trunc = std::atoi(s.c_str() + 12);
            else if (s.rfind("--far_cut=", 0) == 0) far_cut = std::strtod(s.c_str() + 10, nullptr);
            else if (s.rfind("--far_keep=", 0) == 0) far_keep = std::atoi(s.c_str() + 11);
            else throw std::runtime_error("unknown option " + s);
        }

        const Meta meta = parse_meta(dir);
        // ABACUS inserts the split long-range Cs with flag_filter=false (exx_lri.hpp:
        // Cs_long after prefix extraction), so no C screening applies to that channel.
        double thr_c = (channel == "long" ? 0.0 : meta.c),
               thr_v = (channel == "long" ? meta.v_long : meta.v_short), thr_dm = meta.dm;
        if (thr_spec != "auto") {
            std::vector<std::string> parts;
            std::stringstream ss(thr_spec);
            std::string tok;
            while (std::getline(ss, tok, ',')) parts.push_back(tok);
            if (parts.size() != 3)
                throw std::runtime_error("--thr needs three comma-separated values (numbers or '-')");
            double* dst[3] = {&thr_c, &thr_v, &thr_dm};
            for (int i = 0; i < 3; ++i) {
                if (parts[i] == "-") continue;
                char* end = nullptr;
                const double val = std::strtod(parts[i].c_str(), &end);
                if (end == parts[i].c_str() || *end != '\0')
                    throw std::runtime_error("--thr component is not a number: " + parts[i]);
                *dst[i] = val;
            }
        }

        if (rank == 0) {
            std::printf("trace=%s channel=%s mpi_ranks=%d omp_threads=%d layout=%s block=%d gpu=%d\n",
                        dir.c_str(), channel.c_str(), size, omp_get_max_threads(),
                        layout.c_str(), block, gpu ? 1 : 0);
            std::printf("meta: nat=%d split=%d period=%d,%d,%d thresholds c=%.3e v=%.3e dm=%.3e (spec=%s)\n",
                        meta.nat, meta.split ? 1 : 0, meta.period[0], meta.period[1], meta.period[2],
                        thr_c, thr_v, thr_dm, thr_spec.c_str());
        }

        Native cs = load_native(dir + "/trace_Cs__" + channel + ".cereal");
        Native vs = load_native(dir + "/trace_Vs__" + channel + ".cereal");
        Native ds = load_native(dir + "/trace_Ds__spin0.cereal");
        if (channel == "long") {
            const long long before = stats(vs).blocks;
            prune_cells(vs, cs);
            if (rank == 0)
                std::printf("prune: Vs long blocks %lld -> %lld (LibRI cell-support prune)\n",
                            before, stats(vs).blocks);
        }
        if (aux_trunc > 0) {
            truncate_aux(cs, static_cast<std::size_t>(aux_trunc), false);
            truncate_aux(vs, static_cast<std::size_t>(aux_trunc), true);
            if (rank == 0) std::printf("aux_trunc: kept %d aux functions per atom\n", aux_trunc);
        }
        if (far_cut > 0.0) {
            long long tc = 0, tv = 0;
            truncate_far(cs, far_cut, static_cast<std::size_t>(far_keep), false, meta.pos, meta.latvec, tc);
            truncate_far(vs, far_cut, static_cast<std::size_t>(far_keep), true, meta.pos, meta.latvec, tv);
            if (rank == 0)
                std::printf("far_trunc: cut=%.2f A keep=%d -> Cs %lld blocks, Vs %lld blocks touched\n",
                            far_cut, far_keep, tc, tv);
        }
        Native hs;
        if (check) hs = load_native(dir + "/trace_Hs__" + channel + "__spin0.cereal");

        if (rank == 0) {
            const MapStats sc = stats(cs), sv = stats(vs), sd = stats(ds);
            std::printf("loaded: Cs blocks=%lld %.1f MB | Vs blocks=%lld %.1f MB | Ds blocks=%lld %.1f MB\n",
                        sc.blocks, sc.mbytes, sv.blocks, sv.mbytes, sd.blocks, sd.mbytes);
            if (check) {
                const MapStats sh = stats(hs);
                std::printf("        Hs(ref) blocks=%lld %.1f MB\n", sh.blocks, sh.mbytes);
            }
        }

        std::map<int, std::size_t> ao, aux;
        sizes_from_cs(cs, ao, aux);
        std::map<int, std::array<double, 3>> positions;
        for (const auto& [id, n] : ao) {
            std::array<double, 3> p{0.0, 0.0, 0.0};
            if (id >= 0 && static_cast<std::size_t>(id) < meta.pos.size()) p = meta.pos[id];
            positions.emplace(id, p);
        }
        if (aux.size() != ao.size())
            throw std::runtime_error("Cs does not pair every AO atom with an aux basis");
        if (rank == 0) {
            std::size_t ao_min = SIZE_MAX, ao_max = 0, aux_min = SIZE_MAX, aux_max = 0;
            for (const auto& [id, n] : ao) { ao_min = std::min(ao_min, n); ao_max = std::max(ao_max, n); }
            for (const auto& [id, n] : aux) { aux_min = std::min(aux_min, n); aux_max = std::max(aux_max, n); }
            std::printf("basis: atoms=%zu ao=[%zu,%zu] aux=[%zu,%zu]\n",
                        ao.size(), ao_min, ao_max, aux_min, aux_max);
        }

        gdla::contractions::GW gw;
        if (gpu) gw.use_gpu(true);
        if (layout == "block") gw.use_dense_blocks(ao, aux, block);
        else gw.use_atom_pairs(ao, aux);
        gw.set_parallel(MPI_COMM_WORLD, positions, meta.latvec,
                        Cell{meta.period[0], meta.period[1], meta.period[2]});
        gw.set_symmetry(false, {});

        const auto t_set0 = std::chrono::steady_clock::now();
        gw.set_Cs(cs, thr_c);
        gw.set_Ws(vs, thr_v);
        gw.set_Gs(ds, thr_dm);
        const auto t_set1 = std::chrono::steady_clock::now();

        std::vector<double> times;
        gdla::contractions::Native const* out = nullptr;
        for (int r = 0; r < repeat; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            out = &gdla::contractions::raw_exchange(gw, {"", "", ""});
            const auto t1 = std::chrono::steady_clock::now();
            times.push_back(seconds(t0, t1));
        }

        double t_cal_min = times[0], t_cal_sum = 0.0;
        for (const double t : times) { t_cal_min = std::min(t_cal_min, t); t_cal_sum += t; }
        if (rank == 0) {
            std::printf("timing: setters(fold+screen)=%.3f s | cal_Sigmas: first=%.3f s min=%.3f s mean=%.3f s (repeat=%d)\n",
                        seconds(t_set0, t_set1), times[0], t_cal_min, t_cal_sum / times.size(), repeat);
            std::fflush(stdout);
        }

        if (check) {
            const Folded ref = fold(hs);
            const Folded got = fold(*out);
            const Diff plus = compare_folded(ref, got, +1.0, MPI_COMM_WORLD);
            const Diff minus = compare_folded(ref, got, -1.0, MPI_COMM_WORLD);
            const Folded dsf = fold(ds);
            const double e_ref = energy_pairs(hs, ds);
            const double e_ref_folded = energy_folded(ref, dsf);
            const double e_got = energy_folded(got, dsf);
            if (rank == 0) {
                std::printf("compare vs trace_Hs__%s: ref blocks=%lld out blocks=%lld\n",
                            channel.c_str(), static_cast<long long>(ref.size()),
                            static_cast<long long>(got.size()));
                std::printf("  sign=+1: max|dH|=%.3e  rel=%.2e  cmp=%lld missing=%lld extra=%lld\n",
                            plus.max_abs, plus.max_abs / std::max(plus.max_ref, 1e-300),
                            plus.cmp, plus.missing, plus.extra);
                std::printf("  sign=-1: max|dH|=%.3e  rel=%.2e  cmp=%lld missing=%lld extra=%lld\n",
                            minus.max_abs, minus.max_abs / std::max(minus.max_ref, 1e-300),
                            minus.cmp, minus.missing, minus.extra);
                std::printf("  max|Hs_ref|=%0.3e\n", plus.max_ref);
                std::printf("energy: Hs_ref.Ds=%.10f  folded(Hs_ref).folded(Ds)=%.10f  folded(gdla).folded(Ds)=%+.10f (raw sign)\n",
                            e_ref, e_ref_folded, e_got);
                std::fflush(stdout);
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rank %d: %s\n", rank, e.what());
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    MPI_Finalize();
    return 0;
}
