#include "rpa_overlap_writer.h"
#include "module_librpa_io/librpa_binary.h"

#include "rpa_overlap_solver.h"
#include "source_base/timer.h"
#ifdef __MPI
#include "source_base/module_external/scalapack_connector.h"
#endif
#include <iostream>
#include <limits>
#include <cstdint>
#include <iomanip>

namespace ModuleRI
{
namespace
{
struct SinvSRecord
{
    std::int32_t iq = 0;
    std::int32_t nrow_total = 0;
    std::int32_t ncol_total = 0;
    std::int32_t begin_row = 0;
    std::int32_t end_row = 0;
    std::int32_t begin_col = 0;
    std::int32_t end_col = 0;
    double q_weight = 0.0;
    std::int64_t offset = 0;
    std::vector<std::complex<double>> payload;
};

void write_directory(std::ofstream& ofs, const std::string& out_name, std::vector<SinvSRecord>& records)
{
    const std::int64_t record_bytes = 7 * static_cast<std::int64_t>(sizeof(std::int32_t))
        + static_cast<std::int64_t>(sizeof(double)) + static_cast<std::int64_t>(sizeof(std::int64_t));
    std::int64_t offset = 2 * static_cast<std::int64_t>(sizeof(std::int32_t))
        + static_cast<std::int64_t>(records.size()) * record_bytes;
    for (auto& record: records)
    {
        record.offset = offset;
        const std::int64_t rows = record.end_row - record.begin_row + 1;
        const std::int64_t cols = record.end_col - record.begin_col + 1;
        offset += rows * cols * static_cast<std::int64_t>(sizeof(std::complex<double>));
    }

    const std::int32_t marker = -30241621;
    const std::int32_t nrecords = static_cast<std::int32_t>(records.size());
    RpaLriDetail::write_scalar(ofs, marker, out_name);
    RpaLriDetail::write_scalar(ofs, nrecords, out_name);
    for (const auto& record: records)
    {
        RpaLriDetail::write_scalar(ofs, record.iq, out_name);
        RpaLriDetail::write_scalar(ofs, record.nrow_total, out_name);
        RpaLriDetail::write_scalar(ofs, record.ncol_total, out_name);
        RpaLriDetail::write_scalar(ofs, record.begin_row, out_name);
        RpaLriDetail::write_scalar(ofs, record.end_row, out_name);
        RpaLriDetail::write_scalar(ofs, record.begin_col, out_name);
        RpaLriDetail::write_scalar(ofs, record.end_col, out_name);
        RpaLriDetail::write_scalar(ofs, record.q_weight, out_name);
        RpaLriDetail::write_scalar(ofs, record.offset, out_name);
    }
}

void write_v1(std::ofstream& ofs, const std::string& out_name, std::vector<SinvSRecord>& records)
{
    write_directory(ofs, out_name, records);
    for (const auto& record: records)
    {
        RpaLriDetail::checked_write(ofs, record.payload.data(),
                                    record.payload.size() * sizeof(std::complex<double>),
                                    out_name);
    }
}

void write_legacy(std::ofstream& ofs, const SinvSRecord& record)
{
    ofs << record.nrow_total << "   " << record.ncol_total << "   " << record.begin_row << "   "
        << record.end_row << "  " << record.begin_col << "   " << record.end_col << '\n';
    ofs << record.iq << "  " << record.q_weight << '\n';
    for (const auto& value : record.payload)
    {
        ofs << std::showpoint << std::scientific << std::setprecision(15)
            << value.real() << " " << value.imag() << '\n';
    }
}

std::vector<int> offsets(const std::vector<std::size_t>& sizes)
{
    std::vector<int> result(1, 0);
    for (const auto size : sizes)
    {
        if (!size || size > static_cast<std::size_t>(std::numeric_limits<int>::max() - result.back()))
        {
            throw std::overflow_error("Invalid auxiliary basis dimension");
        }
        result.push_back(result.back() + size);
    }
    return result;
}
} // namespace

template <typename T>
void write_overlap_projection(const ReciprocalOverlaps& inverse,
                              const ReciprocalOverlaps& cross,
                              const RealSpaceOverlaps<T>& owned,
                              const OverlapOutput& output,
                              const std::string& prefix,
                              OverlapFormat format,
                              bool preprojected)
{
    const bool v1 = format == OverlapFormat::V1;
    const int shard = v1 ? output.rank : output.rank + 1;
    const std::string out_name = prefix + std::to_string(shard) + ".txt";
    const auto mode = v1 ? std::ios::out | std::ios::binary : std::ios::out;
    std::ofstream ofs;
    const int nq = output.point_count();
    if (!v1)
    {
        ofs.open(out_name, mode);
        ofs << nq << '\n';
    }

    const auto small = offsets(output.small_sizes);
    const auto full = offsets(output.full_sizes);
    std::vector<SinvSRecord> records;
    for (const auto& row : owned)
    {
        const int i = row.first;
        const int rows = output.small_sizes.at(i);
        std::vector<int> columns;
        std::size_t max_cols = 0;
        for (const auto& block : row.second)
        {
            const int j = block.first.first;
            if (columns.empty() || columns.back() != j)
            {
                columns.push_back(j);
                max_cols = std::max(max_cols, output.full_sizes.at(j));
            }
        }
        const std::size_t count = nq * columns.size();
        // Record order is (I, original q index, J). Sum K in atom order.
        const auto project = [&](std::size_t task, SinvSRecord& record)
        {
            const int ik = task / columns.size();
            const int j = columns[task % columns.size()];
            const auto& point = output.points.at(ik);
            const OverlapQ q = {point.x, point.y, point.z};
            const int cols = output.full_sizes[j];
            record.iq = ik + 1;
            record.nrow_total = small.back();
            record.ncol_total = full.back();
            record.begin_row = small[i] + 1;
            record.end_row = small[i + 1];
            record.begin_col = full[j] + 1;
            record.end_col = full[j + 1];
            record.q_weight = output.weights.at(ik) / 2.0 * output.nspin;
            const std::size_t size = static_cast<std::size_t>(rows) * cols;
            record.payload.resize(size);
            if (preprojected)
            {
                const auto& projected_block = cross.at(i).at({j, q});
                if (projected_block.shape[0] != rows || projected_block.shape[1] != cols)
                {
                    throw std::runtime_error("Inconsistent preprojected shrink_sinvS block shape.");
                }
                const auto* data = projected_block.ptr();
                for (std::size_t p = 0; p < size; ++p)
                {
                    record.payload[p] = data[p];
                }
            }
            else
            {
                for (std::size_t k = 0; k < output.small_sizes.size(); ++k)
                {
                    const auto product = inverse.at(i).at({k, q}) * cross.at(k).at({j, q});
                    if (product.shape[0] != rows || product.shape[1] != cols)
                    {
                        throw std::runtime_error("Inconsistent shrink_sinvS block shape.");
                    }
                    const auto* data = product.ptr();
                    for (std::size_t p = 0; p < size; ++p)
                    {
                        record.payload[p] += data[p];
                    }
                }
            }
        };

        if (v1)
        {
            const std::size_t start = records.size();
            records.resize(start + count);
            const std::size_t scratch = rows * max_cols * sizeof(std::complex<double>);
            run_overlap_tasks(count, scratch, [&](std::size_t task) { project(task, records[start + task]); });
        }
        else
        {
            // Legacy output remains serial and retains one payload at a time.
            for (std::size_t task = 0; task < count; ++task)
            {
                SinvSRecord record;
                project(task, record);
                write_legacy(ofs, record);
            }
        }
    }
    if (v1)
    {
        ofs.open(out_name, mode);
        write_v1(ofs, out_name, records);
    }
    ofs.close();
    if (!ofs.good())
    {
        throw std::runtime_error("Failed to write " + out_name);
    }
}

template void write_overlap_projection(const ReciprocalOverlaps&,
                                       const ReciprocalOverlaps&,
                                       const RealSpaceOverlaps<double>&,
                                       const OverlapOutput&,
                                       const std::string&,
                                       OverlapFormat,
                                       bool);
template void write_overlap_projection(const ReciprocalOverlaps&,
                                       const ReciprocalOverlaps&,
                                       const RealSpaceOverlaps<std::complex<double>>&,
                                       const OverlapOutput&,
                                       const std::string&,
                                       OverlapFormat,
                                       bool);
#ifdef __MPI
namespace
{
// Each rank owns a rectangle of whole atoms. The solver uses the same
// process grid but cyclic basis-function blocks, including partial tails.
struct AtomRange
{
    int first;
    int end;
    AtomRange(int atoms, int coord, int parts)
    {
        first = static_cast<long long>(atoms) * coord / parts;
        end = static_cast<long long>(atoms) * (coord + 1) / parts;
    }
};

struct GammaTiles
{
    const BlacsGrid2D& grid;
    const std::vector<int>& rows;
    const std::vector<int>& cols;
    AtomRange ri;
    AtomRange cj;
    int ld;
    int width;
    int desc[9];
    std::size_t local_size;

    GammaTiles(const BlacsGrid2D& g, const std::vector<int>& small, const std::vector<int>& other, int atoms)
        : grid(g), rows(small), cols(other), ri(atoms, g.myprow, g.nprow), cj(atoms, g.mypcol, g.npcol)
    {
        ld = rows[ri.end] - rows[ri.first];
        width = cols[cj.end] - cols[cj.first];
        const int zero = 0;
        const int n = cols.back();
        const int local_cols = numroc_(&n, &g.nb, &g.mypcol, &zero, &g.npcol);
        local_size = static_cast<std::size_t>(g.lld) * std::max(1, local_cols);
        int info = 0;
        descinit_(desc, &g.n, &n, &g.nb, &g.nb, &zero, &zero, &g.ictxt, &g.lld, &info);
        if (info != 0) throw std::runtime_error("Invalid distributed overlap descriptor");
    }

    std::size_t index(int i, int j) const
    {
        return rows[i] - rows[ri.first] + static_cast<std::size_t>(cols[j] - cols[cj.first]) * ld;
    }

    // Positions of the shared indices in the atom rectangle and in the cyclic part of one owner.
    struct Shared
    {
        std::vector<int> atom;
        std::vector<int> cyclic;

        Shared(int begin, int first, int end, int nb, int coord, int parts)
        {
            for (int g = first; g < end; ++g)
            {
                if (g / nb % parts == coord)
                {
                    atom.push_back(g - begin);
                    cyclic.push_back(g / nb / parts * nb + g % nb);
                }
            }
        }
    };

    // All ranks exchange the same columns of their atom rectangles at once.
    void redistribute(std::vector<double>& atoms, std::vector<double>& cyclic, bool to_cyclic) const
    {
        const int nat = rows.size() - 1;
        const int panel = 1024;
        std::vector<Shared> held_rows; // of the own rectangle, for each process row
        std::vector<Shared> cyclic_rows; // of the own cyclic part, from the rectangle of each process row
        for (int r = 0; r < grid.nprow; ++r)
        {
            const AtomRange ir(nat, r, grid.nprow);
            held_rows.emplace_back(rows[ri.first], rows[ri.first], rows[ri.end], grid.nb, r, grid.nprow);
            cyclic_rows.emplace_back(rows[ir.first], rows[ir.first], rows[ir.end], grid.nb, grid.myprow, grid.nprow);
        }
        int widest = 0;
        for (int c = 0; c < grid.npcol; ++c)
        {
            const AtomRange jc(nat, c, grid.npcol);
            widest = std::max(widest, cols[jc.end] - cols[jc.first]);
        }
        const auto copy = [](const std::vector<int>& is, const std::vector<int>& js, double* matrix, int lead,
                             double* packed, bool pack) {
#pragma omp parallel for schedule(static)
            for (std::size_t j = 0; j < js.size(); ++j)
            {
                double* column = matrix + static_cast<std::size_t>(js[j]) * lead;
                double* line = packed + j * is.size();
                for (std::size_t i = 0; i < is.size(); ++i)
                {
                    if (pack)
                    {
                        line[i] = column[is[i]];
                    }
                    else
                    {
                        column[is[i]] = line[i];
                    }
                }
            }
        };
        std::vector<double> held_data;
        std::vector<double> cyclic_data;
        for (int shift = 0; shift < widest; shift += panel)
        {
            std::vector<Shared> held_cols;
            std::vector<Shared> cyclic_cols;
            for (int c = 0; c < grid.npcol; ++c)
            {
                const AtomRange jc(nat, c, grid.npcol);
                const auto shared = [&](const AtomRange& range, int coord) {
                    const int begin = cols[range.first];
                    const int end = cols[range.end];
                    return Shared(begin, std::min(end, begin + shift), std::min(end, begin + shift + panel), grid.nb,
                                  coord, grid.npcol);
                };
                held_cols.push_back(shared(cj, c));
                cyclic_cols.push_back(shared(jc, grid.mypcol));
            }
            std::vector<int> held_counts, held_starts(1, 0), cyclic_counts, cyclic_starts(1, 0);
            for (int rank = 0; rank < grid.nproc; ++rank)
            {
                const int r = rank / grid.npcol;
                const int c = rank % grid.npcol;
                held_counts.push_back(held_rows[r].atom.size() * held_cols[c].atom.size());
                cyclic_counts.push_back(cyclic_rows[r].atom.size() * cyclic_cols[c].atom.size());
                held_starts.push_back(held_starts.back() + held_counts.back());
                cyclic_starts.push_back(cyclic_starts.back() + cyclic_counts.back());
            }
            held_data.resize(held_starts.back());
            cyclic_data.resize(cyclic_starts.back());
            const auto copy_held = [&](bool pack) {
                for (int rank = 0; rank < grid.nproc; ++rank)
                {
                    copy(held_rows[rank / grid.npcol].atom, held_cols[rank % grid.npcol].atom, atoms.data(), ld,
                         held_data.data() + held_starts[rank], pack);
                }
            };
            const auto copy_cyclic = [&](bool pack) {
                for (int rank = 0; rank < grid.nproc; ++rank)
                {
                    copy(cyclic_rows[rank / grid.npcol].cyclic, cyclic_cols[rank % grid.npcol].cyclic, cyclic.data(),
                         grid.lld, cyclic_data.data() + cyclic_starts[rank], pack);
                }
            };
            if (to_cyclic)
            {
                copy_held(true);
                MPI_Alltoallv(held_data.data(), held_counts.data(), held_starts.data(), MPI_DOUBLE,
                              cyclic_data.data(), cyclic_counts.data(), cyclic_starts.data(), MPI_DOUBLE, grid.comm);
                copy_cyclic(false);
            }
            else
            {
                copy_cyclic(true);
                MPI_Alltoallv(cyclic_data.data(), cyclic_counts.data(), cyclic_starts.data(), MPI_DOUBLE,
                              held_data.data(), held_counts.data(), held_starts.data(), MPI_DOUBLE, grid.comm);
                copy_held(false);
            }
        }
    }

    void assemble(const GammaPair& fill, bool cross, std::vector<double>& cyclic) const
    {
        std::vector<double> atoms;
        run_local_overlap_step(grid.nproc, [&]()
        {
            const std::size_t size = static_cast<std::size_t>(ld) * width;
            atoms.resize(std::max<std::size_t>(1, size));
            cyclic.resize(local_size);
            const int columns = cj.end - cj.first;
            const std::size_t count = static_cast<std::size_t>(ri.end - ri.first) * columns;
            run_overlap_tasks(count, 0, [&](std::size_t task)
            {
                const int i = ri.first + task / columns;
                const int j = cj.first + task % columns;
                double* dst = atoms.data() + index(i, j);
                fill(i, j, cross, dst, ld);
            });
        });
        redistribute(atoms, cyclic, true);
    }

    void write(const std::string& path, double weight, const std::vector<double>& atoms) const
    {
        std::ofstream out(path, std::ios::binary);
        const std::size_t count = static_cast<std::size_t>(ri.end - ri.first) * (cj.end - cj.first);
        if (count > std::numeric_limits<std::int32_t>::max()) throw std::overflow_error("Too many v1 records");
        std::vector<SinvSRecord> records;
        records.reserve(count);
        for (int i = ri.first; i < ri.end; ++i)
        {
            for (int j = cj.first; j < cj.end; ++j)
            {
                records.emplace_back();
                SinvSRecord& rec = records.back();
                rec.iq = 1;
                rec.q_weight = weight;
                rec.nrow_total = rows.back();
                rec.ncol_total = cols.back();
                rec.begin_row = rows[i] + 1;
                rec.end_row = rows[i+1];
                rec.begin_col = cols[j] + 1;
                rec.end_col = cols[j+1];
            }
        }
        write_directory(out, path, records);
        // Only the current atom pair needs complex storage for the v1 ABI.
        std::vector<std::complex<double>> block;
        for (int i = ri.first; i < ri.end; ++i)
        {
            const int m = rows[i+1] - rows[i];
            for (int j = cj.first; j < cj.end; ++j)
            {
                const int n = cols[j+1] - cols[j];
                const double* src = atoms.data() + index(i, j);
                block.resize(static_cast<std::size_t>(m) * n);
                for (int v = 0; v < n; ++v)
                {
                    for (int u = 0; u < m; ++u)
                    {
                        block[static_cast<std::size_t>(u)*n + v] = src[static_cast<std::size_t>(v)*ld + u];
                    }
                }
                const std::size_t bytes = block.size() * sizeof(block[0]);
                RpaLriDetail::checked_write(out, block.data(), bytes, path);
            }
        }
        out.close();
        if (!out.good()) throw std::runtime_error("Failed to write " + path);
    }
};
} // namespace

bool write_distributed_gamma(const OverlapOutput& output, const std::string& prefix, double cutoff,
                             MPI_Comm comm, int nproc, const GammaPair& fill)
{
    if (output.point_count() != 1 || output.points.at(0).norm2() != 0.) return false;
#ifdef __RPA_ELPA_GPU
    const char* gpu = std::getenv("ABACUS_RPA_GAMMA_GPU");
    if (gpu && std::string(gpu) == "1") return false;
#endif
    const char* setting = std::getenv("ABACUS_RPA_OVERLAP_BACKEND");
    const OverlapSolverBackend request = parse_overlap_backend(setting);
    const std::vector<int> small = offsets(output.small_sizes);
    const std::vector<int> full = offsets(output.full_sizes);
    const int nat = output.small_sizes.size();
    const int n = small.back();
    const int m = full.back();
    if (nat == 0 || full.size() != small.size()) throw std::invalid_argument("Invalid Gamma overlap sizes");
    int device = 0;
    const OverlapSolverBackend backend = select_overlap_solver(request, comm, n, device);
    if (backend == OverlapSolverBackend::Lapack) return false;

    const BlacsGrid2D grid(n, comm);
    const GammaTiles ss(grid, small, small, nat);
    const GammaTiles sf(grid, small, full, nat);
    const int one = 1;
    const double alpha = 1.;
    std::vector<double> inverse;
    {
        std::vector<double> metric;
        ModuleBase::timer::start("OverlapGamma", "assemble");
        ss.assemble(fill, false, metric);
        ModuleBase::timer::end("OverlapGamma", "assemble");
        ModuleBase::timer::start("OverlapGamma", "symmetry_check");
        std::vector<double> delta;
        run_local_overlap_step(nproc, [&]() { delta = metric; });
        const double minus_one = -1.;
        pdtran_(&n, &n, &alpha, metric.data(), &one, &one, ss.desc, &minus_one, delta.data(), &one, &one, ss.desc);
        const char norm = 'M';
        double work = 0.;
        const double defect = pdlange_(&norm, &n, &n, delta.data(), &one, &one, ss.desc, &work);
        std::vector<double>().swap(delta);
        ModuleBase::timer::end("OverlapGamma", "symmetry_check");
        if (!grid.rank && defect > 1e-10)
        {
            std::cout << "Warning: non-Hermitian auxiliary overlap at Gamma, maximum defect " << defect << std::endl;
        }
        ModuleBase::timer::start("OverlapGamma", "invert");
        grid.invert_real(backend, device, cutoff, metric, inverse);
        ModuleBase::timer::end("OverlapGamma", "invert");
    }
    if (!grid.rank)
    {
        std::cout << "LibRPA distributed Gamma overlap (N=" << n << ", M=" << m
                  << ") inverted with unified backend: " << overlap_backend_name(backend)
                  << "(real), grid=" << grid.nprow << "x" << grid.npcol << std::endl;
    }

    std::vector<double> cross;
    ModuleBase::timer::start("OverlapGamma", "assemble");
    sf.assemble(fill, true, cross);
    ModuleBase::timer::end("OverlapGamma", "assemble");
    std::vector<double> result;
    run_local_overlap_step(nproc, [&]() { result.resize(sf.local_size); });
    ModuleBase::timer::start("OverlapGamma", "multiply");
    grid.multiply_real(backend, m, sf.desc, inverse, cross, result);
    ModuleBase::timer::end("OverlapGamma", "multiply");
    std::vector<double>().swap(inverse);
    std::vector<double>().swap(cross);
    std::vector<double> atoms;
    ModuleBase::timer::start("OverlapGamma", "write");
    run_local_overlap_step(nproc, [&]()
    {
        const std::size_t size = static_cast<std::size_t>(sf.ld) * sf.width;
        atoms.resize(std::max<std::size_t>(1, size));
    });
    sf.redistribute(atoms, result, false);
    std::vector<double>().swap(result);
    run_local_overlap_step(nproc, [&]()
    {
        const std::string path = prefix + std::to_string(output.rank) + ".txt";
        const double weight = output.weights.at(0) / 2.0 * output.nspin;
        sf.write(path, weight, atoms);
    });
    ModuleBase::timer::end("OverlapGamma", "write");
    return true;
}
#endif
} // namespace ModuleRI
