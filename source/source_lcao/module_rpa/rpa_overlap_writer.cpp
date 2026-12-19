#include "rpa_overlap_writer.h"
#include "module_librpa_io/librpa_binary.h"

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

void write_v1(std::ofstream& ofs, const std::string& out_name, std::vector<SinvSRecord>& records)
{
    const std::int64_t record_bytes = 7 * static_cast<std::int64_t>(sizeof(std::int32_t))
        + static_cast<std::int64_t>(sizeof(double)) + static_cast<std::int64_t>(sizeof(std::int64_t));
    std::int64_t offset = 2 * static_cast<std::int64_t>(sizeof(std::int32_t))
        + static_cast<std::int64_t>(records.size()) * record_bytes;
    for (auto& record: records)
    {
        record.offset = offset;
        offset += static_cast<std::int64_t>(record.payload.size() * sizeof(std::complex<double>));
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
} // namespace ModuleRI
