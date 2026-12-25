#include "../direct_2d_coulomb.h"

#include "source_base/constants.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace
{
void require(const bool condition, const std::string& message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

void verify_distributed_matches_serial(const Direct2dCoulomb::DistributedMatrix& distributed,
                                       const Direct2dCoulomb::DenseMatrix& serial,
                                       MPI_Comm comm,
                                       const double tolerance,
                                       const std::string& label)
{
    require(distributed.dimension == serial.dimension, label + ": dimension mismatch");
    const int nrow = distributed.desc.get_row_size();
    const int ncol = distributed.desc.get_col_size();
    double local_max_err = 0.0;
    double local_sq_err = 0.0;
    for (int lcol = 0; lcol < ncol; ++lcol)
    {
        const int gcol = distributed.desc.local2global_col(lcol);
        for (int lrow = 0; lrow < nrow; ++lrow)
        {
            const int grow = distributed.desc.local2global_row(lrow);
            const std::size_t idx
                = static_cast<std::size_t>(lcol) * static_cast<std::size_t>(nrow)
                  + static_cast<std::size_t>(lrow);
            const std::complex<double> diff
                = distributed.local_values[idx]
                  - serial(static_cast<std::size_t>(grow), static_cast<std::size_t>(gcol));
            const double err = std::abs(diff);
            local_max_err = std::max(local_max_err, err);
            local_sq_err += std::norm(diff);
        }
    }
    double global_max_err = 0.0;
    double global_sq_err = 0.0;
    MPI_Allreduce(&local_max_err, &global_max_err, 1, MPI_DOUBLE, MPI_MAX, comm);
    MPI_Allreduce(&local_sq_err, &global_sq_err, 1, MPI_DOUBLE, MPI_SUM, comm);

    double serial_sq_norm = 0.0;
    for (const auto& val: serial.values)
    {
        serial_sq_norm += std::norm(val);
    }
    const double rel_err
        = serial_sq_norm > 0.0 ? std::sqrt(global_sq_err / serial_sq_norm) : global_max_err;
    if (global_max_err > tolerance || rel_err > tolerance)
    {
        std::ostringstream oss;
        oss << label << ": mismatch max_err=" << global_max_err << " rel_err=" << rel_err;
        throw std::runtime_error(oss.str());
    }
}

void verify_v1_shards_match_serial(const std::string& prefix,
                                   const int iq_one_based,
                                   const int mpi_size,
                                   const std::vector<int>& atom_naux,
                                   const Direct2dCoulomb::DenseMatrix& serial,
                                   const double tolerance,
                                   const std::string& label)
{
    const std::size_t natoms = atom_naux.size();
    const std::size_t npairs = natoms * (natoms + 1) / 2;
    std::vector<bool> seen_pairs(npairs, false);

    std::vector<std::size_t> atom_offset(natoms, 0);
    std::vector<std::pair<std::size_t, std::size_t>> pair_to_atoms(npairs);
    std::size_t cur = 0;
    for (std::size_t a = 0; a < natoms; ++a)
    {
        atom_offset[a] = cur;
        cur += static_cast<std::size_t>(atom_naux[a]);
    }
    std::size_t pidx = 0;
    for (std::size_t i = 0; i < natoms; ++i)
    {
        for (std::size_t j = i; j < natoms; ++j)
        {
            pair_to_atoms[pidx++] = {i, j};
        }
    }

    for (int r = 0; r < mpi_size; ++r)
    {
        std::ostringstream path_ss;
        path_ss << prefix << iq_one_based << "_rank" << r << ".dat";
        std::ifstream in(path_ss.str(), std::ios::in | std::ios::binary);
        if (!in.good())
        {
            continue;
        }
        std::int32_t header[6] = {};
        in.read(reinterpret_cast<char*>(header), sizeof(header));
        require(in.good(), label + ": failed to read header");
        require(header[0] == -20129433, label + ": bad marker");
        require(header[1] == iq_one_based, label + ": bad iq");
        require(header[2] == static_cast<std::int32_t>(serial.dimension), label + ": bad naux");
        require(header[3] == 1, label + ": bad complex_flag");
        require(header[4] == static_cast<std::int32_t>(natoms), label + ": bad natoms");
        const int nblocks = header[5];
        require(nblocks > 0, label + ": unexpected empty shard file");

        std::vector<std::int32_t> file_atom_naux(natoms, 0);
        in.read(reinterpret_cast<char*>(file_atom_naux.data()),
                static_cast<std::streamsize>(natoms * sizeof(std::int32_t)));
        require(in.good(), label + ": failed to read atom_naux");
        for (std::size_t a = 0; a < natoms; ++a)
        {
            require(file_atom_naux[a] == atom_naux[a], label + ": atom_naux mismatch");
        }

        std::vector<std::pair<std::int32_t, std::int64_t>> table(static_cast<std::size_t>(nblocks));
        for (int b = 0; b < nblocks; ++b)
        {
            in.read(reinterpret_cast<char*>(&table[static_cast<std::size_t>(b)].first),
                    sizeof(std::int32_t));
            in.read(reinterpret_cast<char*>(&table[static_cast<std::size_t>(b)].second),
                    sizeof(std::int64_t));
            require(in.good(), label + ": failed to read block table");
        }

        for (const auto& entry: table)
        {
            const std::size_t ip = static_cast<std::size_t>(entry.first);
            require(ip < npairs, label + ": pair index out of range");
            require(!seen_pairs[ip], label + ": duplicated pair across shards");
            seen_pairs[ip] = true;
            const auto atom_i = pair_to_atoms[ip].first;
            const auto atom_j = pair_to_atoms[ip].second;
            const std::size_t nrows = static_cast<std::size_t>(atom_naux[atom_i]);
            const std::size_t ncols = static_cast<std::size_t>(atom_naux[atom_j]);
            std::vector<std::complex<double>> block(nrows * ncols);
            in.seekg(static_cast<std::streamoff>(entry.second), std::ios::beg);
            in.read(reinterpret_cast<char*>(block.data()),
                    static_cast<std::streamsize>(block.size() * sizeof(std::complex<double>)));
            require(in.good(), label + ": failed to read block payload");
            for (std::size_t rr = 0; rr < nrows; ++rr)
            {
                for (std::size_t cc = 0; cc < ncols; ++cc)
                {
                    const auto expected = serial(atom_offset[atom_i] + rr, atom_offset[atom_j] + cc);
                    const auto actual = block[rr * ncols + cc];
                    require(std::abs(actual - expected) <= tolerance,
                            label + ": block element mismatch");
                }
            }
        }
    }

    for (std::size_t ip = 0; ip < npairs; ++ip)
    {
        require(seen_pairs[ip], label + ": missing pair across shards");
    }
}

void cleanup_v1_shards(const std::string& prefix, const int iq_one_based, const int mpi_size)
{
    for (int r = 0; r < mpi_size; ++r)
    {
        std::ostringstream path_ss;
        path_ss << prefix << iq_one_based << "_rank" << r << ".dat";
        std::remove(path_ss.str().c_str());
    }
}
} // namespace

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int mpi_rank = 0;
    int mpi_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

    int exit_code = 0;
    try
    {
        constexpr std::size_t radial_size = 601;
        constexpr double dk = 0.02;
        std::vector<double> radial_s(radial_size);
        std::vector<double> radial_p(radial_size);
        std::vector<double> radial_d(radial_size);
        for (std::size_t i = 0; i < radial_size; ++i)
        {
            const double k = dk * static_cast<double>(i);
            radial_s[i] = std::exp(-0.22 * k * k);
            radial_p[i] = k * std::exp(-0.18 * k * k);
            radial_d[i] = k * k * std::exp(-0.16 * k * k);
        }

        // 4 atoms: {3, 2, 4, 3} = 12 basis functions with a non-identity global_index permutation.
        const std::vector<int> atom_naux_4 = {3, 2, 4, 3};
        const std::vector<std::size_t> perm = {7, 0, 11, 4, 2, 9, 1, 10, 5, 3, 8, 6};
        const std::vector<Direct2dCoulomb::BasisFunction> basis = {
            {{0, dk, radial_s.data(), radial_s.size()}, 0, perm[0], {0.0, 0.0, 0.0}},
            {{1, dk, radial_p.data(), radial_p.size()}, 0, perm[1], {0.0, 0.0, 0.0}},
            {{1, dk, radial_p.data(), radial_p.size()}, 2, perm[2], {0.0, 0.0, 0.0}},
            {{0, dk, radial_s.data(), radial_s.size()}, 0, perm[3], {0.25, 0.10, 0.15}},
            {{1, dk, radial_p.data(), radial_p.size()}, 1, perm[4], {0.25, 0.10, 0.15}},
            {{2, dk, radial_d.data(), radial_d.size()}, 0, perm[5], {0.13, 0.37, 0.08}},
            {{2, dk, radial_d.data(), radial_d.size()}, 2, perm[6], {0.13, 0.37, 0.08}},
            {{2, dk, radial_d.data(), radial_d.size()}, 4, perm[7], {0.13, 0.37, 0.08}},
            {{0, dk, radial_s.data(), radial_s.size()}, 0, perm[8], {0.13, 0.37, 0.08}},
            {{1, dk, radial_p.data(), radial_p.size()}, 0, perm[9], {-0.19, 0.22, -0.05}},
            {{1, dk, radial_p.data(), radial_p.size()}, 1, perm[10], {-0.19, 0.22, -0.05}},
            {{0, dk, radial_s.data(), radial_s.size()}, 0, perm[11], {-0.19, 0.22, -0.05}},
        };

        ModuleBase::Matrix3 reciprocal_2d;
        reciprocal_2d.e11 = 1.0;
        reciprocal_2d.e22 = 1.0;
        reciprocal_2d.e33 = 0.2;
        constexpr double tpiba = 1.0;
        constexpr double ecut_ry = 12.0;
        constexpr double omega = 80.0;
        constexpr double lz_bohr = 5.0;
        constexpr double alpha = 1.0;
        constexpr double chi = 1.75;
        constexpr int kz_order = 16;

        // Test 1: 2D Gamma Gram matrix + add_gamma_zero_line_exact_distributed vs serial
        const auto gamma_lines = Direct2dCoulomb::enumerate_reciprocal_lines(
            reciprocal_2d, {0.0, 0.0, 0.0}, tpiba, ecut_ry);
        std::vector<Direct2dCoulomb::ReciprocalLine2D> regular_lines;
        for (const auto& line: gamma_lines)
        {
            if (line.k_parallel_bohr > 1.0e-14)
            {
                regular_lines.push_back(line);
            }
        }
        const auto points_2d = Direct2dCoulomb::expand_mixed_fourier_points(
            regular_lines, tpiba, kz_order);
        auto serial_2d = Direct2dCoulomb::build_gram_matrix(
            basis, points_2d, omega, lz_bohr, alpha);
        Direct2dCoulomb::add_gamma_zero_line_exact(
            serial_2d, basis, omega, lz_bohr, tpiba, ecut_ry, alpha, chi, kz_order);

        for (const int block_size: {3, 64})
        {
            Direct2dCoulomb::DistributedResult dist_2d;
            Direct2dCoulomb::init_distributed_matrix(
                dist_2d.matrix, basis.size(), MPI_COMM_WORLD, block_size);
            Direct2dCoulomb::build_gram_matrix_distributed(
                dist_2d, basis, points_2d, omega, lz_bohr, alpha, MPI_COMM_WORLD, block_size, 17);
            Direct2dCoulomb::add_gamma_zero_line_exact_distributed(
                dist_2d, basis, omega, lz_bohr, tpiba, ecut_ry, alpha, chi, kz_order);
            require(dist_2d.hermitian_residual < 1.0e-12, "2D distributed Hermitian residual too large");
            require(dist_2d.regular_g_count == serial_2d.regular_g_count, "2D regular_g_count mismatch");
            require(dist_2d.peak_local_mb > 0.0, "2D peak_local_mb must be positive");
            verify_distributed_matches_serial(
                dist_2d.matrix, serial_2d.matrix, MPI_COMM_WORLD, 1.0e-11, "2D Gamma");

            // Verify reusing the same DistributedResult across q-points works without re-init leaks
            const auto non_gamma_lines = Direct2dCoulomb::enumerate_reciprocal_lines(
                reciprocal_2d, {0.25, 0.125, 0.0}, tpiba, ecut_ry);
            const auto points_2d_ng = Direct2dCoulomb::expand_mixed_fourier_points(
                non_gamma_lines, tpiba, kz_order);
            const auto serial_2d_ng = Direct2dCoulomb::build_gram_matrix(
                basis, points_2d_ng, omega, lz_bohr, alpha);
            Direct2dCoulomb::build_gram_matrix_distributed(
                dist_2d, basis, points_2d_ng, omega, lz_bohr, alpha, MPI_COMM_WORLD, block_size, 13);
            require(dist_2d.hermitian_residual < 1.0e-12, "2D non-Gamma Hermitian residual too large");
            verify_distributed_matches_serial(
                dist_2d.matrix, serial_2d_ng.matrix, MPI_COMM_WORLD, 1.0e-11, "2D non-Gamma reuse");
        }

        // Test 2: 3D Reciprocal Coulomb (Gamma + non-Gamma + chi-only empty-regular case)
        ModuleBase::Matrix3 reciprocal_3d;
        reciprocal_3d.e11 = 1.0;
        reciprocal_3d.e22 = 1.0;
        reciprocal_3d.e33 = 1.0;
        const auto pts_3d_gamma = Direct2dCoulomb::enumerate_reciprocal_points(
            reciprocal_3d, {0.0, 0.0, 0.0}, tpiba, 6.0);
        const auto pts_3d_ng = Direct2dCoulomb::enumerate_reciprocal_points(
            reciprocal_3d, {0.2, 0.1, 0.3}, tpiba, 6.0);
        const auto serial_3d_gamma = Direct2dCoulomb::build_coulomb_matrix(
            basis, pts_3d_gamma, omega, alpha, chi, true);
        const auto serial_3d_ng = Direct2dCoulomb::build_coulomb_matrix(
            basis, pts_3d_ng, omega, alpha, 0.0, false);

        for (const int block_size: {2, 64})
        {
            Direct2dCoulomb::DistributedResult dist_3d;
            Direct2dCoulomb::build_coulomb_matrix_distributed(
                dist_3d, basis, pts_3d_gamma, omega, alpha, chi, true, MPI_COMM_WORLD, block_size, 7);
            require(dist_3d.hermitian_residual < 1.0e-12, "3D Gamma Hermitian residual too large");
            require(dist_3d.regular_g_count == serial_3d_gamma.regular_g_count,
                    "3D Gamma regular_g_count mismatch");
            verify_distributed_matches_serial(
                dist_3d.matrix, serial_3d_gamma.matrix, MPI_COMM_WORLD, 1.0e-11, "3D Gamma");

            Direct2dCoulomb::build_coulomb_matrix_distributed(
                dist_3d, basis, pts_3d_ng, omega, alpha, 0.0, false, MPI_COMM_WORLD, block_size, 5);
            require(dist_3d.hermitian_residual < 1.0e-12, "3D non-Gamma Hermitian residual too large");
            verify_distributed_matches_serial(
                dist_3d.matrix, serial_3d_ng.matrix, MPI_COMM_WORLD, 1.0e-11, "3D non-Gamma");
        }

        // Test 3: write_reader_v1_distributed multi-rank shards + zero-block rank test
        std::ostringstream prefix_ss;
        long pid_val = static_cast<long>(getpid());
        MPI_Bcast(&pid_val, 1, MPI_LONG, 0, MPI_COMM_WORLD);
        prefix_ss << "test_dist_v1_" << pid_val << "_iq_";
        const std::string prefix = prefix_ss.str();

        Direct2dCoulomb::DistributedResult dist_write;
        Direct2dCoulomb::build_coulomb_matrix_distributed(
            dist_write, basis, pts_3d_gamma, omega, alpha, chi, true, MPI_COMM_WORLD, 3, 11);

        // Case 3a: 4 atoms (10 upper blocks -> all ranks write on np=1,2,4)
        Direct2dCoulomb::write_reader_v1_distributed(dist_write.matrix, atom_naux_4, 1, prefix);
        MPI_Barrier(MPI_COMM_WORLD);
        if (mpi_rank == 0)
        {
            verify_v1_shards_match_serial(
                prefix, 1, mpi_size, atom_naux_4, serial_3d_gamma.matrix, 1.0e-11, "v1 4-atom");
            cleanup_v1_shards(prefix, 1, mpi_size);
        }
        MPI_Barrier(MPI_COMM_WORLD);

        // Case 3b: 2 atoms ({5, 7} -> 3 upper blocks -> rank 3 owns 0 blocks on np=4!)
        const std::vector<int> atom_naux_2 = {5, 7};
        Direct2dCoulomb::write_reader_v1_distributed(dist_write.matrix, atom_naux_2, 2, prefix);
        MPI_Barrier(MPI_COMM_WORLD);
        if (mpi_rank == 0)
        {
            verify_v1_shards_match_serial(
                prefix, 2, mpi_size, atom_naux_2, serial_3d_gamma.matrix, 1.0e-11, "v1 2-atom");
            cleanup_v1_shards(prefix, 2, mpi_size);
        }
        MPI_Barrier(MPI_COMM_WORLD);

        if (mpi_rank == 0)
        {
            const std::string meta_path = prefix + "meta.json";
            const Direct2dCoulomb::Metadata meta{0,
                                                 {0.0, 0.0, 0.0},
                                                 {0.0, 0.0, 0.0},
                                                 ecut_ry,
                                                 alpha,
                                                 chi,
                                                 0,
                                                 mpi_size,
                                                 "mpi-test"};
            Direct2dCoulomb::write_distributed_metadata(dist_write, meta, meta_path);
            std::ifstream min(meta_path);
            std::string json((std::istreambuf_iterator<char>(min)), std::istreambuf_iterator<char>());
            require(json.find("\"peak_local_mb\"") != std::string::npos,
                    "distributed metadata missing peak_local_mb");
            std::remove(meta_path.c_str());
            std::cout << "direct distributed Coulomb MPI tests passed on np=" << mpi_size
                      << std::endl;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "Rank " << mpi_rank << " error: " << error.what() << std::endl;
        exit_code = 1;
    }

    MPI_Finalize();
    return exit_code;
}
