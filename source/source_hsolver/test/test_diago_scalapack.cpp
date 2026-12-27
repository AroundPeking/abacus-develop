#include "source_hsolver/diago_scalapack.h"

#include "source_base/matrix_block.h"
#include "source_base/module_external/scalapack_connector.h"
#include "source_base/parallel_2d.h"
#include "source_psi/psi.h"

#include <gtest/gtest.h>
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <string>
#include <type_traits>
#include <vector>

/************************************************
 *  unit test of hsolver::DiagoScalapack
 ***********************************************/

/**
 * - Tested function
 *   - DiagoScalapack::diag on a matrix whose eigenvalues form one cluster that
 *     does not fit in the default ScaLAPACK workspace, for real and complex
 *     matrices on 4 ranks:
 *     - the first solve is repeated once with more memory;
 *     - a new solver, as created for the next SCF step, solves only once;
 *     - the eigenvalues are right and the eigenvectors are orthonormal.
 */

namespace
{
int eigensolves = 0; // calls of p?sygvx/p?hegvx without the workspace queries
} // namespace

extern "C" void __real_pdsygvx_(const int* itype, const char* jobz, const char* range, const char* uplo,
    const int* n, double* a, const int* ia, const int* ja, const int* desca,
    double* b, const int* ib, const int* jb, const int* descb,
    const double* vl, const double* vu, const int* il, const int* iu,
    const double* abstol, int* m, int* nz, double* w, const double* orfac,
    double* z, const int* iz, const int* jz, const int* descz,
    double* work, int* lwork, int* iwork, int* liwork, int* ifail, int* iclustr, double* gap, int* info);

extern "C" void __wrap_pdsygvx_(const int* itype, const char* jobz, const char* range, const char* uplo,
    const int* n, double* a, const int* ia, const int* ja, const int* desca,
    double* b, const int* ib, const int* jb, const int* descb,
    const double* vl, const double* vu, const int* il, const int* iu,
    const double* abstol, int* m, int* nz, double* w, const double* orfac,
    double* z, const int* iz, const int* jz, const int* descz,
    double* work, int* lwork, int* iwork, int* liwork, int* ifail, int* iclustr, double* gap, int* info)
{
    eigensolves += *lwork == -1 ? 0 : 1;
    __real_pdsygvx_(itype, jobz, range, uplo, n, a, ia, ja, desca, b, ib, jb, descb, vl, vu, il, iu,
                    abstol, m, nz, w, orfac, z, iz, jz, descz, work, lwork, iwork, liwork, ifail, iclustr, gap, info);
}

extern "C" void __real_pzhegvx_(const int* itype, const char* jobz, const char* range, const char* uplo,
    const int* n, std::complex<double>* a, const int* ia, const int* ja, const int* desca,
    std::complex<double>* b, const int* ib, const int* jb, const int* descb,
    const double* vl, const double* vu, const int* il, const int* iu,
    const double* abstol, int* m, int* nz, double* w, const double* orfac,
    std::complex<double>* z, const int* iz, const int* jz, const int* descz,
    std::complex<double>* work, int* lwork, double* rwork, int* lrwork, int* iwork, int* liwork,
    int* ifail, int* iclustr, double* gap, int* info);

extern "C" void __wrap_pzhegvx_(const int* itype, const char* jobz, const char* range, const char* uplo,
    const int* n, std::complex<double>* a, const int* ia, const int* ja, const int* desca,
    std::complex<double>* b, const int* ib, const int* jb, const int* descb,
    const double* vl, const double* vu, const int* il, const int* iu,
    const double* abstol, int* m, int* nz, double* w, const double* orfac,
    std::complex<double>* z, const int* iz, const int* jz, const int* descz,
    std::complex<double>* work, int* lwork, double* rwork, int* lrwork, int* iwork, int* liwork,
    int* ifail, int* iclustr, double* gap, int* info)
{
    eigensolves += *lwork == -1 ? 0 : 1;
    __real_pzhegvx_(itype, jobz, range, uplo, n, a, ia, ja, desca, b, ib, jb, descb, vl, vu, il, iu,
                    abstol, m, nz, w, orfac, z, iz, jz, descz, work, lwork, rwork, lrwork, iwork, liwork,
                    ifail, iclustr, gap, info);
}

namespace
{
const int order = 120;
const int block = 8;

double conj_value(const double x)
{
    return x;
}

std::complex<double> conj_value(const std::complex<double>& x)
{
    return std::conj(x);
}

void set_component(const double x, const double y, double& v)
{
    v = x + y;
}

void set_component(const double x, const double y, std::complex<double>& v)
{
    v = std::complex<double>(x, y);
}

/// Eigenvalues much closer than the 1e-3 |H| below which ScaLAPACK reorthogonalizes.
double eigenvalue(const int i)
{
    return 1.0 + 1.0e-6 * i;
}

/// Local block of Q diag(eigenvalue) Q^H with the Householder matrix Q = I - 2 v v^H.
template <typename T>
std::vector<T> clustered_matrix(const Parallel_2D& dist)
{
    std::vector<T> v(order);
    double norm = 0.0;
    for (int i = 0; i < order; ++i)
    {
        set_component(std::cos(0.7 * i), std::sin(1.3 * i), v[i]);
        norm += std::norm(v[i]);
    }
    double mean = 0.0;
    for (int i = 0; i < order; ++i)
    {
        v[i] /= std::sqrt(norm);
        mean += std::norm(v[i]) * eigenvalue(i);
    }
    std::vector<T> h(static_cast<std::size_t>(dist.get_row_size()) * dist.get_col_size());
    for (int jl = 0; jl < dist.get_col_size(); ++jl)
    {
        const int j = dist.local2global_col(jl);
        for (int il = 0; il < dist.get_row_size(); ++il)
        {
            const int i = dist.local2global_row(il);
            const double factor = 4.0 * mean - 2.0 * (eigenvalue(i) + eigenvalue(j));
            T value = v[i] * conj_value(v[j]) * factor;
            if (i == j)
            {
                value += eigenvalue(i);
            }
            h[static_cast<std::size_t>(jl) * dist.get_row_size() + il] = value;
        }
    }
    return h;
}

template <typename T>
std::vector<T> identity(const Parallel_2D& dist)
{
    std::vector<T> s(static_cast<std::size_t>(dist.get_row_size()) * dist.get_col_size(), T(0.0));
    for (int jl = 0; jl < dist.get_col_size(); ++jl)
    {
        for (int il = 0; il < dist.get_row_size(); ++il)
        {
            if (dist.local2global_row(il) == dist.local2global_col(jl))
            {
                s[static_cast<std::size_t>(jl) * dist.get_row_size() + il] = T(1.0);
            }
        }
    }
    return s;
}

/// Solve with a new solver object, check the result, return the number of eigensolves.
template <typename T>
int solve_once(const Parallel_2D& dist)
{
    std::vector<T> h = clustered_matrix<T>(dist);
    std::vector<T> s = identity<T>(dist);
    const std::size_t rows = dist.get_row_size();
    const std::size_t cols = dist.get_col_size();
    ModuleBase::MatrixBlock<T> h_mat{h.data(), rows, cols, dist.desc};
    ModuleBase::MatrixBlock<T> s_mat{s.data(), rows, cols, dist.desc};
    psi::Psi<T> vectors;
    vectors.resize(1, dist.get_col_size(), dist.get_row_size());
    std::vector<double> values(order);

    eigensolves = 0;
    hsolver::DiagoScalapack<T> solver(order, order);
    solver.diag(h_mat, s_mat, vectors, values.data());
    const int solves = eigensolves;

    for (int i = 0; i < order; ++i)
    {
        EXPECT_NEAR(values[i], eigenvalue(i), 1.0e-12) << "eigenvalue " << i;
    }
    std::vector<T> overlap(rows * cols);
    const char conjugate = std::is_same<T, double>::value ? 'T' : 'C';
    ScalapackConnector::gemm(conjugate, 'N', order, order, order, T(1.0), vectors.get_pointer(), 1, 1, dist.desc,
                             vectors.get_pointer(), 1, 1, dist.desc, T(0.0), overlap.data(), 1, 1, dist.desc);
    const std::vector<T> unit = identity<T>(dist);
    double error = 0.0;
    for (std::size_t i = 0; i < overlap.size(); ++i)
    {
        error = std::max(error, std::abs(overlap[i] - unit[i]));
    }
    EXPECT_LT(error, 1.0e-12) << "the eigenvectors are not orthonormal";
    return solves;
}
} // namespace

template <typename T>
class DiagoScalapackClusterTest : public ::testing::Test
{
};

using ScalarTypes = ::testing::Types<double, std::complex<double>>;
TYPED_TEST_SUITE(DiagoScalapackClusterTest, ScalarTypes);

TYPED_TEST(DiagoScalapackClusterTest, OnlyTheFirstStepRepeatsTheEigensolve)
{
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 4)
    {
        GTEST_SKIP() << "the cluster exceeds the default workspace on 4 ranks";
    }
    Parallel_2D dist;
    dist.init(order, order, block, MPI_COMM_WORLD, false);
    EXPECT_EQ(solve_once<TypeParam>(dist), 2);
    EXPECT_EQ(solve_once<TypeParam>(dist), 1);
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    testing::InitGoogleTest(&argc, argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    ::testing::TestEventListeners& listeners = ::testing::UnitTest::GetInstance()->listeners();
    if (rank != 0)
    {
        delete listeners.Release(listeners.default_result_printer());
    }
    const int result = RUN_ALL_TESTS();
    MPI_Finalize();
    return result;
}
