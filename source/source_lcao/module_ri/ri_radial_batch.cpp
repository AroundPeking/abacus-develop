#include "ri_radial_batch.h"
#include "source_base/constants.h"
#include "source_base/math_integral.h"
#include "source_base/mathzone_add1.h"
#include "source_base/timer.h"
#include "source_io/module_parameter/parameter.h"
#include "source_lcao/center2orb_orb11.h"

#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <tuple>

namespace
{
bool requested(const char* name)
{
    const char* value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

struct Column
{
    const double* left;
    const double* right;
    double* values;
    double* slopes;
};

// Match the overlap branches of Center2_Orb::cal_ST_Phi12_R.
bool product(const Numerical_Orbital_Lm& a, const Numerical_Orbital_Lm& b, Column& col)
{
    const size_t n = a.getNk();
    auto select = [&](const std::vector<double>& left, const std::vector<double>& right) {
        if (left.size() < n || right.size() < n)
        {
            return false;
        }
        col.left = left.data();
        col.right = right.data();
        return true;
    };
    return select(a.get_psif(), b.get_psi_k2()) || select(a.get_psi_k(), b.get_psi_k())
           || select(a.get_psi_k2(), b.get_psif());
}

void check(hipError_t code)
{
    if (code != hipSuccess)
    {
        throw std::runtime_error(hipGetErrorString(code));
    }
}

void check_blas(hipblasStatus_t status)
{
    if (status != HIPBLAS_STATUS_SUCCESS)
    {
        throw std::runtime_error("RI radial hipBLAS operation failed");
    }
}

struct Workspace
{
    double* storage = nullptr;
    hipblasHandle_t handle = nullptr;

    Workspace() = default;
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    ~Workspace()
    {
        if (handle)
        {
            hipblasDestroy(handle);
        }
        if (storage)
        {
            (void)hipFree(storage);
        }
    }

    bool allocate(size_t count)
    {
        const size_t bytes = count * sizeof(double);
        size_t available = 0;
        size_t total = 0;
        check(hipMemGetInfo(&available, &total));
        if (bytes > available / 3)
        {
            return false;
        }
        const auto status = hipMalloc(reinterpret_cast<void**>(&storage), bytes);
        if (status == hipErrorOutOfMemory)
        {
            (void)hipGetLastError();
            return false;
        }
        check(status);
        check_blas(hipblasCreate(&handle));
        return true;
    }
};

using Key = std::tuple<int, int, int, double>; // L, k mesh, radial mesh, dk
using Groups = std::map<Key, std::vector<Column>>;
constexpr int panel = 256;

size_t workspace_size(int n, int rows)
{
    return 2 * static_cast<size_t>(rows) * (n + panel) + static_cast<size_t>(n) * panel;
}

void transform(const Key& key, const std::vector<Column>& columns,
               const ModuleBase::Sph_Bessel_Recursive::D2& sb, Workspace& workspace)
{
    const int l = std::get<0>(key);
    const int n = std::get<1>(key);
    const int rows = std::get<2>(key);
    const double dk = std::get<3>(key);
    const auto& j = sb.get_jlx();
    const size_t matrix_size = 2 * static_cast<size_t>(rows) * n;
    std::vector<double> matrix(matrix_size);
    std::vector<double> k(n);
    std::vector<double> power(n);
    for (int i = 0; i < n; ++i)
    {
        k[i] = i * dk;
        power[i] = std::pow(k[i], l);
    }
    // Each row is contiguous. hipBLAS reads this as a transposed K by 2R matrix.
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r)
    {
        const double* lower = l == 0 ? nullptr : j[l - 1][r].data();
        double* values = matrix.data() + r * n;
        double* slopes = values + rows * n;
        RiRadial::pack_row(n, l, k.data(), lower, j[l][r].data(), j[l + 1][r].data(), values, slopes);
    }
    double* a = workspace.storage;
    double* b = a + matrix_size;
    double* c = b + n * panel;
    check(hipMemcpy(a, matrix.data(), matrix_size * sizeof(double), hipMemcpyHostToDevice));
    const double one = 1.0;
    const double zero = 0.0;
    const double scale = ModuleBase::FOUR_PI * (dk / 3.0);
    const double derivative = -scale * (l + 1) / (2.0 * l + 1);
    const double origin = ModuleBase::FOUR_PI / ModuleBase::Mathzone_Add1::dualfac(2 * l + 1);
    std::vector<double> products(n * panel);
    std::vector<double> output(2 * rows * panel);
    std::vector<double> zero_r(n * panel);
    for (size_t begin = 0; begin < columns.size(); begin += panel)
    {
        const int count = std::min<size_t>(panel, columns.size() - begin);
#pragma omp parallel for schedule(static)
        for (int q = 0; q < count; ++q)
        {
            const auto& col = columns[begin + q];
            for (int i = 0; i < n; ++i)
            {
                const double p = col.left[i] * col.right[i];
                products[q * n + i] = RiRadial::weight(i, n) * p;
                if (l > 0)
                {
                    zero_r[q * n + i] = p * power[i];
                }
            }
        }
        check(hipMemcpy(b, products.data(), n * count * sizeof(double), hipMemcpyHostToDevice));
        const int height = 2 * rows;
        check_blas(hipblasDgemm(workspace.handle, HIPBLAS_OP_T, HIPBLAS_OP_N, height, count, n,
                               &one, a, n, b, n, &zero, c, height));
        check(hipMemcpy(output.data(), c, height * count * sizeof(double), hipMemcpyDeviceToHost));
#pragma omp parallel for schedule(static)
        for (int q = 0; q < count; ++q)
        {
            const auto& col = columns[begin + q];
            const double* result = output.data() + q * height;
            for (int r = 0; r < rows; ++r)
            {
                col.values[r] = result[r] * scale;
                col.slopes[r] = result[r + rows] * derivative;
            }
            if (l > 0)
            {
                // The origin stores the limit of S_l(R)/R^l.
                double special = 0.0;
                const double* integrand = zero_r.data() + q * n;
                ModuleBase::Integral::Simpson_Integral(n, integrand, dk, special);
                col.values[0] = origin * special;
            }
        }
    }
}
} // namespace

bool RiRadial::enabled()
{
    const char* setting = std::getenv("ABACUS_RI_BATCH");
    const bool wanted = setting ? requested("ABACUS_RI_BATCH") : PARAM.inp.device == "gpu";
    if (!wanted)
    {
        return false;
    }
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    {
        (void)hipGetLastError();
        return false;
    }
    return true;
}

void Center2_Orb::Orb11::init_radial_batch(const std::vector<Orb11*>& pairs)
{
    ModuleBase::timer::start("Orb11", "init_radial_batch");
    if (pairs.empty())
    {
        ModuleBase::timer::end("Orb11", "init_radial_batch");
        return;
    }
    Groups groups;
    Workspace workspace;
    const auto* sb = pairs.front()->psb_;
    size_t capacity = 0;
    size_t count = 0;
    bool supported = sb != nullptr;
    for (auto* pair : pairs)
    {
        const auto& a = pair->nA;
        const auto& b = pair->nB;
        const int n = a.getNk();
        const int rows = get_rmesh(a.getRcut(), b.getRcut(), pair->dr_);
        Column col{};
        if (!supported || sb != pair->psb_ || n < 3 || n % 2 != 1 || n != b.getNk()
            || n > 65536 || rows > 65536 || !product(a, b, col))
        {
            supported = false;
            break;
        }
        const int highest = a.getL() + b.getL();
        const auto& j = sb->get_jlx();
        if (j.size() <= static_cast<size_t>(highest + 1) || j[highest + 1].size() < static_cast<size_t>(rows)
            || j[highest + 1].back().size() < static_cast<size_t>(n))
        {
            supported = false;
            break;
        }
        capacity = std::max(capacity, workspace_size(n, rows));
        for (int l = std::abs(a.getL() - b.getL()); l <= highest; l += 2)
        {
            auto& values = pair->Table_r[l];
            auto& slopes = pair->Table_dr[l];
            values.resize(rows);
            slopes.resize(rows);
            col.values = values.data();
            col.slopes = slopes.data();
            groups[Key(l, n, rows, a.getDk())].push_back(col);
            ++count;
        }
    }
    // Bessel tables can be extended in successive calls. Validate every
    // referenced row before parallel packing, including lower orders.
    for (const auto& item : groups)
    {
        if (!supported)
        {
            break;
        }
        const int l = std::get<0>(item.first);
        const size_t n = std::get<1>(item.first);
        const size_t rows = std::get<2>(item.first);
        for (int order = std::max(0, l - 1); order <= l + 1; ++order)
        {
            const auto& data = sb->get_jlx()[order];
            if (data.size() < rows || std::any_of(data.begin(), data.begin() + rows,
                    [n](const std::vector<double>& row) { return row.size() < n; }))
            {
                supported = false;
                break;
            }
        }
    }
    if (supported && workspace.allocate(capacity))
    {
        for (const auto& group : groups)
        {
            transform(group.first, group.second, *sb, workspace);
        }
        if (requested("ABACUS_RI_CHECK"))
        {
            double largest = 0.0;
            size_t verified = 0;
            for (const auto& group : groups)
            {
                const int l = std::get<0>(group.first);
                const int rows = std::get<2>(group.first);
                for (const auto* pair : pairs)
                {
                    const auto it = pair->Table_r.find(l);
                    if (it == pair->Table_r.end() || it->second.data() != group.second.front().values)
                    {
                        continue;
                    }
                    std::vector<double> values(rows);
                    std::vector<double> slopes(rows);
                    Center2_Orb::cal_ST_Phi12_R(1, l, pair->nA, pair->nB, rows, values, slopes, sb);
                    for (int r = 0; r < rows; ++r)
                    {
                        const double dv = std::abs(values[r] - it->second[r]) / (1 + std::abs(values[r]));
                        const double ds = std::abs(slopes[r] - pair->Table_dr.at(l)[r]) / (1 + std::abs(slopes[r]));
                        if (!std::isfinite(dv + ds) || dv > 1e-10 || ds > 1e-10)
                        {
                            throw std::runtime_error("RI radial check failed");
                        }
                        largest = std::max(largest, std::max(dv, ds));
                    }
                    ++verified;
                    break;
                }
            }
            if (verified != groups.size())
            {
                throw std::runtime_error("RI radial check missed a group");
            }
            std::fprintf(stdout, "RI radial verified=%zu max_scaled_error=%.8e\n", verified, largest);
        }
        std::fprintf(stdout, "RI batch HIP groups=%zu columns=%zu workspace=%zu bytes\n",
                     groups.size(), count, capacity * sizeof(double));
    }
    else
    {
        std::fprintf(stderr, "RI batch: unsupported mesh or workspace, using CPU\n");
        for (auto* pair : pairs)
        {
            pair->init_radial_table();
        }
    }
    ModuleBase::timer::end("Orb11", "init_radial_batch");
}
