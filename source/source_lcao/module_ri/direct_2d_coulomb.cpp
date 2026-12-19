#include "direct_2d_coulomb.h"

#include "source_base/constants.h"
#include "source_base/module_external/lapack_connector.h"
#ifdef __MPI
#include "source_base/module_external/scalapack_connector.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <tuple>
#ifdef __ROCM
#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>
#endif

extern "C"
{
    void dgemm_(const char* transa, const char* transb, const int* m, const int* n, const int* k,
                const double* alpha, const double* a, const int* lda, const double* b, const int* ldb,
                const double* beta, double* c, const int* ldc);
    void dsyrk_(const char* uplo, const char* trans, const int* n, const int* k,
                const double* alpha, const double* a, const int* lda,
                const double* beta, double* c, const int* ldc);
    void zgemm_(const char* transa, const char* transb, const int* m, const int* n, const int* k,
                const std::complex<double>* alpha, const std::complex<double>* a, const int* lda,
                const std::complex<double>* b, const int* ldb,
                const std::complex<double>* beta, std::complex<double>* c, const int* ldc);
    void zherk_(const char* uplo, const char* trans, const int* n, const int* k,
                const double* alpha, const std::complex<double>* a, const int* lda,
                const double* beta, std::complex<double>* c, const int* ldc);
}

#if defined(__MKL) && defined(_OPENMP)
#include <mkl_service.h>
#include <omp.h>
#endif

namespace Direct2dCoulomb
{
namespace
{
// The preceding OpenMP loop has joined. A single large HERK can reuse
// its team even when inner BLAS calls elsewhere are kept serial.
void contract_gram_rows(const std::vector<std::complex<double>>& rows,
                        const int npoints,
                        DenseMatrix& matrix)
{
    const int n = static_cast<int>(matrix.dimension);
#if defined(__MKL) && defined(_OPENMP)
    // Leave small matrices, nested calls and threaded BLAS settings alone.
    const int workers = omp_get_max_threads();
    const double work = static_cast<double>(n) * n * npoints;
    const bool use_team = workers > 1 && !omp_in_parallel() && n >= 128 && work >= 1.0e8
                          && mkl_get_max_threads() == 1;
    int previous = 0;
    if (use_team)
    {
        previous = mkl_set_num_threads_local(workers);
    }
#endif
    LapackConnector::herk('U', 'N', n, npoints, 1.0, rows.data(), npoints, 0.0, matrix.values.data(), n);
#if defined(__MKL) && defined(_OPENMP)
    if (use_team)
    {
        mkl_set_num_threads_local(previous);
    }
#endif
}

double column_norm(const ModuleBase::Matrix3& matrix, const int column)
{
    if (column == 0)
    {
        return std::sqrt(matrix.e11 * matrix.e11 + matrix.e21 * matrix.e21 + matrix.e31 * matrix.e31);
    }
    if (column == 1)
    {
        return std::sqrt(matrix.e12 * matrix.e12 + matrix.e22 * matrix.e22 + matrix.e32 * matrix.e32);
    }
    return std::sqrt(matrix.e13 * matrix.e13 + matrix.e23 * matrix.e23 + matrix.e33 * matrix.e33);
}

std::string json_escape(const std::string& input)
{
    std::string output;
    output.reserve(input.size());
    for (const char c: input)
    {
        if (c == '\\' || c == '"')
        {
            output.push_back('\\');
        }
        output.push_back(c);
    }
    return output;
}

std::complex<double> minus_i_to_power(const int l)
{
    switch ((l % 4 + 4) % 4)
    {
    case 0:
        return {1.0, 0.0};
    case 1:
        return {0.0, -1.0};
    case 2:
        return {-1.0, 0.0};
    default:
        return {0.0, 1.0};
    }
}

double interpolate_radial(const RadialTable& radial, const double k_bohr)
{
    if (radial.l < 0 || radial.dk <= 0.0 || radial.values == nullptr || radial.size < 4)
    {
        throw std::invalid_argument("Direct G-sum Coulomb received an invalid auxiliary radial table.");
    }
    const double last_supported = radial.dk * static_cast<double>(radial.size - 4);
    if (k_bohr < -1.0e-14 || k_bohr > last_supported + 1.0e-12)
    {
        throw std::out_of_range("Direct G-sum cutoff exceeds the auxiliary reciprocal radial table.");
    }
    const double position = std::max(0.0, k_bohr) / radial.dk;
    const std::size_t iq = static_cast<std::size_t>(position);
    if (iq > radial.size - 4)
    {
        return 0.0;
    }
    const double x0 = position - static_cast<double>(iq);
    const double x1 = 1.0 - x0;
    const double x2 = 2.0 - x0;
    const double x3 = 3.0 - x0;
    return x1 * x2 * (radial.values[iq] * x3 + radial.values[iq + 3] * x0) / 6.0
           + x0 * x3 * (radial.values[iq + 1] * x2 - radial.values[iq + 2] * x1) / 2.0;
}

double associated_legendre(const int l, const int m, const double x)
{
    double pmm = 1.0;
    if (m > 0)
    {
        const double root = std::sqrt(std::max(0.0, 1.0 - x * x));
        double factor = 1.0;
        for (int i = 1; i <= m; ++i)
        {
            pmm *= -factor * root;
            factor += 2.0;
        }
    }
    if (l == m)
    {
        return pmm;
    }
    double pmmp1 = x * static_cast<double>(2 * m + 1) * pmm;
    if (l == m + 1)
    {
        return pmmp1;
    }
    double pll = 0.0;
    for (int ll = m + 2; ll <= l; ++ll)
    {
        pll = (static_cast<double>(2 * ll - 1) * x * pmmp1
               - static_cast<double>(ll + m - 1) * pmm)
              / static_cast<double>(ll - m);
        pmm = pmmp1;
        pmmp1 = pll;
    }
    return pll;
}

std::vector<double> real_spherical_harmonics(const int lmax,
                                              const ModuleBase::Vector3<double>& vector)
{
    if (lmax < 0 || lmax > 30)
    {
        throw std::invalid_argument("Direct G-sum Coulomb supports auxiliary angular momentum 0 <= l <= 30.");
    }
    const double radius = vector.norm();
    if (radius <= 1.0e-14)
    {
        throw std::invalid_argument("Real spherical harmonics require non-zero momentum.");
    }
    const double cos_theta = std::max(-1.0, std::min(1.0, vector.z / radius));
    const double phi = std::atan2(vector.y, vector.x);
    std::vector<double> result(static_cast<std::size_t>((lmax + 1) * (lmax + 1)), 0.0);
    for (int l = 0; l <= lmax; ++l)
    {
        const double norm0 = std::sqrt(static_cast<double>(2 * l + 1) / ModuleBase::FOUR_PI);
        result[static_cast<std::size_t>(l * l)] = norm0 * associated_legendre(l, 0, cos_theta);
        for (int m = 1; m <= l; ++m)
        {
            const double log_ratio = std::lgamma(static_cast<double>(l - m + 1))
                                     - std::lgamma(static_cast<double>(l + m + 1));
            const double norm = std::sqrt(2.0 * static_cast<double>(2 * l + 1) / ModuleBase::FOUR_PI
                                          * std::exp(log_ratio));
            const double radial = associated_legendre(l, m, cos_theta);
            result[static_cast<std::size_t>(l * l + 2 * m - 1)] = norm * radial * std::cos(m * phi);
            result[static_cast<std::size_t>(l * l + 2 * m)] = norm * radial * std::sin(m * phi);
        }
    }
    return result;
}
} // namespace

ModuleBase::Vector3<double> cartesian_to_direct(
    const ModuleBase::Matrix3& reciprocal,
    const ModuleBase::Vector3<double>& cartesian)
{
    if (std::abs(reciprocal.Det()) <= 1.0e-14)
    {
        throw std::invalid_argument("Direct G-sum Coulomb received a singular reciprocal lattice.");
    }
    return cartesian * reciprocal.Inverse();
}

std::vector<ReciprocalPoint> enumerate_reciprocal_points(
    const ModuleBase::Matrix3& reciprocal,
    const ModuleBase::Vector3<double>& q_direct,
    const double tpiba,
    const double ecut_ry)
{
    if (!std::isfinite(tpiba) || tpiba <= 0.0)
    {
        throw std::invalid_argument("Direct G-sum Coulomb requires positive tpiba.");
    }
    if (!std::isfinite(ecut_ry) || ecut_ry <= 0.0)
    {
        throw std::invalid_argument("Direct G-sum Coulomb requires a positive reciprocal cutoff.");
    }
    if (std::abs(reciprocal.Det()) <= std::numeric_limits<double>::epsilon())
    {
        throw std::invalid_argument("Direct G-sum Coulomb received a singular reciprocal lattice.");
    }

    const double cart_radius = std::sqrt(ecut_ry) / tpiba;
    const ModuleBase::Matrix3 inverse = reciprocal.Inverse();
    std::array<int, 3> lower{};
    std::array<int, 3> upper{};
    for (int axis = 0; axis < 3; ++axis)
    {
        const double direct_bound = cart_radius * column_norm(inverse, axis);
        lower[static_cast<std::size_t>(axis)]
            = static_cast<int>(std::ceil(-direct_bound - q_direct[axis] - 1.0e-12));
        upper[static_cast<std::size_t>(axis)]
            = static_cast<int>(std::floor(direct_bound - q_direct[axis] + 1.0e-12));
    }

    std::vector<ReciprocalPoint> result;
    for (int i = lower[0]; i <= upper[0]; ++i)
    {
        for (int j = lower[1]; j <= upper[1]; ++j)
        {
            for (int k = lower[2]; k <= upper[2]; ++k)
            {
                const ModuleBase::Vector3<double> qg_direct(q_direct.x + i,
                                                            q_direct.y + j,
                                                            q_direct.z + k);
                const ModuleBase::Vector3<double> qg_cart = qg_direct * reciprocal;
                const double energy_ry = qg_cart.norm2() * tpiba * tpiba;
                if (energy_ry <= ecut_ry + 1.0e-12)
                {
                    result.push_back({{i, j, k}, qg_cart, std::sqrt(std::max(0.0, energy_ry))});
                }
            }
        }
    }
    std::sort(result.begin(), result.end(), [](const ReciprocalPoint& lhs, const ReciprocalPoint& rhs) {
        const double lhs_norm = lhs.q_plus_g_cart.norm2();
        const double rhs_norm = rhs.q_plus_g_cart.norm2();
        if (std::abs(lhs_norm - rhs_norm) > 1.0e-14)
        {
            return lhs_norm < rhs_norm;
        }
        return lhs.g_direct < rhs.g_direct;
    });
    return result;
}

std::vector<QuadratureNode> gauss_legendre_interval(const int order,
                                                    const double lower_bohr,
                                                    const double upper_bohr)
{
    if (order <= 0 || !std::isfinite(lower_bohr) || !std::isfinite(upper_bohr)
        || !(lower_bohr < upper_bohr))
    {
        throw std::invalid_argument("Direct mixed-2D Coulomb received an invalid quadrature interval.");
    }
    const double midpoint = 0.5 * (lower_bohr + upper_bohr);
    const double half_width = 0.5 * (upper_bohr - lower_bohr);
    std::vector<QuadratureNode> result(static_cast<std::size_t>(order));
    const int half_order = (order + 1) / 2;
    for (int i = 0; i < half_order; ++i)
    {
        double root = std::cos(ModuleBase::PI * (static_cast<double>(i) + 0.75)
                               / (static_cast<double>(order) + 0.5));
        double derivative = 0.0;
        for (int iteration = 0; iteration < 100; ++iteration)
        {
            double pnm2 = 1.0;
            double pnm1 = root;
            for (int n = 2; n <= order; ++n)
            {
                const double pn = ((2.0 * n - 1.0) * root * pnm1 - (n - 1.0) * pnm2)
                                  / static_cast<double>(n);
                pnm2 = pnm1;
                pnm1 = pn;
            }
            const double pn = order == 1 ? root : pnm1;
            const double pnm1_final = order == 1 ? 1.0 : pnm2;
            derivative = static_cast<double>(order) * (root * pn - pnm1_final)
                         / (root * root - 1.0);
            const double update = pn / derivative;
            root -= update;
            if (std::abs(update) < 4.0 * std::numeric_limits<double>::epsilon())
            {
                break;
            }
        }
        const double weight = 2.0 / ((1.0 - root * root) * derivative * derivative);
        const int left = i;
        const int right = order - 1 - i;
        result[static_cast<std::size_t>(left)] = {midpoint - half_width * root, half_width * weight};
        result[static_cast<std::size_t>(right)] = {midpoint + half_width * root, half_width * weight};
    }
    return result;
}

std::vector<ReciprocalLine2D> enumerate_reciprocal_lines(
    const ModuleBase::Matrix3& reciprocal,
    const ModuleBase::Vector3<double>& q_direct,
    const double tpiba,
    const double ecut_ry)
{
    if (!std::isfinite(tpiba) || tpiba <= 0.0 || !std::isfinite(ecut_ry) || ecut_ry <= 0.0)
    {
        throw std::invalid_argument("Direct mixed-2D Coulomb requires positive tpiba and cutoff.");
    }
    if (std::abs(q_direct.z) > 1.0e-12)
    {
        throw std::invalid_argument("Direct mixed-2D Coulomb requires qz=0.");
    }
    if (std::abs(reciprocal.Det()) <= std::numeric_limits<double>::epsilon())
    {
        throw std::invalid_argument("Direct mixed-2D Coulomb received a singular reciprocal lattice.");
    }

    const double cart_radius = std::sqrt(ecut_ry) / tpiba;
    const ModuleBase::Matrix3 inverse = reciprocal.Inverse();
    std::array<int, 2> lower{};
    std::array<int, 2> upper{};
    for (int axis = 0; axis < 2; ++axis)
    {
        const double direct_bound = cart_radius * column_norm(inverse, axis);
        lower[static_cast<std::size_t>(axis)]
            = static_cast<int>(std::ceil(-direct_bound - q_direct[axis] - 1.0e-12));
        upper[static_cast<std::size_t>(axis)]
            = static_cast<int>(std::floor(direct_bound - q_direct[axis] + 1.0e-12));
    }

    std::vector<ReciprocalLine2D> result;
    for (int i = lower[0]; i <= upper[0]; ++i)
    {
        for (int j = lower[1]; j <= upper[1]; ++j)
        {
            const ModuleBase::Vector3<double> qg_direct(q_direct.x + i, q_direct.y + j, 0.0);
            ModuleBase::Vector3<double> qg_cart = qg_direct * reciprocal;
            if (std::abs(qg_cart.z) > 1.0e-10)
            {
                throw std::invalid_argument(
                    "Direct mixed-2D Coulomb currently requires the reciprocal slab plane to be xy.");
            }
            qg_cart.z = 0.0;
            const double k_parallel_sq = qg_cart.norm2() * tpiba * tpiba;
            if (k_parallel_sq < ecut_ry - 1.0e-14)
            {
                result.push_back({{i, j},
                                  qg_cart,
                                  std::sqrt(std::max(0.0, k_parallel_sq)),
                                  std::sqrt(std::max(0.0, ecut_ry - k_parallel_sq))});
            }
        }
    }
    std::sort(result.begin(), result.end(), [](const ReciprocalLine2D& lhs, const ReciprocalLine2D& rhs) {
        if (std::abs(lhs.k_parallel_bohr - rhs.k_parallel_bohr) > 1.0e-14)
        {
            return lhs.k_parallel_bohr < rhs.k_parallel_bohr;
        }
        return lhs.g_direct < rhs.g_direct;
    });
    return result;
}

std::vector<MixedFourierPoint> expand_mixed_fourier_points(
    const std::vector<ReciprocalLine2D>& lines,
    const double tpiba,
    const int kz_order)
{
    if (!std::isfinite(tpiba) || tpiba <= 0.0 || kz_order <= 0)
    {
        throw std::invalid_argument("Direct mixed-2D Coulomb received invalid kz quadrature settings.");
    }
    std::vector<MixedFourierPoint> result;
    result.reserve(lines.size() * static_cast<std::size_t>(kz_order));
    for (const auto& line: lines)
    {
        if (line.k_parallel_bohr <= 1.0e-14)
        {
            throw std::invalid_argument(
                "Direct mixed-2D regular quadrature requires separate treatment of the Gamma G_parallel=0 line.");
        }
        const double theta_max = std::atan(line.kz_max_bohr / line.k_parallel_bohr);
        const auto quadrature = gauss_legendre_interval(kz_order, -theta_max, theta_max);
        for (const auto& node: quadrature)
        {
            const double tangent = std::tan(node.coordinate_bohr);
            const double kz_bohr = line.k_parallel_bohr * tangent;
            const double jacobian = line.k_parallel_bohr * (1.0 + tangent * tangent);
            ModuleBase::Vector3<double> k_cart = line.q_plus_g_parallel_cart;
            k_cart.z = kz_bohr / tpiba;
            const double k_bohr = line.k_parallel_bohr * std::sqrt(1.0 + tangent * tangent);
            result.push_back({{{line.g_direct[0], line.g_direct[1], 0}, k_cart, k_bohr},
                              node.weight_bohr * jacobian});
        }
    }
    return result;
}

std::vector<InPlaneQuadraturePoint> gamma_plane_quadrature(
    const ModuleBase::Matrix3& reciprocal,
    const double tpiba,
    const std::array<int, 3>& nmp,
    const int plane_order,
    const double massidda_chi)
{
    if (!std::isfinite(tpiba) || tpiba <= 0.0 || nmp[0] <= 0 || nmp[1] <= 0
        || nmp[2] != 1 || plane_order <= 0 || plane_order % 2 != 0
        || !std::isfinite(massidda_chi) || massidda_chi <= 0.0)
    {
        throw std::invalid_argument(
            "Direct mixed-2D Gamma quadrature requires a positive even plane order, "
            "a 2D mesh, and positive Massidda chi.");
    }
    if (std::abs(reciprocal.Det()) <= std::numeric_limits<double>::epsilon())
    {
        throw std::invalid_argument("Direct mixed-2D Gamma quadrature received a singular lattice.");
    }

    const double half_u = 0.5 / static_cast<double>(nmp[0]);
    const double half_v = 0.5 / static_cast<double>(nmp[1]);
    const auto u_nodes = gauss_legendre_interval(plane_order, -half_u, half_u);
    const auto v_nodes = gauss_legendre_interval(plane_order, -half_v, half_v);
    std::vector<InPlaneQuadraturePoint> result;
    result.reserve(static_cast<std::size_t>(plane_order * plane_order));
    double inverse_q_average = 0.0;
    for (const auto& u: u_nodes)
    {
        for (const auto& v: v_nodes)
        {
            ModuleBase::Vector3<double> q_cart
                = ModuleBase::Vector3<double>(u.coordinate_bohr, v.coordinate_bohr, 0.0)
                  * reciprocal;
            if (std::abs(q_cart.z) > 1.0e-10)
            {
                throw std::invalid_argument(
                    "Direct mixed-2D Gamma quadrature requires the reciprocal slab plane to be xy.");
            }
            q_cart.z = 0.0;
            const double q_bohr = q_cart.norm() * tpiba;
            if (q_bohr <= 1.0e-14)
            {
                throw std::invalid_argument(
                    "Direct mixed-2D Gamma quadrature contains q=0; use an even plane order.");
            }
            const double weight = u.weight_bohr * v.weight_bohr
                                  * static_cast<double>(nmp[0] * nmp[1]);
            result.push_back({q_cart, q_bohr, weight});
            inverse_q_average += weight / q_bohr;
        }
    }

    // Uniformly rescale the mesh-cell quadrature so that its leading 1/q
    // average is exactly the same Massidda value used by the Ewald route.
    // The weights stay positive, hence the resulting Gamma contribution can
    // still be accumulated as a positive Gram matrix.
    const double scale = inverse_q_average / massidda_chi;
    if (!std::isfinite(scale) || scale <= 0.0)
    {
        throw std::runtime_error("Direct mixed-2D Gamma quadrature produced an invalid scale.");
    }
    for (auto& point: result)
    {
        point.q_parallel_cart = point.q_parallel_cart * scale;
        point.q_bohr *= scale;
    }
    return result;
}

std::vector<MixedFourierPoint> expand_gamma_zero_line(
    const std::vector<InPlaneQuadraturePoint>& plane_points,
    const double tpiba,
    const double ecut_ry,
    const int kz_order)
{
    if (plane_points.empty() || !std::isfinite(tpiba) || tpiba <= 0.0
        || !std::isfinite(ecut_ry) || ecut_ry <= 0.0 || kz_order <= 0)
    {
        throw std::invalid_argument("Direct mixed-2D Gamma expansion received invalid settings.");
    }
    std::vector<MixedFourierPoint> result;
    result.reserve(plane_points.size() * static_cast<std::size_t>(kz_order));
    for (const auto& plane: plane_points)
    {
        if (!std::isfinite(plane.q_bohr) || plane.q_bohr <= 1.0e-14
            || !std::isfinite(plane.weight) || plane.weight <= 0.0
            || plane.q_bohr * plane.q_bohr >= ecut_ry)
        {
            throw std::invalid_argument(
                "Direct mixed-2D Gamma plane point is invalid or outside the reciprocal cutoff.");
        }
        const double kz_max_bohr = std::sqrt(ecut_ry - plane.q_bohr * plane.q_bohr);
        const double theta_max = std::atan(kz_max_bohr / plane.q_bohr);
        const auto quadrature = gauss_legendre_interval(kz_order, -theta_max, theta_max);
        for (const auto& node: quadrature)
        {
            const double tangent = std::tan(node.coordinate_bohr);
            const double kz_bohr = plane.q_bohr * tangent;
            const double jacobian = plane.q_bohr * (1.0 + tangent * tangent);
            ModuleBase::Vector3<double> k_cart = plane.q_parallel_cart;
            k_cart.z = kz_bohr / tpiba;
            const double k_bohr = plane.q_bohr * std::sqrt(1.0 + tangent * tangent);
            result.push_back({{{0, 0, 0}, k_cart, k_bohr},
                              plane.weight * node.weight_bohr * jacobian});
        }
    }
    return result;
}

std::vector<std::complex<double>> fourier_coefficients(
    const std::vector<BasisFunction>& basis,
    const ReciprocalPoint& point,
    const double omega)
{
    if (!std::isfinite(omega) || omega <= 0.0)
    {
        throw std::invalid_argument("Direct G-sum Coulomb requires a positive cell volume.");
    }
    int lmax = 0;
    for (const BasisFunction& function: basis)
    {
        if (function.radial.l < 0 || function.m < 0 || function.m > 2 * function.radial.l)
        {
            throw std::invalid_argument("Direct G-sum Coulomb received an invalid auxiliary angular index.");
        }
        lmax = std::max(lmax, function.radial.l);
    }

    std::vector<double> harmonics(static_cast<std::size_t>((lmax + 1) * (lmax + 1)), 0.0);
    const bool zero_momentum = point.k_bohr <= 1.0e-14;
    if (zero_momentum)
    {
        harmonics[0] = ModuleBase::SQRT_INVERSE_FOUR_PI;
    }
    else
    {
        harmonics = real_spherical_harmonics(lmax, point.q_plus_g_cart);
    }

    const double normalization = std::sqrt(std::pow(ModuleBase::TWO_PI, 3) / omega);
    std::vector<std::complex<double>> coefficients(basis.size(), {0.0, 0.0});
    for (std::size_t i = 0; i < basis.size(); ++i)
    {
        const BasisFunction& function = basis[i];
        if (zero_momentum && function.radial.l != 0)
        {
            continue;
        }
        const double radial_value = interpolate_radial(function.radial, point.k_bohr);
        const std::size_t lm = static_cast<std::size_t>(function.radial.l * function.radial.l + function.m);
        const double phase_arg = -ModuleBase::TWO_PI * (point.q_plus_g_cart * function.tau);
        const std::complex<double> center_phase(std::cos(phase_arg), std::sin(phase_arg));
        coefficients[i] = normalization * minus_i_to_power(function.radial.l) * harmonics[lm]
                          * radial_value * center_phase;
    }
    return coefficients;
}

Result build_coulomb_matrix(const std::vector<BasisFunction>& basis,
                            const std::vector<ReciprocalPoint>& points,
                            const double omega,
                            const double alpha,
                            const double chi,
                            const bool is_gamma)
{
    const auto start = std::chrono::steady_clock::now();
    if (basis.empty())
    {
        throw std::invalid_argument("Direct G-sum Coulomb requires a non-empty auxiliary basis.");
    }
    if (!std::isfinite(alpha) || alpha < 0.0)
    {
        throw std::invalid_argument("Direct G-sum Coulomb requires a non-negative Fock alpha.");
    }
    if (!std::isfinite(chi) || chi < 0.0)
    {
        throw std::invalid_argument(
            "Direct G-sum Coulomb requires a non-negative finite singular correction.");
    }

    const std::size_t dimension = basis.size();
    std::vector<bool> index_seen(dimension, false);
    for (const BasisFunction& function: basis)
    {
        if (function.global_index >= dimension || index_seen[function.global_index])
        {
            throw std::invalid_argument("Direct G-sum auxiliary indices must be a contiguous permutation.");
        }
        index_seen[function.global_index] = true;
    }

    std::vector<const ReciprocalPoint*> regular_points;
    regular_points.reserve(points.size());
    bool zero_found = false;
    for (const ReciprocalPoint& point: points)
    {
        const bool gamma_integer_zero = is_gamma
                                        && point.g_direct == std::array<int, 3>{0, 0, 0};
        if (gamma_integer_zero || point.k_bohr <= 1.0e-14)
        {
            zero_found = true;
        }
        else
        {
            regular_points.push_back(&point);
        }
    }
    if (zero_found && !is_gamma)
    {
        throw std::invalid_argument("A non-Gamma direct G-sum set contains zero momentum.");
    }

    Result result;
    result.matrix.dimension = dimension;
    result.matrix.values.assign(dimension * dimension, {0.0, 0.0});
    result.regular_g_count = regular_points.size();

    if (!regular_points.empty() && alpha > 0.0)
    {
        const std::size_t ng = regular_points.size();
        if (dimension > static_cast<std::size_t>(std::numeric_limits<int>::max())
            || ng > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        {
            throw std::overflow_error("Direct G-sum matrix dimensions exceed the BLAS integer range.");
        }
        std::vector<std::complex<double>> gram_rows(dimension * ng, {0.0, 0.0});
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (std::size_t ig = 0; ig < ng; ++ig)
        {
            const ReciprocalPoint& point = *regular_points[ig];
            const auto rho = fourier_coefficients(basis, point, omega);
            const double scale = std::sqrt(alpha * ModuleBase::FOUR_PI
                                           / (point.k_bohr * point.k_bohr));
            for (std::size_t ib = 0; ib < basis.size(); ++ib)
            {
                gram_rows[basis[ib].global_index * ng + ig] = scale * std::conj(rho[ib]);
            }
        }
        contract_gram_rows(gram_rows, static_cast<int>(ng), result.matrix);
        for (std::size_t row = 0; row < dimension; ++row)
        {
            result.matrix(row, row) = {result.matrix(row, row).real(), 0.0};
            for (std::size_t column = row + 1; column < dimension; ++column)
            {
                result.matrix(column, row) = std::conj(result.matrix(row, column));
            }
        }
    }

    if (is_gamma && chi != 0.0 && alpha != 0.0)
    {
        // Singular_Value returns chi before the Coulomb 4*pi prefactor.
        const ReciprocalPoint zero{{0, 0, 0}, ModuleBase::Vector3<double>(), 0.0};
        const auto rho0 = fourier_coefficients(basis, zero, omega);
        for (std::size_t mu = 0; mu < basis.size(); ++mu)
        {
            for (std::size_t nu = 0; nu < basis.size(); ++nu)
            {
                result.matrix(basis[mu].global_index, basis[nu].global_index)
                    += alpha * ModuleBase::FOUR_PI * chi * std::conj(rho0[mu]) * rho0[nu];
            }
        }
    }

    for (std::size_t row = 0; row < dimension; ++row)
    {
        for (std::size_t column = 0; column < dimension; ++column)
        {
            result.hermitian_residual
                = std::max(result.hermitian_residual,
                           std::abs(result.matrix(row, column) - std::conj(result.matrix(column, row))));
        }
    }
    result.elapsed_seconds
        = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return result;
}

Result build_gram_matrix(const std::vector<BasisFunction>& basis,
                               const std::vector<MixedFourierPoint>& points,
                               const double omega,
                               const double lz_bohr,
                               const double alpha)
{
    const auto start = std::chrono::steady_clock::now();
    if (basis.empty() || points.empty())
    {
        throw std::invalid_argument("Direct mixed-2D Coulomb requires basis functions and quadrature points.");
    }
    if (!std::isfinite(omega) || omega <= 0.0 || !std::isfinite(lz_bohr) || lz_bohr <= 0.0
        || !std::isfinite(alpha) || alpha <= 0.0)
    {
        throw std::invalid_argument("Direct mixed-2D Coulomb received invalid normalization parameters.");
    }

    const std::size_t dimension = basis.size();
    std::vector<bool> index_seen(dimension, false);
    for (const BasisFunction& function: basis)
    {
        if (function.global_index >= dimension || index_seen[function.global_index])
        {
            throw std::invalid_argument("Direct mixed-2D auxiliary indices must be a contiguous permutation.");
        }
        index_seen[function.global_index] = true;
    }
    if (dimension > static_cast<std::size_t>(std::numeric_limits<int>::max())
        || points.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    {
        throw std::overflow_error("Direct mixed-2D matrix dimensions exceed the BLAS integer range.");
    }

    Result result;
    result.matrix.dimension = dimension;
    result.matrix.values.assign(dimension * dimension, {0.0, 0.0});
    result.regular_g_count = points.size();
    const std::size_t npoints = points.size();
    std::vector<std::complex<double>> gram_rows(dimension * npoints, {0.0, 0.0});
    for (std::size_t ipoint = 0; ipoint < npoints; ++ipoint)
    {
        const auto& mixed_point = points[ipoint];
        if (mixed_point.point.k_bohr <= 1.0e-14 || mixed_point.kz_weight_bohr <= 0.0)
        {
            throw std::invalid_argument(
                "Direct mixed-2D regular quadrature cannot contain the Gamma singular point.");
        }
        const auto rho = fourier_coefficients(basis, mixed_point.point, omega);
        const double continuum_weight = mixed_point.kz_weight_bohr * lz_bohr / ModuleBase::TWO_PI;
        const double scale = std::sqrt(alpha * ModuleBase::FOUR_PI * continuum_weight
                                       / (mixed_point.point.k_bohr * mixed_point.point.k_bohr));
        for (std::size_t ib = 0; ib < basis.size(); ++ib)
        {
            gram_rows[basis[ib].global_index * npoints + ipoint] = scale * std::conj(rho[ib]);
        }
    }
    contract_gram_rows(gram_rows, static_cast<int>(npoints), result.matrix);
    for (std::size_t row = 0; row < dimension; ++row)
    {
        result.matrix(row, row) = {result.matrix(row, row).real(), 0.0};
        for (std::size_t column = row + 1; column < dimension; ++column)
        {
            result.matrix(column, row) = std::conj(result.matrix(row, column));
        }
    }
    for (std::size_t row = 0; row < dimension; ++row)
    {
        for (std::size_t column = 0; column < dimension; ++column)
        {
            result.hermitian_residual
                = std::max(result.hermitian_residual,
                           std::abs(result.matrix(row, column) - std::conj(result.matrix(column, row))));
        }
    }
    result.elapsed_seconds
        = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return result;
}

void add_gamma_zero_line_exact(Result& result,
                               const std::vector<BasisFunction>& basis,
                               const double omega,
                               const double lz_bohr,
                               const double tpiba,
                               const double ecut_ry,
                               const double alpha,
                               const double chi,
                               const int kz_order)
{
    const auto start = std::chrono::steady_clock::now();
    const std::size_t dimension = basis.size();
    if (dimension == 0 || result.matrix.dimension != dimension
        || result.matrix.values.size() != dimension * dimension)
    {
        throw std::invalid_argument(
            "Direct mixed-2D exact Gamma G_parallel=0 line requires a matching dense matrix.");
    }
    if (!std::isfinite(omega) || omega <= 0.0 || !std::isfinite(lz_bohr) || lz_bohr <= 0.0
        || !std::isfinite(tpiba) || tpiba <= 0.0 || !std::isfinite(ecut_ry) || ecut_ry <= 0.0
        || !std::isfinite(alpha) || alpha <= 0.0 || !std::isfinite(chi) || chi <= 0.0
        || kz_order <= 0)
    {
        throw std::invalid_argument(
            "Direct mixed-2D exact Gamma G_parallel=0 line received invalid parameters.");
    }

    // 1. Exact q_parallel -> 0 singular monopole term: alpha * 2*pi*Lz*chi * rho0* rho0^T
    const ReciprocalPoint gamma_zero{{0, 0, 0}, ModuleBase::Vector3<double>(0.0, 0.0, 0.0), 0.0};
    const auto rho0_raw = fourier_coefficients(basis, gamma_zero, omega);
    std::vector<std::complex<double>> rho0(dimension, {0.0, 0.0});
    for (std::size_t ib = 0; ib < dimension; ++ib)
    {
        rho0[basis[ib].global_index] = rho0_raw[ib];
    }

    const double singular_prefactor = alpha * ModuleBase::TWO_PI * lz_bohr * chi;
    for (std::size_t row = 0; row < dimension; ++row)
    {
        const auto r0_conj = std::conj(rho0[row]);
        if (r0_conj == std::complex<double>(0.0, 0.0))
        {
            continue;
        }
        for (std::size_t col = row; col < dimension; ++col)
        {
            result.matrix(row, col) += singular_prefactor * r0_conj * rho0[col];
        }
    }

    // 2. Exact regular G_parallel = 0, kz != 0 line integral at exact q_parallel = 0:
    //    alpha * 2*Lz * int_0^{kz_max} (dkz / kz^2) *
    //        [ rho*(0,+kz) rho(0,+kz) + rho*(0,-kz) rho(0,-kz) - 2 rho0* rho0 ]
    //    Pairing +kz and -kz cancels the odd O(1/kz) term identically, keeping the
    //    integrand smooth at kz -> 0 and strictly zero for all m != 0 (preserving C3).
    const double kz_max = std::sqrt(ecut_ry);
    const int sub_order = std::max(kz_order, 64);
    std::vector<std::pair<double, double>> intervals;
    if (kz_max <= 1.0)
    {
        intervals.push_back({0.0, kz_max});
    }
    else if (kz_max <= 4.0)
    {
        intervals.push_back({0.0, 1.0});
        intervals.push_back({1.0, kz_max});
    }
    else
    {
        intervals.push_back({0.0, 1.0});
        intervals.push_back({1.0, 4.0});
        intervals.push_back({4.0, kz_max});
    }

    std::vector<QuadratureNode> kz_nodes;
    for (const auto& interval: intervals)
    {
        auto nodes = gauss_legendre_interval(sub_order, interval.first, interval.second);
        kz_nodes.insert(kz_nodes.end(), nodes.begin(), nodes.end());
    }

    std::vector<std::complex<double>> rho_pos(dimension, {0.0, 0.0});
    std::vector<std::complex<double>> rho_neg(dimension, {0.0, 0.0});
    for (const auto& node: kz_nodes)
    {
        const double kz = node.coordinate_bohr;
        const double w_kz = alpha * 2.0 * lz_bohr * node.weight_bohr / (kz * kz);
        const ReciprocalPoint pt_pos{
            {0, 0, 0}, ModuleBase::Vector3<double>(0.0, 0.0, kz / tpiba), kz};
        const ReciprocalPoint pt_neg{
            {0, 0, 0}, ModuleBase::Vector3<double>(0.0, 0.0, -kz / tpiba), kz};
        const auto pos_raw = fourier_coefficients(basis, pt_pos, omega);
        const auto neg_raw = fourier_coefficients(basis, pt_neg, omega);
        for (std::size_t ib = 0; ib < dimension; ++ib)
        {
            const std::size_t gidx = basis[ib].global_index;
            rho_pos[gidx] = pos_raw[ib];
            rho_neg[gidx] = neg_raw[ib];
        }
        for (std::size_t row = 0; row < dimension; ++row)
        {
            const auto rp_r = std::conj(rho_pos[row]);
            const auto rn_r = std::conj(rho_neg[row]);
            const auto r0_r = std::conj(rho0[row]);
            if (rp_r == std::complex<double>(0.0, 0.0)
                && rn_r == std::complex<double>(0.0, 0.0)
                && r0_r == std::complex<double>(0.0, 0.0))
            {
                continue;
            }
            for (std::size_t col = row; col < dimension; ++col)
            {
                result.matrix(row, col)
                    += w_kz * (rp_r * rho_pos[col] + rn_r * rho_neg[col] - 2.0 * r0_r * rho0[col]);
            }
        }
    }

    result.hermitian_residual = 0.0;
    for (std::size_t row = 0; row < dimension; ++row)
    {
        result.matrix(row, row) = {result.matrix(row, row).real(), 0.0};
        for (std::size_t col = row + 1; col < dimension; ++col)
        {
            result.matrix(col, row) = std::conj(result.matrix(row, col));
            result.hermitian_residual
                = std::max(result.hermitian_residual,
                           std::abs(result.matrix(row, col) - std::conj(result.matrix(col, row))));
        }
    }
    result.regular_g_count += 2 * kz_nodes.size();
    result.elapsed_seconds
        += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

std::vector<OutputQPoint> select_output_q_points(
    const ModuleBase::Matrix3& reciprocal,
    const std::vector<std::map<int, ModuleBase::Vector3<double>>>& kstars,
    const std::vector<ModuleBase::Vector3<double>>& kvec_d,
    const std::vector<ModuleBase::Vector3<double>>& kvec_c,
    const std::vector<ModuleBase::Vector3<double>>& kvec_c_full,
    const int nks_active,
    const int nks_full)
{
    if (nks_full <= 0)
    {
        throw std::invalid_argument("Direct Coulomb q-point selection requires positive nks_full.");
    }

    std::vector<OutputQPoint> q_outputs;
    if (!kstars.empty())
    {
        q_outputs.reserve(kstars.size());
        for (std::size_t ibz = 0; ibz < kstars.size(); ++ibz)
        {
            const auto identity = kstars[ibz].find(0);
            if (identity == kstars[ibz].end())
            {
                throw std::runtime_error(
                    "Direct Coulomb could not find the identity member of an IBZ q-star.");
            }
            const auto q_direct = identity->second;
            q_outputs.push_back({static_cast<int>(ibz), -1, q_direct, q_direct * reciprocal});
        }
        return q_outputs;
    }

    if (nks_active > 0 && nks_active < nks_full)
    {
        if (static_cast<int>(kvec_d.size()) < nks_active
            || static_cast<int>(kvec_c.size()) < nks_active)
        {
            throw std::runtime_error(
                "Direct Coulomb symmetry-reduced output requires populated kvec_d and kvec_c.");
        }
        q_outputs.reserve(static_cast<std::size_t>(nks_active));
        for (int iq = 0; iq < nks_active; ++iq)
        {
            q_outputs.push_back({iq, -1, kvec_d[iq], kvec_c[iq]});
        }
        return q_outputs;
    }

    if (nks_active == nks_full
        && static_cast<int>(kvec_d.size()) >= nks_active
        && static_cast<int>(kvec_c.size()) >= nks_active)
    {
        q_outputs.reserve(static_cast<std::size_t>(nks_active));
        for (int iq = 0; iq < nks_active; ++iq)
        {
            q_outputs.push_back({iq, iq, kvec_d[iq], kvec_c[iq]});
        }
        return q_outputs;
    }

    if (static_cast<int>(kvec_c_full.size()) != nks_full)
    {
        throw std::runtime_error(
            "Direct Coulomb fallback requires a complete full-q Cartesian mesh.");
    }
    q_outputs.reserve(static_cast<std::size_t>(nks_full));
    for (int iq = 0; iq < nks_full; ++iq)
    {
        const auto q_cart = kvec_c_full[iq];
        q_outputs.push_back({iq, iq, cartesian_to_direct(reciprocal, q_cart), q_cart});
    }
    return q_outputs;
}

std::vector<std::size_t> atom_global_indices(
    const std::vector<int>& atom_types,
    const std::vector<std::vector<std::size_t>>& type_traversal_to_local)
{
    std::vector<std::size_t> result;
    std::size_t offset = 0;
    for (const int type: atom_types)
    {
        if (type < 0 || static_cast<std::size_t>(type) >= type_traversal_to_local.size())
        {
            throw std::invalid_argument("Direct G-sum Coulomb received an invalid atom type.");
        }
        const auto& permutation = type_traversal_to_local[static_cast<std::size_t>(type)];
        std::vector<bool> seen(permutation.size(), false);
        for (const std::size_t local: permutation)
        {
            if (local >= permutation.size() || seen[local])
            {
                throw std::invalid_argument(
                    "Direct G-sum Coulomb type-local auxiliary ordering is not bijective.");
            }
            seen[local] = true;
            result.push_back(offset + local);
        }
        offset += permutation.size();
    }
    return result;
}

void write_matrix_market(const DenseMatrix& matrix, const std::string& path)
{
    if (matrix.dimension == 0 || matrix.values.size() != matrix.dimension * matrix.dimension)
    {
        throw std::invalid_argument("Direct G-sum diagnostic received an invalid dense matrix.");
    }
    std::ofstream stream(path, std::ios::out | std::ios::trunc);
    if (!stream.good())
    {
        throw std::runtime_error("Failed to open direct G-sum MatrixMarket output: " + path);
    }
    stream << "%%MatrixMarket matrix coordinate complex general\n";
    stream << matrix.dimension << ' ' << matrix.dimension << ' '
           << matrix.dimension * matrix.dimension << '\n';
    stream << std::scientific << std::setprecision(17);
    for (std::size_t row = 0; row < matrix.dimension; ++row)
    {
        for (std::size_t column = 0; column < matrix.dimension; ++column)
        {
            const auto value = matrix(row, column);
            stream << row + 1 << ' ' << column + 1 << ' ' << value.real() << ' ' << value.imag() << '\n';
        }
    }
    if (!stream.good())
    {
        throw std::runtime_error("Failed while writing direct G-sum MatrixMarket output: " + path);
    }
}

void write_reader_v1(const DenseMatrix& matrix,
                     const std::vector<int>& atom_naux,
                     const int iq_one_based,
                     const int mpi_rank,
                     const std::string& prefix)
{
    constexpr std::int32_t marker = -20129433;
    constexpr std::int32_t complex_flag = 1;
    static_assert(sizeof(std::complex<double>) == 2 * sizeof(double),
                  "LibRPA v1 Coulomb output expects complex<double> as two doubles.");
    if (matrix.dimension == 0 || matrix.values.size() != matrix.dimension * matrix.dimension)
    {
        throw std::invalid_argument("Direct G-sum reader-v1 output received an invalid dense matrix.");
    }
    if (atom_naux.empty() || iq_one_based <= 0 || mpi_rank < 0 || prefix.empty())
    {
        throw std::invalid_argument("Direct G-sum reader-v1 output received invalid metadata.");
    }
    std::size_t naux = 0;
    for (const int count: atom_naux)
    {
        if (count <= 0)
        {
            throw std::invalid_argument("Direct G-sum reader-v1 output requires positive per-atom sizes.");
        }
        naux += static_cast<std::size_t>(count);
    }
    if (naux != matrix.dimension
        || naux > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())
        || atom_naux.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
    {
        throw std::invalid_argument("Direct G-sum reader-v1 auxiliary dimensions are inconsistent.");
    }

    struct Block
    {
        std::int32_t pair_index = 0;
        std::int64_t offset = 0;
        std::size_t row_begin = 0;
        std::size_t column_begin = 0;
        std::size_t nrows = 0;
        std::size_t ncolumns = 0;
    };
    std::vector<Block> blocks;
    std::size_t row_begin = 0;
    for (std::size_t atom_i = 0; atom_i < atom_naux.size(); ++atom_i)
    {
        std::size_t column_begin = row_begin;
        for (std::size_t atom_j = atom_i; atom_j < atom_naux.size(); ++atom_j)
        {
            const std::size_t pair_index
                = atom_i * atom_naux.size() - atom_i * (atom_i - 1) / 2 + (atom_j - atom_i);
            if (pair_index > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
            {
                throw std::overflow_error("Direct G-sum reader-v1 atom-pair index exceeds int32 range.");
            }
            blocks.push_back({static_cast<std::int32_t>(pair_index),
                              0,
                              row_begin,
                              column_begin,
                              static_cast<std::size_t>(atom_naux[atom_i]),
                              static_cast<std::size_t>(atom_naux[atom_j])});
            column_begin += static_cast<std::size_t>(atom_naux[atom_j]);
        }
        row_begin += static_cast<std::size_t>(atom_naux[atom_i]);
    }
    if (blocks.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
    {
        throw std::overflow_error("Direct G-sum reader-v1 block count exceeds int32 range.");
    }

    const auto checked_add = [](const std::int64_t lhs, const std::size_t values) {
        if (values > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())
                         / sizeof(std::complex<double>))
        {
            throw std::overflow_error("Direct G-sum reader-v1 payload exceeds int64 range.");
        }
        const std::int64_t bytes
            = static_cast<std::int64_t>(values * sizeof(std::complex<double>));
        if (lhs > std::numeric_limits<std::int64_t>::max() - bytes)
        {
            throw std::overflow_error("Direct G-sum reader-v1 file offset exceeds int64 range.");
        }
        return lhs + bytes;
    };
    std::int64_t offset = static_cast<std::int64_t>(6 * sizeof(std::int32_t))
                          + static_cast<std::int64_t>(atom_naux.size() * sizeof(std::int32_t))
                          + static_cast<std::int64_t>(blocks.size())
                                * static_cast<std::int64_t>(sizeof(std::int32_t) + sizeof(std::int64_t));
    for (auto& block: blocks)
    {
        block.offset = offset;
        offset = checked_add(offset, block.nrows * block.ncolumns);
    }

    std::ostringstream name;
    name << prefix << iq_one_based << "_rank" << mpi_rank << ".dat";
    const std::string path = name.str();
    std::ofstream stream(path, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!stream.good())
    {
        throw std::runtime_error("Failed to open direct G-sum reader-v1 output: " + path);
    }
    const auto write = [&stream, &path](const void* data, const std::size_t bytes) {
        stream.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
        if (!stream.good())
        {
            throw std::runtime_error("Failed while writing direct G-sum reader-v1 output: " + path);
        }
    };
    const std::int32_t iq = iq_one_based;
    const std::int32_t naux_i32 = static_cast<std::int32_t>(naux);
    const std::int32_t natoms = static_cast<std::int32_t>(atom_naux.size());
    const std::int32_t nblocks = static_cast<std::int32_t>(blocks.size());
    for (const auto value: {marker, iq, naux_i32, complex_flag, natoms, nblocks})
    {
        write(&value, sizeof(value));
    }
    for (const int count: atom_naux)
    {
        const std::int32_t count_i32 = count;
        write(&count_i32, sizeof(count_i32));
    }
    for (const auto& block: blocks)
    {
        write(&block.pair_index, sizeof(block.pair_index));
        write(&block.offset, sizeof(block.offset));
    }
    for (const auto& block: blocks)
    {
        for (std::size_t row = 0; row < block.nrows; ++row)
        {
            const auto* values = matrix.values.data()
                                 + (block.row_begin + row) * matrix.dimension
                                 + block.column_begin;
            write(values, block.ncolumns * sizeof(std::complex<double>));
        }
    }
}

namespace
{
struct BasisMetadataCheck
{
    int lmax = 0;
};

BasisMetadataCheck validate_basis_permutation(const std::vector<BasisFunction>& basis,
                                              const char* context_label)
{
    if (basis.empty())
    {
        throw std::invalid_argument(std::string(context_label) + " requires a non-empty auxiliary basis.");
    }
    const std::size_t dimension = basis.size();
    std::vector<bool> index_seen(dimension, false);
    int lmax = 0;
    for (const BasisFunction& function: basis)
    {
        if (function.global_index >= dimension || index_seen[function.global_index])
        {
            throw std::invalid_argument(
                std::string(context_label) + " auxiliary indices must be a contiguous permutation.");
        }
        index_seen[function.global_index] = true;
        if (function.radial.l < 0 || function.m < 0 || function.m > 2 * function.radial.l)
        {
            throw std::invalid_argument(
                std::string(context_label) + " received an invalid auxiliary angular index.");
        }
        if (function.radial.dk <= 0.0 || function.radial.values == nullptr || function.radial.size < 4)
        {
            throw std::invalid_argument(
                std::string(context_label) + " received an invalid auxiliary radial table.");
        }
        lmax = std::max(lmax, function.radial.l);
    }
    return {lmax};
}

void validate_radial_cutoff(const std::vector<BasisFunction>& basis, const double max_k_bohr)
{
    for (const BasisFunction& function: basis)
    {
        const double last_supported = function.radial.dk * static_cast<double>(function.radial.size - 4);
        if (max_k_bohr > last_supported + 1.0e-12)
        {
            throw std::out_of_range("Direct G-sum cutoff exceeds the auxiliary reciprocal radial table.");
        }
    }
}

std::vector<const ReciprocalPoint*> extract_regular_points(const std::vector<ReciprocalPoint>& points,
                                                           const bool is_gamma,
                                                           double& max_k_bohr)
{
    std::vector<const ReciprocalPoint*> regular_points;
    regular_points.reserve(points.size());
    bool zero_found = false;
    max_k_bohr = 0.0;
    for (const ReciprocalPoint& point: points)
    {
        const bool gamma_integer_zero
            = is_gamma && point.g_direct == std::array<int, 3>{0, 0, 0};
        if (gamma_integer_zero || point.k_bohr <= 1.0e-14)
        {
            zero_found = true;
        }
        else
        {
            regular_points.push_back(&point);
            max_k_bohr = std::max(max_k_bohr, point.k_bohr);
        }
    }
    if (zero_found && !is_gamma)
    {
        throw std::invalid_argument("A non-Gamma direct G-sum set contains zero momentum.");
    }
    return regular_points;
}

std::vector<QuadratureNode> build_gamma_kz_nodes(const double ecut_ry, const int kz_order)
{
    const double kz_max = std::sqrt(ecut_ry);
    const int sub_order = std::max(kz_order, 64);
    std::vector<std::pair<double, double>> intervals;
    if (kz_max <= 1.0)
    {
        intervals.push_back({0.0, kz_max});
    }
    else if (kz_max <= 4.0)
    {
        intervals.push_back({0.0, 1.0});
        intervals.push_back({1.0, kz_max});
    }
    else
    {
        intervals.push_back({0.0, 1.0});
        intervals.push_back({1.0, 4.0});
        intervals.push_back({4.0, kz_max});
    }

    std::vector<QuadratureNode> kz_nodes;
    for (const auto& interval: intervals)
    {
        auto nodes = gauss_legendre_interval(sub_order, interval.first, interval.second);
        kz_nodes.insert(kz_nodes.end(), nodes.begin(), nodes.end());
    }
    return kz_nodes;
}

std::size_t upper_atom_pair_index(const std::size_t atom_i,
                                  const std::size_t atom_j,
                                  const std::size_t natoms)
{
    const std::size_t strict_prefix = atom_i > 0 ? atom_i * (atom_i - 1) / 2 : 0;
    return atom_i * natoms - strict_prefix + (atom_j - atom_i);
}

std::size_t validate_atom_naux(const std::vector<int>& atom_naux, const std::size_t expected_dimension)
{
    if (atom_naux.empty())
    {
        throw std::invalid_argument("Direct G-sum reader-v1 output received invalid metadata.");
    }
    std::size_t naux = 0;
    for (const int count: atom_naux)
    {
        if (count <= 0)
        {
            throw std::invalid_argument("Direct G-sum reader-v1 output requires positive per-atom sizes.");
        }
        naux += static_cast<std::size_t>(count);
    }
    if (naux != expected_dimension
        || naux > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())
        || atom_naux.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
    {
        throw std::invalid_argument("Direct G-sum reader-v1 auxiliary dimensions are inconsistent.");
    }
    const std::size_t natoms = atom_naux.size();
    const std::size_t npairs = natoms * (natoms + 1) / 2;
    if (npairs > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
    {
        throw std::overflow_error("Direct G-sum reader-v1 block count exceeds int32 range.");
    }
    return naux;
}

void write_metadata_impl(const std::size_t dimension,
                         const std::size_t regular_g_count,
                         const double hermitian_residual,
                         const double elapsed_seconds,
                         const bool include_peak_local_mb,
                         const double peak_local_mb,
                         const Metadata& metadata,
                         const std::string& path)
{
    std::ofstream stream(path, std::ios::out | std::ios::trunc);
    if (!stream.good())
    {
        throw std::runtime_error("Failed to open direct G-sum metadata output: " + path);
    }
    stream << std::scientific << std::setprecision(17);
    stream << "{\n"
           << "  \"iq\": " << metadata.iq << ",\n"
           << "  \"q_direct\": [" << metadata.q_direct.x << ", " << metadata.q_direct.y << ", "
           << metadata.q_direct.z << "],\n"
           << "  \"q_cart\": [" << metadata.q_cart.x << ", " << metadata.q_cart.y << ", "
           << metadata.q_cart.z << "],\n"
           << "  \"ecut_ry\": " << metadata.ecut_ry << ",\n"
           << "  \"alpha\": " << metadata.alpha << ",\n"
           << "  \"chi\": " << metadata.chi << ",\n"
           << "  \"dimension\": " << dimension << ",\n"
           << "  \"regular_g_count\": " << regular_g_count << ",\n"
           << "  \"hermitian_residual\": " << hermitian_residual << ",\n";
    if (include_peak_local_mb)
    {
        stream << "  \"peak_local_mb\": " << peak_local_mb << ",\n";
    }
    stream << "  \"elapsed_seconds\": " << elapsed_seconds << ",\n"
           << "  \"mpi_owner\": " << metadata.mpi_owner << ",\n"
           << "  \"mpi_size\": " << metadata.mpi_size << ",\n"
           << "  \"build_version\": \"" << json_escape(metadata.build_version) << "\"\n"
           << "}\n";
    if (!stream.good())
    {
        throw std::runtime_error("Failed while writing direct G-sum metadata output: " + path);
    }
}

#ifdef __MPI
double spherical_harmonic_lookup(const std::vector<double>& harmonics,
                                 const BasisFunction& function)
{
    const std::size_t lm
        = static_cast<std::size_t>(function.radial.l * function.radial.l + function.m);
    return harmonics[lm];
}

std::complex<double> eval_fourier_coeff_with_harmonics(const BasisFunction& function,
                                                       const ReciprocalPoint& point,
                                                       const double normalization,
                                                       const bool zero_momentum,
                                                       const std::vector<double>& harmonics)
{
    if (zero_momentum && function.radial.l != 0)
    {
        return std::complex<double>(0.0, 0.0);
    }
    const double radial_value = interpolate_radial(function.radial, point.k_bohr);
    const double harmonic_value = zero_momentum ? harmonics[0] : spherical_harmonic_lookup(harmonics, function);
    const double phase_arg = -ModuleBase::TWO_PI * (point.q_plus_g_cart * function.tau);
    const std::complex<double> center_phase(std::cos(phase_arg), std::sin(phase_arg));
    return normalization * minus_i_to_power(function.radial.l) * harmonic_value * radial_value * center_phase;
}

void update_peak_bytes(std::size_t& peak_bytes,
                       const std::vector<std::complex<double>>& primary,
                       const std::vector<std::complex<double>>& secondary)
{
    const std::size_t bytes
        = (primary.capacity() + secondary.capacity()) * sizeof(std::complex<double>);
    peak_bytes = std::max(peak_bytes, bytes);
}

void ensure_distributed_matrix(DistributedMatrix& matrix,
                               const std::size_t dimension,
                               MPI_Comm comm,
                               const int preferred_block_size)
{
    if (dimension == 0
        || dimension > static_cast<std::size_t>(std::numeric_limits<int>::max())
        || preferred_block_size <= 0 || comm == MPI_COMM_NULL)
    {
        throw std::invalid_argument("Direct distributed Coulomb received invalid distribution arguments.");
    }
    const int dim_i = static_cast<int>(dimension);
    bool can_reuse = matrix.desc.blacs_ctxt >= 0 && matrix.dimension == dimension
                     && matrix.desc.get_block_size() == preferred_block_size
                     && matrix.desc.get_global_row_size() == dim_i
                     && matrix.desc.get_global_col_size() == dim_i;
    if (can_reuse)
    {
        const MPI_Comm existing_comm = matrix.desc.comm();
        int cmp = MPI_UNEQUAL;
        if (existing_comm != MPI_COMM_NULL)
        {
            MPI_Comm_compare(existing_comm, comm, &cmp);
        }
        can_reuse = (cmp == MPI_IDENT || cmp == MPI_CONGRUENT);
    }
    if (can_reuse)
    {
        matrix.local_values.assign(
            static_cast<std::size_t>(matrix.desc.get_local_size()),
            std::complex<double>(0.0, 0.0));
        return;
    }
    init_distributed_matrix(matrix, dimension, comm, preferred_block_size);
}

std::vector<const BasisFunction*> collect_local_row_basis(const Parallel_2D& desc,
                                                          const std::vector<BasisFunction>& basis,
                                                          int& lmax_local)
{
    const int nrow = desc.get_row_size();
    std::vector<const BasisFunction*> selected(static_cast<std::size_t>(nrow), nullptr);
    lmax_local = 0;
    for (const BasisFunction& fn: basis)
    {
        const int lrow = desc.global2local_row(fn.global_index);
        if (lrow >= 0)
        {
            selected[static_cast<std::size_t>(lrow)] = &fn;
            lmax_local = std::max(lmax_local, fn.radial.l);
        }
    }
    return selected;
}

std::vector<const BasisFunction*> collect_local_col_basis(const Parallel_2D& desc,
                                                          const std::vector<BasisFunction>& basis,
                                                          int& lmax_local)
{
    const int ncol = desc.get_col_size();
    std::vector<const BasisFunction*> selected(static_cast<std::size_t>(ncol), nullptr);
    lmax_local = 0;
    for (const BasisFunction& fn: basis)
    {
        const int lcol = desc.global2local_col(fn.global_index);
        if (lcol >= 0)
        {
            selected[static_cast<std::size_t>(lcol)] = &fn;
            lmax_local = std::max(lmax_local, fn.radial.l);
        }
    }
    return selected;
}

void evaluate_subset_fourier(const std::vector<const BasisFunction*>& subset,
                             const ReciprocalPoint& point,
                             const double omega,
                             const int lmax,
                             std::vector<std::complex<double>>& out)
{
    out.assign(subset.size(), std::complex<double>(0.0, 0.0));
    if (subset.empty())
    {
        return;
    }
    const bool zero_momentum = point.k_bohr <= 1.0e-14;
    std::vector<double> harmonics;
    if (zero_momentum)
    {
        harmonics.assign(1, ModuleBase::SQRT_INVERSE_FOUR_PI);
    }
    else
    {
        harmonics = real_spherical_harmonics(lmax, point.q_plus_g_cart);
    }
    const double normalization = std::sqrt(std::pow(ModuleBase::TWO_PI, 3) / omega);
    for (std::size_t idx = 0; idx < subset.size(); ++idx)
    {
        out[idx] = eval_fourier_coeff_with_harmonics(
            *subset[idx], point, normalization, zero_momentum, harmonics);
    }
}

void symmetrize_and_measure_hermitian_distributed(DistributedMatrix& matrix,
                                                  MPI_Comm comm,
                                                  double& hermitian_residual_out,
                                                  std::size_t& local_peak_bytes)
{
    const int nrow = matrix.desc.get_row_size();
    const int ncol = matrix.desc.get_col_size();
    const int dim_i = static_cast<int>(matrix.dimension);
    std::vector<std::complex<double>> strict_upper(
        matrix.local_values.size(), std::complex<double>(0.0, 0.0));
    for (int lcol = 0; lcol < ncol; ++lcol)
    {
        const int gcol = matrix.desc.local2global_col(lcol);
        for (int lrow = 0; lrow < nrow; ++lrow)
        {
            const int grow = matrix.desc.local2global_row(lrow);
            const std::size_t idx
                = static_cast<std::size_t>(lcol) * static_cast<std::size_t>(nrow)
                  + static_cast<std::size_t>(lrow);
            if (grow == gcol)
            {
                matrix.local_values[idx] = std::complex<double>(matrix.local_values[idx].real(), 0.0);
            }
            else if (grow > gcol)
            {
                matrix.local_values[idx] = std::complex<double>(0.0, 0.0);
            }
            else
            {
                strict_upper[idx] = matrix.local_values[idx];
            }
        }
    }
    update_peak_bytes(local_peak_bytes, matrix.local_values, strict_upper);

    std::complex<double> dummy_c(0.0, 0.0);
    std::complex<double> dummy_w(0.0, 0.0);
    std::complex<double>* c_ptr
        = matrix.local_values.empty() ? &dummy_c : matrix.local_values.data();
    std::complex<double>* w_ptr = strict_upper.empty() ? &dummy_w : strict_upper.data();
    ScalapackConnector::tranc(dim_i,
                              dim_i,
                              std::complex<double>(1.0, 0.0),
                              w_ptr,
                              1,
                              1,
                              matrix.desc.get_desc(),
                              std::complex<double>(1.0, 0.0),
                              c_ptr,
                              1,
                              1,
                              matrix.desc.get_desc());

    strict_upper = matrix.local_values;
    w_ptr = strict_upper.empty() ? &dummy_w : strict_upper.data();
    ScalapackConnector::tranc(dim_i,
                              dim_i,
                              std::complex<double>(1.0, 0.0),
                              c_ptr,
                              1,
                              1,
                              matrix.desc.get_desc(),
                              std::complex<double>(-1.0, 0.0),
                              w_ptr,
                              1,
                              1,
                              matrix.desc.get_desc());

    double local_residual = 0.0;
    for (std::size_t i = 0; i < strict_upper.size(); ++i)
    {
        local_residual = std::max(local_residual, std::abs(strict_upper[i]));
    }
    MPI_Allreduce(&local_residual, &hermitian_residual_out, 1, MPI_DOUBLE, MPI_MAX, comm);
}

struct YlmNormTable
{
    int lmax = 0;
    std::vector<double> norm0;
    std::vector<double> norm_lm; // indexed by l * (lmax + 1) + m

    explicit YlmNormTable(const int max_l) : lmax(max_l)
    {
        if (lmax < 0 || lmax > 30)
        {
            throw std::invalid_argument("Direct G-sum Coulomb supports auxiliary angular momentum 0 <= l <= 30.");
        }
        norm0.resize(static_cast<std::size_t>(lmax + 1), 0.0);
        norm_lm.resize(static_cast<std::size_t>((lmax + 1) * (lmax + 1)), 0.0);
        for (int l = 0; l <= lmax; ++l)
        {
            norm0[static_cast<std::size_t>(l)]
                = std::sqrt(static_cast<double>(2 * l + 1) / ModuleBase::FOUR_PI);
            for (int m = 1; m <= l; ++m)
            {
                const double log_ratio = std::lgamma(static_cast<double>(l - m + 1))
                                         - std::lgamma(static_cast<double>(l + m + 1));
                norm_lm[static_cast<std::size_t>(l * (lmax + 1) + m)]
                    = std::sqrt(2.0 * static_cast<double>(2 * l + 1) / ModuleBase::FOUR_PI
                                * std::exp(log_ratio));
            }
        }
    }

    void eval(const ModuleBase::Vector3<double>& vector,
              std::vector<double>& result,
              std::vector<double>& cos_m,
              std::vector<double>& sin_m) const
    {
        const double radius = vector.norm();
        if (radius <= 1.0e-14)
        {
            throw std::invalid_argument("Real spherical harmonics require non-zero momentum.");
        }
        const double cos_theta = std::max(-1.0, std::min(1.0, vector.z / radius));
        const double sin_theta = std::sqrt(std::max(0.0, 1.0 - cos_theta * cos_theta));
        const double phi = std::atan2(vector.y, vector.x);
        const double c1 = std::cos(phi);
        const double s1 = std::sin(phi);
        cos_m.resize(static_cast<std::size_t>(lmax + 1));
        sin_m.resize(static_cast<std::size_t>(lmax + 1));
        cos_m[0] = 1.0;
        sin_m[0] = 0.0;
        for (int m = 1; m <= lmax; ++m)
        {
            cos_m[static_cast<std::size_t>(m)]
                = cos_m[static_cast<std::size_t>(m - 1)] * c1
                  - sin_m[static_cast<std::size_t>(m - 1)] * s1;
            sin_m[static_cast<std::size_t>(m)]
                = sin_m[static_cast<std::size_t>(m - 1)] * c1
                  + cos_m[static_cast<std::size_t>(m - 1)] * s1;
        }
        result.resize(static_cast<std::size_t>((lmax + 1) * (lmax + 1)));
        const int stride = lmax + 1;
        for (int m = 0; m <= lmax; ++m)
        {
            double pmm = 1.0;
            if (m > 0)
            {
                double factor = 1.0;
                for (int i = 1; i <= m; ++i)
                {
                    pmm *= -factor * sin_theta;
                    factor += 2.0;
                }
            }
            if (m == 0)
            {
                result[0] = norm0[0] * pmm;
            }
            else
            {
                const double nrm = norm_lm[static_cast<std::size_t>(m * stride + m)];
                const double val = nrm * pmm;
                result[static_cast<std::size_t>(m * m + 2 * m - 1)] = val * cos_m[static_cast<std::size_t>(m)];
                result[static_cast<std::size_t>(m * m + 2 * m)] = val * sin_m[static_cast<std::size_t>(m)];
            }
            if (m + 1 <= lmax)
            {
                double pmmp1 = cos_theta * static_cast<double>(2 * m + 1) * pmm;
                const int l1 = m + 1;
                if (m == 0)
                {
                    result[static_cast<std::size_t>(l1 * l1)] = norm0[static_cast<std::size_t>(l1)] * pmmp1;
                }
                else
                {
                    const double nrm = norm_lm[static_cast<std::size_t>(l1 * stride + m)];
                    const double val = nrm * pmmp1;
                    result[static_cast<std::size_t>(l1 * l1 + 2 * m - 1)] = val * cos_m[static_cast<std::size_t>(m)];
                    result[static_cast<std::size_t>(l1 * l1 + 2 * m)] = val * sin_m[static_cast<std::size_t>(m)];
                }
                for (int ll = m + 2; ll <= lmax; ++ll)
                {
                    const double pll = (static_cast<double>(2 * ll - 1) * cos_theta * pmmp1
                                        - static_cast<double>(ll + m - 1) * pmm)
                                       / static_cast<double>(ll - m);
                    pmm = pmmp1;
                    pmmp1 = pll;
                    if (m == 0)
                    {
                        result[static_cast<std::size_t>(ll * ll)] = norm0[static_cast<std::size_t>(ll)] * pll;
                    }
                    else
                    {
                        const double nrm = norm_lm[static_cast<std::size_t>(ll * stride + m)];
                        const double val = nrm * pll;
                        result[static_cast<std::size_t>(ll * ll + 2 * m - 1)] = val * cos_m[static_cast<std::size_t>(m)];
                        result[static_cast<std::size_t>(ll * ll + 2 * m)] = val * sin_m[static_cast<std::size_t>(m)];
                    }
                }
            }
        }
    }
};

struct FactoredEntry
{
    int rad_idx = 0;
    int ylm_idx = 0;
    int atom_idx = 0;
    int phase_kind = 0; // radial.l % 4
};

struct FactoredBasisSet
{
    std::vector<RadialTable> unique_radials;
    std::vector<ModuleBase::Vector3<double>> unique_atoms;
    std::vector<FactoredEntry> entries;
    int lmax = 0;

    static FactoredBasisSet build(const std::vector<const BasisFunction*>& subset)
    {
        FactoredBasisSet out;
        out.entries.resize(subset.size());
        using RadKey = std::tuple<const double*, int, double, std::size_t>;
        using AtomKey = std::tuple<double, double, double>;
        std::map<RadKey, int> rad_map;
        std::map<AtomKey, int> atom_map;
        for (std::size_t i = 0; i < subset.size(); ++i)
        {
            const BasisFunction& fn = *subset[i];
            out.lmax = std::max(out.lmax, fn.radial.l);
            const RadKey rk{fn.radial.values, fn.radial.l, fn.radial.dk, fn.radial.size};
            auto rit = rad_map.find(rk);
            int r_idx = 0;
            if (rit == rad_map.end())
            {
                r_idx = static_cast<int>(out.unique_radials.size());
                rad_map.emplace(rk, r_idx);
                out.unique_radials.push_back(fn.radial);
            }
            else
            {
                r_idx = rit->second;
            }
            const AtomKey ak{fn.tau.x, fn.tau.y, fn.tau.z};
            auto ait = atom_map.find(ak);
            int a_idx = 0;
            if (ait == atom_map.end())
            {
                a_idx = static_cast<int>(out.unique_atoms.size());
                atom_map.emplace(ak, a_idx);
                out.unique_atoms.push_back(fn.tau);
            }
            else
            {
                a_idx = ait->second;
            }
            out.entries[i] = {r_idx,
                              fn.radial.l * fn.radial.l + fn.m,
                              a_idx,
                              (fn.radial.l % 4 + 4) % 4};
        }
        return out;
    }

    inline void fill_column_complex(const ReciprocalPoint& pt,
                                    const double scaled_norm,
                                    const std::vector<double>& harmonics,
                                    std::vector<double>& rad_vals,
                                    std::vector<double>& phase_re,
                                    std::vector<double>& phase_im,
                                    std::complex<double>* col_ptr) const
    {
        const std::size_t nrad = unique_radials.size();
        rad_vals.resize(nrad);
        for (std::size_t r = 0; r < nrad; ++r)
        {
            rad_vals[r] = interpolate_radial(unique_radials[r], pt.k_bohr) * scaled_norm;
        }
        const std::size_t natom = unique_atoms.size();
        phase_re.resize(natom);
        phase_im.resize(natom);
        for (std::size_t a = 0; a < natom; ++a)
        {
            const double arg = -ModuleBase::TWO_PI * (pt.q_plus_g_cart * unique_atoms[a]);
            phase_re[a] = std::cos(arg);
            phase_im[a] = std::sin(arg);
        }
        const std::size_t n = entries.size();
        for (std::size_t i = 0; i < n; ++i)
        {
            const FactoredEntry& e = entries[i];
            const double w = rad_vals[static_cast<std::size_t>(e.rad_idx)]
                             * harmonics[static_cast<std::size_t>(e.ylm_idx)];
            const double c = phase_re[static_cast<std::size_t>(e.atom_idx)];
            const double s = phase_im[static_cast<std::size_t>(e.atom_idx)];
            switch (e.phase_kind)
            {
            case 0:
                col_ptr[i] = std::complex<double>(w * c, -w * s);
                break;
            case 1:
                col_ptr[i] = std::complex<double>(w * s, w * c);
                break;
            case 2:
                col_ptr[i] = std::complex<double>(-w * c, w * s);
                break;
            default:
                col_ptr[i] = std::complex<double>(-w * s, -w * c);
                break;
            }
        }
    }

    inline void fill_column_real_pair(const ReciprocalPoint& pt,
                                      const double scaled_norm,
                                      const std::vector<double>& harmonics,
                                      std::vector<double>& rad_vals,
                                      std::vector<double>& phase_re,
                                      std::vector<double>& phase_im,
                                      double* col_re_ptr,
                                      double* col_im_ptr) const
    {
        const std::size_t nrad = unique_radials.size();
        rad_vals.resize(nrad);
        for (std::size_t r = 0; r < nrad; ++r)
        {
            rad_vals[r] = interpolate_radial(unique_radials[r], pt.k_bohr) * scaled_norm;
        }
        const std::size_t natom = unique_atoms.size();
        phase_re.resize(natom);
        phase_im.resize(natom);
        for (std::size_t a = 0; a < natom; ++a)
        {
            const double arg = -ModuleBase::TWO_PI * (pt.q_plus_g_cart * unique_atoms[a]);
            phase_re[a] = std::cos(arg);
            phase_im[a] = std::sin(arg);
        }
        const std::size_t n = entries.size();
        for (std::size_t i = 0; i < n; ++i)
        {
            const FactoredEntry& e = entries[i];
            const double w = rad_vals[static_cast<std::size_t>(e.rad_idx)]
                             * harmonics[static_cast<std::size_t>(e.ylm_idx)];
            const double c = phase_re[static_cast<std::size_t>(e.atom_idx)];
            const double s = phase_im[static_cast<std::size_t>(e.atom_idx)];
            switch (e.phase_kind)
            {
            case 0:
                col_re_ptr[i] = w * c;
                col_im_ptr[i] = -w * s;
                break;
            case 1:
                col_re_ptr[i] = w * s;
                col_im_ptr[i] = w * c;
                break;
            case 2:
                col_re_ptr[i] = -w * c;
                col_im_ptr[i] = w * s;
                break;
            default:
                col_re_ptr[i] = -w * s;
                col_im_ptr[i] = -w * c;
                break;
            }
        }
    }
};

#ifdef __ROCM
bool direct_coulomb_gpu_enabled(MPI_Comm comm, int& selected_device)
{
    selected_device = -1;
    const char* env = std::getenv("ABACUS_DIRECT_COULOMB_GPU");
    if (env != nullptr && (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0
                           || std::strcmp(env, "OFF") == 0 || std::strcmp(env, "false") == 0))
    {
        return false;
    }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev <= 0)
    {
        return false;
    }
    int local_rank = 0;
    MPI_Comm shared_comm = MPI_COMM_NULL;
    if (MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shared_comm) == MPI_SUCCESS
        && shared_comm != MPI_COMM_NULL)
    {
        MPI_Comm_rank(shared_comm, &local_rank);
        MPI_Comm_free(&shared_comm);
    }
    else
    {
        MPI_Comm_rank(comm, &local_rank);
    }
    selected_device = local_rank % ndev;
    if (hipSetDevice(selected_device) != hipSuccess)
    {
        selected_device = -1;
        return false;
    }
    return true;
}

inline void check_hip_call(const hipError_t st, const char* what)
{
    if (st != hipSuccess)
    {
        throw std::runtime_error(std::string("Direct Coulomb HIP error in ") + what + ": "
                                 + hipGetErrorString(st));
    }
}

inline void check_hipblas_call(const hipblasStatus_t st, const char* what)
{
    if (st != HIPBLAS_STATUS_SUCCESS)
    {
        throw std::runtime_error(std::string("Direct Coulomb hipBLAS error in ") + what
                                 + " (status=" + std::to_string(static_cast<int>(st)) + ")");
    }
}
#endif

template <typename PointFn, typename ScaleFn>
void accumulate_gram_panels_distributed(DistributedMatrix& matrix,
                                        const std::vector<BasisFunction>& basis,
                                        const std::size_t npoints,
                                        PointFn point_fn,
                                        ScaleFn scale_fn,
                                        const double omega,
                                        const std::size_t panel_cols,
                                        std::size_t& local_peak_bytes,
                                        const bool real_symmetric_halfspace = false)
{
    const auto t0 = std::chrono::steady_clock::now();
    int row_lmax = 0;
    int col_lmax = 0;
    const auto local_row_basis = collect_local_row_basis(matrix.desc, basis, row_lmax);
    const auto local_col_basis = collect_local_col_basis(matrix.desc, basis, col_lmax);
    const int nrow = matrix.desc.get_row_size();
    const int ncol = matrix.desc.get_col_size();
    if (nrow <= 0 || ncol <= 0 || npoints == 0)
    {
        return;
    }

    bool same_row_col = (nrow == ncol);
    if (same_row_col)
    {
        for (int i = 0; i < nrow; ++i)
        {
            if (local_row_basis[static_cast<std::size_t>(i)]->global_index
                != local_col_basis[static_cast<std::size_t>(i)]->global_index)
            {
                same_row_col = false;
                break;
            }
        }
    }

    const FactoredBasisSet row_set = FactoredBasisSet::build(local_row_basis);
    const FactoredBasisSet col_set = same_row_col ? FactoredBasisSet{} : FactoredBasisSet::build(local_col_basis);
    const int lmax_all = same_row_col ? row_set.lmax : std::max(row_set.lmax, col_set.lmax);
    const YlmNormTable ylm_table(lmax_all);
    const double base_norm = std::sqrt(std::pow(ModuleBase::TWO_PI, 3) / omega)
                             * (real_symmetric_halfspace ? std::sqrt(2.0) : 1.0);

    const std::size_t eff_panel = std::max<std::size_t>(
        1, std::min<std::size_t>(panel_cols, real_symmetric_halfspace ? 2048 : 2048));
    const std::size_t nrow_u = static_cast<std::size_t>(nrow);
    const std::size_t ncol_u = static_cast<std::size_t>(ncol);
    const std::size_t c_elems = nrow_u * ncol_u;

    MPI_Comm comm = matrix.desc.comm();
    int mpi_rank = 0;
    MPI_Comm_rank(comm, &mpi_rank);

#ifdef __ROCM
    int gpu_dev = -1;
    if (direct_coulomb_gpu_enabled(comm, gpu_dev))
    {
        hipStream_t stream = nullptr;
        hipblasHandle_t handle = nullptr;
        hipEvent_t slot_done[2] = {nullptr, nullptr};
        void* d_c_raw = nullptr;
        void* d_arow_raw[2] = {nullptr, nullptr};
        void* d_acol_raw[2] = {nullptr, nullptr};
        void* h_arow_raw[2] = {nullptr, nullptr};
        void* h_acol_raw[2] = {nullptr, nullptr};
        bool pinned_host = true;

        auto cleanup = [&]() {
            if (stream) { hipStreamSynchronize(stream); }
            for (int s = 0; s < 2; ++s)
            {
                if (slot_done[s]) { hipEventDestroy(slot_done[s]); }
                if (d_arow_raw[s]) { hipFree(d_arow_raw[s]); }
                if (d_acol_raw[s]) { hipFree(d_acol_raw[s]); }
                if (pinned_host)
                {
                    if (h_arow_raw[s]) { hipHostFree(h_arow_raw[s]); }
                    if (h_acol_raw[s]) { hipHostFree(h_acol_raw[s]); }
                }
            }
            if (d_c_raw) { hipFree(d_c_raw); }
            if (handle) { hipblasDestroy(handle); }
            if (stream) { hipStreamDestroy(stream); }
        };

        try
        {
            check_hip_call(hipStreamCreate(&stream), "hipStreamCreate");
            check_hipblas_call(hipblasCreate(&handle), "hipblasCreate");
            check_hipblas_call(hipblasSetStream(handle, stream), "hipblasSetStream");
            for (int s = 0; s < 2; ++s)
            {
                check_hip_call(hipEventCreateWithFlags(&slot_done[s], hipEventDisableTiming),
                               "hipEventCreateWithFlags");
            }

            const std::size_t elem_bytes
                = real_symmetric_halfspace ? sizeof(double) : sizeof(std::complex<double>);
            const std::size_t k_mult = real_symmetric_halfspace ? 2 : 1;
            const std::size_t c_bytes = c_elems * elem_bytes;
            const std::size_t row_panel_bytes = nrow_u * eff_panel * k_mult * elem_bytes;
            const std::size_t col_panel_bytes = same_row_col ? 0 : ncol_u * eff_panel * k_mult * elem_bytes;

            check_hip_call(hipMalloc(&d_c_raw, c_bytes), "hipMalloc d_C");
            check_hip_call(hipMemsetAsync(d_c_raw, 0, c_bytes, stream), "hipMemsetAsync d_C");
            for (int s = 0; s < 2; ++s)
            {
                check_hip_call(hipMalloc(&d_arow_raw[s], row_panel_bytes), "hipMalloc d_A_row");
                if (!same_row_col)
                {
                    check_hip_call(hipMalloc(&d_acol_raw[s], col_panel_bytes), "hipMalloc d_A_col");
                }
            }

            std::vector<char> fallback_row[2];
            std::vector<char> fallback_col[2];
            for (int s = 0; s < 2; ++s)
            {
                if (hipHostMalloc(&h_arow_raw[s], row_panel_bytes, hipHostMallocDefault) != hipSuccess
                    || (!same_row_col
                        && hipHostMalloc(&h_acol_raw[s], col_panel_bytes, hipHostMallocDefault) != hipSuccess))
                {
                    pinned_host = false;
                    break;
                }
            }
            if (!pinned_host)
            {
                for (int s = 0; s < 2; ++s)
                {
                    if (h_arow_raw[s]) { hipHostFree(h_arow_raw[s]); h_arow_raw[s] = nullptr; }
                    if (h_acol_raw[s]) { hipHostFree(h_acol_raw[s]); h_acol_raw[s] = nullptr; }
                    fallback_row[s].resize(row_panel_bytes);
                    h_arow_raw[s] = fallback_row[s].data();
                    if (!same_row_col)
                    {
                        fallback_col[s].resize(col_panel_bytes);
                        h_acol_raw[s] = fallback_col[s].data();
                    }
                }
            }

            const std::size_t host_panel_bytes = 2 * (row_panel_bytes + col_panel_bytes);
            local_peak_bytes = std::max(
                local_peak_bytes,
                matrix.local_values.capacity() * sizeof(std::complex<double>) + host_panel_bytes);

            bool slot_in_flight[2] = {false, false};
            int slot = 0;
            for (std::size_t k_begin = 0; k_begin < npoints; k_begin += eff_panel)
            {
                if (slot_in_flight[slot])
                {
                    check_hip_call(hipEventSynchronize(slot_done[slot]), "hipEventSynchronize");
                    slot_in_flight[slot] = false;
                }
                const std::size_t k_count = std::min(eff_panel, npoints - k_begin);
                const std::size_t cur_row_bytes = nrow_u * k_count * k_mult * elem_bytes;
                const std::size_t cur_col_bytes = same_row_col ? 0 : ncol_u * k_count * k_mult * elem_bytes;

                if (real_symmetric_halfspace)
                {
                    double* h_row = static_cast<double*>(h_arow_raw[slot]);
                    double* h_col = same_row_col ? nullptr : static_cast<double*>(h_acol_raw[slot]);
#ifdef _OPENMP
#pragma omp parallel
#endif
                    {
                        std::vector<double> harmonics, cos_m, sin_m;
                        std::vector<double> rad_vals, phase_re, phase_im;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                        for (std::size_t p = 0; p < k_count; ++p)
                        {
                            const std::size_t ig = k_begin + p;
                            const ReciprocalPoint& pt = point_fn(ig);
                            const double scaled_norm = scale_fn(ig) * base_norm;
                            ylm_table.eval(pt.q_plus_g_cart, harmonics, cos_m, sin_m);
                            row_set.fill_column_real_pair(
                                pt, scaled_norm, harmonics, rad_vals, phase_re, phase_im,
                                h_row + (2 * p) * nrow_u,
                                h_row + (2 * p + 1) * nrow_u);
                            if (!same_row_col)
                            {
                                col_set.fill_column_real_pair(
                                    pt, scaled_norm, harmonics, rad_vals, phase_re, phase_im,
                                    h_col + (2 * p) * ncol_u,
                                    h_col + (2 * p + 1) * ncol_u);
                            }
                        }
                    }

                    check_hip_call(hipMemcpyAsync(d_arow_raw[slot], h_arow_raw[slot],
                                                  cur_row_bytes, hipMemcpyHostToDevice, stream),
                                   "hipMemcpyAsync A_row");
                    if (!same_row_col)
                    {
                        check_hip_call(hipMemcpyAsync(d_acol_raw[slot], h_acol_raw[slot],
                                                      cur_col_bytes, hipMemcpyHostToDevice, stream),
                                       "hipMemcpyAsync A_col");
                    }
                    const double one = 1.0;
                    const double beta = (k_begin == 0) ? 0.0 : 1.0;
                    const int k_real = static_cast<int>(2 * k_count);
                    if (same_row_col)
                    {
                        check_hipblas_call(
                            hipblasDsyrk(handle, HIPBLAS_FILL_MODE_UPPER, HIPBLAS_OP_N,
                                         nrow, k_real, &one,
                                         static_cast<const double*>(d_arow_raw[slot]), nrow,
                                         &beta, static_cast<double*>(d_c_raw), nrow),
                            "hipblasDsyrk");
                    }
                    else
                    {
                        check_hipblas_call(
                            hipblasDgemm(handle, HIPBLAS_OP_N, HIPBLAS_OP_T,
                                         nrow, ncol, k_real, &one,
                                         static_cast<const double*>(d_arow_raw[slot]), nrow,
                                         static_cast<const double*>(d_acol_raw[slot]), ncol,
                                         &beta, static_cast<double*>(d_c_raw), nrow),
                            "hipblasDgemm");
                    }
                }
                else
                {
                    auto* h_row = static_cast<std::complex<double>*>(h_arow_raw[slot]);
                    auto* h_col = same_row_col ? nullptr : static_cast<std::complex<double>*>(h_acol_raw[slot]);
#ifdef _OPENMP
#pragma omp parallel
#endif
                    {
                        std::vector<double> harmonics, cos_m, sin_m;
                        std::vector<double> rad_vals, phase_re, phase_im;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                        for (std::size_t p = 0; p < k_count; ++p)
                        {
                            const std::size_t ig = k_begin + p;
                            const ReciprocalPoint& pt = point_fn(ig);
                            const double scaled_norm = scale_fn(ig) * base_norm;
                            ylm_table.eval(pt.q_plus_g_cart, harmonics, cos_m, sin_m);
                            row_set.fill_column_complex(
                                pt, scaled_norm, harmonics, rad_vals, phase_re, phase_im,
                                h_row + p * nrow_u);
                            if (!same_row_col)
                            {
                                col_set.fill_column_complex(
                                    pt, scaled_norm, harmonics, rad_vals, phase_re, phase_im,
                                    h_col + p * ncol_u);
                            }
                        }
                    }

                    check_hip_call(hipMemcpyAsync(d_arow_raw[slot], h_arow_raw[slot],
                                                  cur_row_bytes, hipMemcpyHostToDevice, stream),
                                   "hipMemcpyAsync A_row");
                    if (!same_row_col)
                    {
                        check_hip_call(hipMemcpyAsync(d_acol_raw[slot], h_acol_raw[slot],
                                                      cur_col_bytes, hipMemcpyHostToDevice, stream),
                                       "hipMemcpyAsync A_col");
                    }
                    const int k_i = static_cast<int>(k_count);
                    if (same_row_col)
                    {
                        const double one = 1.0;
                        const double beta = (k_begin == 0) ? 0.0 : 1.0;
                        check_hipblas_call(
                            hipblasZherk(handle, HIPBLAS_FILL_MODE_UPPER, HIPBLAS_OP_N,
                                         nrow, k_i, &one,
                                         static_cast<const hipblasDoubleComplex*>(d_arow_raw[slot]), nrow,
                                         &beta, static_cast<hipblasDoubleComplex*>(d_c_raw), nrow),
                            "hipblasZherk");
                    }
                    else
                    {
                        const hipblasDoubleComplex one{1.0, 0.0};
                        const hipblasDoubleComplex beta{(k_begin == 0) ? 0.0 : 1.0, 0.0};
                        check_hipblas_call(
                            hipblasZgemm(handle, HIPBLAS_OP_N, HIPBLAS_OP_C,
                                         nrow, ncol, k_i, &one,
                                         static_cast<const hipblasDoubleComplex*>(d_arow_raw[slot]), nrow,
                                         static_cast<const hipblasDoubleComplex*>(d_acol_raw[slot]), ncol,
                                         &beta, static_cast<hipblasDoubleComplex*>(d_c_raw), nrow),
                            "hipblasZgemm");
                    }
                }
                check_hip_call(hipEventRecord(slot_done[slot], stream), "hipEventRecord");
                slot_in_flight[slot] = true;
                slot ^= 1;
            }

            check_hip_call(hipStreamSynchronize(stream), "hipStreamSynchronize");
            if (real_symmetric_halfspace)
            {
                std::vector<double> c_real(c_elems, 0.0);
                check_hip_call(hipMemcpy(c_real.data(), d_c_raw, c_bytes, hipMemcpyDeviceToHost),
                               "hipMemcpy D2H d_C");
                if (same_row_col)
                {
                    for (int j = 0; j < ncol; ++j)
                    {
                        for (int i = j + 1; i < nrow; ++i)
                        {
                            c_real[static_cast<std::size_t>(j) * nrow_u + static_cast<std::size_t>(i)]
                                = c_real[static_cast<std::size_t>(i) * nrow_u + static_cast<std::size_t>(j)];
                        }
                    }
                }
                for (std::size_t idx = 0; idx < c_elems; ++idx)
                {
                    matrix.local_values[idx] = std::complex<double>(c_real[idx], 0.0);
                }
            }
            else
            {
                check_hip_call(hipMemcpy(matrix.local_values.data(), d_c_raw, c_bytes, hipMemcpyDeviceToHost),
                               "hipMemcpy D2H d_C");
                if (same_row_col)
                {
                    for (int j = 0; j < ncol; ++j)
                    {
                        for (int i = j + 1; i < nrow; ++i)
                        {
                            matrix.local_values[static_cast<std::size_t>(j) * nrow_u + static_cast<std::size_t>(i)]
                                = std::conj(matrix.local_values[static_cast<std::size_t>(i) * nrow_u + static_cast<std::size_t>(j)]);
                        }
                    }
                }
            }
            cleanup();
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (mpi_rank == 0)
            {
                std::cout << "Direct Coulomb Gram contraction (N=" << matrix.dimension
                          << ", npoints=" << npoints
                          << ", mode=" << (real_symmetric_halfspace ? "gamma_halfspace_real" : "complex")
                          << ") completed on hipBLAS GPU in " << sec << " s" << std::endl;
            }
            return;
        }
        catch (...)
        {
            cleanup();
            throw;
        }
    }
#endif

    // Fast zero-MPI CPU fallback using factored panel evaluation + local BLAS
    if (real_symmetric_halfspace)
    {
        std::vector<double> c_real(c_elems, 0.0);
        std::vector<double> a_row(nrow_u * 2 * eff_panel, 0.0);
        std::vector<double> a_col(same_row_col ? 0 : ncol_u * 2 * eff_panel, 0.0);
        local_peak_bytes = std::max(
            local_peak_bytes,
            matrix.local_values.capacity() * sizeof(std::complex<double>)
                + (c_real.capacity() + a_row.capacity() + a_col.capacity()) * sizeof(double));
        for (std::size_t k_begin = 0; k_begin < npoints; k_begin += eff_panel)
        {
            const std::size_t k_count = std::min(eff_panel, npoints - k_begin);
#ifdef _OPENMP
#pragma omp parallel
#endif
            {
                std::vector<double> harmonics, cos_m, sin_m;
                std::vector<double> rad_vals, phase_re, phase_im;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (std::size_t p = 0; p < k_count; ++p)
                {
                    const std::size_t ig = k_begin + p;
                    const ReciprocalPoint& pt = point_fn(ig);
                    const double scaled_norm = scale_fn(ig) * base_norm;
                    ylm_table.eval(pt.q_plus_g_cart, harmonics, cos_m, sin_m);
                    row_set.fill_column_real_pair(
                        pt, scaled_norm, harmonics, rad_vals, phase_re, phase_im,
                        a_row.data() + (2 * p) * nrow_u,
                        a_row.data() + (2 * p + 1) * nrow_u);
                    if (!same_row_col)
                    {
                        col_set.fill_column_real_pair(
                            pt, scaled_norm, harmonics, rad_vals, phase_re, phase_im,
                            a_col.data() + (2 * p) * ncol_u,
                            a_col.data() + (2 * p + 1) * ncol_u);
                    }
                }
            }
            const double one = 1.0;
            const double beta = (k_begin == 0) ? 0.0 : 1.0;
            const int k_real = static_cast<int>(2 * k_count);
            if (same_row_col)
            {
                const char uplo = 'U';
                const char trans = 'N';
                dsyrk_(&uplo, &trans, &nrow, &k_real, &one, a_row.data(), &nrow, &beta, c_real.data(), &nrow);
            }
            else
            {
                const char transa = 'N';
                const char transb = 'T';
                dgemm_(&transa, &transb, &nrow, &ncol, &k_real, &one,
                       a_row.data(), &nrow, a_col.data(), &ncol, &beta, c_real.data(), &nrow);
            }
        }
        if (same_row_col)
        {
            for (int j = 0; j < ncol; ++j)
            {
                for (int i = j + 1; i < nrow; ++i)
                {
                    c_real[static_cast<std::size_t>(j) * nrow_u + static_cast<std::size_t>(i)]
                        = c_real[static_cast<std::size_t>(i) * nrow_u + static_cast<std::size_t>(j)];
                }
            }
        }
        for (std::size_t idx = 0; idx < c_elems; ++idx)
        {
            matrix.local_values[idx] = std::complex<double>(c_real[idx], 0.0);
        }
    }
    else
    {
        std::vector<std::complex<double>> a_row(nrow_u * eff_panel, {0.0, 0.0});
        std::vector<std::complex<double>> a_col(same_row_col ? 0 : ncol_u * eff_panel, {0.0, 0.0});
        local_peak_bytes = std::max(
            local_peak_bytes,
            (matrix.local_values.capacity() + a_row.capacity() + a_col.capacity())
                * sizeof(std::complex<double>));
        for (std::size_t k_begin = 0; k_begin < npoints; k_begin += eff_panel)
        {
            const std::size_t k_count = std::min(eff_panel, npoints - k_begin);
#ifdef _OPENMP
#pragma omp parallel
#endif
            {
                std::vector<double> harmonics, cos_m, sin_m;
                std::vector<double> rad_vals, phase_re, phase_im;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (std::size_t p = 0; p < k_count; ++p)
                {
                    const std::size_t ig = k_begin + p;
                    const ReciprocalPoint& pt = point_fn(ig);
                    const double scaled_norm = scale_fn(ig) * base_norm;
                    ylm_table.eval(pt.q_plus_g_cart, harmonics, cos_m, sin_m);
                    row_set.fill_column_complex(
                        pt, scaled_norm, harmonics, rad_vals, phase_re, phase_im,
                        a_row.data() + p * nrow_u);
                    if (!same_row_col)
                    {
                        col_set.fill_column_complex(
                            pt, scaled_norm, harmonics, rad_vals, phase_re, phase_im,
                            a_col.data() + p * ncol_u);
                    }
                }
            }
            const int k_i = static_cast<int>(k_count);
            if (same_row_col)
            {
                const char uplo = 'U';
                const char trans = 'N';
                const double one = 1.0;
                const double beta = (k_begin == 0) ? 0.0 : 1.0;
                zherk_(&uplo, &trans, &nrow, &k_i, &one, a_row.data(), &nrow,
                       &beta, matrix.local_values.data(), &nrow);
            }
            else
            {
                const char transa = 'N';
                const char transb = 'C';
                const std::complex<double> one(1.0, 0.0);
                const std::complex<double> beta((k_begin == 0) ? 0.0 : 1.0, 0.0);
                zgemm_(&transa, &transb, &nrow, &ncol, &k_i, &one,
                       a_row.data(), &nrow, a_col.data(), &ncol,
                       &beta, matrix.local_values.data(), &nrow);
            }
        }
        if (same_row_col)
        {
            for (int j = 0; j < ncol; ++j)
            {
                for (int i = j + 1; i < nrow; ++i)
                {
                    matrix.local_values[static_cast<std::size_t>(j) * nrow_u + static_cast<std::size_t>(i)]
                        = std::conj(matrix.local_values[static_cast<std::size_t>(i) * nrow_u + static_cast<std::size_t>(j)]);
                }
            }
        }
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (mpi_rank == 0)
    {
        std::cout << "Direct Coulomb Gram contraction (N=" << matrix.dimension
                  << ", npoints=" << npoints
                  << ", mode=" << (real_symmetric_halfspace ? "gamma_halfspace_real" : "complex")
                  << ") completed on CPU BLAS in " << sec << " s" << std::endl;
    }
}

double reduce_peak_local_mb(const std::size_t local_peak_bytes, MPI_Comm comm)
{
    unsigned long long local_ull = static_cast<unsigned long long>(local_peak_bytes);
    unsigned long long global_max_ull = 0;
    MPI_Allreduce(&local_ull, &global_max_ull, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm);
    return static_cast<double>(global_max_ull) / (1024.0 * 1024.0);
}

struct MpiDatatypeGuard
{
    MPI_Datatype type = MPI_DATATYPE_NULL;

    ~MpiDatatypeGuard()
    {
        if (type != MPI_DATATYPE_NULL)
        {
            MPI_Type_free(&type);
        }
    }
};
#endif
} // namespace

void write_metadata(const Result& result, const Metadata& metadata, const std::string& path)
{
    write_metadata_impl(result.matrix.dimension,
                        result.regular_g_count,
                        result.hermitian_residual,
                        result.elapsed_seconds,
                        false,
                        0.0,
                        metadata,
                        path);
}

#ifdef __MPI
void init_distributed_matrix(DistributedMatrix& matrix,
                             const std::size_t dimension,
                             MPI_Comm comm,
                             const int preferred_block_size)
{
    if (dimension == 0
        || dimension > static_cast<std::size_t>(std::numeric_limits<int>::max())
        || preferred_block_size <= 0 || comm == MPI_COMM_NULL)
    {
        throw std::invalid_argument("Direct distributed Coulomb matrix initialization received invalid arguments.");
    }
    matrix.dimension = dimension;
    const int dim_i = static_cast<int>(dimension);
    matrix.desc.init(dim_i, dim_i, preferred_block_size, comm);
    matrix.local_values.assign(
        static_cast<std::size_t>(matrix.desc.get_local_size()),
        std::complex<double>(0.0, 0.0));
}

void build_coulomb_matrix_distributed(DistributedResult& result,
                                      const std::vector<BasisFunction>& basis,
                                      const std::vector<ReciprocalPoint>& points,
                                      const double omega,
                                      const double alpha,
                                      const double chi,
                                      const bool is_gamma,
                                      MPI_Comm comm,
                                      const int preferred_block_size,
                                      const std::size_t panel_cols)
{
    const auto start = std::chrono::steady_clock::now();
    validate_basis_permutation(basis, "Direct G-sum Coulomb");
    if (!std::isfinite(omega) || omega <= 0.0 || !std::isfinite(alpha) || alpha < 0.0
        || !std::isfinite(chi) || chi < 0.0 || panel_cols == 0)
    {
        throw std::invalid_argument("Direct distributed G-sum Coulomb received invalid parameters.");
    }

    double max_k_bohr = 0.0;
    const auto regular_points = extract_regular_points(points, is_gamma, max_k_bohr);
    if (!regular_points.empty() && alpha > 0.0)
    {
        validate_radial_cutoff(basis, max_k_bohr);
    }

    const std::size_t dimension = basis.size();
    ensure_distributed_matrix(result.matrix, dimension, comm, preferred_block_size);
    result.regular_g_count = regular_points.size();
    result.hermitian_residual = 0.0;
    result.elapsed_seconds = 0.0;
    result.peak_local_mb = 0.0;

    std::size_t local_peak_bytes
        = result.matrix.local_values.capacity() * sizeof(std::complex<double>);

    bool has_upper_updates = false;
    if (!regular_points.empty() && alpha > 0.0)
    {
        accumulate_gram_panels_distributed(
            result.matrix,
            basis,
            regular_points.size(),
            [&regular_points](const std::size_t ig) -> const ReciprocalPoint& {
                return *regular_points[ig];
            },
            [alpha, &regular_points](const std::size_t ig) {
                const double k_bohr = regular_points[ig]->k_bohr;
                return std::sqrt(alpha * ModuleBase::FOUR_PI / (k_bohr * k_bohr));
            },
            omega,
            panel_cols,
            local_peak_bytes);
        has_upper_updates = true;
    }

    if (is_gamma && chi != 0.0 && alpha != 0.0)
    {
        const ReciprocalPoint zero{{0, 0, 0}, ModuleBase::Vector3<double>(), 0.0};
        int row_lmax = 0;
        int col_lmax = 0;
        const auto local_row_basis = collect_local_row_basis(result.matrix.desc, basis, row_lmax);
        const auto local_col_basis = collect_local_col_basis(result.matrix.desc, basis, col_lmax);
        std::vector<std::complex<double>> rho0_row;
        std::vector<std::complex<double>> rho0_col;
        evaluate_subset_fourier(local_row_basis, zero, omega, row_lmax, rho0_row);
        evaluate_subset_fourier(local_col_basis, zero, omega, col_lmax, rho0_col);
        const int nrow = result.matrix.desc.get_row_size();
        const int ncol = result.matrix.desc.get_col_size();
        const double prefactor = alpha * ModuleBase::FOUR_PI * chi;
        for (int lcol = 0; lcol < ncol; ++lcol)
        {
            const int gcol = result.matrix.desc.local2global_col(lcol);
            const auto r0_c = rho0_col[static_cast<std::size_t>(lcol)];
            for (int lrow = 0; lrow < nrow; ++lrow)
            {
                const int grow = result.matrix.desc.local2global_row(lrow);
                if (grow <= gcol)
                {
                    const std::size_t idx
                        = static_cast<std::size_t>(lcol) * static_cast<std::size_t>(nrow)
                          + static_cast<std::size_t>(lrow);
                    result.matrix.local_values[idx]
                        += prefactor * std::conj(rho0_row[static_cast<std::size_t>(lrow)]) * r0_c;
                }
            }
        }
        has_upper_updates = true;
    }

    if (has_upper_updates)
    {
        symmetrize_and_measure_hermitian_distributed(
            result.matrix, comm, result.hermitian_residual, local_peak_bytes);
    }

    result.peak_local_mb = reduce_peak_local_mb(local_peak_bytes, comm);
    const double local_elapsed
        = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    MPI_Allreduce(&local_elapsed, &result.elapsed_seconds, 1, MPI_DOUBLE, MPI_MAX, comm);
}

void build_gram_matrix_distributed(DistributedResult& result,
                                   const std::vector<BasisFunction>& basis,
                                   const std::vector<MixedFourierPoint>& points,
                                   const double omega,
                                   const double lz_bohr,
                                   const double alpha,
                                   MPI_Comm comm,
                                   const int preferred_block_size,
                                   const std::size_t panel_cols,
                                   const bool real_symmetric_halfspace)
{
    const auto start = std::chrono::steady_clock::now();
    if (basis.empty() || points.empty())
    {
        throw std::invalid_argument("Direct mixed-2D Coulomb requires basis functions and quadrature points.");
    }
    validate_basis_permutation(basis, "Direct mixed-2D");
    if (!std::isfinite(omega) || omega <= 0.0 || !std::isfinite(lz_bohr) || lz_bohr <= 0.0
        || !std::isfinite(alpha) || alpha <= 0.0 || panel_cols == 0)
    {
        throw std::invalid_argument("Direct mixed-2D Coulomb received invalid normalization parameters.");
    }

    double max_k_bohr = 0.0;
    for (const auto& mixed_point: points)
    {
        if (mixed_point.point.k_bohr <= 1.0e-14 || mixed_point.kz_weight_bohr <= 0.0)
        {
            throw std::invalid_argument(
                "Direct mixed-2D regular quadrature cannot contain the Gamma singular point.");
        }
        max_k_bohr = std::max(max_k_bohr, mixed_point.point.k_bohr);
    }
    validate_radial_cutoff(basis, max_k_bohr);

    const std::size_t dimension = basis.size();
    ensure_distributed_matrix(result.matrix, dimension, comm, preferred_block_size);
    result.regular_g_count = real_symmetric_halfspace ? (2 * points.size()) : points.size();
    result.hermitian_residual = 0.0;
    result.elapsed_seconds = 0.0;
    result.peak_local_mb = 0.0;

    std::size_t local_peak_bytes
        = result.matrix.local_values.capacity() * sizeof(std::complex<double>);

    accumulate_gram_panels_distributed(
        result.matrix,
        basis,
        points.size(),
        [&points](const std::size_t ig) -> const ReciprocalPoint& {
            return points[ig].point;
        },
        [&points, lz_bohr, alpha](const std::size_t ig) {
            const auto& mpt = points[ig];
            const double continuum_weight = mpt.kz_weight_bohr * lz_bohr / ModuleBase::TWO_PI;
            return std::sqrt(alpha * ModuleBase::FOUR_PI * continuum_weight
                             / (mpt.point.k_bohr * mpt.point.k_bohr));
        },
        omega,
        panel_cols,
        local_peak_bytes,
        real_symmetric_halfspace);

    symmetrize_and_measure_hermitian_distributed(
        result.matrix, comm, result.hermitian_residual, local_peak_bytes);

    result.peak_local_mb = reduce_peak_local_mb(local_peak_bytes, comm);
    const double local_elapsed
        = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    MPI_Allreduce(&local_elapsed, &result.elapsed_seconds, 1, MPI_DOUBLE, MPI_MAX, comm);
}

void add_gamma_zero_line_exact_distributed(DistributedResult& result,
                                           const std::vector<BasisFunction>& basis,
                                           const double omega,
                                           const double lz_bohr,
                                           const double tpiba,
                                           const double ecut_ry,
                                           const double alpha,
                                           const double chi,
                                           const int kz_order)
{
    const auto start = std::chrono::steady_clock::now();
    const std::size_t dimension = basis.size();
    if (dimension == 0 || result.matrix.dimension != dimension
        || result.matrix.desc.blacs_ctxt < 0
        || result.matrix.desc.get_global_row_size() != static_cast<int>(dimension)
        || result.matrix.desc.get_global_col_size() != static_cast<int>(dimension)
        || result.matrix.local_values.size()
               != static_cast<std::size_t>(result.matrix.desc.get_local_size()))
    {
        throw std::invalid_argument(
            "Direct mixed-2D exact Gamma G_parallel=0 line requires a matching distributed matrix.");
    }
    MPI_Comm comm = result.matrix.desc.comm();
    if (comm == MPI_COMM_NULL)
    {
        throw std::invalid_argument("Distributed matrix has no valid MPI communicator.");
    }
    validate_basis_permutation(basis, "Direct mixed-2D exact Gamma G_parallel=0 line");
    if (!std::isfinite(omega) || omega <= 0.0 || !std::isfinite(lz_bohr) || lz_bohr <= 0.0
        || !std::isfinite(tpiba) || tpiba <= 0.0 || !std::isfinite(ecut_ry) || ecut_ry <= 0.0
        || !std::isfinite(alpha) || alpha <= 0.0 || !std::isfinite(chi) || chi <= 0.0
        || kz_order <= 0)
    {
        throw std::invalid_argument(
            "Direct mixed-2D exact Gamma G_parallel=0 line received invalid parameters.");
    }

    const auto kz_nodes = build_gamma_kz_nodes(ecut_ry, kz_order);
    if (!kz_nodes.empty())
    {
        validate_radial_cutoff(basis, kz_nodes.back().coordinate_bohr);
    }

    std::size_t local_peak_bytes
        = result.matrix.local_values.capacity() * sizeof(std::complex<double>);

    int row_lmax = 0;
    int col_lmax = 0;
    const auto local_row_basis = collect_local_row_basis(result.matrix.desc, basis, row_lmax);
    const auto local_col_basis = collect_local_col_basis(result.matrix.desc, basis, col_lmax);
    const int nrow = result.matrix.desc.get_row_size();
    const int ncol = result.matrix.desc.get_col_size();

    if (nrow > 0 && ncol > 0)
    {
        const ReciprocalPoint gamma_zero{{0, 0, 0}, ModuleBase::Vector3<double>(0.0, 0.0, 0.0), 0.0};
        std::vector<std::complex<double>> rho0_row;
        std::vector<std::complex<double>> rho0_col;
        evaluate_subset_fourier(local_row_basis, gamma_zero, omega, row_lmax, rho0_row);
        evaluate_subset_fourier(local_col_basis, gamma_zero, omega, col_lmax, rho0_col);

        const double singular_prefactor = alpha * ModuleBase::TWO_PI * lz_bohr * chi;
        for (int lcol = 0; lcol < ncol; ++lcol)
        {
            const int gcol = result.matrix.desc.local2global_col(lcol);
            const auto r0_c = rho0_col[static_cast<std::size_t>(lcol)];
            if (r0_c == std::complex<double>(0.0, 0.0))
            {
                continue;
            }
            for (int lrow = 0; lrow < nrow; ++lrow)
            {
                const int grow = result.matrix.desc.local2global_row(lrow);
                if (grow <= gcol)
                {
                    const std::size_t idx
                        = static_cast<std::size_t>(lcol) * static_cast<std::size_t>(nrow)
                          + static_cast<std::size_t>(lrow);
                    result.matrix.local_values[idx]
                        += singular_prefactor * std::conj(rho0_row[static_cast<std::size_t>(lrow)]) * r0_c;
                }
            }
        }

        std::vector<std::complex<double>> rho_pos_row;
        std::vector<std::complex<double>> rho_pos_col;
        std::vector<std::complex<double>> rho_neg_row;
        std::vector<std::complex<double>> rho_neg_col;
        for (const auto& node: kz_nodes)
        {
            const double kz = node.coordinate_bohr;
            const double w_kz = alpha * 2.0 * lz_bohr * node.weight_bohr / (kz * kz);
            const ReciprocalPoint pt_pos{
                {0, 0, 0}, ModuleBase::Vector3<double>(0.0, 0.0, kz / tpiba), kz};
            const ReciprocalPoint pt_neg{
                {0, 0, 0}, ModuleBase::Vector3<double>(0.0, 0.0, -kz / tpiba), kz};
            evaluate_subset_fourier(local_row_basis, pt_pos, omega, row_lmax, rho_pos_row);
            evaluate_subset_fourier(local_col_basis, pt_pos, omega, col_lmax, rho_pos_col);
            evaluate_subset_fourier(local_row_basis, pt_neg, omega, row_lmax, rho_neg_row);
            evaluate_subset_fourier(local_col_basis, pt_neg, omega, col_lmax, rho_neg_col);

            for (int lcol = 0; lcol < ncol; ++lcol)
            {
                const int gcol = result.matrix.desc.local2global_col(lcol);
                const auto rp_c = rho_pos_col[static_cast<std::size_t>(lcol)];
                const auto rn_c = rho_neg_col[static_cast<std::size_t>(lcol)];
                const auto r0_c = rho0_col[static_cast<std::size_t>(lcol)];
                for (int lrow = 0; lrow < nrow; ++lrow)
                {
                    const int grow = result.matrix.desc.local2global_row(lrow);
                    if (grow > gcol)
                    {
                        break;
                    }
                    const std::size_t u_row = static_cast<std::size_t>(lrow);
                    const std::complex<double> rp_r = std::conj(rho_pos_row[u_row]);
                    const std::complex<double> rn_r = std::conj(rho_neg_row[u_row]);
                    const std::complex<double> r0_r = std::conj(rho0_row[u_row]);
                    if (rp_r == std::complex<double>(0.0, 0.0)
                        && rn_r == std::complex<double>(0.0, 0.0)
                        && r0_r == std::complex<double>(0.0, 0.0))
                    {
                        continue;
                    }
                    const std::size_t idx
                        = static_cast<std::size_t>(lcol) * static_cast<std::size_t>(nrow) + u_row;
                    result.matrix.local_values[idx]
                        += w_kz * (rp_r * rp_c + rn_r * rn_c - 2.0 * r0_r * r0_c);
                }
            }
        }
    }

    symmetrize_and_measure_hermitian_distributed(
        result.matrix, comm, result.hermitian_residual, local_peak_bytes);
    result.regular_g_count += 2 * kz_nodes.size();
    result.peak_local_mb = std::max(result.peak_local_mb, reduce_peak_local_mb(local_peak_bytes, comm));
    const double local_elapsed
        = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    double max_elapsed = 0.0;
    MPI_Allreduce(&local_elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, comm);
    result.elapsed_seconds += max_elapsed;
}

void write_reader_v1_distributed(const DistributedMatrix& matrix,
                                 const std::vector<int>& atom_naux,
                                 const int iq_one_based,
                                 const std::string& prefix)
{
    constexpr std::int32_t marker = -20129433;
    constexpr std::int32_t complex_flag = 1;
    static_assert(sizeof(std::complex<double>) == 2 * sizeof(double),
                  "LibRPA v1 Coulomb output expects complex<double> as two doubles.");
    if (matrix.dimension == 0
        || matrix.desc.blacs_ctxt < 0
        || matrix.desc.get_global_row_size() != static_cast<int>(matrix.dimension)
        || matrix.desc.get_global_col_size() != static_cast<int>(matrix.dimension)
        || matrix.local_values.size()
               != static_cast<std::size_t>(matrix.desc.get_local_size()))
    {
        throw std::invalid_argument("Direct G-sum reader-v1 distributed output received an invalid matrix.");
    }
    if (iq_one_based <= 0 || prefix.empty())
    {
        throw std::invalid_argument("Direct G-sum reader-v1 distributed output received invalid metadata.");
    }
    const std::size_t naux = validate_atom_naux(atom_naux, matrix.dimension);
    MPI_Comm comm = matrix.desc.comm();
    if (comm == MPI_COMM_NULL)
    {
        throw std::invalid_argument("Distributed matrix has no valid MPI communicator.");
    }

    int mpi_rank = 0;
    int mpi_size = 1;
    MPI_Comm_rank(comm, &mpi_rank);
    MPI_Comm_size(comm, &mpi_size);

    const std::size_t natoms = atom_naux.size();
    std::vector<std::size_t> atom_row_begin(natoms, 0);
    std::vector<std::size_t> global_to_atom(naux, 0);
    std::size_t cursor = 0;
    for (std::size_t atom = 0; atom < natoms; ++atom)
    {
        atom_row_begin[atom] = cursor;
        const std::size_t count = static_cast<std::size_t>(atom_naux[atom]);
        for (std::size_t local = 0; local < count; ++local)
        {
            global_to_atom[cursor + local] = atom;
        }
        cursor += count;
    }

    struct OwnedBlock
    {
        std::size_t atom_i = 0;
        std::int32_t pair_index = 0;
        std::int64_t offset = 0;
        std::size_t row_begin = 0;
        std::size_t column_begin = 0;
        std::size_t nrows = 0;
        std::size_t ncolumns = 0;
    };

    std::vector<OwnedBlock> owned_blocks;
    for (std::size_t atom_i = 0; atom_i < natoms; ++atom_i)
    {
        for (std::size_t atom_j = atom_i; atom_j < natoms; ++atom_j)
        {
            const std::size_t pair_index = upper_atom_pair_index(atom_i, atom_j, natoms);
            if (static_cast<int>(pair_index % static_cast<std::size_t>(mpi_size)) != mpi_rank)
            {
                continue;
            }
            owned_blocks.push_back({atom_i,
                                    static_cast<std::int32_t>(pair_index),
                                    0,
                                    atom_row_begin[atom_i],
                                    atom_row_begin[atom_j],
                                    static_cast<std::size_t>(atom_naux[atom_i]),
                                    static_cast<std::size_t>(atom_naux[atom_j])});
        }
    }

    const auto checked_add = [](const std::int64_t lhs, const std::size_t values) {
        if (values > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())
                         / sizeof(std::complex<double>))
        {
            throw std::overflow_error("Direct G-sum reader-v1 payload exceeds int64 range.");
        }
        const std::int64_t bytes
            = static_cast<std::int64_t>(values * sizeof(std::complex<double>));
        if (lhs > std::numeric_limits<std::int64_t>::max() - bytes)
        {
            throw std::overflow_error("Direct G-sum reader-v1 file offset exceeds int64 range.");
        }
        return lhs + bytes;
    };

    std::ofstream stream;
    std::string path;
    if (!owned_blocks.empty())
    {
        std::int64_t offset
            = static_cast<std::int64_t>(6 * sizeof(std::int32_t))
              + static_cast<std::int64_t>(natoms * sizeof(std::int32_t))
              + static_cast<std::int64_t>(owned_blocks.size())
                    * static_cast<std::int64_t>(sizeof(std::int32_t) + sizeof(std::int64_t));
        for (auto& block: owned_blocks)
        {
            block.offset = offset;
            offset = checked_add(offset, block.nrows * block.ncolumns);
        }

        std::ostringstream name;
        name << prefix << iq_one_based << "_rank" << mpi_rank << ".dat";
        path = name.str();
        stream.open(path, std::ios::out | std::ios::binary | std::ios::trunc);
        if (!stream.good())
        {
            throw std::runtime_error("Failed to open direct G-sum reader-v1 output: " + path);
        }
        const auto write_bytes = [&stream, &path](const void* data, const std::size_t bytes) {
            stream.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
            if (!stream.good())
            {
                throw std::runtime_error("Failed while writing direct G-sum reader-v1 output: " + path);
            }
        };
        const std::int32_t iq = iq_one_based;
        const std::int32_t naux_i32 = static_cast<std::int32_t>(naux);
        const std::int32_t natoms_i32 = static_cast<std::int32_t>(natoms);
        const std::int32_t nblocks_i32 = static_cast<std::int32_t>(owned_blocks.size());
        for (const auto value: {marker, iq, naux_i32, complex_flag, natoms_i32, nblocks_i32})
        {
            write_bytes(&value, sizeof(value));
        }
        for (const int count: atom_naux)
        {
            const std::int32_t count_i32 = count;
            write_bytes(&count_i32, sizeof(count_i32));
        }
        for (const auto& block: owned_blocks)
        {
            write_bytes(&block.pair_index, sizeof(block.pair_index));
            write_bytes(&block.offset, sizeof(block.offset));
        }
    }

    struct DistributedBlockEntry
    {
        std::uint32_t row;
        std::uint32_t col;
        double real;
        double imag;
    };
    static_assert(sizeof(DistributedBlockEntry) == 24,
                  "DistributedBlockEntry size must match packed MPI transfer.");

    MpiDatatypeGuard entry_type_guard;
    MPI_Type_contiguous(
        static_cast<int>(sizeof(DistributedBlockEntry)), MPI_BYTE, &entry_type_guard.type);
    MPI_Type_commit(&entry_type_guard.type);

    const int local_nrow = matrix.desc.get_row_size();
    const int local_ncol = matrix.desc.get_col_size();
    std::vector<int> local_grows(static_cast<std::size_t>(local_nrow), 0);
    std::vector<int> local_gcols(static_cast<std::size_t>(local_ncol), 0);
    for (int lrow = 0; lrow < local_nrow; ++lrow)
    {
        local_grows[static_cast<std::size_t>(lrow)] = matrix.desc.local2global_row(lrow);
    }
    for (int lcol = 0; lcol < local_ncol; ++lcol)
    {
        local_gcols[static_cast<std::size_t>(lcol)] = matrix.desc.local2global_col(lcol);
    }

    constexpr std::size_t max_batch_elements = 1000000;
    std::size_t batch_block_begin = 0;
    std::size_t batch_atom_begin = 0;
    std::vector<std::vector<DistributedBlockEntry>> send_buckets(static_cast<std::size_t>(mpi_size));
    std::vector<int> send_counts(static_cast<std::size_t>(mpi_size), 0);
    std::vector<int> recv_counts(static_cast<std::size_t>(mpi_size), 0);
    std::vector<int> send_displs(static_cast<std::size_t>(mpi_size), 0);
    std::vector<int> recv_displs(static_cast<std::size_t>(mpi_size), 0);

    while (batch_atom_begin < natoms)
    {
        std::size_t batch_atom_end = batch_atom_begin;
        std::size_t batch_upper_elems = 0;
        while (batch_atom_end < natoms)
        {
            const std::size_t atom_rows = static_cast<std::size_t>(atom_naux[batch_atom_end]);
            const std::size_t atom_cols = naux - atom_row_begin[batch_atom_end];
            const std::size_t next_elems = atom_rows * atom_cols;
            if (batch_atom_end > batch_atom_begin
                && batch_upper_elems + next_elems > max_batch_elements)
            {
                break;
            }
            batch_upper_elems += next_elems;
            ++batch_atom_end;
        }

        const int row_begin_g = static_cast<int>(atom_row_begin[batch_atom_begin]);
        const int row_end_g
            = static_cast<int>(batch_atom_end < natoms ? atom_row_begin[batch_atom_end] : naux);
        for (auto& bucket: send_buckets)
        {
            bucket.clear();
        }

        const auto row_it_begin
            = std::lower_bound(local_grows.begin(), local_grows.end(), row_begin_g);
        const auto row_it_end
            = std::lower_bound(row_it_begin, local_grows.end(), row_end_g);
        for (auto rit = row_it_begin; rit != row_it_end; ++rit)
        {
            const int lrow = static_cast<int>(rit - local_grows.begin());
            const std::size_t grow = static_cast<std::size_t>(*rit);
            const std::size_t atom_i = global_to_atom[grow];
            const int col_begin_g = static_cast<int>(atom_row_begin[atom_i]);
            const auto col_it_begin
                = std::lower_bound(local_gcols.begin(), local_gcols.end(), col_begin_g);
            for (auto cit = col_it_begin; cit != local_gcols.end(); ++cit)
            {
                const int lcol = static_cast<int>(cit - local_gcols.begin());
                const std::size_t gcol = static_cast<std::size_t>(*cit);
                const std::size_t atom_j = global_to_atom[gcol];
                const std::size_t pair_index = upper_atom_pair_index(atom_i, atom_j, natoms);
                const int dest = static_cast<int>(pair_index % static_cast<std::size_t>(mpi_size));
                const std::complex<double> val
                    = matrix.local_values[static_cast<std::size_t>(lcol) * static_cast<std::size_t>(local_nrow)
                                          + static_cast<std::size_t>(lrow)];
                send_buckets[static_cast<std::size_t>(dest)].push_back(
                    {static_cast<std::uint32_t>(grow),
                     static_cast<std::uint32_t>(gcol),
                     val.real(),
                     val.imag()});
            }
        }

        int total_send = 0;
        for (int r = 0; r < mpi_size; ++r)
        {
            const std::size_t ur = static_cast<std::size_t>(r);
            if (send_buckets[ur].size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            {
                throw std::overflow_error("Direct reader-v1 MPI send count exceeds int range.");
            }
            send_counts[ur] = static_cast<int>(send_buckets[ur].size());
            send_displs[ur] = total_send;
            total_send += send_counts[ur];
        }
        std::vector<DistributedBlockEntry> send_buffer;
        send_buffer.reserve(static_cast<std::size_t>(total_send));
        for (int r = 0; r < mpi_size; ++r)
        {
            const auto& bucket = send_buckets[static_cast<std::size_t>(r)];
            send_buffer.insert(send_buffer.end(), bucket.begin(), bucket.end());
        }

        MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, comm);
        int total_recv = 0;
        for (int r = 0; r < mpi_size; ++r)
        {
            const std::size_t ur = static_cast<std::size_t>(r);
            recv_displs[ur] = total_recv;
            total_recv += recv_counts[ur];
        }
        std::vector<DistributedBlockEntry> recv_buffer(static_cast<std::size_t>(total_recv));

        DistributedBlockEntry dummy_entry{0, 0, 0.0, 0.0};
        MPI_Alltoallv(send_buffer.empty() ? &dummy_entry : send_buffer.data(),
                      send_counts.data(),
                      send_displs.data(),
                      entry_type_guard.type,
                      recv_buffer.empty() ? &dummy_entry : recv_buffer.data(),
                      recv_counts.data(),
                      recv_displs.data(),
                      entry_type_guard.type,
                      comm);

        std::size_t batch_block_end = batch_block_begin;
        std::size_t batch_payload_elems = 0;
        while (batch_block_end < owned_blocks.size()
               && owned_blocks[batch_block_end].atom_i < batch_atom_end)
        {
            batch_payload_elems
                += owned_blocks[batch_block_end].nrows * owned_blocks[batch_block_end].ncolumns;
            ++batch_block_end;
        }
        std::vector<std::size_t> block_payload_offsets(batch_block_end - batch_block_begin, 0);
        std::size_t running_offset = 0;
        for (std::size_t b = batch_block_begin; b < batch_block_end; ++b)
        {
            block_payload_offsets[b - batch_block_begin] = running_offset;
            running_offset += owned_blocks[b].nrows * owned_blocks[b].ncolumns;
        }
        if (recv_buffer.size() != batch_payload_elems)
        {
            throw std::runtime_error("Direct reader-v1 distributed block exchange count mismatch.");
        }
        if (!owned_blocks.empty() && batch_payload_elems > 0)
        {
            std::vector<std::complex<double>> batch_payload(batch_payload_elems);
            for (const auto& entry: recv_buffer)
            {
                const std::size_t grow = static_cast<std::size_t>(entry.row);
                const std::size_t gcol = static_cast<std::size_t>(entry.col);
                const std::size_t atom_i = global_to_atom[grow];
                const std::size_t atom_j = global_to_atom[gcol];
                const std::size_t pair_index = upper_atom_pair_index(atom_i, atom_j, natoms);
                const std::size_t b = pair_index / static_cast<std::size_t>(mpi_size);
                const auto& block = owned_blocks[b];
                const std::size_t row_in_block = grow - block.row_begin;
                const std::size_t col_in_block = gcol - block.column_begin;
                const std::size_t payload_idx
                    = block_payload_offsets[b - batch_block_begin]
                      + row_in_block * block.ncolumns + col_in_block;
                batch_payload[payload_idx] = std::complex<double>(entry.real, entry.imag);
            }
            stream.write(reinterpret_cast<const char*>(batch_payload.data()),
                         static_cast<std::streamsize>(batch_payload.size() * sizeof(std::complex<double>)));
            if (!stream.good())
            {
                throw std::runtime_error("Failed while writing direct G-sum reader-v1 output: " + path);
            }
        }

        batch_block_begin = batch_block_end;
        batch_atom_begin = batch_atom_end;
    }
}

void write_distributed_metadata(const DistributedResult& result,
                                const Metadata& metadata,
                                const std::string& path)
{
    write_metadata_impl(result.matrix.dimension,
                        result.regular_g_count,
                        result.hermitian_residual,
                        result.elapsed_seconds,
                        true,
                        result.peak_local_mb,
                        metadata,
                        path);
}
#endif

std::string format_method_metadata(const MethodMetadata& metadata)
{
    if (metadata.method.empty() || !std::isfinite(metadata.ecut_ry)
        || metadata.ecut_ry <= 0.0 || metadata.kz_order <= 0
        || metadata.gamma_order <= 0 || metadata.gamma_order % 2 != 0
        || metadata.nq <= 0 || metadata.naux == 0 || metadata.source_revision.empty())
    {
        throw std::invalid_argument("invalid direct strict-2D Coulomb method metadata");
    }
    std::ostringstream output;
    output << "# ABACUS reader-v1 strict 2D Coulomb method\n"
           << "version = 1\n"
           << "method = " << metadata.method << '\n'
           << std::setprecision(17)
           << "ecut_ry = " << metadata.ecut_ry << '\n'
           << "kz_order = " << metadata.kz_order << '\n'
           << "gamma_order = " << metadata.gamma_order << '\n'
           << "nq = " << metadata.nq << '\n'
           << "naux = " << metadata.naux << '\n'
           << "source_revision = " << metadata.source_revision << '\n';
    return output.str();
}

std::string format_3d_method_metadata(const MethodMetadata3D& metadata)
{
    if (metadata.method.empty() || !std::isfinite(metadata.ecut_ry)
        || metadata.ecut_ry <= 0.0 || metadata.nq <= 0
        || metadata.naux == 0 || metadata.source_revision.empty())
    {
        throw std::invalid_argument("invalid direct 3D Coulomb method metadata");
    }
    std::ostringstream output;
    output << "# ABACUS reader-v1 3D Coulomb method\n"
           << "version = 1\n"
           << "method = " << metadata.method << '\n'
           << std::setprecision(17)
           << "ecut_ry = " << metadata.ecut_ry << '\n'
           << "nq = " << metadata.nq << '\n'
           << "naux = " << metadata.naux << '\n'
           << "source_revision = " << metadata.source_revision << '\n';
    return output.str();
}

} // namespace Direct2dCoulomb
