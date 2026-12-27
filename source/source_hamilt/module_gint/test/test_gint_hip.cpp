#include "source_hamilt/module_gint/kernel/gint_hip.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

namespace
{
const double step = 0.1;
const int radial_points = 40;
const double cutoff = 2.0;

// Quadratic radial functions, which the cubic interpolation reproduces exactly.
double radial(const int function, const double r)
{
    const double c[3][3] = {{0.5, -0.2, 0.3}, {-1.0, 0.7, 0.1}, {0.8, 0.4, -0.25}};
    return c[function][0] + c[function][1] * r + c[function][2] * r * r;
}

double radial_slope(const int function, const double r)
{
    const double c[3][2] = {{-0.2, 0.3}, {0.7, 0.1}, {0.4, -0.25}};
    return c[function][0] + 2.0 * c[function][1] * r;
}

// Reference value of one orbital: Y_00 on type 0, Y_10 on type 1.
double orbital(const int type, const int index, const double* mesh, const double* atom)
{
    const double x = mesh[0] - atom[0];
    const double y = mesh[1] - atom[1];
    const double z = mesh[2] - atom[2];
    const double r = std::max(std::sqrt(x * x + y * y + z * z), 1e-9);
    if (r > cutoff)
    {
        return 0.0;
    }
    if (type == 0)
    {
        return radial(index, r) * 0.28209479177387814;
    }
    return radial(2, r) * 0.48860251190291992 * z / r;
}

ModuleGint::HipGrid::Orbitals make_orbitals()
{
    ModuleGint::HipGrid::Orbitals result;
    result.radial_points = radial_points;
    result.max_orbitals = 2;
    result.rcut = {cutoff, cutoff};
    // The two types use different radial steps.
    result.dr = {step, 0.5 * step};
    result.counts = {2, 1};
    result.lmax = {0, 1};
    result.radial = {1, 1, 1, 0};
    result.ylm = {0, 0, 1, 0};
    const int functions[] = {0, 1, 2, 2};
    for (int entry = 0; entry < 4; ++entry)
    {
        const double dr = result.dr[entry / 2];
        for (int i = 0; i < radial_points + 2; ++i)
        {
            result.psi.push_back(radial(functions[entry], i * dr));
            result.dpsi.push_back(radial_slope(functions[entry], i * dr));
        }
    }
    result.radial_points += 2;
    result.mesh = {0.0, 0.0, 0.0, 0.9, 0.4, 0.2};
    return result;
}
} // namespace

int main()
{
    using namespace ModuleGint::HipGrid;
    // Distinguish opposite translations of the same atom pair. Supplying
    // hard-coded offsets to the kernel alone cannot check the host packing.
    struct Image
    {
        int iat;
        int cell;
        int get_iat() const { return iat; }
        int get_R() const { return cell; }
    };
    struct Shape
    {
        int find_matrix_offset(int i, int j, int r) const
        {
            return i == 2 && j == 3 && r == -3 ? 4 : (i == 3 && j == 2 && r == 3 ? 7 : -1);
        }
    };
    const Image row{2, -1};
    const Image col{3, 2};
    const Shape shape;
    if (pair_offset(shape, row, col) != 4 || pair_offset(shape, col, row) != 7)
    {
        return 1;
    }
    const int rows = 2;
    const int grids = 3;
    const int points[] = {2, 0, 3, 1, 5, 4};
    const Orbitals orbitals = make_orbitals();
    // Atom A carries two s orbitals, atom B a p_z orbital. In grid 0 atom A sits on a meshgrid,
    // and in grid 2 atom B is out of reach of the second meshgrid.
    const double atom_a[grids][3] = {{0.0, 0.0, 0.0}, {0.3, -0.4, 0.2}, {-0.5, 0.1, 0.6}};
    const double atom_b[grids][3] = {{0.5, 0.2, -0.7}, {-0.6, 0.3, 0.9}, {-1.0, -0.8, -0.3}};
    std::vector<double> values;
    for (int g = 0; g < grids; ++g)
    {
        for (int r = 0; r < rows; ++r)
        {
            const double* mesh = orbitals.mesh.data() + 3 * r;
            values.push_back(orbital(0, 0, mesh, atom_a[g]));
            values.push_back(orbital(0, 1, mesh, atom_a[g]));
            values.push_back(orbital(1, 0, mesh, atom_b[g]));
        }
    }
    if (values[3 * 5 + 2] != 0.0 || values[3 * 4 + 2] == 0.0)
    {
        return 1;
    }
    std::shared_ptr<Plan> plan = allocate(grids, rows, 128, 6, 9, 12, 6, orbitals);
    if (!plan || batch_size(*plan) < 2)
    {
        return 1;
    }
    // The batches use different padding.
    for (int first : {0, 2})
    {
        const int n = first == 0 ? 2 : 1;
        const int pitch = first == 0 ? 128 : 64;
        std::vector<Pair> pairs;
        std::vector<ModuleGint::HipGrid::Image> images;
        for (int b = 0; b < n; ++b)
        {
            const double* a = atom_a[first + b];
            const double* c = atom_b[first + b];
            images.push_back({b, 0, 0, a[0], a[1], a[2]});
            images.push_back({b, 2, 1, c[0], c[1], c[2]});
            pairs.push_back({b, 0, 0, 2, 2, 0, 1});
            pairs.push_back({b, 0, 2, 2, 1, 4, 1});
            pairs.push_back({b, 2, 2, 1, 1, 6, 1});
            pairs.push_back({b, 2, 0, 1, 2, 7, 0});
        }
        const std::vector<int> batch_points(points + first * rows, points + (first + n) * rows);
        upload(*plan, n, pitch, batch_points, images, pairs);
    }

    double rho[] = {10, 20, 30, 40, 50, 60};
    double ref[6];
    std::copy(rho, rho + 6, ref);
    double hr[9] = {};
    double error = 0.0;
    auto compare = [&](double actual, double expected) {
        const double delta = std::abs(actual - expected);
        error = std::isfinite(delta) ? std::max(error, delta) : HUGE_VAL;
    };
    for (double scale : {1.0, -0.5})
    {
        double v[] = {scale, -0.125, 0.25, 2.0, -1.0, 4.0};
        // Sentinels detect reads from the wrong triangle or the reverse pair.
        const double dm[] = {scale, 99, 2, 3, 4, 5, 6, 88, 77};
        double expected[9] = {};
        for (int r = 0; r < 6; ++r)
        {
            const double x = values[3 * r];
            const double y = values[3 * r + 1];
            const double z = values[3 * r + 2];
            const double h[] = {x*x, x*y, y*x, y*y, x*z, y*z, z*z};
            const int k = points[r];
            for (int j = 0; j < 7; ++j)
            {
                expected[j] += h[j] * v[k] * 0.25;
            }
            ref[k] += scale*x*x + 4*x*y + 3*y*y + 8*x*z + 10*y*z + 6*z*z;
        }
        potential(*plan, v, 0.25, hr);
        density(*plan, dm, rho, true);
        // In LR the two orientations and both diagonal-block triangles differ.
        double response[6] = {};
        density(*plan, dm, response, false);
        for (int r = 0; r < 6; ++r)
        {
            const double x = values[3 * r];
            const double y = values[3 * r + 1];
            const double z = values[3 * r + 2];
            compare(response[points[r]], scale*x*x + 101*x*y + 3*y*y + 92*x*z + 82*y*z + 6*z*z);
        }
        for (int j = 0; j < 9; ++j)
        {
            compare(hr[j], expected[j]);
        }
        for (int j = 0; j < 6; ++j)
        {
            compare(rho[j], ref[j]);
        }
    }
    std::cout << "HIP grid potential and density, max absolute error " << error << std::endl;
    return error > 1e-12 ? 1 : 0;
}
