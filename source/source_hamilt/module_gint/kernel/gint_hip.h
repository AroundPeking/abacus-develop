#pragma once

#include <cstddef>
#include <memory>
#include <vector>

namespace ModuleGint
{
namespace HipGrid
{
// Offset of the block of two atom images. The cell difference has the sign of PhiOperator's H and density lookups.
template <class Shape, class Atom>
int pair_offset(const Shape& shape, const Atom& row, const Atom& col)
{
    return shape.find_matrix_offset(row.get_iat(), col.get_iat(), row.get_R() - col.get_R());
}

// One translated pair, with offsets into a padded grid row and a serial HContainer.
struct Pair
{
    int grid;
    int i;
    int j;
    int ni;
    int nj;
    int offset;
    int upper;
};

// One atom image on a big grid. column is its first orbital in the padded grid row.
// The position is relative to the big grid.
struct Image
{
    int grid;
    int column;
    int type;
    double x;
    double y;
    double z;
};

constexpr int max_l = 5;

// Everything needed to evaluate the orbitals on the meshgrids of a big grid.
struct Orbitals
{
    int radial_points = 0;     // stride of psi and dpsi
    int max_orbitals = 0;      // stride of the per-orbital tables
    std::vector<double> rcut;  // per atom type
    std::vector<double> dr;    // step of the uniform radial mesh per atom type
    std::vector<int> counts;   // orbitals per atom type
    std::vector<int> lmax;     // per atom type, at most max_l
    std::vector<int> radial;   // 1 if the orbital starts a new radial function
    std::vector<int> ylm;      // index of the spherical harmonic
    std::vector<double> psi;   // radial functions and their derivatives
    std::vector<double> dpsi;
    std::vector<double> mesh;  // x, y, z of the meshgrids of a big grid
};

struct Plan;
// grids counts the big grids that carry orbitals. pitch is the largest padded row.
std::shared_ptr<Plan> allocate(int grids, int rows, int pitch, int points, int nnr, int max_pairs, int max_images,
                               const Orbitals& orbitals);
// Append a batch of big grids. pitch is the padded row of this batch, points lists its meshgrids.
void upload(Plan& plan, int count, int pitch, const std::vector<int>& points, const std::vector<Image>& images,
            const std::vector<Pair>& pairs);
int batch_size(const Plan& plan);
void potential(Plan& plan, const double* v, double volume, double* hr);
// A nonsymmetric transition density needs all directed image pairs.
void density(Plan& plan, const double* dm, double* rho, bool symmetric);
bool reserve_force(Plan& plan, int& pitch);
void upload_force(Plan& plan, int first, int grids, const double* values, const int* owners);
void force(Plan& plan, const double* dm, const double* v, double volume, double* result, int atoms);
} // namespace HipGrid
} // namespace ModuleGint
