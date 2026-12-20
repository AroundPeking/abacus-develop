#pragma once

#include <cstddef>
#include <memory>
#include <vector>

namespace ModuleGint
{
namespace HipGrid
{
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

struct Plan;
std::shared_ptr<Plan> allocate(int grids, int rows, int pitch, int points, int nnr, int max_pairs);
void upload(Plan& plan, int start, int count, const double* phi, const int* points,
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
