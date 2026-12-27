#ifndef ABACUS_SOURCE_HAMILT_MODULE_GINT_KERNEL_GINT_HIP_SAMPLE_CUH
#define ABACUS_SOURCE_HAMILT_MODULE_GINT_KERNEL_GINT_HIP_SAMPLE_CUH

#include "gint_hip.h"
#include "source_base/kernels/cuda/sph_harm_gpu.cuh"

#include <hip/hip_runtime.h>

namespace ModuleGint
{
namespace HipGrid
{
namespace
{
// Device copies of Orbitals.
struct Tables
{
    int radial_points;
    int max_orbitals;
    const double* rcut;
    const double* dr;
    const int* counts;
    const int* lmax;
    const int* radial;
    const int* ylm;
    const double* psi;
    const double* dpsi;
    const double* mesh;
};

// The same interpolation and spherical harmonics as GintAtom::set_phi. The target is zero on entry,
// so that points beyond the cutoff need no store. The strides select the row-major layout of the
// potential or the column-major layout of the density.
constexpr int sample_threads = 128;
__global__ void sample_orbitals(const Image* images, const Tables t, int rows, size_t panel, int row_stride,
                                int column_stride, double* phi)
{
    const Image image = images[blockIdx.x];
    const int first = image.type * t.max_orbitals;
    const int orbitals = t.counts[image.type];
    double* target = phi + image.grid * panel + static_cast<size_t>(image.column) * column_stride;
    for (int r = threadIdx.x; r < rows; r += blockDim.x)
    {
        const double x = t.mesh[3 * r] - image.x;
        const double y = t.mesh[3 * r + 1] - image.y;
        const double z = t.mesh[3 * r + 2] - image.z;
        const double norm = sqrt(x * x + y * y + z * z);
        const double dist = norm < 1e-9 ? 1e-9 : norm;
        if (dist > t.rcut[image.type])
        {
            continue;
        }
        double ylm[(max_l + 1) * (max_l + 1)];
        ModuleBase::sph_harm_direct(t.lmax[image.type], x / dist, y / dist, z / dist, ylm);
        const double dr = t.dr[image.type];
        const double position = dist / dr;
        const int ip = static_cast<int>(position);
        const double dx = position - ip;
        const double dx2 = dx * dx;
        const double dx3 = dx2 * dx;
        const double c3 = 3.0 * dx2 - 2.0 * dx3;
        const double c1 = 1.0 - c3;
        const double c2 = (dx - 2.0 * dx2 + dx3) * dr;
        const double c4 = (dx3 - dx2) * dr;
        double value = 0.0;
        for (int iw = 0; iw < orbitals; ++iw)
        {
            if (t.radial[first + iw])
            {
                const double* psi = t.psi + static_cast<size_t>(first + iw) * t.radial_points + ip;
                const double* dpsi = t.dpsi + static_cast<size_t>(first + iw) * t.radial_points + ip;
                value = c1 * psi[0] + c2 * dpsi[0] + c3 * psi[1] + c4 * dpsi[1];
            }
            target[static_cast<size_t>(iw) * column_stride + static_cast<size_t>(r) * row_stride]
                = value * ylm[t.ylm[first + iw]];
        }
    }
    return;
}
} // namespace
} // namespace HipGrid
} // namespace ModuleGint

#endif // ABACUS_SOURCE_HAMILT_MODULE_GINT_KERNEL_GINT_HIP_SAMPLE_CUH
