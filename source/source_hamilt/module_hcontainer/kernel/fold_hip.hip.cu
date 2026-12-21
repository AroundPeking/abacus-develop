#include "fold_hip.h"

#include "fold_runtime.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace hamilt
{
namespace FoldHip
{
namespace
{
constexpr int threads = 256;
constexpr int k_per_thread = 8; // fold: k points accumulated per thread
constexpr int r_per_thread = 8; // unfold: R entries accumulated per thread
constexpr int tile = 16;        // density

void check(gpuError_t status, const char* what)
{
    if (status != gpuSuccess)
    {
        throw std::runtime_error(std::string("GPU fold: ") + what + ": " + gpuGetErrorString(status));
    }
}

// Device storage released on scope exit.
struct Device
{
    void* ptr = nullptr;
    explicit Device(std::size_t bytes)
    {
        check(gpuMalloc(&ptr, std::max<std::size_t>(bytes, 1)), "gpuMalloc");
    }
    ~Device()
    {
        if (ptr)
        {
            (void)gpuFree(ptr);
        }
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    template <typename T>
    T* as() const
    {
        return static_cast<T*>(ptr);
    }
};

std::size_t free_bytes()
{
    std::size_t available = 0;
    std::size_t total = 0;
    check(gpuMemGetInfo(&available, &total), "gpuMemGetInfo");
    return available;
}

// phase[e * nk + k] = exp(2 pi i kvec_k . R_e)
__global__ void phase_kernel(const int* R, int nr, const double* kvec, int nk, double2* phase)
{
    const std::size_t id = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= static_cast<std::size_t>(nr) * nk)
    {
        return;
    }
    const int e = static_cast<int>(id / nk);
    const int k = static_cast<int>(id % nk);
    const double arg = 2.0 * 3.14159265358979323846
                       * (kvec[3 * k] * R[3 * e] + kvec[3 * k + 1] * R[3 * e + 1] + kvec[3 * k + 2] * R[3 * e + 2]);
    double s = 0.0;
    double c = 0.0;
    sincos(arg, &s, &c);
    phase[id] = make_double2(c, s);
}

template <bool Complex>
__global__ void fold_kernel(const Pair* pairs, const double2* phase, const double* x, int nk, int nrow,
                            std::size_t nloc, double2* out)
{
    const Pair p = pairs[blockIdx.y];
    const int size = p.rows * p.cols;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= size)
    {
        return;
    }
    const int k0 = blockIdx.z * k_per_thread;
    const int kn = min(k_per_thread, nk - k0);
    double re[k_per_thread] = {};
    double im[k_per_thread] = {};
    for (int r = 0; r < p.nR; ++r)
    {
        const std::size_t at = p.offset + static_cast<std::size_t>(r) * size + e;
        const double xr = Complex ? x[2 * at] : x[at];
        const double xi = Complex ? x[2 * at + 1] : 0.0;
        const double2* ph = phase + static_cast<std::size_t>(p.r0 + r) * nk + k0;
#pragma unroll
        for (int j = 0; j < k_per_thread; ++j)
        {
            if (j < kn)
            {
                const double2 c = ph[j];
                re[j] += c.x * xr - c.y * xi;
                im[j] += c.x * xi + c.y * xr;
            }
        }
    }
    const int row = e / p.cols;
    const int col = e % p.cols;
    const std::size_t dst = static_cast<std::size_t>(p.col0 + col) * nrow + p.row0 + row;
    for (int j = 0; j < kn; ++j)
    {
        out[(k0 + j) * nloc + dst] = make_double2(re[j], im[j]);
    }
}

// Adds sum_k phase * D_k to xt (complex, R-block row-major). Threads run down the columns of
// the block so the reads of D_k (column-major) are contiguous.
__global__ void unfold_kernel(const Pair* pairs, const double2* phase, const double2* dk, int nk, int nrow,
                              std::size_t nloc, double2* xt)
{
    const Pair p = pairs[blockIdx.y];
    const int size = p.rows * p.cols;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int r0 = blockIdx.z * r_per_thread;
    if (t >= size || r0 >= p.nR)
    {
        return;
    }
    const int rn = min(r_per_thread, p.nR - r0);
    const int row = t % p.rows;
    const int col = t / p.rows;
    const std::size_t src = static_cast<std::size_t>(p.col0 + col) * nrow + p.row0 + row;
    double re[r_per_thread] = {};
    double im[r_per_thread] = {};
    for (int k = 0; k < nk; ++k)
    {
        const double2 d = dk[k * nloc + src];
#pragma unroll
        for (int j = 0; j < r_per_thread; ++j)
        {
            if (j < rn)
            {
                const double2 c = phase[static_cast<std::size_t>(p.r0 + r0 + j) * nk + k];
                re[j] += c.x * d.x - c.y * d.y;
                im[j] += c.x * d.y + c.y * d.x;
            }
        }
    }
    const int e = row * p.cols + col;
    for (int j = 0; j < rn; ++j)
    {
        double2& v = xt[p.offset + static_cast<std::size_t>(r0 + j) * size + e];
        v.x += re[j];
        v.y += im[j];
    }
}

__global__ void store_plain_kernel(const double2* xt, std::size_t nnr, bool keep_complex, double* x)
{
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nnr)
    {
        return;
    }
    if (keep_complex)
    {
        x[2 * i] = xt[i].x;
        x[2 * i + 1] = xt[i].y;
    }
    else
    {
        x[i] = xt[i].x;
    }
}

// 2x2 spin blocks (uu ud / du dd) -> (rho_0 rho_x / rho_y rho_z), as module_dm::xyz_to_updown.
__global__ void store_soc_kernel(const Pair* pairs, const double2* xt, bool keep_complex, double* x)
{
    const Pair p = pairs[blockIdx.y];
    const int size = p.rows * p.cols;
    const int half = p.cols / 2;
    const int blocks = (p.rows / 2) * half;
    const std::size_t id = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= static_cast<std::size_t>(blocks) * p.nR)
    {
        return;
    }
    const int r = static_cast<int>(id / blocks);
    const int q = static_cast<int>(id % blocks);
    const int row = 2 * (q / half);
    const int col = 2 * (q % half);
    const std::size_t base = p.offset + static_cast<std::size_t>(r) * size;
    const std::size_t i0 = base + static_cast<std::size_t>(row) * p.cols + col;
    const std::size_t i1 = i0 + p.cols;
    const double2 uu = xt[i0];
    const double2 ud = xt[i0 + 1];
    const double2 du = xt[i1];
    const double2 dd = xt[i1 + 1];
    if (keep_complex)
    {
        // rho_y = -i (ud - du)
        const double2 v[4] = {make_double2(uu.x + dd.x, uu.y + dd.y), make_double2(ud.x + du.x, ud.y + du.y),
                              make_double2(ud.y - du.y, -(ud.x - du.x)), make_double2(uu.x - dd.x, uu.y - dd.y)};
        const std::size_t at[4] = {i0, i0 + 1, i1, i1 + 1};
        for (int j = 0; j < 4; ++j)
        {
            x[2 * at[j]] = v[j].x;
            x[2 * at[j] + 1] = v[j].y;
        }
    }
    else
    {
        x[i0] = uu.x + dd.x;
        x[i0 + 1] = ud.x + du.x;
        x[i1] = ud.y - du.y;
        x[i1 + 1] = uu.x - dd.x;
    }
}

__global__ void density_kernel(const double2* v, const double* w, int n, int nb, const int* rows, int nrow,
                               const int* cols, int ncol, double2* out)
{
    __shared__ double2 a[tile][tile + 1];
    __shared__ double2 b[tile][tile + 1];
    const int k = blockIdx.z;
    const double2* vk = v + static_cast<std::size_t>(k) * n * nb;
    const double* wk = w + static_cast<std::size_t>(k) * nb;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int lr = blockIdx.x * tile + tx;
    const int lc = blockIdx.y * tile + ty;
    // the rows and columns this thread loads: row tile index tx, column tile index tx
    const int load_row = blockIdx.x * tile + tx;
    const int load_col = blockIdx.y * tile + tx;
    const int gi = load_row < nrow ? rows[load_row] : -1;
    const int gj = load_col < ncol ? cols[load_col] : -1;
    double2 acc = make_double2(0.0, 0.0);
    for (int b0 = 0; b0 < nb; b0 += tile)
    {
        const int band = b0 + ty;
        double2 va = make_double2(0.0, 0.0);
        double2 vb = make_double2(0.0, 0.0);
        if (band < nb)
        {
            if (gi >= 0)
            {
                const double2 z = vk[static_cast<std::size_t>(band) * n + gi];
                va = make_double2(wk[band] * z.x, -wk[band] * z.y);
            }
            if (gj >= 0)
            {
                vb = vk[static_cast<std::size_t>(band) * n + gj];
            }
        }
        a[tx][ty] = va;
        b[tx][ty] = vb;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < tile; ++j)
        {
            const double2 x = a[tx][j];
            const double2 y = b[ty][j];
            acc.x += x.x * y.x - x.y * y.y;
            acc.y += x.x * y.y + x.y * y.x;
        }
        __syncthreads();
    }
    if (lr < nrow && lc < ncol)
    {
        out[static_cast<std::size_t>(k) * nrow * ncol + static_cast<std::size_t>(lc) * nrow + lr] = acc;
    }
}

int blocks_for(std::size_t n)
{
    return static_cast<int>((n + threads - 1) / threads);
}

int max_size(const std::vector<Pair>& pairs)
{
    int m = 0;
    for (const Pair& p : pairs)
    {
        m = std::max(m, p.rows * p.cols);
    }
    return m;
}

int max_r(const std::vector<Pair>& pairs)
{
    int m = 0;
    for (const Pair& p : pairs)
    {
        m = std::max(m, p.nR);
    }
    return m;
}

// k points per pass so that phases and k-space matrices use at most half of the free memory.
int k_chunk(int nk, std::size_t nr, std::size_t nloc, std::size_t fixed)
{
    const std::size_t available = free_bytes();
    if (available < fixed + (1u << 26))
    {
        throw std::runtime_error("GPU fold: not enough device memory");
    }
    const std::size_t budget = (available - fixed) / 2;
    const std::size_t per_k = (nr + nloc) * sizeof(double2);
    const std::size_t chunk = std::max<std::size_t>(1, budget / per_k);
    return static_cast<int>(std::min<std::size_t>(nk, chunk));
}

void make_phase(const int* R, int nr, const double* kvec_device, int nk, double2* phase)
{
    const std::size_t n = static_cast<std::size_t>(nr) * nk;
    if (n == 0)
    {
        return;
    }
    phase_kernel<<<dim3(blocks_for(n)), dim3(threads)>>>(R, nr, kvec_device, nk, phase);
    check(gpuGetLastError(), "phase kernel");
}
} // namespace

void fold(const std::vector<Pair>& pairs, const std::vector<int>& R, const void* x, bool x_complex,
          std::size_t nnr, const std::vector<double>& kvec, int nrow, int ncol, std::complex<double>* out)
{
    const int nk = static_cast<int>(kvec.size() / 3);
    const std::size_t nloc = static_cast<std::size_t>(nrow) * ncol;
    std::fill(out, out + nloc * nk, std::complex<double>(0.0, 0.0));
    if (pairs.empty() || nk == 0)
    {
        return;
    }
    const int nr = static_cast<int>(R.size() / 3);
    const std::size_t x_bytes = nnr * (x_complex ? 2 : 1) * sizeof(double);
    Device dx(x_bytes);
    Device dpairs(pairs.size() * sizeof(Pair));
    Device dR(R.size() * sizeof(int));
    Device dk(kvec.size() * sizeof(double));
    check(gpuMemcpy(dx.ptr, x, x_bytes, gpuMemcpyHostToDevice), "upload X(R)");
    check(gpuMemcpy(dpairs.ptr, pairs.data(), pairs.size() * sizeof(Pair), gpuMemcpyHostToDevice), "upload pairs");
    check(gpuMemcpy(dR.ptr, R.data(), R.size() * sizeof(int), gpuMemcpyHostToDevice), "upload R");
    check(gpuMemcpy(dk.ptr, kvec.data(), kvec.size() * sizeof(double), gpuMemcpyHostToDevice), "upload k");

    const int chunk = k_chunk(nk, nr, nloc, 0);
    Device dphase(static_cast<std::size_t>(nr) * chunk * sizeof(double2));
    Device dout(nloc * chunk * sizeof(double2));
    const int width = max_size(pairs);
    for (int k0 = 0; k0 < nk; k0 += chunk)
    {
        const int kn = std::min(chunk, nk - k0);
        make_phase(dR.as<int>(), nr, dk.as<double>() + 3 * k0, kn, dphase.as<double2>());
        check(gpuMemset(dout.ptr, 0, nloc * kn * sizeof(double2)), "clear H(k)");
        const dim3 grid((width + threads - 1) / threads, static_cast<unsigned>(pairs.size()),
                        (kn + k_per_thread - 1) / k_per_thread);
        if (x_complex)
        {
            fold_kernel<true><<<grid, dim3(threads)>>>(dpairs.as<Pair>(), dphase.as<double2>(),
                               dx.as<double>(), kn, nrow, nloc, dout.as<double2>());
        }
        else
        {
            fold_kernel<false><<<grid, dim3(threads)>>>(dpairs.as<Pair>(), dphase.as<double2>(),
                               dx.as<double>(), kn, nrow, nloc, dout.as<double2>());
        }
        check(gpuGetLastError(), "fold kernel");
        check(gpuMemcpy(out + nloc * k0, dout.ptr, nloc * kn * sizeof(double2), gpuMemcpyDeviceToHost),
              "download H(k)");
    }
}

void unfold(const std::vector<Pair>& pairs, const std::vector<int>& R, const std::vector<const std::complex<double>*>& dk,
            const std::vector<double>& kvec, int nrow, int ncol, void* x, std::size_t nnr, Store store)
{
    const bool keep_complex = store == Store::complex || store == Store::soc_complex;
    const std::size_t x_bytes = nnr * (keep_complex ? 2 : 1) * sizeof(double);
    const int nk = static_cast<int>(kvec.size() / 3);
    const std::size_t nloc = static_cast<std::size_t>(nrow) * ncol;
    if (pairs.empty())
    {
        return;
    }
    const int nr = static_cast<int>(R.size() / 3);
    Device dxt(nnr * sizeof(double2));
    Device dx(x_bytes);
    Device dpairs(pairs.size() * sizeof(Pair));
    Device dR(R.size() * sizeof(int));
    Device dkv(kvec.size() * sizeof(double));
    check(gpuMemset(dxt.ptr, 0, nnr * sizeof(double2)), "clear X(R)");
    check(gpuMemcpy(dpairs.ptr, pairs.data(), pairs.size() * sizeof(Pair), gpuMemcpyHostToDevice), "upload pairs");
    check(gpuMemcpy(dR.ptr, R.data(), R.size() * sizeof(int), gpuMemcpyHostToDevice), "upload R");
    check(gpuMemcpy(dkv.ptr, kvec.data(), kvec.size() * sizeof(double), gpuMemcpyHostToDevice), "upload k");

    if (nk > 0)
    {
        const int chunk = k_chunk(nk, nr, nloc, 0);
        Device dphase(static_cast<std::size_t>(nr) * chunk * sizeof(double2));
        Device ddk(nloc * chunk * sizeof(double2));
        const int width = max_size(pairs);
        const int depth = (max_r(pairs) + r_per_thread - 1) / r_per_thread;
        for (int k0 = 0; k0 < nk; k0 += chunk)
        {
            const int kn = std::min(chunk, nk - k0);
            make_phase(dR.as<int>(), nr, dkv.as<double>() + 3 * k0, kn, dphase.as<double2>());
            for (int j = 0; j < kn; ++j)
            {
                check(gpuMemcpy(ddk.as<double2>() + nloc * j, dk[k0 + j], nloc * sizeof(double2), gpuMemcpyHostToDevice),
                      "upload D(k)");
            }
            const dim3 grid((width + threads - 1) / threads, static_cast<unsigned>(pairs.size()), depth);
            unfold_kernel<<<grid, dim3(threads)>>>(dpairs.as<Pair>(), dphase.as<double2>(),
                               ddk.as<double2>(), kn, nrow, nloc, dxt.as<double2>());
            check(gpuGetLastError(), "unfold kernel");
        }
    }
    if (store == Store::real || store == Store::complex)
    {
        store_plain_kernel<<<dim3(blocks_for(nnr)), dim3(threads)>>>(dxt.as<double2>(), nnr,
                           keep_complex, dx.as<double>());
    }
    else
    {
        std::size_t most = 0;
        for (const Pair& p : pairs)
        {
            most = std::max(most, static_cast<std::size_t>(p.rows / 2) * (p.cols / 2) * p.nR);
        }
        // Elements outside the pairs' blocks do not exist: the pairs tile the container.
        const dim3 grid(blocks_for(most), static_cast<unsigned>(pairs.size()));
        store_soc_kernel<<<grid, dim3(threads)>>>(dpairs.as<Pair>(), dxt.as<double2>(),
                           keep_complex, dx.as<double>());
    }
    check(gpuGetLastError(), "store kernel");
    check(gpuMemcpy(x, dx.ptr, x_bytes, gpuMemcpyDeviceToHost), "download X(R)");
}

void density(const std::complex<double>* v, const double* w, int n, int nb, const std::vector<int>& rows,
             const std::vector<int>& cols, const std::vector<std::complex<double>*>& out)
{
    const int nk = static_cast<int>(out.size());
    const int nrow = static_cast<int>(rows.size());
    const int ncol = static_cast<int>(cols.size());
    const std::size_t nloc = static_cast<std::size_t>(nrow) * ncol;
    if (nk == 0 || nloc == 0)
    {
        return;
    }
    const std::size_t per_k = (static_cast<std::size_t>(n) * nb + nloc) * sizeof(double2) + nb * sizeof(double);
    const std::size_t available = free_bytes();
    const int chunk = static_cast<int>(std::max<std::size_t>(1, std::min<std::size_t>(nk, available / 2 / per_k)));
    Device drows(rows.size() * sizeof(int));
    Device dcols(cols.size() * sizeof(int));
    Device dv(static_cast<std::size_t>(n) * nb * chunk * sizeof(double2));
    Device dw(static_cast<std::size_t>(nb) * chunk * sizeof(double));
    Device dout(nloc * chunk * sizeof(double2));
    check(gpuMemcpy(drows.ptr, rows.data(), rows.size() * sizeof(int), gpuMemcpyHostToDevice), "upload rows");
    check(gpuMemcpy(dcols.ptr, cols.data(), cols.size() * sizeof(int), gpuMemcpyHostToDevice), "upload cols");
    for (int k0 = 0; k0 < nk; k0 += chunk)
    {
        const int kn = std::min(chunk, nk - k0);
        check(gpuMemcpy(dv.ptr, v + static_cast<std::size_t>(n) * nb * k0,
                        static_cast<std::size_t>(n) * nb * kn * sizeof(double2), gpuMemcpyHostToDevice),
              "upload vectors");
        check(gpuMemcpy(dw.ptr, w + static_cast<std::size_t>(nb) * k0, static_cast<std::size_t>(nb) * kn * sizeof(double),
                        gpuMemcpyHostToDevice),
              "upload weights");
        const dim3 grid((nrow + tile - 1) / tile, (ncol + tile - 1) / tile, kn);
        density_kernel<<<grid, dim3(tile, tile)>>>(dv.as<double2>(), dw.as<double>(), n, nb,
                           drows.as<int>(), nrow, dcols.as<int>(), ncol, dout.as<double2>());
        check(gpuGetLastError(), "density kernel");
        for (int j = 0; j < kn; ++j)
        {
            check(gpuMemcpy(out[k0 + j], dout.as<double2>() + nloc * j, nloc * sizeof(double2), gpuMemcpyDeviceToHost),
                  "download D(k)");
        }
    }
}
} // namespace FoldHip
} // namespace hamilt
