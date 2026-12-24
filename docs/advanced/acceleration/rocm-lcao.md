# ROCm grid integration for LCAO

For a multi-k calculation built with `USE_ROCM=ON` and
`ENABLE_LCAO=ON`, set `device gpu` and `gamma_only 0` in INPUT.
The FP64 grid integration then runs on the GPU. Export the following
environment variables to every MPI rank before launch to change the defaults.

```sh
export ABACUS_HIP_GINT=0   # grid integration on the CPU
export ABACUS_ELPA_CPU=1   # native ELPA on the CPU
```

* The GPU grid integration covers the local
  potential and the charge density from a symmetric density matrix. The
  orbitals are evaluated on the current GPU for up to 16 big grids at a time
  and are not kept, so the device memory does not grow with the number of
  grid points times orbitals. The implementation uses hipBLAS for the batched
  products.
  Check for `HIP Gint FP64 ready` on each rank. Unsupported grid sizes and
  insufficient memory for the initial workspace use the CPU implementation.
  It covers multi-k `nspin 1`, `nspin 2` and `nspin 4` (spin-orbit coupling and
  noncollinear spin), one spin component at a time. For Gamma-only
  `nspin 2` it also supports directed transition densities. Force and
  stress kernels and other precisions keep their existing paths.
* `ABACUS_ELPA_CPU=1` keeps the native `ks_solver elpa` diagonalization on
  the CPU in a build with AMD GPU ELPA. Grid integration and GDLA exchange
  can still use the GPU. Compare this setting with GPU diagonalization for
  the actual matrix size and MPI pool layout.
* With OpenMP, `ABACUS_ELPA_THREADS` optionally limits the native ELPA
  solve and BLAS calls that honor the OpenMP team size. For example, try
  `ABACUS_ELPA_THREADS=4` when local blocks are small. The calling thread
  recovers its previous limit after each solve. Use the same positive
  integer on every rank. Invalid values and values above the current
  OpenMP limit leave the team size unchanged. This option also applies to
  native ELPA builds without ROCm.

For HSE, select `exx_backend gdla_gpu` separately in a build with GDLA
support. Compare converged energies, eigenvalues, occupations and iteration
counts against a matching reference. Compare the sum of both grid timers
and the total runtime with and without the grid override, keeping the solver
and MPI layout fixed. Include the first iteration and peak device memory
when evaluating the cost of the orbital cache.

## Gamma-point PBE0 linear response

For an LCAO single point built with MPI, LibRI and `ENABLE_GDLA=ON`,
use the following settings together with the system-specific basis, spin,
electron count, hybrid fraction and LR window in INPUT.

```text
calculation                  scf
esolver_type                 ks-lr
basis_type                   lcao
gamma_only                   1
symmetry                     -1
dft_functional               pbe0
xc_kernel                    pbe0
exx_singularity_correction   spencer
exx_real_number              1
exx_backend                  gdla_gpu
```

The real Gamma backend distributes atom pairs over a two-dimensional
process grid for both KS and LR exchange. It supports `nspin 1` and
`nspin 2` with standard screening. LR uses a zero density cutoff to
preserve linearity for small Davidson and Z-vector directions. Check for
both `Gamma 2D exchange backend gdla_gpu` and `LR Gamma 2D exchange backend
gdla_gpu` at runtime. Check the `gdla_contract` and `gdla_response` timers
when they exceed the timer reporting threshold.

With `cal_force 1`, the analytical exchange derivatives still use LibRI.
Use a Libxc build with third derivatives (KXC) for LR gradients. Stress,
rotated auxiliary bases and multiple exchange channels are unsupported.
The grid integration on the DCU for the two-spin Gamma path requires
`device gpu`. Turn it off with `ABACUS_HIP_GINT=0`. It retains both image
directions for a nonsymmetric transition density. Confirm the device has
room for the grid and the exchange workspace together.

### Real Gamma force integration

For two-spin FP64 calculations with `device gpu` and no stress,
`ABACUS_HIP_GINT_FORCE=1` enables local-potential forces
on the DCU. The grid plan samples orbitals and their three derivatives
at the current geometry, then reuses the samples across applications.
The force path accepts either one or both spin channels and uses both
directions of a transition density. It accumulates into the supplied
force array. Look for `HIP Gint force FP64 ready` and the `Gint hip_force`
timer. Ranks without a suitable grid or enough free memory for the cache
retain the CPU path. Include setup when comparing short calculations.

## HSE auxiliary integrals on ROCm

A ROCm LCAO build with LibRI and hipBLAS evaluates the radial tables of the
auxiliary integrals on the device if the input has `device gpu`. Set
`ABACUS_RI_BATCH=0` to use the CPU, or `ABACUS_RI_BATCH=1` to use the device
for a CPU run. `ABACUS_RI_ANGULAR=1` is a separate opt-in. Bind each rank to
its device before constructing the exchange integrals. Keep the input
thresholds and the exchange backend fixed for comparisons.

* `ABACUS_RI_BATCH` reuses the transformed product of two orbitals across
  consecutive third orbitals. It groups full radial tables by angular
  order and mesh and evaluates the values and derivatives with FP64 GEMM.
  The sparse interpolation stencil for on-site auxiliary-basis selection
  stays on the CPU. Unsupported grids and oversized workspaces use the
  scalar quadrature. Check for `RI batch HIP` on every rank.
* `ABACUS_RI_ANGULAR` reuses normalized real spherical harmonics for the
  current displacement on each CPU worker during overlap evaluation.
  This cache contains no density matrices or potential-dependent data.
* Set `ABACUS_RI_CHECK=1` with batching to recompute one entire column per
  full-table group on the CPU. This checks the value and radial derivative
  at every radius, including the special origin limit. An error above
  `1e-10 * (1 + abs(reference))` or a nonfinite result fails the check.
  Unset this diagnostic for timing.

Use `Exx_LRI::init`, `Exx_LRI::cal_exx_ions` and the EXX update intervals
to separate preparation from repeated work. The preparation savings are
paid once for a fixed structure. Check both energy and band occupations
against a run on the same k mesh with the same number of exchange updates.

## Batched generalized eigensolves across k points

For small complex LCAO matrices, independent k points from a single SCF
iteration can share a double-precision rocSOLVER call. Configure with
`-DENABLE_ROCSOLVER_K_BATCH=ON` in addition to ROCm, MPI, LCAO and ELPA.
The default build does not require the rocSOLVER batched API. The feature
needs rocBLAS and rocSOLVER CMake packages and
`rocsolver_zhegvdj_strided_batched`.

Use `device gpu`, `ks_solver elpa`, `nspin 1` or `nspin 4` and one MPI rank per k pool
with a separate device for each rank. Set `kpar` to the number of MPI ranks
(greater than one). Pass the following variables to the ranks.

```sh
export ABACUS_K_BATCH=jacobi
export ABACUS_K_WIDTH=32
```

The opt-in replaces only the per-pool ELPA solve. It computes a full
spectrum from the upper triangles of H and S, returns the lowest requested
bands, and redistributes wave functions to the original 2D layout. The
width is a maximum per rank, between 1 and 32. It defaults to 32 and the
last batch may be shorter. Width 1 measures the same backend one matrix
at a time. Unset `ABACUS_K_BATCH` or set it to `off` for the normal
solver. `ABACUS_ELPA_CPU` only controls ELPA when the normal solver runs.

Check for `K batch solver=jacobi` on each rank. The original solver handles
real matrices, multi-rank pools, matrices above order 1024, and cases
where no pool owns multiple k points. A failed initial device allocation
selects the original solver on all ranks. Memory for two complex panels
scales as 32 times the batch width times the squared matrix order in bytes,
plus eigenvalues, status and library workspace. A failed solve stops the
calculation before redistribution.

For diagnostics set `ABACUS_K_CHECK=1` on all ranks. The host checks every
returned column against H c = e S c and every entry of C^H S C against
the identity. The residual for each column is the 2-norm of H c - e S c
divided by the sum of the two term norms with a floor of 1e-14. The
threshold for both errors is 1e-8. Unset the diagnostic for timing.
Compare total time and `HSolverLCAO::parakSolve` with identical inputs,
rank binding and grid settings. The nested `KBatch::solve_dcu` includes
panel transfers and the eigensolver. Distribution, packing and wave
function collection are part of the enclosing parallel solve.

## Per-k folds and density matrices on ROCm

Set `ABACUS_HIP_FOLD=1` on every rank to move three per-k loops of a complex
LCAO calculation with `nspin 1` or `nspin 4` to the GPU. All of them run once
per SCF iteration.

* With the batched eigensolver above, H(k) and S(k) of all k points in a panel are
  folded from H(R) and S(R) in one GPU call on every rank. One `MPI_Alltoallv`
  then sends each matrix to the rank that owns its pool. The first k point is
  also folded on the CPU, and any difference above `1e-10` relative to the
  largest entry selects the original per-k path on all ranks.
* The density matrix D(k) of every k point is built from the eigenvectors
  and band weights in one batched product. Each rank first gathers all
  eigenvectors whole.
* D(R) is accumulated from D(k) of all k points with the same phases as the CPU code.
  For `nspin 4`, the 2x2 spin blocks are converted to charge and magnetization
  channels as on the CPU.

Phases and products are FP64. Work is split into k chunks to fit in half
of the free device memory. Each call that cannot run, such as a split spin
block or a failed allocation, falls back to the CPU on all ranks.
Compare `HamiltLCAO::updateHks`, `elecstate::dm_from_psi` and
`DensityMatrix::cal_dmr` with the timers of a run without the variable.

## Execution plans of the LibGDLA exchange

With `exx_backend gdla_gpu`, LibGDLA builds an execution plan for the
directory of density blocks that survive screening, and it reuses the plan
only while that directory stays the same. The uu and ud spin blocks of a
calculation with spin-orbit coupling are screened differently, and blocks
cross the threshold as the density converges, so without help each call
would plan again. ABACUS therefore keeps every block of the previous density
in the directory, even when the block falls below the threshold. Blocks are
also admitted at a tenth of `exx_dm_threshold`, so the directory stops
growing within the first SCF step. Retained blocks add accuracy, not error.

* `ABACUS_GDLA_RETAIN_G=0` turns this off.
* `ABACUS_GDLA_G_ADMIT` sets the admission factor, from 0 to 1. The default
  is 0.1.

With a LibGDLA that lacks `retain_screened_Gs`, plain screening is used.
For Mo2C with HSE on a 9x9x9 mesh and 4 DCUs, the LibGDLA exchange time fell
from 457 s to 314 s with spin-orbit coupling and from 217 s to 164 s
without it. Energies agreed to 1e-8 eV.

## Inner SCF thresholds of the separate EXX loop

With `exx_separate_loop 1`, every outer step rebuilds the exchange from the
last density and then runs an inner SCF to `scf_thr`. Only the last of these
inner SCFs needs that precision: an earlier one just has to be clearly more
accurate than the change that the next exchange update brings.

ABACUS therefore stops each inner SCF once `drho` falls below
`max(scf_thr, r * drho1)`, with `r = 0.1` by default. Here `drho1` is the `drho` of
that inner SCF's first iteration, which measures how far the update moved
the density. `scf_ene_thr` is scaled by the same factor. When the outer loop
meets its criterion after a shortened inner SCF, that SCF continues with the
same exchange until `drho < scf_thr`, so the final density keeps the
requested precision.

* `ABACUS_EXX_INNER_THR=r` sets the factor. `ABACUS_EXX_INNER_THR=0` runs
  every inner SCF to `scf_thr`, as before.

For Mo2C with HSE on 4 DCUs, `r = 0.1` kept six exchange updates and changed
the final energy by at most 2e-8 eV:

| Case | SCF iterations | Time |
| --- | --- | --- |
| 9x9x9 mesh, spin-orbit coupling | 71 -> 32 | 816 s -> 640 s |
| 9x9x9 mesh, no spin-orbit coupling | 72 -> 32 | 340 s -> 283 s |
| 3x3x3 mesh, spin-orbit coupling | 78 -> 35 | 470 s -> 389 s |
| 3x3x3 mesh, no spin-orbit coupling | 73 -> 32 | 217 s -> 192 s |

### Distribution of the grid points

The FFT grid is distributed in slabs along the third lattice vector. For a
layer or a molecule in vacuum only a few slabs contain orbitals. If one rank
would do over 20 % more work than the average, the grid integration cuts the
cell into boxes of nearly equal work instead. The potential and the density
move between the slabs and the boxes in every call. This applies to the CPU,
CUDA and ROCm paths and needs no input. The `GridRedistribution exchange`
timer appears when the boxes are in use.
