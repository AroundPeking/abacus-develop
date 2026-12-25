# LibRPA exports with SOC and magnetic symmetry

The LCAO RI exporter writes the ABACUS states and auxiliary-basis data needed
by a compatible LibRPA reader. The reader constructs orbital and k-space
rotation matrices from the spatial operations, lattice, atomic coordinates,
and basis-shell conventions; no `symrot_*` sidecar files are part of this
interface.
Enabling an export does not certify symmetry equivalence of a downstream
RPA/GW calculation.

## Producer settings

For an otherwise complete, converged LCAO SOC input, the relevant settings are:

```text
basis_type                  lcao
nspin                       4
lspinorb                    1
symmetry                    1
rpa                         1
out_ri_cv                   1
out_wfc_lcao                1
out_mat_xc                  1
out_librpa_reader_version   1
```

Set the intended magnetic moments in `STRU`. With `symmetry=1`, an all-zero
initial magnetic configuration stays zero; it is not automatically replaced
by nonzero starting moments. A nonmagnetic SOC system uses a grey group,
whereas an ordered magnetic system uses the operations preserving that
configuration, possibly combined with time reversal. For an on/off comparison,
use a common converged density and keep the structure, basis, k mesh and
numerical thresholds fixed.

## Export-only runs and direct Coulomb matrices

For LCAO runs with `rpa 1` and `out_librpa_reader_version 1`, add
`rpa_export_only 1` if LibRPA will compute exchange. This skips the extra
post-SCF exchange energy and density reconstruction. The SCF functional,
cut Coulomb blocks, RI coefficients and full Coulomb matrices are unchanged.
Keep the default `rpa_export_only 0` for `rpa_lcao_exx`, `Etot_without_rpa`
or the `ABACUS_DUMP_EXX_AO` diagnostic.

The direct 2D and 3D methods write `v1_coulomb_full_iq_*_rank*.dat` and
the method metadata to `rpa_outdir` (default `OUT.librpa/`). Update scripts
that previously collected these files from the working directory.
Per-q diagnostic JSON files remain in the working directory. Direct export
skips the real-space and Gaussian tables used only by the Ewald split.

In an OpenMP build with MKL, allocate `OMP_NUM_THREADS` cores per MPI rank.
When MKL normally uses one thread, a large standalone Hermitian rank-k
update can temporarily use the rank's OpenMP thread budget. The change is
local to the calling thread and is restored after the update. Calls inside
active OpenMP regions keep the existing MKL setting. Use `OMP_NUM_THREADS=1`
and `MKL_NUM_THREADS=1` for a single-thread reference.

## Common symmetry operation block in `stru_out`

The existing physical lattice/position units and spatial `row` convention
are retained. After the atom records, symmetry-enabled output contains:

```text
N row
<9 integer rotation entries and 3 fractional translations, repeated N times>
```

The same spatial-operation format is used for scalar space groups and for the
spatial part of a magnetic group. Magnetic operations are written after the
unitary operations in the same 12-field rows. For `nspin=4`, the producer then
appends an explicit `spin_symmetry <grey_group> <spin_source>` block. Each row
contains an antiunitary flag and, when `spin_source=1`, the eight real and
imaginary components of the corresponding SU(2) spin rotation. This keeps the
spatial block compatible with scalar and magnetic groups while giving a SOC-
aware LibRPA reader the complete operation table. Readers that do not consume
the optional spin block can stop after the spatial rows.

## CPU parallelism for the shrunk auxiliary basis

For a v1 export with a shrunk basis, ABACUS Fourier transforms the small–small
and small–full overlaps and writes the projection `S_ss(q)^+ S_sf(q)` to
`v1_shrink_sinvS_<rank>.txt`. The pseudoinverse uses the existing relative
eigenvalue cutoff. Repeated Cartesian coordinates share one transformed
matrix and one inverse. Each input index retains its own record and weight.
The legacy text writer shares this calculation and keeps its one-based
rank suffix. The v1 binary writer uses a zero-based rank suffix.

Set `OMP_NUM_THREADS` to the CPU cores assigned to each MPI rank. The transform
splits work across q points and matrix tiles. At a single Gamma point, cells
with at least four atoms distribute atom pairs across threads. Independent
inversions run concurrently when their estimated workspaces fit the parallel
budget. If OpenMP supplies fewer threads than requested, those threads
handle all tasks, including when the runtime serializes the region.
A single q point has only one inversion. For a v1 export at exactly Gamma
with multiple MPI ranks and a distributed solver, leave
`out_librpa_abf_overlap` off and `ABACUS_RPA_GAMMA_GPU` unset. Each rank
sums the translations of its atom pairs directly into real tiles.
The pseudoinverse and projection stay on a 2D process grid. Each rank
writes its own atom pairs in the existing complex v1 format. Check for
`LibRPA distributed Gamma overlap` and the grid dimensions in the log.
Compare output by block coordinates, since the rank owning a block may
change. Other paths can still replicate the reciprocal-space matrices.

For a single Gamma point on a 1×1×1 grid with `rpa_export_only 1` and
`out_ri_cv` disabled, the v1 exporter also folds translated cut Coulomb
blocks and RI coefficients in batches on their owning ranks. It avoids
building the large-basis Coulomb table when `out_unshrinked_v` is off.

For many q points, use single-threaded BLAS to avoid oversubscription.
Use `MKL_NUM_THREADS=1` with MKL or `OPENBLAS_NUM_THREADS=1` with a
pthreads build of OpenBLAS. For an OpenMP build of OpenBLAS, set
`OMP_MAX_ACTIVE_LEVELS=1` to prevent nested parallel regions.

## Optional auxiliary-overlap diagnostic

To inspect the active, shrunk auxiliary basis, also set:

```text
shrink_abfs_pca_thr          1e-6
out_librpa_abf_overlap       1
```

The threshold is an example, not a convergence recommendation. The option
requires `rpa=1`, reader version `1`, and a nonnegative shrink threshold.
It writes `v1_abf_overlap_active_iq_<iq>.dat` in the same active auxiliary
basis as the associated Coulomb matrices. It does not export the full
unshrunk overlap. Dense matrices can require substantial memory and disk.

From the ABACUS source tree, inspect a completed export with:

```bash
python3 tools/analyze_librpa_abf_overlap.py /path/to/export
python3 tools/test_analyze_librpa_abf_overlap.py
```

The analyzer checks metadata and matrix properties. The writer rejects
duplicate MPI contributors for present `(I,J,R)` blocks. Neither check
establishes complete real-space coverage or physical convergence.

## Occupation precision and validation

`band_out` writes the Fermi energy in Hartree and each occupation as the
native k-weighted occupation multiplied by the number of exported k points.
The stream precision is initialized before these values, including the first
occupation. Previously the first occupation and Fermi energy retained the
stream's default six significant digits; removing an irreducible k weight
could turn an occupied state into `0.999999` or `1.000002`.

An export check can divide the printed occupation by the exported k-point
count and compare it with `OUT.<suffix>/eig_occ.txt`. Validate the first row
as well as later rows. A successful LibRPA reader/EXX run establishes that the
files can be consumed; full/reduced-grid RPA or GW equivalence requires a
separate numerical comparison. This producer check does not change LibRPA's
archived-input regression workflow.

## Optional AMD GPU projection at Gamma

For large Gamma-only supercells the v1 exporter can compute the auxiliary
projection on one AMD GPU while the SCF calculation runs on the CPU.
Build with `-DENABLE_RPA_ELPA_GPU=ON` (default OFF), MPI, LCAO, LibRI,
an AMD-enabled ELPA, HIP and hipBLAS. This option does not require a
ROCm build of the rest of ABACUS. Set `ABACUS_RPA_GAMMA_GPU=1` when
launching the job to request offload. Leave it unset to use the CPU.

Offload requires one MPI rank, one active q point exactly at Gamma and
real matrices. The CPU path handles other inputs and reduced overlaps
with an absolute symmetry mismatch above `1e-10`. After offload starts,
a device or solver failure stops the export. The reduced overlap and
its eigenvectors must fit on one device together with solver workspace.
The projection uses panels of at most 512 full-basis columns.

The cutoff remains strictly greater than the largest eigenvalue times
`shrink_lu_inv_thr`. Solver roundoff can affect eigenvalues close to that
boundary. The file format, q weight and optional raw diagnostic are
unchanged. Check the running log for `LibRPA Gamma overlap projected with
ELPA and hipBLAS` to confirm the backend used.

### Distributed Auxiliary Overlap Inversion (`ABACUS_RPA_OVERLAP_BACKEND`)

The solver uses a real symmetric or complex Hermitian eigensystem
for each distinct q point. The distributed Gamma path above also keeps
the input matrices and the projected result distributed.

Set `ABACUS_RPA_OVERLAP_BACKEND` to control backend selection:

- `auto` (default): uses local LAPACK below dimension 256. For larger matrices it selects `ddla_gpu` (when built with `ENABLE_DDLA=ON` and GPUs are available), then `elpa_gpu`, `elpa_cpu`, `ddla_cpu` or `scalapack` according to availability.
- `ddla_gpu` / `ddla_cpu`: distributed `ddla::pheevd` + `ddla::pgemm`.
- `elpa_gpu` / `elpa_cpu`: distributed ELPA eigensolver + ScaLAPACK `pdgemm`/`pzgemm`.
- `scalapack`: distributed ScaLAPACK `pdsyevd`/`pzheevd` + `pdgemm`/`pzgemm`.
- `lapack`: local per-rank LAPACK fallback.
