# Pair2D contraction on a 256-atom HF-exchange benchmark: stage profile and a k-reassociation kernel (make_x 2.1–3.7×, make_y 1.4–1.7×)

This report summarizes a profiling study of LibGDLA's `Pair2D` contraction pass
(`GW_AtomPair` → `Pair2D::contract`, Γ-point, period {1,1,1}) on a 256-atom
diamond EXX (`cal_Hs`) workload, and a kernel change we prototyped inside a
local copy of `Pair2D_Contraction.h`.

Everything below is measured on one node unless marked *inferred*.
The changed header, the diff, the replay driver, and the exact ABACUS inputs
are included in this folder (see [Contents](#contents)).

---

## 1. Environment and versions

| Item | Value |
|---|---|
| CPU node | IOP-CAS `df` cluster, 48-core Intel node (partitions `48cp1/48cp2`), 40 OpenMP threads, 1 MPI rank |
| Toolchain | Intel oneAPI 2024.2 (`icpx`, MKL), `-O2` release build |
| ABACUS | source tree `.../app/abacus/topo2d-masterghj-28b3bd32-20261015-r3` (branch `master_ghj`, upstream base `28b3bd32`), build dir `build_pr17`, binary `abacus_std_para`, **md5 `6580224fcc37af604337b27db12856b2`**, `-DENABLE_LIBRI=ON -DENABLE_LIBRI_GPU=ON` |
| LibRI | PR #17, commit `da2758c` ("Merge latest master into lr-gpu-batch-plan"), detached HEAD |
| LibGDLA | commit `c01b242` (v0.1.0, LGPL-3), built with `-DGDLA_HAS_ATOM_PAIR_KERNELS=1` |
| LibDDLA | 0.0.7 (not used in the CPU runs below) |
| CUDA runtime in link path | 12.9 (needed by the ABACUS binary, not by the CPU replay) |

The ABACUS tree carries a small `EXX_TRACE_DIR` hook (in `exx_trace_io.h`)
that serializes the pre-screening EXX tensors Cs/Vs/Ds plus the reference Hs
with cereal. All GDLA timings below replay such a dump through
`gdla_replay`; ABACUS itself runs only once to produce the dump.

## 2. Benchmark system and inputs

Exact inputs are in `inputs/` (`INPUT`, `STRU`, `KPT`); key facts:

- 256 carbon atoms, Γ point (`gamma_only 1`, `symmetry -1`), `dft_functional hf`.
- `C_ONCV_PBE-1.0.upf` (ONCV PBE), `C_gga_8au_100Ry_2s2p1d.orb` (13 NAOs/atom).
- `ecutwfc 50`, `exx_pca_threshold 1e-4` → 61 auxiliary functions/atom;
  split long-range prefix space 25/atom (exact moment truncation,
  `exx_rotate_abfs 1`, `exx_coul_moment 1`).
- Screening thresholds recorded in `trace_meta.json`:
  `c = 1e-4, v_short = 0.3, v_long = 0` (the "split v0.3" production setting;
  full reference energy `E_exx = −819.1275 eV`, `trace_energy.json`).
- `exx_separate_loop 1`, `exx_hybrid_step 1`, `scf_nmax 40`
  (stage-1 PBE must converge before `cal_Hs` runs, hence the loose `scf_nmax`).

Dumped tensor inventory (`trace_split_v03/`, 14 GB total):

| file | size | content |
|---|---|---|
| `trace_Cs__long.cereal` | 1.61 GB | 47 616 blocks × (25, 13, 13) |
| `trace_Cs__short.cereal` | 1.13 GB | 112 896 blocks × (61, 13, 13) |
| `trace_Vs__long.cereal` | 0.33 GB | 65 536 blocks × (25, 25), cell-support pruned |
| `trace_Vs__short.cereal` | 1.96 GB | 65 536 blocks × (61, 61) |
| `trace_Ds__spin0.cereal`, `trace_Hs__{short,long}__spin0.cereal` | 93 MB each | density and reference output |

Replay semantics follow LibRI exactly: thresholds from the meta are applied
in the setters (max-norm `> threshold` keeps a block), the long channel
prunes Vs by the Cs cell support, and the replay output is folded back and
compared block-by-block with the stored Hs.

## 3. Where the time goes (upstream `Pair2D::contract`, 40 threads)

`contract` runs 8 passes per channel. With `GDLA_STAGE_TIMING=1` the
instrumented header prints per-pass wall time, GEMM call count and FLOPs.
Typical run (`--thr=1e-3,-,-`, i.e. Cs screened at 1e-3 for this A/B;

| pass | long (s) | short (s) | GEMM calls (long / short) | TFLOP (long / short) |
|---|---|---|---|---|
| make_x | 6.3–6.8 | 12.1–13.2 | 8.19M / 8.45M | 0.90 / 2.27 |
| wa2b2 | 5.0–5.1 | 8.3–8.5 | 16.38M / ~5.5M | 2.63 / 4.23 |
| wa2b1 | 0.07–0.19 | 0.08–0.19 | 21.5k | 0.03 |
| wa1b1 | 6.0–6.4 | 6.1–6.7 | 16.38M / ~5.5M | 2.63 / 4.23 |
| fin1 | 1.5–1.6 | 2.3–3.7 | 8.42M | 2.26 |
| make_y | 3.3 | 8.0 | 8.19M / 8.45M | 0.90 / 2.27 |
| weight_y | 0.04 | 0.07–0.11 | 21.5k | 0.03 |
| fin2 | 1.8–1.9 | 1.4–1.6 | 2.77M | 0.74 |
| **cal_Sigmas total** | **24.8** | **40.0** | | |

(Setter folding+screening is timed separately: 0.87 s long / 4.70 s short.)

Block shapes: Cs (aux, s, s), s = 13; long aux = 25, short aux = 61.
GEMM per pair per k is tiny (e.g. long make_x: m=325, n=13, k=13).

## 4. The main finding: per-k accumulation re-streams the X/Y workspace

`make_x` and `make_y` accumulate over the k (atom-pair) index with β=1:

```
X_p += C[p, k] · G[k, p']     for each k in the support of the row atom
```

There are 125 (long) / 129 (short) k-blocks per pair; each pass reads and
writes the full X workspace of 65 536 pair blocks:

- long: 2.2 GB × 125 passes ≈ **550 GB** of DRAM read-modify-write;
- short: 5.4 GB × 129 passes ≈ **1.4 TB**.

At the node's measured streaming bandwidth (~172 GB/s) these are 3.2 s / 8.1 s
floors — exactly the measured plain `make_y` times (3.3 s / 8.0 s) and close
to plain `make_x`. The arithmetic itself is only 0.90 / 2.27 TFLOP, i.e.
~0.3–1 TFLOP/s effective: these passes are DRAM-bound, not FLOP-bound.

## 5. Prototype: k-reassociation (one wide GEMM per atom)

### 5.1 make_x

Reassociate the k sum into the GEMM inner dimension:

```
X_a = A_a[m × KK] × B[KK × nb]      (one GEMM per row atom a)
```

- long: m = 325 (= 25·13), KK = 1625 (= 125·13), nb = 3328 (= 256·13)
- short: m = 793 (= 61·13), KK = 1677 (= 129·13), nb = 3328
- GEMM calls per pass: 8.19M → **256**. FLOPs unchanged (0.90 / 2.27 TFLOP).
- Measured across paired campaigns: long 5.4–6.8 → 2.3–2.6 s (**2.1–2.9×**),
  short 12.1–13.2 → 3.6–4.1 s (**3.1–3.7×**; the wide GEMM runs at
  ~1.26 TFLOP/s, i.e. bandwidth no longer limits).

The same loss was confirmed independently by the small-trace control
(54 atoms, 2916 pairs): max|ΔH| = 1.55e-15 vs the upstream kernel.

### 5.2 make_y needs a different stacking (why naive fusion fails)

The same identity holds for `make_y`, but stacking the row-atom axis into a
per-(row, column)-pair GEMM gives n = s = 13 — a skinny shape that runs at
~100 GFLOPS, and the packed Cs is re-streamed per row atom (277 GB).
Measured: long 14.3 s vs 3.2–3.5 s plain, short 25.4 s vs 8.3 s → **4× slower**.

The fix is to stack the row-atom axis into B's *columns*, producing a
transposed-G layout and one wide GEMM per column atom:

```
B[(t,p), (x,j)] = G(a_x, k_t)(j, p)      (transposed s×s G blocks)
Y_b = A_b[m × KK] × B[KK × n] ,  n = n_rows · s = 3328
```

with the output block directly written in [aux_b, ao_b, ao_x] order.
Measured: long 3.3 → 2.39 s (**1.38×**), short 8.0 → 4.8–5.2 s (**1.65×**).
The long gain is smaller because plain `make_y` already sits on its DRAM
floor (3.2 s); the fusion only removes the re-streaming, and 2.39 s is the
practical floor including the one-pass Y write.

Two implementation notes that cost us significant debugging time:

1. **Index bug**: when packing B from the support list, the G blocks must be
   indexed with the global k index (`kpos[list[t]]`), not the position `t` in
   the list. Our 54-atom control passed accidentally because its support list
   equals the full atom order; at 256 atoms the wrong index gave
   max|ΔH| ≈ 2.5e-1.
2. **Zero-init pitfall**: the support groups are keyed by the k-list, and in
   this system there are 256 groups × 1 column atom. If the per-group scratch
   buffer is zero-initialized on every group (`assign`), the memset alone
   costs 1.8–2.0 s (11–23 GB at ~6 GB/s single-thread) and eats the whole
   gain. The fused pack loops overwrite every element, so a never-zeroed
   grow-only buffer (see `detail::RawBuf` in the attached header) removes it
   (pack time 2.2 s → 0.27–0.31 s). This may be relevant to any other
   per-group scratch in the library.

### 5.3 End-to-end effect (same job, interleaved plain/k pairs)

| quantity | plain | fused | ratio |
|---|---|---|---|
| cal_Sigmas long | 24.8 s | 19.5 s | 1.27× (−21%) |
| cal_Sigmas short | 40.0 s | 29.1 s | 1.38× (−27%) |
| split lane total (incl. setters) | 70.4 s | **54.1 s** | 1.30× |

Numerical check: the fused arms reproduce the plain arms **bitwise**
(max|ΔH| identical: 4.46e-3 long / 3.23e-3 short at the c=1e-3 screening
used for this A/B campaign; at the production thresholds c=1e-4 the replay
matches the stored reference at 1.3–3.6e-15). The 4.46e-3 is the screening
truncation of the c=1e-3 scan setting, common to both arms.

## 6. What remains hot (suggestions for further work)

After the fusion, `wa2b2` and `wa1b1` are the largest passes
(short: 8.3–8.5 + 6.1–6.7 s of 29.1 s ≈ 52%; long: 5.0 + 6.0 s of 19.5 s ≈ 57%).
They issue 2 GEMMs per pair per k (16.4M calls long) and were not modified here;
the same reassociation idea may or may not apply depending on the V-index
structure. Also:

- The `dist` (block-scatter) stage of the fused kernels: a two-level 32×32
  cache-blocked copy helps the long channel (0.78 → 0.64 s) but shows an
  unexplained regression on the short channel in one run (1.05 → 1.29 s);
  we kept it, worth a second look if you adopt the fusion.
- Possible further packing reuse: dedupe identical support lists before
  packing B (currently each column-atom group re-packs its own B).

## 7. Reproduction

Build (replay driver, CPU-only path; the CMake variable names follow your
`LibGDLAConfig`):

```
cmake -S . -B build_v3 \
  -DGDLA_ROOT=<LibGDLA-c01b242>              \
  -DGDLA_LIB=<...>/libgdla.a                  \
  -DLIBRI_INCLUDE_DIR=<LibRI-pr17>/include    \
  -DCEREAL_INCLUDE_DIR=<cereal>/include       \
  -DLibDDLA_DIR=<ddla007-install>             \
  -DCUDAToolkit_ROOT=/data/app/cuda/cuda-12.9
```

Run (a dump produced with `EXX_TRACE_DIR`; the modified header is a drop-in
replacement of `include/gdla/contractions/detail/Pair2D_Contraction.h`):

```
export OMP_NUM_THREADS=40 MKL_NUM_THREADS=40 GDLA_STAGE_TIMING=1
GDLA_KFUSE_X=1 GDLA_KFUSE_Y=3 GDLA_KFUSE_MKLFREE=1 \
  gdla_replay <trace_dir> --channel=short --repeat=1 --thr=1e-3,-,-
```

`GDLA_KFUSE_X=0 GDLA_KFUSE_Y=0` restores the upstream code path (the only
other change in the header is the timing meter behind `GDLA_STAGE_TIMING`).

All code is on GitHub:

```
ABACUS code base used for the dump (this package lives in
benchmarks/libgdla_pair2d_kfuse/ on the same branch):
  https://github.com/AroundPeking/abacus-develop/tree/bench/gdla-kfuse
LibGDLA:
  https://github.com/userchba/LibGDLA/commit/c01b2422ecf24f8adec622ecd6931c5e2de8c938
LibRI (PR #17 work branch lr-gpu-batch-plan):
  https://github.com/maki49/LibRI/tree/lr-gpu-batch-plan   (da2758cdb61fff9a6eb462d089fdfb9776038567)
```

The 14 GB tensor dump itself cannot live on GitHub; it is staged on the `df`
cluster at `/data/home/df_iopcas_ghj/bl_pr17_trace/trace_split_v03/`
(smaller excerpts can be provided on request). It is reproducible from
`inputs/` with the ABACUS commit above plus a small local `EXX_TRACE_DIR`
dump hook (available on request).

## 8. Contents

Canonical copy: `benchmarks/libgdla_pair2d_kfuse/` on branch `bench/gdla-kfuse`
of https://github.com/AroundPeking/abacus-develop.

```
inputs/INPUT, STRU, KPT        exact ABACUS inputs of the dump run
patch/Pair2D_Contraction.kfuse.h   drop-in replacement header (md5 c9b4a29e859578accc61a64beb65a383)
patch/kfuse_changes.diff           unified diff vs Pair2D_Contraction.h.orig (upstream)
driver/gdla_replay.cpp             replay + comparison driver
driver/CMakeLists.txt              driver CMake
```

Questions welcome. We are happy to adapt the prototype to your preferred
interface style if you consider the reassociation worth merging.
