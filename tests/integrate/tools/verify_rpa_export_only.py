#!/usr/bin/env python3
"""Compare serial full EXX and threaded export-only ABACUS LibRPA v1 runs.

Run with a LibRI/ELPA build: python3 verify_rpa_export_only.py /path/to/abacus
Use --launcher "mpirun -np 1" when required by the MPI runtime. With
--baseline /path/to/old/abacus also check both modes against an older build.
"""

import argparse
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile

from check_librpa_producer import check_manifest


TESTS = Path(__file__).resolve().parents[2]


def run(command, case, path, export_only, symmetry, threads, conflict=False):
    path.mkdir()
    for name in ("KPT", "STRU"):
        shutil.copy(case / name, path)
    inputs = (case / "INPUT").read_text().replace("../../PP_ORB", str(TESTS / "PP_ORB"))
    # Resolve SCF more tightly than the cross-thread output tolerances.
    inputs += "\nscf_thr 1e-10\n"
    if symmetry:
        inputs = re.sub(r"(?m)^symmetry\s+-1$", "symmetry 1", inputs)
        inputs += "\nout_librpa_3d_coulomb_method direct_reciprocal\nout_librpa_3d_direct_ecut 50\n"
    if case.name.startswith("61_"):
        inputs += ("\nout_librpa_2d_coulomb_method direct_mixed_fourier\n"
                   "out_librpa_2d_direct_ecut 50\nout_librpa_2d_direct_kz_order 16\n")
    if export_only:
        inputs += "\nrpa_export_only 1\n"
    (path / "INPUT").write_text(inputs)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads),
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               ABACUS_DUMP_EXX_AO="1" if conflict else "0")
    result = subprocess.run(command, cwd=str(path), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, universal_newlines=True, timeout=180)
    log = result.stdout
    if conflict:
        if result.returncode == 0 or "rpa_export_only conflicts with ABACUS_DUMP_EXX_AO" not in log:
            raise RuntimeError("EXX dump conflict was not rejected\n" + log[-2000:])
        return
    if result.returncode or "SCF IS CONVERGED" not in (path / "OUT.autotest/running_scf.log").read_text().upper():
        raise RuntimeError("ABACUS failed\n" + log[-2000:])
    for label in ("rpa_lcao_exx(Ha)", "Etot_without_rpa(Ha)"):
        if (label in log) == export_only:
            raise RuntimeError("Unexpected EXX diagnostics for " + label)
    if export_only and "Skipped post-SCF EXX energy" not in log:
        raise RuntimeError("Missing export-only confirmation")


def check_vxc(full, fast):
    pattern = re.compile(r"\(([^,]+),([^)]+)\)")

    def elements(path):
        return [complex(float(x), float(y)) for x, y in pattern.findall(path.read_text())]

    files = sorted((full / "OUT.autotest").glob("vxck*_nao.txt"))
    if not files or len(files) != len(list((fast / "OUT.autotest").glob("vxck*_nao.txt"))):
        raise RuntimeError("Missing k-resolved Vxc files")
    for path in files:
        left = elements(path)
        right = elements(fast / "OUT.autotest" / path.name)
        if not left or len(left) != len(right):
            raise RuntimeError("Different Vxc sizes for " + path.name)
        for a, b in zip(left, right):
            # The off-diagonal phase depends on the KS eigenvector gauge.
            delta = abs(abs(a) - abs(b))
            if not math.isfinite(delta) or delta > 1e-7:
                raise RuntimeError("Vxc magnitude changed for " + path.name)


def verify(command, baseline_command, case, symmetry):
    manifest = json.loads((case / "librpa_producer_manifest.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        full = Path(tmp) / "full"
        fast = Path(tmp) / "fast"
        threaded = Path(tmp) / "threaded"
        run(command, case, full, False, symmetry, 1)
        run(command, case, threaded, False, symmetry, 4)
        run(command, case, fast, True, symmetry, 4)
        # Compare against a full run with identical Coulomb settings. Reuse
        # the fixture's file contract and tolerances, including Vxc and KPT.
        baseline = full
        if baseline_command:
            baseline = Path(tmp) / "baseline"
            run(baseline_command, case, baseline, False, symmetry, 1)
            # Older direct writers used the working directory. Normalize
            # only that reference run. The new binary must honor rpa_outdir.
            for pattern in ("v1_coulomb_full_iq_*.dat", "librpa_*d_coulomb_method.dat"):
                for old in baseline.glob(pattern):
                    (baseline / "OUT.librpa" / old.name).symlink_to(old)
        reference = Path(tmp) / "reference"
        reference.mkdir()
        inputs = list((baseline / "OUT.librpa").iterdir())
        for item in inputs + [baseline / "OUT.autotest"]:
            (reference / item.name).symlink_to(item)
        manifest["reference_dir"] = str(reference)
        if symmetry:
            structure = next(entry for entry in manifest["required"] if entry["kind"] == "stru")
            structure["symmetry_rows"] = 1
            # Collinear runs declare identity spin action, with one zero per
            # spatial operation. The manifest's spin_symmetry_rows is for SOC.
            rows = (fast / "OUT.librpa/stru_out.txt").read_text().splitlines()
            count = int(next(row.split()[0] for row in rows if row.endswith(" row")))
            spin = rows.index("spin_symmetry 0 0")
            if [row.strip() for row in rows[spin + 1:]] != ["0"] * count:
                raise RuntimeError("Invalid collinear spin operations")
        for current in (full, threaded, fast):
            if any(current.glob("v1_coulomb_full_iq_*.dat")) or any(current.glob("librpa_*d_coulomb_method.dat")):
                raise RuntimeError("Direct export leaked files outside rpa_outdir")
            if {p.name for p in inputs} != {p.name for p in (current / "OUT.librpa").iterdir()}:
                raise RuntimeError("Export changed the set of LibRPA files")
            check_manifest(current, manifest)
            check_vxc(baseline, current)
        if case.name.startswith("60_"):
            run(command, case, Path(tmp) / "conflict", True, False, 1, conflict=True)
    print("PASS", case.name, "symmetry", symmetry, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("abacus", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--launcher", default="")
    args = parser.parse_args()
    launcher = shlex.split(args.launcher)
    command = launcher + [str(args.abacus.resolve())]
    baseline = launcher + [str(args.baseline.resolve())] if args.baseline else None
    fixtures = TESTS / "08_EXX"
    verify(command, baseline, fixtures / "60_LIBRPA_RPA_READER_V1", False)
    verify(command, baseline, fixtures / "61_LIBRPA_2D_READER_V1", False)
    verify(command, baseline, fixtures / "64_LIBRPA_NSPIN2", False)
    verify(command, baseline, fixtures / "64_LIBRPA_NSPIN2", True)
