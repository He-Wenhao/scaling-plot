#!/usr/bin/env python3
"""ORCA CPU strong-scaling benchmark for the INCITE scaling figure.

Runs the *gold-standard* CCSD(T)/cc-pVDZ single-point (the dataset's
target-property level of theory) on one fixed, representative dataset
molecule (14-atom C2H9N2P1) at a sweep of MPI rank counts:

    nprocs = 1, 2, 4, 8, 16, 32, 64

Strong scaling: the SAME job (fixed problem size) is run on more and more
cores, and we record wall-clock time-to-solution.  This is the textbook
strong-scaling experiment -- it shows how much faster one gold-standard
label is produced as we throw more cores at it, and where the parallel
speed-up saturates.

Writes results/orca_cpu_scaling.csv with columns:
    nprocs, wall_sec, speedup, efficiency

ORCA total wall time is read from the "TOTAL RUN TIME:" footer of each log.
MPI environment is set up exactly as in paper/fig5/run_reference_*.py.
"""
import argparse
import csv
import os
import re
import shutil
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def _resolve_orca_bin(v):
    if v and os.path.isabs(v) and os.path.isfile(v):
        return v
    e = os.environ.get("ORCA_BIN")
    if e and os.path.isfile(e):
        return e
    f = shutil.which(v or "orca")
    if f:
        return os.path.realpath(f)
    raise SystemExit("no ORCA on PATH and ORCA_BIN unset")


def _setup_mpi_env(root):
    """Put ORCA's bundled OpenMPI on PATH/LD_LIBRARY_PATH (mirrors fig5)."""
    od = os.path.dirname(_resolve_orca_bin("orca"))
    b, l = os.path.join(root, "bin"), os.path.join(root, "lib")
    if not os.path.isfile(os.path.join(b, "mpirun")):
        raise SystemExit(f"mpirun not found under {root}")
    os.environ["PATH"] = b + ":" + os.environ.get("PATH", "")
    os.environ["LD_LIBRARY_PATH"] = (
        l + ":" + od + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    )
    os.environ["OMPI_MCA_rmaps_base_oversubscribe"] = "1"
    os.environ["OMPI_MCA_mca_base_env_list"] = "LD_LIBRARY_PATH;PATH"
    print(f"MPI: {os.path.join(b, 'mpirun')}", flush=True)


def _read_xyz(p):
    L = open(p).readlines()
    n = int(L[0])
    els, c = [], []
    for ln in L[2:2 + n]:
        s = ln.split()
        els.append(s[0])
        c.append((float(s[1]), float(s[2]), float(s[3])))
    return els, c


_TIME_RE = re.compile(
    r"TOTAL RUN TIME:\s*(\d+)\s*days?\s*(\d+)\s*hours?\s*"
    r"(\d+)\s*minutes?\s*(\d+)\s*seconds?\s*(\d+)\s*msec"
)


def _parse_total_runtime(log_txt):
    m = _TIME_RE.search(log_txt)
    if not m:
        return None
    d, h, mi, s, ms = (int(x) for x in m.groups())
    return d * 86400 + h * 3600 + mi * 60 + s + ms / 1000.0


def _run_orca(orca_bin, wd, lines):
    os.makedirs(wd, exist_ok=True)
    # clean prior scratch so a fresh SCF/MDCI runs every time (no resume)
    for fn in os.listdir(wd):
        try:
            os.remove(os.path.join(wd, fn))
        except IsADirectoryError:
            shutil.rmtree(os.path.join(wd, fn), ignore_errors=True)
    with open(os.path.join(wd, "run.inp"), "w") as f:
        f.write("\n".join(lines) + "\n")
    t0 = time.time()
    with open(os.path.join(wd, "log"), "w") as fo:
        rc = subprocess.run(
            [orca_bin, "run.inp"], stdout=fo, stderr=subprocess.STDOUT, cwd=wd
        ).returncode
    wall = time.time() - t0
    txt = open(os.path.join(wd, "log")).read()
    if rc != 0 or "ORCA TERMINATED NORMALLY" not in txt:
        raise RuntimeError(f"ORCA rc={rc}; see {wd}/log")
    return txt, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xyz", default=os.path.join(HERE, "benchmark_mol.xyz"))
    ap.add_argument("--cores", default="1,2,4,8,16,32,64",
                    help="comma list of nprocs values")
    ap.add_argument("--method", default="! CCSD(T) cc-pVDZ TightSCF",
                    help="ORCA keyword line for the benchmarked job")
    ap.add_argument("--maxcore", type=int, default=3000)
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--mult", type=int, default=1)
    ap.add_argument("--scratch", default=os.path.join(HERE, "_orca_scratch"))
    ap.add_argument("--orca-bin", default="orca")
    ap.add_argument("--openmpi",
                    default="/global/common/software/m3169/openmpi/4.1.2/gnu")
    ap.add_argument("--out",
                    default=os.path.join(HERE, "results", "orca_cpu_scaling.csv"))
    a = ap.parse_args()

    cores = [int(x) for x in a.cores.split(",")]
    if any(c > 1 for c in cores):
        _setup_mpi_env(a.openmpi)
    orca_bin = _resolve_orca_bin(a.orca_bin)
    els, coords = _read_xyz(a.xyz)
    print(f"molecule: {a.xyz}  natoms={len(els)}  method={a.method!r}", flush=True)
    print(f"orca: {orca_bin}", flush=True)

    geom = [f"* xyz {a.charge} {a.mult}"] + \
        [f"  {e}  {x:.10f}  {y:.10f}  {z:.10f}" for e, (x, y, z) in zip(els, coords)] + \
        ["*"]

    rows = []
    for nprocs in cores:
        pal = ["%pal", f"nprocs {nprocs}", "end", f"%maxcore {a.maxcore}"]
        lines = [a.method] + pal + geom
        wd = os.path.join(a.scratch, f"np{nprocs}")
        print(f"\n=== nprocs={nprocs} ===", flush=True)
        txt, wall_py = _run_orca(orca_bin, wd, lines)
        wall = _parse_total_runtime(txt) or wall_py
        rows.append((nprocs, wall))
        print(f"  nprocs={nprocs:>3}  wall={wall:8.1f} s", flush=True)

    t1 = next(w for n, w in rows if n == 1) if any(n == 1 for n, _ in rows) \
        else rows[0][1] * rows[0][0]  # fall back to ideal extrapolation
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["nprocs", "wall_sec", "speedup", "efficiency"])
        for n, wall in rows:
            sp = t1 / wall
            w.writerow([n, f"{wall:.3f}", f"{sp:.4f}", f"{sp / n:.4f}"])
    print(f"\nwrote {a.out}")
    for n, wall in rows:
        print(f"  {n:>3} cores  {wall:8.1f} s  speedup {t1/wall:5.2f}x  "
              f"eff {t1/wall/n:5.2f}")


if __name__ == "__main__":
    main()
