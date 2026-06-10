#!/usr/bin/env python3
"""Parallel strong-scaling figure for the INCITE narrative.

Two panels, both wall-clock time-to-solution vs processor count (log-log):

  (a) Data generation  -- ORCA CCSD(T)/cc-pVDZ gold-standard label for one
      representative molecule, on 1..64 CPU cores (one AMD-EPYC node).
  (b) Model training    -- the production eSEN model + real DDP step on a
      fixed corpus, on 1..16 A100 GPUs.

In each panel:
  * "parallel" (filled markers + line) is the measured wall clock as more
    processors are used -- it drops steeply.
  * "serial" (flat dashed) is the single-processor time: what you pay if you
    do NOT parallelize.  The gap between the two lines is the case for the
    allocation.
  * a faint "ideal linear" guide (T1 / N) shows perfect scaling.

Reads  results/orca_cpu_scaling.csv , results/gpu_train_scaling.csv
Writes fig_parallel_scaling.{png,pdf}
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

C_PAR = "#C44E52"   # measured parallel curve
C_IDE = "#4C72B0"   # ideal linear guide
C_SER = "0.35"      # serial baseline


def _read(path, xcol):
    xs, ts = [], []
    if not os.path.isfile(path):
        return np.array([]), np.array([])
    with open(path) as f:
        for row in csv.DictReader(f):
            xs.append(int(row[xcol]))
            ts.append(float(row["wall_sec" if "wall_sec" in row else "per_epoch_sec"]))
    o = np.argsort(xs)
    return np.array(xs)[o], np.array(ts)[o]


def _panel(ax, n, t, xlabel, title, unit="s"):
    if len(n) == 0:
        ax.text(0.5, 0.5, "no data yet\n(run the benchmark)", ha="center",
                va="center", transform=ax.transAxes, color="0.5")
        ax.set_title(title, fontsize=10)
        return
    t1 = t[0] if n[0] == 1 else t[0] * n[0]      # serial anchor
    ideal = t1 / n

    ax.loglog(n, t, "o-", color=C_PAR, lw=2, ms=7, zorder=3,
              label="measured (parallel)")
    ax.loglog(n, ideal, "--", color=C_IDE, lw=1.4, zorder=2,
              label="ideal linear scaling")
    ax.axhline(t1, ls=":", color=C_SER, lw=1.6, zorder=1,
               label=f"serial (1 proc) = {t1:.0f} {unit}")

    # annotate the best (fastest) operating point -- where parallel speed-up
    # peaks before communication overhead takes over
    ib = int(np.argmin(t))
    sp = t1 / t[ib]
    ax.annotate(f"{sp:.1f}× faster\non {n[ib]} procs",
                xy=(n[ib], t[ib]), xytext=(n[ib] * 0.5, t[ib] * 2.8),
                fontsize=8.5, color=C_PAR, ha="center",
                arrowprops=dict(arrowstyle="->", color=C_PAR, lw=1.1))

    ax.set_xscale("log", base=2)
    ax.set_xticks(n)
    ax.set_xticklabels([str(int(x)) for x in n])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"wall-clock time ({unit})")
    ax.set_title(title, fontsize=10)
    ax.grid(which="both", ls=":", alpha=0.4)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.95)


def main():
    n_cpu, t_cpu = _read(os.path.join(HERE, "results", "orca_cpu_scaling.csv"), "nprocs")
    n_gpu, t_gpu = _read(os.path.join(HERE, "results", "gpu_train_scaling.csv"), "world_size")

    fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.3))
    _panel(ax[0], n_cpu, t_cpu,
           "CPU cores (MPI ranks)",
           "(a) Data generation: one CCSD(T)/cc-pVDZ label", unit="s")
    _panel(ax[1], n_gpu, t_gpu,
           "GPUs (AMD MI100, data-parallel)",
           "(b) Model training: wall time per epoch", unit="s")

    fig.suptitle("Strong scaling of the two campaign bottlenecks\n"
                 "(a) ORCA CPU reference (Perlmutter)   "
                 "(b) eSEN training on NCSA Delta AMD MI100",
                 fontsize=10, y=1.04)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"fig_parallel_scaling.{ext}"),
                    dpi=200, bbox_inches="tight")
    print("wrote fig_parallel_scaling.pdf / .png")
    if len(n_cpu):
        print(f"  CPU: {t_cpu[0]:.0f}s @1 core -> {t_cpu[-1]:.0f}s @{n_cpu[-1]} "
              f"({t_cpu[0]/t_cpu[-1]:.1f}x)")
    if len(n_gpu):
        print(f"  GPU: {t_gpu[0]:.1f}s @1 gpu -> {t_gpu[-1]:.1f}s @{n_gpu[-1]} "
              f"({t_gpu[0]/t_gpu[-1]:.1f}x)")


if __name__ == "__main__":
    main()
