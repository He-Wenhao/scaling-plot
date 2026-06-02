# Parallel scaling plot (INCITE narrative)

![Parallel scaling figure](fig_parallel_scaling.png)

*Full-resolution vector version: [`fig_parallel_scaling.pdf`](fig_parallel_scaling.pdf).*

A two-panel **strong-scaling** figure showing why the campaign needs many
CPUs and many GPUs in parallel. Both panels plot wall-clock time-to-solution
vs processor count (log-log); the gap between the *serial* (1-processor) line
and the *parallel* (measured) line is the case for the allocation.

* **(a) Data generation** — ORCA `CCSD(T)/cc-pVDZ` gold-standard label for one
  fixed representative dataset molecule (`benchmark_mol.xyz`, 14-atom
  C2H9N2P1), swept over **1, 2, 4, 8, 16, 32, 64 CPU cores** on one
  128-core AMD-EPYC (Milan) node.
* **(b) Model training** — the production eSEN backbone + direct property
  heads and the real DDP training step on a fixed corpus, swept over
  **1, 2, 4, 8, 16 A100 GPUs**. The corpus is split across ranks with
  `N_batches` held fixed, so total work/epoch is constant (strong scaling)
  and gradient all-reduce inside DDP's `backward()` is included in the timing.

The committed CSVs in `results/` and the figure above are the **reference
Perlmutter (NERSC) run**.

---

## This repo is self-contained

It bundles everything needed to re-run the benchmark on **another machine** —
no access to the full training repo or the full dataset is required:

* `src/` — the model code actually exercised by the benchmark (eSEN backbone +
  direct-property heads + the DDP trainer + data loader). This is the minimal
  import closure, not the full project.
* `dataset_seed/` — **10 real molecules** (the only real data points shipped).
  `make_mini_dataset.py` replicates them into a fixed-size corpus at run time.
  The molecule *identities* don't affect a timing measurement — only their
  count and per-molecule cost do — so 10 seeds reproduce the scaling **shape**.

> **What this measures:** the *parallel-scaling shape* (speedup / efficiency
> vs processor count). Absolute throughput is machine-dependent and is **not**
> expected to match the reference Perlmutter numbers.

**External dependency:** ORCA 6.0 is needed **only** for the CPU
data-generation panel (a). Install it and set `ORCA_BIN=/path/to/orca`. The GPU
training panel (b) needs no ORCA. See `requirements.txt` for Python packages.

---

## Reproduce

### Just redraw the figure (no compute)
The reference CSVs are committed, so the figure regenerates with only
matplotlib + numpy:
```bash
python plot_scaling.py               # -> fig_parallel_scaling.{png,pdf}
```

### Re-run the GPU training scaling sweep (panel b)
```bash
pip install -r requirements.txt      # torch, e3nn, torch_cluster/scatter, ...
python make_mini_dataset.py          # 10 seeds -> dataset/P_S_Cl_bench (~1920 mols)

# one SLURM job per world_size = 1,2,4,8,16. SBATCH account/queue/constraint
# default to NERSC-Perlmutter — override on the CLI for your machine, e.g.:
#   sbatch -A <account> -q <queue> -C <constraint> ...
bash run_gpu_sweep.sh                # -> results/gpu_train_scaling.csv

python plot_scaling.py               # redraw with your numbers
```
The sweep moves any existing `results/gpu_train_scaling.csv` to `.csv.bak`
first, so the reference numbers are not lost.

Not on SLURM? Run a single point directly with `torchrun`:
```bash
torchrun --nnodes=1 --nproc_per_node=4 bench_train_gpu.py config_bench.ini
```

### Re-run the ORCA CPU data-generation sweep (panel a)
```bash
export ORCA_BIN=/path/to/orca-6.0/orca
sbatch submit_orca_cpu.sh            # -> results/orca_cpu_scaling.csv
```

## Files

| file | purpose |
|------|---------|
| `src/`                  | minimal vendored model code (eSEN backbone, heads, trainer, loader) |
| `dataset_seed/`         | 10 real molecules (the only real data shipped) |
| `make_mini_dataset.py`  | replicates the seed into a fixed-size benchmark corpus |
| `bench_load_params.py`  | self-contained INI parser (no full-repo dependency) |
| `config_bench.ini`      | benchmark config (corpus `P_S_Cl_bench`, fixed `N_batches`) |
| `bench_train_gpu.py`    | real model + real DDP step, times steady-state epochs |
| `bench_torchrun.sh`     | per-node `torchrun` payload |
| `submit_train_gpu.sh`   | SLURM GPU job; nodes/gpus set on the CLI |
| `run_gpu_sweep.sh`      | submits the 5 GPU jobs (ws = 1,2,4,8,16) |
| `driver_gpu*.sh`, `run_one_ws.sh` | interactive-`salloc` variants of the GPU sweep |
| `benchmark_mol.xyz`     | fixed representative molecule for the ORCA sweep |
| `bench_orca_cpu.py`     | runs ORCA over the core sweep, parses `TOTAL RUN TIME` |
| `submit_orca_cpu.sh`, `driver_cpu.sh` | SLURM / interactive ORCA sweep |
| `plot_scaling.py`       | builds `fig_parallel_scaling.{png,pdf}` from `results/` |
| `results/`              | reference CSVs (committed) |
| `requirements.txt`      | Python dependencies |

Warm-up epochs are discarded from the GPU timing; the timed region is
barrier-synchronized and reports the slowest rank.
