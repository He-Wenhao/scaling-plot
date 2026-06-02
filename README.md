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
  heads and the real DDP training step on a fixed ~2000-molecule corpus,
  swept over **1, 2, 4, 8, 16 A100 GPUs**. The dataset is split across ranks
  with `N_batches` held fixed, so total work/epoch is constant (strong
  scaling) and gradient all-reduce inside DDP's `backward()` is included in
  the timing.

## Run

```bash
# (a) CPU / ORCA — one batch job, sequential core sweep
sbatch submit_orca_cpu.sh            # -> results/orca_cpu_scaling.csv

# (b) GPU / training — five jobs (world_size 1,2,4,8,16) on the debug queue
bash run_gpu_sweep.sh                # -> results/gpu_train_scaling.csv (appended)

# plot once both CSVs are present
module load pytorch/2.6.0-1
python plot_scaling.py               # -> fig_parallel_scaling.{png,pdf}
```

## Files

| file | purpose |
|------|---------|
| `benchmark_mol.xyz`     | fixed representative molecule (from dataset `1000_C2H9N2P1`) |
| `bench_orca_cpu.py`     | runs ORCA over the core sweep, parses `TOTAL RUN TIME` |
| `submit_orca_cpu.sh`    | SLURM CPU job for the ORCA sweep (`-A m4891 -C cpu`) |
| `bench_train_gpu.py`    | real model + real DDP step, times steady-state epochs |
| `config_bench.ini`      | benchmark config (subset corpus, fixed `N_batches=40`) |
| `bench_torchrun.sh`     | per-node `torchrun` payload (mirrors repo `torchrun_script.sh`) |
| `submit_train_gpu.sh`   | SLURM GPU job; nodes/gpus set on the CLI |
| `run_gpu_sweep.sh`      | submits the 5 GPU jobs (ws = 1,2,4,8,16) |
| `plot_scaling.py`       | builds `fig_parallel_scaling.{png,pdf}` |
| `results/`              | output CSVs |

All numbers are measured on Perlmutter (NERSC). Warm-up epochs are discarded
from the GPU timing; the timed region is barrier-synchronized and reports the
slowest rank.
