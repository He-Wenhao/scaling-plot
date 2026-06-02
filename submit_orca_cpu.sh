#!/bin/bash
#SBATCH -A m4891
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -t 02:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH -J scal_orca_cpu
#SBATCH -o /pscratch/sd/w/whe1/direct_property/incite/scaling_plot/_orca_cpu.out
#SBATCH -e /pscratch/sd/w/whe1/direct_property/incite/scaling_plot/_orca_cpu.err
#
# ORCA CPU strong-scaling benchmark: gold-standard CCSD(T)/cc-pVDZ on one
# fixed representative dataset molecule, swept over 1..64 MPI ranks on a
# single 128-core AMD-EPYC (Milan) CPU node.  Records wall-clock time.
set -e
set -o pipefail
ROOT=/pscratch/sd/w/whe1/direct_property
cd "$ROOT"
module load pytorch/2.6.0-1
export ORCA_BIN=/pscratch/sd/w/whe1/orca-6.0/orca
export PATH=$(dirname "$ORCA_BIN"):$PATH
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
echo "host: $(hostname)  job: ${SLURM_JOB_ID:-NA}  start: $(date -Iseconds)"
python incite/scaling_plot/bench_orca_cpu.py --cores 1,2,4,8,16,32,64
echo "done: $(date -Iseconds)"
