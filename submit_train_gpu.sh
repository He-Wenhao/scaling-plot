#!/bin/bash
# Account/queue/constraint below are NERSC-Perlmutter defaults; on another
# machine override them on the sbatch CLI, e.g.
#   sbatch -A <account> -q <queue> -C <constraint> ...   (see run_gpu_sweep.sh)
#SBATCH -A m3706_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -J scal_train_gpu
#SBATCH -o _train_gpu_%x_%j.out
#SBATCH -e _train_gpu_%x_%j.err
#
# GPU training strong-scaling benchmark.  -N (nodes), --gpus-per-node and
# NPROC_PER_NODE are set on the sbatch command line (see run_gpu_sweep.sh) so
# this one script covers world_size = 1, 2, 4, 8, 16.
#
#   world_size = SLURM_NNODES * NPROC_PER_NODE
#
set -e
set -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
module load pytorch/2.6.0-1

echo "host: $(hostname)  job: ${SLURM_JOB_ID}  nodes: $SLURM_NNODES  nproc/node: ${NPROC_PER_NODE:-4}"
echo "world_size: $(( SLURM_NNODES * ${NPROC_PER_NODE:-4} ))  start: $(date -Iseconds)"

export NPROC_PER_NODE
srun --nodes=$SLURM_NNODES --ntasks-per-node=1 \
     bash "$HERE/bench_torchrun.sh"

echo "done: $(date -Iseconds)"
