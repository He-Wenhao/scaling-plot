#!/bin/bash
# One world_size point, run INSIDE its own dedicated salloc.
# Arg: NPROC_PER_NODE (GPUs per node).  world_size = SLURM_NNODES * NPROC.
# The allocation is exactly the nodes we want, so SLURM_JOB_NODELIST is
# unambiguous -> master = its first node.
NP=${1:-4}
ROOT=/pscratch/sd/w/whe1/direct_property
cd "$ROOT"
module load pytorch/2.6.0-1
HERE=incite/scaling_plot

MASTER=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
echo "[ws-run] job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST master=$MASTER nproc/node=$NP world_size=$((SLURM_NNODES*NP))"

MASTER_ADDR=$MASTER NPROC_PER_NODE=$NP \
  srun --ntasks-per-node=1 --gpus-per-node=4 --gpu-bind=none \
       bash "$HERE/bench_torchrun.sh"
