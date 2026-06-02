#!/bin/bash
# GPU strong-scaling sweep, run INSIDE an interactive salloc (-N4 -C gpu).
# Sweeps world_size = 1,2,4,8,16 by launching the per-node torchrun payload
# on the right number of nodes with the right nproc_per_node.
#
# The rendezvous master is PINNED to the first allocation node and that node
# is always included in each step's --nodelist, so single- and multi-node
# torchrun steps agree on MASTER_ADDR (an salloc sub-step's $SLURM_NODELIST
# is unreliable -- it can echo the whole allocation).
set -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
module load pytorch/2.6.0-1
mv -f results/gpu_train_scaling.csv results/gpu_train_scaling.csv.bak 2>/dev/null || true

# nodes of this allocation, in order
NODES_ARR=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
MASTER=${NODES_ARR[0]}
echo "allocation nodes: ${NODES_ARR[*]}   master=$MASTER"

# "nodes nproc_per_node"  ->  world_size = nodes*nproc_per_node
for cfg in "1 1" "1 2" "1 4" "2 4" "4 4"; do
  set -- $cfg; NODES=$1; NP=$2; WS=$((NODES*NP))
  SEL=$(IFS=,; echo "${NODES_ARR[*]:0:$NODES}")   # first $NODES nodes (incl. master)
  echo "===================  world_size=$WS  (nodes=$NODES nproc/node=$NP  on $SEL)  ==================="
  MASTER_ADDR=$MASTER NPROC_PER_NODE=$NP \
    srun --nodes=$NODES --nodelist=$SEL --ntasks-per-node=1 \
         --gpus-per-node=4 --gpu-bind=none \
         bash "$HERE/bench_torchrun.sh" || echo "FAILED ws=$WS"
done
echo "GPU sweep complete"
cat "$HERE/results/gpu_train_scaling.csv" 2>/dev/null
