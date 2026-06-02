#!/bin/bash
# Submit the GPU training strong-scaling sweep: world_size = 1, 2, 4, 8, 16.
#   ws =  1 -> 1 node, 1 gpu
#   ws =  2 -> 1 node, 2 gpus
#   ws =  4 -> 1 node, 4 gpus
#   ws =  8 -> 2 nodes, 4 gpus/node
#   ws = 16 -> 4 nodes, 4 gpus/node
# All fit the GPU `debug` queue (<=8 nodes, 30 min) for fast turnaround.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
S=submit_train_gpu.sh

# fresh results file so the sweep is self-contained (the committed reference
# numbers, if present, are kept as .bak)
mv -f results/gpu_train_scaling.csv results/gpu_train_scaling.csv.bak 2>/dev/null || true

sbatch -J ws1  -N1 --gpus-per-node=1 --export=ALL,NPROC_PER_NODE=1 "$S"
sbatch -J ws2  -N1 --gpus-per-node=2 --export=ALL,NPROC_PER_NODE=2 "$S"
sbatch -J ws4  -N1 --gpus-per-node=4 --export=ALL,NPROC_PER_NODE=4 "$S"
sbatch -J ws8  -N2 --gpus-per-node=4 --export=ALL,NPROC_PER_NODE=4 "$S"
sbatch -J ws16 -N4 --gpus-per-node=4 --export=ALL,NPROC_PER_NODE=4 "$S"

echo "submitted 5 jobs; watch with: squeue --me"
