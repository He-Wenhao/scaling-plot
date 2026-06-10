#!/bin/bash
# Delta (NCSA) single-node GPU scaling sweep for the AMD MI100 partition.
# gpuMI100x8 is a single 8-GPU node, so world_size = 1,2,4,8 all run on ONE
# node via torchrun --nnodes=1 (no multi-node rendezvous). ws=16 is skipped
# because Delta has only one MI100 node.
#
# Run this INSIDE an allocation on the MI100 node, e.g.:
#   srun -A bhkx-delta-gpu -p gpuMI100x8-interactive --gpus-per-node=8 \
#        --nodes=1 --ntasks-per-node=1 --cpus-per-task=16 --mem=64g \
#        -t 01:00:00 --pty bash run_gpu_sweep_delta.sh
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

PY=/u/whe/scaling-venv/bin/python
TORCHRUN=/u/whe/scaling-venv/bin/torchrun

export OMP_NUM_THREADS=4
export BENCH_WARMUP=${BENCH_WARMUP:-3}
export BENCH_EPOCHS=${BENCH_EPOCHS:-8}
export MASTER_ADDR=127.0.0.1
# RCCL (nccl backend) for real on-GPU gradient all-reduce. GPU peer-to-peer is
# broken on this MI100 node (collectives hang with P2P on), so route RCCL over
# shared memory. Verified working with _ddp_comm_test.py.
export BENCH_BACKEND=nccl
export NCCL_P2P_DISABLE=1
export NCCL_DEBUG=VERSION

# fresh results file (keep reference numbers as .bak)
mv -f results/gpu_train_scaling.csv results/gpu_train_scaling.csv.bak 2>/dev/null || true

for WS in 1 2 4 8; do
  echo "==================== world_size=$WS ===================="
  PORT=$((29500 + WS))
  $TORCHRUN \
    --nnodes=1 \
    --nproc_per_node=$WS \
    --rdzv_backend=c10d \
    --rdzv_endpoint=127.0.0.1:$PORT \
    "$HERE/bench_train_gpu.py" "$HERE/config_bench.ini"
done

echo "==================== sweep done ===================="
$PY plot_scaling.py
cat results/gpu_train_scaling.csv
