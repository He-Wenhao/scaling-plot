#!/bin/bash
# Per-node payload launched by `srun` from submit_train_gpu.sh.  Mirrors the
# repo's models/<name>/torchrun_script.sh: one torchrun per node, NPROC_PER_NODE
# GPU workers each.  torchrun sets RANK / WORLD_SIZE / LOCAL_RANK for the bench.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# MASTER_ADDR: prefer the value passed in by the driver (the first node of
# the selected node subset). Fall back to the step's nodelist head. Using the
# raw allocation $SLURM_NODELIST is unreliable inside an salloc sub-step (it
# can report the full allocation rather than this step's nodes), which is why
# the driver pins it explicitly.
if [ -z "$MASTER_ADDR" ]; then
  export MASTER_ADDR=$(scontrol show hostnames "${SLURM_STEP_NODELIST:-$SLURM_NODELIST}" | head -n 1)
fi
echo "[torchrun] MASTER_ADDR=$MASTER_ADDR  node=$(hostname)  nnodes=$SLURM_NNODES  nproc/node=${NPROC_PER_NODE:-4}"
export OMP_NUM_THREADS=1
NPROC=${NPROC_PER_NODE:-4}
NNODES=$SLURM_NNODES

torchrun \
  --nnodes=$NNODES \
  --nproc_per_node=$NPROC \
  --rdzv_id=$SLURM_JOB_ID \
  --rdzv_backend=c10d \
  --rdzv_endpoint=$MASTER_ADDR:29500 \
  "$HERE/bench_train_gpu.py" "$HERE/config_bench.ini"
