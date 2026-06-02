#!/bin/bash
# ORCA CPU strong-scaling sweep, run INSIDE an interactive salloc (-N1 -C cpu).
set -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
module load pytorch/2.6.0-1
export ORCA_BIN=${ORCA_BIN:-/pscratch/sd/w/whe1/orca-6.0/orca}
export PATH=$(dirname "$ORCA_BIN"):$PATH
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
srun --nodes=1 --ntasks-per-node=1 --cpus-per-task=128 \
     python "$HERE/bench_orca_cpu.py" --cores 1,2,4,8,16,32,64
echo "ORCA CPU sweep complete"
cat "$HERE/results/orca_cpu_scaling.csv" 2>/dev/null
