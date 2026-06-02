#!/bin/bash
# GPU strong-scaling sweep via ONE dedicated interactive salloc per world_size,
# run sequentially.  No backgrounding, no nested node subsetting -> each point
# has a clean, correct allocation.  Run this with the Bash tool's
# run_in_background (NOT a trailing '&') so it can be killed cleanly.
#
#   NODES:NPROC -> world_size
#   1:1 -> 1   1:2 -> 2   1:4 -> 4   2:4 -> 8   4:4 -> 16
set -o pipefail
ROOT=/pscratch/sd/w/whe1/direct_property
cd "$ROOT"
HERE=incite/scaling_plot
rm -f "$HERE/results/gpu_train_scaling.csv"

for c in 1:1 1:2 1:4 2:4 4:4; do
  N=${c%:*}; NP=${c#*:}; WS=$((N*NP))
  echo "################  salloc for world_size=$WS  (N=$N gpus/node=$NP)  ################"
  salloc -N"$N" -C gpu -q interactive -t 00:20:00 -A m3706_g \
    bash "$HERE/run_one_ws.sh" "$NP" || echo "SALLOC/RUN FAILED ws=$WS"
done
echo "ALL_GPU_WS_DONE"
echo "=== gpu_train_scaling.csv ==="
cat "$HERE/results/gpu_train_scaling.csv" 2>/dev/null
