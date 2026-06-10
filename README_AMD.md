# Running the GPU training scaling benchmark on AMD ROCm

This documents how panel (b) of the scaling figure was reproduced on **AMD**
GPUs, in addition to the original NVIDIA/Perlmutter path. Tested on
**NCSA Delta**, partition `gpuMI100x8` (one node, 8× AMD Instinct MI100,
`gfx908`), ROCm 6.4.

## Results (this machine)

eSEN (EquiformerV2) + real DDP step, fixed 1920-molecule corpus, strong scaling:

| GPUs | s/epoch | throughput (mol/s) | speedup |
|------|---------|--------------------|---------|
| 1    | 11.22   | 171                | 1.00×   |
| 2    | 6.52    | 294                | 1.72×   |
| 4    | 4.44    | 432                | 2.53×   |
| 8    | 3.41    | 563                | 3.29×   |

`ws=16` is not run here — Delta has only one MI100 node (8 GPUs). Absolute
throughput is machine-dependent and not expected to match the Perlmutter A100
reference (kept in `results/gpu_train_scaling_perlmutter_ref.csv`).

## Environment

```bash
python3 -m venv rocm-venv && source rocm-venv/bin/activate
pip install --upgrade pip wheel
# ROCm PyTorch (match your ROCm; rocm6.2.4 wheels work against a 6.4 driver)
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/rocm6.2.4
pip install e3nn==0.4.4 torch_geometric "numpy==2.0.2" "scipy==1.13.1" \
            periodictable tqdm "matplotlib>=3.8" sympy
# eSEN backbone == fairchem's EquiformerV2; --no-deps then supply runtime deps
pip install 'fairchem-core==1.10.0' --no-deps
pip install ase lmdb numba orjson pydantic pyyaml submitit tensorboard \
            torchtnt hydra-core huggingface-hub pymatgen wandb
# ROCm shims for torch_scatter/torch_cluster/pynvml (see rocm_compat/)
bash rocm_compat/install_shims.sh
```

## Run

```bash
python make_mini_dataset.py                 # build dataset/P_S_Cl_bench (1920)
# single-node sweep ws=1,2,4,8 on one 8-GPU MI100 node, then plot:
srun -A <gpu-account> -p gpuMI100x8-interactive --nodes=1 --ntasks=1 \
     --gpus-per-node=8 --cpus-per-task=64 --mem=200g -t 01:00:00 \
     bash run_gpu_sweep_delta.sh
```

## AMD-specific notes / gotchas

- **Backend**: `bench_train_gpu.py` now selects the comms backend via
  `BENCH_BACKEND` (default `nccl` → RCCL on ROCm; was hardcoded `gloo`).
  gloo does the gradient all-reduce on the CPU and deadlocked here.
- **Broken GPU peer-to-peer**: RCCL collectives hang on this node with P2P on.
  `run_gpu_sweep_delta.sh` sets `NCCL_P2P_DISABLE=1` (routes RCCL over shared
  memory). Symptom without it: first `ALLGATHER`/`ALLREDUCE` hangs to the
  600 s watchdog timeout.
- **GPU-side reductions**: the end-of-run timing all-reduce was moved onto the
  CUDA device because the nccl/RCCL backend has no CPU backend.
- First epoch per world size is slow (one-time MIOpen kernel autotune); the
  warmup epochs absorb it and the cache (`$HOME`) carries across runs.
