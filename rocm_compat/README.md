# ROCm compatibility shims (AMD GPUs)

Pure-PyTorch drop-in replacements used to run the GPU training benchmark on
**AMD ROCm** GPUs (tested on NCSA Delta, AMD Instinct MI100 / `gfx908`,
ROCm 6.4, `torch 2.6.0+rocm6.2.4`).

## Why

- `torch_scatter` / `torch_cluster` ship compiled CUDA/HIP kernels. On this
  machine they **fail to build** against the ROCm 6.4 toolchain (HIP compile
  errors in `fps_hip.hip`, `int2` types). The benchmark only uses
  `scatter` / `segment_coo` / `segment_csr` and `radius_graph`, all of which
  are expressible with native, device-agnostic torch ops — so these shims are
  GPU-correct and do **not** change the parallel-scaling shape being measured.
- `pynvml` is NVIDIA-only and is imported unconditionally by
  `src/train/logger.py`. The stub reports GPU utilisation as 0 and memory via
  `torch.cuda` so the side log is harmless; it does not touch the timed region.

## Install

```bash
source /path/to/rocm-venv/bin/activate
bash rocm_compat/install_shims.sh    # copies into the venv's site-packages
```

These are only needed on AMD. On NVIDIA, install the real compiled wheels from
the PyG wheel index instead.
