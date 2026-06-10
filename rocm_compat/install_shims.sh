#!/bin/bash
# Install the pure-PyTorch ROCm compatibility shims into the active Python
# environment's site-packages. Run with the target venv's python on PATH:
#
#   source /path/to/rocm-venv/bin/activate
#   bash rocm_compat/install_shims.sh
#
# These replace the compiled torch_scatter / torch_cluster (which do not build
# against ROCm 6.4) and stub out NVIDIA's pynvml. See rocm_compat/README.md.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SP=$(python -c "import site; print(site.getsitepackages()[0])")
echo "installing shims into: $SP"
mkdir -p "$SP/torch_scatter" "$SP/torch_cluster"
cp "$HERE/torch_scatter/__init__.py" "$SP/torch_scatter/__init__.py"
cp "$HERE/torch_cluster/__init__.py" "$SP/torch_cluster/__init__.py"
cp "$HERE/pynvml.py" "$SP/pynvml.py"
echo "done. verify:"
python - <<'PY'
import torch_scatter, torch_cluster, pynvml
print("torch_scatter", torch_scatter.__version__)
print("torch_cluster", torch_cluster.__version__)
print("pynvml stub OK")
PY
