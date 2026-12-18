#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 1 || ( $# -eq 1 && $1 != --with-wnnc ) ]]; then
  echo "Usage: bash scripts/install.sh [--with-wnnc]" >&2
  exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PROJ_HOME="$PWD"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CC="${CC:-gcc}"
export CXX="${CXX:-g++}"

if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
  echo "Missing $CUDA_HOME/bin/nvcc. Set CUDA_HOME to your CUDA 12.4 toolkit directory." >&2
  exit 1
fi
nvcc --version

python -m pip install -U pip setuptools wheel ninja
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -c 'import torch; torch.cuda.init()'
python -m pip install torch-scatter \
  -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
python -m pip install trimesh matplotlib opencv-python einops \
  numpy open3d scipy scikit-learn tqdm numba icecream jax \
  tensorboard tensorboardX rootutils python-fcl \
  pytorch-kinematics transforms3d rtree liger-kernel pyglet==1.5.13

# Each submodule's setup script expects to run in its own directory.
(cd data-convert && bash setup.sh)
(cd sdf-generate && bash setup.sh)
(cd chamfer-distance && python -m pip install . --no-build-isolation)
(cd mesh-sample && bash setup.sh)
(cd nvdiffrast && python -m pip install . --no-build-isolation)
(cd pytorch3d && python -m pip install . --no-build-isolation)
(cd mesh-graph-cut && bash setup.sh)

(cd ma-sh && bash compile.sh)
python -m pip install -e "$PROJ_HOME/ma-sh" --no-build-isolation
python -m pip install -e "$PROJ_HOME" --no-build-isolation

if [[ ${1:-} == --with-wnnc ]]; then
  (cd third_party/WNNC/ext && python -m pip install . --no-build-isolation)
fi

bash scripts/verify_install.sh
