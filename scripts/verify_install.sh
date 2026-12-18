#!/usr/bin/env bash
set -euo pipefail

python - <<'PY'
import torch

print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access a CUDA device.")

import mash_cpp
import ma_sh
import mash_hoi
import pytorch3d
import fcl
import pytorch_kinematics
from mesh_cut.Module.average_mesh_cutter import AverageMeshCutter

print("Core dependencies and template partitioning imports passed.")
PY
