#!/bin/bash
# Export posed SplattingAvatar 3D Gaussians + tracked mesh for the web comparison.
#SBATCH --job-name=export-splatting-web
#SBATCH --account=cafilab
#SBATCH --partition=gpu-rtx5880
#SBATCH --qos=5880_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=1:00:00
#SBATCH --output=export-splatting-web-%j.log

set -euo pipefail
SUBJECTS="${1:-00021 00036}"
OUT="/home/zlimk/projects/Interactive-avatar/staging/splattingavatar"

module purge 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate splatting
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="${CUDA_HOME:-/usr/local/cuda}/lib64:${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

cd /home/zlimk/projects/Interactive-avatar
python -u scripts/export_splattingavatar.py --subjects ${SUBJECTS} --out "${OUT}" --no-canonical
echo "DONE [$(date +%H:%M:%S)]"
