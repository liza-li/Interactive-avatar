#!/bin/bash
# Export D3Human vertex-coloured posed meshes for the web comparison.
#SBATCH --job-name=export-d3human-web
#SBATCH --account=cafilab
#SBATCH --partition=gpu-rtx5880
#SBATCH --qos=5880_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=1:30:00
#SBATCH --output=export-d3human-web-%j.log

set -euo pipefail
SUBJECTS="${1:-00021 00036}"
OUT="/home/zlimk/projects/Interactive-avatar/staging/d3human"

module purge 2>/dev/null || true
module load cuda/11.8.0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate d3human
export PYTHONUNBUFFERED=1
export TORCH_CUDA_ARCH_LIST="8.0;8.9"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${CONDA_PREFIX}/lib:${CONDA_PREFIX}/lib/python3.9/site-packages/nvidia/cuda_nvrtc/lib:${LD_LIBRARY_PATH:-}"

cd /home/zlimk/projects/D3Human-code
python -u /home/zlimk/projects/Interactive-avatar/scripts/export_d3human.py \
  --subjects ${SUBJECTS} --out "${OUT}"
echo "DONE [$(date +%H:%M:%S)]"
