#!/bin/bash
# Export posed iHuman 3D Gaussians + carrier mesh for the web comparison.
#SBATCH --job-name=export-ihuman-web
#SBATCH --account=cafilab
#SBATCH --partition=gpu-rtx5880
#SBATCH --qos=5880_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=1:30:00
#SBATCH --output=export-ihuman-web-%j.log

set -euo pipefail
SUBJECTS="${1:-00021 00036}"
OUT="/home/zlimk/projects/Interactive-avatar/staging/ihuman"

module purge 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ihuman
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/python3.9/site-packages/nvidia/cuda_nvrtc/lib:${LD_LIBRARY_PATH:-}
export BODY_MODEL_ROOT="/home/zlimk/projects/datasets/human_model_files"
export ZJU_MOCAP_ROOT=/home/zlimk/projects/datasets/zju_mocap

cd /home/zlimk/projects/ihuman
for s in ${SUBJECTS}; do
  echo "===== [$(date +%H:%M:%S)] iHuman export subject ${s} ====="
  python -u /home/zlimk/projects/Interactive-avatar/scripts/export_ihuman.py \
    --subject "${s}" \
    --checkpoint "/home/zlimk/projects/ihuman/outputs/xhuman_${s}/model.ckpt" \
    --frames 11 31 \
    --out "${OUT}"
done
echo "DONE [$(date +%H:%M:%S)]"
