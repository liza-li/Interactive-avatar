#!/bin/bash
# Export SCARF derived surfaces with baked NeRF / body-texture colour.
#SBATCH --job-name=export-scarf-web
#SBATCH --account=cafilab
#SBATCH --partition=gpu-rtx5880
#SBATCH --qos=5880_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=1:00:00
#SBATCH --output=export-scarf-web-%j.log

set -euo pipefail
SUBJECTS="${1:-00021 00036}"
OUT="/home/zlimk/projects/Interactive-avatar/staging/scarf"

module purge 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate scarf
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export MPLBACKEND=Agg

cd /home/zlimk/projects/SCARF
python -u /home/zlimk/projects/Interactive-avatar/scripts/export_scarf.py \
  --subjects ${SUBJECTS} --out "${OUT}"
echo "DONE [$(date +%H:%M:%S)]"
