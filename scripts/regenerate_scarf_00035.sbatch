#!/bin/bash
# Regenerate SCARF 00035 derived meshes with the retrained hybrid checkpoint,
# then bake their web colours. The existing eval assets for 00035 predate the
# retrain and use a collapsed NeRF (500-vertex cloth surface).
#SBATCH --job-name=scarf-00035-web
#SBATCH --account=cafilab
#SBATCH --partition=gpu-rtx5880
#SBATCH --qos=5880_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=2:00:00
#SBATCH --output=scarf-00035-web-%j.log

set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate scarf
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export MPLBACKEND=Agg

cd /home/zlimk/projects/SCARF
python -u scripts/eval_scarf_xhuman.py \
  --subject 00035 \
  --frames Take10:11,Take10:31 \
  --no_appearance
python -u /home/zlimk/projects/Interactive-avatar/scripts/export_scarf.py \
  --subjects 00035 \
  --out /home/zlimk/projects/Interactive-avatar/staging/scarf
echo "DONE [$(date +%H:%M:%S)]"
