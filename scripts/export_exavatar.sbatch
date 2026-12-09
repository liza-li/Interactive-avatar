#!/bin/bash
# Export posed ExAvatar 3D Gaussians + tracked mesh for the web comparison.
#SBATCH --job-name=export-exavatar-web
#SBATCH --account=cafilab
#SBATCH --partition=gpu-rtx5880
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=1:00:00
#SBATCH --qos=5880_qos
#SBATCH --output=export-exavatar-web-%j.log

set -euo pipefail
SUBJECTS="${1:-00021 00036}"
OUT="/home/zlimk/projects/Interactive-avatar/staging/exavatar"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate exavatar
cd /home/zlimk/projects/Interactive-avatar
python -u scripts/export_exavatar.py --subjects ${SUBJECTS} --out "${OUT}" --no-canonical
echo "DONE [$(date +%H:%M:%S)]"
