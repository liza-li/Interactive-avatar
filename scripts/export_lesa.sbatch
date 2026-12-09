#!/bin/bash
# Export LESA layered, vertex-coloured posed meshes for the web comparison.
# Writes <staging>/lesa/<subject>/test/<Take>/layers/mesh/mesh-fXXXXXX/*.ply
#
# Usage: sbatch scripts/export_lesa.sbatch ["00021 00036"] [spp]
#SBATCH --job-name=export-lesa-web
#SBATCH --account=cafilab
#SBATCH --partition=gpu-rtx5880
#SBATCH --qos=5880_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=2:00:00
#SBATCH --output=export-lesa-web-%j.log

set -euo pipefail
SUBJECTS="${1:-00021 00036}"
SPP="${2:-1}"

REPO="/home/zlimk/projects/2dts"
STAGING="/home/zlimk/projects/Interactive-avatar/staging/lesa"
CKPT_ROOT="/project/cafilab/lize/output/xhuman/lesa"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate 2dts

cd "${REPO}"
for s in ${SUBJECTS}; do
  echo "===== [$(date +%H:%M:%S)] LESA export subject ${s} ====="
  python -u test_avatar.py \
    --model lesa --dataset xhuman --subject "${s}" \
    --checkpoint "${CKPT_ROOT}/${s}/lesa_iter030000.pt" \
    --eval-split test --save-type mesh --render-spp "${SPP}" \
    --output-dir "${STAGING}/${s}"
done
echo "DONE [$(date +%H:%M:%S)]"
