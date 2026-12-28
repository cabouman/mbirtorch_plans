#!/bin/bash
#SBATCH --job-name=mar_4d
#SBATCH --account=bouman
#SBATCH --partition=ai
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=14
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/gautschi/%u/mar_4d/%x-%j.log
# This job runs measured_4d.py on one H100 of gautschi.  The arguments of the job are the arguments of
# measured_4d.py.  The folder ROOT holds these items:
#   mbirtorch          a clone of mbirtorch at commit 07bf857 of the branch 4dbhc
#   mbirtorch_plans    a clone of mbirtorch_plans with this script
#   Tella_15cP_Run3_April2024    the scan, unpacked

ROOT=/scratch/gautschi/$USER/mar_4d

source ~/load_conda_cuda.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mbirtorch_regression
export PYTHONPATH=$ROOT/mbirtorch
export TRITON_CACHE_DIR=$ROOT/triton_cache

nvidia-smi
git -C $ROOT/mbirtorch log --oneline -1
git -C $ROOT/mbirtorch_plans log --oneline -1
python -u $ROOT/mbirtorch_plans/plans/mar_segmentation/experiments/measured_4d.py "$@"
