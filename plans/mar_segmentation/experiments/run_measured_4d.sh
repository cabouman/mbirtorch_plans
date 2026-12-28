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
# measured_4d.py.  If the first argument is diagnose, the job runs diagnose_measured_4d.py with the
# other arguments.  The folder ROOT holds these items:
#   mbirtorch          a clone of mbirtorch at commit 07bf857 of the branch 4dbhc
#   mbirtorch_plans    a clone of mbirtorch_plans with this script.  The variable PLANS can name
#                      another clone, so that a job can start while another job uses this one.
#   Tella_15cP_Run3_April2024    the scan, unpacked

ROOT=/scratch/gautschi/$USER/mar_4d
PLANS=${PLANS:-$ROOT/mbirtorch_plans}

source ~/load_conda_cuda.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mbirtorch_regression
export PYTHONPATH=$ROOT/mbirtorch
export TRITON_CACHE_DIR=$ROOT/triton_cache

set -o pipefail
nvidia-smi
git -C $ROOT/mbirtorch log --oneline -1
git -C $PLANS log --oneline -1
cd $PLANS/plans/mar_segmentation/experiments
if [[ $1 == diagnose ]]; then
    python -u diagnose_measured_4d.py "${@:2}"
    exit
fi
python -u measured_4d.py "$@" | tee $ROOT/output_$SLURM_JOB_ID.txt || exit 1
# The command arms ends with the name of its json file.
JSON=$(sed -n 's/^wrote //p' $ROOT/output_$SLURM_JOB_ID.txt)
if [[ $1 == arms && -n $JSON ]]; then
    python summarize_measured_4d.py $JSON | tee ${JSON%.json}.md
fi
