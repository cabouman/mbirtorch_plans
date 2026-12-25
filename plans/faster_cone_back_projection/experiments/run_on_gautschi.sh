#!/bin/bash
#SBATCH --job-name=cone_back_kernels
#SBATCH --account=bouman
#SBATCH --partition=ai
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=14
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/gautschi/%u/cone_back_kernels/%x-%j.log
# This job runs time_back_kernels.py on one H100 of gautschi.  Section "How to run it" of time_back_kernels.md
# gives the commands that create the folder ROOT.

ROOT=/scratch/gautschi/$USER/cone_back_kernels
EXPERIMENTS=$ROOT/mbirtorch_plans/plans/faster_cone_back_projection/experiments
OUT=$ROOT/results_$SLURM_JOB_ID

source ~/load_conda_cuda.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mbirtorch_regression
# The job uses the environment of the nightly and writes nothing into it.  PYTHONPATH selects the copy of
# mbirtorch in ROOT instead of the installed one.
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$ROOT/mbirtorch TRITON_CACHE_DIR=$ROOT/triton_cache
set -eo pipefail
python -c "import mbirtorch, sys; sys.exit(not mbirtorch.__file__.startswith('$ROOT/mbirtorch/'))" \
    || { echo "The job would test the wrong copy of mbirtorch."; exit 1; }

echo "plans commit: $(git -C "$ROOT/mbirtorch_plans" rev-parse HEAD)"
nvidia-smi
# A value of 1 means that only administrators can read the detailed counters of the GPU.
grep -i RmProfilingAdminOnly /proc/driver/nvidia/params || true

status=0
python -u "$EXPERIMENTS/time_back_kernels.py" "$OUT" || status=$?
echo "=== results.csv"
cat "$OUT/results.csv" || true
echo "=== an example of the counter readings"
cat "$OUT/counters_all_0_today.txt" || true
exit $status
