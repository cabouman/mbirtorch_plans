#!/bin/bash
#SBATCH --job-name=cone_kernels
#SBATCH --account=bouman
#SBATCH --partition=ai
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=14
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/gautschi/%u/cone_back_kernels/%x-%j.log
# This job runs experiments and tests on one H100 of gautschi.  Each argument is one of these:
# - an experiment of time_kernels.py
# - "nightly_cone_cells", which runs nightly_cone_cells.py
# - a path in mbirtorch that starts with "tests", which pytest runs
# Section "How to run it" of time_back_kernels.md gives the commands that create the folder ROOT.

ROOT=/scratch/gautschi/$USER/cone_back_kernels
EXPERIMENTS=$ROOT/mbirtorch_plans/plans/faster_cone_back_projection/experiments
OUT=$ROOT/results_$SLURM_JOB_ID

source ~/load_conda_cuda.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mbirtorch_regression
# The job uses the environment of the nightly and writes nothing into it.
export PYTHONDONTWRITEBYTECODE=1 TRITON_CACHE_DIR=$ROOT/triton_cache
set -eo pipefail

echo "mbirtorch commit: $(git -C "$ROOT/mbirtorch" rev-parse HEAD)"
echo "plans commit: $(git -C "$ROOT/mbirtorch_plans" rev-parse HEAD)"
nvidia-smi

status=0
mkdir "$OUT"
for step in "$@"; do
    echo "=== $step"
    if [[ "$step" == tests* ]]; then
        # PYTHONPATH selects the clone in ROOT instead of the installed mbirtorch.
        (cd "$ROOT/mbirtorch" && PYTHONPATH=$PWD && export PYTHONPATH \
            && python -c "import mbirtorch; print('mbirtorch under test:', mbirtorch.__file__)" \
            && python -m pytest "$step" -ra -n 4) || status=1
    else
        if [[ "$step" == nightly_cone_cells ]]; then
            python -u "$EXPERIMENTS/nightly_cone_cells.py" "$ROOT/mbirtorch" "$ROOT/mbirtorch_metrics" "$OUT/$step" \
                || status=1
        else
            python -u "$EXPERIMENTS/time_kernels.py" "$step" "$ROOT/mbirtorch" "$OUT/$step" || status=1
        fi
        cat "$OUT/$step/results.csv" || true
    fi
done
exit $status
