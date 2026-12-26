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
# - "nightly_<geometry>_cells:<version>", which runs nightly_cells.py for one geometry of the nightly, for example cone
# - a path in mbirtorch that starts with "tests", which pytest runs in the clone in ROOT
# - "<path>:<version>", which runs the same tests in another version of mbirtorch
# - "measured_<geometry>_scan:<file>", which runs measured_scan.py for one scan
# COMMITS in time_kernels.py lists the versions.
# The variable PLANS can name another clone of mbirtorch_plans.  The clone in ROOT can then stay as it is while other
# jobs use it.
# The variable PYTHON_FOLDER can name the folder of another Python environment, for example with another Triton version.
# Section "How to run it" of time_back_kernels.md gives the commands that create the folder ROOT.

ROOT=/scratch/gautschi/$USER/cone_back_kernels
PLANS=${PLANS:-$ROOT/mbirtorch_plans}
EXPERIMENTS=$PLANS/plans/faster_cone_back_projection/experiments
OUT=$ROOT/results_$SLURM_JOB_ID

source ~/load_conda_cuda.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mbirtorch_regression
if [[ -n "$PYTHON_FOLDER" ]]; then
    export PATH=$PYTHON_FOLDER/bin:$PATH
fi
# The job writes nothing into the environment.  The compiled kernels of each environment have their own folder.
export PYTHONDONTWRITEBYTECODE=1 TRITON_CACHE_DIR=$ROOT/triton_cache${PYTHON_FOLDER:+_$(basename "$PYTHON_FOLDER")}
set -eo pipefail

echo "mbirtorch commit: $(git -C "$ROOT/mbirtorch" rev-parse HEAD)"
echo "plans commit: $(git -C "$PLANS" rev-parse HEAD)"
nvidia-smi

# pytest uses four processes if the environment has the package xdist.
workers=()
if python -c "import xdist" 2> /dev/null; then
    workers=(-n 4)
fi

status=0
mkdir "$OUT"
for step in "$@"; do
    echo "=== $step"
    name=${step%%:*}
    version=${step#"$name"}
    version=${version#:}
    if [[ "$name" == tests* ]]; then
        tree=$ROOT/mbirtorch
        if [[ -n "$version" ]]; then
            commit=$(cd "$EXPERIMENTS" && python -c "from time_kernels import COMMITS; print(COMMITS['$version'])")
            tree=$OUT/mbirtorch_$commit
            git -C "$ROOT/mbirtorch" worktree add --detach "$tree" "$commit"
        fi
        # PYTHONPATH selects this version instead of the installed mbirtorch.
        (cd "$tree" && PYTHONPATH=$PWD && export PYTHONPATH \
            && python -c "import mbirtorch; print('mbirtorch under test:', mbirtorch.__file__)" \
            && python -m pytest "$name" -ra "${workers[@]}") || status=1
        if [[ -n "$version" ]]; then
            git -C "$ROOT/mbirtorch" worktree remove --force "$tree"
        fi
    else
        if [[ "$name" == nightly_*_cells ]]; then
            geometry=${name#nightly_}
            python -u "$EXPERIMENTS/nightly_cells.py" "$ROOT/mbirtorch" "$ROOT/mbirtorch_metrics" "$OUT/$name" \
                "$version" "${geometry%_cells}" || status=1
        elif [[ "$name" == measured_*_scan ]]; then
            geometry=${name#measured_}
            python -u "$EXPERIMENTS/measured_scan.py" "${geometry%_scan}" "$ROOT/mbirtorch" "$version" "$OUT/$name" \
                || status=1
        else
            python -u "$EXPERIMENTS/time_kernels.py" "$name" "$ROOT/mbirtorch" "$OUT/$name" || status=1
        fi
        cat "$OUT/$name/results.csv" || true
    fi
done
exit $status
