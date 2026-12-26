#!/bin/bash
#SBATCH --job-name=recompilation
#SBATCH --account=bouman
#SBATCH --partition=ai
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=14
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/gautschi/%u/recompilation/%x-%j.log
# This job tests the branch of mbirtorch in ROOT/branch, and times it against version 0.2.1 in ROOT/main.
# Each argument is "tests" or a case of time_new_scans.py.
# Each version has its own empty compile caches.  The first process of a version fills them, and the second one uses
# them.  The order of the processes is main, branch, branch, main.

ROOT=${ROOT:-/scratch/gautschi/$USER/recompilation}
SCRIPT=$ROOT/mbirtorch_plans/plans/limit_recompilation/experiments/time_new_scans.py
OUT=$ROOT/results_${SLURM_JOB_ID:-local}

if [[ -n "$SLURM_JOB_ID" ]]; then
    source ~/load_conda_cuda.sh
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate mbirtorch_regression
    nvidia-smi
fi
export PYTHONDONTWRITEBYTECODE=1
set -o pipefail
mkdir -p "$OUT"

use_version() {     # The version of mbirtorch, and the folder of its compile caches.
    export PYTHONPATH=$ROOT/$1 TORCHINDUCTOR_CACHE_DIR=$OUT/$2/torch_cache TRITON_CACHE_DIR=$OUT/$2/triton_cache
}

for version in main branch; do
    echo "$version: $(git -C "$ROOT/$version" rev-parse HEAD)"
done

status=0
for step in "$@"; do
    echo "=== $step"
    if [[ "$step" == tests ]]; then
        use_version branch tests
        workers=()
        if python -c "import xdist" 2> /dev/null; then
            workers=(-n 4)
        fi
        (cd "$ROOT/branch" && python -c "import mbirtorch; print('mbirtorch under test:', mbirtorch.__file__)" \
            && python -m pytest tests ci -q -ra -p no:cacheprovider --durations=10 "${workers[@]}") || status=1
        continue
    fi
    use_version main prepare
    python -u "$SCRIPT" prepare "$step" "$OUT" || status=1
    for run in main_1 branch_1 branch_2 main_2; do
        use_version "${run%_*}" "${step}_${run%_*}"
        python -u "$SCRIPT" time "$step" "$OUT" "$run" 2>&1 | tee -a "$OUT/$step.txt" || status=1
    done
    python -u "$SCRIPT" compare "$step" "$OUT" branch_1 main_1 || status=1
    python -u "$SCRIPT" compare "$step" "$OUT" main_2 main_1 || status=1
    rm -f "$OUT/$step"_*.npy
done
exit $status
