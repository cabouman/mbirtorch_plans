#!/bin/bash
# This job runs compare_projectors.py on one GPU, with mbirtorch 0.2.1 and one other commit.
#
# Usage on gautschi (H100):
#   sbatch -A bouman -p ai --nodes=1 --gres=gpu:1 --cpus-per-task=14 --time=00:30:00 \
#       compare_projectors_on_gpu.sh <folder>
# Usage on Negishi (MI210):
#   sbatch -A bouman-n -p gpu -q normal --nodes=1 --gres=gpu:1 --cpus-per-task=10 --time=00:30:00 \
#       compare_projectors_on_gpu.sh <folder>
#
# The folder contains three checkouts: "old" and "new" of mbirtorch, and "plans" of mbirtorch_plans.

FOLDER=$1
if [[ "$(hostname)" == *negishi* || -e /opt/rocm ]]; then
    source "/scratch/negishi/$USER/cone_back_kernels/python_rocm/bin/activate"
    # A profiler library of ROCm can crash programs that use PyTorch.  This variable prevents its use.
    export ROCPROFILER_REGISTER_ENABLED=0
    /opt/rocm/bin/rocm-smi --showproductname || true
else
    source ~/load_conda_cuda.sh
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate mbirtorch_regression
    nvidia-smi --query-gpu=name,driver_version --format=csv
fi
export PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR=$FOLDER/triton_cache TORCHINDUCTOR_CACHE_DIR=$FOLDER/inductor_cache
git -C "$FOLDER/old" log --oneline -1
git -C "$FOLDER/new" log --oneline -1

compare() {
    echo "=== $* ($(date +%T))"
    # The time limits together are shorter than the limit of the job.
    timeout "$LIMIT" python -u "$FOLDER/plans/plans/faster_projections/experiments/compare_projectors.py" \
        "$FOLDER/old" "$FOLDER/new" --device cuda --jobs "${SLURM_CPUS_PER_TASK:-8}" "$@"
    echo "exit code $?"
}

# With 400 rows, the back projections compute enough voxels to use the large programs of the kernels.
LIMIT=12m compare --functions triton --size 32 400 160
# This variable selects the simpler forward kernel of parallel beam.
export MBIRTORCH_SORTED_FORWARD=0
LIMIT=3m compare --functions triton --geometry parallel --size 32 400 160
unset MBIRTORCH_SORTED_FORWARD
LIMIT=5m compare --functions triton --size 8 24 32
LIMIT=8m compare --functions torch --size 32 400 160
echo "end ($(date +%T))"
