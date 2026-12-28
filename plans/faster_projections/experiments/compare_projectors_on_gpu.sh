#!/bin/bash
# This job runs compare_projectors.py on one GPU, with mbirtorch 0.2.1 and one other commit.
#
# Usage on gautschi (H100):
#   sbatch -A bouman -p ai --nodes=1 --gres=gpu:1 --cpus-per-task=14 --time=00:20:00 \
#       compare_projectors_on_gpu.sh <folder>
# Usage on Negishi (MI210):
#   sbatch -A bouman-n -p gpu -q normal --nodes=1 --gres=gpu:1 --cpus-per-task=10 --time=00:20:00 \
#       compare_projectors_on_gpu.sh <folder>
#
# The folder contains three checkouts: "old" and "new" of mbirtorch, and "plans" of mbirtorch_plans.
# With more arguments after the folder, the job runs one comparison with these arguments of compare_projectors.py.

FOLDER=$1
shift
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
    python -u "$FOLDER/plans/plans/faster_projections/experiments/compare_projectors.py" "$FOLDER/old" "$FOLDER/new" \
        --device cuda --jobs "${SLURM_CPUS_PER_TASK:-8}" --time-limit 240 "$@"
    echo "exit code $?"
}

# On a node that has not used PyTorch recently, it takes minutes to read its libraries from the file system.  Without
# this line, the first processes can reach their time limit before they start to compute.
time python -c "import torch, triton"

if (( $# )); then
    compare "$@"
    exit
fi

# The first job on 2026-12-28 compared parallel beam, and on the H100 also the torch functions of all geometries.
# With 400 rows, the back projections compute enough voxels to use the large programs of the kernels.
for geometry in cone multiaxis; do
    compare --functions triton --geometry $geometry --size 32 400 160
done
compare --functions triton --geometry cone multiaxis --size 8 24 32
if [[ -e /opt/rocm ]]; then
    compare --functions torch --geometry cone multiaxis translation --size 32 400 160
fi
echo "end ($(date +%T))"
