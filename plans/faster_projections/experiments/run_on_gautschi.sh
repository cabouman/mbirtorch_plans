#!/bin/bash
#SBATCH --job-name=cone_kernels
#SBATCH --account=bouman
#SBATCH --partition=ai
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=14
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/gautschi/%u/cone_back_kernels/%x-%j.log
# This job runs experiments and tests on one H100 of gautschi.  run_steps.sh describes the arguments.
# The variable PYTHON_FOLDER can name the folder of another Python environment, for example with another Triton version.
# Section "How to run it" of time_back_kernels.md gives the commands that create the folder ROOT.

ROOT=/scratch/gautschi/$USER/cone_back_kernels

source ~/load_conda_cuda.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mbirtorch_regression
if [[ -n "$PYTHON_FOLDER" ]]; then
    export PATH=$PYTHON_FOLDER/bin:$PATH
fi
# The compiled kernels of each environment have their own folder.
export TRITON_CACHE_DIR=$ROOT/triton_cache${PYTHON_FOLDER:+_$(basename "$PYTHON_FOLDER")}

nvidia-smi
source "${PLANS:-$ROOT/mbirtorch_plans}/plans/faster_projections/experiments/run_steps.sh" "$@"
