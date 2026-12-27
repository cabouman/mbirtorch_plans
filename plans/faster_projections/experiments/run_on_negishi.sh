#!/bin/bash
#SBATCH --job-name=cone_kernels
#SBATCH --account=bouman-n
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/negishi/%u/cone_back_kernels/%x-%j.log
# This job runs experiments and tests on one AMD MI210 of Purdue's cluster Negishi.  run_steps.sh describes the
# arguments.  Section "How to run it" of time_on_amd.md gives the commands that create the folder ROOT and the Python
# environment.

ROOT=/scratch/negishi/$USER/cone_back_kernels

source "$ROOT/python_rocm/bin/activate"
export TRITON_CACHE_DIR=$ROOT/triton_cache
# PyTorch loads a profiler library of ROCm.  With this library, some experiments for ordinary parallel beam crash when
# they measure the time of the kernels.  find_crash_on_amd.py describes the tests that show this.  The library does not
# load if this variable is 0.  A job can set it to 1, in order to run with the library.
export ROCPROFILER_REGISTER_ENABLED=${ROCPROFILER_REGISTER_ENABLED:-0}

/opt/rocm/bin/rocm-smi || true
source "${PLANS:-$ROOT/mbirtorch_plans}/plans/faster_projections/experiments/run_steps.sh" "$@"
