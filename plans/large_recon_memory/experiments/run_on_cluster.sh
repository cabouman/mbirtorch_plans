#!/bin/bash
# Run the baseline of run_baseline.md on a cluster.  The first argument is one_gpu, four_gpus, one_large_gpu,
# or ornl_comparison.
#
# ROOT is a folder on the scratch disk that holds
#   activate.sh       loads the Python environment
#   mbirtorch/        a clone of mbirtorch at the commit to measure
#   mbirtorch_plans/  a clone of this repository
# The caller sets ROOT with the option --export of sbatch, and gives the options for the account, the GPUs, and the time.
SCRIPTS=$ROOT/mbirtorch_plans/plans/large_recon_memory/experiments
NOZZLE=/depot/bouman/data/ORNL/pymbir/hfn_scan/TCR_Single_Channeled_SRC_M_2019-03-18_13-08-09.hdf5
NOZZLE_FOLDER=/depot/bouman/users/buzzard/large_recon_memory/fuel_nozzle_references
ORNL_CACHE=/scratch/gautschi/buzzard/leap_ornl/data     # weights and parameters of the ORNL comparison scan
RESULTS=$ROOT/results
LOGS=$ROOT/logs/$SLURM_JOB_ID
mkdir -p "$RESULTS" "$LOGS"
source "$ROOT/activate.sh"
export PYTHONPATH=$ROOT/mbirtorch PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TRITON_CACHE_DIR=$ROOT/cache/triton TORCHINDUCTOR_CACHE_DIR=$ROOT/cache/inductor

# A step that fails does not stop the steps after it.
step() {
  local name=$1; shift
  echo "$name starts $(date)"
  if python "$@" > "$LOGS/$name.log" 2>&1; then echo "$name done $(date)"; else echo "$name FAILED $(date)"; fi
  tail -n 4 "$LOGS/$name.log"
}

hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
git -C "$ROOT/mbirtorch" log --oneline -1; git -C "$ROOT/mbirtorch_plans" log --oneline -1
cd "$SCRIPTS" || exit 1
step versions -c "import torch, triton, mbirtorch; print(torch.__version__, triton.__version__, mbirtorch.__file__, torch.cuda.device_count())"

case $1 in
  one_gpu|one_large_gpu)
    step small_reference run_baseline.py small --make-reference 400 --folder "$RESULTS/small" --num-gpus 1
    step small run_baseline.py small --folder "$RESULTS/small" --results "$RESULTS" --num-gpus 1
    step fuel_nozzle run_baseline.py fuel_nozzle --source "$NOZZLE" --folder "$NOZZLE_FOLDER" --results "$RESULTS" --num-gpus 1
    if [ "$1" = one_large_gpu ]; then
      step half run_baseline.py half --folder "$RESULTS" --num-gpus 1 --no-error
    fi;;
  four_gpus)
    step half run_baseline.py half --folder "$RESULTS" --num-gpus 4 --no-error
    step fuel_nozzle run_baseline.py fuel_nozzle --source "$NOZZLE" --folder "$NOZZLE_FOLDER" --results "$RESULTS" --num-gpus 4;;
  ornl_comparison)
    step ornl_comparison run_baseline.py ornl_comparison --source "$ORNL_CACHE" --folder "$RESULTS" --num-gpus 4 --no-error;;
esac
echo "all steps ended $(date)"
