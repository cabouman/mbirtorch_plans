#!/bin/bash
# Run one job of investigation A on a cluster.  The first argument names the job: copies.
#
# ROOT is a folder on the scratch disk that holds
#   activate.sh       loads the Python environment
#   mbirtorch/        a clone of mbirtorch at the commit to measure
#   mbirtorch_plans/  a clone of this repository
# The caller sets ROOT with the option --export of sbatch, and gives the options for the account, the GPUs, and the time.
SCRIPTS=$ROOT/mbirtorch_plans/plans/large_recon_memory/experiments/host_arrays
RESULTS=$ROOT/results
LOGS=$ROOT/logs/$SLURM_JOB_ID
mkdir -p "$RESULTS" "$LOGS"
source "$ROOT/activate.sh"
export PYTHONPATH=$ROOT/mbirtorch PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR=$ROOT/cache/triton TORCHINDUCTOR_CACHE_DIR=$ROOT/cache/inductor
NUM_GPUS=$(nvidia-smi --list-gpus | wc -l)

# A step that fails does not stop the steps after it.
step() {
  local name=$1; shift
  echo "$name starts $(date)"
  if python "$@" > "$LOGS/$name.log" 2>&1; then echo "$name done $(date)"; else echo "$name FAILED $(date)"; fi
  tail -n 25 "$LOGS/$name.log"
}

hostname; nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv
nvidia-smi topo -m; lscpu | grep -E "Model name|Socket|NUMA"; free -g | head -2
git -C "$ROOT/mbirtorch" log --oneline -1; git -C "$ROOT/mbirtorch_plans" log --oneline -1
cd "$SCRIPTS" || exit 1

case $1 in
  copies)
    for gpus in 1 2 4; do
      if [ "$gpus" -le "$NUM_GPUS" ]; then
        step "copies_$gpus" time_row_copies.py --gpus "$gpus" --folder "$RESULTS"
      fi
    done;;
esac
echo "all steps ended $(date)"
