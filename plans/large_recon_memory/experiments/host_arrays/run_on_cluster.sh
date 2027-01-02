#!/bin/bash
# Run one job of investigation A on a cluster.  The first argument names the job: copies,
# one_gpu, four_gpus, one_large_gpu, or padded.
#
# ROOT is a folder on the scratch disk that holds
#   activate.sh       loads the Python environment
#   mbirtorch/        a clone of mbirtorch at the commit to measure
#   mbirtorch_plans/  a clone of this repository
# BASELINE is the same kind of folder from the baseline of ../run_baseline.md.  It holds the reference of the small scan.
# The caller sets both with the option --export of sbatch, and gives the options for the account, the GPUs, and the time.
PADDED=/scratch/gilbreth/buzzard/cone_slab/sweep_a100/data/sino.npy     # the padded example, simulated in December 2026
NOZZLE=/depot/bouman/data/ORNL/pymbir/hfn_scan/TCR_Single_Channeled_SRC_M_2019-03-18_13-08-09.hdf5
NOZZLE_FOLDER=/depot/bouman/users/buzzard/large_recon_memory/fuel_nozzle_references
SCRIPTS=$ROOT/mbirtorch_plans/plans/large_recon_memory/experiments/host_arrays
RESULTS=$ROOT/results
LOGS=$ROOT/logs/$SLURM_JOB_ID
mkdir -p "$RESULTS" "$LOGS"
source "$ROOT/activate.sh"
export PYTHONPATH=$ROOT/mbirtorch PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TRITON_CACHE_DIR=$ROOT/cache/triton TORCHINDUCTOR_CACHE_DIR=$ROOT/cache/inductor
NUM_GPUS=$(nvidia-smi --list-gpus | wc -l)

# A step that fails does not stop the steps after it.
step() {
  local name=$1; shift
  echo "$name starts $(date)"
  if python "$@" > "$LOGS/$name.log" 2>&1; then echo "$name done $(date)"; else echo "$name FAILED $(date)"; fi
  tail -n 60 "$LOGS/$name.log"
}

hostname; nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv
nvidia-smi topo -m; lscpu | grep -E "Model name|Socket|NUMA"; free -g | head -2
git -C "$ROOT/mbirtorch" log --oneline -1; git -C "$ROOT/mbirtorch_plans" log --oneline -1
cd "$SCRIPTS" || exit 1
METHODS="recon host gpu_reads"

case $1 in
  copies)
    for gpus in 1 2 4; do
      if [ "$gpus" -le "$NUM_GPUS" ]; then
        step "copies_$gpus" time_row_copies.py --gpus "$gpus" --folder "$RESULTS"
      fi
    done;;
  one_gpu)
    step small run_host_recon.py small --folder "$BASELINE/results/small" --results "$RESULTS"
    step fuel_nozzle run_host_recon.py fuel_nozzle --source "$NOZZLE" --folder "$NOZZLE_FOLDER" --results "$RESULTS"
    step half run_host_recon.py half --methods host --seeds 0 --iterations 6 --results "$RESULTS"
    PYTORCH_ALLOC_CONF=expandable_segments:True step half_expandable \
      run_host_recon.py half --methods host --seeds 0 --iterations 6 --results "$RESULTS/expandable";;
  four_gpus)
    step copies_1 time_row_copies.py --gpus 1 --folder "$RESULTS"
    step copies_4 time_row_copies.py --gpus 4 --folder "$RESULTS"
    step small run_host_recon.py small --folder "$BASELINE/results/small" --results "$RESULTS" --num-gpus 4 --seeds 0 \
      --methods $METHODS
    step half run_host_recon.py half --results "$RESULTS" --num-gpus 4 --seeds 0 1 --methods $METHODS
    step large run_host_recon.py large --methods gpu_reads host --seeds 0 --iterations 5 --results "$RESULTS" --num-gpus 4
    step fuel_nozzle run_host_recon.py fuel_nozzle --source "$NOZZLE" --folder "$NOZZLE_FOLDER" --results "$RESULTS" \
      --num-gpus 4 --seeds 0 1 --methods $METHODS;;
  one_large_gpu)
    step small run_host_recon.py small --results "$RESULTS" --seeds 0 --methods $METHODS
    step fuel_nozzle run_host_recon.py fuel_nozzle --source "$NOZZLE" --folder "$NOZZLE_FOLDER" --results "$RESULTS" \
      --seeds 0 1 --methods $METHODS
    step half run_host_recon.py half --results "$RESULTS" --seeds 0 --iterations 6 --methods $METHODS;;
  padded)
    step small run_host_recon.py small --folder "$BASELINE/results/small" --results "$RESULTS" --num-gpus 4 --seeds 0 1 \
      --methods recon two_sinograms
    step fuel_nozzle run_host_recon.py fuel_nozzle --source "$NOZZLE" --folder "$NOZZLE_FOLDER" --results "$RESULTS" \
      --num-gpus 4 --seeds 0 1 --methods recon two_sinograms
    step padded run_host_recon.py padded --source "$PADDED" --results "$RESULTS" --num-gpus 4 --seeds 0 --iterations 5 \
      --methods two_sinograms;;
esac
echo "all steps ended $(date)"
