#!/bin/bash
# Run the steps of one job of run_starts.md with one GPU.  The job parallel uses a parallel-beam scan, and the others the fuel
# nozzle scan.
#
#   sbatch [options] run_on_cluster.sh first | follow_up | sweep | parallel | by_slice
#
# ROOT is a folder on the scratch disk that holds
#   mbirtorch/        a clone of mbirtorch at the commit to measure
#   mbirtorch_plans/  a clone of this repository
#   mbirtorch_sweep/  a clone of mbirtorch at the branch claude/stream-to-disk (only for the jobs sweep and by_slice)
# ACTIVATE is a script that loads the Python environment.
# The caller sets both with the option --export of sbatch, and gives the options for the account, the GPU, and the time.
SCRIPTS=$ROOT/mbirtorch_plans/plans/large_recon_memory/experiments/coarse_start
NOZZLE=/depot/bouman/data/ORNL/pymbir/hfn_scan/TCR_Single_Channeled_SRC_M_2019-03-18_13-08-09.hdf5
NOZZLE_FOLDER=/depot/bouman/users/buzzard/large_recon_memory/fuel_nozzle_references
PARALLEL=/depot/bouman/users/buzzard/vcd_paper/sinograms/HPcell_1313_ds2_rows1080.h5
PARALLEL_FOLDER=/scratch/gautschi/buzzard/vcd_sec6/conf_paper/setA
RESULTS=$ROOT/results
LOGS=$ROOT/logs/$SLURM_JOB_ID
SCAN="fuel_nozzle --source $NOZZLE --folder $NOZZLE_FOLDER"
mkdir -p "$RESULTS" "$LOGS"
source "$ACTIVATE"
export PYTHONPATH=$ROOT/mbirtorch PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TRITON_CACHE_DIR=$ROOT/cache/triton TORCHINDUCTOR_CACHE_DIR=$ROOT/cache/inductor

# A step that fails does not stop the steps after it.
step() {
  local name=$1; shift
  echo "$name starts $(date)"
  if python "$@" > "$LOGS/$name.log" 2>&1; then echo "$name done $(date)"; else echo "$name FAILED $(date)"; fi
  tail -n 20 "$LOGS/$name.log"
}

hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
git -C "$ROOT/mbirtorch" log --oneline -1; git -C "$ROOT/mbirtorch_plans" log --oneline -1
cd "$SCRIPTS" || exit 1
step versions -c "import torch, triton, mbirtorch; print(torch.__version__, triton.__version__, mbirtorch.__file__, torch.cuda.device_count())"
case $1 in
first)
  # The two steps of run_starts.py write to the same file name, so each step has its own folder.  The first step runs the
  # main variants.
  step four_starts run_starts.py $SCAN --results "$RESULTS/four_starts" --seeds 0 1 2
  step other_starts run_starts.py $SCAN --results "$RESULTS/other_starts" --variants \
    fdk coarse2_128_scaled coarse2_detail_128 coarse42_128 coarse42_detail_128 coarse4_128
  step regularization match_regularization.py $SCAN --results "$RESULTS"
  ;;
follow_up)
  step coarse_4_few match_regularization.py $SCAN --results "$RESULTS/coarse_4" --factors 4 --sigma-x-factors 0.5 0.71 1.0 \
    --schedule few_subsets --iterations 200
  step coarse_4_default match_regularization.py $SCAN --results "$RESULTS/coarse_4" --factors 4 --sigma-x-factors 0.5 --iterations 200
  step coarse_2_few match_regularization.py $SCAN --results "$RESULTS/coarse_2" --factors 2 --sigma-x-factors 0.5 1.0 \
    --schedule few_subsets --iterations 60
  step long_starts run_starts.py $SCAN --results "$RESULTS/long_starts" --variants \
    fdk coarse42_sigma_128 coarse42_few_128 coarse42_100_128 coarse42_200_128 coarse42_200_20_128 fdk_from_16_long
  ;;
sweep)
  # The rise of a ray is about 130 slices.  The slabs are 1.5 and 0.37 times as thick.
  step starts_by_slice run_starts.py $SCAN --results "$RESULTS/starts_by_slice" --variants fdk coarse42_200_128
  step sweep run_sweep.py $SCAN --results "$RESULTS/sweep" --slabs 24 6 --starts fdk coarse42_200 --schedule from_16 \
    --iterations 30 --sweep-code "$ROOT/mbirtorch_sweep/experiments/stream_to_disk"
  ;;
parallel)
  # The views per detector channel change the cost of large subset counts, so the job uses two numbers of views.
  step parallel_1313 run_starts.py parallel_1313 --source $PARALLEL --folder $PARALLEL_FOLDER --results "$RESULTS/parallel" \
    --iterations 30 --variants fdk fdk_from_16 fdk_128 coarse42_200_128 coarse42_200_from_16 coarse42_few_128
  step parallel_657 run_starts.py parallel_657 --source $PARALLEL --folder $PARALLEL_FOLDER --results "$RESULTS/parallel" \
    --iterations 30 --variants fdk fdk_from_16 fdk_128 coarse42_200_128 coarse42_200_from_16
  ;;
by_slice)
  # These runs record the error of each group of slices after each iteration, because most of the error is at one end.
  step starts_by_slice run_starts.py $SCAN --results "$RESULTS/by_slice" --variants \
    fdk fdk_from_16 fdk_128 coarse42_few_128 coarse42_200_128
  step sweep_by_slice run_sweep.py $SCAN --results "$RESULTS/by_slice" --slabs 24 6 --starts fdk coarse42_200 \
    --schedule from_16 --sweep-code "$ROOT/mbirtorch_sweep/experiments/stream_to_disk"
  ;;
*) echo "unknown job: $1"; exit 1 ;;
esac
echo "all steps ended $(date)"
