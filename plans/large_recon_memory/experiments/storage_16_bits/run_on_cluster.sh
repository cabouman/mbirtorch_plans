#!/bin/bash
# Run the rounding test of rounding.md on one GPU, on the small scan and on the fuel nozzle scan.
#
# ROOT is the folder of the baseline runs (see ../run_on_cluster.sh).  It holds activate.sh, mbirtorch/, and the reference of the
# small scan.  PLANS is a clone of this repository.  The caller sets both with the option --export of sbatch, and gives the
# options for the account, the GPU, and the time.
NOZZLE=/depot/bouman/data/ORNL/pymbir/hfn_scan/TCR_Single_Channeled_SRC_M_2019-03-18_13-08-09.hdf5
NOZZLE_FOLDER=/depot/bouman/users/buzzard/large_recon_memory/fuel_nozzle_references
RESULTS=$ROOT/results/storage_16_bits
source "$ROOT/activate.sh"
export PYTHONPATH=$ROOT/mbirtorch PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TRITON_CACHE_DIR=$ROOT/cache/triton TORCHINDUCTOR_CACHE_DIR=$ROOT/cache/inductor
mkdir -p "$RESULTS/small" "$RESULTS/fuel_nozzle"
cp -n "$ROOT"/results/small/{reference,mask}.npy "$RESULTS/small/"

# all FORMAT: the same format for the five arrays
all() { echo "recon=$1,error=$1,weights=$1,hessian=$1,projected_update=$1"; }
SMALLEST=recon=int16_short,error=int16_short,weights=log8,hessian=coarse2,projected_update=int16_short
CASES="$(all int16_short) $(all float16) $SMALLEST hessian=coarse2 hessian=coarse4 weights=log8
       recon=float16 recon=modes_float16 error=float16 error=modes_float16"

hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
git -C "$ROOT/mbirtorch" log --oneline -1; git -C "$PLANS" log --oneline -1
cd "$PLANS/plans/large_recon_memory/experiments/storage_16_bits" || exit 1
python run_rounding.py small --folder "$RESULTS/small" --iterations 40 --seeds 0 1 2 --cases float32 $CASES
python run_rounding.py fuel_nozzle --source "$NOZZLE" --folder "$NOZZLE_FOLDER" --results "$RESULTS/fuel_nozzle" \
  --compare-at 6 15 --seeds 0 1 --cases float32
python run_rounding.py fuel_nozzle --source "$NOZZLE" --folder "$NOZZLE_FOLDER" --results "$RESULTS/fuel_nozzle" \
  --compare-at 6 15 --seeds 0 --cases $CASES
