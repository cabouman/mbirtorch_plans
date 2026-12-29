#!/bin/bash
#SBATCH --job-name=mar_4d
#SBATCH --account=bouman
#SBATCH --partition=ai
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=14
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/gautschi/%u/mar_4d/%x-%j.log
# This job runs the experiments of measured_4d.md on one H100 of gautschi.  The first argument
# selects the work:
#   diagnose         diagnose_measured_4d.py, which checks the model of the scan and finds the width
#                    of the volume for the fixture.  All other work needs its output.
#   half             the comparison of ten arms with voxels of 0.30 mm
#   checks           the overview, and the comparison of six arms without positivity
#   iterations_30    the comparison of six arms with 30 iterations
#   iterations_30_no_positivity    the same without positivity
#   full             the comparison of seven arms with voxels of 0.15 mm, without positivity.  The
#                    fixture is estimated with voxels of 0.15 mm, or of 0.30 mm if this fails.
#
# The folder ROOT holds these items:
#   mbirtorch          a clone of mbirtorch at commit 07bf857 of the branch 4dbhc
#   mbirtorch_plans    a clone of mbirtorch_plans with this script.  The variable PLANS can name
#                      another clone, so that a job can start while another job uses this one.
#   Tella_15cP_Run3_April2024    the scan, unpacked

ROOT=/scratch/gautschi/$USER/mar_4d
PLANS=${PLANS:-$ROOT/mbirtorch_plans}
SCAN=$ROOT/Tella_15cP_Run3_April2024
RESULTS=$ROOT/results
# The holder is wider than the detector in the rows after this one.
NUM_ROWS=520
# The frames 1 to 8 are at rest, and the later ones move.
NUM_FRAMES=24
FIXTURE_DOWNSAMPLING=2

source ~/load_conda_cuda.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mbirtorch_regression
export PYTHONPATH=$ROOT/mbirtorch
export TRITON_CACHE_DIR=$ROOT/triton_cache

# This function checks the model of the scan.  It writes the width of the volume that describes the
# fixture best, in units of the field of view, to a file that all jobs read.
diagnose() {
    python -u diagnose_measured_4d.py $SCAN $RESULTS/diagnose_ds2.json --downsampling 2 \
        --num_rows $NUM_ROWS | tee $RESULTS/diagnose.txt || exit 1
}

read_fixture_scale() {
    FIXTURE_SCALE=$(sed -n 's/^best fixture scale //p' $RESULTS/diagnose.txt)
    [[ -n $FIXTURE_SCALE && $FIXTURE_SCALE != 0 ]] || { echo 'No fixture scale.'; exit 1; }
}

# This function compares arms.  Its arguments are the downsampling, the iterations, the positivity
# setting, and the arms.  The variable FIXTURE_DOWNSAMPLING selects the voxels for the fixture.
compare_arms() {
    local tag=_it$2_positivity_$3
    [[ $1 == 1 ]] && tag=${tag}_fixture_ds$FIXTURE_DOWNSAMPLING
    python -u measured_4d.py arms $SCAN $RESULTS --downsampling $1 --iterations $2 \
        --positivity $3 --tag $tag --num_rows $NUM_ROWS --fixture_scale $FIXTURE_SCALE \
        --fixture_downsampling $FIXTURE_DOWNSAMPLING --num_frames $NUM_FRAMES \
        --arms "${@:4}" || exit 1
    python summarize_measured_4d.py $RESULTS/arms_ds$1$tag.json | tee $RESULTS/arms_ds$1$tag.md
}

set -o pipefail
nvidia-smi
git -C $ROOT/mbirtorch log --oneline -1
git -C $PLANS log --oneline -1
cd $PLANS/plans/mar_segmentation/experiments
case $1 in
diagnose)
    diagnose ;;
half)
    read_fixture_scale
    compare_arms 2 10 on no_mar otsu fixed weights_none weights_otsu_3 weights_otsu_10 \
        weights_fixed_3 weights_fixed_10 both_fixed_3 both_fixed_10 ;;
checks)
    read_fixture_scale
    python -u measured_4d.py overview $SCAN $RESULTS --downsampling 2 --num_rows $NUM_ROWS \
        --fixture_scale $FIXTURE_SCALE --tag _no_fixture || exit 1
    compare_arms 2 10 off no_mar otsu fixed weights_fixed_3 weights_fixed_10 both_fixed_3 ;;
iterations_30)
    read_fixture_scale
    compare_arms 2 30 on no_mar otsu fixed weights_fixed_3 weights_fixed_10 both_fixed_3 ;;
iterations_30_no_positivity)
    read_fixture_scale
    compare_arms 2 30 off no_mar fixed weights_fixed_3 weights_fixed_10 both_fixed_3 otsu ;;
full)
    read_fixture_scale
    # With positivity, gamma 10 gives metal values that are more than twice too large.
    ARMS='no_mar fixed weights_fixed_3 weights_fixed_10 both_fixed_3 otsu weights_otsu_10'
    # The parentheses keep the job alive if the wide volume does not fit into the memory.
    (FIXTURE_DOWNSAMPLING=1; compare_arms 1 10 off $ARMS) || compare_arms 1 10 off $ARMS ;;
*)
    echo "Unknown work: $1"; exit 1 ;;
esac
