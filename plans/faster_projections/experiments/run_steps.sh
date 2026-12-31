# This file runs the steps of a job.  A job script such as run_on_gautschi.sh first chooses the Python environment and
# sets the folder ROOT.  It then reads this file with "source", and it passes its own arguments.
# Each argument is one of these:
# - an experiment of time_kernels.py
# - "<test>_<geometry>" for a test of time_block_sizes.py, for example "block_sizes_cone".  The tests are block_sizes,
#   slice_counts, sinogram_sizes, weighted_channels, more_registers, warp_limits, voxel_sizes, pixel_counts,
#   program_sizes, chosen_sizes, and few_voxels.  The geometry is cone or multiaxis_parallel.
# - "first_use", which runs time_first_use.py
# - "nightly_<geometry>_cells:<version>", which runs nightly_cells.py for one geometry of the nightly, for example cone
# - a path in mbirtorch that starts with "tests", which pytest runs in the clone in ROOT
# - "<path>:<version>", which runs the same tests in another version of mbirtorch
# - "measured_<geometry>_scan:<file>", which runs measured_scan.py for one scan
# COMMITS in time_kernels.py lists the versions.
# The variable PLANS can name another clone of mbirtorch_plans.  The clone in ROOT can then stay as it is while other
# jobs use it.

set -eo pipefail
PLANS=${PLANS:-$ROOT/mbirtorch_plans}
EXPERIMENTS=$PLANS/plans/faster_projections/experiments
OUT=$ROOT/results_$SLURM_JOB_ID
BLOCK_TESTS="block_sizes|slice_counts|sinogram_sizes|weighted_channels|more_registers|warp_limits|voxel_sizes"
BLOCK_TESTS="$BLOCK_TESTS|pixel_counts|program_sizes|chosen_sizes|few_voxels"
export PYTHONDONTWRITEBYTECODE=1            # The job writes nothing into the Python environment.

echo "mbirtorch commit: $(git -C "$ROOT/mbirtorch" rev-parse HEAD)"
echo "plans commit: $(git -C "$PLANS" rev-parse HEAD)"

# pytest uses four processes if the environment has the package xdist.
workers=()
if python -c "import xdist" 2> /dev/null; then
    workers=(-n 4)
fi

status=0
mkdir "$OUT"
for step in "$@"; do
    echo "=== $step"
    name=${step%%:*}
    version=${step#"$name"}
    version=${version#:}
    if [[ "$name" == tests* ]]; then
        tree=$ROOT/mbirtorch
        if [[ -n "$version" ]]; then
            commit=$(cd "$EXPERIMENTS" && python -c "from time_kernels import COMMITS; print(COMMITS['$version'])")
            tree=$OUT/mbirtorch_$commit
            git -C "$ROOT/mbirtorch" worktree add --detach "$tree" "$commit"
        fi
        # PYTHONPATH selects this version instead of the installed mbirtorch.
        (cd "$tree" && PYTHONPATH=$PWD && export PYTHONPATH \
            && python -c "import mbirtorch; print('mbirtorch under test:', mbirtorch.__file__)" \
            && python -m pytest "$name" -ra "${workers[@]}") || status=1
        if [[ -n "$version" ]]; then
            git -C "$ROOT/mbirtorch" worktree remove --force "$tree"
        fi
    else
        if [[ "$name" == nightly_*_cells ]]; then
            geometry=${name#nightly_}
            python -u "$EXPERIMENTS/nightly_cells.py" "$ROOT/mbirtorch" "$ROOT/mbirtorch_metrics" "$OUT/$name" \
                "$version" "${geometry%_cells}" || status=1
        elif [[ "$name" == first_use ]]; then
            python -u "$EXPERIMENTS/time_first_use.py" "$ROOT/mbirtorch" "$OUT/$name" || status=1
        elif grep -qE "^($BLOCK_TESTS)_" <<< "$name"; then
            geometry=${name#*_*_}
            python -u "$EXPERIMENTS/time_block_sizes.py" "${name%"_$geometry"}" "$geometry" "$ROOT/mbirtorch" \
                "$OUT/$name" || status=1
        elif [[ "$name" == measured_*_scan ]]; then
            geometry=${name#measured_}
            python -u "$EXPERIMENTS/measured_scan.py" "${geometry%_scan}" "$ROOT/mbirtorch" "$version" "$OUT/$name" \
                || status=1
        else
            python -u "$EXPERIMENTS/time_kernels.py" "$name" "$ROOT/mbirtorch" "$OUT/$name" || status=1
        fi
        cat "$OUT/$name/results.csv" || true
    fi
done
exit $status
