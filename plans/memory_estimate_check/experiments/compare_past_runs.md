# Trial of the memory comparison on past nightly runs (2026-12-31)

**Question.**  What would the planned comparison have reported if it had existed since October 2026, and which errors in
the estimate does it find?

**Scripts**

- `estimate_check.py` compares the estimates with the measured peaks of one GPU nightly run.  The estimates come from
  `mbirtorch.estimate_resources`, without its 15% safety margin.
- `compare_past_runs.py` runs `estimate_check.py` for all GPU nightly runs since 2026-10-10, each with the mbirtorch code
  that the run measured.  It then inserts six errors into the estimate, one at a time, and compares the last run of
  greg_dev again.
- `copy_translation_model.py` shows the error in `copy_ct_model` that Section 6 of `plan.md` describes.

**How to run.**  The scripts need no GPU.  They ran in a cloud container with torch 2.16.0 in 39 seconds on 4 CPU cores:

    python compare_past_runs.py MBIRTORCH_REPO METRICS_ROOT > results/past_runs.txt

MBIRTORCH_REPO is a clone of mbirtorch that contains the measured commits.  METRICS_ROOT is a checkout of
mbirtorch_metrics (here 2101c73).

**Results.**  `results/past_runs.txt` has one line for each run and one line for each test that the mail would name.
Section 3 of `plan.md` gives the summary.  The comparison did not run for prerelease 11ff658e, because that version has no
attribute `memory_check_margin`.

**Limits**

- The estimates were computed on a CPU for CUDA devices.  In the nightly run, the same function runs on the GPU computer.
- Three of the six inserted errors do not change any estimate, because the step with the error does not have the largest
  memory in these tests.
