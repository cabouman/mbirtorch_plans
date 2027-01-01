# Compare the memory estimate with the nightly measurements

Status: ACTIVE
Updated: 2027-01-01
Code: mbirtorch_metrics main (8cd0b68, pull request 12); no change in mbirtorch
Next step: The review after two months (step 8 in Section 4), about 2027-03-01.

## Summary

**After each GPU nightly run, a small program compares mbirtorch's memory estimate with the memory that the run
measured.**  Greg gets a mail when an estimate first falls below the measured value.  The comparison never fails a run,
and it changes nothing in mbirtorch.

On a computer with several GPUs, mbirtorch uses the estimate to choose the number of GPUs and to refuse a reconstruction
that does not fit.  An estimate that is too low can therefore let a reconstruction start and run out of memory.  Today no
automatic run finds such an error.

A trial on 26 past nightly runs shows that the comparison works:

- It would have sent four mails since 12 October, and each one shows estimates that are too low.
- It would have shown the error that Charlie corrected on 15 October (6747238), and also the error for ordinary parallel
  beam that is still open.
- The trial finds errors in the projection steps.  It does not find errors in the other steps of a reconstruction
  (Section 3).

This plan is the first step of the
[evaluation of model-based agentic engineering](https://claude.ai/artifact/KYozGFheBrp5UiMPGraxGV).

## 1. What exists today

- **Measurement.**  The nightly run measures the peak memory of each test.  A test is one operation, at one size, on one
  number of GPUs.  The run compares each peak with the previous run, and an increase of more than 8% is a failure.
- **Estimate.**  The public function `mbirtorch.estimate_resources` gives the estimate for a forward projection, a back
  projection, and a full reconstruction.  It needs no data and no GPU.
- **Expected accuracy.**  A comment in `mbirtorch/_memory_estimate.py` says that the estimate must be 1.00 to 1.30 times
  the measured peak.
- **Calibration mode.**  mbirtorch can already compare the two values during a reconstruction, but only if someone sets an
  environment variable.  The nightly run cannot use this mode, because it resets the counters that the nightly run reads.
- **Mail.**  The nightly run sends a mail for a failure, but not for a warning.  Warnings appear only on the dashboard.

## 2. The change

All changes are in `mbirtorch_metrics`.

**Compare.**  After the last measurement, the nightly program starts one more process.  This process calls
`estimate_resources` for each measured model and removes the 15% safety margin from the result.  The process starts after
the measurements, so it cannot affect them.  It takes about 6 seconds.

**Record.**  The run file gets the estimate of each test beside its measured peak.  These values allow a later look at
estimates that are too high.

**Report.**  In this plan, the ratio is the estimate divided by the measured peak.  A mail names a test in two cases:

- The ratio is below 1.00, and it was not below 1.00 in the previous run of the same branch.
- The ratio is below 1.00, and the previous run has no estimate for this test.

A known error is therefore mailed once for each branch and not every night.  Greg asked for a mail that is easy to read.
The mail therefore names each test in words, and it says how much more memory the test used than mbirtorch estimated.  For
the last run of greg_dev, the mail is:

```
greg_dev: mbirtorch's memory estimate is too low

Tests that used more GPU memory than mbirtorch estimated:

* Parallel beam, forward projection, sinogram 513 x 449 x 385, 1 GPU
  Estimated 1.14 GiB, used 1.37 GiB (20% more). This exceeds the safety margin.

* Parallel beam, reconstruction, sinogram 513 x 449 x 385, 1 GPU
  Estimated 2.06 GiB, used 2.23 GiB (8% more).

* Parallel beam, forward projection, sinogram 1024 x 1008 x 992, 1 GPU
  Estimated 8.63 GiB, used 9.32 GiB (8% more).

* Parallel beam, forward projection, sinogram 512 x 448 x 384, 1 GPU
  Estimated 1.13 GiB, used 1.16 GiB (2% more).

mbirtorch adds a safety margin of 15% to its estimate.  If a reconstruction needs more than the estimate and this margin, it can start and then run out of GPU memory.

Measured: commit a144ced9 with torch 2.14.1+cu132.
```

`experiments/results/past_mails.txt` has all mails of the trial in Section 3.

**Missing results.**  If the comparison cannot run, the mail says so and gives the error message.  The run then counts as
usual.  Without this message, a broken comparison would look like a night without errors.

**Tests that are compared.**  The comparison covers 79 of the 131 tests of today's nightly run: the projections and the
reconstructions in parallel, cone, and multi-axis parallel beam.  It leaves out three groups:

- The filter has no estimate of its own (35 tests).
- For the projections in translation CT, `estimate_resources` stops or gives a wrong result because of an error in
  `copy_ct_model` (10 tests, Section 6).
- `estimate_resources` does not accept the denoiser (7 tests).

**Torch versions.**  The nightly run also decides whether a new torch version is accepted.  The comparison has no part in
that decision, because its result is stored apart from the other warnings.

## 3. Trial on past runs

`experiments/compare_past_runs.md` describes the trial, and `experiments/results/past_runs.txt` has all values.

**Past runs.**  The table lists the mails that the comparison would have sent.  It covers all 26 runs since 12 October
2026 on the three branches.

| Branch | Date of the run | Tests in the mail | Lowest ratio | Cause |
| --- | --- | --- | --- | --- |
| prerelease | 12 October | 13 | 0.62 | first run; 8 of the 13 were corrected by 6747238 |
| main | 20 October | 5 | 0.82 | first run; ordinary parallel beam on one GPU |
| greg_dev | 26 December | 5 | 0.82 | first run; ordinary parallel beam on one GPU |
| main | 31 December | 1 | 0.93 | a new, larger test; ordinary parallel beam on one GPU |

No test moved back and forth across the limit.  Repeated runs of the same code gave peaks that differ by at most 0.4%.

**Inserted errors.**  We also inserted six errors into the estimate, one at a time.

| Inserted error | Estimates that change | Tests in the mail |
| --- | --- | --- |
| Cone back projection: half the memory of each view | 9 | 7 |
| Cone forward projection: half the memory of each view | 14 | 5 |
| Forward projection on one GPU: the error before 6747238 | 13 | 6 |
| Reconstruction: 6 instead of 9 arrays for the prior | 0 | 0 |
| Reconstruction: 5 instead of 7 arrays for the update direction | 0 | 0 |
| Reconstruction: no temporary sinograms of the line search | 0 | 0 |

**The comparison does not find the last three errors.**  The estimate of a reconstruction is the largest value over its
steps.  In the nightly tests, a projection step has the largest value, so an error in a smaller step does not change the
estimate.  Finding such errors needs a measurement of each step, which is not part of this plan.

Three more limits are important:

- The nightly run uses compiled code and mostly default settings.  The comparison says nothing about `compile_mode='off'`,
  for which an error of the estimate is already known.
- An error can be hidden if the estimate was too high before.  In the large tests, the estimate is up to 1.25 times the
  measured peak.
- The nightly run calls `sparse_forward_project` and `sparse_back_project`, and the estimate describes `forward_project`
  and `back_project`.  Their peaks can differ slightly.

## 4. Steps

Steps 1 to 7 are done, and step 8 follows.

1. **Write the comparison.**  It is in `tooling/scaling_tests/performance_tracking.py`.
2. **Add the mail.**  It is in `tooling/regression/run_regression.sh`.  The exit code of the run does not change.
3. **Add tests that need no GPU.**  They are in `tooling/scaling_tests/test_gate.py`.  They cover a new low estimate, a
   known low estimate, and a comparison that did not run.
4. **Repeat the trial with the finished code.**  The four mails name the same number of tests as the first table in
   Section 3.  The error inserted into the cone back projection again gives a mail with 7 tests.
5. **Open a pull request.**  It is
   [pull request 12](https://github.com/cabouman/mbirtorch_metrics/pull/12) of `mbirtorch_metrics`.
6. **Merge the pull request.**  Greg merged it on 2026-12-31.  Gautschi needs no update by hand, because each nightly run first updates its own copy of
   `mbirtorch_metrics`.
7. **Check the first nightly run.**  The comparison ran on the GPU computer on 2027-01-01 for all three branches, without an
   error.  Each run compared 79 of its 131 tests.  The estimate was too low for 6 tests of main and for 4 tests each of
   prerelease and greg_dev.  All of them are ordinary parallel beam on one GPU, as we expected.  The lowest ratio is 0.84,
   for the forward projection of the 513 x 449 x 385 test on main.
8. **Review after two months.**  We count the errors found, the false reports, and the time spent.  If the comparison
   found nothing useful, we remove it.

**Main risks:**

- The comparison could stop a nightly run by mistake.  To prevent this, the program catches every error and every time
  limit of the new process.
- `estimate_resources` could change.  It is a public function with documented results, so this is less likely than for a
  private function.  If it happens, the mail says that the comparison did not run.

**Alternatives that we do not recommend:**

- *A failure instead of a mail.*  The known errors would then make every first night fail.
- *A test in mbirtorch.*  The CI has no GPU, so it cannot measure the peak.
- *A warning on the dashboard.*  The nightly run sends no mail for a warning.  Warnings about memory also affect the
  decision about torch versions.

## 5. Decisions

Greg approved the plan on 2026-12-31, with the recommended answers to both questions:

- **A mail starts at a ratio of 1.00.**  mbirtorch states this limit itself.  The other choice was 0.87, below which the
  15% margin no longer covers the error.  With 0.87, the mails would name only 1 of the 5 known tests of 0.2.1.
- **The first night lists the errors that we already know.**  This is one mail for each branch, and it shows that the
  comparison and the mail work.

## 6. Two errors in mbirtorch that need separate work

This plan does not correct these errors.  Greg decided on 2026-12-31 that a separate branch of mbirtorch corrects both.
The project thread "Merge fix and faster kernels into greg_dev" made this branch: `claude/copy-and-memory-estimate`
(668ab13).  It is not merged yet.

- **The estimate for ordinary parallel beam on one GPU is too low.**  The ratio is 0.82 to 0.98 in 0.2.1 and 0.84 to 0.98
  in prerelease.  That thread found two causes:
  - The sorting of the pixel columns needs up to 20 bytes for each pixel column and view more than the estimate counts.
  - If the number of slices is not a multiple of 16, the forward projection makes a padded copy of the voxel values.  The
    estimate does not count this copy.  It is the larger cause for the 513 x 449 x 385 test.
- **`copy_ct_model` can change the geometry of a translation CT model.**  We found this error during the trial.  If the user
  sets `voxel_row_aspect` to 1.0, the copy replaces it with the automatic value and gives no warning.  In our example, the
  copy has the value 1000, and its projections are wrong by a factor of 1000.  `estimate_resources` uses this copy, so its
  result is also wrong for such a model.  `experiments/copy_translation_model.py` shows the error.

We compared the estimates of the corrected branch with the peaks of the last runs of greg_dev and main.  No test is below
1.00.  The lowest ratio in parallel beam is 1.006, for the forward projection of the 2048 x 1008 x 992 test on one GPU.

**Translation CT stays out of the comparison for now.**  The branch also makes `estimate_resources` work for the translation
tests.  Their estimates are 1.8 to 54 times the measured peaks, so an error that lowers the estimate would rarely be
visible.
