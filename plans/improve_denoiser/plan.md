# Improve the qGGMRF denoiser, plan of record

Status: PAUSED
Updated: 2026-12-26
Code: mbirtorch `main` and `prerelease` at ae82c8f (version 0.2.1) hold the scaling fix as Charlie's commit 2498dc1.  The other changes of this plan are not in `prerelease` or `main`: requests #15, #17, #18 and #19 into `greg_dev` plus merge d64e31e into`greg_dev`, which lowered the default iteration limit of denoise from 200 to 50.

Next step: The work is paused until Greg and Charlie choose the stopping rule and the noise estimate from the options in the section "Open decisions".

This plan replaces the starting prompt of 2026-10-03, `improve_qggmrf_denoiser.md`.
The prompt is in the git history:
`git show acae18c:plans/improve_denoiser/improve_qggmrf_denoiser.md`.

Paths.  `findings/` and `experiments/` are folders of this plan.  Paths that start
with `mbirtorch/`, `tests/`, `docs/` or `dev_scripts/` are in the mbirtorch
repository.  A pull request number, such as #17, is a pull request of the mbirtorch
repository, such as https://github.com/cabouman/mbirtorch/pull/17.

## Summary

This plan fixed the scaling of `QGGMRFDenoiser.denoise`.  It also evaluated the
stopping rule, the noise estimate, the clamp on the step size, and a faster solver.
The plan began on 2026-10-03, after a test in the pcdrecon repository found the
scaling problem.  The update of each voxel used the wrong second derivative of the
data term.  As a result, `denoise` barely changed an image in large units, such as
Hounsfield units (HU).

The scaling fix is in `main`, `prerelease` and `greg_dev`.  Charlie's commit
2498dc1 on `prerelease` makes the same fix as pull request #14 on `greg_dev`.  The
fix is in `main` since version 0.2.0.

Five other changes of this plan are not on `prerelease`.  Each came in through a
pull request into `greg_dev`.  GitHub keeps the commits of a pull request after its
branches are deleted.  For example, `git fetch origin pull/17/head` fetches the
commits of pull request #17.  The section "The changes on `greg_dev`" describes the
five changes and what becomes of each:

- The stopping rule and the noise estimate wait for a decision by Greg and Charlie.
- The warning for a large step size waits for a decision on whether it is still
  wanted.
- The recompilation fix on the mbirtorch branch `claude/project-thread-tj2wb3`
  replaces the change that compiles the denoiser update once for all noise levels.
- The rewrite of the page about the performance dashboard is not a denoiser change.

## The six steps

The plan had six steps.  Greg reviewed the result of each step before the next
step started.  The table gives the result of each step and its record.

| Step | Question | Result | Record |
|---|---|---|---|
| 1 | Does the result of `denoise` depend on the unit of the image? | Yes, before the fix. | `experiments/scale_equivariance.md` |
| 2 | Fix the update direction. | Pull request #14 into `greg_dev` on 2026-10-03.  Charlie made the same fix on `prerelease` on 2026-10-12. | The section "The scaling problem and its fix" |
| 3 | Does any test depend on the old update? | The tests with stored values had been removed earlier, in 8de36e1.  Pull request #14 replaced two denoiser tests by a test of scale equivariance. | The message of commit 226b33f |
| 4 | How should `denoise` stop, and after how many iterations? | Greg chose the gradient rule and the noise estimate from voxel pairs 5 apart on 2026-10-05.  Pull request #17 into `greg_dev`. | `findings/step4_stopping_rule.md` |
| 5 | Would a faster solver be better than VCD? | Waits, by Greg's decision of 2026-10-05. | The section "The faster solver" |
| 6 | Should the clamp on the step size change, and does `recon` need a scaling fix? | Keep the clamp, and make no scaling change.  Greg chose a warning for a step size above 10 on 2026-10-06.  Pull request #19 into `greg_dev`. | `experiments/alpha_clamp.md` |

On 2026-10-15, Greg stopped the development of `greg_dev`, and the work moved to
`prerelease`.  Charlie then suggested alternatives for the stopping rule and the
noise estimate.  Two records compare his suggestions with the choices of step 4:
`experiments/stopping_example.md` and `experiments/noise_median.md`.

## The scaling problem and its fix

`denoise` approximates the MAP estimate, which is the image \( x \) that minimizes

$$
J(x) = \frac{\lVert y - x \rVert^2}{2 \sigma_y^2} + \sum_{\lbrace i, j \rbrace} b_{ij} \rho(x_i - x_j) .
$$

Here \( y \) is the noisy image, and \( \sigma_y \) is its noise level.  The
\( b_{ij} \) are the neighbor weights, and \( \rho \) is the qGGMRF potential with
the scale \( \sigma_x \).  The ratio \( r = \sigma_x / \sigma_y \) sets the
strength of the prior.  A smaller \( r \) gives a stronger prior.

VCD, the vectorized coordinate descent of `denoise`, updates a subset of voxels at
once.  Each voxel \( i \) of the subset moves along the direction

$$
\delta_i = - \frac{g_i + g^{prior}_i}{h_i + h^{prior}_i} .
$$

Here \( g_i = (x_i - y_i) / \sigma_y^2 \) and \( h_i = 1/\sigma_y^2 \) are the
first and second derivatives of the data term.  \( g^{prior}_i \) and
\( h^{prior}_i \) are the same derivatives of the prior's surrogate.  A line search
then multiplies the direction by a step size \( \alpha \).  The code clamps
\( \alpha \) to at most 1.5.

Before the fix, the code used 1 in place of \( h_i \).  The effect of this error
grew with \( \sigma_y \).  Take an image in HU with \( \sigma_y = 182 \) and
\( r = 0.1 \).  The correct direction was then at least 328 times as long as the
direction of the code **[derived in `experiments/alpha_clamp.md`]**.  The clamp
held \( \alpha \) at 1.5, so each step was more than 200 times too short.  For an
image with \( \sigma_y \) much smaller than 1, such as an image in attenuation
units, a test found no effect.  The starting prompt found the same error in mbirjax
0.7.3 **[checked in the wheel from PyPI]**.

The fix uses \( 1/\sigma_y^2 \) as the second derivative.  With the fix, the result
of `denoise` does not depend on the unit of the image.  A check on `main` at
ae82c8f confirmed this **[`experiments/checks_on_main.md`]**.  The check denoised
one image at the scales 1, \( 2^{10} \) and \( 2^{-10} \), and it divided each
result by its scale.  The three results agreed to a relative difference of at most
\( 2 \times 10^{-7} \).

## Charlie's changes on `prerelease`

Charlie changed the denoiser on `prerelease` on 2026-10-11 and 2026-10-12.  These
changes are in `main` since version 0.2.0, released on 2026-10-19.  Four of them
change what the denoiser computes:

- **2498dc1** uses \( 1/\sigma_y^2 \) as the second derivative of the data term.
  This is the fix of step 2.
- **cf575de** makes the denoiser clamp the step size at the model's `max_alpha`,
  in place of the constant 1.5.
- **20bbdf3**, with f27ed09, makes the line search include the terms of the prior
  that couple neighboring voxels of one subset.  Before, the line search left these
  terms out, so it could understate the curvature of the prior along the update
  direction by up to a factor of 2 **[derived in `experiments/alpha_clamp.md`]**.
- **b250a4d** makes the denoiser apply `positivity_flag`, which is off by default.

Charlie also deprecated MACE4D's `prox_stop_threshold` in 0354d96, because it had
no effect.  He rewrote the docstrings in plain English in 46a511c and 7f8ad1f.

The exact line search costs time per iteration and saves iterations.  The
investigation of the nightly dashboard measured both effects on 2026-10-15:

- Each iteration of the denoiser took 1.2 to 2.7 times as long on a GPU, and 15%
  to 20% longer on a CPU.
- On a bar phantom with noise, the exact step needed about 60% of the iterations
  of the old step for the same accuracy.
- The l2 norm of every VCD reconstruction of the nightly benchmark changed by a
  relative 1.5e-4 to 5.1e-3.  The benchmark runs VCD for 3 iterations.

The record of that investigation is not in this repository.  It is the file
`metrics_regressions/metrics_regressions_2026-10-15.md` in the shared files of the
Claude project.

`prerelease` also has a `CLAUDE.md` with instructions for Claude, which only
Charlie edits.  Its rules apply to any port from `greg_dev`.  For example, each
numerical setting must be defined once, as a parameter or a named constant.

The records of 2026-10-15 measured `prerelease` at 694a87a.  They also describe
`main` at ae82c8f.  Between the two commits, the only change in the denoiser code
removed a method that only raised an error **[checked with git diff]**.

## The changes on `greg_dev`

Six commits of this plan are on `greg_dev` and not on `prerelease`.  The table
lists them in the order of their pull requests.  The last column says what becomes
of each change.

| Change | Commit and pull request | On `main` and `prerelease` at ae82c8f | What becomes of the change |
|---|---|---|---|
| Use \( 1/\sigma_y^2 \) as the second derivative of the data term | 226b33f, #14 | Yes, as Charlie's 2498dc1 | Nothing to port.  Its test of scale equivariance is not on `main`. |
| Compile the denoiser update once for all noise levels | b0b1879, #15 | No | Replaced by the recompilation fix |
| Stop on the gradient statistic | e29110c, #17 | No | Open decision |
| Estimate the noise level from voxel pairs 5 apart | efa0aff, #17 | No | Open decision |
| Rewrite the page about the performance dashboard | b91bbfd, #18 | In part | Not a denoiser change |
| Warn when most subsets compute a step size above 10 | 05c7a5d, #19 | No | Open decision |

### Compile the update once: b0b1879

`torch.compile` compiles a function again for each new value of a Python float
argument.  The denoiser update takes two values that change with the noise level:
`fm_constant`, which is \( 1/\sigma_y^2 \), and `sigma_x`.  Commit b0b1879 passes
both values to the compiled functions as 0-dimensional tensors.  One compiled
update then serves every noise level.  Pull request #15 measured the cost on a CPU.
A call at a new noise level took 0.7 to 1.0 s on one device and about 7 s on two
devices.  A call that reused a noise level took 0.02 s.

The recompilation fix on the mbirtorch branch `claude/project-thread-tj2wb3`
replaces b0b1879.  Its commit 8812e19 passes the same two values as tensors,
through one method, `TomographyModel._loss_constants`.  The denoiser calls this
method in each of its three loops over the subsets of voxels: on one device, on
several devices, and in `denoise_stack`.  `recon` and `prox_map` call it too.

A check on a CPU confirmed the replacement **[`experiments/checks_on_main.md`]**.
The check denoised one image at three noise levels and counted the compiled
versions that the second and third levels added.  On `main`, each new noise level
added one compiled version, in `denoise` and in `denoise_stack`.  On the branch
and on `greg_dev`, the new noise levels added none.  On one H100, the branch reduced
the time of a second call of `denoise` with new data from 10.6 s to 0.95 s.  That
call denoised 512 by 512 by 512 voxels for 10 iterations.  Its record is
`plans/limit_recompilation/experiments/time_new_scans.md`, on the branch
`claude/project-thread-tj2wb3` of this repository.

### Stop on the gradient statistic: e29110c

Commit e29110c makes `denoise`, on one device and on several, and `denoise_stack`
stop on the gradient statistic.  The gradient statistic is \( \sigma_y \) times the
rms gradient of the cost, with each voxel's gradient taken just before the voxel's
update.  The cost is strongly convex, so this statistic approximately bounds the
rms distance to the MAP estimate, in units of \( \sigma_y \).
`findings/step4_stopping_rule.md` derives the bound.

The commit sets these defaults and names:

- The threshold is 0.03, and the cap is 200 iterations.
- The parameter `stop_threshold` replaces `stop_threshold_change_pct`, and the old
  name raises a TypeError.
- The statistic of each iteration is returned under `'gradient_statistic'`.
- The stack denoisers of MACE4D use the same rule.  The MACE denoiser agent still
  runs exactly its inner iterations, and `recon` keeps its own rule.

### Estimate the noise level from voxel pairs 5 apart: efa0aff

Commit efa0aff changes `estimate_image_noise_std`.  The estimate is the median
absolute difference of the voxel pairs that lie 5 apart along an axis, divided by
\( 0.6745 \sqrt{2} \).  A pair with a voxel that is exactly 0 is left out, so that
a masked region does not lower the estimate.  The estimate uses at most about
five million pairs.  The automatic \( \sigma_x \) does not change.

### Rewrite the dashboard page: b91bbfd

The page `docs/source/dev_performance_dashboard.rst` on `main` already points to
the dashboard of mbirtorch_metrics.  Commit b91bbfd rewrites the page in plain
English and adds the denoiser to the list of measured operators.  The commit also
corrects `dev_scripts/build_docs.sh`.  On `main`, that script still prints a path
in the mbirjax repository.

### Warn about a large step size: 05c7a5d

Commit 05c7a5d computes the clamped step size in one function, `_clamped_alpha`.
The function serves `recon`, `prox_map` and the three denoiser updates.  A
RuntimeWarning is issued when more than half of the subsets of an iteration
compute a step size above 10 before the clamp.  Such a step size points to an
update direction that is too short, as the scaling error made it.  The results do
not change: small problems gave bit-identical outputs before and after the commit.

### Greg's merges into `greg_dev`

`greg_dev` also holds three merges of `prerelease` by Greg, from 2026-10-07 to
2026-10-09.  These merges are in no pull request, so no branch or pull request will
keep them after `greg_dev` is deleted.  A tag on 235c82d would keep them.  They
came before Charlie's denoiser changes of 2026-10-11 and 2026-10-12.  One of them,
d64e31e, lowered the default cap of `denoise` from 200 to 50 iterations.
`denoise_stack` and MACE4D kept the cap of 200.

## Open decisions

### The stopping rule

On `main`, `denoise` stops when the percent change of the image falls below 0.2,
or after 15 iterations.  The percent change is
\( 100 \lVert \Delta x \rVert_1 / \lVert x \rVert_1 \), where \( \Delta x \) is
the change of the image in one iteration.  The stack denoisers of MACE4D stop at
0.05, or after 15 iterations.

Charlie suggested the percent change with the mean of the image removed from its
denominator.  This rule addresses an offset of the image, such as the offset of
-1000 of an image in HU.

`experiments/stopping_example.md` compared the three rules on a synthetic volume
and on real calls of MACE4D.  The table gives the iteration at which each rule
stops and, in parentheses, the distance there.  The distance is the rms difference
from the MAP estimate, in units of \( \sigma_y \).  The rules have no cap here.

| Case | percent change < 0.2 | mean removed < 0.2 | gradient statistic < 0.03 |
|---|---|---|---|
| r = 0.2, near the automatic value | 9 (0.017) | 9 (0.017) | 11 (0.011) |
| r = 0.1 | 11 (0.071) | 11 (0.071) | 43 (0.017) |
| r = 0.05 | 12 (0.183) | 12 (0.183) | 258 (0.018) |
| noise 20 HU, r = 0.2 | 4 (0.094) | 4 (0.094) | 12 (0.013) |
| offset +10000, r = 0.2 | 3 (0.135) | 9 (0.017) | 11 (0.011) |
| warm start, r = 0.1 | 1 (0.108) | 1 (0.108) | 46 (0.015) |
| MACE4D, cold calls, r = 0.10 | 13 to 37 (0.053 to 0.128) | not recorded | 67 to 85 (0.017 to 0.019) |
| MACE4D, warm calls, r = 0.10 | 1 to 23 (0.016 to 0.286) | not recorded | 1 to 130 (0.016 to 0.020) |

The table shows three things.  Removing the mean fixes the effect of the offset
and changes nothing else.  The percent change also stops far from the MAP estimate
when \( r \) is small, when the noise level is low, and when a call starts warm.
The gradient rule stops at nearly the same distance in every case, but it needs
more iterations as \( r \) falls.  `stopping_example.md` also shows images of two
cases, in which the two kinds of stop differ visibly.

These are the options:

- **A.** The percent change with the mean removed, in `denoise`, `denoise_stack`
  and MACE4D.  It keeps the form of the rule of `recon`, and it fixes only the
  offset.
- **B.** The gradient rule in `denoise`, `denoise_stack` and MACE4D, as in pull
  request #17.  It stops at nearly the same distance in every case.  It needs a
  larger cap than 15.
- **C.** A in `denoise`, and B in MACE4D.  The denoiser would then have two
  stopping rules.

This plan recommends B.  It is the only rule that stopped near the same distance
from the MAP estimate in every case.  Its threshold approximately bounds that
distance, in units of \( \sigma_y \), for any image.

Two facts constrain a port of B.  First, Greg's rule of 2026-11-28 says that
nothing that works in 0.2.0 may refuse after a change.  Pull request #17 makes
`stop_threshold_change_pct` raise a TypeError, so a port must accept that argument
instead, with a deprecation warning.  The nightly benchmark of mbirtorch_metrics
passes `stop_threshold_change_pct=0.0`, so every denoiser measurement of the
nightly failed on `greg_dev`.  Second, Greg asked for GPU timing and results on
real data before a stopping rule is adopted.  The GPU test of
`experiments/mace4d_stopping.md` ran on `greg_dev` before the exact line search.
So the cost of B on `main` is not yet measured.

### The noise estimate

When `sigma_noise` is not given, `denoise` estimates the noise level from the
image.  On `main`, the estimate takes the standard deviation of each voxel and its
three backward neighbors, over a support.  It returns the mean of these standard
deviations.  The same function, `_get_estimate_of_recon_std`, also gives the
statistic of the automatic \( \sigma_x \).

Charlie suggested the median in place of the mean, so that edges have less effect.
Pull request #17 uses the voxel pairs 5 apart instead.
`experiments/noise_median.md` compared the two on synthetic volumes, with the true
noise level known.  Each result below is the estimate divided by the true level:

- On the phantom with white noise, the median read 1.05 to 1.07, after a scale
  factor of 1/0.7691.  The mean of `main` read 0.84 to 1.23.
- On noise that is correlated between neighbors, the scaled median read 0.84 to
  0.91.
- On the phantom in HU, the scaled median read 0.95 to 1.45, because the offset
  moves the threshold of the support.
- The voxel pairs 5 apart read 1.00 to 1.08 in every case.

A median in `_get_estimate_of_recon_std` would also lower the automatic \( r \).
On the phantom with 20 HU of white noise, the automatic \( r \) fell from 0.67 to
0.18.

These are the options:

- **A.** The median in `_get_estimate_of_recon_std`, with its scale factor.  It
  changes the noise estimate and the automatic \( \sigma_x \) together.
- **B.** The scaled median for the noise estimate only.
- **C.** The voxel pairs 5 apart for the noise estimate only, as in pull request
  #17.

This plan recommends C.  The largest error of C was 8%, and the largest error of
the scaled median was 45%.  A change of the automatic \( \sigma_x \) changes the
default amount of smoothing, so it deserves its own decision.

### The warning about a large step size

Greg chose the warning of pull request #19 on 2026-10-06.  Since then, Charlie's
cf575de made the denoiser clamp the step size at the model's `max_alpha`.
`prerelease` has no warning.  The decision is whether the warning is still wanted.

### The faster solver

Step 5 waits, by Greg's decision of 2026-10-05.  The evidence so far comes from
the starting prompt.  It used one synthetic 2D slice of 500 by 500 pixels in HU,
on a CPU, with mbirtorch 0.0.2 and the scaling fix.  The table gives the
iterations and the time that each solver took to come within 0.01 HU of the MAP
estimate.  VCD ran in float32, as in mbirtorch.  L-BFGS was
`torch.optim.LBFGS` with a history of 10, in float64.

| Prior | \( r \) | VCD iterations | VCD time (s) | L-BFGS iterations | L-BFGS time (s) | Time ratio |
|---|---:|---:|---:|---:|---:|---:|
| \( q = 1.2 \), \( T = 1 \) | 0.20 | 110 | 1.95 | 22 | 0.24 | 8 |
| \( q = 1.2 \), \( T = 1 \) | 0.10 | 420 | 7.52 | 47 | 0.48 | 16 |
| \( q = 1.2 \), \( T = 1 \) | 0.05 | 1930 | 34.05 | 100 | 1.06 | 32 |
| \( q = 2 \) | 0.20 | 70 | 0.94 | 20 | 0.13 | 7 |
| \( q = 2 \) | 0.10 | 280 | 3.66 | 41 | 0.24 | 15 |

The time ratio doubled each time \( r \) halved.  For \( q = 2 \), the condition
number of the Hessian of \( J \) grows as \( 1/r^2 \) **[derived]**.  The
iterations of coordinate descent grow in proportion to the condition number, and
those of L-BFGS grow about as its square root **[inferred]**.  These results came
before the exact line search, which needs fewer VCD iterations.  L-BFGS with a
history of 10 needs about 24 arrays of the size of the image, against about 4 for
VCD **[derived]**.  The step still needs a test on a GPU and in 3D.

### Repeated pixels in a subset

`experiments/alpha_clamp.md` found that `vcd_utils.gen_pixel_partition` can put one
pixel twice in a subset.  This happens when the region has fewer than about 16,000
pixels.  The update then moves that pixel twice.  `main` still does so: for a
region of 64 by 64 pixels with the inscribed-circle mask and 128 subsets, 51 of
2000 seeds gave such a subset **[checked, `experiments/checks_on_main.md`]**.  A
fix changes the seeded partitions of small images, so it needs a decision.

## How a chosen change goes into `prerelease`

Each chosen change goes into `prerelease` as its own pull request.  Charlie
prefers small steps, and CI runs only on pull requests into `prerelease` and
`main`.  Each port should meet five conditions:

1. It starts from `prerelease` and takes its code from the pull request of the
   change into `greg_dev`.
2. It keeps every argument that works in 0.2.0, with a deprecation warning where
   the argument no longer applies.
3. It follows `CLAUDE.md` on `prerelease`.
4. It takes `fm_constant` and `sigma_x` from `_loss_constants` once the
   recompilation fix is merged, so that a new noise level does not compile its
   functions again.
5. It reports its effect on the tests and on the records of this plan.

An earlier port of the stopping rule was made on a local branch,
`scratch/denoiser-stop-port`, for a proposal to Charlie.  The branch was deleted
on 2026-10-17, and its patch file is on Greg's laptop, in
`Research/claude_runs/cleanup_2026-10-17/scratch_denoiser-stop-port.patch`.  The
content of the patch has not been checked against `main`.

## Records

The records of this plan are these files:

- `findings/step4_stopping_rule.md`: step 4, with Greg's decisions of 2026-10-05.
- `experiments/scale_equivariance.md`: step 1.
- `experiments/denoise_convergence.md`: how far `denoise` stops from the MAP
  estimate under several stopping rules.
- `experiments/mace_inner_iterations.md`: the inner iterations of the MACE
  denoiser agent.
- `experiments/noise_estimate.md` and `experiments/noise_separation.md`: the bias
  of the automatic noise estimate, and the distance between the voxels of a pair.
- `experiments/mace4d_stopping.md`: the GPU test of the stopping rule in MACE4D,
  on the Lilly scan.
- `experiments/alpha_clamp.md`: step 6.
- `experiments/stopping_example.md` and `experiments/noise_median.md`: the
  comparison with Charlie's suggestions, on 2026-10-15.
- `experiments/checks_on_main.md`: the checks of 2026-12-26 for this revision.

The scaling problem was found by a test in Greg's pcdrecon repository, in
`plans/image_mace/` on its branch `greg_dev`.  The `results/` folder of that test
holds GE data.  Nothing from that folder goes into mbirtorch or into this
repository.
