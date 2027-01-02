# Large reconstructions in limited memory

Status: ACTIVE
Updated: 2027-01-02
Code: none yet; the memory estimates use mbirtorch prerelease 2cce2e0
Next step: The three investigations of Section 6 run.  Then Greg reviews their findings pages.

## Summary

**We want `recon` to handle scans that do not fit on the GPUs today, with about the same number of operations as
today.**  The slab sweep reconstructs such a scan one horizontal slab at a time.  It works, but thin slabs need more
iterations.  This plan compares it with three other ideas before we commit to one:

1. Keep the large arrays in host memory and copy parts of them to the GPUs.
2. Store the large arrays in 16 bits.
3. Start from a coarse reconstruction, and skip the subset counts that need the most memory.

Each idea gets its own investigation, and each investigation uses the same test scans and the same five measurements.
Then we combine the best ideas.  The result may be two or three methods rather than one, because GPU memory, host memory,
and time trade against each other.

Only one requirement is fixed: **scans that fit today must take the same time and the same memory as today.**  All other
numbers in this plan are targets.

## 1. What limits a large reconstruction today

The example is the scan that ORNL reconstructed with LEAP on four A100 GPUs of 40 GB.  The measured sinogram has 1601
views of 2032 x 2032 pixels.  ORNL padded it to 1601 x 3048 x 3048 and reconstructed 3048 x 3048 x 3048 voxels.

`recon` keeps four large arrays on the GPUs during all iterations: the error sinogram, the weights, the reconstruction,
and the diagonal of the Hessian.  Each step also needs temporary arrays.  The table gives the package's memory estimate
for each of the four GPUs, without its safety margin of 15%.  A 40 GB GPU has about 38 GiB for these arrays.

| GiB per GPU, four GPUs | Padded | Not padded (3048 x 3048 x 2032 voxels) |
| --- | --- | --- |
| The four arrays | 80 | 47 |
| FDK for the starting image | 89 | 51 |
| Scaling of the starting image, and the error sinogram | 108 | 61 |
| Diagonal of the Hessian | 102 | 62 |
| Iterations | 119 | 73 |
| Iterations with 128 subsets only | 114 | 65 |
| `recon_fdk` as a separate call | 61 | 38 |

Four facts follow from the table:

- The four arrays alone do not fit, so at least one of them must become smaller or leave the GPUs.
- The steps before the iterations do not fit either.  A method must also change these steps.
- FDK as a separate call does not fit with the safety margin.  Users also need it without MBIR, so this plan covers it too.
- Skipping the small subset counts lowers the largest step by only 4% to 11%.  On one GPU, the value is 13% to 15%.

`experiments/estimate_phase_memory.md` describes the calculation.

## 2. The steps of `recon` and how this plan covers them

Every step must fit, not only the iterations.  The letters refer to the investigations in Section 6.

| Step | Covered by | Method |
| --- | --- | --- |
| Input checks, choice of subsets, regularization | no change | These steps run in host memory.  Regularization uses only about 20 views. |
| FDK or FBP | A, and C can replace it | One slab at a time, written to host memory |
| Scaling of the starting image | A | The sums are collected over batches of views |
| Error sinogram | A, B | One batch of cylinders at a time, added to the sinogram on the GPUs |
| Diagonal of the Hessian | A, B | One batch of cylinders at a time, written to host memory |
| Iterations | A, B, C | Section 6 |
| Statistics and the stopping rule | A | The sums are collected one part of the arrays at a time |
| Output | A | The array in host memory is the result, so no second copy is needed |

**FDK and FBP.**  A slab of the image needs only some rows of the detector, and the filter acts on each row separately.
FDK by slabs therefore gives the same image as FDK of the whole volume.  Our tests on the ORNL comparison scan confirmed
this: the largest difference was 0.0013% of the largest value.  The slabs took 1.3 to 2.2 times as long as the whole
volume.  The same method serves `recon_fdk` and `recon_fbp` as separate calls.  The tests covered circular scans only,
so helical scans still need a test.

**Scaling.**  `recon` multiplies the FDK image by one factor, which makes its projection fit the sinogram best.  The
factor is a ratio of two sums over the sinogram.  Today, this step holds the sinogram, the weights, the projection, and
a second copy of the image.  With batches, it needs neither the second copy nor the whole sinogram on the GPUs.  `recon`
does not scale a starting image that the user supplies, so investigation C must decide whether to scale a coarse start.

**Hessian.**  The diagonal is one back projection of the weights with squared coefficients.  It needs the same memory
method as the back projection in FDK.  It can also be stored less precisely than the other arrays, as investigation B
explains.

**Time.**  FDK, the scaling, and the Hessian need one projection each.  Together, they equal about 1.5 iterations of
projection work.  In the slab sweep test on one A100, these steps took as long as two iterations.

### Other parts of the package that must keep working

- **`prox_map`.**  It is used for Plug-and-Play and MACE, and it keeps one more array of the size of the reconstruction.
  Investigation A treats this array like the Hessian.  The denoiser between two calls is not part of this plan.
- **Weights.**  Without weights, `recon` keeps one sinogram array less.  Our tests use weights, because that case is
  harder.
- **Other geometries.**  The methods of A and B do not depend on the geometry.  We test them in cone beam first.  For
  parallel beam, `recon_split_sino` already reconstructs any number of parts one after the other.
- **Host memory.**  The package checks GPU memory before a run.  It can print an estimate of host memory but does not
  check it.  A method that stores arrays in host memory needs this check.
- **Hidden host memory.**  In the slab sweep test, torch kept 24 GiB of host memory after it had tuned the kernels.
  Investigation A must count or release this memory.

### Not in this plan

- **Preprocessing.**  The programs that compute the sinogram from the raw scan have their own memory limits.
- **Interrupted runs.**  A run of several hours should be able to continue after a stop.  The plan for the code will
  cover it.

### Padded and unpadded example

ORNL padded the sinogram before both reconstructions, and we do not know the reason.  In mbirtorch, the FDK filter already
extends each row by zeros, so the filter does not need a padded sinogram.  In `recon`, added pixels count as measurements
unless their weights are zero.  The unpadded example is therefore the main target.  It needs 41% less memory for the four
arrays.  The padded example stays as the harder test (Greg, 2027-01-01).

ORNL also did not use the recon mask.  Our examples use it, which is the default of mbirtorch.

## 3. What success means

### Measurements

Each method is measured by five numbers:

| Measurement | Definition |
| --- | --- |
| GPU memory | Largest memory of the arrays on any GPU, which torch calls allocated.  The reserved memory is recorded too. |
| Host memory | Largest memory of the process that is not a cached file |
| Time | From the sinogram to the finished reconstruction, including reading and writing |
| Projection work | Voxels times views in all forward and back projections, divided by the same number for one iteration of `recon` |
| Error | RMS difference from a converged reconstruction inside the object, divided by the RMS of that reconstruction |

Projection work includes FDK, the scaling, and the Hessian.  It counts a coarse reconstruction and the overlap of slabs by
their true size.  Error is recorded after every iteration, so we compare curves and not single values.

**Middle of the fuel nozzle.**  The nozzle is longer than the detector.  After 15 iterations of `recon`, about 99% of the
squared error is in the last 80 of the about 870 slices that count for the error.  The error of the whole object therefore says
little about the rest of the volume.  On this scan, we also report the error in the middle, which is slices 248 to 823.

### Rule for dropping a method

We drop a method only if another method is at least as good in all five measurements.  A difference counts only if it is
larger than the run-to-run variability below.  Each remaining method adds code that we must maintain, so we expect to
keep two or three.

### Run-to-run variability

- **Error.**  `recon` runs with three random seeds on each test scan.  The spread of these runs is the tolerance.  On the
  fuel nozzle scan, three seeds agree within 0.0002 at an error of about 0.03.
- **Time.**  The two methods alternate in one job on one node.  Nodes cannot be compared with each other: one node of
  gautschi took 1.8 to 2.7 times as long as the others for the same work.
- **Memory.**  In repeated nightly runs, the peaks differ by at most 0.4%, so one run is enough.

### Fixed requirement

For a scan that fits today, the peak memory stays within 1%, and the time stays within the spread of alternating runs of
the old and the new code.  The simplest way to meet this requirement is to leave the present code path unchanged for
these scans.  The nightly run checks it afterwards.

### Targets

These targets describe a good result.  A method that misses one target can still be useful if it is much better in
another measurement.

| Measurement | Target |
| --- | --- |
| Error | The error that `recon` reaches in 15 iterations, within the tolerance |
| Projection work | At most 1.25 times the work of `recon` to reach that error |
| Time | At most 1.5 times the GPU-hours of `recon`, on a scan that fits today |
| GPU memory | The unpadded example on four GPUs of 40 GB, for `recon` and for `recon_fdk`; the padded example is the harder test |
| Host memory | Both examples in 500 GiB |
| Use | No new setting that the user must choose, and no divergence on any test scan |

## 4. Computers

Nodes with several GPUs come first.

| Case | GPUs | Host memory of one job | Use |
| --- | --- | --- | --- |
| gilbreth | 4 x A100, 40 GB | 986 GiB, which is all memory of a node | main case |
| gautschi | 4 x H100, 80 GB | 503 GiB, because each GPU comes with 126 GiB | check of the time on newer GPUs |
| One GPU | 1 x A100 or H100 | 126 GiB on gautschi | later, with the combinations |

**Host memory.**  In float32, the four arrays of the padded example need 322 GiB, and those of the unpadded example need
190 GiB.  Both fit in 500 GiB if the temporary copies stay small.  A job on
gilbreth can get the 1 TB that ORNL used.  The target is still 500 GiB, so that the method also works on gautschi.

**Disk.**  With 500 GiB, the disk is needed only to read the sinogram and to write the reconstruction in pieces.  With
126 GiB, the four arrays must be on disk too.  This suits the slab sweep, because a slab is one contiguous block of a
file.  It does not suit `recon`, because each of its subsets consists of cylinders that are scattered over the whole
volume.

**Limits of the accounts.**  On gautschi, the group can run three GPUs at normal priority, so a job with four GPUs needs
the burst queue.  That queue runs one job of the group at a time, for at most 8 hours, and the nightly run needs it at 3 AM.
On gilbreth, the group can run four GPUs at normal priority.  Gilbreth is closed from 8 to 15 January 2027.

## 5. Test scans

| Scan | Sinogram | Purpose |
| --- | --- | --- |
| Simulated, small | 128 x 128 x 128 | Correctness and rounding, without a GPU |
| Fuel nozzle (public, ORNL) | 1050 x 1024 x 1024 | Error and work.  It fits on one GPU, and converged reconstructions exist. |
| Simulated, half size | 801 x 1524 x 1524 | Memory.  One GPU limited to 19 GiB has the same shortage as four GPUs of 40 GB have for the full example. |
| ORNL comparison scan (not public) | 2132 x 1456 x 1840 | Time on four GPUs, for a large scan that fits today |
| Simulated, full size | 1601 x 3048 x 3048 | Final test of the best one or two combinations |

- **Half-size scan.**  It lets most memory tests run on one GPU.  It does not test the exchange of data between GPUs.
- **Full-size scan.**  It exists on gilbreth from the slab sweep test of December 2026 (173 GB with the phantom).
- **Converged reconstructions of the fuel nozzle.**  They are on the depot disk, in
  `/depot/bouman/users/buzzard/large_recon_memory/fuel_nozzle_references`.
- **Public repository.**  Results of the scan that is not public appear only as tables.

## 6. Three investigations

The investigations run in parallel.  Each one changes one thing and leaves the rest of `recon` as it is.  Each one ends
with a findings page of at most two pages that reports the five measurements.

**Common rules.**

- **Code.**  All three use mbirtorch prerelease 2cce2e0.  Prototypes stay outside the package, in a subfolder of
  `experiments/`.  They replace methods of a model or copy the loop of `recon`.
- **Measurements.**  All three use `experiments/measure.py` and `experiments/test_scans.py` without changes.
  A change that one investigation needs is made once, in the shared file, so that the results stay comparable.
- **Order.**  Each investigation starts with its first measurement, on the smallest scan that can answer the question.  It
  reports the result to Greg before it builds more.
- **Cluster jobs.**  The group has four GPUs on gilbreth and three on gautschi at normal priority, and the three
  investigations share them.  A test therefore uses one GPU if that is enough.  Greg approves the jobs of each
  investigation in its own thread.
- **Findings pages.**  They are `findings/arrays_in_host_memory.md`, `findings/storage_in_16_bits.md`, and
  `findings/coarse_start.md`.

### A. Arrays in host memory

**Question.**  How much time does `recon` lose if the reconstruction and the Hessian are in host memory?

**What we know.**  The order of the updates does not change, so the projection work stays equal to that of `recon`.  The
sinogram arrays stay on the GPUs, where the padded example then needs 28 GiB per GPU plus the temporary arrays.  A design
exists as Tier 2 of `plans/device_memory_tiers/plan.md`, but nobody has built or measured it.  Each iteration of the padded
example moves about 620 GB.  The slab sweep copied 9.4 GB/s to one A100, which gives about one minute per iteration.

**First measurement.**  Collecting scattered cylinders in host memory has never been timed.  All GPUs share this work, so
it could limit the speed on four GPUs.

**Also in this investigation:**
- FDK, FBP, the scaling, and the Hessian in batches, as Section 2 describes;
- reading the sinogram and writing the reconstruction in pieces;
- storing only the cylinders inside the region of reconstruction, which makes the reconstruction and the Hessian 21%
  smaller without any loss.

**Not planned.**  The sinogram arrays could be in host memory too.  Every subset uses all of the sinogram, so each iteration
would copy it several hundred times at 128 subsets.  We estimate about 40 minutes per iteration for the padded example on
one GPU.

### B. Storage in 16 bits

**Question.**  Which arrays can be stored in 16 bits without changing the result beyond the tolerance?

**What we know.**  Storage in 16 bits halves the memory and the copying time of an array.  The arrays differ in how
sensitive they are:

- **Hessian.**  It does not change during the iterations, so rounding errors cannot accumulate.  It sets only the
  direction of each update, and the step size comes from the projection.  Errors in the Hessian can therefore change the
  speed of convergence but not the final image.
- **Weights.**  They do not change either.  Errors in the weights change the cost function slightly.
- **Error sinogram.**  It is already a small residual.  Its rounding errors can accumulate, and a new forward projection
  removes them.
- **Reconstruction.**  Late updates are small compared with the values.  Rounding can therefore remove them.

**First measurement.**  Round one array at a time to 16 bits, but keep the storage in float32.  This needs a few changed
lines and no new storage code, and it runs on the small scans.

**Formats to compare:** float16; 16-bit integers with one scale for each block; and float16 after a few low-frequency
Fourier modes of each view or cylinder have been moved to float32.  Float16 loses precision below about 0.00006, so each
array also needs a scale factor.

**Hessian on a coarser grid.**  The Hessian varies slowly from voxel to voxel if the weights are smooth.  It could then be
computed and stored at half resolution, which needs one eighth of the memory, and interpolated for each update.

### C. Coarse start and choice of subsets

**Question.**  Does a coarse reconstruction as the starting image reduce the work, and can it replace the small subset
counts?

**What we know.**  The default schedule uses 4, 16, and 64 subsets before 128.  The cost of skipping the first three depends
on the scan:

| Error with 128 subsets only, divided by the error with the default schedule | After 5 iterations | After 15 iterations |
| --- | --- | --- |
| Parallel beam, 165 to 1313 views | 1.3 to 2.9 | 1.3 to 3.8 |
| Cone beam, fuel nozzle, 1050 views | 1.45 | 1.02 |
| Cone beam, phantom without metal, 225 and 450 views | 0.95 and 0.96 | 0.95 and 0.93 |

For these cone-beam scans, the penalty is gone after 15 iterations.  For the fuel nozzle, this ratio mostly describes the
slices near one end.  However, the first iteration with 128 subsets can raise
the error above that of the starting image.  Multi-resolution notes from July 2026 exist in
`archive/torch_port/closed/multires_direction.md`, but nobody has run the test that they propose.

**First measurement.**  Compare four starts on the fuel nozzle scan: FDK or a coarse reconstruction, each with the default
schedule and with 128 subsets only.

**Also in this investigation:**
- A coarse start replaces FDK at full resolution.  The error sinogram and the Hessian are still needed at full resolution.
- The coarse reconstruction needs its own regularization, so that its image matches the fine one.
- The slab sweep runs with both starts, because a coarse start may remove the extra iterations of thin slabs.
- One parallel-beam scan is repeated, because the cost of skipping subset counts is larger there.

### Methods for comparison

- **`recon` of today** is the reference for work, time, and error.
- **The slab sweep** (mbirtorch branch `claude/stream-to-disk`) is exact.  In small tests, slabs thinner than about the rise
  of a ray through the object needed 2.5 to 5 times as many iterations.
- **`recon_split_sino`** is already in the package and needs about half the memory.  It is approximate, and it does not fit
  the example.

## 7. Combinations

The sizes of the four arrays show which combinations can fit.  Four GPUs of 40 GB have 152 GiB together.  The iterations
also need at least one more sinogram in float32, which is 55 GiB for the padded example and 25 GiB for the unpadded one.

| GiB on all GPUs together | Padded | Not padded |
| --- | --- | --- |
| Today | 322 | 190 |
| All four arrays in 16 bits | 161 | 95 |
| Reconstruction and Hessian in host memory | 111 | 49 |
| The same, with sinogram arrays in 16 bits | 55 | 25 |

These are sizes of arrays and not measured peaks.  They suggest that the padded example needs investigations A and B
together.

After the three investigations, we write a short model of time and memory for each combination.  We then run the best one or
two on the full-size scan.  One GPU with 126 GiB of host memory and a disk is a separate case here, and the slab sweep with
a coarse start is its first candidate.

**Choice in the package.**  `recon` already estimates its GPU memory before it starts.  We would add estimates of the
host memory and of the time, and `recon` would choose the fastest method that fits.  Increments 4 to 6 of
`plans/device_memory_tiers/plan.md` describe this choice.  We propose that they wait for the result of this plan.

## 8. Order of work

1. Write one measurement script for the five measurements, and run `recon` with three seeds on the test scans.  This step is
   done, and `experiments/run_baseline.md` has the results.
2. Run investigations A, B, and C in parallel.  Greg reviews each findings page.
3. Write the model of time and memory, and choose the combinations.
4. Run the best one or two combinations on the full-size scan.
5. Decide which methods go into the package, and write the plan for the code.

## 9. Risks

- **Few scans.**  The three investigations measure the error mainly on one scan.  A result that matters for the decision
  is repeated on the ORNL comparison scan.
- **Converged reconstructions.**  The error measures the distance to a reconstruction of 360 iterations.  On the fuel
  nozzle, the slices near one end still change after 15 iterations, and most of the error is there.
- **One cone angle.**  The simulated scans use one cone angle.  The memory of FDK by slabs and of the slab sweep grows
  with the cone angle, so the final test should include a second angle.
- **Interactions.**  The investigations change one thing at a time.  Two changes can behave differently together, and
  only the combinations in step 4 test that.