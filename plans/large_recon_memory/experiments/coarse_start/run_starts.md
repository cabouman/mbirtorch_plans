# Starting images and subset counts

These scripts do investigation C of `plan.md`.  They compare starting images for `recon`, and schedules with and without the
small subset counts.

- `coarse_recon.py` makes a starting image from reconstructions on coarser grids.
- `run_starts.py` runs `recon` with each starting image and schedule, and it records the measurements of `../measure.py`.
- `run_sweep.py` runs the slab sweep with each starting image.
- `estimate_subset_memory.py` prints the package's memory estimate of the iterations for each subset count.
- `match_regularization.py` looks for the value of sigma_x that a coarse reconstruction needs.
- `parallel_scan.py` reads the parallel-beam scan and its references.
- `summarize.py` prints tables from the result files.
- `run_on_cluster.sh` runs the steps of one job, `first` or `follow_up`, for the fuel nozzle scan on one GPU.

```
python ../run_baseline.py small --make-reference 150 --folder out      # once: the converged reference
python run_starts.py small --folder out --variants fdk fdk_128 coarse2 coarse2_128
python match_regularization.py small --folder out
```

## Memory of each subset count

The estimate is in GiB per GPU, without the safety margin of 15%, for the two examples in Section 1 of `plan.md`.

| Subsets | Padded, 4 GPUs | Not padded, 4 GPUs | Padded, 1 GPU | Not padded, 1 GPU |
| --- | --- | --- | --- | --- |
| 4 | 119.2 | 73.4 | 468.4 | 288.3 |
| 8 | 116.6 | 66.8 | 400.6 | 239.9 |
| 16 | 115.3 | 66.0 | 390.2 | 224.0 |
| 32 | 114.6 | 65.5 | 385.1 | 220.6 |
| 64 | 114.3 | 65.3 | 382.9 | 219.5 |
| 128 | 114.1 | 65.2 | 382.4 | 219.4 |

Most of the saving comes from the first iteration only, which uses 4 subsets.  For the unpadded example on four GPUs, a
schedule that starts with 16 subsets saves 7.4 GiB, and a schedule with 128 subsets only saves 8.2 GiB.  The variant
`fdk_from_16` therefore tests a schedule that leaves out only the first iteration with 4 subsets.

## How the coarse start works

A coarse grid has detector pixels and voxels that are 2 or 4 times as large.  It uses all views.  One iteration with a factor
of 2 needs 1/8 of the work of an iteration on the full grid, and a factor of 4 needs 1/64.

- **Data.**  Each coarse sinogram value is the weighted mean of a block of detector pixels.  The coarse weight is the mean
  weight of the block.
- **Regularization.**  The coarse grid uses sigma_y and sigma_x of the full grid.  An edge then has the same share of the cost
  function on both grids, because the number of sinogram values and the number of voxel pairs across an edge both drop to 1/4.
  A smooth gradient has a larger share on the coarse grid.  `match_regularization.py` tests whether sigma_x should change.
- **Interpolation.**  The coarse image is interpolated linearly to the full grid.

## Variants

Every variant runs 15 iterations on the full grid.  The coarse grids use the same schedule of subset counts as the full grid.
The variants of the follow-up are in the section on job 2.

| Name | Start | Subsets |
| --- | --- | --- |
| `fdk` | FDK, which is today's `recon` | 4, 16, 64, then 128 |
| `fdk_from_16` | FDK | 16, 64, then 128 |
| `fdk_128` | FDK | 128 only |
| `coarse2` | coarse, factor 2, 15 iterations | 4, 16, 64, then 128 |
| `coarse2_128` | coarse, factor 2, 15 iterations | 128 only |
| `coarse2_128_scaled` | as above, multiplied by the factor that fits the sinogram best | 128 only |
| `coarse2_128_nearest` | as above without the factor, and without linear interpolation | 128 only |
| `coarse4_128` | coarse, factor 4, 15 iterations | 128 only |
| `coarse42_128` | factor 4 with 15 iterations, then factor 2 with 5 iterations | 128 only |
| `coarse2_detail_128` | FDK plus a smooth correction from the coarse reconstruction, factor 2 | 128 only |
| `coarse42_detail_128` | FDK plus a smooth correction, factors 4 and 2 | 128 only |

The last two variants keep the fine detail of FDK, which a coarse reconstruction cannot contain.  They still need FDK on the
full grid.

**Smooth part of the error.**  The scripts also average the difference from the reference over blocks of 8 x 8 x 8 voxels.  The
RMS of these averages is the smooth part of the error.  It shows whether a start corrects slow changes over the volume or
fine detail.

## Checks on a CPU (2027-01-01, mbirtorch prerelease 2cce2e0)

- A volume that is constant on each coarse voxel has nearly the same projections on both grids.  The RMS difference was 0.7%
  for a factor of 2 and 1.3% for a factor of 4, with and without detector offsets.  For detector sizes that the factor does
  not divide, it was 0.8% and 1.6%.
- The total error equals the error of `measure.relative_error`.
- The recorded work of a coarse start includes every coarse grid.  On a scan of 48 x 48 x 48, a factor of 2 needed 2.4 units
  instead of 1/8 of 17, because voxels that fill up the subsets to equal size count more on a small grid.

## Results

### Read this first: most of the error of the fuel nozzle is at one end

About 99% of the squared error after 15 iterations is in the last 80 slices of the mask, which are about 10% of its slices.
Job 3 measured this for `fdk` and for `coarse42_200_128`.

| Slices | Error of `fdk` after 15 iterations | Error of `coarse42_200_128` |
| --- | --- | --- |
| 136 to 247, the start of the mask | 0.0005 to 0.013 | 0.0004 to 0.007 |
| 248 to 823, the middle | at most 0.0006 | at most 0.0005 |
| 824 to 935 | 0.0005 to 0.014 | 0.0005 to 0.016 |
| 936 to 1015, the end of the mask | 0.026 to 0.20 | 0.026 to 0.19 |

The object is longer than the detector.  Rays near the end also cross parts of the object that few other rays measure, which
probably makes the end converge slowly.  This cause was not tested.

The errors of whole runs below therefore compare the variants mostly at this end.  They do not show which start is best in the
middle, where the image is almost converged after 15 iterations.  The job `by_slice` repeats the main runs and records the error
of each group of 8 slices after each iteration.  Until then, the conclusions about the starts are open.

### Fuel nozzle on one A100 of 40 GB (gilbreth, job 13879023, 2027-01-01, torch 2.14.1, scripts at 2ad116d)

The unit of work is one forward plus one back projection of the full model.  The first five rows are means over seeds 1 and 2
for the time, and over seeds 0 to 2 for the rest.  The other rows have seed 0 only.

| Variant | Work before the iterations | Work to an error of 0.03 | Error of the start | 2 iterations | 6 | 15 | Smooth part, 15 | Seconds | GPU memory, allocated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fdk` | 1.5 | 5.2 | 0.082 | 0.0609 | 0.0221 | 0.0281 | 0.0256 | 297 | 23.8 GiB |
| `fdk_from_16` | 1.5 | 4.6 | 0.082 | 0.0450 | 0.0228 | 0.0285 | 0.0259 | 298 | 22.3 GiB |
| `fdk_128` | 1.5 | 7.2 | 0.082 | 0.0786 | 0.0285 | 0.0288 | 0.0261 | 308 | 22.3 GiB |
| `coarse2` | 3.1 | 6.4 | 0.033 | 0.0321 | 0.0286 | 0.0283 | 0.0257 | 357 | 23.8 GiB |
| `coarse2_128` | 3.1 | 4.1 | 0.033 | 0.0291 | 0.0284 | 0.0278 | 0.0252 | 386 | 22.3 GiB |
| `coarse2_128_scaled` | 3.1 | 4.1 | 0.033 | 0.0291 | 0.0284 | 0.0278 | 0.0252 | 428 | 22.5 GiB |
| `coarse2_detail_128` | 3.6 | 5.0 | 0.040 | 0.0291 | 0.0284 | 0.0278 | 0.0252 | 386 | 22.3 GiB |
| `coarse42_128` | 2.0 | 2.5 | 0.032 | 0.0273 | 0.0268 | 0.0267 | 0.0240 | 385 | 22.3 GiB |
| `coarse42_detail_128` | 2.5 | 3.4 | 0.038 | 0.0272 | 0.0268 | 0.0267 | 0.0241 | 370 | 22.3 GiB |
| `coarse4_128` | 1.3 | 3.0 | 0.048 | 0.0286 | 0.0262 | 0.0272 | 0.0244 | 336 | 22.3 GiB |

**Subset counts.**  The schedule that starts with 16 subsets reached an error of 0.03 with 0.6 units less work than today's
schedule, and it used 1.5 GiB less GPU memory.  Its image after 15 iterations differs from today's image by 0.0011, and two
seeds of today's recon differ by 0.0007.  With 128 subsets only, the first iteration raised the error from 0.082 to 0.118, and
the run needed 2.0 units more than today's schedule.  The two schedules without 4 subsets used the same memory, because the
step that scales the start needs 22.3 GiB.  Leaving out the iteration with 16 subsets therefore saves nothing here.

**Coarse start.**  The coarse starts with 128 subsets reached an error of 0.03 with less work than `fdk`.  The best one,
`coarse42_128`, needed 2.5 units instead of 5.2.  Its whole run took 88 seconds longer, because the small grids take much
more time for each unit of work.  This code has not been tuned for speed.

**Slow change at the end of the object.**  After 15 iterations, every variant still differs from the reference by 0.026 to 0.029, and most
of this difference is smooth.  The FDK starts pass closer to the reference around iteration 6, and then they move away from it.
Job 3 showed later that this slow change is at one end of the object.  A low error at one iteration is therefore not a sign of
convergence on this scan.

**Scaling and detail.**  Scaling the coarse start changed the error by less than 0.0001.  The detail of FDK helped on the small
simulated scan, but it did not help here.

**Regularization.**  The table gives the error of the coarse image, compared with the block means of the reference.  The sigma_x
factor applies to each doubling of the voxel size, so a factor of 0.5 means 0.25 times sigma_x on the grid with a factor of 4.

| Grid factor | sigma_x factor | Lowest error, iteration | Error after 15 iterations | Smooth part, 15 |
| --- | --- | --- | --- | --- |
| 2 | 0.125 | 0.0289, 15 | 0.0289 | 0.0179 |
| 2 | 0.25 | 0.0236, 8 | 0.0248 | 0.0167 |
| 2 | 0.5 | 0.0214, 5 | 0.0254 | 0.0184 |
| 2 | 1.0 | 0.0227, 5 | 0.0280 | 0.0201 |
| 2 | 1.41 | 0.0249, 5 | 0.0294 | 0.0204 |
| 4 | 0.125 | 0.0680, 5 | 0.0690 | 0.0542 |
| 4 | 0.25 | 0.0333, 15 | 0.0333 | 0.0167 |
| 4 | 0.5 | 0.0221, 6 | 0.0233 | 0.0140 |
| 4 | 1.0 | 0.0281, 6 | 0.0304 | 0.0168 |
| 4 | 1.41 | 0.0320, 6 | 0.0358 | 0.0175 |

A sigma_x factor of 0.5 is a good choice for both grids.  The coarse starts in the first table used 1.0, so they can improve.

**Memory warning.**  During `coarse42_detail_128`, one request for 4.2 GiB failed once.  The run continued and finished, but its
time may be affected.

### Finish the slow change on the coarse grid (job 2)

The smooth part of the image changes slowly, and a coarse grid can represent it.  One iteration with a factor of 4 needs 1/64 of
the work of a full iteration.  Job 2 therefore tests whether 100 or more iterations on the coarse grids reach the smooth part
of the converged image.  If they do, a few iterations on the full grid would give a lower error than today's `recon` after 15
iterations, with less work.

| Step or variant | What it runs |
| --- | --- |
| `match_regularization.py` | The coarse grid alone: factor 4 with 200 iterations, and factor 2 with 60 iterations, with several values of sigma_x |
| `coarse42_sigma_128` | `coarse42_128` with a sigma_x factor of 0.5 |
| `coarse42_few_128` | as above, with 8, 16, 32, and 64 subsets in turn on the coarse grids |
| `coarse42_100_128` | as above, with 100 iterations for the factor of 4 |
| `coarse42_200_128` | as above, with 200 iterations for the factor of 4 |
| `coarse42_200_20_128` | as above, with 20 instead of 5 iterations for the factor of 2 |
| `fdk_from_16_long` | `fdk_from_16` with 60 iterations, which shows how long the full grid needs for the slow change |

The smaller subset counts are a test of speed.  On a small grid, an iteration with 128 subsets takes much more time than its
work suggests.  GPU memory does not limit the subset count on a coarse grid.

#### Results (gilbreth, one A100 of 40 GB, job 13884764, 2027-01-01, seed 0, scripts at 742ab9b)

| Variant | Work before the iterations | Work to an error of 0.03 | to 0.025 | 3 iterations | 6 | 15 | 30 | 60 | Seconds, whole run | Seconds, coarse start |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fdk` | 1.5 | 5.2 | 6.0 | 0.0393 | 0.0221 | 0.0281 | - | - | 305 | - |
| `fdk_from_16_long` | 1.5 | 4.6 | 5.5 | 0.0303 | 0.0228 | 0.0285 | 0.0302 | 0.0258 | 1157 | - |
| `coarse42_sigma_128` | 2.0 | 2.5 | not reached | 0.0257 | 0.0267 | 0.0285 | - | - | 375 | 75 |
| `coarse42_few_128` | 2.0 | 2.7 | 3.9 | 0.0247 | 0.0263 | 0.0292 | - | - | 334 | 33 |
| `coarse42_100_128` | 3.3 | 4.0 | 5.0 | 0.0234 | 0.0241 | 0.0260 | - | - | 383 | 83 |
| `coarse42_200_128` | 4.9 | 5.5 | 6.2 | 0.0222 | 0.0227 | 0.0245 | - | - | 446 | 146 |
| `coarse42_200_20_128` | 6.8 | 6.8 | 7.7 | 0.0229 | 0.0234 | 0.0245 | - | - | 482 | 182 |

**The full grid needs more than 60 iterations.**  The error of `fdk_from_16_long` rose from 0.0228 after 6 iterations to 0.0302
after 30, and it was 0.0258 after 60.  The reference comes from runs of 360 iterations.

**A long run on the coarse grid lowers the later error, but not the lowest one.**  After 15 full iterations, `coarse42_200_128`
had an error of 0.0245 instead of 0.0281.  It needed 3.4 units more work and 46% more time than `fdk`.  At equal work, the
starts are about equal: `coarse42_200_128` had 0.0222 after 7.9 units, and `fdk` had 0.0221 after 7.5 units.

**The coarse image itself does not reach the reference.**  With a factor of 4, its error was 0.0220 after 10 iterations and
0.0230 after 200, compared with the block means of the reference.  The smooth part was 0.013 in both cases.  More iterations on
the coarse grid therefore do not help much.  The two grids have slightly different solutions.

**Few subsets suit a coarse grid.**  One iteration with 8 to 64 subsets took 0.63 s on the grid with a factor of 4, and one with
128 subsets took 2.1 s.  The errors after 200 iterations were 0.0230 and 0.0228.

**Values of sigma_x.**  A sigma_x factor of 0.5 stayed the best choice after many iterations.  With a factor of 4, the errors
after 200 iterations were 0.0230, 0.0240, and 0.0284 for the sigma_x factors 0.5, 0.71, and 1.0.

### Slab sweep with both starts (job 3, gilbreth 13887619, one A100 of 40 GB, 2027-01-01, seed 0, scripts at 58bcf7c)

The sweep ran 30 iterations with 24 and with 6 slabs, with the schedule that starts with 16 subsets.  A ray rises by about 130
slices in this scan, so the slabs are 0.37 and 1.5 times as thick as the rise.  The ratio of 0.37 is that of the 3048 example
on one A100.

| Slabs | Start | Work before the iterations | Work to an error of 0.03 | 3 iterations | 6 | 10 | 15 | 30 | GPU memory | Seconds per iteration |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| none (`recon`) | FDK, `fdk_from_16_long` | 1.5 | 4.6 | 0.0303 | 0.0228 | 0.0255 | 0.0285 | 0.0302 | 22.3 GiB | 19 |
| 6 | FDK | 1.5 | 4.4 | 0.0287 | 0.0230 | 0.0257 | 0.0280 | 0.0293 | 5.7 GiB | 55 |
| 24 | FDK | 1.5 | 4.6 | 0.0306 | 0.0235 | 0.0229 | 0.0230 | 0.0249 | 3.2 GiB | 137 |
| 6 | coarse, as in `coarse42_200_128` | 4.9 | 6.5 | 0.0232 | 0.0220 | 0.0230 | 0.0238 | 0.0237 | 5.8 GiB | 63 |
| 24 | coarse, as in `coarse42_200_128` | 4.9 | 6.4 | 0.0226 | 0.0205 | 0.0204 | 0.0205 | 0.0216 | 5.4 GiB | 107 |

**Thin slabs.**  With the FDK start, the sweep with 24 slabs needed the same work as `recon` to reach an error of 0.03.  Thin
slabs thus did not cost extra iterations down to this error.

**Coarse start.**  The coarse start lowered the error at every later iteration, but it needed more work to reach 0.03.  Both
statements hold for the whole mask, whose error is mostly at one end.

**Time.**  An iteration of the sweep took 3 to 7 times as long as one of `recon`.  The sweep does 128 subset updates for each
slab, and each update also handles the detector rows that the rays of the slab cross.  The prototype keeps the arrays in host
memory and copies them without overlap.  The times varied by up to 1.7 times within a run, and the cause is unknown.

### Do the results hold in parallel beam? (job 4)

The job `parallel` runs 30 iterations on a measured parallel-beam scan, with 1313 and with 657 views.  Its
converged references come from runs of November 2026.  In those runs, 128 subsets only gave 3.8 times the error of today's
schedule after 15 iterations with 1313 views.

- The sinogram has 540 rows and 1280 channels, and the volume is 1664 x 1664 x 540.
- The object is wider than the detector.  The error counts only the voxels of the object up to 600 voxels from the axis.
- The references come from mbirtorch 0.2.0.  The variant `fdk` shows whether the present code gives the same errors as the
  runs of November.  In parallel beam, `fdk` means filtered back projection.
- The variants are `fdk`, `fdk_from_16`, `fdk_128`, `coarse42_200_128`, `coarse42_200_from_16`, and `coarse42_few_128`.  The
  last one runs only with 1313 views.

**Check on a CPU.**  A volume that is constant on each coarse voxel has nearly the same parallel projections on both grids.  The
RMS difference was 0.1% for a factor of 2 and 0.3% for a factor of 4.

### Simulated scan of 128 x 128 x 128 on a CPU (2027-01-01, one seed)

This scan is small, so these results are only a first indication.  The fuel nozzle scan has to confirm them.  The unit of work is
one forward plus one back projection of the full model.  A run of today's `recon` needs 16.5 units.

| Variant | Work before the iterations | Work to an error of 0.03 | to 0.01 | to 0.0035 | Error after 15 iterations |
| --- | --- | --- | --- | --- | --- |
| `fdk` | 1.5 | 7.9 | 11.9 | 15.9 | 0.0030 |
| `fdk_from_16` | 1.5 | 7.2 | 11.3 | 15.3 | 0.0026 |
| `fdk_128` | 1.5 | 7.1 | 11.4 | 15.5 | 0.0027 |
| `coarse42_detail_128` | 2.5 | 8.0 | 12.1 | 16.2 | 0.0024 |
| `coarse2_detail_128` | 3.6 | 9.0 | 13.2 | 17.2 | 0.0024 |
| `coarse42_128` | 2.0 | 8.9 | 12.9 | 16.9 | 0.0034 |
| `coarse2_128_scaled` | 3.1 | 9.8 | 13.9 | 17.9 | 0.0033 |
| `coarse2_128` | 3.1 | 9.9 | 13.9 | 17.9 | 0.0033 |
| `coarse2` | 3.1 | 10.1 | 14.2 | not reached | 0.0036 |
| `coarse2_128_nearest` | 3.1 | 10.2 | 14.3 | not reached | 0.0035 |
| `coarse4_128` | 1.3 | 11.1 | 15.4 | not reached | 0.0079 |

**Subset counts.**  Leaving out the small subset counts did not slow down the convergence on this scan.  `fdk_from_16` and
`fdk_128` reached each error with 0.4 to 0.8 units less work than today's `recon`.

**Coarse start.**  No coarse start repaid its work.  Each one reached each error with more work than `fdk`.  The coarse starts
without the detail of FDK have two to three times the error of FDK before the first iteration.

**Best possible coarse start.**  A separate test replaced the coarse reconstruction by the block means of the converged
reference.  This start had errors of 0.1574, 0.0998, 0.0714, 0.0527, and 0.0394 after 0 to 4 iterations with 128 subsets.
`fdk_128` had 0.1731, 0.1115, 0.0810, 0.0605, and 0.0460.  A perfect coarse image with a factor of 2 is thus worth about
0.6 iterations on this scan.  The rest of the error is fine detail, which no coarse grid contains.

**Regularization.**  The table gives the error of the coarse image, compared with the block means of the reference.

| Factor | sigma_x factor | Start (FDK) | 2 iterations | 5 iterations | 15 iterations |
| --- | --- | --- | --- | --- | --- |
| 2 | 0.25 | 0.174 | 0.123 | 0.110 | 0.108 |
| 2 | 1.0 | 0.174 | 0.134 | 0.143 | 0.158 |
| 2 | 1.12 | 0.174 | 0.134 | 0.146 | 0.162 |
| 2 | 1.41 | 0.174 | 0.136 | 0.150 | 0.170 |
| 4 | 1.0 | 0.151 | 0.215 | 0.243 | 0.269 |
| 4 | 1.41 | 0.151 | 0.218 | 0.248 | 0.279 |

With the sigma_x of the full grid, the error rises after 2 iterations for a factor of 2, and from the start for a factor of 4.
A value of 0.25 times sigma_x removes the rise for a factor of 2.  The argument above for an unchanged sigma_x is thus not
sufficient, and the cluster job tests values down to 0.125.  The coarse starts in the first table used the unchanged sigma_x.
Their coarse images can therefore improve, but the test with the perfect coarse image limits the gain.  One run of
`coarse2_detail_128` with 0.25 times sigma_x and 4 coarse iterations had an error of 0.0437 after 4 iterations.

### Slab sweep on the same scan

The sweep used 16 slabs of 8 slices, which is 0.6 times the rise of a ray, and the schedule that starts with 16 subsets.  In
earlier tests, slabs of this thickness needed more iterations than `recon`.  A sweep with one slab first served as a check.  With
the FDK start, its errors were those of `recon` to 9 decimals.  With the coarse start, they differed by at most 0.0003, because
the sweep also scales a supplied start.

| Method | Start | Error after 5 iterations | 10 | 15 | 20 | 30 | Smooth part after 15 iterations |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `recon` | FDK | 0.0358 | 0.0094 | 0.0026 | - | - | 0.0004 |
| Sweep | FDK | 0.0345 | 0.0092 | 0.0036 | 0.0028 | 0.0024 | 0.0015 |
| Sweep | FDK plus coarse correction, factor 2 | 0.0346 | 0.0088 | 0.0026 | 0.0012 | 0.0008 | 0.0006 |

For the first 10 iterations, the sweep converged as fast as `recon` with both starts.  After that, the sweep that started from FDK
slowed down, because the smooth part of its error fell slowly.  The coarse start removed most of this smooth part, and the
sweep then reached the error of `recon` after 15 iterations.  These results indicate that a coarse start can help the slab
sweep with thin slabs, although it does not help `recon`.  The gain appears only below an error of about 0.5% on this scan.
