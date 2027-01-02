# Storage of the large arrays in 16 bits

Date: 2027-01-02.  Status: measured, awaiting Greg's review.  This page is the result of investigation B of
`plans/large_recon_memory/plan.md`.  All runs used mbirtorch prerelease 2cce2e0.  The records are `rounding.md` and
`recon_16_bits.md` in `experiments/storage_16_bits/`.

## Outcome

**`recon` can store all its large arrays in 16 bits without a change of the error.**  On the fuel nozzle scan, a prototype
needs 15.5 GiB on one GPU, and today's `recon` needs 23.8 GiB.  An iteration takes 3% longer.  The projection work and the
host memory stay the same.

**The format matters.**  The arrays must hold 16-bit integers, and every 32 neighboring values share one scale.  The
error sinogram must not be stored in float16, because the error then rises from 0.0281 to 0.0302.

**The unpadded example should fit on four GPUs of 40 GB if the Hessian is also stored at half resolution.**  This needs 29 GiB per
GPU.  With 16-bit storage alone, it needs 37 GiB, and the package's safety margin allows only 33 GiB.  These values are estimates,
because the prototype runs on one GPU only.  The padded example needs more than these two changes.

## Measurements

The prototype stores the arrays in 16 bits and computes in float32.  It converts the sinograms for one block of views at a time
and the volumes for one chunk of voxel cylinders at a time.  The table gives 15 iterations on the fuel nozzle scan on one A100 of
40 GB.

| Measurement | Today's `recon` | All arrays in 16 bits | Also 8-bit weights and Hessian at half resolution |
| --- | --- | --- | --- |
| GPU memory (allocated) | 23.8 GiB | 15.5 GiB | 13.4 GiB |
| Host memory | 22 GiB | 22 GiB | 22 GiB |
| Time | 300 s | 305 s | 320 s |
| Time of an iteration with 128 subsets | 18.9 s | 19.5 s | 20.4 s |
| Projection work | 16.50 | 16.50 | 16.16 |
| Error | 0.02814 | 0.02814 | 0.02816 |
| Difference from today's image, same seed | | 0.0003 | 0.0010 |

Two seeds of today's `recon` differ by 0.0007.  In the run of today's `recon`, one iteration took 6 s longer than the others, so the
difference in total time is about 11 s.

**The error in the table says little about the middle of the nozzle.**  Investigation C found that about 99% of the squared error is in
slices 936 to 1015, where the nozzle extends past the detector.  In slices 248 to 823, the error is at most 0.0006.  For the middle,
the difference from today's image is therefore the better measure.  We have this difference only for the whole image so far.  The run
with 40 iterations will give it for slices 248 to 823.

The half-size scan does not fit on this GPU today, because it needs 53.6 GiB.  With 16-bit storage, it runs with 31.6 GiB and 46 s
per iteration.  With the smaller weights and Hessian, it needs 23.9 GiB, and the time is the same.

## Which arrays can be stored in fewer bits

The table gives the RMS difference from today's image on the fuel nozzle after 15 iterations.  Only one array changes in each row.

| Array | Format | Difference | Conclusion |
| --- | --- | --- | --- |
| All five | 16-bit integers | 0.0003 | below the difference between seeds |
| Error sinogram | float16 | 0.0110 | not usable |
| Error sinogram | float16, low frequencies in float32 | 0.0046 | not usable |
| Reconstruction | float16 | 0.0003 | usable, but integers were 4 to 8 times better on small scans |
| Reconstruction | float16, low frequencies in float32 | 0.0001 | usable |
| Weights | 8-bit logarithm | 0.0010 | slightly above the difference between seeds |
| Hessian | every second voxel, interpolated | below 0.0001 | usable |
| Hessian | every fourth voxel, interpolated | 0.0030 | not usable |

- **The fifth array** is the projection of the update of one subset.  It is as large as the error sinogram.
- **Low frequencies in float32.**  This idea makes float16 better for both arrays.  Integers with a shared scale are simpler, and they
  are accurate enough without it.  The test used eight cosine modes along each axis.
- **Hessian at half resolution.**  A small scan with metal and 64 views needed 0.7 more iterations.  The fuel nozzle has 1050 views, and
  there the cost was not measurable.  Above the slices that the detector measures, the image differs at the rotation axis, where
  today's image has a strong artifact.

**Patterns in the images.**  We compared three central slices of the fuel nozzle with today's image.  With all arrays in 16 bits, the
difference consists of faint bands along the walls with small steps.  The largest step is about 0.03% of the value of the wall.  The
steps probably come from the blocks of 32 detector rows in the error sinogram, but we did not test this.  They do not follow the
blocks of the volume.

## Estimate for the two large examples

The table gives GiB for each of four GPUs in the iteration that needs the most memory.  This is the iteration with the fewest subsets.
Today's schedule starts with 4 subsets, and investigation C also tests a start with 16.  The values have no safety margin.  A 40 GB GPU
has about 38 GiB, or 33 GiB with the margin of 15% that the package uses.

| Storage | Not padded, 4 subsets | Not padded, 16 subsets | Padded, 4 subsets | Padded, 16 subsets |
| --- | --- | --- | --- | --- |
| Today | 73 | 66 | 119 | 115 |
| All arrays in 16 bits | 37 | 33 | 61 | 55 |
| The same, with the Hessian at half resolution | 29 | 25 | 50 | 43 |
| The same, with 8-bit weights too | 27 | 24 | 46 | 39 |

The estimate comes from a rule that gives the measured peaks of the half-size scan within 1 GiB.  The last three rows depend on
that rule.  The steps before the iterations need less memory than the iterations in the unpadded example.

## Recommendation

1. Store the error sinogram, the weights, the reconstruction, and the projection of the update as 16-bit integers with a shared scale
   when a scan does not fit in float32.  Scans that fit today keep the present code.
2. Store the Hessian at half resolution.  The unpadded example needs this to fit with the safety margin.  Before we rely on it, we must
   test it on a scan with metal and many views.
3. Keep the weights in 16 bits.  Weights in 8 bits save little, cost about 5% more time, and change the image more than another seed does.
4. Combine this storage with investigation A for the padded example.  The sinogram arrays alone then need about 22 GiB per GPU in 16 bits.
   Copies between the host and the GPUs also become half as large.

## What is not known

- **More iterations.**  The difference of the 16-bit image grew from 0.00003 after 6 iterations to 0.0003 after 15, and the steps along
  the walls could grow too.  A job with 40 iterations is in the queue on gilbreth.  It also tests a possible remedy: `recon` computes the
  error sinogram again from the image, which costs half an iteration each time.
- **Several GPUs.**  The prototype does not exchange data between GPUs.
- **Other cases.**  The prototype needs weights, and it does not support positivity or `prox_map`.  The tests used cone beam only.
- **One measured scan.**  Each rounding case on the fuel nozzle ran with one seed.
