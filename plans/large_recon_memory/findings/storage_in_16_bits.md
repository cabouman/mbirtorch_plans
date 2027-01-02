# Storage of the large arrays in 16 bits

Date: 2027-01-02.  Status: measured, awaiting Greg's review.  One test of the remedy on a GPU is open.  This page is the result of
investigation B of `plans/large_recon_memory/plan.md`.  All runs used mbirtorch prerelease 2cce2e0.  The records are `rounding.md` and
`recon_16_bits.md` in `experiments/storage_16_bits/`.

## Outcome

**Four of the five large arrays of `recon` can be stored in 16 bits.  The error sinogram needs 24 bits or random rounding.**  On the
fuel nozzle scan, a prototype with all five arrays in 16 bits needs 15.5 GiB on one GPU, and today's `recon` needs 23.8 GiB.  An
iteration takes 3% longer.  After 15 iterations, the image is almost the same.  After about 15 iterations, however, it starts to move
away from today's image.

**The cause is the rounding of the error sinogram.**  Rounding to the nearest integer drops updates that are smaller than half a step.
A small simulated scan shows this effect, and two remedies stop it there: 24 bits for the error sinogram, or random rounding in 16 bits.
We have not run the remedies on a large scan.

**The unpadded example should fit on four GPUs of 40 GB.**  It then needs about 31 GiB per GPU, and the package's safety margin allows
33 GiB.  This includes a 24-bit error sinogram and a Hessian at half resolution.  The value is an estimate, because the prototype runs on
one GPU only.  The padded example needs more than these changes.

## Measurements

The prototype stores the arrays as integers, and every 32 neighboring integers share one scale.  It converts parts of the arrays to
float32 for the computations.  The table gives the fuel nozzle scan on one A100 of 40 GB.

| Measurement | Today's `recon` | All arrays in 16 bits | The same, with the Hessian at half resolution |
| --- | --- | --- | --- |
| GPU memory (allocated) | 23.8 GiB | 15.5 GiB | 13.4 GiB |
| Host memory | 22 GiB | 22 GiB | 22 GiB |
| Time of an iteration with 128 subsets | 19.0 s | 19.6 s | 19.6 s |
| Error in slices 248 to 823, 15 iterations | 0.0003 | 0.0004 | 0.0004 |
| Error in slices 248 to 823, 40 iterations | 0.0002 | 0.0016 | 0.0016 |

**The table gives the error in the middle of the nozzle only.**  About 99% of the squared error of the whole nozzle is in slices 936 to
1015, where the nozzle extends past the detector.  The error of the whole nozzle is 0.0281 for all three runs after 15 iterations, so it
does not show the difference.

The half-size scan needs 53.6 GiB today and does not fit on this GPU.  With 16-bit storage, it runs with 31.6 GiB.

## The error sinogram loses small updates

**The difference from today's image grows steadily.**  The table gives the RMS difference in slices 248 to 823 of the fuel nozzle.

| Run | 6 iterations | 15 iterations | 25 iterations | 40 iterations |
| --- | --- | --- | --- | --- |
| Today's `recon`, another seed | 0.0048 | 0.0002 | below 0.0001 | below 0.0001 |
| All arrays in 16 bits | below 0.0001 | 0.0003 | 0.0009 | 0.0016 |
| Only the error sinogram in 16 bits | below 0.0001 | 0.0003 | 0.0009 | 0.0016 |
| All arrays in 16 bits, a new error sinogram after every 10 iterations | below 0.0001 | 0.0002 | 0.0003 | 0.0011 |

**The error sinogram causes nearly all of the difference.**  The second and the third run give the same values.  A new error sinogram,
computed from the image, helps only for a few iterations.

**Late updates are smaller than half a step of the stored integers.**  The stored error sinogram then stays the same, although the image
has changed.  The next iteration therefore repeats the same update of the image.

**Two remedies stop the growth on a small simulated scan.**  Only the error sinogram is rounded in this test.  The scan converges quickly,
so its late updates are also small.

| Error sinogram | 20 iterations | 40 iterations | 120 iterations |
| --- | --- | --- | --- |
| 16 bits, rounded to the nearest integer | 0.00008 | 0.00019 | 0.00048 |
| 16 bits, rounded up or down at random | 0.00009 | 0.00011 | 0.00012 |
| 24 bits, rounded to the nearest integer | below 0.00001 | below 0.00001 | below 0.00001 |

## Which arrays can be stored in fewer bits

The table gives the RMS difference from today's image for the whole fuel nozzle after 15 iterations.  Two seeds of today's `recon` differ
by 0.0007.  Only one array changes in each row.

| Array | Format | Difference | Conclusion |
| --- | --- | --- | --- |
| Error sinogram | 16-bit integers | 0.0003 | needs a remedy for more than 15 iterations |
| Error sinogram | float16 | 0.0110 | not usable |
| Error sinogram | float16, low frequencies in float32 | 0.0046 | not usable |
| Reconstruction | float16 | 0.0003 | usable, but integers are better |
| Reconstruction | float16, low frequencies in float32 | 0.0001 | usable, but integers are simpler |
| Weights | 8-bit logarithm | 0.0010 | not recommended: saves little, and an iteration takes 5% longer |
| Hessian | every second voxel, interpolated | below 0.0001 | usable |
| Hessian | every fourth voxel, interpolated | 0.0030 | not usable |

- **The fifth array** is the projection of the update of one subset.  It is as large as the error sinogram.
- **Low frequencies in float32.**  Eight cosine modes along each axis make float16 better for both arrays.  Integers with a shared
  scale do not need them.
- **Hessian at half resolution.**  A small scan with metal and 64 views needed 0.7 more iterations.  The fuel nozzle has 1050 views, and
  there the cost was not measurable.

**Patterns in the images.**  The difference from today's image consists of faint bands along the walls with small steps.  The largest step
grows from 0.03% of the value of the wall after 15 iterations to 0.13% after 40.  The steps also come from the error sinogram.

## Estimate for the two large examples

The table gives GiB for each of four GPUs in the iteration that needs the most memory.  This is the iteration with the fewest subsets.
Investigation C tests a start with 16 subsets instead of 4.  A 40 GB GPU has about 38 GiB, or 33 GiB with the package's safety margin.

| Storage | Not padded, 4 subsets | Not padded, 16 subsets | Padded, 4 subsets | Padded, 16 subsets |
| --- | --- | --- | --- | --- |
| Today | 73 | 66 | 119 | 115 |
| All arrays in 16 bits | 37 | 33 | 61 | 55 |
| The same, with a 24-bit error sinogram and the Hessian at half resolution | 31 | 27 | 54 | 47 |

The estimate comes from a rule that gives the measured peaks of the half-size scan within 1 GiB.

## Recommendation

1. Run the two remedies on the fuel nozzle for 40 iterations.  This is one job of about one hour on one A100.
2. If both pass, store the error sinogram in 24 bits.  This needs no random numbers, and it costs 1.5 GiB per GPU in the unpadded
   example.
3. Store the weights, the reconstruction, and the projection of the update as 16-bit integers with a shared scale.  Use this storage only
   when a scan does not fit in float32.  Scans that fit today keep the present code.
4. Store the Hessian at half resolution, because the unpadded example needs this to fit with the safety margin.  Before we rely on it, we
   must test it on a scan with metal and many views.
5. Combine this storage with investigation A for the padded example.

## What is not known

- **The remedies on a large scan.**  They ran only on small simulated scans on a CPU.
- **Other cases.**  The prototype runs on one GPU.  It needs weights, and it does not support positivity or `prox_map`.  The tests used
  cone beam only.  Each 16-bit case on the fuel nozzle ran with one seed.
