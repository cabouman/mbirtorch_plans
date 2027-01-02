# First measurement: round the large arrays to 16 bits

These scripts show how 16-bit storage changes the result of `recon`.  They round an array to the values that a 16-bit
format can hold, but the array stays in float32.  The test therefore measures the error and not the memory or the time.

- `rounding.py` holds the formats and the class `RoundedStorage`, which rounds the arrays while `recon` runs.
- `run_rounding.py` runs `recon` with and without rounding, and compares the images.
- `check_small_updates.py` tests why a 16-bit error sinogram changes the image after many iterations.
- `summarize.py` prints the tables below.
- `estimate_memory.py` estimates the GPU memory of the two large examples with smaller arrays.
- `run_on_cluster.sh rounding` runs the same test on a GPU, on the small scan and on the fuel nozzle scan.

```
python run_rounding.py small --folder out --seeds 0 1 2
python run_rounding.py small --folder out --seeds 0 --cases error=int16_short recon=int16_short
python run_rounding.py metal64 --folder metal --make-reference 200
python summarize.py out metal
```

## What is rounded

| Name in the scripts | Array | When it is rounded |
| --- | --- | --- |
| `weights` | weights of the sinogram | once |
| `hessian` | diagonal of the Hessian | once |
| `error` | error sinogram | after every subset |
| `recon` | reconstruction | after every subset, at the cylinders of this subset |
| `projected_update` | projection of the update of one subset | after every projection |

The projected update is not one of the four arrays that `recon` keeps.  It has the size of a sinogram, and it exists
during every subset, so it also counts for the largest memory.

## Formats

Each format has one scale for each block of values.  A block is one view of a sinogram or one voxel cylinder.

| Format | Description |
| --- | --- |
| `float16` | float16 after the scaling |
| `int16` | 16-bit integers.  The scale is a power of two. |
| `int16_short` | The same, with one scale for every 32 neighboring values.  The scales need about 2% more memory. |
| `int16_random` | `int16`, rounded up or down at random so that the mean is right |
| `modes_float16`, `modes_int16` | The first 8 cosine modes along each axis of a block stay in float32.  Only the rest is rounded. |
| `int8`, `log8` | 8 bits.  `log8` stores the logarithm, so its relative error is at most 1.7%. |
| `coarse2`, `coarse4`, `coarse8` | Hessian only: computed at every 2nd, 4th, or 8th voxel along each axis, and interpolated |

Cosine modes replace the Fourier modes of the plan.  A cylinder has different values at its two ends, and Fourier modes
describe such a cylinder poorly.

## How to read the tables

Each case uses the same random seed as a run of today's `recon`.  The tables give two numbers after 5, 15, and 40
iterations:

- **Change of error:** the error of the case minus the error of today's `recon`.
- **Difference:** the RMS difference between the two images.

The first row gives the run-to-run variability: the smallest and largest error of three seeds, and the RMS difference
between the images of two seeds.  All values are relative to the RMS of the converged reference inside the object.

The full tables are in `results/rounding_tables.md`.

## Results on small simulated scans (CPU, 2027-01-01, mbirtorch prerelease 2cce2e0)

The first two scans have 64 views of 64 x 64 pixels.  The second of them has two metal balls with ten times the
attenuation of the densest part of the phantom.  Their references are means of two runs of 200 iterations.

The table gives the RMS difference from today's `recon` in units of 0.00001.

| Case | No metal, 15 iterations | No metal, 40 iterations | Metal, 15 iterations | Metal, 40 iterations |
| --- | --- | --- | --- | --- |
| Two seeds of today's `recon` | 680 | 23 | 926 | 49 |
| All five arrays in `float16` | 56 | 88 | 57 | 91 |
| All five arrays in `int16` | 9 | 14 | 42 | 97 |
| All five arrays in `int16_short` | 8 | 11 | 15 | 25 |
| `recon` in `float16` | 52 | 82 | 52 | 84 |
| `recon` in `modes_float16` | 32 | 59 | 34 | 62 |
| `recon` in `int16` | 7 | 11 | 14 | 24 |
| `recon` in `modes_int16` | 6 | 9 | | |
| `error` in `float16` | 21 | 32 | 22 | 34 |
| `error` in `modes_float16` | 26 | 39 | | |
| `error` in `int16` | 6 | 9 | 40 | 95 |
| `error` in `int16_short` | 3 | 5 | 6 | 11 |
| `weights` in `int16` | below 1 | below 1 | below 1 | below 1 |
| `weights` in `log8` | 28 | 26 | 29 | 27 |
| `hessian` in `int16` | below 1 | below 1 | below 1 | below 1 |
| `hessian` in `log8` | 23 | 1 | | |
| `hessian` in `coarse2` | 145 | 9 | 571 | 115 |
| `hessian` in `coarse4` | 269 | 20 | | |

The third scan is the small scan of the plan, with 128 views of 128 x 128 pixels and no metal.  A converged reference
takes hours on a CPU, so the reference here is a run of 15 iterations with another seed.  It gives only the mask and the
scale of the differences.

| Case, small scan of the plan | 5 iterations | 15 iterations |
| --- | --- | --- |
| Two seeds of today's `recon` | 1644 | 97 |
| All five arrays in `float16` | 33 | 46 |
| All five arrays in `int16_short` | 4 | 6 |
| `recon` in `float16` | 32 | 41 |
| `recon` in `modes_float16` | 19 | 27 |
| `hessian` in `coarse2` | 119 | 16 |
| `int16_short`, `weights` in `log8`, `hessian` in `coarse2` | 124 | 30 |

**After 15 iterations, every 16-bit format stays below the variability of `recon`.**  With all five arrays in
`int16_short`, the difference is 17 to 85 times smaller than the difference between two seeds.  With `float16`, it is 2
to 16 times smaller.  The factor is smallest for the small scan of the plan, because its seeds agree best.  On the first
two scans, the error itself changes by at most 0.00001.

**After 40 iterations, `float16` is above the variability, and `int16_short` is below it.**  Without metal, the
differences are 88 and 11, and two seeds differ by 23.

**Only the error sinogram and the reconstruction are sensitive.**  Their rounding errors grow slowly with the number of
iterations.  The weights, the Hessian, and the projected update can use any of the 16-bit formats.

**`int16_short` is the best format.**  The values of one cylinder have a similar size.  Float16 uses five bits for the
exponent, and such values do not need them.  After 150 iterations without metal, the difference with all five arrays in
`float16` is 0.0010, and with `int16` it is 0.0002.  With metal, one large value sets the scale of a whole view, and
`int16` is then no better than `float16`.  One scale for every 32 values removes this problem.

**Low-frequency modes help float16 less than integers do.**  The modes reduce the difference of the reconstruction from
82 to 59, while `int16` reduces it to 11.  For the error sinogram, they give no gain.  A likely reason is that the error
sinogram is mostly noise, which has little low-frequency content.  We tested only 8 modes along each axis.

**On these scans, the weights need only 8 bits.**  After 15 iterations, the difference stays far below the variability.  It
does not decrease with more iterations, because other weights give a slightly different cost function.  After 40
iterations without metal, it is as large as the variability.

**A Hessian at half resolution costs some speed.**  It does not change the converged image.  After 15 iterations,
`recon` is 0.2 iterations behind today's `recon` without metal and 0.7 iterations behind with metal.  At one quarter of
the resolution, it is 0.6 iterations behind without metal.  The loss is smaller for the scan with 128 views.  Its
difference after 15 iterations is 16 instead of 145.  We expect it to be smaller still with 1000 views, because the
Hessian is then smoother.

## Results on the fuel nozzle scan (one A100, gilbreth job 13883273, 2027-01-01)

This measured scan has 1050 views of 1024 x 1024 pixels.  Its reference comes from runs of 360 iterations.  Each case ran with
one seed.  The table gives values in units of 0.00001.

| Case | Change of error, 6 iterations | Change of error, 15 iterations | Difference, 6 iterations | Difference, 15 iterations |
| --- | --- | --- | --- | --- |
| Two seeds of today's `recon` | 1 | below 1 | 823 | 68 |
| All five arrays in `int16_short` | 0 | 0 | 3 | 26 |
| All five arrays in `float16` | -2 | +210 | 106 | 1098 |
| `error` in `float16` | -2 | +210 | 103 | 1098 |
| `error` in `modes_float16` | 0 | +38 | 32 | 457 |
| `recon` in `float16` | 0 | 0 | 23 | 26 |
| `recon` in `modes_float16` | 0 | 0 | 5 | 6 |
| `weights` in `log8` | +2 | +2 | 88 | 98 |
| `hessian` in `coarse2` | 0 | 0 | 3 | 1 |
| `hessian` in `coarse4` | 0 | -124 | 221 | 304 |
| `int16_short`, `weights` in `log8`, `hessian` in `coarse2` | +2 | +2 | 88 | 101 |

**The error sinogram must not be stored in float16.**  After 15 iterations, the difference is 16 times the difference between
two seeds, and the error rises from 0.0281 to 0.0302.  The stored error sinogram then differs by 2.7% from the sinogram minus
the projection of the image.  With `int16_short`, it differs by 0.1%.

**Float16 loses small updates.**  Late updates change the error sinogram very little.  If a change is smaller than half a step
of the format, the rounded value stays the same.  Such losses add up, because the image still receives its update.  The
steps of `int16_short` are 16 times finer for the largest values of a block, so it loses such updates later.  The section
"Lost updates" below tests this explanation.

**`int16_short` passes this test, but its difference grows.**  It is 3 after 6 iterations and 26 after 15, and two seeds
differ by 68.  With 40 iterations, the difference grows to 134, and two seeds then differ by 21 (see `recon_16_bits.md`).

**The Hessian at half resolution costs nothing on this scan.**  The metal scan above is a counterexample, where
`recon` was 0.7 iterations behind.  At one quarter of the resolution, the image differs by 304.  The lower error does not mean
a better image, because the error of today's `recon` rises from iteration 6 to 15.

**Weights in 8 bits change the image slightly more than another seed does.**  The difference is 98 and not 68.  It hardly grows
between iterations 6 and 15.

### Patterns in the images of the fuel nozzle

We compared three central slices of each case with today's image after 15 iterations.  The differences below are D, the case minus
today's image, for seed 0.

- **`int16_short` for all five arrays:** D has straight bands along the walls and faint steps along the axis.  The largest step is about
  0.03% of the value of the wall.  The steps are 95 to 96 slices apart.  They do not follow the blocks of 32 voxels, but they fit a grid of
  32 detector rows projected into the volume.  The blocks of the error sinogram are therefore the probable cause.  A later run of the
  prototype with only the error sinogram in 16 bits has the same steps.
- **`float16` for all five arrays:** D has the same bands without steps, and they are about 37 times as strong.
- **The smallest formats:** D is mostly noise and fine streaks.  It has one strong spot of 0.10 at the rotation axis in slice 1088, where
  today's image has an artifact from +0.54 to -0.47.  The value of the wall is 0.057.  The spot comes from the Hessian at half resolution.  The
  reference and its mask cover slices 141 to 1012, so the error does not include the spot.
- **Borders of the blocks of the volume:** no case has larger jumps there than elsewhere in slices 96 to 1055.

On the small scan, the same job gave the results of the CPU tests above.  `results/rounding_tables.md` has both tables.

## Lost updates (CPU, 2027-01-02)

`check_small_updates.py` tests the explanation on a simulated scan with 64 views of 32 x 64 pixels.  The image is smooth, so
`recon` converges quickly, and the late updates are small.  Only the error sinogram is rounded, except in the last rows.  The
table gives the RMS difference from today's image with the same seed, in units of 0.00001.

| Case | 10 iterations | 20 | 40 | 80 | 120 |
| --- | --- | --- | --- | --- | --- |
| Two seeds of today's `recon` | 210 | 57 | 10 | below 1 | below 1 |
| `error` in `int16_short` | 4 | 8 | 19 | 36 | 48 |
| `error` in `int16_short_random` | 6 | 9 | 11 | 11 | 12 |
| `error` in `int24_short` | below 1 | below 1 | below 1 | below 1 | below 1 |
| `error` in `int12_short` | 79 | 183 | 363 | 607 | 769 |
| `error` in `int12_short_random` | 84 | 109 | 118 | 123 | 127 |
| `recon` in `int16_short` | 4 | 4 | 7 | 10 | 11 |
| `recon` in `int16_short_random` | 6 | 6 | 11 | 10 | 11 |
| `error` and `recon` in `int16_short` | 6 | 9 | 15 | 16 | 17 |
| All five arrays in `int16_short`, `error` in `int16_short_random` | 7 | 10 | 13 | 15 | 15 |

**The results agree with the explanation.**  Rounding to the nearest integer drops every update that is smaller than half a step.
The gradient then stays the same, and the image receives the same update again in the next iteration.  The difference therefore keeps
growing.  The formats with `random` in their name round up or down at random, so that the mean of the rounded value is
the value.  Small updates then count on average, and the growth stops when the updates become small.

**The reconstruction does not need this.**  A lost update of the image is not repeated, because the error sinogram has received it.
The difference therefore stays small with both ways of rounding.

**This scan does not predict the size of the effect on a large scan.**  If the reconstruction is also in 16 bits, the growth stops here.
We think that the image then loses the repeated updates.  On the fuel nozzle, the growth is the same with and without a 16-bit
reconstruction.

**The same scan with the default sharpness hardly shows the effect.**  It converges more slowly, so we think that its updates are still
larger than half a step after 40 iterations.  Random rounding is then worse by a factor of 1.3 to 1.4, because its error for each update
is larger.

## Estimated GPU memory

`estimate_memory.py` changes the sizes of the stored arrays in the package's memory estimate.  The table gives GiB per
GPU for four GPUs, without the safety margin of 15%.  A 40 GB GPU has about 38 GiB for these arrays.

| Step | Storage | Padded | Not padded |
| --- | --- | --- | --- |
| 128 subsets | today | 114 | 65 |
| | 16 bits | 53 | 32 |
| | 16 bits, weights in 8 bits, Hessian at half resolution | 38 | 23 |
| 4 subsets | today | 119 | 73 |
| | 16 bits | 78 | 50 |
| | 16 bits, weights in 8 bits, Hessian at half resolution | 63 | 40 |

With 16 bits, the iterations with 128 subsets of the unpadded example would fit on four GPUs of 40 GB without any array
in host memory.  The estimate is 37 GiB with the safety margin.  The values for 4 subsets are out of date: the prototype needs
fewer temporary arrays, and `recon_16_bits.md` has a new estimate.  The steps before the iterations are not in this table.

The estimate assumes one change of the loop.  Today, the projection of the update exists twice in float32 for a short
time.  The new loop would process the views in batches and write each batch in 16 bits.

## Limits of this test

- Only the fuel nozzle scan is a measured scan, and each of its cases ran with one seed.
- The runs on the fuel nozzle had 15 iterations.  `recon_16_bits.md` has results for 40 iterations.
- The test measures neither time nor memory.  `recon_16_bits.md` measures both with real 16-bit storage.
- The check for patterns used three slices of one scan and one seed.
