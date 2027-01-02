# `recon` with its large arrays stored in 16 bits

`recon_16_bits.py` is the prototype of investigation B in `plan.md`.  It replaces methods of a model, so `model.recon` runs
with the same arguments and the same random numbers as before.  All computations still use float32.  The prototype uses one
GPU.

- **Stored on the GPU in 16 bits:** the error sinogram, the weights, the projection of the direction, the reconstruction, and
  the Hessian diagonal.
- **On the GPU in float32 for a short time:** one block of views of a sinogram, or the voxel cylinders of a chunk of pixels.
- **On the GPU in float32 during one subset:** two arrays with the cylinders of the subset.

| File | Purpose |
| --- | --- |
| `stored_arrays.py` | the formats, and a class that stores an array and returns parts of it in float32 |
| `recon_16_bits.py` | the prototype |
| `check_recon_16_bits.py` | compares the prototype with `recon` and with the rounding test of `rounding.md` |
| `run_recon_16_bits.py` | runs `recon` and the prototype in turn on a test scan, and records the five measurements |
| `run_on_cluster.sh` | the cluster jobs |

```
python check_recon_16_bits.py --kernel-order
python run_recon_16_bits.py half --methods int16 --iterations 6 --results out
```

## Variants

| Name | Arrays |
| --- | --- |
| `recon` | today's reconstruction |
| `int16` | All five arrays hold 16-bit integers.  Every 32 neighboring values share one scale. |
| `int16_coarse` | The same, but the Hessian is computed at every second voxel along each axis. |
| `int16_log8_coarse` | The same as `int16_coarse`, but the weights hold an 8-bit logarithm. |
| `int16_new_error` | The same as `int16`, but the error sinogram is computed again from the image after every 10 iterations.  This costs half an iteration each time. |
| `int16_error_only` | Only the error sinogram holds 16-bit integers.  The other arrays stay in float32. |
| `int16_random` | The same as `int16`, but each update of the error sinogram is rounded up or down at random.  The mean of the rounded value is the value. |
| `int24_error` | The same as `int16`, but the error sinogram holds 24-bit integers. |
| `float32` | The loop of the prototype with all arrays in float32.  Its time shows the cost of the loop without the conversions. |

## How the loop avoids large temporary arrays

`recon` needs a full sinogram for the product of the weights and the error sinogram.  It needs another one for the projection
of the direction.  The prototype computes the product for one block of views at a time, just before it back projects this
block.  It projects the direction to one block of views at a time, and stores each block in 16 bits.

`recon` also holds five arrays with the cylinders of one subset.  The prototype holds two, because it adds the sums of the
line search while it computes the prior.  These arrays are large only in the iteration with 4 subsets.

The steps before the iterations use the same blocks.  FDK keeps the filtered sinogram in float32, because no other large
sinogram is on the GPU at that time.

**Not supported:** several GPUs, `positivity_flag`, `prox_map`, a reconstruction without weights, and a restart.

## Check on a CPU (2027-01-01, a scan of 48 x 48 x 48, 5 iterations, mbirtorch 2cce2e0)

The table gives RMS differences of two images with the same random seed, divided by the RMS of the second image.  The
sinograms have the order of the GPU kernels.

| Variant | From today's `recon` | From the rounding test | Rounding test from today's `recon` |
| --- | --- | --- | --- |
| `float32` | 0.0000006 | 0.0000006 | 0 |
| `int16` | 0.000083 | 0.000087 | 0.000082 |
| `int16_coarse` | 0.0088 | 0.000087 | 0.0088 |
| `int16_log8_coarse` | 0.0088 | 0.00024 | 0.0088 |

With float32 storage, the prototype therefore computes the same updates as `recon`.  With 16-bit storage, its difference
from `recon` is as small as that of the rounding test.  The larger difference of the last two variants comes from the
coarser Hessian, and it shrinks with more iterations (see `rounding.md`).

## Results on one A100 of 40 GB (gilbreth, job 13883723, 2027-01-01, torch 2.14.1)

`results/prototype_tables.md` has the numbers for each step and each iteration.

### Fuel nozzle, 15 iterations

The table gives seed 1.  The run of seed 0 also compiled the functions.

| Measurement | `recon` | `int16` | `int16_log8_coarse` | `float32` |
| --- | --- | --- | --- | --- |
| GPU memory, allocated | 23.8 GiB | 15.5 GiB | 13.4 GiB | 25.4 GiB |
| GPU memory, reserved | 35.5 GiB | 20.5 GiB | 16.5 GiB | 30.6 GiB |
| Host memory | 22.4 GiB | 22.2 GiB | 21.9 GiB | 22.4 GiB |
| Seconds | 300 | 305 | 320 | 323 |
| Seconds of an iteration with 128 subsets | 18.9 | 19.5 | 20.4 | 21.0 |
| Projection work | 16.50 | 16.50 | 16.16 | 16.50 |
| Error | 0.02814 | 0.02814 | 0.02816 | 0.02814 |
| Difference from the image of `recon` | 0 | 0.00026 | 0.0010 | 0.0000003 |

- **Time.**  An iteration with 128 subsets takes 3% longer with `int16` and 8% longer with `int16_log8_coarse`.  One
  iteration of `recon` took 25.0 s instead of 18.9 s, so the total time of `recon` in this run is about 6 s too long.
- **The conversions cost no time.**  The loop of the prototype is faster with 16-bit storage than with float32 storage.
  A likely reason is that the GPU reads half as many bytes.
- **The 8-bit weights cost time.**  The step with the forward projection and the line search takes 10.8 s instead of 9.9 s.
  A table with 256 entries could replace the exponential function.  We have not tested this.
- **Host memory.**  The baseline in `../run_baseline.md` has 38 GiB for `recon`.  This job used kernels that an earlier job had
  compiled.  We think that the difference comes from the compilation, but we did not test it.

### Fuel nozzle, 40 iterations (job 13890587, 2027-01-02)

The table gives RMS values relative to the image, in units of 0.00001, for slices 248 to 823.  About 99% of the squared error of the whole
object is outside these slices, where the nozzle extends past the detector.  Every run has seed 0, except the last one.
`results/long_tables.md` has the values for more iterations and for the whole object.

| Variant | Difference, 15 iterations | Difference, 25 | Difference, 40 | Error, 15 iterations | Error, 25 | Error, 40 | Seconds of an iteration |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `recon` | 0 | 0 | 0 | 31 | 19 | 20 | 19.0 |
| `int16` | 31 | 91 | 160 | 38 | 93 | 162 | 19.6 |
| `int16_coarse` | 31 | 91 | 160 | 38 | 93 | 162 | 19.6 |
| `int16_error_only` | 31 | 91 | 161 | 38 | 92 | 162 | 19.8 |
| `int16_new_error` | 21 | 32 | 106 | 32 | 37 | 108 | 19.6 |
| `recon`, seed 1 | 19 | 2 | 1 | 31 | 19 | 20 | 18.9 |

- **The 16-bit image moves away from that of `recon`.**  From iteration 15 on, its error grows by about 5 in each iteration.
- **The error sinogram causes nearly all of the difference.**  The difference is the same if the other arrays stay in float32.
- **A new error sinogram after every 10 iterations is not a remedy.**  The error drops for two iterations and then grows again.
- **The cause is the loss of small updates.**  The section "Lost updates" of `rounding.md` explains it, and it shows on a small
  scan that random rounding and a 24-bit error sinogram avoid it.  The variants `int16_random` and `int24_error` contain these
  remedies.  They have not run on a GPU.
- **Steps along the walls.**  The largest step of `int16` grows from 0.03% of the value of the wall after 15 iterations to 0.13% after 40.
  The steps of `int16_error_only` are the same.  Two seeds of `recon` differ by 0.03% and 0.003%.

On the small scan of `check_small_updates.py`, the two new variants agree with the rounding test on a CPU.  With only the error sinogram in
the new form, the differences after 40 iterations are 0.00011 with random rounding and below 0.00001 with 24 bits.

### Half-size scan, 6 iterations, seed 0

Today's `recon` needs 53.6 GiB for this scan and does not fit on this GPU.

| Measurement | `int16` | `int16_log8_coarse` | `int16`, blocks of 0.25 GiB |
| --- | --- | --- | --- |
| GPU memory, allocated | 31.6 GiB | 23.9 GiB | 30.4 GiB |
| The same, iterations with 128 subsets | 29.0 GiB | 22.4 GiB | 26.7 GiB |
| GPU memory, reserved | 37.6 GiB | 31.7 GiB | 36.7 GiB |
| Host memory | 27.4 GiB | 28.6 GiB | 29.0 GiB |
| Seconds of an iteration with 128 subsets | 45.9 | 45.4 | 50.8 |

- **Size of the blocks of views.**  A block holds at most 1 GiB in float32.  Blocks of 0.25 GiB save 2.3 GiB in the iterations
  with 128 subsets, and they make these iterations 11% slower.  With blocks of 4 GiB, the GPU ran out of memory.
- **Largest step.**  The peak is in the iteration with 4 subsets, where the two arrays with the cylinders of the subset need
  2.6 GiB each.

### Small scan

An iteration takes 0.60 s with `int16` and 0.69 s with `int16_log8_coarse`, and it takes 0.40 s with `recon`.  The prototype calls more
GPU functions for each subset, and this cost is visible only for small arrays.

### Check on the GPU

On a scan of 100 x 100 x 100 with 7 iterations, `float32` differs from `recon` by 0.0000009, and `int16` differs by 0.00008.  The compiled
functions of `int16` give exactly the values of the functions that are not compiled.  Those of `log8` do not, and the job did
not print the size of the difference.  The image of `int16_log8_coarse` differs from the rounding test by 0.0003, so the effect is
small.  The script now prints the size.

## Estimate for four GPUs of 40 GB

The measured peaks on one GPU follow a simple rule.  In the iterations, the peak is the larger of two sums:

- the stored arrays, one array with the cylinders of a subset in float32, and 4.5 GiB for the temporary arrays of the projection;
- the stored arrays, two arrays with the cylinders of a subset, and about 2 GiB for the temporary arrays of the prior.

The rule gives the peaks of the half-size scan within 1 GiB.  The table applies it to the two large examples.  It gives GiB for each
of four GPUs, without a safety margin.  A 40 GB GPU has about 38 GiB for these arrays.

| Example | Subsets | `recon` | `int16` | `int16_coarse` | `int16_log8_coarse` |
| --- | --- | --- | --- | --- | --- |
| Not padded | 4 | 73 | 37 | 29 | 27 |
| | 16 | 66 | 33 | 25 | 24 |
| | 128 | 65 | 33 | 25 | 23 |
| Padded | 4 | 119 | 61 | 50 | 46 |
| | 16 | 115 | 55 | 43 | 39 |
| | 128 | 114 | 54 | 42 | 38 |

A 24-bit error sinogram adds 1.5 GiB in the example that is not padded, and 3.5 GiB in the padded one.

The values of `recon` for 16 subsets come from investigation C.  These values replace those of `rounding.md` for 4 subsets, because the prototype needs fewer temporary arrays.  The prototype
does not run on several GPUs yet, so the table does not include the copies between GPUs.
