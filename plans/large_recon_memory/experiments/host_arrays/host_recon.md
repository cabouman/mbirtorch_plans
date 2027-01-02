# `recon` with the reconstruction and the Hessian in host memory

`host_recon.py` is the prototype of investigation A in `plan.md`.  It replaces methods of a model, so `model.recon` runs
with the same arguments and the same random numbers as before.

- **On the GPUs:** the error sinogram, the weights, and one more sinogram for temporary results.
- **In host memory:** the reconstruction, the Hessian diagonal, and the direction of the present subset.
- **On the GPUs for a short time:** the cylinders of one batch of pixels.  A batch is as large as one of 128 subsets.

Two methods copy the cylinders to the GPUs during the iterations.  With `--methods host`, CPU threads collect them.  With
`--methods gpu_reads`, the pages of the two host arrays are locked in memory, and the GPUs read the cylinders themselves.
`time_row_copies.md` compares the speeds.

**Two sinograms on the GPUs instead of three.**  With `--methods two_sinograms`, the GPUs hold only the error sinogram and the
weights as whole sinograms.  The third sinogram of the other methods has two uses, and both can do without it:

- The weighted error sinogram is computed for one eighth of the views at a time, just before these views are back projected.
- The projection of the direction gives the step size, and then it updates the error sinogram.  This variant keeps the
  projection for one eighth of the views and estimates the step size from them.  For the other views, the GPUs add the
  projection to the error sinogram directly, already multiplied by the step size.

The step size is then an estimate, so the image is not exactly that of `recon`.  The reconstruction and the error sinogram
still belong together, because both use the same step size.  The projection work is the same as in `recon`.  On four GPUs, I
estimate 34 GiB per GPU for the padded example.

The steps before the iterations use the same batches.  FDK filters the sinogram one block of views at a time and keeps the
filtered sinogram on the GPUs.  It then back projects one batch of pixels at a time.

| File | Purpose |
| --- | --- |
| `host_rows.py` | copies scattered cylinders between host memory and a GPU |
| `host_recon.py` | the prototype |
| `check_host_recon.py` | compares the prototype with `recon` for the same random seed |
| `run_host_recon.py` | runs `recon` and the prototype in turn on a test scan, and records the five measurements |
| `run_on_cluster.sh` | the cluster jobs |

**Not supported:** `positivity_flag`, `prox_map`, and a restart from a saved error sinogram.

## Results

### Fuel nozzle on one A100 of 40 GB (gilbreth, job 13878086, 2027-01-01, torch 2.14.1)

The table gives seed 1 after 15 iterations.  The run of seed 0 also compiled the kernels.  Here the CPU collects the cylinders
(`--methods host`).

| Measurement | `recon` | Prototype |
| --- | --- | --- |
| GPU memory, allocated | 23.8 GiB | 13.3 GiB |
| GPU memory, reserved | 35.5 GiB | 14.4 GiB |
| Host memory | 38.2 GiB | 45.0 GiB |
| Seconds | 294 | 317 (8% more) |
| Seconds of an iteration with 128 subsets | 18.9 | 19.7 (4.5% more) |
| Seconds of iterations 1, 2, and 3 (4, 16, and 64 subsets) | 13.6, 13.8, 16.0 | 18.0, 18.0, 17.3 |
| Projection work | the same | the same |
| Error | 0.02814 | 0.02814 |

- **The copies cost no time here.**  The GPU never waited for cylinders in the iterations with 128 subsets, because the CPU
  collected them during the back projection.
- **Iterations 1 to 3 lose more time.**  The prototype divides their large subsets into batches as small as one of 128 subsets.
  The projections are less efficient for small batches.
- **Conditions.**  `recon` started with one CPU thread in this job.  Its time agrees with the baseline (294 s), which had 12.
  Another GPU job ran on the same node.

Seed 2 gives the same picture: 294 s for `recon` and 316 s for the prototype, with an error of 0.02813 for both.

### Half-size scan on one A100 of 40 GB (the same job, seed 0, 6 iterations)

This scan has a sinogram of 801 x 1524 x 1524, and its reconstruction and Hessian alone need 26 GiB.  The prototype runs it on
one GPU with 22.9 GiB allocated and 23.0 GiB reserved, and with 44.7 GiB of host memory.  The job did not run `recon`.

| Step | Seconds | GPU memory, allocated |
| --- | --- | --- |
| FDK | 15.8 | 8.7 GiB |
| Scaling and error sinogram | 21.8 | 14.8 GiB |
| Hessian diagonal | 14.4 | 14.4 GiB |
| Iteration with 128 subsets | 42.5 | 22.7 GiB |

In such an iteration, the back projection takes 17.8 s, the forward projection 18.4 s, the line search with the update of the
error sinogram 4.3 s, and the prior 0.8 s.  The GPU waits 1.2 s between the subsets, and it never waits for cylinders.

The option `expandable_segments` of the memory allocator changed neither the memory nor the time.

### Four A100 of 40 GB (gilbreth, job 13880807, 2027-01-02, torch 2.14.1)

The table gives seed 1 after 15 iterations.  GPU memory is the allocated memory of each GPU.  The time of an iteration is the
median of iterations 4 to 15, which use 128 subsets.

| Scan | Method | Seconds | Seconds per iteration | GPU memory | Host memory | Difference from the image of `recon` |
| --- | --- | --- | --- | --- | --- | --- |
| Half size | `recon` | 232 | 14.7 | 14.7 GiB | 37.7 GiB | |
| Half size | `host` | 308 | 18.2 | 5.7 GiB | 54.3 GiB | 3e-7 |
| Half size | `gpu_reads` | 305 | 18.5 | 5.7 GiB | 56.6 GiB | 3e-7 |
| Fuel nozzle | `recon` | 157 | 10.5 | 7.1 GiB | 27.9 GiB | |
| Fuel nozzle | `host` | 209 | 13.3 | 3.3 GiB | 35.1 GiB | 3e-6 |
| Fuel nozzle | `gpu_reads` | 199 | 11.8 | 3.3 GiB | 35.6 GiB | 3e-6 |

The errors on the fuel nozzle are the same for all methods: 0.02814 in the whole object and 0.00031 in the middle slices.

**The unpadded example** has a sinogram of 1601 x 2032 x 2032 and a volume of 3048 x 3048 x 2032 voxels.  Today's `recon`
needs an estimated 73 GiB per GPU for it.  The job ran 5 iterations of seed 0.

| Method | Seconds of iterations 1 to 5 | GPU memory, allocated and reserved | Host memory |
| --- | --- | --- | --- |
| `gpu_reads` (ran first) | 215, 133, 118, 121, 123 | 20.8 and 22.2 GiB | 221 GiB |
| `host` | 160, 156, 116, 124, 117 | 20.8 and 22.1 GiB | 200 GiB |

In the last iteration of `host`, the back projection took 53.0 s, the forward projection 52.0 s, the line search with the
update of the error sinogram 5.8 s, and the prior 2.9 s.  The GPUs never waited for cylinders.

- **On four GPUs, an iteration loses about 3 s.**  This is 25 ms for each of the 128 subsets, and the loss is in the back
  projection.  It is not the time of the copies, because `gpu_reads` loses as much.  I have not found the cause.  One
  possible cause is that the Python threads that start the copies slow the threads that start the GPU kernels.
- **The loss matters little for a large scan.**  One iteration of the unpadded example would take 113 s if four GPUs were
  exactly four times as fast as one GPU on the half-size scan.  The measured time is 116 to 124 s.
- **`gpu_reads` has no clear advantage,** because the copies run during the back projection in both methods.

### One H100 of 80 GB (gautschi, job 21872942, 2027-01-02, torch 2.16.0)

The method `gpu_reads` stopped with an error in this job, because the code did not handle a device without an index.  The
error is corrected, but the corrected code has not run on one GPU.  The job therefore gives only seed 0, which includes the
compilation.

| Scan | Method | Seconds of the last iteration | GPU memory | Host memory | Difference from the image of `recon` |
| --- | --- | --- | --- | --- | --- |
| Fuel nozzle | `recon` | 9.3 | 23.8 GiB | 38.2 GiB | |
| Fuel nozzle | `host` | 10.0 | 13.4 GiB | 45.5 GiB | 4e-6 |
| Half size, 6 iterations | `recon` | 18.6 | 53.7 GiB | 59.9 GiB | |

## Check on a CPU (2027-01-01, a scan of 32 x 32 x 32, 4 iterations, mbirtorch 2cce2e0)

The table gives the largest difference between two images, divided by the largest value of the image.

| Comparison | Difference |
| --- | --- |
| Prototype and `recon`, one device | 2e-7 |
| The same when the device reads the host arrays itself | 1e-7 |
| The same without weights | 2e-7 |
| The same with several batches for each subset | 5e-7 |
| Prototype on two devices and on one device | 4e-7 |
| `recon` on two devices and on one device | 7e-4 |

The prototype therefore computes the same updates as `recon`.

**The variant with two sinograms.**  The table compares the variant with the prototype for the same seed.  The differences are
RMS values, divided by the RMS of the image.  The last column gives the RMS error of the estimated quadratic term of the line
search in the iterations with 128 subsets.

| Scan, iterations | Difference between variant and prototype | Difference between two seeds | Error of the quadratic term |
| --- | --- | --- | --- |
| 32 x 32 x 32, 4 iterations | 0.9% | 9.7% | 10% |
| 64 x 64 x 64, 7 iterations | 0.2% | 3.5% | 4% |

An error of 10% in this term makes the decrease of the loss in one subset about 1% smaller.

The hand-written kernels of a GPU store a sinogram in another order than the CPU.  `check_host_recon.py --kernel-order`
uses that order on a CPU.  The differences are the same as in the table (at most 5e-7).

**The last row has another cause.**  The subsets of a partition must have equal sizes, so `recon` repeats a few pixels to
fill them.  A repeated pixel is updated twice in one iteration.  `recon` copies the slices at the boundary between two
devices once in each iteration, so the second update of such a pixel uses an old value of its neighbor on the other device.
The prototype always reads the present value.  Two observations agree with this cause:

- After one iteration, which uses 4 subsets and repeats no pixel, the images differ only by rounding (2e-7).
- After two iterations, the difference is 7e-4 in the two slices at the boundary and at most 3e-5 in all other slices.
  The second iteration uses 16 subsets and repeats 12 of 740 pixels.

Large scans have many more pixels in each subset, so a smaller part of their pixels is repeated.
