# Baseline: today's `recon` on the test scans

These scripts measure today's `recon` with three random seeds.  The investigations use the same measurements, so their
results can be compared with this baseline.

- `measure.py` records the time, the memory, the projection work, and the error.  It works with any method that calls the
  projectors of an mbirtorch model.
- `test_scans.py` makes the simulated test scans and reads the two measured scans.
- `run_baseline.py` makes the converged reference of a scan and runs `recon`.

```
python run_baseline.py small --make-reference 400 --folder out
python run_baseline.py small --seeds 0 1 2 --folder out
python run_baseline.py fuel_nozzle --source scan.hdf5 --folder references --results out
python run_baseline.py ornl_comparison --source cache --folder out --no-error
```

**Fuel nozzle.**  The reference comes from runs of 360 iterations of November 2026.  The script stops if the regularization of
the scan differs from the stored values of these runs, because the sinogram is then not the same.

**ORNL comparison scan.**  The settings are those of `surveys/leap_comparison/experiments/ornl/run_mbirtorch.py`.  This scan has no
converged reference yet, so the baseline records only time, memory, and work.

**Steps.**  Each step of `recon` has its own time, work, and peak memory: the direct reconstruction, the scaling with the error
sinogram, the Hessian, and every iteration.  The first run in a process includes the compilation of the kernels.

**Error.**  The reference is the mean of two long runs with different seeds.  These runs keep changing the partitions, because
the default schedule repeats one partition after 103 iterations.  The error is computed in host memory, and its time does
not count.  The scripts also record the squared error of each group of 8 slices, and `measure.error_in_slices` returns the
error of a range of slices.  The jobs below ran before this was added.

**Checks on a CPU (2027-01-01, a scan of 48 x 48 x 48, mbirtorch prerelease 2cce2e0).**  The recorded error equals the error
computed from the returned image.  The model divided over two devices gives the same errors as one device.  One run of 15
iterations needs 17.05 units of projection work: 1.5 before the iterations and 15.55 in the iterations.  The excess of 0.55
comes from voxels that fill up the subsets to equal size, and it is smaller for larger scans.

**Jobs.**  `run_on_cluster.sh` runs the steps on a cluster.

| Job | Cluster | Steps |
| --- | --- | --- |
| `one_gpu` | gilbreth, one A100 of 40 GB | small scan, fuel nozzle |
| `four_gpus` | gilbreth, four A100 of 40 GB | half-size scan, fuel nozzle |
| `one_large_gpu` | gautschi, one H100 of 80 GB | small scan, fuel nozzle, half-size scan |
| `ornl_comparison` | gautschi, four H100 of 80 GB | ORNL comparison scan |

## Results

### One A100 of 40 GB (gilbreth, job 13877502, 2027-01-01, torch 2.14.1)

The table gives the mean of seeds 1 and 2 after 15 iterations.  The run of seed 0 also compiled the kernels: it took 371 s on the
fuel nozzle and 11.7 s on the small scan.

| Scan | Seconds | Seconds per iteration | Projection work | GPU memory, allocated | GPU memory, reserved | Host memory | Error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Small | 5.3 | 0.35 | 16.53 | 0.1 GiB | 0.1 GiB | 1.1 GiB | 0.0030 |
| Fuel nozzle | 294 | 18.1 | 16.50 | 23.8 GiB | 35.5 GiB | 38.3 GiB | 0.0281 |

| Step, fuel nozzle | Seconds | GPU memory, allocated | GPU memory, reserved |
| --- | --- | --- | --- |
| FDK | 5.8 | 20.6 GiB | 22.6 GiB |
| Scaling and error sinogram | 6.8 | 22.3 GiB | 31.3 GiB |
| Hessian diagonal | 5.6 | 21.1 GiB | 31.3 GiB |
| One iteration | 18.1 | 23.8 GiB | 35.5 GiB |

| Error after iteration | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 15 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Small | 0.1548 | 0.1156 | 0.0792 | 0.0583 | 0.0438 | 0.0331 | 0.0190 | 0.0110 | 0.0029 |
| Fuel nozzle | 0.0748 | 0.0609 | 0.0393 | 0.0269 | 0.0230 | 0.0221 | 0.0231 | 0.0248 | 0.0281 |

- **Seeds.**  The three seeds differ by at most 0.0002 on the fuel nozzle.  They agree with the runs of November 2026 within 0.0003.
- **Error of the fuel nozzle.**  It is smallest after iteration 6 and then rises slowly.  After 15 iterations, about 99% of
  the squared error is in slices 936 to 1015, where the nozzle extends past the detector.  In slices 248 to 823, the error
  is at most 0.0006.  Investigation C measured this (`coarse_start/run_starts.md`).  The errors of the
  fuel nozzle on this page therefore mostly describe one end of it.  To compare two methods, use the error in slices 248 to 823, or the
  difference from the image of today's `recon` at the same iteration.
- **Reserved memory.**  torch reserved 50% more than the arrays needed.  It keeps freed blocks while the GPU has room, and it
  releases them when an allocation would fail.  The allocated memory is therefore the better measure of what a method needs.
- **Memory estimate.**  For the fuel nozzle, the package estimates 21.6, 22.8, 22.1, and 25.2 GiB for the four steps, without its
  safety margin.  These values are 2% to 6% above the allocated memory.

### Four A100 of 40 GB (gilbreth, job 13877503, 2027-01-01, torch 2.14.1)

The table gives the mean of seeds 1 and 2 after 15 iterations.  The run of seed 0 also compiled the kernels: it took 370 s on the
half-size scan and 344 s on the fuel nozzle.  The GPU memory is that of the GPU that used the most.

| Scan | Seconds | Seconds per iteration | Projection work | GPU memory, allocated | GPU memory, reserved | Host memory |
| --- | --- | --- | --- | --- | --- | --- |
| Half size | 227 | 13.9 | 16.50 | 14.7 GiB | 21.0 GiB | 36.8 GiB |
| Fuel nozzle | 152 | 9.7 | 16.50 | 7.1 GiB | 12.9 GiB | 27.0 GiB |

| Step, half-size scan | Seconds | GPU memory, allocated | GPU memory, reserved |
| --- | --- | --- | --- |
| FDK | 4.9 | 12.3 GiB | 16.9 GiB |
| Scaling and error sinogram | 4.4 | 12.1 GiB | 20.9 GiB |
| Hessian diagonal | 4.8 | 13.8 GiB | 20.9 GiB |
| One iteration | 13.9 | 14.7 GiB | 21.0 GiB |

- **Error.**  The errors on the fuel nozzle are the same as on one GPU.
- **Full-size padded example.**  It has eight times the voxels and the sinogram pixels of the half-size scan.  Eight times
  14.7 GiB is 117 GiB per GPU, which agrees with the estimate of 119 GiB in `estimate_phase_memory.md`.  The projection work is
  16 times as large.  `recon` would therefore need about 220 s per iteration on these GPUs if the arrays did fit.  This time is
  an extrapolation.
- **Speed on four GPUs.**  On the fuel nozzle, four GPUs take half the time of one GPU, and not a quarter.

### Four H100 of 80 GB (gautschi, job 21868089, 2027-01-01, torch 2.16.0)

The job reconstructed the ORNL comparison scan.  The table gives the mean of seeds 1 and 2 after 15 iterations.  The run of
seed 0 also compiled the kernels, and it took 384 s.

| Scan | Seconds | Seconds per iteration | Projection work | GPU memory, allocated | GPU memory, reserved | Host memory |
| --- | --- | --- | --- | --- | --- | --- |
| ORNL comparison scan | 267 | 16.3 | 16.50 | 23.3 GiB | 35.3 GiB | 71 GiB |

| Step | Seconds | GPU memory, allocated | GPU memory, reserved |
| --- | --- | --- | --- |
| FDK | 4.8 | 22.4 GiB | 23.8 GiB |
| Scaling and error sinogram | 4.6 | 21.3 GiB | 29.9 GiB |
| Hessian diagonal | 5.3 | 19.4 GiB | 29.9 GiB |
| One iteration | 16.3 | 23.3 GiB | 35.3 GiB |

- **Comparison with the A100.**  The jobs on the two clusters use different versions of torch.  Their times therefore do not
  compare the GPUs alone.
- **Triton.**  Triton 3.9 warns that its next version, 3.10, turns off the fusion of multiplications and additions unless
  `TRITON_DEFAULT_FP_FUSION` is set.  mbirtorch does not set it.  Times and rounding can therefore change when an environment
  gets Triton 3.10.

### One H100 of 80 GB (gautschi, job 21867758, 2027-01-01, torch 2.16.0)

The table gives the mean of seeds 1 and 2 after 15 iterations.  The run of seed 0 also compiled the kernels: it took 9.4 s on the
small scan, 188 s on the fuel nozzle, and 351 s on the half-size scan.

| Scan | Seconds | Seconds per iteration | Projection work | GPU memory, allocated | GPU memory, reserved | Host memory | Error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Small | 4.5 | 0.30 | 16.53 | 0.1 GiB | 0.1 GiB | 1.2 GiB | 0.0030 |
| Fuel nozzle | 142 | 8.7 | 16.50 | 23.8 GiB | 35.5 GiB | 38.1 GiB | 0.0281 |
| Half size | 299 | 18.0 | 16.50 | 53.6 GiB | 67.0 GiB | 60.1 GiB | not measured |

| Step, half-size scan | Seconds | GPU memory, allocated | GPU memory, reserved |
| --- | --- | --- | --- |
| FDK | 6.9 | 44.7 GiB | 46.7 GiB |
| Scaling and error sinogram | 7.2 | 47.6 GiB | 67.0 GiB |
| Hessian diagonal | 8.8 | 51.1 GiB | 67.0 GiB |
| One iteration | 18.0 | 53.6 GiB | 67.0 GiB |

- **Error.**  The errors on the small scan and the fuel nozzle are the same as on the A100.
- **Memory.**  The fuel nozzle needs the same GPU memory as on the A100.
