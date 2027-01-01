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
not count.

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

No baseline has run yet.
