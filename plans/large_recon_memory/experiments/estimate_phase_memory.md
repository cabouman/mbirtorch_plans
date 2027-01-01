# Memory estimate of each step of a large reconstruction

`estimate_phase_memory.py` asks mbirtorch for its memory estimate of the example in Section 1 of `plan.md`.  It lists the
steps of `recon`, and it also gives the values for 128 subsets only and for `recon_fdk` as a separate call.  It needs no GPU and
runs in less than a minute:

```
python plans/large_recon_memory/experiments/estimate_phase_memory.py
```

The results of 2027-01-01 are for mbirtorch prerelease 2cce2e0.  They are estimates and not measurements.  They are in GiB per
GPU and do not include the package's safety margin of 15%.

| Step | Padded, 4 GPUs | Not padded, 4 GPUs | Padded, 1 GPU | Not padded, 1 GPU |
| --- | --- | --- | --- | --- |
| The four arrays | 80.4 | 47.5 | 321.8 | 189.9 |
| FDK | 89.4 | 50.6 | 355.2 | 200.1 |
| Scaling and error sinogram | 108.3 | 61.3 | 377.9 | 215.2 |
| Hessian diagonal | 101.9 | 62.0 | 405.3 | 245.8 |
| Iterations | 119.2 | 73.4 | 468.4 | 288.3 |
| Statistics | 81.3 | 48.3 | 322.6 | 190.7 |
| Iterations, 128 subsets only | 114.1 | 65.2 | 382.4 | 219.4 |
| `recon_fdk` as a separate call | 61.0 | 37.6 | 243.8 | 150.2 |

The distances of the ORNL scan are not known.  The script assumes that half of the detector width is 0.10 times the distance
from the source to the detector.
