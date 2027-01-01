# Memory estimate of each step of a large reconstruction

`estimate_phase_memory.py` asks mbirtorch for its memory estimate of the example in Section 1 of `plan.md`.  It compares the
default schedule of subset counts with 128 subsets only.  It needs no GPU and runs in less than a minute:

```
python plans/large_recon_memory/experiments/estimate_phase_memory.py
```

The results of 2027-01-01 are for mbirtorch prerelease 2cce2e0.  They are estimates and not measurements.  They are in GiB per
GPU and do not include the package's safety margin of 15%.

| Case | GPUs | Four arrays | Before the iterations | Iterations, default schedule | Iterations, 128 subsets only |
| --- | --- | --- | --- | --- | --- |
| Padded | 4 | 80.4 | 108.3 | 119.2 | 114.1 |
| Not padded | 4 | 47.5 | 62.0 | 73.4 | 65.2 |
| Padded | 1 | 321.8 | 405.3 | 468.4 | 382.4 |
| Not padded | 1 | 189.9 | 245.8 | 288.3 | 219.4 |

The distances of the ORNL scan are not known.  The script assumes that half of the detector width is 0.10 times the distance
from the source to the detector.
