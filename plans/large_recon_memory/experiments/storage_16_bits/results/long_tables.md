# Results of job 13890587 (fuel nozzle, 40 iterations, one A100 of 40 GB, 2027-01-02)

`../recon_16_bits.md` describes the variants and the conclusions.  The error is the RMS difference from the converged reference.  The
difference is the RMS difference from the image of `recon` with seed 0 after the same number of iterations.  Both are relative to the RMS
of the image, in units of 0.00001.

## Slices 248 to 823

| Error after iteration | 6 | 10 | 15 | 20 | 22 | 25 | 30 | 32 | 35 | 40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `recon`, seed 0 | 610.8 | 124.4 | 31.2 | 19.7 | 19.0 | 18.9 | 19.4 | 19.7 | 20.0 | 20.4 |
| `recon`, seed 1 | 607.1 | 123.6 | 31.1 | 19.7 | 19.0 | 18.9 | 19.5 | 19.7 | 20.0 | 20.4 |
| `int16` | 610.8 | 123.7 | 38.2 | 63.5 | 75.6 | 92.5 | 117.7 | 127.1 | 140.6 | 161.7 |
| `int16_coarse` | 610.9 | 123.7 | 38.2 | 63.5 | 75.6 | 92.5 | 117.8 | 127.2 | 140.6 | 161.8 |
| `int16_error_only` | 610.8 | 123.7 | 38.1 | 63.5 | 75.6 | 92.5 | 117.9 | 127.3 | 140.8 | 162.0 |
| `int16_new_error` | 610.8 | 123.7 | 31.7 | 52.1 | 27.4 | 36.7 | 69.7 | 29.3 | 52.2 | 108.0 |

| Difference after iteration | 6 | 15 | 25 | 40 |
| --- | --- | --- | --- | --- |
| `recon`, seed 1 | 475.5 | 19.0 | 2.3 | 0.7 |
| `int16` | 3.0 | 30.8 | 91.3 | 160.4 |
| `int16_coarse` | 3.7 | 30.8 | 91.3 | 160.4 |
| `int16_error_only` | 2.5 | 30.7 | 91.4 | 160.7 |
| `int16_new_error` | 3.0 | 20.6 | 31.5 | 106.1 |

## Whole object

| Difference after iteration | 6 | 15 | 25 | 40 | Error after 40 iterations |
| --- | --- | --- | --- | --- | --- |
| `recon`, seed 0 | | | | | 2928.1 |
| `recon`, seed 1 | 822.8 | 67.9 | 33.0 | 20.6 | 2928.0 |
| `int16` | 3.1 | 26.0 | 76.4 | 134.1 | 2931.6 |
| `int16_coarse` | 4.3 | 26.0 | 76.4 | 134.2 | 2931.5 |
| `int16_error_only` | 2.5 | 25.9 | 76.5 | 134.4 | 2931.6 |
| `int16_new_error` | 3.1 | 17.4 | 27.6 | 94.9 | 2929.7 |

## Memory and time

The time of an iteration is the median of iterations 21 to 40.

| Run | GPU memory, allocated | GPU memory, reserved | Seconds of an iteration | Projection work |
| --- | --- | --- | --- | --- |
| `recon`, seed 0 | 23.8 GiB | 35.7 GiB | 18.96 | 41.51 |
| `recon`, seed 1 | 23.8 GiB | 35.5 GiB | 18.92 | 41.51 |
| `int16` | 15.5 GiB | 20.5 GiB | 19.55 | 41.51 |
| `int16_new_error` | 15.5 GiB | 20.5 GiB | 19.55 | 43.01 |
| `int16_coarse` | 13.4 GiB | 18.2 GiB | 19.63 | 41.17 |
| `int16_error_only` | 23.4 GiB | 29.4 GiB | 19.82 | 41.51 |
