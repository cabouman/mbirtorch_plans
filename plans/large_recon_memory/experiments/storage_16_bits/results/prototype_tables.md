# Results by step of job 13883723 (one A100 of 40 GB, 2027-01-01)

`../recon_16_bits.md` describes the variants and the conclusions.  Memory is the largest allocated GPU memory of each step.

## Fuel nozzle, seed 1

| Step | `recon` | `int16` | `int16_log8_coarse` | `float32` |
| --- | --- | --- | --- | --- |
| FDK | 6.0 s, 20.6 GiB | 7.5 s, 7.6 GiB | 8.3 s, 7.6 GiB | 6.8 s, 9.6 GiB |
| Scaling and error sinogram | 6.8 s, 22.3 GiB | 9.1 s, 12.7 GiB | 13.7 s, 11.6 GiB | 9.0 s, 19.1 GiB |
| Hessian diagonal | 5.6 s, 21.1 GiB | 6.0 s, 11.2 GiB | 2.4 s, 9.2 GiB | 5.8 s, 18.7 GiB |
| Iteration 1 (4 subsets) | 13.5 s, 23.8 GiB | 14.4 s, 15.5 GiB | 14.0 s, 13.4 GiB | 13.8 s, 25.4 GiB |
| Iteration 2 (16 subsets) | 13.9 s, 22.3 GiB | 14.3 s, 15.5 GiB | 14.4 s, 13.4 GiB | 14.3 s, 23.5 GiB |
| Iteration 3 (64 subsets) | 16.1 s, 21.9 GiB | 16.5 s, 15.5 GiB | 17.1 s, 13.4 GiB | 17.2 s, 23.0 GiB |
| Later iterations (128 subsets) | 18.9 s, 21.9 GiB | 19.5 s, 15.5 GiB | 20.4 s, 13.4 GiB | 21.0 s, 23.0 GiB |

| Stage of the last iteration, seconds | `int16` | `int16_log8_coarse` | `float32` |
| --- | --- | --- | --- |
| Back projection with the weighted error sinogram | 7.9 | 7.9 | 8.4 |
| Prior | 0.3 | 0.4 | 0.3 |
| Forward projection and line search | 9.9 | 10.8 | 10.1 |
| Update of the error sinogram | 1.1 | 1.1 | 2.1 |
| Update of the reconstruction | 0.1 | 0.1 | 0.1 |

| Error after iteration | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 15 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `recon` | 0.07481 | 0.06091 | 0.03914 | 0.02684 | 0.02297 | 0.02209 | 0.02304 | 0.02479 | 0.02814 |
| `int16` | 0.07481 | 0.06091 | 0.03914 | 0.02684 | 0.02297 | 0.02209 | 0.02304 | 0.02479 | 0.02814 |
| `int16_log8_coarse` | 0.07481 | 0.06091 | 0.03915 | 0.02685 | 0.02299 | 0.02211 | 0.02306 | 0.02482 | 0.02816 |

## Half-size scan, seed 0

| Step | `int16` | `int16_log8_coarse` | `int16`, blocks of 0.25 GiB |
| --- | --- | --- | --- |
| FDK | 13.6 s, 16.6 GiB | 13.7 s, 16.6 GiB | 15.6 s, 16.6 GiB |
| Scaling and error sinogram | 19.6 s, 23.9 GiB | 20.2 s, 22.1 GiB | 23.5 s, 22.0 GiB |
| Hessian diagonal | 13.6 s, 24.1 GiB | 5.2 s, 17.5 GiB | 14.1 s, 23.5 GiB |
| Iteration 1 (4 subsets) | 60.7 s, 31.6 GiB | 41.6 s, 23.9 GiB | 72.2 s, 30.4 GiB |
| Iteration 2 (16 subsets) | 39.7 s, 29.0 GiB | 35.3 s, 22.4 GiB | 36.8 s, 26.7 GiB |
| Iteration 3 (64 subsets) | 39.3 s, 29.0 GiB | 39.0 s, 22.4 GiB | 42.1 s, 26.7 GiB |
| Later iterations (128 subsets) | 45.9 s, 29.0 GiB | 45.4 s, 22.4 GiB | 50.8 s, 26.7 GiB |

Iteration 1 includes the compilation of some functions.  A run with blocks of 4 GiB ran out of memory in the statistics after an
iteration.
