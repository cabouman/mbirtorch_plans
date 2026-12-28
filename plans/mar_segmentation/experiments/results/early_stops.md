# Early stops of recon_plastic_metal

Output of `early_stops.py`.

## large_metal 150kV_Al1mm 1e5

| arm | weights | stop threshold (%) | iterations per pass | artifact, all (%) | error vs truth (%) |
|---|---|---|---|---|---|
| ideal | transmission_root | 0.2 | 14, 1, 1 | - | 12.51 |
| otsu | transmission_root | 0.2 | 15, 6, 5 | 9.95 | 16.00 |
| true_values | transmission_root | 0.2 | 15, 1, 5 | 10.24 | 17.44 |
| ideal | mar | 0.2 | 15, 1, 1 | - | 11.25 |
| otsu | mar | 0.2 | 15, 1, 1 | 0.87 | 10.99 |
| ideal | transmission_root | 0.0 | 15, 15, 15 | - | 12.01 |
| otsu | transmission_root | 0.0 | 15, 15, 15 | 9.93 | 15.57 |
| true_values | transmission_root | 0.0 | 15, 15, 15 | 10.53 | 17.20 |
| ideal | mar | 0.0 | 15, 15, 15 | - | 9.15 |
| otsu | mar | 0.0 | 15, 15, 15 | 0.83 | 8.91 |

The ideal sinogram with the weights of gen_weights_mar, reconstructed by recon:

| start image | passes | iterations | error vs truth (%) |
|---|---|---|---|
| direct reconstruction of the measured sinogram | 3, each continuing the partition sequence | 34 | 9.48 |
| direct reconstruction of the measured sinogram | 1 | 34 | 9.47 |
| direct reconstruction of the ideal sinogram | 1 | 24 | 7.92 |
