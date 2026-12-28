# Early stops of recon_plastic_metal

Output of `early_stops.py` for the ten noisy cases, with mbirtorch 0.2.1 on 2026-12-28.  The rows of
`no_correction` come from a second call of the script, with the argument `no_correction:mar`.

## rods 200kV_Cu0.9mm 1e5

| arm | weights | stop threshold (%) | iterations per pass | artifact, all (%) | error vs truth (%) |
|---|---|---|---|---|---|
| ideal | transmission_root | 0.2 | 12, 1, 1 | - | 8.60 |
| otsu | transmission_root | 0.2 | 12, 5, 5 | 3.62 | 8.68 |
| true_values | transmission_root | 0.2 | 13, 1, 1 | 3.28 | 9.38 |
| ideal | mar | 0.2 | 15, 1, 1 | - | 6.40 |
| otsu | mar | 0.2 | 15, 1, 1 | 0.37 | 6.33 |
| no_correction | mar | 0.2 | 15, 1, 1 | - | 6.36 |
| ideal | transmission_root | 0.0 | 15, 15, 15 | - | 8.52 |
| otsu | transmission_root | 0.0 | 15, 15, 15 | 3.51 | 8.59 |
| true_values | transmission_root | 0.0 | 15, 15, 15 | 3.27 | 9.29 |
| ideal | mar | 0.0 | 15, 15, 15 | - | 5.76 |
| otsu | mar | 0.0 | 15, 15, 15 | 0.40 | 5.69 |
| no_correction | mar | 0.0 | 15, 15, 15 | - | 5.72 |

The ideal sinogram with the weights of gen_weights_mar, reconstructed by recon:

| start image | passes | iterations | error vs truth (%) |
|---|---|---|---|
| direct reconstruction of the measured sinogram | 3, each continuing the partition sequence | 19 | 6.22 |
| direct reconstruction of the measured sinogram | 1 | 18 | 6.27 |
| direct reconstruction of the ideal sinogram | 1 | 16 | 5.57 |

## rods 150kV_Al1mm 1e5

| arm | weights | stop threshold (%) | iterations per pass | artifact, all (%) | error vs truth (%) |
|---|---|---|---|---|---|
| ideal | transmission_root | 0.2 | 15, 1, 1 | - | 12.13 |
| otsu | transmission_root | 0.2 | 15, 6, 5 | 6.80 | 13.17 |
| true_values | transmission_root | 0.2 | 15, 1, 5 | 6.59 | 14.35 |
| ideal | mar | 0.2 | 15, 1, 1 | - | 9.68 |
| otsu | mar | 0.2 | 15, 1, 1 | 0.66 | 9.43 |
| no_correction | mar | 0.2 | 15, 1, 1 | - | 9.57 |
| ideal | transmission_root | 0.0 | 15, 15, 15 | - | 12.03 |
| otsu | transmission_root | 0.0 | 15, 15, 15 | 6.75 | 12.95 |
| true_values | transmission_root | 0.0 | 15, 15, 15 | 6.66 | 14.29 |
| ideal | mar | 0.0 | 15, 15, 15 | - | 7.88 |
| otsu | mar | 0.0 | 15, 15, 15 | 0.71 | 7.62 |
| no_correction | mar | 0.0 | 15, 15, 15 | - | 7.75 |

The ideal sinogram with the weights of gen_weights_mar, reconstructed by recon:

| start image | passes | iterations | error vs truth (%) |
|---|---|---|---|
| direct reconstruction of the measured sinogram | 3, each continuing the partition sequence | 28 | 8.51 |
| direct reconstruction of the measured sinogram | 1 | 27 | 8.56 |
| direct reconstruction of the ideal sinogram | 1 | 21 | 7.32 |

## wires 200kV_Cu0.9mm 1e5

| arm | weights | stop threshold (%) | iterations per pass | artifact, all (%) | error vs truth (%) |
|---|---|---|---|---|---|
| ideal | transmission_root | 0.2 | 15, 1, 1 | - | 16.34 |
| otsu | transmission_root | 0.2 | 15, 6, 5 | 3.85 | 17.10 |
| true_values | transmission_root | 0.2 | 15, 1, 1 | 2.60 | 16.90 |
| ideal | mar | 0.2 | 15, 1, 1 | - | 5.39 |
| otsu | mar | 0.2 | 14, 1, 1 | 0.37 | 5.41 |
| no_correction | mar | 0.2 | 15, 1, 1 | - | 5.39 |
| ideal | transmission_root | 0.0 | 15, 15, 15 | - | 16.66 |
| otsu | transmission_root | 0.0 | 15, 15, 15 | 3.68 | 17.31 |
| true_values | transmission_root | 0.0 | 15, 15, 15 | 2.65 | 17.22 |
| ideal | mar | 0.0 | 15, 15, 15 | - | 5.45 |
| otsu | mar | 0.0 | 15, 15, 15 | 0.83 | 5.38 |
| no_correction | mar | 0.0 | 15, 15, 15 | - | 5.45 |

The ideal sinogram with the weights of gen_weights_mar, reconstructed by recon:

| start image | passes | iterations | error vs truth (%) |
|---|---|---|---|
| direct reconstruction of the measured sinogram | 3, each continuing the partition sequence | 17 | 5.40 |
| direct reconstruction of the measured sinogram | 1 | 15 | 5.39 |
| direct reconstruction of the ideal sinogram | 1 | 14 | 5.38 |

## wires 150kV_Al1mm 1e5

| arm | weights | stop threshold (%) | iterations per pass | artifact, all (%) | error vs truth (%) |
|---|---|---|---|---|---|
| ideal | transmission_root | 0.2 | 15, 1, 6 | - | 27.04 |
| otsu | transmission_root | 0.2 | 15, 8, 7 | 8.34 | 29.17 |
| true_values | transmission_root | 0.2 | 15, 1, 6 | 7.47 | 28.88 |
| ideal | mar | 0.2 | 15, 1, 1 | - | 7.21 |
| otsu | mar | 0.2 | 15, 1, 1 | 0.52 | 7.14 |
| no_correction | mar | 0.2 | 15, 1, 1 | - | 7.18 |
| ideal | transmission_root | 0.0 | 15, 15, 15 | - | 27.33 |
| otsu | transmission_root | 0.0 | 15, 15, 15 | 8.45 | 29.28 |
| true_values | transmission_root | 0.0 | 15, 15, 15 | 7.58 | 29.20 |
| ideal | mar | 0.0 | 15, 15, 15 | - | 7.05 |
| otsu | mar | 0.0 | 15, 15, 15 | 0.27 | 7.06 |
| no_correction | mar | 0.0 | 15, 15, 15 | - | 7.03 |

The ideal sinogram with the weights of gen_weights_mar, reconstructed by recon:

| start image | passes | iterations | error vs truth (%) |
|---|---|---|---|
| direct reconstruction of the measured sinogram | 3, each continuing the partition sequence | 22 | 7.07 |
| direct reconstruction of the measured sinogram | 1 | 21 | 7.08 |
| direct reconstruction of the ideal sinogram | 1 | 20 | 7.07 |

## two_metals 200kV_Cu0.9mm 1e5

| arm | weights | stop threshold (%) | iterations per pass | artifact, all (%) | error vs truth (%) |
|---|---|---|---|---|---|
| ideal | transmission_root | 0.2 | 10, 1, 1 | - | 7.11 |
| otsu | transmission_root | 0.2 | 10, 1, 1 | 1.38 | 7.36 |
| true_values | transmission_root | 0.2 | 11, 1, 1 | 1.42 | 7.19 |
| ideal | mar | 0.2 | 11, 1, 1 | - | 5.15 |
| otsu | mar | 0.2 | 11, 1, 1 | 0.49 | 5.21 |
| no_correction | mar | 0.2 | 11, 1, 1 | - | 5.13 |
| ideal | transmission_root | 0.0 | 15, 15, 15 | - | 7.34 |
| otsu | transmission_root | 0.0 | 15, 15, 15 | 1.39 | 7.41 |
| true_values | transmission_root | 0.0 | 15, 15, 15 | 1.36 | 7.41 |
| ideal | mar | 0.0 | 15, 15, 15 | - | 5.22 |
| otsu | mar | 0.0 | 15, 15, 15 | 0.78 | 5.27 |
| no_correction | mar | 0.0 | 15, 15, 15 | - | 5.21 |

The ideal sinogram with the weights of gen_weights_mar, reconstructed by recon:

| start image | passes | iterations | error vs truth (%) |
|---|---|---|---|
| direct reconstruction of the measured sinogram | 3, each continuing the partition sequence | 13 | 5.16 |
| direct reconstruction of the measured sinogram | 1 | 11 | 5.14 |
| direct reconstruction of the ideal sinogram | 1 | 11 | 5.13 |

## two_metals 150kV_Al1mm 1e5

| arm | weights | stop threshold (%) | iterations per pass | artifact, all (%) | error vs truth (%) |
|---|---|---|---|---|---|
| ideal | transmission_root | 0.2 | 13, 1, 1 | - | 10.47 |
| otsu | transmission_root | 0.2 | 13, 1, 1 | 3.28 | 11.32 |
| true_values | transmission_root | 0.2 | 13, 1, 1 | 3.21 | 10.84 |
| ideal | mar | 0.2 | 15, 1, 1 | - | 7.04 |
| otsu | mar | 0.2 | 14, 1, 1 | 0.75 | 6.99 |
| no_correction | mar | 0.2 | 14, 1, 1 | - | 6.97 |
| ideal | transmission_root | 0.0 | 15, 15, 15 | - | 10.71 |
| otsu | transmission_root | 0.0 | 15, 15, 15 | 3.55 | 11.53 |
| true_values | transmission_root | 0.0 | 15, 15, 15 | 3.30 | 11.28 |
| ideal | mar | 0.0 | 15, 15, 15 | - | 7.02 |
| otsu | mar | 0.0 | 15, 15, 15 | 1.10 | 7.01 |
| no_correction | mar | 0.0 | 15, 15, 15 | - | 6.98 |

The ideal sinogram with the weights of gen_weights_mar, reconstructed by recon:

| start image | passes | iterations | error vs truth (%) |
|---|---|---|---|
| direct reconstruction of the measured sinogram | 3, each continuing the partition sequence | 17 | 7.03 |
| direct reconstruction of the measured sinogram | 1 | 15 | 7.04 |
| direct reconstruction of the ideal sinogram | 1 | 13 | 6.95 |

## large_metal 200kV_Cu0.9mm 1e5

| arm | weights | stop threshold (%) | iterations per pass | artifact, all (%) | error vs truth (%) |
|---|---|---|---|---|---|
| ideal | transmission_root | 0.2 | 12, 1, 1 | - | 9.53 |
| otsu | transmission_root | 0.2 | 13, 5, 5 | 4.97 | 10.32 |
| true_values | transmission_root | 0.2 | 13, 1, 5 | 4.82 | 11.11 |
| ideal | mar | 0.2 | 15, 1, 1 | - | 7.89 |
| otsu | mar | 0.2 | 15, 1, 1 | 0.48 | 7.84 |
| no_correction | mar | 0.2 | 15, 1, 1 | - | 7.90 |
| ideal | transmission_root | 0.0 | 15, 15, 15 | - | 9.15 |
| otsu | transmission_root | 0.0 | 15, 15, 15 | 4.87 | 10.05 |
| true_values | transmission_root | 0.0 | 15, 15, 15 | 4.86 | 10.87 |
| ideal | mar | 0.0 | 15, 15, 15 | - | 6.93 |
| otsu | mar | 0.0 | 15, 15, 15 | 0.51 | 6.86 |
| no_correction | mar | 0.0 | 15, 15, 15 | - | 6.96 |

The ideal sinogram with the weights of gen_weights_mar, reconstructed by recon:

| start image | passes | iterations | error vs truth (%) |
|---|---|---|---|
| direct reconstruction of the measured sinogram | 3, each continuing the partition sequence | 24 | 7.39 |
| direct reconstruction of the measured sinogram | 1 | 23 | 7.43 |
| direct reconstruction of the ideal sinogram | 1 | 18 | 6.20 |

## large_metal 150kV_Al1mm 1e5

| arm | weights | stop threshold (%) | iterations per pass | artifact, all (%) | error vs truth (%) |
|---|---|---|---|---|---|
| ideal | transmission_root | 0.2 | 14, 1, 1 | - | 12.51 |
| otsu | transmission_root | 0.2 | 15, 6, 5 | 9.95 | 16.00 |
| true_values | transmission_root | 0.2 | 15, 1, 5 | 10.24 | 17.44 |
| ideal | mar | 0.2 | 15, 1, 1 | - | 11.25 |
| otsu | mar | 0.2 | 15, 1, 1 | 0.87 | 10.99 |
| no_correction | mar | 0.2 | 15, 1, 1 | - | 11.16 |
| ideal | transmission_root | 0.0 | 15, 15, 15 | - | 12.01 |
| otsu | transmission_root | 0.0 | 15, 15, 15 | 9.93 | 15.57 |
| true_values | transmission_root | 0.0 | 15, 15, 15 | 10.53 | 17.20 |
| ideal | mar | 0.0 | 15, 15, 15 | - | 9.15 |
| otsu | mar | 0.0 | 15, 15, 15 | 0.83 | 8.91 |
| no_correction | mar | 0.0 | 15, 15, 15 | - | 9.06 |

The ideal sinogram with the weights of gen_weights_mar, reconstructed by recon:

| start image | passes | iterations | error vs truth (%) |
|---|---|---|---|
| direct reconstruction of the measured sinogram | 3, each continuing the partition sequence | 34 | 9.48 |
| direct reconstruction of the measured sinogram | 1 | 34 | 9.47 |
| direct reconstruction of the ideal sinogram | 1 | 24 | 7.92 |

## iron_aluminum 200kV_Cu0.9mm 1e5

| arm | weights | stop threshold (%) | iterations per pass | artifact, all (%) | error vs truth (%) |
|---|---|---|---|---|---|
| ideal | transmission_root | 0.2 | 10, 1, 1 | - | 9.03 |
| otsu | transmission_root | 0.2 | 11, 6, 5 | 3.70 | 9.51 |
| true_values | transmission_root | 0.2 | 11, 1, 1 | 3.75 | 10.28 |
| ideal | mar | 0.2 | 15, 1, 1 | - | 6.28 |
| otsu | mar | 0.2 | 15, 7, 6 | 1.32 | 6.31 |
| no_correction | mar | 0.2 | 15, 1, 1 | - | 6.21 |
| ideal | transmission_root | 0.0 | 15, 15, 15 | - | 8.58 |
| otsu | transmission_root | 0.0 | 15, 15, 15 | 3.60 | 9.58 |
| true_values | transmission_root | 0.0 | 15, 15, 15 | 3.71 | 9.76 |
| ideal | mar | 0.0 | 15, 15, 15 | - | 6.36 |
| otsu | mar | 0.0 | 15, 15, 15 | 0.66 | 6.33 |
| no_correction | mar | 0.0 | 15, 15, 15 | - | 6.30 |

The ideal sinogram with the weights of gen_weights_mar, reconstructed by recon:

| start image | passes | iterations | error vs truth (%) |
|---|---|---|---|
| direct reconstruction of the measured sinogram | 3, each continuing the partition sequence | 19 | 6.27 |
| direct reconstruction of the measured sinogram | 1 | 18 | 6.27 |
| direct reconstruction of the ideal sinogram | 1 | 15 | 6.11 |

## iron_aluminum 150kV_Al1mm 1e5

| arm | weights | stop threshold (%) | iterations per pass | artifact, all (%) | error vs truth (%) |
|---|---|---|---|---|---|
| ideal | transmission_root | 0.2 | 14, 1, 1 | - | 11.86 |
| otsu | transmission_root | 0.2 | 13, 7, 5 | 9.22 | 13.82 |
| true_values | transmission_root | 0.2 | 13, 1, 1 | 8.32 | 15.41 |
| ideal | mar | 0.2 | 15, 1, 1 | - | 8.96 |
| otsu | mar | 0.2 | 15, 11, 6 | 4.27 | 8.29 |
| no_correction | mar | 0.2 | 15, 1, 1 | - | 8.47 |
| ideal | transmission_root | 0.0 | 15, 15, 15 | - | 11.36 |
| otsu | transmission_root | 0.0 | 15, 15, 15 | 9.22 | 13.27 |
| true_values | transmission_root | 0.0 | 15, 15, 15 | 8.35 | 14.90 |
| ideal | mar | 0.0 | 15, 15, 15 | - | 8.36 |
| otsu | mar | 0.0 | 15, 15, 15 | 3.75 | 8.56 |
| no_correction | mar | 0.0 | 15, 15, 15 | - | 8.15 |

The ideal sinogram with the weights of gen_weights_mar, reconstructed by recon:

| start image | passes | iterations | error vs truth (%) |
|---|---|---|---|
| direct reconstruction of the measured sinogram | 3, each continuing the partition sequence | 26 | 8.50 |
| direct reconstruction of the measured sinogram | 1 | 25 | 8.51 |
| direct reconstruction of the ideal sinogram | 1 | 19 | 7.98 |
