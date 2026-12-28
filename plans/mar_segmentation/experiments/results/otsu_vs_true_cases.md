# Each case of otsu_vs_true.py

Output of `measure_otsu_vs_true.py`.

## iron_aluminum_150kV_Al1mm_1e5

Evaluation voxels: all 40198, near 5806, far 34392, streaks 5943; slices [2, 3, 4, 5].

Otsu segmentation in each pass of the otsu arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | Dice metal 2 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.51, 2.23, 8.75 | 0.987 | 0.844 | 0.999 | 169 | 24 | 10 | 0 | 1641 | 0.5 | 481 | 84 |
| 2 | 0.53, 7.42, 16.66 | 0.978 | 0.000 | 0.335 | 1 | 0 | 146 | 411 | 1641 | 14.3 | 405 | 230 |
| 3 | 0.55, 7.28, 16.21 | 0.980 | 0.000 | 0.345 | 0 | 0 | 149 | 411 | 1641 | 14.4 | 380 | 166 |

Segmentation with the best global thresholds in each pass of the best_thresholds arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | Dice metal 2 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.42, 2.43, 8.96 | 0.989 | 0.856 | 0.999 | 149 | 8 | 23 | 0 | 1641 | 0.8 | 344 | 161 |
| 2 | 0.29, 2.47, 7.81 | 0.990 | 0.921 | 0.998 | 66 | 6 | 16 | 0 | 1641 | 1.4 | 200 | 143 |
| 3 | 0.32, 2.30, 7.63 | 0.991 | 0.921 | 0.998 | 66 | 7 | 15 | 0 | 1641 | 1.4 | 186 | 123 |

Otsu's segmentation of the first reconstruction and of three volumes without beam hardening:

| volume | Dice metal 1 | Dice metal 2 | false metal | false metal beyond 2 voxels | missed metal | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|
| direct, measured sinogram | 0.844 | 0.999 | 193 | 14 | 10 | 0.5 | 481 | 84 |
| direct, ideal sinogram | 0.852 | 0.986 | 148 | 0 | 10 | 0.6 | 109 | 69 |
| MBIR, ideal sinogram | 0.909 | 0.989 | 83 | 0 | 3 | 1.0 | 135 | 131 |
| true image | 0.895 | 0.989 | 104 | 0 | 1 | 0.7 | 0 | 0 |

Mean value (standard deviation) in the voxels that hold only one metal, divided by the plastic attenuation:

| metal | true value | fbp | mbir | otsu | true_soft | true_values | ideal | transmission | weights_otsu | weights_otsu_gamma10 | weights_otsu_gamma30 | otsu_mar_weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Al | 4.2 | 3.1 (0.1) | 3.2 (0.2) | 3.2 (0.2) | 3.0 (0.1) | 4.3 (0.2) | 4.3 (0.2) | 3.3 (0.2) | 3.3 (0.2) | 3.3 (0.2) | 3.3 (0.2) | 3.0 (0.1) |
| Fe | 16.5 | 14.7 (1.6) | 15.1 (2.7) | 14.8 (1.9) | 14.4 (1.7) | 16.8 (1.3) | 16.7 (0.5) | 15.1 (2.5) | 13.7 (0.7) | 13.8 (0.7) | 13.8 (0.7) | 13.5 (0.9) |

Image measures, in percent of the plastic attenuation:

| reconstruction | artifact, all (%) | artifact, near (%) | artifact, far (%) | artifact, streaks (%) | bias, near (%) | error vs truth (%) | error vs truth, edge (%) |
|---|---|---|---|---|---|---|---|
| fbp | 9.24 | 19.47 | 5.99 | 21.73 | -0.15 | 16.05 | 52.24 |
| mbir | 10.55 | 20.58 | 7.65 | 23.56 | +0.10 | 17.58 | 56.59 |
| transmission | 8.32 | 15.55 | 6.33 | 17.71 | +0.14 | 13.80 | 45.62 |
| weights_otsu | 2.20 | 4.99 | 1.22 | 4.54 | +0.34 | 8.19 | 21.22 |
| weights_otsu_gamma10 | 2.21 | 4.99 | 1.22 | 4.54 | +0.35 | 8.21 | 22.45 |
| weights_otsu_gamma30 | 2.21 | 4.99 | 1.22 | 4.54 | +0.35 | 8.21 | 22.45 |
| weights_true | 2.94 | 7.18 | 1.18 | 6.72 | +0.29 | 8.53 | 20.67 |
| otsu_mar_weights | 4.27 | 9.70 | 2.34 | 9.09 | +0.32 | 8.29 | 20.92 |
| otsu | 9.22 | 17.55 | 6.88 | 19.43 | +0.09 | 13.82 | 45.90 |
| otsu_seed1 | 9.22 | 17.58 | 6.86 | 19.46 | +0.08 | 13.92 | 46.30 |
| otsu_dilated | 9.18 | 17.83 | 6.69 | 20.34 | +0.06 | 15.93 | 54.13 |
| otsu_dilated2 | 9.22 | 18.07 | 6.66 | 20.59 | +0.13 | 16.17 | 56.24 |
| best_thresholds | 8.61 | 15.87 | 6.64 | 18.41 | -0.15 | 15.80 | 51.73 |
| otsu_metal_true_plastic | 10.39 | 19.25 | 7.98 | 21.43 | -0.09 | 16.62 | 51.56 |
| true_metal_otsu_plastic | 8.47 | 15.33 | 6.65 | 17.72 | -0.08 | 14.40 | 46.92 |
| true_binary | 8.46 | 15.48 | 6.58 | 18.04 | +0.01 | 15.01 | 49.05 |
| dilated | 8.47 | 15.47 | 6.60 | 18.06 | -0.08 | 15.85 | 51.60 |
| eroded | 12.59 | 26.27 | 8.29 | 25.58 | +0.67 | 19.26 | 71.39 |
| true_soft | 8.15 | 14.55 | 6.47 | 17.07 | -0.06 | 14.43 | 46.83 |
| true_values | 8.32 | 15.45 | 6.38 | 17.95 | -0.04 | 15.41 | 51.25 |
| ideal | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 | 11.86 | 47.54 |

## iron_aluminum_200kV_Cu0.9mm_1e5

Evaluation voxels: all 40198, near 5806, far 34392, streaks 1373; slices [2, 3, 4, 5].

Otsu segmentation in each pass of the otsu arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | Dice metal 2 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.50, 1.96, 7.57 | 0.994 | 0.842 | 1.000 | 171 | 7 | 21 | 0 | 1641 | 0.6 | 122 | 36 |
| 2 | 0.52, 6.54, 13.71 | 0.984 | 0.000 | 0.340 | 3 | 0 | 142 | 411 | 1641 | 11.7 | 123 | 174 |
| 3 | 0.50, 1.84, 7.48 | 0.994 | 0.911 | 0.994 | 85 | 3 | 6 | 0 | 1641 | 0.9 | 50 | 106 |

Segmentation with the best global thresholds in each pass of the best_thresholds arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | Dice metal 2 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.48, 1.93, 7.66 | 0.994 | 0.843 | 1.000 | 174 | 8 | 17 | 0 | 1641 | 0.5 | 108 | 36 |
| 2 | 0.34, 2.02, 6.79 | 0.994 | 0.908 | 1.000 | 86 | 6 | 17 | 0 | 1641 | 1.0 | 45 | 73 |
| 3 | 0.36, 1.94, 6.69 | 0.994 | 0.909 | 1.000 | 84 | 6 | 18 | 0 | 1641 | 1.0 | 46 | 67 |

Otsu's segmentation of the first reconstruction and of three volumes without beam hardening:

| volume | Dice metal 1 | Dice metal 2 | false metal | false metal beyond 2 voxels | missed metal | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|
| direct, measured sinogram | 0.842 | 1.000 | 178 | 3 | 21 | 0.6 | 122 | 36 |
| direct, ideal sinogram | 0.828 | 0.987 | 164 | 0 | 27 | 0.7 | 38 | 16 |
| MBIR, ideal sinogram | 0.900 | 0.993 | 98 | 1 | 8 | 0.8 | 46 | 133 |
| true image | 0.896 | 0.994 | 108 | 0 | 7 | 0.6 | 0 | 0 |

Mean value (standard deviation) in the voxels that hold only one metal, divided by the plastic attenuation:

| metal | true value | fbp | mbir | otsu | true_soft | true_values | ideal | transmission | weights_otsu | weights_otsu_gamma10 | weights_otsu_gamma30 | otsu_mar_weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Al | 2.7 | 2.5 (0.1) | 2.6 (0.1) | 2.5 (0.1) | 2.4 (0.1) | 2.7 (0.1) | 2.7 (0.1) | 2.6 (0.1) | 2.6 (0.1) | 2.6 (0.1) | 2.6 (0.1) | 2.6 (0.1) |
| Fe | 13.5 | 12.7 (0.9) | 12.9 (1.6) | 12.7 (1.3) | 12.3 (0.8) | 13.7 (0.8) | 13.6 (0.4) | 13.0 (1.6) | 12.0 (0.6) | 12.0 (0.5) | 12.0 (0.5) | 11.7 (0.8) |

Image measures, in percent of the plastic attenuation:

| reconstruction | artifact, all (%) | artifact, near (%) | artifact, far (%) | artifact, streaks (%) | bias, near (%) | error vs truth (%) | error vs truth, edge (%) |
|---|---|---|---|---|---|---|---|
| fbp | 3.99 | 8.44 | 2.55 | 16.05 | -0.04 | 9.53 | 37.39 |
| mbir | 4.78 | 9.73 | 3.28 | 18.06 | -0.01 | 11.62 | 45.35 |
| transmission | 4.17 | 8.21 | 3.00 | 15.22 | +0.04 | 10.47 | 41.14 |
| weights_otsu | 0.87 | 1.98 | 0.48 | 2.95 | +0.08 | 6.20 | 13.55 |
| weights_otsu_gamma10 | 0.88 | 1.98 | 0.49 | 2.97 | +0.08 | 6.25 | 16.32 |
| weights_otsu_gamma30 | 0.88 | 1.98 | 0.49 | 2.97 | +0.08 | 6.25 | 16.32 |
| weights_true | 1.19 | 2.84 | 0.53 | 4.51 | +0.11 | 6.44 | 14.33 |
| otsu_mar_weights | 1.32 | 2.79 | 0.86 | 4.31 | +0.12 | 6.31 | 11.80 |
| otsu | 3.70 | 6.82 | 2.86 | 11.03 | -0.17 | 9.51 | 39.17 |
| otsu_seed1 | 3.68 | 6.71 | 2.86 | 10.91 | -0.17 | 9.57 | 39.43 |
| otsu_dilated | 4.21 | 8.43 | 2.95 | 14.78 | -0.05 | 10.57 | 43.11 |
| otsu_dilated2 | 4.25 | 8.54 | 2.97 | 15.20 | -0.04 | 10.72 | 44.70 |
| best_thresholds | 3.82 | 7.02 | 2.95 | 12.36 | -0.26 | 10.62 | 43.07 |
| otsu_metal_true_plastic | 4.03 | 7.56 | 3.06 | 12.84 | -0.14 | 10.64 | 42.51 |
| true_metal_otsu_plastic | 4.01 | 7.55 | 3.02 | 11.47 | -0.12 | 9.20 | 36.52 |
| true_binary | 3.73 | 6.80 | 2.90 | 11.35 | -0.12 | 9.76 | 39.62 |
| dilated | 3.70 | 6.78 | 2.87 | 11.93 | +0.03 | 10.59 | 42.45 |
| eroded | 9.22 | 20.26 | 5.48 | 27.94 | +0.26 | 14.87 | 57.67 |
| true_soft | 3.66 | 6.55 | 2.90 | 10.19 | -0.15 | 9.27 | 37.13 |
| true_values | 3.75 | 6.90 | 2.90 | 12.38 | -0.10 | 10.28 | 41.88 |
| ideal | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 | 9.03 | 40.86 |

## large_metal_150kV_Al1mm_1e5

Evaluation voxels: all 40903, near 4992, far 35911, streaks 10497; slices [2, 3, 4, 5].

Otsu segmentation in each pass of the otsu arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.53, 7.83 | 0.981 | 0.989 | 25 | 0 | 0 | 0 | 1175 | 2.6 | 988 | 88 |
| 2 | 0.52, 7.74 | 0.985 | 0.995 | 5 | 0 | 6 | 0 | 1175 | 3.5 | 491 | 194 |
| 3 | 0.53, 7.75 | 0.987 | 0.994 | 5 | 0 | 9 | 0 | 1175 | 3.6 | 384 | 177 |

Segmentation with the best global thresholds in each pass of the best_thresholds arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.38, 9.04 | 0.984 | 0.996 | 9 | 0 | 0 | 0 | 1175 | 3.1 | 777 | 173 |
| 2 | 0.31, 7.40 | 0.991 | 0.997 | 5 | 0 | 2 | 0 | 1175 | 3.3 | 231 | 100 |
| 3 | 0.32, 6.88 | 0.993 | 0.997 | 6 | 0 | 2 | 0 | 1175 | 3.3 | 184 | 87 |

Otsu's segmentation of the first reconstruction and of three volumes without beam hardening:

| volume | Dice metal 1 | false metal | false metal beyond 2 voxels | missed metal | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|
| direct, measured sinogram | 0.989 | 25 | 0 | 0 | 2.6 | 988 | 88 |
| direct, ideal sinogram | 1.000 | 0 | 0 | 0 | 3.4 | 141 | 69 |
| MBIR, ideal sinogram | 0.997 | 0 | 0 | 6 | 3.7 | 172 | 128 |
| true image | 1.000 | 0 | 0 | 0 | 3.4 | 0 | 0 |

Mean value (standard deviation) in the voxels that hold only one metal, divided by the plastic attenuation:

| metal | true value | fbp | mbir | otsu | true_soft | true_values | ideal | transmission | weights_otsu | weights_otsu_gamma10 | weights_otsu_gamma30 | otsu_mar_weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fe | 16.6 | 15.0 (2.0) | 15.5 (3.3) | 14.7 (2.3) | 14.8 (2.1) | 17.1 (1.6) | 16.8 (0.6) | 15.6 (3.2) | 13.4 (1.0) | 13.4 (1.0) | 13.4 (1.0) | 14.2 (1.0) |

Image measures, in percent of the plastic attenuation:

| reconstruction | artifact, all (%) | artifact, near (%) | artifact, far (%) | artifact, streaks (%) | bias, near (%) | error vs truth (%) | error vs truth, edge (%) |
|---|---|---|---|---|---|---|---|
| fbp | 18.51 | 43.23 | 11.42 | 35.63 | +0.12 | 23.55 | 97.48 |
| mbir | 15.53 | 32.53 | 11.30 | 27.65 | +0.30 | 21.95 | 78.22 |
| transmission | 10.46 | 19.98 | 8.31 | 17.30 | +0.20 | 16.23 | 62.03 |
| weights_otsu | 5.25 | 12.67 | 3.02 | 10.04 | +0.46 | 9.43 | 26.42 |
| weights_otsu_gamma10 | 5.28 | 12.73 | 3.04 | 10.10 | +0.46 | 9.47 | 27.42 |
| weights_otsu_gamma30 | 5.28 | 12.73 | 3.04 | 10.10 | +0.46 | 9.47 | 27.42 |
| weights_true | 4.74 | 11.37 | 2.77 | 9.01 | +0.37 | 9.24 | 25.72 |
| otsu_mar_weights | 0.87 | 1.57 | 0.73 | 1.27 | -0.01 | 10.99 | 35.40 |
| otsu | 9.95 | 18.19 | 8.17 | 16.36 | -0.13 | 16.00 | 61.38 |
| otsu_seed1 | 9.96 | 18.22 | 8.17 | 16.36 | -0.13 | 16.01 | 61.57 |
| otsu_dilated | 9.98 | 18.61 | 8.09 | 16.62 | -0.16 | 16.65 | 65.24 |
| otsu_dilated2 | 10.13 | 19.14 | 8.12 | 16.91 | -0.19 | 16.68 | 67.96 |
| best_thresholds | 9.87 | 18.12 | 8.08 | 16.23 | -0.11 | 15.92 | 61.67 |
| otsu_metal_true_plastic | 10.19 | 18.80 | 8.31 | 16.93 | -0.12 | 16.57 | 63.42 |
| true_metal_otsu_plastic | 9.96 | 18.35 | 8.14 | 16.38 | -0.09 | 16.01 | 61.66 |
| true_binary | 10.12 | 18.77 | 8.23 | 16.77 | -0.05 | 16.38 | 62.76 |
| dilated | 10.18 | 18.94 | 8.25 | 16.98 | -0.13 | 16.97 | 65.63 |
| eroded | 16.78 | 36.34 | 11.71 | 28.16 | +0.65 | 23.33 | 90.07 |
| true_soft | 9.75 | 17.85 | 8.00 | 16.02 | -0.14 | 15.94 | 61.05 |
| true_values | 10.24 | 19.00 | 8.32 | 17.09 | -0.15 | 17.44 | 67.65 |
| ideal | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 | 12.51 | 58.47 |

## large_metal_200kV_Cu0.9mm_1e5

Evaluation voxels: all 40903, near 4992, far 35911, streaks 3973; slices [2, 3, 4, 5].

Otsu segmentation in each pass of the otsu arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.51, 6.74 | 0.991 | 0.993 | 17 | 0 | 0 | 0 | 1175 | 2.8 | 471 | 48 |
| 2 | 0.52, 6.76 | 0.992 | 0.996 | 6 | 0 | 3 | 0 | 1175 | 3.3 | 125 | 140 |
| 3 | 0.50, 6.49 | 0.994 | 0.996 | 5 | 0 | 4 | 0 | 1175 | 3.4 | 71 | 118 |

Segmentation with the best global thresholds in each pass of the best_thresholds arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.39, 7.73 | 0.992 | 0.998 | 4 | 0 | 0 | 0 | 1175 | 3.3 | 309 | 139 |
| 2 | 0.34, 6.25 | 0.996 | 0.998 | 5 | 0 | 0 | 0 | 1175 | 3.2 | 24 | 56 |
| 3 | 0.35, 5.85 | 0.997 | 0.997 | 6 | 0 | 0 | 0 | 1175 | 3.2 | 19 | 54 |

Otsu's segmentation of the first reconstruction and of three volumes without beam hardening:

| volume | Dice metal 1 | false metal | false metal beyond 2 voxels | missed metal | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|
| direct, measured sinogram | 0.993 | 17 | 0 | 0 | 2.8 | 471 | 48 |
| direct, ideal sinogram | 1.000 | 1 | 0 | 0 | 3.4 | 38 | 26 |
| MBIR, ideal sinogram | 0.998 | 0 | 0 | 4 | 3.6 | 38 | 120 |
| true image | 1.000 | 0 | 0 | 0 | 3.4 | 0 | 0 |

Mean value (standard deviation) in the voxels that hold only one metal, divided by the plastic attenuation:

| metal | true value | fbp | mbir | otsu | true_soft | true_values | ideal | transmission | weights_otsu | weights_otsu_gamma10 | weights_otsu_gamma30 | otsu_mar_weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fe | 13.5 | 12.8 (1.1) | 13.1 (1.8) | 12.4 (1.2) | 12.4 (1.1) | 13.8 (0.9) | 13.7 (0.5) | 13.1 (1.8) | 11.8 (0.7) | 11.7 (0.8) | 11.7 (0.8) | 12.1 (0.6) |

Image measures, in percent of the plastic attenuation:

| reconstruction | artifact, all (%) | artifact, near (%) | artifact, far (%) | artifact, streaks (%) | bias, near (%) | error vs truth (%) | error vs truth, edge (%) |
|---|---|---|---|---|---|---|---|
| fbp | 9.95 | 23.74 | 5.88 | 30.19 | +0.08 | 13.93 | 62.62 |
| mbir | 9.00 | 20.93 | 5.60 | 25.84 | +0.17 | 14.52 | 64.32 |
| transmission | 6.45 | 14.31 | 4.34 | 16.81 | +0.19 | 12.40 | 56.97 |
| weights_otsu | 4.00 | 10.00 | 2.08 | 12.30 | +0.36 | 7.41 | 24.08 |
| weights_otsu_gamma10 | 3.83 | 9.52 | 2.02 | 11.76 | +0.34 | 7.33 | 23.68 |
| weights_otsu_gamma30 | 3.83 | 9.52 | 2.02 | 11.76 | +0.34 | 7.33 | 23.68 |
| weights_true | 3.86 | 9.62 | 2.02 | 11.80 | +0.32 | 7.39 | 23.80 |
| otsu_mar_weights | 0.48 | 0.86 | 0.40 | 0.89 | -0.00 | 7.84 | 26.36 |
| otsu | 4.97 | 9.85 | 3.83 | 11.08 | -0.15 | 10.32 | 50.25 |
| otsu_seed1 | 4.97 | 9.83 | 3.84 | 11.03 | -0.15 | 10.31 | 50.08 |
| otsu_dilated | 5.32 | 11.08 | 3.90 | 13.07 | -0.17 | 11.20 | 55.49 |
| otsu_dilated2 | 5.55 | 11.81 | 3.97 | 13.92 | -0.18 | 11.23 | 57.82 |
| best_thresholds | 4.95 | 9.79 | 3.82 | 11.00 | -0.15 | 10.29 | 50.48 |
| otsu_metal_true_plastic | 4.98 | 9.90 | 3.82 | 11.24 | -0.14 | 10.41 | 50.71 |
| true_metal_otsu_plastic | 4.94 | 9.80 | 3.80 | 10.93 | -0.14 | 10.28 | 50.22 |
| true_binary | 4.98 | 9.89 | 3.82 | 11.26 | -0.02 | 10.56 | 51.31 |
| dilated | 5.22 | 10.77 | 3.86 | 12.71 | -0.16 | 11.21 | 55.25 |
| eroded | 11.96 | 28.10 | 7.28 | 28.35 | +0.42 | 17.43 | 73.92 |
| true_soft | 4.72 | 9.24 | 3.68 | 10.25 | -0.19 | 10.17 | 49.88 |
| true_values | 4.82 | 9.36 | 3.77 | 10.82 | -0.18 | 11.11 | 55.11 |
| ideal | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 | 9.53 | 50.89 |

## rods_150kV_Al1mm_1e5

Evaluation voxels: all 41907, near 4186, far 37721, streaks 8144; slices [2, 3, 4, 5].

Otsu segmentation in each pass of the otsu arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.51, 9.38 | 0.985 | 0.981 | 16 | 0 | 0 | 0 | 403 | 5.2 | 767 | 148 |
| 2 | 0.53, 9.30 | 0.991 | 0.994 | 1 | 0 | 4 | 0 | 403 | 7.3 | 188 | 222 |
| 3 | 0.51, 9.34 | 0.993 | 0.991 | 0 | 0 | 7 | 0 | 403 | 7.8 | 130 | 177 |

Segmentation with the best global thresholds in each pass of the best_thresholds arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.40, 11.22 | 0.987 | 0.995 | 1 | 0 | 3 | 0 | 403 | 7.1 | 584 | 213 |
| 2 | 0.33, 8.05 | 0.995 | 0.995 | 3 | 0 | 1 | 0 | 403 | 6.6 | 66 | 116 |
| 3 | 0.34, 8.96 | 0.995 | 0.995 | 0 | 0 | 4 | 0 | 403 | 7.4 | 52 | 110 |

Otsu's segmentation of the first reconstruction and of three volumes without beam hardening:

| volume | Dice metal 1 | false metal | false metal beyond 2 voxels | missed metal | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|
| direct, measured sinogram | 0.981 | 16 | 0 | 0 | 5.2 | 767 | 148 |
| direct, ideal sinogram | 0.991 | 7 | 0 | 0 | 6.0 | 61 | 97 |
| MBIR, ideal sinogram | 0.998 | 1 | 0 | 1 | 6.9 | 79 | 162 |
| true image | 0.994 | 5 | 0 | 0 | 6.3 | 0 | 8 |

Mean value (standard deviation) in the voxels that hold only one metal, divided by the plastic attenuation:

| metal | true value | fbp | mbir | otsu | true_soft | true_values | ideal | transmission | weights_otsu | weights_otsu_gamma10 | weights_otsu_gamma30 | otsu_mar_weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fe | 22.1 | 18.8 (1.5) | 19.9 (3.7) | 17.9 (2.5) | 18.0 (2.5) | 23.0 (2.3) | 22.8 (1.3) | 20.2 (3.6) | 15.8 (1.7) | 15.7 (1.7) | 15.7 (1.7) | 16.8 (1.2) |

Image measures, in percent of the plastic attenuation:

| reconstruction | artifact, all (%) | artifact, near (%) | artifact, far (%) | artifact, streaks (%) | bias, near (%) | error vs truth (%) | error vs truth, edge (%) |
|---|---|---|---|---|---|---|---|
| fbp | 13.87 | 31.18 | 10.29 | 30.13 | -0.46 | 19.00 | 82.56 |
| mbir | 11.33 | 24.59 | 8.69 | 23.05 | -0.37 | 18.05 | 70.10 |
| transmission | 6.68 | 13.47 | 5.42 | 12.50 | -0.01 | 13.12 | 58.62 |
| weights_otsu | 4.62 | 10.63 | 3.34 | 10.23 | +0.15 | 8.52 | 17.68 |
| weights_otsu_gamma10 | 4.51 | 10.37 | 3.26 | 9.99 | +0.13 | 8.46 | 17.44 |
| weights_otsu_gamma30 | 4.51 | 10.37 | 3.26 | 9.99 | +0.13 | 8.46 | 17.44 |
| weights_true | 4.20 | 9.65 | 3.05 | 9.26 | +0.12 | 8.36 | 16.45 |
| otsu_mar_weights | 0.66 | 1.20 | 0.57 | 1.03 | +0.02 | 9.43 | 25.33 |
| otsu | 6.80 | 12.78 | 5.77 | 10.93 | -0.23 | 13.17 | 56.97 |
| otsu_seed1 | 6.81 | 12.82 | 5.77 | 10.95 | -0.23 | 13.16 | 56.90 |
| otsu_dilated | 6.63 | 12.98 | 5.48 | 11.51 | -0.40 | 14.12 | 61.95 |
| otsu_dilated2 | 6.77 | 13.46 | 5.55 | 11.92 | -0.38 | 14.17 | 62.75 |
| best_thresholds | 6.76 | 12.72 | 5.72 | 10.90 | -0.25 | 13.14 | 57.63 |
| otsu_metal_true_plastic | 6.84 | 13.29 | 5.69 | 11.53 | -0.20 | 13.83 | 60.42 |
| true_metal_otsu_plastic | 6.79 | 12.74 | 5.76 | 10.93 | -0.25 | 13.23 | 57.71 |
| true_binary | 6.82 | 13.08 | 5.72 | 11.28 | -0.23 | 13.38 | 58.89 |
| dilated | 6.55 | 12.46 | 5.51 | 11.06 | -0.33 | 13.88 | 60.35 |
| eroded | 16.50 | 37.30 | 12.17 | 30.19 | +0.31 | 22.11 | 85.68 |
| true_soft | 6.54 | 12.47 | 5.50 | 10.69 | -0.23 | 13.13 | 57.71 |
| true_values | 6.59 | 12.66 | 5.52 | 11.23 | -0.31 | 14.35 | 61.55 |
| ideal | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 | 12.13 | 62.68 |

## rods_200kV_Cu0.9mm_1e5

Evaluation voxels: all 41907, near 4186, far 37721, streaks 2985; slices [2, 3, 4, 5].

Otsu segmentation in each pass of the otsu arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.51, 7.46 | 0.996 | 0.985 | 12 | 0 | 0 | 0 | 403 | 5.5 | 160 | 46 |
| 2 | 0.52, 7.35 | 0.995 | 0.995 | 3 | 0 | 1 | 0 | 403 | 6.6 | 16 | 130 |
| 3 | 0.51, 7.46 | 0.996 | 0.993 | 1 | 0 | 5 | 0 | 403 | 7.4 | 17 | 125 |

Segmentation with the best global thresholds in each pass of the best_thresholds arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.48, 8.40 | 0.997 | 0.996 | 2 | 0 | 1 | 0 | 403 | 6.7 | 131 | 59 |
| 2 | 0.37, 7.46 | 0.997 | 0.996 | 2 | 0 | 1 | 0 | 403 | 6.7 | 8 | 65 |
| 3 | 0.36, 6.76 | 0.997 | 0.995 | 3 | 0 | 1 | 0 | 403 | 6.6 | 6 | 63 |

Otsu's segmentation of the first reconstruction and of three volumes without beam hardening:

| volume | Dice metal 1 | false metal | false metal beyond 2 voxels | missed metal | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|
| direct, measured sinogram | 0.985 | 12 | 0 | 0 | 5.5 | 160 | 46 |
| direct, ideal sinogram | 0.993 | 6 | 0 | 0 | 6.2 | 0 | 24 |
| MBIR, ideal sinogram | 0.996 | 2 | 0 | 1 | 6.7 | 12 | 115 |
| true image | 0.994 | 5 | 0 | 0 | 6.3 | 0 | 0 |

Mean value (standard deviation) in the voxels that hold only one metal, divided by the plastic attenuation:

| metal | true value | fbp | mbir | otsu | true_soft | true_values | ideal | transmission | weights_otsu | weights_otsu_gamma10 | weights_otsu_gamma30 | otsu_mar_weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fe | 16.2 | 14.9 (0.7) | 15.7 (1.9) | 14.0 (1.2) | 13.9 (1.2) | 16.7 (1.3) | 16.7 (0.9) | 15.7 (1.9) | 13.2 (1.1) | 12.9 (1.3) | 12.9 (1.3) | 13.3 (1.1) |

Image measures, in percent of the plastic attenuation:

| reconstruction | artifact, all (%) | artifact, near (%) | artifact, far (%) | artifact, streaks (%) | bias, near (%) | error vs truth (%) | error vs truth, edge (%) |
|---|---|---|---|---|---|---|---|
| fbp | 7.12 | 16.26 | 5.20 | 24.45 | -0.24 | 11.23 | 56.84 |
| mbir | 6.25 | 14.22 | 4.57 | 20.71 | -0.28 | 11.50 | 57.55 |
| transmission | 4.27 | 9.54 | 3.19 | 13.37 | -0.11 | 9.88 | 52.02 |
| weights_otsu | 2.92 | 6.72 | 2.11 | 10.55 | +0.08 | 6.24 | 15.36 |
| weights_otsu_gamma10 | 2.74 | 6.31 | 1.99 | 9.91 | +0.08 | 6.16 | 14.45 |
| weights_otsu_gamma30 | 2.74 | 6.31 | 1.99 | 9.91 | +0.08 | 6.16 | 14.45 |
| weights_true | 2.81 | 6.46 | 2.04 | 10.11 | +0.08 | 6.23 | 14.63 |
| otsu_mar_weights | 0.37 | 0.67 | 0.32 | 0.84 | +0.01 | 6.33 | 14.88 |
| otsu | 3.62 | 7.49 | 2.89 | 7.29 | -0.22 | 8.68 | 48.02 |
| otsu_seed1 | 3.61 | 7.47 | 2.88 | 7.26 | -0.21 | 8.68 | 47.93 |
| otsu_dilated | 3.41 | 7.40 | 2.61 | 7.93 | -0.30 | 9.33 | 52.89 |
| otsu_dilated2 | 3.54 | 7.79 | 2.68 | 8.56 | -0.32 | 9.35 | 53.61 |
| best_thresholds | 3.61 | 7.50 | 2.87 | 7.30 | -0.24 | 8.75 | 48.43 |
| otsu_metal_true_plastic | 3.57 | 7.47 | 2.82 | 7.38 | -0.22 | 8.76 | 48.59 |
| true_metal_otsu_plastic | 3.62 | 7.49 | 2.88 | 7.30 | -0.22 | 8.71 | 48.41 |
| true_binary | 3.58 | 7.51 | 2.82 | 7.41 | -0.23 | 8.76 | 48.75 |
| dilated | 3.36 | 7.20 | 2.61 | 7.60 | -0.29 | 9.24 | 52.13 |
| eroded | 13.56 | 31.16 | 9.83 | 37.31 | +0.38 | 17.18 | 73.77 |
| true_soft | 3.44 | 7.20 | 2.72 | 7.11 | -0.21 | 8.68 | 48.12 |
| true_values | 3.28 | 6.94 | 2.57 | 7.02 | -0.26 | 9.38 | 52.45 |
| ideal | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 | 8.60 | 52.52 |

## rods_200kV_Cu0.9mm_none

Evaluation voxels: all 41907, near 4186, far 37721, streaks 2985; slices [2, 3, 4, 5].

Otsu segmentation in each pass of the otsu arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.52, 7.46 | 0.997 | 0.985 | 12 | 0 | 0 | 0 | 403 | 5.5 | 155 | 38 |
| 2 | 0.52, 7.34 | 0.995 | 0.995 | 3 | 0 | 1 | 0 | 403 | 6.6 | 17 | 124 |
| 3 | 0.51, 7.36 | 0.996 | 0.994 | 1 | 0 | 4 | 0 | 403 | 7.3 | 17 | 122 |

Segmentation with the best global thresholds in each pass of the best_thresholds arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.48, 8.39 | 0.997 | 0.996 | 2 | 0 | 1 | 0 | 403 | 6.7 | 127 | 59 |
| 2 | 0.38, 7.45 | 0.997 | 0.996 | 2 | 0 | 1 | 0 | 403 | 6.7 | 8 | 53 |
| 3 | 0.37, 7.28 | 0.997 | 0.996 | 0 | 0 | 3 | 0 | 403 | 7.2 | 5 | 57 |

Otsu's segmentation of the first reconstruction and of three volumes without beam hardening:

| volume | Dice metal 1 | false metal | false metal beyond 2 voxels | missed metal | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|
| direct, measured sinogram | 0.985 | 12 | 0 | 0 | 5.5 | 155 | 38 |
| direct, ideal sinogram | 0.990 | 8 | 0 | 0 | 5.9 | 1 | 19 |
| MBIR, ideal sinogram | 0.996 | 2 | 0 | 1 | 6.7 | 13 | 121 |
| true image | 0.994 | 5 | 0 | 0 | 6.3 | 0 | 0 |

Mean value (standard deviation) in the voxels that hold only one metal, divided by the plastic attenuation:

| metal | true value | fbp | mbir | otsu | true_soft | true_values | ideal | transmission | weights_otsu | weights_otsu_gamma10 | weights_otsu_gamma30 | otsu_mar_weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fe | 16.2 | 14.9 (0.7) | 15.6 (1.9) | 14.0 (1.2) | 13.9 (1.2) | 16.7 (1.3) | 16.7 (0.9) |  | 13.2 (1.1) |  |  |  |

Image measures, in percent of the plastic attenuation:

| reconstruction | artifact, all (%) | artifact, near (%) | artifact, far (%) | artifact, streaks (%) | bias, near (%) | error vs truth (%) | error vs truth, edge (%) |
|---|---|---|---|---|---|---|---|
| fbp | 7.12 | 16.26 | 5.20 | 24.45 | -0.24 | 11.02 | 56.69 |
| mbir | 6.23 | 14.18 | 4.56 | 20.67 | -0.28 | 11.21 | 57.25 |
| weights_otsu | 2.93 | 6.76 | 2.11 | 10.59 | +0.09 | 5.86 | 15.14 |
| weights_true | 2.72 | 6.25 | 1.97 | 9.76 | +0.08 | 5.80 | 13.88 |
| otsu | 3.56 | 7.40 | 2.82 | 7.20 | -0.21 | 8.36 | 47.83 |
| otsu_seed1 | 3.55 | 7.39 | 2.82 | 7.16 | -0.21 | 8.35 | 47.80 |
| otsu_dilated | 3.38 | 7.37 | 2.58 | 7.90 | -0.29 | 9.01 | 52.75 |
| otsu_dilated2 | 3.50 | 7.75 | 2.64 | 8.53 | -0.31 | 9.03 | 53.44 |
| best_thresholds | 3.57 | 7.46 | 2.83 | 7.23 | -0.21 | 8.35 | 47.71 |
| otsu_metal_true_plastic | 3.53 | 7.41 | 2.78 | 7.33 | -0.21 | 8.43 | 48.35 |
| true_metal_otsu_plastic | 3.56 | 7.43 | 2.82 | 7.22 | -0.22 | 8.37 | 47.97 |
| true_binary | 3.54 | 7.46 | 2.78 | 7.37 | -0.22 | 8.43 | 48.50 |
| dilated | 3.33 | 7.16 | 2.57 | 7.56 | -0.28 | 8.92 | 51.95 |
| eroded | 13.52 | 31.11 | 9.79 | 37.21 | +0.39 | 16.96 | 73.92 |
| true_soft | 3.40 | 7.17 | 2.67 | 7.07 | -0.20 | 8.38 | 47.88 |
| true_values | 3.26 | 6.93 | 2.55 | 7.00 | -0.25 | 9.07 | 52.32 |
| ideal | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 | 8.25 | 52.38 |

## two_metals_150kV_Al1mm_1e5

Evaluation voxels: all 41511, near 4574, far 36937, streaks 1611; slices [2, 3, 4, 5].

Otsu segmentation in each pass of the otsu arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | Dice metal 2 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.50, 2.14, 10.60 | 0.997 | 0.932 | 0.982 | 79 | 3 | 4 | 0 | 698 | 1.4 | 19 | 60 |
| 2 | 0.51, 2.19, 11.71 | 0.995 | 0.961 | 0.982 | 38 | 1 | 1 | 0 | 698 | 1.9 | 21 | 178 |
| 3 | 0.52, 2.23, 11.97 | 0.995 | 0.960 | 0.971 | 37 | 0 | 1 | 0 | 698 | 1.9 | 20 | 182 |

Segmentation with the best global thresholds in each pass of the best_thresholds arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | Dice metal 2 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.51, 2.32, 11.75 | 0.998 | 0.935 | 0.989 | 64 | 1 | 10 | 0 | 698 | 2.0 | 19 | 55 |
| 2 | 0.36, 2.28, 9.98 | 0.997 | 0.969 | 0.993 | 35 | 0 | 3 | 0 | 698 | 2.0 | 6 | 81 |
| 3 | 0.35, 2.37, 9.90 | 0.997 | 0.969 | 0.993 | 32 | 0 | 5 | 0 | 698 | 2.3 | 6 | 83 |

Otsu's segmentation of the first reconstruction and of three volumes without beam hardening:

| volume | Dice metal 1 | Dice metal 2 | false metal | false metal beyond 2 voxels | missed metal | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|
| direct, measured sinogram | 0.932 | 0.982 | 82 | 0 | 4 | 1.4 | 19 | 60 |
| direct, ideal sinogram | 0.936 | 0.993 | 67 | 0 | 6 | 1.8 | 2 | 42 |
| MBIR, ideal sinogram | 0.962 | 0.974 | 33 | 0 | 4 | 2.1 | 5 | 129 |
| true image | 0.968 | 0.993 | 35 | 0 | 0 | 1.8 | 0 | 40 |

Mean value (standard deviation) in the voxels that hold only one metal, divided by the plastic attenuation:

| metal | true value | fbp | mbir | otsu | true_soft | true_values | ideal | transmission | weights_otsu | weights_otsu_gamma10 | weights_otsu_gamma30 | otsu_mar_weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Al | 4.2 | 3.2 (0.1) | 3.3 (0.2) | 3.3 (0.2) | 3.2 (0.1) | 4.3 (0.2) | 4.3 (0.2) | 3.3 (0.2) | 3.3 (0.2) | 3.3 (0.2) | 3.3 (0.2) | 3.3 (0.2) |
| Fe | 25.0 | 20.4 (1.1) | 21.7 (3.9) | 21.3 (3.1) | 19.7 (1.6) | 25.9 (2.4) | 26.1 (1.9) | 21.9 (3.6) | 18.2 (1.4) | 18.2 (1.4) | 18.2 (1.4) | 18.0 (1.5) |

Image measures, in percent of the plastic attenuation:

| reconstruction | artifact, all (%) | artifact, near (%) | artifact, far (%) | artifact, streaks (%) | bias, near (%) | error vs truth (%) | error vs truth, edge (%) |
|---|---|---|---|---|---|---|---|
| fbp | 4.71 | 9.44 | 3.72 | 16.94 | -0.15 | 10.18 | 50.22 |
| mbir | 4.90 | 9.06 | 4.10 | 15.41 | -0.20 | 12.46 | 45.04 |
| transmission | 3.40 | 6.17 | 2.88 | 10.35 | -0.09 | 10.02 | 40.72 |
| weights_otsu | 1.06 | 2.58 | 0.67 | 3.24 | +0.04 | 6.97 | 15.72 |
| weights_otsu_gamma10 | 1.07 | 2.59 | 0.67 | 3.25 | +0.04 | 6.97 | 16.19 |
| weights_otsu_gamma30 | 1.07 | 2.59 | 0.67 | 3.25 | +0.04 | 6.97 | 16.19 |
| weights_true | 1.60 | 3.64 | 1.12 | 6.67 | +0.10 | 7.17 | 12.82 |
| otsu_mar_weights | 0.75 | 1.57 | 0.57 | 1.67 | +0.02 | 6.99 | 15.79 |
| otsu | 3.28 | 5.37 | 2.92 | 7.93 | -0.24 | 11.32 | 42.78 |
| otsu_seed1 | 3.31 | 5.43 | 2.94 | 7.99 | -0.24 | 11.35 | 42.77 |
| otsu_dilated | 3.31 | 5.10 | 3.01 | 7.59 | -0.19 | 11.23 | 41.28 |
| otsu_dilated2 | 3.37 | 5.42 | 3.03 | 7.93 | -0.11 | 11.29 | 43.60 |
| best_thresholds | 3.33 | 5.44 | 2.96 | 8.02 | -0.22 | 11.40 | 42.87 |
| otsu_metal_true_plastic | 3.44 | 5.57 | 3.08 | 8.14 | -0.21 | 11.42 | 42.39 |
| true_metal_otsu_plastic | 4.28 | 6.97 | 3.82 | 8.56 | -0.17 | 9.96 | 39.11 |
| true_binary | 3.88 | 6.31 | 3.46 | 8.44 | -0.15 | 10.33 | 40.48 |
| dilated | 3.18 | 4.91 | 2.90 | 7.32 | -0.19 | 11.11 | 40.80 |
| eroded | 14.80 | 24.89 | 13.02 | 26.96 | -0.36 | 18.35 | 58.45 |
| true_soft | 3.98 | 6.35 | 3.58 | 7.57 | -0.18 | 9.62 | 37.51 |
| true_values | 3.21 | 5.09 | 2.89 | 7.55 | -0.13 | 10.84 | 41.07 |
| ideal | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 | 10.47 | 43.81 |

## two_metals_200kV_Cu0.9mm_1e5

Evaluation voxels: all 41511, near 4574, far 36937, streaks 89; slices [2, 3, 4, 5].

Otsu segmentation in each pass of the otsu arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | Dice metal 2 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.50, 1.85, 8.49 | 0.999 | 0.930 | 0.982 | 70 | 2 | 11 | 0 | 698 | 1.9 | 0 | 14 |
| 2 | 0.51, 1.82, 8.60 | 0.997 | 0.960 | 0.993 | 41 | 0 | 3 | 0 | 698 | 1.7 | 0 | 90 |
| 3 | 0.51, 1.82, 8.59 | 0.997 | 0.961 | 0.993 | 40 | 0 | 3 | 0 | 698 | 1.7 | 0 | 93 |

Segmentation with the best global thresholds in each pass of the best_thresholds arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | Dice metal 2 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.51, 1.83, 9.02 | 0.999 | 0.931 | 0.993 | 70 | 2 | 8 | 0 | 698 | 1.8 | 0 | 12 |
| 2 | 0.41, 1.85, 8.08 | 0.998 | 0.966 | 0.993 | 38 | 0 | 3 | 0 | 698 | 1.8 | 0 | 10 |
| 3 | 0.39, 1.80, 8.07 | 0.998 | 0.965 | 0.993 | 40 | 0 | 2 | 0 | 698 | 1.7 | 0 | 14 |

Otsu's segmentation of the first reconstruction and of three volumes without beam hardening:

| volume | Dice metal 1 | Dice metal 2 | false metal | false metal beyond 2 voxels | missed metal | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|
| direct, measured sinogram | 0.930 | 0.982 | 72 | 0 | 11 | 1.9 | 0 | 14 |
| direct, ideal sinogram | 0.931 | 0.989 | 70 | 0 | 10 | 1.9 | 0 | 8 |
| MBIR, ideal sinogram | 0.960 | 0.993 | 40 | 0 | 4 | 1.7 | 0 | 70 |
| true image | 0.967 | 0.996 | 37 | 0 | 0 | 1.6 | 0 | 40 |

Mean value (standard deviation) in the voxels that hold only one metal, divided by the plastic attenuation:

| metal | true value | fbp | mbir | otsu | true_soft | true_values | ideal | transmission | weights_otsu | weights_otsu_gamma10 | weights_otsu_gamma30 | otsu_mar_weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Al | 2.7 | 2.6 (0.1) | 2.6 (0.1) | 2.5 (0.1) | 2.5 (0.1) | 2.7 (0.1) | 2.7 (0.1) | 2.6 (0.1) | 2.6 (0.1) | 2.6 (0.1) | 2.6 (0.1) | 2.5 (0.1) |
| Fe | 17.4 | 15.7 (0.5) | 16.6 (2.0) | 16.2 (1.5) | 14.7 (0.9) | 17.8 (1.3) | 18.1 (1.2) | 16.7 (1.9) | 14.4 (1.0) | 14.3 (1.1) | 14.3 (1.1) | 14.2 (1.1) |

Image measures, in percent of the plastic attenuation:

| reconstruction | artifact, all (%) | artifact, near (%) | artifact, far (%) | artifact, streaks (%) | bias, near (%) | error vs truth (%) | error vs truth, edge (%) |
|---|---|---|---|---|---|---|---|
| fbp | 1.62 | 3.17 | 1.30 | 11.26 | -0.05 | 6.13 | 36.87 |
| mbir | 1.85 | 3.31 | 1.58 | 10.60 | -0.09 | 7.93 | 36.85 |
| transmission | 1.46 | 2.65 | 1.24 | 8.51 | -0.06 | 7.30 | 34.67 |
| weights_otsu | 0.32 | 0.75 | 0.21 | 2.73 | +0.01 | 5.13 | 10.17 |
| weights_otsu_gamma10 | 0.32 | 0.76 | 0.21 | 2.76 | +0.01 | 5.13 | 11.19 |
| weights_otsu_gamma30 | 0.32 | 0.76 | 0.21 | 2.76 | +0.01 | 5.13 | 11.19 |
| weights_true | 0.59 | 1.32 | 0.42 | 5.44 | +0.04 | 5.33 | 8.65 |
| otsu_mar_weights | 0.49 | 0.93 | 0.40 | 2.14 | -0.07 | 5.21 | 10.66 |
| otsu | 1.38 | 2.44 | 1.19 | 3.71 | -0.20 | 7.36 | 35.72 |
| otsu_seed1 | 1.46 | 2.51 | 1.27 | 3.58 | -0.21 | 7.43 | 35.62 |
| otsu_dilated | 1.39 | 2.41 | 1.21 | 3.57 | -0.17 | 7.19 | 31.75 |
| otsu_dilated2 | 1.39 | 2.41 | 1.21 | 3.64 | -0.13 | 7.21 | 32.02 |
| best_thresholds | 1.39 | 2.47 | 1.19 | 3.85 | -0.17 | 7.36 | 35.42 |
| otsu_metal_true_plastic | 1.54 | 2.58 | 1.35 | 3.49 | -0.14 | 7.54 | 35.70 |
| true_metal_otsu_plastic | 2.54 | 4.33 | 2.22 | 4.10 | -0.14 | 6.57 | 32.46 |
| true_binary | 2.02 | 3.47 | 1.76 | 4.40 | -0.16 | 6.79 | 34.17 |
| dilated | 1.39 | 2.39 | 1.21 | 3.26 | -0.03 | 7.18 | 31.87 |
| eroded | 14.32 | 23.95 | 12.62 | 19.63 | -0.26 | 15.95 | 50.42 |
| true_soft | 2.33 | 3.90 | 2.05 | 3.72 | -0.15 | 6.43 | 31.57 |
| true_values | 1.42 | 2.44 | 1.23 | 3.35 | -0.15 | 7.19 | 34.29 |
| ideal | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 | 7.11 | 36.36 |

## two_metals_200kV_Cu0.9mm_none

Evaluation voxels: all 41511, near 4574, far 36937, streaks 89; slices [2, 3, 4, 5].

Otsu segmentation in each pass of the otsu arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | Dice metal 2 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.50, 1.85, 8.53 | 0.999 | 0.932 | 0.986 | 68 | 2 | 10 | 0 | 698 | 1.9 | 0 | 10 |
| 2 | 0.51, 1.81, 8.69 | 0.997 | 0.958 | 0.993 | 43 | 2 | 2 | 0 | 698 | 1.6 | 0 | 86 |
| 3 | 0.51, 1.82, 8.68 | 0.997 | 0.959 | 0.993 | 41 | 2 | 2 | 0 | 698 | 1.7 | 0 | 85 |

Segmentation with the best global thresholds in each pass of the best_thresholds arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | Dice metal 2 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.51, 1.84, 9.01 | 0.999 | 0.931 | 0.993 | 69 | 2 | 9 | 0 | 698 | 1.8 | 0 | 7 |
| 2 | 0.39, 1.90, 8.09 | 0.998 | 0.967 | 0.993 | 35 | 0 | 5 | 0 | 698 | 2.0 | 0 | 15 |
| 3 | 0.38, 1.87, 8.08 | 0.998 | 0.967 | 0.993 | 35 | 0 | 5 | 0 | 698 | 2.0 | 0 | 15 |

Otsu's segmentation of the first reconstruction and of three volumes without beam hardening:

| volume | Dice metal 1 | Dice metal 2 | false metal | false metal beyond 2 voxels | missed metal | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|
| direct, measured sinogram | 0.932 | 0.986 | 70 | 0 | 10 | 1.9 | 0 | 10 |
| direct, ideal sinogram | 0.931 | 0.989 | 70 | 0 | 10 | 1.9 | 0 | 8 |
| MBIR, ideal sinogram | 0.963 | 0.993 | 37 | 0 | 4 | 1.8 | 0 | 72 |
| true image | 0.967 | 0.996 | 37 | 0 | 0 | 1.6 | 0 | 40 |

Mean value (standard deviation) in the voxels that hold only one metal, divided by the plastic attenuation:

| metal | true value | fbp | mbir | otsu | true_soft | true_values | ideal | transmission | weights_otsu | weights_otsu_gamma10 | weights_otsu_gamma30 | otsu_mar_weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Al | 2.7 | 2.6 (0.1) | 2.6 (0.1) | 2.5 (0.1) | 2.5 (0.1) | 2.7 (0.1) | 2.7 (0.1) |  | 2.6 (0.1) |  |  |  |
| Fe | 17.4 | 15.7 (0.5) | 16.6 (2.0) | 16.2 (1.5) | 14.8 (0.9) | 17.8 (1.3) | 18.1 (1.2) |  | 14.3 (1.1) |  |  |  |

Image measures, in percent of the plastic attenuation:

| reconstruction | artifact, all (%) | artifact, near (%) | artifact, far (%) | artifact, streaks (%) | bias, near (%) | error vs truth (%) | error vs truth, edge (%) |
|---|---|---|---|---|---|---|---|
| fbp | 1.62 | 3.17 | 1.30 | 11.26 | -0.05 | 5.83 | 36.88 |
| mbir | 1.84 | 3.30 | 1.56 | 10.57 | -0.09 | 7.61 | 36.74 |
| weights_otsu | 0.32 | 0.72 | 0.23 | 2.50 | +0.00 | 4.69 | 9.60 |
| weights_true | 0.56 | 1.26 | 0.40 | 5.26 | +0.03 | 4.89 | 8.43 |
| otsu | 1.31 | 2.36 | 1.12 | 3.67 | -0.19 | 7.01 | 35.57 |
| otsu_seed1 | 1.38 | 2.43 | 1.18 | 3.50 | -0.20 | 7.08 | 35.52 |
| otsu_dilated | 1.35 | 2.35 | 1.17 | 3.39 | -0.16 | 6.83 | 31.67 |
| otsu_dilated2 | 1.35 | 2.36 | 1.17 | 3.41 | -0.12 | 6.85 | 31.88 |
| best_thresholds | 1.32 | 2.37 | 1.13 | 3.62 | -0.18 | 7.01 | 35.33 |
| otsu_metal_true_plastic | 1.41 | 2.45 | 1.22 | 3.58 | -0.13 | 7.15 | 35.41 |
| true_metal_otsu_plastic | 2.48 | 4.14 | 2.18 | 3.95 | -0.14 | 6.19 | 32.51 |
| true_binary | 1.99 | 3.31 | 1.76 | 4.14 | -0.18 | 6.41 | 34.18 |
| dilated | 1.33 | 2.29 | 1.16 | 3.01 | -0.02 | 6.83 | 31.82 |
| eroded | 14.23 | 23.78 | 12.55 | 19.28 | -0.26 | 15.70 | 50.35 |
| true_soft | 2.26 | 3.69 | 2.01 | 3.59 | -0.15 | 6.03 | 31.44 |
| true_values | 1.36 | 2.33 | 1.19 | 3.19 | -0.14 | 6.83 | 34.20 |
| ideal | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 | 6.78 | 36.05 |

## wires_150kV_Al1mm_1e5

Evaluation voxels: all 41892, near 12281, far 29611, streaks 5572; slices [2, 3, 4, 5].

Otsu segmentation in each pass of the otsu arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.50, 7.69 | 0.986 | 0.680 | 66 | 11 | 0 | 0 | 82 | 4.9 | 347 | 459 |
| 2 | 0.54, 9.63 | 0.961 | 0.832 | 33 | 0 | 0 | 0 | 82 | 18.0 | 559 | 1598 |
| 3 | 0.54, 8.12 | 0.960 | 0.723 | 52 | 9 | 1 | 0 | 82 | 10.8 | 543 | 1647 |

Segmentation with the best global thresholds in each pass of the best_thresholds arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.37, 12.75 | 0.991 | 0.994 | 1 | 0 | 0 | 0 | 82 | 30.4 | 207 | 391 |
| 2 | 0.15, 13.95 | 0.981 | 0.756 | 15 | 0 | 23 | 0 | 82 | 40.1 | 224 | 661 |
| 3 | 0.13, 14.43 | 0.981 | 0.849 | 2 | 0 | 20 | 0 | 82 | 43.8 | 228 | 697 |

Otsu's segmentation of the first reconstruction and of three volumes without beam hardening:

| volume | Dice metal 1 | false metal | false metal beyond 2 voxels | missed metal | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|
| direct, measured sinogram | 0.680 | 77 | 0 | 0 | 4.9 | 347 | 459 |
| direct, ideal sinogram | 0.735 | 59 | 0 | 0 | 9.0 | 179 | 469 |
| MBIR, ideal sinogram | 0.804 | 40 | 0 | 0 | 14.8 | 430 | 1495 |
| true image | 0.863 | 26 | 0 | 0 | 19.5 | 0 | 0 |

Mean value (standard deviation) in the voxels that hold only one metal, divided by the plastic attenuation:

| metal | true value | fbp | mbir | otsu | true_soft | true_values | ideal | transmission | weights_otsu | weights_otsu_gamma10 | weights_otsu_gamma30 | otsu_mar_weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fe | 33.0 | 23.5 (0.7) | 26.0 (4.2) | 23.1 (2.1) | 24.9 (3.3) | 36.1 (2.5) | 35.7 (3.4) | 26.4 (3.4) | 16.3 (1.9) | 16.4 (1.9) | 16.4 (1.9) | 17.6 (2.0) |

Image measures, in percent of the plastic attenuation:

| reconstruction | artifact, all (%) | artifact, near (%) | artifact, far (%) | artifact, streaks (%) | bias, near (%) | error vs truth (%) | error vs truth, edge (%) |
|---|---|---|---|---|---|---|---|
| fbp | 7.49 | 10.85 | 5.53 | 17.19 | +0.37 | 20.00 | 73.36 |
| mbir | 9.32 | 14.13 | 6.33 | 20.21 | +0.27 | 30.36 | 81.63 |
| transmission | 6.99 | 10.59 | 4.76 | 14.70 | +0.20 | 26.84 | 78.80 |
| weights_otsu | 0.66 | 1.10 | 0.33 | 1.39 | +0.00 | 7.05 | 12.15 |
| weights_otsu_gamma10 | 0.66 | 1.10 | 0.33 | 1.38 | +0.00 | 7.04 | 11.48 |
| weights_otsu_gamma30 | 0.66 | 1.10 | 0.33 | 1.38 | +0.00 | 7.04 | 11.48 |
| weights_true | 1.20 | 1.82 | 0.81 | 1.94 | +0.03 | 9.59 | 36.26 |
| otsu_mar_weights | 0.52 | 0.83 | 0.32 | 0.91 | -0.02 | 7.14 | 12.72 |
| otsu | 8.34 | 12.48 | 5.82 | 15.05 | +0.09 | 29.17 | 79.94 |
| otsu_seed1 | 8.39 | 12.55 | 5.85 | 15.07 | +0.09 | 29.16 | 79.82 |
| otsu_dilated | 7.45 | 11.13 | 5.22 | 14.29 | +0.15 | 29.00 | 79.87 |
| otsu_dilated2 | 7.39 | 11.02 | 5.18 | 14.34 | +0.09 | 28.86 | 78.76 |
| best_thresholds | 9.75 | 15.24 | 6.19 | 18.14 | +0.24 | 28.70 | 79.83 |
| otsu_metal_true_plastic | 7.80 | 11.81 | 5.31 | 15.34 | +0.24 | 28.51 | 79.72 |
| true_metal_otsu_plastic | 10.90 | 16.84 | 7.10 | 18.98 | +0.17 | 28.99 | 79.29 |
| true_binary | 9.55 | 14.65 | 6.34 | 17.44 | +0.23 | 28.53 | 79.61 |
| dilated | 7.56 | 11.45 | 5.14 | 15.03 | +0.25 | 28.51 | 79.81 |
| eroded | 11.16 | 17.35 | 7.16 | 23.17 | +0.29 | 31.20 | 83.29 |
| true_soft | 9.40 | 14.33 | 6.31 | 16.52 | +0.13 | 28.52 | 78.27 |
| true_values | 7.47 | 11.17 | 5.21 | 14.51 | +0.18 | 28.88 | 80.17 |
| ideal | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 | 27.04 | 80.66 |

## wires_150kV_Al1mm_none

Evaluation voxels: all 41892, near 12281, far 29611, streaks 5572; slices [2, 3, 4, 5].

Otsu segmentation in each pass of the otsu arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.50, 7.70 | 0.986 | 0.680 | 66 | 11 | 0 | 0 | 82 | 4.9 | 337 | 453 |
| 2 | 0.55, 9.68 | 0.961 | 0.827 | 33 | 0 | 1 | 0 | 82 | 18.6 | 550 | 1590 |
| 3 | 0.53, 8.11 | 0.962 | 0.726 | 51 | 9 | 1 | 0 | 82 | 11.3 | 514 | 1538 |

Segmentation with the best global thresholds in each pass of the best_thresholds arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.35, 12.73 | 0.991 | 0.994 | 1 | 0 | 0 | 0 | 82 | 30.4 | 202 | 398 |
| 2 | 0.16, 13.97 | 0.981 | 0.756 | 15 | 0 | 23 | 0 | 82 | 40.1 | 224 | 666 |
| 3 | 0.15, 14.40 | 0.981 | 0.849 | 2 | 0 | 20 | 0 | 82 | 43.8 | 233 | 697 |

Otsu's segmentation of the first reconstruction and of three volumes without beam hardening:

| volume | Dice metal 1 | false metal | false metal beyond 2 voxels | missed metal | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|
| direct, measured sinogram | 0.680 | 77 | 0 | 0 | 4.9 | 337 | 453 |
| direct, ideal sinogram | 0.735 | 59 | 0 | 0 | 9.0 | 190 | 486 |
| MBIR, ideal sinogram | 0.804 | 40 | 0 | 0 | 14.8 | 440 | 1478 |
| true image | 0.863 | 26 | 0 | 0 | 19.5 | 0 | 0 |

Mean value (standard deviation) in the voxels that hold only one metal, divided by the plastic attenuation:

| metal | true value | fbp | mbir | otsu | true_soft | true_values | ideal | transmission | weights_otsu | weights_otsu_gamma10 | weights_otsu_gamma30 | otsu_mar_weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fe | 33.0 | 23.5 (0.7) | 26.0 (4.2) | 23.0 (2.1) | 24.9 (3.3) | 36.1 (2.5) | 35.7 (3.4) |  | 16.2 (1.9) |  |  |  |

Image measures, in percent of the plastic attenuation:

| reconstruction | artifact, all (%) | artifact, near (%) | artifact, far (%) | artifact, streaks (%) | bias, near (%) | error vs truth (%) | error vs truth, edge (%) |
|---|---|---|---|---|---|---|---|
| fbp | 7.49 | 10.85 | 5.53 | 17.19 | +0.37 | 19.91 | 73.29 |
| mbir | 9.31 | 14.12 | 6.32 | 20.19 | +0.27 | 30.26 | 81.60 |
| weights_otsu | 0.62 | 1.04 | 0.32 | 1.33 | +0.00 | 6.72 | 12.20 |
| weights_true | 1.19 | 1.83 | 0.79 | 1.91 | +0.02 | 9.30 | 36.14 |
| otsu | 8.32 | 12.46 | 5.79 | 15.07 | +0.10 | 29.02 | 79.85 |
| otsu_seed1 | 8.35 | 12.50 | 5.81 | 15.06 | +0.10 | 29.01 | 79.71 |
| otsu_dilated | 7.44 | 11.13 | 5.20 | 14.32 | +0.15 | 28.90 | 79.83 |
| otsu_dilated2 | 7.37 | 11.01 | 5.16 | 14.35 | +0.10 | 28.75 | 78.73 |
| best_thresholds | 9.73 | 15.22 | 6.16 | 18.14 | +0.25 | 28.59 | 79.82 |
| otsu_metal_true_plastic | 7.79 | 11.81 | 5.29 | 15.34 | +0.25 | 28.39 | 79.68 |
| true_metal_otsu_plastic | 10.87 | 16.80 | 7.08 | 18.98 | +0.17 | 28.89 | 79.28 |
| true_binary | 9.54 | 14.63 | 6.31 | 17.45 | +0.23 | 28.42 | 79.59 |
| dilated | 7.53 | 11.44 | 5.10 | 15.04 | +0.25 | 28.39 | 79.77 |
| eroded | 11.15 | 17.34 | 7.15 | 23.16 | +0.30 | 31.08 | 83.28 |
| true_soft | 9.39 | 14.32 | 6.29 | 16.54 | +0.14 | 28.41 | 78.23 |
| true_values | 7.46 | 11.18 | 5.19 | 14.53 | +0.18 | 28.76 | 80.08 |
| ideal | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 | 26.92 | 80.63 |

## wires_200kV_Cu0.9mm_1e5

Evaluation voxels: all 41892, near 12281, far 29611, streaks 296; slices [2, 3, 4, 5].

Otsu segmentation in each pass of the otsu arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.50, 5.42 | 0.997 | 0.701 | 66 | 4 | 0 | 0 | 82 | 6.4 | 5 | 138 |
| 2 | 0.51, 6.42 | 0.985 | 0.808 | 39 | 0 | 0 | 0 | 82 | 15.3 | 23 | 548 |
| 3 | 0.52, 5.80 | 0.985 | 0.742 | 51 | 6 | 0 | 0 | 82 | 10.4 | 20 | 601 |

Segmentation with the best global thresholds in each pass of the best_thresholds arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.46, 8.20 | 0.998 | 0.982 | 3 | 0 | 0 | 0 | 82 | 29.4 | 2 | 128 |
| 2 | 0.29, 9.44 | 0.991 | 0.795 | 15 | 0 | 18 | 0 | 82 | 36.2 | 11 | 255 |
| 3 | 0.26, 9.04 | 0.991 | 0.863 | 5 | 0 | 16 | 0 | 82 | 39.2 | 10 | 274 |

Otsu's segmentation of the first reconstruction and of three volumes without beam hardening:

| volume | Dice metal 1 | false metal | false metal beyond 2 voxels | missed metal | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|
| direct, measured sinogram | 0.701 | 70 | 0 | 0 | 6.4 | 5 | 138 |
| direct, ideal sinogram | 0.735 | 59 | 0 | 0 | 9.0 | 0 | 126 |
| MBIR, ideal sinogram | 0.804 | 40 | 0 | 0 | 14.8 | 17 | 571 |
| true image | 0.863 | 26 | 0 | 0 | 19.5 | 0 | 0 |

Mean value (standard deviation) in the voxels that hold only one metal, divided by the plastic attenuation:

| metal | true value | fbp | mbir | otsu | true_soft | true_values | ideal | transmission | weights_otsu | weights_otsu_gamma10 | weights_otsu_gamma30 | otsu_mar_weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fe | 19.7 | 17.1 (0.5) | 18.7 (2.1) | 16.4 (1.0) | 16.8 (2.0) | 20.9 (1.4) | 21.1 (1.7) | 18.8 (1.8) | 13.4 (1.1) | 12.5 (1.3) | 12.5 (1.3) | 12.8 (1.3) |

Image measures, in percent of the plastic attenuation:

| reconstruction | artifact, all (%) | artifact, near (%) | artifact, far (%) | artifact, streaks (%) | bias, near (%) | error vs truth (%) | error vs truth, edge (%) |
|---|---|---|---|---|---|---|---|
| fbp | 2.42 | 3.53 | 1.76 | 12.37 | +0.11 | 11.04 | 47.12 |
| mbir | 3.20 | 4.95 | 2.09 | 14.98 | +0.08 | 17.65 | 71.87 |
| transmission | 2.72 | 4.21 | 1.77 | 12.16 | +0.07 | 16.50 | 69.87 |
| weights_otsu | 0.36 | 0.60 | 0.18 | 1.85 | +0.00 | 5.39 | 14.40 |
| weights_otsu_gamma10 | 0.30 | 0.50 | 0.15 | 1.45 | +0.00 | 5.31 | 10.28 |
| weights_otsu_gamma30 | 0.30 | 0.50 | 0.15 | 1.45 | +0.00 | 5.31 | 10.28 |
| weights_true | 0.38 | 0.60 | 0.23 | 1.73 | +0.01 | 6.56 | 23.96 |
| otsu_mar_weights | 0.37 | 0.52 | 0.29 | 0.67 | -0.01 | 5.41 | 11.46 |
| otsu | 3.85 | 6.02 | 2.43 | 7.81 | -0.03 | 17.10 | 71.35 |
| otsu_seed1 | 3.88 | 6.08 | 2.43 | 8.03 | -0.03 | 17.15 | 71.33 |
| otsu_dilated | 2.73 | 4.24 | 1.77 | 9.09 | +0.05 | 16.93 | 71.08 |
| otsu_dilated2 | 2.75 | 4.26 | 1.79 | 10.10 | +0.01 | 16.83 | 70.28 |
| best_thresholds | 5.51 | 8.89 | 3.17 | 13.59 | +0.01 | 16.93 | 69.73 |
| otsu_metal_true_plastic | 3.00 | 4.68 | 1.90 | 10.02 | +0.08 | 16.91 | 70.31 |
| true_metal_otsu_plastic | 5.91 | 9.38 | 3.60 | 13.03 | -0.01 | 17.00 | 70.06 |
| true_binary | 4.62 | 7.22 | 2.92 | 9.39 | +0.03 | 16.77 | 70.31 |
| dilated | 2.85 | 4.45 | 1.82 | 10.83 | +0.09 | 16.92 | 70.38 |
| eroded | 6.02 | 10.10 | 2.98 | 15.57 | +0.10 | 18.63 | 73.58 |
| true_soft | 4.93 | 7.82 | 3.00 | 9.23 | -0.03 | 16.87 | 69.75 |
| true_values | 2.60 | 3.95 | 1.75 | 8.70 | +0.05 | 16.90 | 71.00 |
| ideal | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 | 16.34 | 71.56 |

## wires_200kV_Cu0.9mm_none

Evaluation voxels: all 41892, near 12281, far 29611, streaks 296; slices [2, 3, 4, 5].

Otsu segmentation in each pass of the otsu arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.50, 5.40 | 0.997 | 0.701 | 66 | 4 | 0 | 0 | 82 | 6.4 | 5 | 136 |
| 2 | 0.51, 6.43 | 0.986 | 0.808 | 39 | 0 | 0 | 0 | 82 | 15.3 | 24 | 547 |
| 3 | 0.52, 5.76 | 0.985 | 0.742 | 51 | 6 | 0 | 0 | 82 | 10.4 | 19 | 568 |

Segmentation with the best global thresholds in each pass of the best_thresholds arm:

| pass | thresholds / plastic | Dice plastic | Dice metal 1 | false metal, edge | false metal, far | missed metal, edge | missed metal, inner | true metal voxels | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.47, 8.20 | 0.998 | 0.982 | 3 | 0 | 0 | 0 | 82 | 29.4 | 3 | 118 |
| 2 | 0.30, 10.25 | 0.991 | 0.778 | 6 | 0 | 26 | 0 | 82 | 44.6 | 11 | 250 |
| 3 | 0.24, 10.07 | 0.991 | 0.865 | 6 | 0 | 15 | 0 | 82 | 39.4 | 11 | 289 |

Otsu's segmentation of the first reconstruction and of three volumes without beam hardening:

| volume | Dice metal 1 | false metal | false metal beyond 2 voxels | missed metal | missed metal content (%) | wrong, in streaks | wrong, outside streaks |
|---|---|---|---|---|---|---|---|
| direct, measured sinogram | 0.701 | 70 | 0 | 0 | 6.4 | 5 | 136 |
| direct, ideal sinogram | 0.735 | 59 | 0 | 0 | 9.0 | 0 | 125 |
| MBIR, ideal sinogram | 0.804 | 40 | 0 | 0 | 14.8 | 17 | 546 |
| true image | 0.863 | 26 | 0 | 0 | 19.5 | 0 | 0 |

Mean value (standard deviation) in the voxels that hold only one metal, divided by the plastic attenuation:

| metal | true value | fbp | mbir | otsu | true_soft | true_values | ideal | transmission | weights_otsu | weights_otsu_gamma10 | weights_otsu_gamma30 | otsu_mar_weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fe | 19.7 | 17.1 (0.5) | 18.7 (2.1) | 16.4 (1.0) | 16.8 (2.0) | 20.9 (1.4) | 21.1 (1.6) |  | 13.3 (1.1) |  |  |  |

Image measures, in percent of the plastic attenuation:

| reconstruction | artifact, all (%) | artifact, near (%) | artifact, far (%) | artifact, streaks (%) | bias, near (%) | error vs truth (%) | error vs truth, edge (%) |
|---|---|---|---|---|---|---|---|
| fbp | 2.42 | 3.53 | 1.76 | 12.37 | +0.11 | 10.90 | 47.21 |
| mbir | 3.20 | 4.95 | 2.08 | 14.92 | +0.08 | 17.46 | 71.86 |
| weights_otsu | 0.33 | 0.55 | 0.17 | 1.78 | +0.00 | 4.94 | 14.31 |
| weights_true | 0.38 | 0.61 | 0.23 | 1.79 | +0.01 | 6.16 | 24.02 |
| otsu | 3.79 | 5.92 | 2.40 | 7.82 | -0.02 | 16.88 | 71.27 |
| otsu_seed1 | 3.82 | 5.99 | 2.40 | 8.06 | -0.03 | 16.92 | 71.23 |
| otsu_dilated | 2.68 | 4.14 | 1.73 | 9.07 | +0.06 | 16.71 | 71.03 |
| otsu_dilated2 | 2.68 | 4.14 | 1.75 | 10.14 | +0.02 | 16.60 | 70.18 |
| best_thresholds | 4.83 | 7.79 | 2.79 | 12.49 | +0.05 | 16.77 | 69.01 |
| otsu_metal_true_plastic | 2.93 | 4.58 | 1.86 | 9.99 | +0.09 | 16.69 | 70.23 |
| true_metal_otsu_plastic | 5.82 | 9.23 | 3.55 | 13.02 | -0.00 | 16.76 | 69.97 |
| true_binary | 4.54 | 7.09 | 2.88 | 9.42 | +0.04 | 16.54 | 70.20 |
| dilated | 2.80 | 4.36 | 1.78 | 10.79 | +0.10 | 16.70 | 70.27 |
| eroded | 6.02 | 10.14 | 2.95 | 15.53 | +0.11 | 18.43 | 73.55 |
| true_soft | 4.82 | 7.59 | 3.00 | 9.24 | -0.03 | 16.63 | 69.80 |
| true_values | 2.61 | 4.00 | 1.74 | 8.72 | +0.06 | 16.68 | 70.91 |
| ideal | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 | 16.12 | 71.57 |
