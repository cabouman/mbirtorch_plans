# Summary of otsu_vs_true.py

Output of `summarize_otsu_vs_true.py` for four measures.  The run names give the phantom, the spectrum,
and the photons per ray.  `none` means no noise.

artifact_all, in percent of the plastic attenuation:

| run | MBIR, no MAR | Otsu | Otsu, seed 1 | Otsu, metal dilated | Otsu, metal dilated 2 | best thresholds | Otsu metal, true plastic | true metal, Otsu plastic | true labels | true, metal dilated | true, metal eroded | true fractions | true fractions and metal values | MAR weights, Otsu | MAR weights, true | Otsu with MAR weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| iron_aluminum_150kV_Al1mm_1e5 | 10.55 | 9.22 | 9.22 | 9.18 | 9.22 | 8.61 | 10.39 | 8.47 | 8.46 | 8.47 | 12.59 | 8.15 | 8.32 | 2.20 | 2.94 | 4.27 |
| iron_aluminum_200kV_Cu0.9mm_1e5 | 4.78 | 3.70 | 3.68 | 4.21 | 4.25 | 3.82 | 4.03 | 4.01 | 3.73 | 3.70 | 9.22 | 3.66 | 3.75 | 0.87 | 1.19 | 1.32 |
| large_metal_150kV_Al1mm_1e5 | 15.53 | 9.95 | 9.96 | 9.98 | 10.13 | 9.87 | 10.19 | 9.96 | 10.12 | 10.18 | 16.78 | 9.75 | 10.24 | 5.25 | 4.74 | 0.87 |
| large_metal_200kV_Cu0.9mm_1e5 | 9.00 | 4.97 | 4.97 | 5.32 | 5.55 | 4.95 | 4.98 | 4.94 | 4.98 | 5.22 | 11.96 | 4.72 | 4.82 | 4.00 | 3.86 | 0.48 |
| rods_150kV_Al1mm_1e5 | 11.33 | 6.80 | 6.81 | 6.63 | 6.77 | 6.76 | 6.84 | 6.79 | 6.82 | 6.55 | 16.50 | 6.54 | 6.59 | 4.62 | 4.20 | 0.66 |
| rods_200kV_Cu0.9mm_1e5 | 6.25 | 3.62 | 3.61 | 3.41 | 3.54 | 3.61 | 3.57 | 3.62 | 3.58 | 3.36 | 13.56 | 3.44 | 3.28 | 2.92 | 2.81 | 0.37 |
| rods_200kV_Cu0.9mm_none | 6.23 | 3.56 | 3.55 | 3.38 | 3.50 | 3.57 | 3.53 | 3.56 | 3.54 | 3.33 | 13.52 | 3.40 | 3.26 | 2.93 | 2.72 |  |
| two_metals_150kV_Al1mm_1e5 | 4.90 | 3.28 | 3.31 | 3.31 | 3.37 | 3.33 | 3.44 | 4.28 | 3.88 | 3.18 | 14.80 | 3.98 | 3.21 | 1.06 | 1.60 | 0.75 |
| two_metals_200kV_Cu0.9mm_1e5 | 1.85 | 1.38 | 1.46 | 1.39 | 1.39 | 1.39 | 1.54 | 2.54 | 2.02 | 1.39 | 14.32 | 2.33 | 1.42 | 0.32 | 0.59 | 0.49 |
| two_metals_200kV_Cu0.9mm_none | 1.84 | 1.31 | 1.38 | 1.35 | 1.35 | 1.32 | 1.41 | 2.48 | 1.99 | 1.33 | 14.23 | 2.26 | 1.36 | 0.32 | 0.56 |  |
| wires_150kV_Al1mm_1e5 | 9.32 | 8.34 | 8.39 | 7.45 | 7.39 | 9.75 | 7.80 | 10.90 | 9.55 | 7.56 | 11.16 | 9.40 | 7.47 | 0.66 | 1.20 | 0.52 |
| wires_150kV_Al1mm_none | 9.31 | 8.32 | 8.35 | 7.44 | 7.37 | 9.73 | 7.79 | 10.87 | 9.54 | 7.53 | 11.15 | 9.39 | 7.46 | 0.62 | 1.19 |  |
| wires_200kV_Cu0.9mm_1e5 | 3.20 | 3.85 | 3.88 | 2.73 | 2.75 | 5.51 | 3.00 | 5.91 | 4.62 | 2.85 | 6.02 | 4.93 | 2.60 | 0.36 | 0.38 | 0.37 |
| wires_200kV_Cu0.9mm_none | 3.20 | 3.79 | 3.82 | 2.68 | 2.68 | 4.83 | 2.93 | 5.82 | 4.54 | 2.80 | 6.02 | 4.82 | 2.61 | 0.33 | 0.38 |  |

Dice coefficient of the metal masks of Otsu in each pass of the otsu arm:

| run | pass 1 | pass 2 | pass 3 |
|---|---|---|---|
| iron_aluminum_150kV_Al1mm_1e5 | 0.84, 1.00 | 0.00, 0.34 | 0.00, 0.35 |
| iron_aluminum_200kV_Cu0.9mm_1e5 | 0.84, 1.00 | 0.00, 0.34 | 0.91, 0.99 |
| large_metal_150kV_Al1mm_1e5 | 0.99 | 1.00 | 0.99 |
| large_metal_200kV_Cu0.9mm_1e5 | 0.99 | 1.00 | 1.00 |
| rods_150kV_Al1mm_1e5 | 0.98 | 0.99 | 0.99 |
| rods_200kV_Cu0.9mm_1e5 | 0.99 | 1.00 | 0.99 |
| rods_200kV_Cu0.9mm_none | 0.99 | 1.00 | 0.99 |
| two_metals_150kV_Al1mm_1e5 | 0.93, 0.98 | 0.96, 0.98 | 0.96, 0.97 |
| two_metals_200kV_Cu0.9mm_1e5 | 0.93, 0.98 | 0.96, 0.99 | 0.96, 0.99 |
| two_metals_200kV_Cu0.9mm_none | 0.93, 0.99 | 0.96, 0.99 | 0.96, 0.99 |
| wires_150kV_Al1mm_1e5 | 0.68 | 0.83 | 0.72 |
| wires_150kV_Al1mm_none | 0.68 | 0.83 | 0.73 |
| wires_200kV_Cu0.9mm_1e5 | 0.70 | 0.81 | 0.74 |
| wires_200kV_Cu0.9mm_none | 0.70 | 0.81 | 0.74 |

Errors of the labels of Otsu in passes 1 and 3 of the otsu arm, in voxels.  Wrong labels count voxels more than 2 voxels from metal:

| run | true metal | streak region | missed metal, pass 1 | false metal, edge, pass 1 | false metal, far, pass 1 | wrong, in streaks, pass 1 | wrong, outside streaks, pass 1 | missed metal, pass 3 | false metal, edge, pass 3 | false metal, far, pass 3 | wrong, in streaks, pass 3 | wrong, outside streaks, pass 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| iron_aluminum_150kV_Al1mm_1e5 | 1641 | 5943 | 10 | 169 | 24 | 481 | 84 | 560 | 0 | 0 | 380 | 166 |
| iron_aluminum_200kV_Cu0.9mm_1e5 | 1641 | 1373 | 21 | 171 | 7 | 122 | 36 | 6 | 85 | 3 | 50 | 106 |
| large_metal_150kV_Al1mm_1e5 | 1175 | 10497 | 0 | 25 | 0 | 988 | 88 | 9 | 5 | 0 | 384 | 177 |
| large_metal_200kV_Cu0.9mm_1e5 | 1175 | 3973 | 0 | 17 | 0 | 471 | 48 | 4 | 5 | 0 | 71 | 118 |
| rods_150kV_Al1mm_1e5 | 403 | 8144 | 0 | 16 | 0 | 767 | 148 | 7 | 0 | 0 | 130 | 177 |
| rods_200kV_Cu0.9mm_1e5 | 403 | 2985 | 0 | 12 | 0 | 160 | 46 | 5 | 1 | 0 | 17 | 125 |
| rods_200kV_Cu0.9mm_none | 403 | 2985 | 0 | 12 | 0 | 155 | 38 | 4 | 1 | 0 | 17 | 122 |
| two_metals_150kV_Al1mm_1e5 | 698 | 1611 | 4 | 79 | 3 | 19 | 60 | 1 | 37 | 0 | 20 | 182 |
| two_metals_200kV_Cu0.9mm_1e5 | 698 | 89 | 11 | 70 | 2 | 0 | 14 | 3 | 40 | 0 | 0 | 93 |
| two_metals_200kV_Cu0.9mm_none | 698 | 89 | 10 | 68 | 2 | 0 | 10 | 2 | 41 | 2 | 0 | 85 |
| wires_150kV_Al1mm_1e5 | 82 | 5572 | 0 | 66 | 11 | 347 | 459 | 1 | 52 | 9 | 543 | 1647 |
| wires_150kV_Al1mm_none | 82 | 5572 | 0 | 66 | 11 | 337 | 453 | 1 | 51 | 9 | 514 | 1538 |
| wires_200kV_Cu0.9mm_1e5 | 82 | 296 | 0 | 66 | 4 | 5 | 138 | 0 | 51 | 6 | 20 | 601 |
| wires_200kV_Cu0.9mm_none | 82 | 296 | 0 | 66 | 4 | 5 | 136 | 0 | 51 | 6 | 19 | 568 |

Metal content outside the metal masks in the last pass, in percent of the total metal content:

| run | Otsu | Otsu, metal dilated | Otsu, metal dilated 2 | best thresholds | Otsu metal, true plastic | true metal, Otsu plastic | true labels | true, metal dilated | true, metal eroded |
|---|---|---|---|---|---|---|---|---|---|
| iron_aluminum_150kV_Al1mm_1e5 | 14.4 | 11.6 | 11.6 | 1.4 | 14.2 | 3.0 | 3.0 | 0.0 | 20.1 |
| iron_aluminum_200kV_Cu0.9mm_1e5 | 0.9 | 9.2 | 9.2 | 1.0 | 0.9 | 3.0 | 3.0 | 0.0 | 19.9 |
| large_metal_150kV_Al1mm_1e5 | 3.6 | 0.0 | 0.0 | 3.3 | 3.6 | 3.4 | 3.4 | 0.0 | 22.3 |
| large_metal_200kV_Cu0.9mm_1e5 | 3.4 | 0.0 | 0.0 | 3.2 | 3.4 | 3.4 | 3.4 | 0.0 | 22.3 |
| rods_150kV_Al1mm_1e5 | 7.8 | 0.0 | 0.0 | 7.4 | 7.4 | 6.9 | 6.9 | 0.0 | 41.7 |
| rods_200kV_Cu0.9mm_1e5 | 7.4 | 0.0 | 0.0 | 6.6 | 7.3 | 6.9 | 6.9 | 0.0 | 41.7 |
| rods_200kV_Cu0.9mm_none | 7.3 | 0.0 | 0.0 | 7.2 | 7.3 | 6.9 | 6.9 | 0.0 | 41.7 |
| two_metals_150kV_Al1mm_1e5 | 1.9 | 0.0 | 0.0 | 2.3 | 1.9 | 5.9 | 5.9 | 0.0 | 38.3 |
| two_metals_200kV_Cu0.9mm_1e5 | 1.7 | 0.0 | 0.0 | 1.7 | 1.9 | 6.0 | 6.0 | 0.0 | 38.8 |
| two_metals_200kV_Cu0.9mm_none | 1.7 | 0.0 | 0.0 | 2.0 | 2.0 | 6.0 | 6.0 | 0.0 | 38.8 |
| wires_150kV_Al1mm_1e5 | 10.8 | 0.3 | 0.0 | 43.8 | 12.5 | 31.0 | 31.0 | 4.3 | 85.3 |
| wires_150kV_Al1mm_none | 11.3 | 0.2 | 0.0 | 43.8 | 12.5 | 31.0 | 31.0 | 4.3 | 85.3 |
| wires_200kV_Cu0.9mm_1e5 | 10.4 | 0.2 | 0.0 | 39.2 | 10.4 | 31.0 | 31.0 | 4.3 | 85.3 |
| wires_200kV_Cu0.9mm_none | 10.4 | 0.2 | 0.0 | 39.4 | 10.4 | 31.0 | 31.0 | 4.3 | 85.3 |

Otsu's labels of the direct reconstruction of the measured sinogram and of the ideal sinogram, in voxels:

| run | true metal | false metal, measured | false metal, ideal | false metal beyond 2 voxels, measured | false metal beyond 2 voxels, ideal | missed metal, measured | missed metal, ideal | wrong, in streaks, measured | wrong, in streaks, ideal | wrong, outside streaks, measured | wrong, outside streaks, ideal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| iron_aluminum_150kV_Al1mm_1e5 | 1641 | 193 | 148 | 14 | 0 | 10 | 10 | 481 | 109 | 84 | 69 |
| iron_aluminum_200kV_Cu0.9mm_1e5 | 1641 | 178 | 164 | 3 | 0 | 21 | 27 | 122 | 38 | 36 | 16 |
| large_metal_150kV_Al1mm_1e5 | 1175 | 25 | 0 | 0 | 0 | 0 | 0 | 988 | 141 | 88 | 69 |
| large_metal_200kV_Cu0.9mm_1e5 | 1175 | 17 | 1 | 0 | 0 | 0 | 0 | 471 | 38 | 48 | 26 |
| rods_150kV_Al1mm_1e5 | 403 | 16 | 7 | 0 | 0 | 0 | 0 | 767 | 61 | 148 | 97 |
| rods_200kV_Cu0.9mm_1e5 | 403 | 12 | 6 | 0 | 0 | 0 | 0 | 160 | 0 | 46 | 24 |
| rods_200kV_Cu0.9mm_none | 403 | 12 | 8 | 0 | 0 | 0 | 0 | 155 | 1 | 38 | 19 |
| two_metals_150kV_Al1mm_1e5 | 698 | 82 | 67 | 0 | 0 | 4 | 6 | 19 | 2 | 60 | 42 |
| two_metals_200kV_Cu0.9mm_1e5 | 698 | 72 | 70 | 0 | 0 | 11 | 10 | 0 | 0 | 14 | 8 |
| two_metals_200kV_Cu0.9mm_none | 698 | 70 | 70 | 0 | 0 | 10 | 10 | 0 | 0 | 10 | 8 |
| wires_150kV_Al1mm_1e5 | 82 | 77 | 59 | 0 | 0 | 0 | 0 | 347 | 179 | 459 | 469 |
| wires_150kV_Al1mm_none | 82 | 77 | 59 | 0 | 0 | 0 | 0 | 337 | 190 | 453 | 486 |
| wires_200kV_Cu0.9mm_1e5 | 82 | 70 | 59 | 0 | 0 | 0 | 0 | 5 | 0 | 138 | 126 |
| wires_200kV_Cu0.9mm_none | 82 | 70 | 59 | 0 | 0 | 0 | 0 | 5 | 0 | 136 | 125 |

Mean value in the voxels that hold only one metal, in percent of the true value:

| run | metal | fbp | mbir | otsu | true_soft | true_values | ideal | weights_otsu | otsu_mar_weights |
|---|---|---|---|---|---|---|---|---|---|
| iron_aluminum_150kV_Al1mm_1e5 | Al | 73 | 76 | 76 | 72 | 101 | 102 | 78 | 70 |
| iron_aluminum_150kV_Al1mm_1e5 | Fe | 90 | 92 | 90 | 88 | 102 | 101 | 83 | 82 |
| iron_aluminum_200kV_Cu0.9mm_1e5 | Al | 93 | 95 | 94 | 91 | 101 | 101 | 97 | 97 |
| iron_aluminum_200kV_Cu0.9mm_1e5 | Fe | 94 | 96 | 94 | 91 | 101 | 101 | 89 | 87 |
| large_metal_150kV_Al1mm_1e5 | Fe | 90 | 93 | 88 | 89 | 103 | 102 | 81 | 85 |
| large_metal_200kV_Cu0.9mm_1e5 | Fe | 95 | 97 | 92 | 92 | 102 | 101 | 88 | 89 |
| rods_150kV_Al1mm_1e5 | Fe | 85 | 90 | 81 | 81 | 104 | 103 | 71 | 76 |
| rods_200kV_Cu0.9mm_1e5 | Fe | 92 | 96 | 86 | 86 | 103 | 103 | 82 | 82 |
| rods_200kV_Cu0.9mm_none | Fe | 92 | 96 | 86 | 86 | 103 | 103 | 81 |  |
| two_metals_150kV_Al1mm_1e5 | Al | 76 | 77 | 78 | 75 | 101 | 102 | 78 | 77 |
| two_metals_150kV_Al1mm_1e5 | Fe | 81 | 87 | 85 | 79 | 103 | 104 | 73 | 72 |
| two_metals_200kV_Cu0.9mm_1e5 | Al | 95 | 97 | 95 | 93 | 101 | 101 | 97 | 94 |
| two_metals_200kV_Cu0.9mm_1e5 | Fe | 90 | 95 | 93 | 85 | 102 | 104 | 82 | 81 |
| two_metals_200kV_Cu0.9mm_none | Al | 95 | 97 | 95 | 93 | 101 | 101 | 97 |  |
| two_metals_200kV_Cu0.9mm_none | Fe | 90 | 95 | 93 | 85 | 102 | 104 | 82 |  |
| wires_150kV_Al1mm_1e5 | Fe | 71 | 79 | 70 | 75 | 109 | 108 | 50 | 53 |
| wires_150kV_Al1mm_none | Fe | 71 | 79 | 70 | 75 | 109 | 108 | 49 |  |
| wires_200kV_Cu0.9mm_1e5 | Fe | 87 | 95 | 83 | 85 | 106 | 107 | 68 | 65 |
| wires_200kV_Cu0.9mm_none | Fe | 87 | 95 | 83 | 85 | 106 | 107 | 67 |  |

artifact_near, in percent of the plastic attenuation:

| run | MBIR, no MAR | Otsu | Otsu, seed 1 | Otsu, metal dilated | Otsu, metal dilated 2 | best thresholds | Otsu metal, true plastic | true metal, Otsu plastic | true labels | true, metal dilated | true, metal eroded | true fractions | true fractions and metal values | MAR weights, Otsu | MAR weights, true | Otsu with MAR weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| iron_aluminum_150kV_Al1mm_1e5 | 20.58 | 17.55 | 17.58 | 17.83 | 18.07 | 15.87 | 19.25 | 15.33 | 15.48 | 15.47 | 26.27 | 14.55 | 15.45 | 4.99 | 7.18 | 9.70 |
| iron_aluminum_200kV_Cu0.9mm_1e5 | 9.73 | 6.82 | 6.71 | 8.43 | 8.54 | 7.02 | 7.56 | 7.55 | 6.80 | 6.78 | 20.26 | 6.55 | 6.90 | 1.98 | 2.84 | 2.79 |
| large_metal_150kV_Al1mm_1e5 | 32.53 | 18.19 | 18.22 | 18.61 | 19.14 | 18.12 | 18.80 | 18.35 | 18.77 | 18.94 | 36.34 | 17.85 | 19.00 | 12.67 | 11.37 | 1.57 |
| large_metal_200kV_Cu0.9mm_1e5 | 20.93 | 9.85 | 9.83 | 11.08 | 11.81 | 9.79 | 9.90 | 9.80 | 9.89 | 10.77 | 28.10 | 9.24 | 9.36 | 10.00 | 9.62 | 0.86 |
| rods_150kV_Al1mm_1e5 | 24.59 | 12.78 | 12.82 | 12.98 | 13.46 | 12.72 | 13.29 | 12.74 | 13.08 | 12.46 | 37.30 | 12.47 | 12.66 | 10.63 | 9.65 | 1.20 |
| rods_200kV_Cu0.9mm_1e5 | 14.22 | 7.49 | 7.47 | 7.40 | 7.79 | 7.50 | 7.47 | 7.49 | 7.51 | 7.20 | 31.16 | 7.20 | 6.94 | 6.72 | 6.46 | 0.67 |
| rods_200kV_Cu0.9mm_none | 14.18 | 7.40 | 7.39 | 7.37 | 7.75 | 7.46 | 7.41 | 7.43 | 7.46 | 7.16 | 31.11 | 7.17 | 6.93 | 6.76 | 6.25 |  |
| two_metals_150kV_Al1mm_1e5 | 9.06 | 5.37 | 5.43 | 5.10 | 5.42 | 5.44 | 5.57 | 6.97 | 6.31 | 4.91 | 24.89 | 6.35 | 5.09 | 2.58 | 3.64 | 1.57 |
| two_metals_200kV_Cu0.9mm_1e5 | 3.31 | 2.44 | 2.51 | 2.41 | 2.41 | 2.47 | 2.58 | 4.33 | 3.47 | 2.39 | 23.95 | 3.90 | 2.44 | 0.75 | 1.32 | 0.93 |
| two_metals_200kV_Cu0.9mm_none | 3.30 | 2.36 | 2.43 | 2.35 | 2.36 | 2.37 | 2.45 | 4.14 | 3.31 | 2.29 | 23.78 | 3.69 | 2.33 | 0.72 | 1.26 |  |
| wires_150kV_Al1mm_1e5 | 14.13 | 12.48 | 12.55 | 11.13 | 11.02 | 15.24 | 11.81 | 16.84 | 14.65 | 11.45 | 17.35 | 14.33 | 11.17 | 1.10 | 1.82 | 0.83 |
| wires_150kV_Al1mm_none | 14.12 | 12.46 | 12.50 | 11.13 | 11.01 | 15.22 | 11.81 | 16.80 | 14.63 | 11.44 | 17.34 | 14.32 | 11.18 | 1.04 | 1.83 |  |
| wires_200kV_Cu0.9mm_1e5 | 4.95 | 6.02 | 6.08 | 4.24 | 4.26 | 8.89 | 4.68 | 9.38 | 7.22 | 4.45 | 10.10 | 7.82 | 3.95 | 0.60 | 0.60 | 0.52 |
| wires_200kV_Cu0.9mm_none | 4.95 | 5.92 | 5.99 | 4.14 | 4.14 | 7.79 | 4.58 | 9.23 | 7.09 | 4.36 | 10.14 | 7.59 | 4.00 | 0.55 | 0.61 |  |


artifact_streaks, in percent of the plastic attenuation:

| run | MBIR, no MAR | Otsu | Otsu, seed 1 | Otsu, metal dilated | Otsu, metal dilated 2 | best thresholds | Otsu metal, true plastic | true metal, Otsu plastic | true labels | true, metal dilated | true, metal eroded | true fractions | true fractions and metal values | MAR weights, Otsu | MAR weights, true | Otsu with MAR weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| iron_aluminum_150kV_Al1mm_1e5 | 23.56 | 19.43 | 19.46 | 20.34 | 20.59 | 18.41 | 21.43 | 17.72 | 18.04 | 18.06 | 25.58 | 17.07 | 17.95 | 4.54 | 6.72 | 9.09 |
| iron_aluminum_200kV_Cu0.9mm_1e5 | 18.06 | 11.03 | 10.91 | 14.78 | 15.20 | 12.36 | 12.84 | 11.47 | 11.35 | 11.93 | 27.94 | 10.19 | 12.38 | 2.95 | 4.51 | 4.31 |
| large_metal_150kV_Al1mm_1e5 | 27.65 | 16.36 | 16.36 | 16.62 | 16.91 | 16.23 | 16.93 | 16.38 | 16.77 | 16.98 | 28.16 | 16.02 | 17.09 | 10.04 | 9.01 | 1.27 |
| large_metal_200kV_Cu0.9mm_1e5 | 25.84 | 11.08 | 11.03 | 13.07 | 13.92 | 11.00 | 11.24 | 10.93 | 11.26 | 12.71 | 28.35 | 10.25 | 10.82 | 12.30 | 11.80 | 0.89 |
| rods_150kV_Al1mm_1e5 | 23.05 | 10.93 | 10.95 | 11.51 | 11.92 | 10.90 | 11.53 | 10.93 | 11.28 | 11.06 | 30.19 | 10.69 | 11.23 | 10.23 | 9.26 | 1.03 |
| rods_200kV_Cu0.9mm_1e5 | 20.71 | 7.29 | 7.26 | 7.93 | 8.56 | 7.30 | 7.38 | 7.30 | 7.41 | 7.60 | 37.31 | 7.11 | 7.02 | 10.55 | 10.11 | 0.84 |
| rods_200kV_Cu0.9mm_none | 20.67 | 7.20 | 7.16 | 7.90 | 8.53 | 7.23 | 7.33 | 7.22 | 7.37 | 7.56 | 37.21 | 7.07 | 7.00 | 10.59 | 9.76 |  |
| two_metals_150kV_Al1mm_1e5 | 15.41 | 7.93 | 7.99 | 7.59 | 7.93 | 8.02 | 8.14 | 8.56 | 8.44 | 7.32 | 26.96 | 7.57 | 7.55 | 3.24 | 6.67 | 1.67 |
| two_metals_200kV_Cu0.9mm_1e5 | 10.60 | 3.71 | 3.58 | 3.57 | 3.64 | 3.85 | 3.49 | 4.10 | 4.40 | 3.26 | 19.63 | 3.72 | 3.35 | 2.73 | 5.44 | 2.14 |
| two_metals_200kV_Cu0.9mm_none | 10.57 | 3.67 | 3.50 | 3.39 | 3.41 | 3.62 | 3.58 | 3.95 | 4.14 | 3.01 | 19.28 | 3.59 | 3.19 | 2.50 | 5.26 |  |
| wires_150kV_Al1mm_1e5 | 20.21 | 15.05 | 15.07 | 14.29 | 14.34 | 18.14 | 15.34 | 18.98 | 17.44 | 15.03 | 23.17 | 16.52 | 14.51 | 1.39 | 1.94 | 0.91 |
| wires_150kV_Al1mm_none | 20.19 | 15.07 | 15.06 | 14.32 | 14.35 | 18.14 | 15.34 | 18.98 | 17.45 | 15.04 | 23.16 | 16.54 | 14.53 | 1.33 | 1.91 |  |
| wires_200kV_Cu0.9mm_1e5 | 14.98 | 7.81 | 8.03 | 9.09 | 10.10 | 13.59 | 10.02 | 13.03 | 9.39 | 10.83 | 15.57 | 9.23 | 8.70 | 1.85 | 1.73 | 0.67 |
| wires_200kV_Cu0.9mm_none | 14.92 | 7.82 | 8.06 | 9.07 | 10.14 | 12.49 | 9.99 | 13.02 | 9.42 | 10.79 | 15.53 | 9.24 | 8.72 | 1.78 | 1.79 |  |


error_all, in percent of the plastic attenuation:

| run | MBIR, no MAR | Otsu | Otsu, seed 1 | Otsu, metal dilated | Otsu, metal dilated 2 | best thresholds | Otsu metal, true plastic | true metal, Otsu plastic | true labels | true, metal dilated | true, metal eroded | true fractions | true fractions and metal values | MAR weights, Otsu | MAR weights, true | Otsu with MAR weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| iron_aluminum_150kV_Al1mm_1e5 | 17.58 | 13.82 | 13.92 | 15.93 | 16.17 | 15.80 | 16.62 | 14.40 | 15.01 | 15.85 | 19.26 | 14.43 | 15.41 | 8.19 | 8.53 | 8.29 |
| iron_aluminum_200kV_Cu0.9mm_1e5 | 11.62 | 9.51 | 9.57 | 10.57 | 10.72 | 10.62 | 10.64 | 9.20 | 9.76 | 10.59 | 14.87 | 9.27 | 10.28 | 6.20 | 6.44 | 6.31 |
| large_metal_150kV_Al1mm_1e5 | 21.95 | 16.00 | 16.01 | 16.65 | 16.68 | 15.92 | 16.57 | 16.01 | 16.38 | 16.97 | 23.33 | 15.94 | 17.44 | 9.43 | 9.24 | 10.99 |
| large_metal_200kV_Cu0.9mm_1e5 | 14.52 | 10.32 | 10.31 | 11.20 | 11.23 | 10.29 | 10.41 | 10.28 | 10.56 | 11.21 | 17.43 | 10.17 | 11.11 | 7.41 | 7.39 | 7.84 |
| rods_150kV_Al1mm_1e5 | 18.05 | 13.17 | 13.16 | 14.12 | 14.17 | 13.14 | 13.83 | 13.23 | 13.38 | 13.88 | 22.11 | 13.13 | 14.35 | 8.52 | 8.36 | 9.43 |
| rods_200kV_Cu0.9mm_1e5 | 11.50 | 8.68 | 8.68 | 9.33 | 9.35 | 8.75 | 8.76 | 8.71 | 8.76 | 9.24 | 17.18 | 8.68 | 9.38 | 6.24 | 6.23 | 6.33 |
| rods_200kV_Cu0.9mm_none | 11.21 | 8.36 | 8.35 | 9.01 | 9.03 | 8.35 | 8.43 | 8.37 | 8.43 | 8.92 | 16.96 | 8.38 | 9.07 | 5.86 | 5.80 |  |
| two_metals_150kV_Al1mm_1e5 | 12.46 | 11.32 | 11.35 | 11.23 | 11.29 | 11.40 | 11.42 | 9.96 | 10.33 | 11.11 | 18.35 | 9.62 | 10.84 | 6.97 | 7.17 | 6.99 |
| two_metals_200kV_Cu0.9mm_1e5 | 7.93 | 7.36 | 7.43 | 7.19 | 7.21 | 7.36 | 7.54 | 6.57 | 6.79 | 7.18 | 15.95 | 6.43 | 7.19 | 5.13 | 5.33 | 5.21 |
| two_metals_200kV_Cu0.9mm_none | 7.61 | 7.01 | 7.08 | 6.83 | 6.85 | 7.01 | 7.15 | 6.19 | 6.41 | 6.83 | 15.70 | 6.03 | 6.83 | 4.69 | 4.89 |  |
| wires_150kV_Al1mm_1e5 | 30.36 | 29.17 | 29.16 | 29.00 | 28.86 | 28.70 | 28.51 | 28.99 | 28.53 | 28.51 | 31.20 | 28.52 | 28.88 | 7.05 | 9.59 | 7.14 |
| wires_150kV_Al1mm_none | 30.26 | 29.02 | 29.01 | 28.90 | 28.75 | 28.59 | 28.39 | 28.89 | 28.42 | 28.39 | 31.08 | 28.41 | 28.76 | 6.72 | 9.30 |  |
| wires_200kV_Cu0.9mm_1e5 | 17.65 | 17.10 | 17.15 | 16.93 | 16.83 | 16.93 | 16.91 | 17.00 | 16.77 | 16.92 | 18.63 | 16.87 | 16.90 | 5.39 | 6.56 | 5.41 |
| wires_200kV_Cu0.9mm_none | 17.46 | 16.88 | 16.92 | 16.71 | 16.60 | 16.77 | 16.69 | 16.76 | 16.54 | 16.70 | 18.43 | 16.63 | 16.68 | 4.94 | 6.16 |  |

