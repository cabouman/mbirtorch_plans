# Measured scan at 0.58 mm voxels

Output of `measure_nsi.py` for the arms of `nsi_arms.py`, with mbirtorch 0.2.1 on 2026-12-28.
`nsi_arms.md` describes the scans, the arms, and the measures.

Plastic attenuation: 0.01983 per mm.
Voxels of each region: plastic 84494, near 38680, far 45814, part 1 22519, part 2 6167, part 3 4046, part 4 5948, streaks 14815, unaffected 34189, edge 5497, air 306335.

Voxels of each pocket: [2235, 564, 144, 77].

Share of the views in which the ray through a voxel meets no metal:

| region | minimum | 10th percentile | median |
|---|---|---|---|
| plastic | 0.10 | 0.55 | 0.89 |
| near | 0.10 | 0.44 | 0.71 |
| edge | 0.00 | 0.00 | 0.12 |

Percentiles of the direct reconstruction in the plastic, divided by the plastic attenuation:

| plastic voxels | count | 0% | 0.1% | 1% | 50% | 99% | 99.9% | 100% |
|---|---|---|---|---|---|---|---|---|
| 1 to 2 voxels from a pocket | 2603 | -1.42 | -1.29 | -0.79 | 1.42 | 2.88 | 3.13 | 3.56 |
| 2 to 3 voxels from a pocket | 3871 | -1.24 | -1.10 | -0.60 | 1.15 | 2.16 | 2.50 | 2.56 |
| the voxels of the measures | 84494 | -1.04 | -0.33 | 0.22 | 1.00 | 1.49 | 1.86 | 2.31 |

Median value of the direct reconstruction in each pocket, divided by the plastic attenuation: 9.5, 11.9, 12.7, 14.4.

Segmentation of each pass, compared with the 3020 voxels of the pockets:

| arm | pass | masks | thresholds / plastic | false metal | false metal beyond 2 voxels | missed metal | metal content outside the mask (%) | plastic voxels with a wrong label, in streaks | the same, outside streaks |
|---|---|---|---|---|---|---|---|---|---|
| otsu | 1 | Otsu | 0.52, 5.43 | 167 | 0 | 110 | 15.0 | 2318 | 5 |
| otsu | 2 | Otsu | 0.52, 5.60 | 45 | 0 | 379 | 22.4 | 479 | 92 |
| otsu | 3 | Otsu | 0.51, 5.60 | 22 | 0 | 560 | 26.8 | 380 | 87 |
| otsu_seed1 | 1 | Otsu | 0.52, 5.43 | 167 | 0 | 110 | 15.0 | 2318 | 5 |
| otsu_seed1 | 2 | Otsu | 0.52, 5.60 | 46 | 0 | 374 | 22.3 | 454 | 90 |
| otsu_seed1 | 3 | Otsu | 0.51, 5.60 | 23 | 0 | 565 | 26.9 | 358 | 84 |
| otsu_grown | 1 | Otsu | 0.52, 5.43 | 167 | 0 | 110 | 15.0 | 2318 | 5 |
| otsu_grown | 1 | used |  | 2138 | 0 | 0 | 0.3 | 2318 | 5 |
| otsu_grown | 2 | Otsu | 0.52, 5.61 | 99 | 0 | 161 | 16.9 | 427 | 90 |
| otsu_grown | 2 | used |  | 2006 | 0 | 0 | 0.4 | 427 | 90 |
| otsu_grown | 3 | Otsu | 0.51, 5.81 | 59 | 0 | 261 | 19.6 | 321 | 83 |
| otsu_grown | 3 | used |  | 1838 | 0 | 0 | 0.7 | 321 | 83 |
| otsu_grown2 | 1 | Otsu | 0.52, 5.43 | 167 | 0 | 110 | 15.0 | 2318 | 5 |
| otsu_grown2 | 1 | used |  | 4586 | 0 | 0 | 0.0 | 2318 | 5 |
| otsu_grown2 | 2 | Otsu | 0.52, 5.60 | 118 | 0 | 152 | 16.5 | 445 | 87 |
| otsu_grown2 | 2 | used |  | 4484 | 0 | 0 | 0.0 | 445 | 87 |
| otsu_grown2 | 3 | Otsu | 0.51, 5.81 | 67 | 0 | 217 | 18.5 | 377 | 86 |
| otsu_grown2 | 3 | used |  | 4309 | 0 | 0 | 0.0 | 377 | 86 |
| pocket | 1 | Otsu | 0.52, 5.43 | 167 | 0 | 110 | 15.0 | 2318 | 5 |
| pocket | 1 | used |  | 0 | 0 | 0 | 15.4 | 0 | 0 |
| pocket | 2 | Otsu | 0.50, 5.74 | 17 | 0 | 413 | 23.5 | 397 | 82 |
| pocket | 2 | used |  | 0 | 0 | 0 | 15.4 | 0 | 0 |
| pocket | 3 | Otsu | 0.52, 5.85 | 12 | 0 | 535 | 26.3 | 386 | 90 |
| pocket | 3 | used |  | 0 | 0 | 0 | 15.4 | 0 | 0 |
| pocket_soft | 1 | Otsu | 0.52, 5.43 | 167 | 0 | 110 | 15.0 | 2318 | 5 |
| pocket_soft | 1 | used |  | 0 | 0 | 0 | 15.4 | 0 | 0 |
| pocket_soft | 2 | Otsu | 0.52, 5.45 | 28 | 0 | 543 | 26.2 | 546 | 94 |
| pocket_soft | 2 | used |  | 0 | 0 | 0 | 15.4 | 0 | 0 |
| pocket_soft | 3 | Otsu | 0.51, 5.14 | 26 | 0 | 653 | 29.1 | 479 | 90 |
| pocket_soft | 3 | used |  | 0 | 0 | 0 | 15.4 | 0 | 0 |
| pocket_grown | 1 | Otsu | 0.52, 5.43 | 167 | 0 | 110 | 15.0 | 2318 | 5 |
| pocket_grown | 1 | used |  | 2048 | 0 | 0 | 0.0 | 0 | 0 |
| pocket_grown | 2 | Otsu | 0.52, 5.82 | 66 | 0 | 203 | 18.3 | 393 | 91 |
| pocket_grown | 2 | used |  | 2048 | 0 | 0 | 0.0 | 0 | 0 |
| pocket_grown | 3 | Otsu | 0.51, 6.08 | 41 | 0 | 310 | 20.9 | 314 | 83 |
| pocket_grown | 3 | used |  | 2048 | 0 | 0 | 0.0 | 0 | 0 |
| pocket_shrunk | 1 | Otsu | 0.52, 5.43 | 167 | 0 | 110 | 15.0 | 2318 | 5 |
| pocket_shrunk | 1 | used |  | 0 | 0 | 1714 | 58.7 | 0 | 0 |
| pocket_shrunk | 2 | Otsu | 0.52, 4.89 | 146 | 0 | 1029 | 40.6 | 1082 | 149 |
| pocket_shrunk | 2 | used |  | 0 | 0 | 1714 | 58.7 | 0 | 0 |
| pocket_shrunk | 3 | Otsu | 0.52, 5.07 | 114 | 0 | 1437 | 54.0 | 1060 | 130 |
| pocket_shrunk | 3 | used |  | 0 | 0 | 1714 | 58.7 | 0 | 0 |
| otsu_mar_weights | 1 | Otsu | 0.52, 5.43 | 167 | 0 | 110 | 15.0 | 2318 | 5 |
| otsu_mar_weights | 2 | Otsu | 0.52, 6.68 | 8 | 0 | 584 | 27.5 | 26 | 94 |
| otsu_mar_weights | 3 | Otsu | 0.51, 6.81 | 6 | 0 | 644 | 29.0 | 25 | 90 |
| otsu_grown_mar_weights | 1 | Otsu | 0.52, 5.43 | 167 | 0 | 110 | 15.0 | 2318 | 5 |
| otsu_grown_mar_weights | 1 | used |  | 2138 | 0 | 0 | 0.3 | 2318 | 5 |
| otsu_grown_mar_weights | 2 | Otsu | 0.52, 6.52 | 36 | 0 | 378 | 22.4 | 24 | 98 |
| otsu_grown_mar_weights | 2 | used |  | 1683 | 0 | 0 | 1.2 | 24 | 98 |
| otsu_grown_mar_weights | 3 | Otsu | 0.52, 6.98 | 14 | 0 | 485 | 25.1 | 24 | 96 |
| otsu_grown_mar_weights | 3 | used |  | 1512 | 0 | 0 | 1.8 | 24 | 96 |
| pocket_mar_weights | 1 | Otsu | 0.52, 5.43 | 167 | 0 | 110 | 15.0 | 2318 | 5 |
| pocket_mar_weights | 1 | used |  | 0 | 0 | 0 | 15.4 | 0 | 0 |
| pocket_mar_weights | 2 | Otsu | 0.51, 6.68 | 10 | 0 | 622 | 28.3 | 26 | 94 |
| pocket_mar_weights | 2 | used |  | 0 | 0 | 0 | 15.4 | 0 | 0 |
| pocket_mar_weights | 3 | Otsu | 0.50, 6.94 | 10 | 0 | 652 | 29.0 | 23 | 88 |
| pocket_mar_weights | 3 | used |  | 0 | 0 | 0 | 15.4 | 0 | 0 |
| otsu_no_positivity | 1 | Otsu | 0.52, 5.43 | 167 | 0 | 110 | 15.0 | 2318 | 5 |
| otsu_no_positivity | 2 | Otsu | 0.51, 5.58 | 46 | 0 | 371 | 22.2 | 434 | 84 |
| otsu_no_positivity | 3 | Otsu | 0.51, 5.58 | 23 | 0 | 561 | 26.8 | 347 | 83 |

RMS difference from the scan without metal, in percent of the plastic attenuation:

| arm | plastic | near | far | part 1 | part 2 | part 3 | part 4 | streaks | unaffected | edge | air | mean difference, near |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| direct | 17.74 | 24.33 | 8.96 | 30.51 | 15.70 | 7.11 | 6.12 | 41.73 | 2.65 | 72.14 | 3.92 | +0.94 |
| mbir | 18.25 | 25.26 | 8.70 | 31.11 | 17.44 | 10.91 | 9.44 | 41.83 | 3.25 | 69.10 | 2.44 | +0.88 |
| otsu | 9.46 | 13.23 | 4.15 | 15.90 | 9.40 | 8.10 | 6.75 | 20.71 | 3.14 | 44.18 | 1.44 | +0.78 |
| otsu_seed1 | 9.53 | 13.33 | 4.16 | 16.01 | 9.52 | 8.16 | 6.78 | 20.88 | 3.14 | 44.26 | 1.45 | +0.79 |
| otsu_grown | 8.20 | 11.38 | 3.84 | 13.43 | 8.70 | 7.56 | 6.54 | 17.73 | 3.12 | 37.36 | 1.46 | +0.61 |
| otsu_grown2 | 8.79 | 12.26 | 3.94 | 14.68 | 9.11 | 7.29 | 6.27 | 19.24 | 3.08 | 40.35 | 1.50 | +0.52 |
| pocket | 9.19 | 12.83 | 4.08 | 15.24 | 9.57 | 8.33 | 6.99 | 20.07 | 3.15 | 43.28 | 1.44 | +0.74 |
| pocket_soft | 10.36 | 14.53 | 4.42 | 17.27 | 11.25 | 9.07 | 7.59 | 22.89 | 3.22 | 46.40 | 1.46 | +0.77 |
| pocket_grown | 8.21 | 11.41 | 3.82 | 13.43 | 8.85 | 7.60 | 6.55 | 17.76 | 3.11 | 37.50 | 1.45 | +0.60 |
| pocket_shrunk | 17.38 | 24.68 | 6.53 | 26.14 | 27.05 | 18.76 | 19.42 | 37.82 | 3.39 | 64.08 | 1.64 | +0.79 |
| mbir_transmission | 16.46 | 23.21 | 6.68 | 28.40 | 16.45 | 10.84 | 9.49 | 37.56 | 3.38 | 66.81 | 1.69 | +0.96 |
| mbir_mar_weights_gamma1 | 12.54 | 17.90 | 4.41 | 21.75 | 13.58 | 8.65 | 7.13 | 28.35 | 3.41 | 59.11 | 1.37 | +0.83 |
| mbir_mar_weights | 5.40 | 7.11 | 3.33 | 8.06 | 7.40 | 4.60 | 3.38 | 10.60 | 3.40 | 29.41 | 1.33 | +0.67 |
| mbir_mar_weights_gamma10 | 3.44 | 3.62 | 3.28 | 3.83 | 3.77 | 2.90 | 3.04 | 4.84 | 3.40 | 26.31 | 1.32 | +0.70 |
| mbir_mar_weights_gamma30 | 3.62 | 3.96 | 3.30 | 4.02 | 4.56 | 3.56 | 3.24 | 5.27 | 3.40 | 39.48 | 1.32 | +0.71 |
| mbir_mar_weights_gamma10_pocket | 3.58 | 3.89 | 3.31 | 3.96 | 4.31 | 3.34 | 3.46 | 5.16 | 3.40 | 23.71 | 1.32 | +0.70 |
| mbir_mar_weights_gamma10_pocket_shrunk | 7.16 | 9.81 | 3.65 | 10.78 | 9.26 | 9.33 | 6.15 | 14.27 | 3.37 | 36.93 | 1.33 | +0.63 |
| mbir_mar_weights_pocket | 5.47 | 7.23 | 3.34 | 8.10 | 7.67 | 4.85 | 3.79 | 10.74 | 3.40 | 29.55 | 1.33 | +0.67 |
| mbir_mar_weights_otsu_start | 5.43 | 7.17 | 3.33 | 8.13 | 7.47 | 4.61 | 3.38 | 10.70 | 3.40 | 29.62 | 1.33 | +0.67 |
| no_correction_mar_weights | 5.74 | 7.64 | 3.39 | 8.83 | 7.52 | 4.62 | 3.38 | 11.60 | 3.39 | 30.68 | 1.33 | +0.67 |
| otsu_mar_weights | 4.60 | 5.80 | 3.26 | 6.60 | 5.69 | 3.99 | 3.02 | 8.58 | 3.37 | 24.47 | 1.32 | +0.66 |
| otsu_grown_mar_weights | 4.29 | 5.24 | 3.27 | 5.84 | 5.27 | 3.97 | 3.12 | 7.61 | 3.41 | 22.16 | 1.32 | +0.63 |
| pocket_mar_weights | 4.55 | 5.72 | 3.27 | 6.48 | 5.65 | 4.00 | 3.08 | 8.43 | 3.38 | 24.32 | 1.32 | +0.65 |
| mbir_no_positivity | 18.95 | 26.65 | 7.90 | 33.01 | 17.59 | 11.20 | 9.34 | 43.96 | 3.24 | 83.02 | 2.94 | +0.92 |
| otsu_no_positivity | 9.45 | 13.24 | 4.07 | 15.92 | 9.41 | 8.07 | 6.67 | 20.71 | 3.13 | 46.41 | 1.98 | +0.78 |
| mbir_mar_weights_no_positivity | 5.95 | 8.01 | 3.33 | 9.14 | 8.48 | 4.62 | 3.39 | 12.08 | 3.39 | 33.19 | 1.94 | +0.66 |

The same difference for ranges of the distance from metal, for the voxels farther than 1.2 mm from air, over [86528, 7096, 21261, 58171] voxels:

| arm | 1.2 to 20 mm | 1.2 to 2.4 mm | 2.4 to 5 mm | 5 to 20 mm |
|---|---|---|---|---|
| direct | 20.26 | 47.25 | 24.77 | 10.69 |
| mbir | 20.55 | 47.22 | 25.86 | 10.58 |
| otsu | 11.22 | 28.59 | 13.19 | 4.89 |
| otsu_seed1 | 11.27 | 28.69 | 13.30 | 4.89 |
| otsu_grown | 9.95 | 25.81 | 11.29 | 4.40 |
| otsu_grown2 | 10.54 | 27.39 | 12.05 | 4.53 |
| pocket | 10.92 | 27.92 | 12.77 | 4.78 |
| pocket_soft | 12.31 | 31.42 | 14.55 | 5.26 |
| pocket_grown | 9.94 | 25.75 | 11.31 | 4.38 |
| pocket_shrunk | 20.07 | 49.18 | 25.24 | 8.45 |
| mbir_transmission | 19.00 | 46.53 | 23.63 | 8.29 |
| mbir_mar_weights_gamma1 | 15.27 | 40.66 | 17.83 | 5.39 |
| mbir_mar_weights | 6.71 | 18.07 | 6.68 | 3.30 |
| mbir_mar_weights_gamma10 | 3.83 | 8.07 | 3.38 | 3.11 |
| mbir_mar_weights_gamma30 | 4.08 | 8.89 | 3.73 | 3.17 |
| mbir_mar_weights_gamma10_pocket | 3.99 | 8.40 | 3.69 | 3.17 |
| mbir_mar_weights_gamma10_pocket_shrunk | 8.78 | 23.22 | 9.52 | 3.96 |
| mbir_mar_weights_pocket | 6.79 | 18.18 | 6.83 | 3.33 |
| mbir_mar_weights_otsu_start | 6.76 | 18.22 | 6.74 | 3.30 |
| no_correction_mar_weights | 7.12 | 19.11 | 7.25 | 3.41 |
| otsu_mar_weights | 5.60 | 14.57 | 5.43 | 3.17 |
| otsu_grown_mar_weights | 5.20 | 13.28 | 4.89 | 3.15 |
| pocket_mar_weights | 5.55 | 14.41 | 5.35 | 3.16 |
| mbir_no_positivity | 22.04 | 54.39 | 26.97 | 9.79 |
| otsu_no_positivity | 11.21 | 28.75 | 13.15 | 4.78 |
| mbir_mar_weights_no_positivity | 7.44 | 20.29 | 7.56 | 3.35 |

Mean value (standard deviation) inside each metal part, divided by the plastic attenuation, over [1010, 228, 45, 23] voxels:

| arm | part 1 | part 2 | part 3 | part 4 |
|---|---|---|---|---|
| direct | 10.5 (1.1) | 12.7 (0.8) | 15.1 (0.5) | 17.1 (0.3) |
| mbir | 11.3 (1.8) | 12.8 (1.2) | 15.8 (1.6) | 18.2 (2.5) |
| otsu | 10.7 (0.8) | 10.2 (0.4) | 11.7 (0.8) | 13.1 (1.4) |
| otsu_seed1 | 10.7 (0.8) | 10.2 (0.4) | 11.7 (0.7) | 13.1 (1.4) |
| otsu_grown | 11.2 (1.2) | 11.9 (0.8) | 14.5 (1.2) | 16.8 (2.2) |
| otsu_grown2 | 11.3 (1.2) | 12.0 (0.9) | 14.8 (1.3) | 17.2 (2.2) |
| pocket | 11.7 (1.0) | 11.1 (0.5) | 12.8 (1.0) | 14.3 (1.8) |
| pocket_soft | 9.7 (1.1) | 8.3 (0.4) | 9.4 (0.8) | 10.6 (1.3) |
| pocket_grown | 12.0 (1.2) | 12.4 (0.7) | 14.8 (1.2) | 17.0 (2.2) |
| pocket_shrunk | 2.5 (2.3) | 3.2 (3.1) | 2.3 (3.1) | 0.2 (0.8) |
| mbir_transmission | 12.1 (1.9) | 13.0 (1.2) | 15.8 (1.7) | 18.3 (2.7) |
| mbir_mar_weights_gamma1 | 14.4 (2.0) | 13.4 (1.2) | 15.9 (1.5) | 18.5 (2.7) |
| mbir_mar_weights | 16.3 (1.6) | 15.8 (1.0) | 16.8 (0.5) | 19.7 (0.8) |
| mbir_mar_weights_gamma10 | 12.3 (0.9) | 13.8 (0.7) | 18.2 (0.6) | 15.3 (0.8) |
| mbir_mar_weights_gamma30 | 12.3 (1.0) | 13.7 (0.7) | 18.6 (0.5) | 16.1 (0.8) |
| mbir_mar_weights_gamma10_pocket | 12.3 (0.9) | 14.1 (0.7) | 18.4 (0.6) | 15.5 (0.9) |
| mbir_mar_weights_gamma10_pocket_shrunk | 17.5 (1.6) | 17.8 (1.5) | 22.7 (0.5) | 21.3 (1.4) |
| mbir_mar_weights_pocket | 16.4 (1.6) | 15.9 (1.0) | 16.8 (0.5) | 19.7 (0.8) |
| mbir_mar_weights_otsu_start | 15.8 (1.8) | 15.6 (1.1) | 16.8 (0.5) | 19.7 (0.8) |
| no_correction_mar_weights | 14.5 (1.9) | 15.4 (1.1) | 16.9 (0.5) | 19.7 (0.7) |
| otsu_mar_weights | 13.8 (0.9) | 13.6 (0.7) | 14.5 (0.2) | 16.4 (0.2) |
| otsu_grown_mar_weights | 14.4 (1.2) | 14.6 (0.7) | 16.5 (0.2) | 19.2 (0.2) |
| pocket_mar_weights | 13.9 (0.9) | 13.8 (0.6) | 14.8 (0.2) | 16.7 (0.3) |
| mbir_no_positivity | 11.2 (1.7) | 12.8 (1.2) | 15.8 (1.6) | 18.2 (2.5) |
| otsu_no_positivity | 10.7 (0.8) | 10.2 (0.4) | 11.7 (0.7) | 13.1 (1.4) |
| mbir_mar_weights_no_positivity | 11.6 (2.6) | 12.8 (1.2) | 16.0 (0.6) | 19.3 (0.8) |

Volume of each metal part divided by the volume of its pocket (Dice coefficient of the two):

| arm | part 1 | part 2 | part 3 | part 4 |
|---|---|---|---|---|
| direct | 1.00 (0.96) | 0.88 (0.92) | 0.81 (0.90) | 0.78 (0.91) |
| mbir | 0.91 (0.93) | 0.87 (0.91) | 0.81 (0.90) | 0.79 (0.92) |
| otsu | 0.78 (0.86) | 0.75 (0.85) | 0.78 (0.86) | 0.79 (0.92) |
| otsu_seed1 | 0.78 (0.86) | 0.75 (0.85) | 0.80 (0.87) | 0.79 (0.92) |
| otsu_grown | 0.90 (0.93) | 0.82 (0.91) | 0.78 (0.88) | 0.78 (0.91) |
| otsu_grown2 | 0.92 (0.94) | 0.84 (0.91) | 0.80 (0.90) | 0.78 (0.91) |
| pocket | 0.79 (0.87) | 0.80 (0.89) | 0.77 (0.88) | 0.78 (0.91) |
| pocket_soft | 0.73 (0.83) | 0.81 (0.88) | 0.81 (0.89) | 0.80 (0.92) |
| pocket_grown | 0.87 (0.92) | 0.81 (0.90) | 0.77 (0.88) | 0.78 (0.91) |
| pocket_shrunk | 1.37 (0.65) | 1.27 (0.69) | 1.50 (0.61) | 10.04 (0.12) |
| mbir_transmission | 0.86 (0.90) | 0.85 (0.91) | 0.81 (0.90) | 0.79 (0.92) |
| mbir_mar_weights_gamma1 | 0.78 (0.86) | 0.83 (0.90) | 0.81 (0.90) | 0.79 (0.92) |
| mbir_mar_weights | 0.78 (0.87) | 0.80 (0.89) | 0.77 (0.88) | 0.75 (0.89) |
| mbir_mar_weights_gamma10 | 1.13 (0.93) | 1.03 (0.95) | 0.88 (0.90) | 0.72 (0.85) |
| mbir_mar_weights_gamma30 | 1.18 (0.91) | 1.15 (0.90) | 1.02 (0.94) | 0.92 (0.90) |
| mbir_mar_weights_gamma10_pocket | 1.14 (0.93) | 1.02 (0.95) | 0.83 (0.91) | 0.69 (0.85) |
| mbir_mar_weights_gamma10_pocket_shrunk | 0.81 (0.89) | 0.86 (0.93) | 0.60 (0.76) | 0.69 (0.85) |
| mbir_mar_weights_pocket | 0.78 (0.87) | 0.80 (0.89) | 0.77 (0.88) | 0.75 (0.89) |
| mbir_mar_weights_otsu_start | 0.79 (0.87) | 0.81 (0.89) | 0.77 (0.88) | 0.75 (0.89) |
| no_correction_mar_weights | 0.82 (0.89) | 0.80 (0.89) | 0.78 (0.88) | 0.76 (0.90) |
| otsu_mar_weights | 0.77 (0.86) | 0.78 (0.88) | 0.71 (0.83) | 0.68 (0.84) |
| otsu_grown_mar_weights | 0.82 (0.89) | 0.79 (0.88) | 0.73 (0.85) | 0.69 (0.85) |
| pocket_mar_weights | 0.78 (0.87) | 0.77 (0.88) | 0.73 (0.85) | 0.72 (0.87) |
| mbir_no_positivity | 0.92 (0.94) | 0.87 (0.92) | 0.81 (0.90) | 0.79 (0.92) |
| otsu_no_positivity | 0.78 (0.86) | 0.75 (0.85) | 0.79 (0.87) | 0.79 (0.92) |
| mbir_mar_weights_no_positivity | 0.83 (0.89) | 0.84 (0.91) | 0.79 (0.89) | 0.76 (0.90) |

Otsu's segmentation of each reconstruction, compared with the pockets:

| arm | Dice coefficient of the metal | false metal | missed metal | metal content outside the mask (%) |
|---|---|---|---|---|
| direct | 0.955 | 167 | 110 | 15.0 |
| mbir | 0.931 | 53 | 343 | 21.4 |
| otsu | 0.873 | 23 | 665 | 29.6 |
| otsu_seed1 | 0.874 | 25 | 658 | 29.4 |
| otsu_grown | 0.930 | 37 | 363 | 22.1 |
| otsu_grown2 | 0.940 | 51 | 294 | 20.4 |
| pocket | 0.887 | 15 | 599 | 27.9 |
| pocket_soft | 0.860 | 29 | 721 | 31.0 |
| pocket_grown | 0.923 | 22 | 412 | 23.4 |
| pocket_shrunk | 0.559 | 177 | 1780 | 64.0 |
| mbir_transmission | 0.910 | 49 | 457 | 24.1 |
| mbir_mar_weights_gamma1 | 0.876 | 26 | 645 | 29.1 |
| mbir_mar_weights | 0.880 | 12 | 636 | 28.8 |
| mbir_mar_weights_gamma10 | 0.928 | 400 | 62 | 11.5 |
| mbir_mar_weights_gamma30 | 0.901 | 613 | 41 | 9.3 |
| mbir_mar_weights_gamma10_pocket | 0.929 | 403 | 51 | 11.3 |
| mbir_mar_weights_gamma10_pocket_shrunk | 0.900 | 15 | 535 | 26.6 |
| mbir_mar_weights_pocket | 0.882 | 11 | 631 | 28.7 |
| mbir_mar_weights_otsu_start | 0.885 | 12 | 612 | 28.2 |
| no_correction_mar_weights | 0.896 | 20 | 555 | 26.7 |
| otsu_mar_weights | 0.879 | 6 | 645 | 29.0 |
| otsu_grown_mar_weights | 0.898 | 9 | 550 | 26.6 |
| pocket_mar_weights | 0.878 | 11 | 650 | 29.0 |
| mbir_no_positivity | 0.935 | 60 | 315 | 20.8 |
| otsu_no_positivity | 0.876 | 25 | 646 | 29.1 |
| mbir_mar_weights_no_positivity | 0.894 | 44 | 541 | 26.3 |
