# Measured scan at 0.29 mm voxels

Output of `measure_nsi.py` for the arms of `nsi_arms.py`, with mbirtorch 0.2.1 on 2026-12-28.
`nsi_arms.md` describes the scans, the arms, and the measures.

Plastic attenuation: 0.01978 per mm.
Voxels of each region: plastic 822548, near 126433, far 696115, part 1 75571, part 2 25144, part 3 13433, part 4 12285, streaks 177292, unaffected 344982, edge 19262, air 2612951.

Voxels of each pocket: [18149, 4653, 1193, 663].

Share of the views in which the ray through a voxel meets no metal:

| region | minimum | 10th percentile | median |
|---|---|---|---|
| plastic | 0.07 | 0.59 | 0.94 |
| near | 0.07 | 0.32 | 0.59 |
| edge | 0.00 | 0.00 | 0.07 |

Percentiles of the direct reconstruction in the plastic, divided by the plastic attenuation:

| plastic voxels | count | 0% | 0.1% | 1% | 50% | 99% | 99.9% | 100% |
|---|---|---|---|---|---|---|---|---|
| 1 to 2 voxels from a pocket | 9301 | -3.49 | -3.10 | -1.79 | 1.76 | 3.62 | 3.92 | 4.11 |
| 2 to 3 voxels from a pocket | 11992 | -3.29 | -2.66 | -1.62 | 1.35 | 2.82 | 2.97 | 3.12 |
| the voxels of the measures | 822548 | -2.70 | -0.82 | 0.24 | 1.00 | 1.67 | 2.19 | 2.69 |

Median value of the direct reconstruction in each pocket, divided by the plastic attenuation: 9.9, 12.3, 14.6, 16.7.

Segmentation of each pass, compared with the 24658 voxels of the pockets:

| arm | pass | masks | thresholds / plastic | false metal | false metal beyond 2 voxels | missed metal | metal content outside the mask (%) | plastic voxels with a wrong label, in streaks | the same, outside streaks |
|---|---|---|---|---|---|---|---|---|---|
| otsu | 1 | Otsu | 0.52, 5.87 | 393 | 0 | 1708 | 12.3 | 19799 | 8 |
| otsu | 2 | Otsu | 0.51, 5.90 | 119 | 0 | 3146 | 17.1 | 2588 | 33 |
| otsu | 3 | Otsu | 0.52, 5.87 | 82 | 0 | 4202 | 20.7 | 1873 | 33 |
| pocket | 1 | Otsu | 0.52, 5.87 | 393 | 0 | 1708 | 12.3 | 19799 | 8 |
| pocket | 1 | used |  | 0 | 0 | 0 | 8.4 | 0 | 0 |
| pocket | 2 | Otsu | 0.51, 6.06 | 51 | 0 | 3121 | 17.0 | 1879 | 28 |
| pocket | 2 | used |  | 0 | 0 | 0 | 8.4 | 0 | 0 |
| pocket | 3 | Otsu | 0.51, 6.13 | 43 | 0 | 3692 | 18.9 | 1397 | 27 |
| pocket | 3 | used |  | 0 | 0 | 0 | 8.4 | 0 | 0 |

RMS difference from the scan without metal, in percent of the plastic attenuation:

| arm | plastic | near | far | part 1 | part 2 | part 3 | part 4 | streaks | unaffected | edge | air | mean difference, near |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| direct | 21.06 | 43.35 | 13.51 | 53.63 | 26.62 | 10.83 | 8.07 | 44.78 | 3.03 | 115.72 | 6.67 | +10.16 |
| otsu | 7.65 | 16.79 | 4.24 | 19.79 | 13.43 | 9.07 | 5.77 | 15.63 | 1.95 | 50.15 | 1.54 | +5.38 |
| pocket | 6.61 | 14.38 | 3.74 | 16.69 | 12.20 | 8.55 | 5.68 | 13.35 | 1.94 | 44.55 | 1.53 | +4.92 |
| mbir_mar_weights | 6.38 | 14.68 | 2.99 | 16.54 | 14.65 | 7.55 | 5.65 | 12.43 | 2.29 | 44.59 | 1.46 | +3.73 |
| mbir_mar_weights_gamma10 | 3.45 | 6.89 | 2.33 | 6.82 | 7.76 | 5.78 | 6.50 | 5.79 | 2.30 | 30.41 | 1.45 | +3.47 |

The same difference for ranges of the distance from metal, for the voxels farther than 1.2 mm from air, over [654832, 64083, 165215, 425534] voxels:

| arm | 1.2 to 20 mm | 1.2 to 2.4 mm | 2.4 to 5 mm | 5 to 20 mm |
|---|---|---|---|---|
| direct | 20.48 | 44.37 | 23.85 | 11.31 |
| otsu | 7.05 | 16.97 | 7.51 | 3.35 |
| pocket | 6.01 | 14.36 | 6.42 | 2.94 |
| mbir_mar_weights | 5.73 | 14.70 | 5.70 | 2.32 |
| mbir_mar_weights_gamma10 | 2.98 | 6.51 | 2.80 | 2.05 |

Mean value (standard deviation) inside each metal part, divided by the plastic attenuation, over [12922, 3147, 713, 394] voxels:

| arm | part 1 | part 2 | part 3 | part 4 |
|---|---|---|---|---|
| direct | 10.6 (1.3) | 12.9 (1.1) | 15.2 (1.2) | 17.2 (0.8) |
| otsu | 10.5 (1.2) | 10.3 (0.9) | 11.7 (0.9) | 13.2 (1.1) |
| pocket | 11.5 (0.9) | 11.6 (0.7) | 13.4 (1.1) | 15.2 (1.3) |
| mbir_mar_weights | 16.0 (1.7) | 15.9 (1.5) | 16.4 (1.3) | 18.6 (1.1) |
| mbir_mar_weights_gamma10 | 12.9 (0.8) | 15.3 (1.0) | 17.2 (1.7) | 16.5 (2.3) |

Volume of each metal part divided by the volume of its pocket (Dice coefficient of the two):

| arm | part 1 | part 2 | part 3 | part 4 |
|---|---|---|---|---|
| direct | 1.00 (0.96) | 0.91 (0.92) | 0.88 (0.91) | 0.88 (0.92) |
| otsu | 0.84 (0.89) | 0.84 (0.89) | 0.84 (0.89) | 0.84 (0.90) |
| pocket | 0.87 (0.91) | 0.86 (0.90) | 0.83 (0.89) | 0.83 (0.89) |
| mbir_mar_weights | 0.86 (0.90) | 0.85 (0.90) | 0.84 (0.89) | 0.83 (0.90) |
| mbir_mar_weights_gamma10 | 1.06 (0.96) | 0.98 (0.95) | 0.89 (0.91) | 0.84 (0.90) |

Otsu's segmentation of each reconstruction, compared with the pockets:

| arm | Dice coefficient of the metal | false metal | missed metal | metal content outside the mask (%) |
|---|---|---|---|---|
| direct | 0.956 | 393 | 1708 | 12.3 |
| otsu | 0.894 | 82 | 4676 | 22.5 |
| pocket | 0.910 | 39 | 4046 | 20.2 |
| mbir_mar_weights | 0.903 | 67 | 4300 | 21.0 |
| mbir_mar_weights_gamma10 | 0.956 | 1146 | 1052 | 9.4 |
