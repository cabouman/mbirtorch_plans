# Tables of measured_4d.md

These tables come from `diagnose_measured_4d.py` and `summarize_measured_4d.py`, for the jobs of
2026-12-28 on gautschi.  All errors are RMS values.  The errors in percent are relative to the mean
attenuation of the same rays.  The frames 1 to 8 are at rest, the frames 9 to 13 hold the start of
the motion, and the frames 14 to 22 hold the motion.

## Fixture and geometry

The case names give the width of the volume that describes the fixture, in units of the field of
view.  The last five cases use the width 8.  The estimate of the fixture has seen the held-out
views.

| Case | Mean attenuation | Fit error, % | Held-out error, % | Held-out error, absolute | All rays, % |
|---|---|---|---|---|---|
| fixture_0 | 0.225 | 105.4 | 104.5 | 0.235 | 87.2 |
| fixture_2 | 0.237 | 55.2 | 57.7 | 0.137 | 66.8 |
| fixture_3 | 0.188 | 32.7 | 29.2 | 0.055 | 33.8 |
| fixture_4 | 0.178 | 27.1 | 24.6 | 0.044 | 28.2 |
| fixture_5 | 0.175 | 24.7 | 22.3 | 0.039 | 24.9 |
| fixture_6 | 0.176 | 21.9 | 19.8 | 0.035 | 21.4 |
| fixture_8 | 0.175 | 15.3 | 14.6 | 0.026 | 14.4 |
| reversed | 0.175 | 18.7 | 18.4 | 0.032 | 21.1 |
| channel_-2 | 0.165 | 21.0 | 20.9 | 0.035 | 33.5 |
| channel_-1 | 0.172 | 16.8 | 16.6 | 0.028 | 23.4 |
| channel_1 | 0.174 | 17.5 | 17.2 | 0.030 | 24.3 |
| channel_2 | 0.174 | 21.4 | 21.3 | 0.037 | 34.8 |

## Voxels of 0.30 mm, 10 iterations, without positivity (job 21639413)

Otsu's thresholds are 0.0077 and 0.0635 1/mm.  Otsu's masks hold 76% of the attenuation in the
fixed masks and 54% of their volume.

| Rays that miss the metal | at rest | start of motion | motion |
|---|---|---|---|
| no_mar | 17.2 | 18.7 | 18.2 |
| otsu | 14.9 | 16.2 | 15.6 |
| fixed | 14.7 | 15.6 | 15.1 |
| weights_fixed_3 | 14.8 | 13.6 | 13.4 |
| weights_fixed_10 | 13.1 | 12.7 | 12.6 |
| both_fixed_3 | 13.6 | 13.1 | 12.9 |
| difference after one rotation | 1.5 | - | 8.6 |

| Rays that miss the metal, next to the metal | at rest | start of motion | motion |
|---|---|---|---|
| no_mar | 8.6 | 20.9 | 18.2 |
| otsu | 8.5 | 18.0 | 15.7 |
| fixed | 8.6 | 17.1 | 15.1 |
| weights_fixed_3 | 7.9 | 14.2 | 13.3 |
| weights_fixed_10 | 7.7 | 12.8 | 12.1 |
| both_fixed_3 | 7.8 | 13.5 | 12.7 |

| Rays through the metal | at rest | start of motion | motion |
|---|---|---|---|
| no_mar | 11.8 | 29.2 | 28.0 |
| otsu | 13.7 | 31.8 | 33.8 |
| fixed | 14.9 | 32.4 | 35.3 |
| weights_fixed_3 | 15.6 | 43.5 | 44.9 |
| weights_fixed_10 | 23.5 | 52.7 | 52.4 |
| both_fixed_3 | 15.9 | 41.6 | 46.0 |

| Arm | Predicted over measured attenuation, metal rays | Mean value in the metal, 1/mm | Mean value in the plastic, 1/mm | Change in the last iteration, % |
|---|---|---|---|---|
| no_mar | 0.970 | 0.0785 | 0.0132 | 0.81 |
| otsu | 0.881 | 0.0645 | 0.0126 | 0.76 |
| fixed | 0.913 | 0.0706 | 0.0124 | 0.75 |
| weights_fixed_3 | 0.846 | 0.0579 | 0.0130 | 1.94 |
| weights_fixed_10 | 0.653 | 0.0428 | 0.0119 | 4.20 |
| both_fixed_3 | 0.839 | 0.0562 | 0.0125 | 1.48 |

| Frames | Motion of the median metal slice in one frame, mm | Overlap of the metal masks after one frame | Median share of views that miss the metal | Blocked part of the plastic, % |
|---|---|---|---|---|
| at rest | 0.05 | 0.97 | 1.00 | 8.7 |
| start of motion | 4.78 | 0.65 | 0.81 | 9.8 |
| motion | 1.85 | 0.65 | 0.68 | 10.9 |

## Voxels of 0.30 mm, 30 iterations, without positivity (job 21643606)

Otsu's thresholds are 0.0076 and 0.0636 1/mm.  Otsu's masks hold 76% of the attenuation in the
fixed masks and 53% of their volume.

| Rays that miss the metal | at rest | start of motion | motion |
|---|---|---|---|
| no_mar | 19.1 | 19.4 | 18.8 |
| otsu | 16.4 | 16.7 | 16.1 |
| fixed | 16.4 | 16.4 | 15.6 |
| weights_fixed_3 | 17.0 | 14.7 | 15.1 |
| weights_fixed_10 | 15.6 | 14.7 | 20.6 |
| both_fixed_3 | 15.5 | 14.0 | 14.1 |
| difference after one rotation | 1.5 | - | 8.6 |

| Rays that miss the metal, next to the metal | at rest | start of motion | motion |
|---|---|---|---|
| no_mar | 12.4 | 21.4 | 18.8 |
| otsu | 12.1 | 18.6 | 16.3 |
| fixed | 12.7 | 17.8 | 15.7 |
| weights_fixed_3 | 9.7 | 14.9 | 14.0 |
| weights_fixed_10 | 9.1 | 13.7 | 14.9 |
| both_fixed_3 | 9.5 | 14.4 | 13.5 |

| Rays through the metal | at rest | start of motion | motion |
|---|---|---|---|
| no_mar | 12.5 | 29.9 | 28.9 |
| otsu | 14.1 | 32.8 | 34.5 |
| fixed | 15.2 | 33.4 | 36.1 |
| weights_fixed_3 | 16.1 | 43.8 | 46.7 |
| weights_fixed_10 | 26.7 | 56.7 | 62.8 |
| both_fixed_3 | 16.5 | 41.7 | 46.7 |

| Arm | Predicted over measured attenuation, metal rays | Mean value in the metal, 1/mm | Mean value in the plastic, 1/mm | Change in the last iteration, % |
|---|---|---|---|---|
| no_mar | 0.971 | 0.0781 | 0.0134 | 0.51 |
| otsu | 0.880 | 0.0645 | 0.0127 | 0.48 |
| fixed | 0.912 | 0.0708 | 0.0126 | 0.47 |
| weights_fixed_3 | 0.847 | 0.0560 | 0.0132 | 0.88 |
| weights_fixed_10 | 0.585 | 0.0239 | 0.0122 | 2.01 |
| both_fixed_3 | 0.837 | 0.0551 | 0.0126 | 0.75 |

The error of single frames shows a part that does not come from the data.  The frames 1 and 7 have
the same view angles, and so do the frames 2 and 8.  Their measurements differ by less than 2%.

| Rays that miss the metal, single frames | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| no_mar | 14.0 | 16.4 | 14.0 | 15.5 | 23.4 | 17.7 | 25.2 | 21.1 | 16.0 | 19.9 |
| otsu | 13.6 | 15.7 | 11.6 | 12.5 | 21.4 | 14.6 | 20.1 | 18.3 | 14.1 | 16.8 |
| fixed | 13.9 | 15.9 | 11.5 | 12.4 | 21.5 | 14.3 | 20.0 | 18.4 | 14.2 | 16.4 |
| weights_fixed_3 | 13.1 | 14.8 | 11.8 | 12.0 | 24.1 | 14.1 | 22.0 | 18.5 | 12.1 | 14.6 |
| weights_fixed_10 | 13.6 | 15.0 | 13.4 | 10.1 | 25.0 | 11.7 | 17.0 | 16.3 | 10.5 | 12.7 |
| both_fixed_3 | 12.9 | 14.4 | 10.2 | 10.9 | 22.1 | 13.0 | 19.1 | 17.2 | 11.4 | 13.7 |

## Voxels of 0.30 mm, 10 iterations, with positivity (job 21639412)

Otsu's thresholds are 0.0083 and 0.0651 1/mm.  Otsu's masks hold 75% of the attenuation in the
fixed masks and 52% of their volume.

| Rays that miss the metal | at rest | start of motion | motion |
|---|---|---|---|
| no_mar | 17.8 | 19.7 | 18.8 |
| otsu | 15.7 | 17.0 | 16.1 |
| fixed | 15.4 | 16.4 | 15.6 |
| weights_none | 17.5 | 18.7 | 17.9 |
| weights_otsu_3 | 16.0 | 15.5 | 15.1 |
| weights_otsu_10 | 19.6 | 18.5 | 19.5 |
| weights_fixed_3 | 16.0 | 15.0 | 14.8 |
| weights_fixed_10 | 21.1 | 19.2 | 21.1 |
| both_fixed_3 | 14.9 | 14.2 | 14.2 |
| both_fixed_10 | 20.6 | 18.9 | 20.5 |
| difference after one rotation | 1.5 | - | 8.6 |

| Rays that miss the metal, next to the metal | at rest | start of motion | motion |
|---|---|---|---|
| no_mar | 10.4 | 22.9 | 20.5 |
| otsu | 10.2 | 19.8 | 17.6 |
| fixed | 10.2 | 18.8 | 17.0 |
| weights_none | 10.4 | 21.3 | 19.3 |
| weights_otsu_3 | 9.7 | 17.2 | 16.3 |
| weights_otsu_10 | 20.2 | 23.9 | 21.4 |
| weights_fixed_3 | 9.7 | 16.3 | 16.0 |
| weights_fixed_10 | 22.2 | 24.7 | 22.6 |
| both_fixed_3 | 9.6 | 15.5 | 15.3 |
| both_fixed_10 | 22.2 | 24.4 | 22.3 |

| Rays through the metal | at rest | start of motion | motion |
|---|---|---|---|
| no_mar | 12.0 | 30.5 | 30.0 |
| otsu | 13.9 | 32.2 | 34.3 |
| fixed | 15.2 | 33.1 | 35.7 |
| weights_none | 12.4 | 32.1 | 31.7 |
| weights_otsu_3 | 18.9 | 42.2 | 45.4 |
| weights_otsu_10 | 41.5 | 60.0 | 58.9 |
| weights_fixed_3 | 18.8 | 42.7 | 45.1 |
| weights_fixed_10 | 42.1 | 64.6 | 62.1 |
| both_fixed_3 | 18.6 | 41.9 | 45.3 |
| both_fixed_10 | 43.6 | 62.8 | 59.2 |

| Arm | Predicted over measured attenuation, metal rays | Mean value in the metal, 1/mm | Mean value in the plastic, 1/mm | Change in the last iteration, % |
|---|---|---|---|---|
| no_mar | 1.005 | 0.0787 | 0.0132 | 3.29 |
| otsu | 0.909 | 0.0658 | 0.0126 | 3.01 |
| fixed | 0.931 | 0.0715 | 0.0125 | 2.75 |
| weights_none | 0.992 | 0.0775 | 0.0132 | 3.67 |
| weights_otsu_3 | 0.994 | 0.0759 | 0.0132 | 4.46 |
| weights_otsu_10 | 2.382 | 0.1708 | 0.0201 | 7.87 |
| weights_fixed_3 | 0.991 | 0.0769 | 0.0131 | 4.54 |
| weights_fixed_10 | 2.605 | 0.1830 | 0.0213 | 7.85 |
| both_fixed_3 | 0.976 | 0.0757 | 0.0126 | 4.51 |
| both_fixed_10 | 2.598 | 0.1805 | 0.0209 | 7.96 |

## Voxels of 0.30 mm, 30 iterations, with positivity (job 21639414)

Otsu's thresholds are 0.0084 and 0.0662 1/mm.  Otsu's masks hold 73% of the attenuation in the
fixed masks and 49% of their volume.

| Rays that miss the metal | at rest | start of motion | motion |
|---|---|---|---|
| no_mar | 19.2 | 19.7 | 18.3 |
| otsu | 17.1 | 17.2 | 16.0 |
| fixed | 17.0 | 16.8 | 15.6 |
| weights_fixed_3 | 17.7 | 16.2 | 17.9 |
| weights_fixed_10 | 42.6 | 39.5 | 57.7 |
| both_fixed_3 | 16.6 | 15.4 | 17.5 |
| difference after one rotation | 1.5 | - | 8.7 |

| Rays that miss the metal, next to the metal | at rest | start of motion | motion |
|---|---|---|---|
| no_mar | 19.9 | 21.9 | 21.2 |
| otsu | 17.3 | 19.2 | 18.1 |
| fixed | 16.9 | 18.4 | 17.7 |
| weights_fixed_3 | 18.4 | 17.6 | 20.2 |
| weights_fixed_10 | 42.2 | 34.7 | 84.9 |
| both_fixed_3 | 16.6 | 16.6 | 19.5 |

| Rays through the metal | at rest | start of motion | motion |
|---|---|---|---|
| no_mar | 13.3 | 31.2 | 30.5 |
| otsu | 15.1 | 32.9 | 34.4 |
| fixed | 16.8 | 33.9 | 36.1 |
| weights_fixed_3 | 19.1 | 44.1 | 46.7 |
| weights_fixed_10 | 59.7 | 83.0 | 78.3 |
| both_fixed_3 | 19.6 | 42.9 | 46.1 |

| Arm | Predicted over measured attenuation, metal rays | Mean value in the metal, 1/mm | Mean value in the plastic, 1/mm | Change in the last iteration, % |
|---|---|---|---|---|
| no_mar | 1.023 | 0.0783 | 0.0132 | 3.59 |
| otsu | 0.931 | 0.0663 | 0.0127 | 3.23 |
| fixed | 0.958 | 0.0723 | 0.0125 | 2.93 |
| weights_fixed_3 | 1.019 | 0.0811 | 0.0131 | 4.27 |
| weights_fixed_10 | 4.520 | 0.3414 | 0.0312 | 2.73 |
| both_fixed_3 | 1.011 | 0.0808 | 0.0126 | 4.17 |

## Voxels of 0.15 mm, 10 iterations, without positivity, fixture from 0.15 mm voxels (job 21648893)

The mean attenuation of the cleaned scan is 0.172 to 0.174 in all groups of view angles.  Otsu's
thresholds are 0.0075 and 0.0601 1/mm.  Otsu's masks hold 85% of the attenuation in the fixed masks
and 72% of their volume.

| Rays that miss the metal | at rest | start of motion | motion |
|---|---|---|---|
| no_mar | 17.7 | 20.9 | 24.4 |
| otsu | 15.0 | 17.9 | 21.0 |
| fixed | 14.9 | 17.4 | 20.6 |
| weights_fixed_3 | 15.4 | 15.4 | 19.1 |
| weights_otsu_10 | 14.2 | 15.2 | 18.8 |
| weights_fixed_10 | 13.8 | 14.5 | 18.4 |
| both_fixed_3 | 14.0 | 14.7 | 18.5 |
| difference after one rotation | 2.5 | - | 13.1 |

| Rays that miss the metal, next to the metal | at rest | start of motion | motion |
|---|---|---|---|
| no_mar | 9.0 | 25.7 | 24.2 |
| otsu | 8.9 | 22.4 | 20.5 |
| fixed | 9.0 | 21.7 | 20.0 |
| weights_fixed_3 | 8.3 | 18.5 | 18.5 |
| weights_otsu_10 | 8.2 | 18.4 | 18.2 |
| weights_fixed_10 | 8.2 | 17.0 | 17.6 |
| both_fixed_3 | 8.1 | 17.8 | 17.7 |

| Rays through the metal | at rest | start of motion | motion |
|---|---|---|---|
| no_mar | 11.0 | 29.7 | 30.7 |
| otsu | 12.8 | 32.1 | 37.2 |
| fixed | 13.4 | 32.6 | 38.0 |
| weights_fixed_3 | 14.3 | 42.2 | 46.1 |
| weights_otsu_10 | 19.3 | 46.8 | 50.5 |
| weights_fixed_10 | 20.0 | 47.4 | 51.9 |
| both_fixed_3 | 14.2 | 41.2 | 48.0 |

| Arm | Predicted over measured attenuation, metal rays | Mean value in the metal, 1/mm | Mean value in the plastic, 1/mm | Change in the last iteration, % |
|---|---|---|---|---|
| no_mar | 0.960 | 0.0888 | 0.0136 | 1.03 |
| otsu | 0.855 | 0.0720 | 0.0128 | 0.96 |
| fixed | 0.868 | 0.0756 | 0.0127 | 0.93 |
| weights_fixed_3 | 0.825 | 0.0674 | 0.0132 | 2.46 |
| weights_otsu_10 | 0.711 | 0.0580 | 0.0127 | 3.85 |
| weights_fixed_10 | 0.676 | 0.0574 | 0.0124 | 3.92 |
| both_fixed_3 | 0.790 | 0.0612 | 0.0126 | 1.82 |

## Voxels of 0.15 mm, 10 iterations, without positivity (job 21641854)

This run is replaced by the one above.

The fixture of this run was estimated from the scan at half resolution.  It is too small for the
scan at full resolution.  The mean attenuation of the cleaned scan is 0.170 in most groups of view
angles, and 0.187 to 0.189 in the groups where the fixture crosses the device.  Otsu's thresholds
are 0.0079 and 0.0661 1/mm.  Otsu's masks hold 80% of the attenuation in the fixed masks and 64% of
their volume.

| Rays that miss the metal | at rest | start of motion | motion |
|---|---|---|---|
| no_mar | 19.8 | 23.4 | 26.2 |
| otsu | 17.5 | 20.7 | 23.2 |
| fixed | 17.4 | 20.1 | 22.6 |
| weights_fixed_3 | 17.6 | 18.0 | 21.0 |
| weights_otsu_10 | 16.6 | 18.0 | 21.1 |
| weights_fixed_10 | 16.0 | 16.9 | 20.4 |
| both_fixed_3 | 16.4 | 17.3 | 20.5 |
| difference after one rotation | 2.5 | - | 12.5 |

| Rays that miss the metal, next to the metal | at rest | start of motion | motion |
|---|---|---|---|
| no_mar | 10.7 | 27.5 | 25.5 |
| otsu | 10.6 | 24.2 | 22.0 |
| fixed | 10.7 | 23.4 | 21.2 |
| weights_fixed_3 | 9.8 | 20.2 | 19.4 |
| weights_otsu_10 | 9.8 | 20.6 | 19.4 |
| weights_fixed_10 | 9.7 | 18.5 | 18.3 |
| both_fixed_3 | 9.6 | 19.3 | 18.5 |

| Rays through the metal | at rest | start of motion | motion |
|---|---|---|---|
| no_mar | 11.7 | 30.7 | 30.9 |
| otsu | 14.0 | 33.1 | 37.4 |
| fixed | 14.8 | 33.8 | 38.5 |
| weights_fixed_3 | 15.0 | 43.4 | 46.1 |
| weights_otsu_10 | 20.2 | 47.7 | 50.3 |
| weights_fixed_10 | 21.6 | 49.0 | 52.0 |
| both_fixed_3 | 15.5 | 42.5 | 48.3 |

| Arm | Predicted over measured attenuation, metal rays | Mean value in the metal, 1/mm | Mean value in the plastic, 1/mm | Change in the last iteration, % |
|---|---|---|---|---|
| no_mar | 0.973 | 0.0930 | 0.0136 | 1.02 |
| otsu | 0.875 | 0.0755 | 0.0129 | 0.95 |
| fixed | 0.894 | 0.0805 | 0.0127 | 0.92 |
| weights_fixed_3 | 0.836 | 0.0703 | 0.0131 | 2.54 |
| weights_otsu_10 | 0.737 | 0.0618 | 0.0127 | 3.87 |
| weights_fixed_10 | 0.685 | 0.0607 | 0.0123 | 3.97 |
| both_fixed_3 | 0.814 | 0.0652 | 0.0126 | 1.90 |
