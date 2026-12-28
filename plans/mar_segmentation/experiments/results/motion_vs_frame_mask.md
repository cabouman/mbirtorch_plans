# Tables of motion_vs_frame_mask.md

These tables come from `summarize_motion.py`, for the ten cases of 2026-12-28.  All values except the
thresholds are in percent.  The artifact and the error are in percent of the plastic attenuation.
The metal content is in percent of the true content.  A dash marks an arm that did not run.

The artifact in the hole of the gear at 0 and 1 voxels per frame cannot be compared with the other
rows.  In those cases, part of the measured region lies between the teeth.

## Artifact in the plastic part

| object | spectrum | voxels per frame | no MAR | Otsu | lower thresholds | true metal, middle of frame | true metal, mean over frame | true metal, each view | ray weights, no correction | ray weights with lower thresholds, no correction |
|---|---|---|---|---|---|---|---|---|---|---|
| gear | 150kV_Al1mm | 0 | 3.16 | 3.69 | 3.85 | 3.34 | 3.34 | 3.34 | 1.63 | - |
| gear | 150kV_Al1mm | 1 | 2.72 | 3.67 | - | 3.21 | 3.21 | 2.96 | 1.29 | - |
| gear | 150kV_Al1mm | 2 | 1.82 | 2.87 | - | 2.32 | 2.32 | 2.17 | 0.94 | - |
| gear | 150kV_Al1mm | 4 | 2.01 | 2.94 | 2.99 | 2.52 | 2.54 | 2.12 | 0.91 | - |
| gear | 150kV_Al1mm | 8 | 2.94 | 4.18 | - | 4.11 | 3.64 | 2.41 | 1.08 | - |
| gear | 200kV_Cu0.9mm | 0 | 1.31 | 2.58 | - | 2.07 | 2.07 | 2.07 | 0.70 | - |
| gear | 200kV_Cu0.9mm | 4 | 1.35 | 2.88 | - | 2.06 | 2.13 | 1.65 | 0.41 | - |
| spring | 150kV_Al1mm | 0 | 9.42 | 7.95 | 5.41 | 5.03 | 5.03 | 5.03 | 1.82 | 1.43 |
| spring | 150kV_Al1mm | 2 | 8.40 | 5.93 | 5.46 | 4.17 | 4.23 | 4.26 | 2.74 | 1.50 |
| spring | 150kV_Al1mm | 4 | 8.44 | 9.96 | 5.97 | 4.58 | 4.40 | 4.07 | 3.21 | 1.68 |

## Artifact in the hole, more than 2 voxels from the metal

| object | spectrum | voxels per frame | no MAR | Otsu | lower thresholds | true metal, middle of frame | true metal, mean over frame | true metal, each view | ray weights, no correction | ray weights with lower thresholds, no correction |
|---|---|---|---|---|---|---|---|---|---|---|
| gear | 150kV_Al1mm | 0 | 131.54 | 69.15 | 134.54 | 56.60 | 56.60 | 56.60 | 96.72 | - |
| gear | 150kV_Al1mm | 1 | 59.94 | 36.72 | - | 28.09 | 28.39 | 27.64 | 47.36 | - |
| gear | 150kV_Al1mm | 2 | 10.81 | 11.73 | - | 10.20 | 10.42 | 7.61 | 5.24 | - |
| gear | 150kV_Al1mm | 4 | 9.62 | 10.98 | 10.83 | 9.61 | 10.03 | 4.60 | 4.69 | - |
| gear | 150kV_Al1mm | 8 | 26.48 | 34.18 | - | 30.19 | 33.53 | 6.13 | 6.74 | - |
| gear | 200kV_Cu0.9mm | 0 | 57.93 | 35.55 | - | 20.83 | 20.83 | 20.83 | 42.45 | - |
| gear | 200kV_Cu0.9mm | 4 | 9.73 | 12.30 | - | 10.88 | 11.95 | 3.05 | 2.33 | - |
| spring | 150kV_Al1mm | 0 | 17.68 | 18.19 | 7.85 | 6.59 | 6.59 | 6.59 | 1.87 | 1.63 |
| spring | 150kV_Al1mm | 2 | 15.10 | 9.27 | 9.83 | 5.88 | 5.77 | 5.40 | 4.53 | 3.31 |
| spring | 150kV_Al1mm | 4 | 15.05 | 14.44 | 12.02 | 11.47 | 10.74 | 5.77 | 5.88 | 3.82 |

## Metal content

| object | spectrum | voxels per frame | no MAR | Otsu | lower thresholds | true metal, middle of frame | true metal, mean over frame | true metal, each view | ray weights, no correction | ray weights with lower thresholds, no correction | ideal sinogram | ideal sinogram, ray weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gear | 150kV_Al1mm | 0 | 102.10 | 95.44 | 102.30 | 106.59 | 106.59 | 106.59 | 97.65 | - | 105.93 | 102.58 |
| gear | 150kV_Al1mm | 1 | 103.58 | 98.44 | - | 106.92 | 106.92 | 106.93 | 98.73 | - | 105.63 | 101.94 |
| gear | 150kV_Al1mm | 2 | 104.41 | 103.35 | - | 107.05 | 107.09 | 107.09 | 99.25 | - | 105.49 | 101.18 |
| gear | 150kV_Al1mm | 4 | 105.11 | 104.31 | 105.35 | 107.60 | 107.66 | 107.69 | 99.69 | - | 106.05 | 101.35 |
| gear | 150kV_Al1mm | 8 | 105.21 | 104.75 | - | 107.79 | 107.80 | 107.71 | 99.81 | - | 106.07 | 101.50 |
| gear | 200kV_Cu0.9mm | 0 | 104.28 | 99.88 | - | 106.25 | 106.25 | 106.25 | 100.43 | - | 105.79 | 102.61 |
| gear | 200kV_Cu0.9mm | 4 | 106.47 | 103.78 | - | 107.08 | 107.17 | 107.31 | 101.28 | - | 106.25 | 101.28 |
| spring | 150kV_Al1mm | 0 | 95.85 | 102.45 | 95.07 | 102.76 | 102.76 | 102.76 | 66.72 | 76.22 | 107.85 | 78.93 |
| spring | 150kV_Al1mm | 2 | 87.32 | 92.04 | 85.53 | 95.87 | 94.98 | 94.28 | 65.97 | 58.15 | 98.57 | 74.17 |
| spring | 150kV_Al1mm | 4 | 87.06 | 88.98 | 84.27 | 98.19 | 95.58 | 94.23 | 68.30 | 53.22 | 98.37 | 75.24 |

## Error against the true image in the plastic part

| object | spectrum | voxels per frame | no MAR | Otsu | lower thresholds | true metal, middle of frame | true metal, mean over frame | true metal, each view | ray weights, no correction | ray weights with lower thresholds, no correction | ideal sinogram | ideal sinogram, ray weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gear | 150kV_Al1mm | 0 | 6.00 | 5.78 | 5.93 | 6.05 | 6.05 | 6.05 | 5.44 | - | 4.97 | 5.51 |
| gear | 150kV_Al1mm | 1 | 6.05 | 5.92 | - | 6.06 | 6.06 | 6.35 | 5.27 | - | 5.75 | 5.29 |
| gear | 150kV_Al1mm | 2 | 5.59 | 5.51 | - | 5.68 | 5.67 | 5.93 | 5.08 | - | 5.68 | 5.19 |
| gear | 150kV_Al1mm | 4 | 5.83 | 5.70 | 5.66 | 5.82 | 5.80 | 6.31 | 5.11 | - | 6.18 | 5.22 |
| gear | 150kV_Al1mm | 8 | 6.63 | 6.28 | - | 6.20 | 6.31 | 7.34 | 5.15 | - | 7.31 | 5.37 |
| gear | 200kV_Cu0.9mm | 0 | 4.72 | 4.64 | - | 4.93 | 4.93 | 4.93 | 4.76 | - | 4.54 | 4.78 |
| gear | 200kV_Cu0.9mm | 4 | 5.09 | 4.95 | - | 5.08 | 5.06 | 5.50 | 4.66 | - | 5.51 | 4.68 |
| spring | 150kV_Al1mm | 0 | 12.02 | 11.13 | 8.60 | 8.40 | 8.40 | 8.40 | 6.41 | 5.94 | 6.53 | 6.40 |
| spring | 150kV_Al1mm | 2 | 13.09 | 11.62 | 10.36 | 10.24 | 10.24 | 10.70 | 9.74 | 7.01 | 9.79 | 8.91 |
| spring | 150kV_Al1mm | 4 | 13.67 | 14.31 | 10.82 | 10.35 | 10.21 | 11.50 | 10.86 | 7.32 | 10.92 | 10.01 |

## Segmentation of the reconstruction without MAR

| object | spectrum | voxels per frame | method | first threshold / plastic value | second threshold / plastic value | true metal inside the metal mask |
|---|---|---|---|---|---|---|
| gear | 150kV_Al1mm | 0 | Otsu | 0.53 | 7.28 | 99% |
| gear | 150kV_Al1mm | 0 | lower thresholds | 0.44 | 1.40 | 100% |
| gear | 150kV_Al1mm | 0 | fixed threshold | - | 3.00 | 100% |
| gear | 150kV_Al1mm | 0 | fixed threshold, grown by one voxel | - | 3.00 | 100% |
| gear | 150kV_Al1mm | 4 | Otsu | 0.48 | 6.35 | 99% |
| gear | 150kV_Al1mm | 4 | lower thresholds | 0.42 | 1.52 | 100% |
| gear | 150kV_Al1mm | 4 | fixed threshold | - | 3.00 | 99% |
| gear | 150kV_Al1mm | 4 | fixed threshold, grown by one voxel | - | 3.00 | 100% |
| spring | 150kV_Al1mm | 0 | Otsu | 1.77 | 11.83 | 56% |
| spring | 150kV_Al1mm | 0 | lower thresholds | 0.42 | 1.55 | 100% |
| spring | 150kV_Al1mm | 0 | fixed threshold | - | 3.00 | 100% |
| spring | 150kV_Al1mm | 0 | fixed threshold, grown by one voxel | - | 3.00 | 100% |
| spring | 150kV_Al1mm | 2 | Otsu | 4.80 | 17.59 | 31% |
| spring | 150kV_Al1mm | 2 | lower thresholds | 0.46 | 1.53 | 99% |
| spring | 150kV_Al1mm | 2 | fixed threshold | - | 3.00 | 93% |
| spring | 150kV_Al1mm | 2 | fixed threshold, grown by one voxel | - | 3.00 | 100% |
| spring | 150kV_Al1mm | 4 | Otsu | 3.93 | 16.54 | 20% |
| spring | 150kV_Al1mm | 4 | lower thresholds | 0.49 | 1.52 | 96% |
| spring | 150kV_Al1mm | 4 | fixed threshold | - | 3.00 | 88% |
| spring | 150kV_Al1mm | 4 | fixed threshold, grown by one voxel | - | 3.00 | 98% |
