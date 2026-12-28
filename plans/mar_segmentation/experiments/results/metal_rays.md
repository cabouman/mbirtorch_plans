# Sinogram values of the rays through metal

Output of `metal_rays.py` for the measured scan of `nsi_arms.md` at two voxel sizes and for the ten
noisy cases of `otsu_vs_true.md`, with mbirtorch 0.2.1 on 2026-12-28.

The metal mask is Otsu's segmentation of the direct reconstruction, as in `gen_weights_mar`.  The
columns "y" give percentiles of the sinogram values y of the rays that meet this mask.
`gen_weights_mar` multiplies the weights of these rays by the factor exp(-gamma y).  The last four
columns give this factor for two values of gamma, at the 10th percentile and at the median of y.

| scan | rays through metal (%) | y, 10% | y, 50% | y, 90% | y, 100% | factor, gamma 3, y at 10% | factor, gamma 3, y at 50% | factor, gamma 10, y at 10% | factor, gamma 10, y at 50% |
|---|---|---|---|---|---|---|---|---|---|
| NSI scan, 0.58 mm | 4.8 | 0.58 | 1.40 | 2.44 | 3.10 | 1.8e-01 | 1.5e-02 | 3.1e-03 | 8.4e-07 |
| NSI scan, 0.29 mm | 4.1 | 0.67 | 1.62 | 2.50 | 3.13 | 1.3e-01 | 7.7e-03 | 1.3e-03 | 8.8e-08 |
| iron_aluminum_150kV_Al1mm_1e5 | 15.8 | 3.05 | 6.34 | 6.89 | 7.51 | 1.1e-04 | 5.5e-09 | 5.8e-14 | 2.9e-28 |
| iron_aluminum_200kV_Cu0.9mm_1e5 | 15.7 | 2.33 | 4.47 | 4.87 | 5.19 | 9.1e-04 | 1.5e-06 | 7.3e-11 | 3.8e-20 |
| large_metal_150kV_Al1mm_1e5 | 20.2 | 2.34 | 5.93 | 6.85 | 8.33 | 9.0e-04 | 1.9e-08 | 6.9e-11 | 1.7e-26 |
| large_metal_200kV_Cu0.9mm_1e5 | 20.1 | 1.80 | 4.17 | 4.85 | 5.65 | 4.6e-03 | 3.7e-06 | 1.6e-08 | 8.1e-19 |
| rods_150kV_Al1mm_1e5 | 14.0 | 2.15 | 4.31 | 5.03 | 6.56 | 1.6e-03 | 2.4e-06 | 4.6e-10 | 1.9e-19 |
| rods_200kV_Cu0.9mm_1e5 | 14.0 | 1.68 | 2.94 | 3.47 | 4.57 | 6.6e-03 | 1.5e-04 | 5.3e-08 | 1.7e-13 |
| two_metals_150kV_Al1mm_1e5 | 6.4 | 2.07 | 4.10 | 4.48 | 4.92 | 2.0e-03 | 4.5e-06 | 9.9e-10 | 1.5e-18 |
| two_metals_200kV_Cu0.9mm_1e5 | 6.3 | 1.63 | 2.80 | 3.08 | 3.41 | 7.6e-03 | 2.3e-04 | 8.7e-08 | 7.1e-13 |
| wires_150kV_Al1mm_1e5 | 19.4 | 1.86 | 2.27 | 3.54 | 4.52 | 3.8e-03 | 1.1e-03 | 8.5e-09 | 1.4e-10 |
| wires_200kV_Cu0.9mm_1e5 | 18.7 | 1.46 | 1.69 | 2.43 | 3.10 | 1.3e-02 | 6.3e-03 | 4.6e-07 | 4.5e-08 |
