# Other steps of the correction

Output of `other_steps.py`: the `true_values` arm without noise, with one change per setting.
Each setting is measured against the reconstruction of its own ideal sinogram.  Values are in
percent of the plastic attenuation.

| phantom | spectrum | setting | artifact, all (%) | artifact, near (%) | artifact, far (%) |
|---|---|---|---|---|---|
| rods | 200kV_Cu0.9mm | base | 3.26 | 6.93 | 2.55 |
| rods | 200kV_Cu0.9mm | one_ray | 3.97 | 7.98 | 3.24 |
| rods | 200kV_Cu0.9mm | no_partial_volume | 2.86 | 6.45 | 2.12 |
| rods | 200kV_Cu0.9mm | projector_data | 2.75 | 6.57 | 1.90 |
| rods | 200kV_Cu0.9mm | linear_plastic | 3.27 | 6.93 | 2.56 |
| rods | 200kV_Cu0.9mm | projector_linear_plastic | 2.76 | 6.59 | 1.91 |
| rods | 200kV_Cu0.9mm | degree_5 | 3.25 | 6.73 | 2.59 |
| rods | 200kV_Cu0.9mm | beta_small | 3.29 | 6.38 | 2.74 |
| rods | 200kV_Cu0.9mm | passes_6 | 3.28 | 6.94 | 2.57 |
| two_metals | 200kV_Cu0.9mm | base | 1.36 | 2.33 | 1.19 |
| two_metals | 200kV_Cu0.9mm | one_ray | 1.98 | 3.22 | 1.76 |
| two_metals | 200kV_Cu0.9mm | no_partial_volume | 1.36 | 2.38 | 1.18 |
| two_metals | 200kV_Cu0.9mm | projector_data | 1.05 | 1.96 | 0.87 |
| two_metals | 200kV_Cu0.9mm | linear_plastic | 1.38 | 2.35 | 1.20 |
| two_metals | 200kV_Cu0.9mm | projector_linear_plastic | 1.06 | 1.99 | 0.88 |
| two_metals | 200kV_Cu0.9mm | degree_5 | 1.17 | 1.89 | 1.05 |
| two_metals | 200kV_Cu0.9mm | beta_small | 1.17 | 1.80 | 1.07 |
| two_metals | 200kV_Cu0.9mm | passes_6 | 1.38 | 2.34 | 1.20 |
| large_metal | 200kV_Cu0.9mm | base | 4.75 | 9.29 | 3.70 |
| large_metal | 200kV_Cu0.9mm | one_ray | 6.82 | 13.14 | 5.38 |
| large_metal | 200kV_Cu0.9mm | no_partial_volume | 3.84 | 7.87 | 2.87 |
| large_metal | 200kV_Cu0.9mm | projector_data | 3.30 | 7.27 | 2.25 |
| large_metal | 200kV_Cu0.9mm | linear_plastic | 4.75 | 9.26 | 3.72 |
| large_metal | 200kV_Cu0.9mm | projector_linear_plastic | 3.30 | 7.27 | 2.25 |
| large_metal | 200kV_Cu0.9mm | degree_5 | 4.59 | 8.84 | 3.62 |
| large_metal | 200kV_Cu0.9mm | beta_small | 4.99 | 9.73 | 3.90 |
| large_metal | 200kV_Cu0.9mm | passes_6 | 4.75 | 9.25 | 3.71 |
| wires | 200kV_Cu0.9mm | base | 2.61 | 4.00 | 1.74 |
| wires | 200kV_Cu0.9mm | one_ray | 3.35 | 5.19 | 2.18 |
| wires | 200kV_Cu0.9mm | no_partial_volume | 2.09 | 3.32 | 1.26 |
| wires | 200kV_Cu0.9mm | projector_data | 1.14 | 1.90 | 0.56 |
| wires | 200kV_Cu0.9mm | linear_plastic | 2.61 | 4.00 | 1.74 |
| wires | 200kV_Cu0.9mm | projector_linear_plastic | 1.13 | 1.90 | 0.56 |
| wires | 200kV_Cu0.9mm | degree_5 | 2.59 | 3.95 | 1.74 |
| wires | 200kV_Cu0.9mm | beta_small | 2.79 | 4.28 | 1.86 |
| wires | 200kV_Cu0.9mm | passes_6 | 2.62 | 4.01 | 1.74 |
| wires | 150kV_Al1mm | base | 7.46 | 11.18 | 5.19 |
| wires | 150kV_Al1mm | one_ray | 10.15 | 15.34 | 6.94 |
| wires | 150kV_Al1mm | no_partial_volume | 6.13 | 9.80 | 3.66 |
| wires | 150kV_Al1mm | projector_data | 5.41 | 8.86 | 2.98 |
| wires | 150kV_Al1mm | linear_plastic | 7.46 | 11.21 | 5.16 |
| wires | 150kV_Al1mm | projector_linear_plastic | 5.30 | 8.68 | 2.92 |
| wires | 150kV_Al1mm | degree_5 | 7.61 | 11.33 | 5.36 |
| wires | 150kV_Al1mm | beta_small | 9.25 | 13.65 | 6.62 |
| wires | 150kV_Al1mm | passes_6 | 7.56 | 11.34 | 5.24 |
| large_metal | 150kV_Al1mm | base | 10.21 | 19.01 | 8.27 |
| large_metal | 150kV_Al1mm | one_ray | 15.06 | 27.37 | 12.42 |
| large_metal | 150kV_Al1mm | no_partial_volume | 7.44 | 14.99 | 5.64 |
| large_metal | 150kV_Al1mm | projector_data | 7.12 | 15.99 | 4.71 |
| large_metal | 150kV_Al1mm | linear_plastic | 10.14 | 18.87 | 8.22 |
| large_metal | 150kV_Al1mm | projector_linear_plastic | 7.10 | 15.99 | 4.67 |
| large_metal | 150kV_Al1mm | degree_5 | 10.50 | 19.43 | 8.55 |
| large_metal | 150kV_Al1mm | beta_small | 16.40 | 34.23 | 11.98 |
| large_metal | 150kV_Al1mm | passes_6 | 10.21 | 19.02 | 8.28 |
