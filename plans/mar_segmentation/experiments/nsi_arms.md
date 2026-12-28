# Otsu's segmentation and the ray weights on a measured scan

Status: run on 2026-12-28 on the CPU of a cloud workspace, with mbirtorch 0.2.1 (main, ae82c8f).

## Question

`otsu_vs_true.md` compares Otsu's segmentation with the true segmentation on simulated scans.
There, a better segmentation lowers the artifact that metal artifact reduction (MAR) leaves only a
little.  The weights of the rays change the error more.  Do both results hold on a measured scan?

## Summary

Both results hold on the measured scan.  The measure is the RMS difference from a scan of the same
phantom without metal, in percent of the attenuation of the plastic.  The scan was reconstructed at
two voxel sizes.

| Reconstruction | 0.58 mm voxels | 0.29 mm voxels |
|---|---|---|
| `recon_plastic_metal`, Otsu's metal mask | 9.5 | 7.7 |
| `recon_plastic_metal`, perfect metal mask | 9.2 | 6.6 |
| MBIR, weights of `gen_weights_mar` with `gamma=3`, no correction | 5.4 | 6.4 |
| MBIR, weights of `gen_weights_mar` with `gamma=10`, no correction | 3.4 | 3.4 |
| Noise and alignment alone, about | 3.4 | 2.3 |

The two columns do not cover the same region, because each leaves out the voxels within 2 voxels of
the metal.  Section 6 compares the two voxel sizes at equal distances from the metal.

* A perfect metal mask lowers the RMS difference by 3% at 0.58 mm and by 14% at 0.29 mm.  So the
  metal mask is not the main source of the artifact at either voxel size.  It matters more at the
  smaller voxels (sections 2 and 6).
* Low weights on the rays through metal remove most of the artifact in the plastic.  The demo
  setting `gamma=3` is too small for this scan, because part of the rays through metal keep much of
  their weight (section 3).
* The low weights also need a metal mask, and Otsu's mask is good enough for them.  With a perfect
  mask, gamma 10 leaves 3.6% in place of 3.4% (section 3).
* Missed metal costs much more than extra metal.  Growing Otsu's mask by one voxel lowers the RMS
  difference of `recon_plastic_metal` from 9.5% to 8.2% at 0.58 mm (section 2).
* The metal itself has the wrong size with both methods.  At 0.29 mm, the largest disk is 16% too
  small with `recon_plastic_metal` and Otsu's mask, and 6% too large with gamma 10 (section 4).
* The bright streaks reach 2.7 times the attenuation of the plastic.  Otsu's metal threshold is at
  5.9 times.  So the streaks do not get the metal label in this scan (section 1).

## Data

The NSI artifact phantom JB-033 is a plastic part with four pockets.  It was scanned with a metal
part in each pocket, and it was scanned again with empty pockets.  The scan without metal gives two
references.  Its reconstruction shows the plastic without metal artifacts.  Its empty pockets show
where the metal lies in the other scan, so they give a metal mask that no metal artifact affects.

| | Scan with metal | Scan without metal |
|---|---|---|
| Folder of the scan | `mar_demo_data` | `demo_data_nsi` |
| Views over 360 degrees | 450 | 200 |
| Views used | every third, 150 | every second, 100 |
| Voltage and filter | 200 kV, 0.9 mm copper | 200 kV, 0.9 mm copper |

Both folders are smaller exports of the public scans `demo_nsi_vert_metal_all_views.tgz` and
`demo_nsi_vert_no_metal_all_views.tgz` on the data depot.

The four metal parts have different sizes.  Parts 1, 2, and 3 are disks 2.25 mm thick with diameters
of 16, 8, and 4 mm.  Part 4 is probably a ball of 3.2 mm diameter.  The sizes come from the pockets,
because no drawing was available.  The material of the metal parts is not known.

The scans were reconstructed at two voxel sizes.  Detector blocks of 16 by 16 pixels give voxels of
0.58 mm, and blocks of 8 by 8 pixels give voxels of 0.29 mm.

## Method

### Preparation

`nsi_scan_pair.py` prepares the two scans in three steps.

1. mbirtorch's NSI loader computes both sinograms.  Negative values are set to zero, as in the demo
   `nsi/demo_plastic_metal.py` of mbirtorch_applications.
2. MBIR reconstructs the scan without metal with transmission-root weights and up to 45 iterations.
   The scan with metal gets a direct reconstruction (FDK).
3. The two volumes are aligned by a rigid motion, because the phantom stood at different angles in
   the two scans.  The two positions of its long axis differ by 32 degrees.  The fit uses the voxels
   farther than 6 voxels from metal.  The median difference between the aligned volumes is 2.0% of
   the attenuation of the plastic at 0.58 mm and 2.6% at 0.29 mm.

The aligned scan without metal is the reference of this record.  A pocket is a closed hole of the
reference that holds metal in the other scan.

### Arms

Each arm reconstructs the scan with metal once.  The first group changes only the masks of the
correction.  These arms use `recon_plastic_metal` with transmission-root weights.

| Arm | Plastic mask | Metal mask |
|---|---|---|
| `otsu` | Otsu | Otsu (the default) |
| `otsu_grown`, `otsu_grown2` | Otsu, without the metal voxels | Otsu, grown by one or two voxels |
| `pocket` | plastic of the reference | voxels that a pocket fills to more than half |
| `pocket_soft` | plastic fraction of each voxel | fraction of each voxel that a pocket fills |
| `pocket_grown` | plastic of the reference, without the metal voxels | `pocket`, grown by one voxel |
| `pocket_shrunk` | plastic of the reference, with the removed metal voxels | `pocket`, shrunk by one voxel |

The second group changes the weights of the rays, the correction, or both.  Transmission-root
weights are exp(-y/2), where y is the sinogram value.  Transmission weights are exp(-y).  The MAR
weights come from `gen_weights_mar` with `beta=1`.  They are exp(-y) on the rays that meet no metal
and exp(-(1 + gamma) y) on the rays through the metal mask.  The demo `nsi/demo_fdk_mar_compare.py`
uses `gamma=3`.

| Arm | Correction | Weights |
|---|---|---|
| `mbir` | none | transmission root |
| `mbir_transmission` | none | transmission |
| `mbir_mar_weights` | none | MAR, gamma 3, Otsu's metal mask |
| `mbir_mar_weights_gamma1`, `_gamma10`, `_gamma30` | none | MAR, other values of gamma, Otsu's metal mask |
| `mbir_mar_weights_pocket` | none | MAR, gamma 3, pockets as the metal mask |
| `mbir_mar_weights_gamma10_pocket`, `_pocket_shrunk` | none | MAR, gamma 10, pockets or shrunk pockets as the metal mask |
| `otsu_mar_weights`, `otsu_grown_mar_weights`, `pocket_mar_weights` | masks of `otsu`, `otsu_grown`, or `pocket` | MAR, gamma 3, Otsu's metal mask |
| `no_correction_mar_weights` | none, but with the passes of `recon_plastic_metal` | MAR, gamma 3, Otsu's metal mask |

All arms use `sharpness=1.0` and positivity, as in the demo.  The arms with a correction run 3
passes of up to 15 iterations.  The MBIR arms without a correction run up to 45 iterations.  For a
cone beam scan, `recon_plastic_metal` reconstructs the volume in two halves with `recon_split_sino`.
The MBIR arms do the same.

Some arms check how much a result depends on the solver.  `otsu_seed1` repeats `otsu` with another
seed for the random voxel partitions.  `mbir_mar_weights_otsu_start` repeats `mbir_mar_weights` with
the result of `otsu` as the start image.  An arm whose name ends in `_no_positivity` runs without
the positivity constraint.

### Measures

`measure_nsi.py` computes the measures.

* **RMS difference** is the main measure.  It is the RMS difference between an arm's reconstruction
  and the reference, in percent of the attenuation of the plastic.  It covers the plastic voxels
  farther than 2 voxels from metal and farther than 2 voxels from air.  The near region holds the
  voxels at most 10 voxels from metal, and the far region holds the rest.
* **The streak region** holds the voxels where the direct reconstruction differs from the reference
  by more than 10% of the attenuation of the plastic.
* **The unaffected region** holds the voxels that no ray through metal meets.  The two scans differ
  in noise, in view sampling, and in position, so the RMS difference is not zero for a perfect MAR.
  The value in the unaffected region estimates this floor.
* **The metal edges** are the plastic voxels at most 2 voxels from metal.  The other regions leave
  them out.
* **Ranges in mm.**  The regions above use distances in voxels, so they differ between the two voxel
  sizes.  For the comparison of the two sizes, the RMS difference is also given for ranges of the
  distance from metal in mm.
* **The size of a metal part** is its volume divided by the volume of its pocket.  A voxel belongs
  to the part if its value lies above the middle between the value of the plastic and the mean value
  inside the part.  The Dice coefficient of the part and its pocket shows how well the shapes agree.
  It is 1 for a perfect match.
* **Segmentation errors** count voxels against the pockets.  The metal content outside the metal
  mask is the part of the volume of the pockets that lies in voxels without a metal label.

## Results

The full tables are in `results/nsi_arms_0.58mm.md` and `results/nsi_arms_0.29mm.md`.  The tables
below give RMS differences in percent of the attenuation of the plastic.  Sections 1 to 5 use voxels
of 0.58 mm if they do not name the voxel size.  Section 6 compares the two sizes.

### 1. The streaks do not get the metal label in this scan

Greg noted that streaks raise the values of air and plastic toward the metal values, and that this
confounds the labels, above all at the metal edges.  The table compares the direct reconstruction
with the thresholds that Otsu's method finds in it.  All values are divided by the attenuation of
the plastic.

| | 0.58 mm | 0.29 mm |
|---|---|---|
| Threshold between air and plastic | 0.52 | 0.52 |
| Threshold between plastic and metal | 5.43 | 5.87 |
| Largest value in the plastic, away from metal | 2.31 | 2.69 |
| Smallest value in the plastic, away from metal | -1.04 | -2.70 |
| Largest value in the plastic 1 to 2 voxels from a pocket | 3.56 | 4.11 |
| Median value in the pockets of parts 1 to 4 | 9.5 to 14.4 | 9.9 to 16.7 |

**Bright streaks.**  The bright streaks stay below the metal threshold.  So no plastic voxel farther
than one voxel from a pocket gets the metal label.

**Dark streaks.**  The dark streaks fall below the threshold between air and plastic.  In the first
pass, 2.7% of the plastic voxels get the air label at 0.58 mm.  Nearly all of them lie in the streak
region.  In the third pass, 0.6% get it.

**Metal edges.**  Otsu's first mask has 167 false metal voxels and misses 110 of the 3020 pocket
voxels at 0.58 mm.  All false voxels touch a pocket.  In the third pass, the mask has 22 false
voxels and misses 560.  So the later passes lose metal at the edges.

### 2. A perfect metal mask changes the artifact little

The table gives the RMS difference of the first group of arms at 0.58 mm.

| Arm | All plastic | Near metal | Far from metal | Streak region | Metal edges |
|---|---|---|---|---|---|
| `mbir` (no MAR) | 18.25 | 25.26 | 8.70 | 41.83 | 69.10 |
| `otsu` | 9.46 | 13.23 | 4.15 | 20.71 | 44.18 |
| `pocket` | 9.19 | 12.83 | 4.08 | 20.07 | 43.28 |
| `pocket_soft` | 10.36 | 14.53 | 4.42 | 22.89 | 46.40 |
| `pocket_grown` | 8.21 | 11.41 | 3.82 | 17.76 | 37.50 |
| `pocket_shrunk` | 17.38 | 24.68 | 6.53 | 37.82 | 64.08 |
| `otsu_grown` | 8.20 | 11.38 | 3.84 | 17.73 | 37.36 |
| `otsu_grown2` | 8.79 | 12.26 | 3.94 | 19.24 | 40.35 |

The RMS difference in the unaffected region is 3.1 to 3.4% for these arms.  So even a perfect MAR
would leave about 3%.

**Perfect mask.**  The pockets lower the RMS difference by 0.27 points, from 9.46% to 9.19%.  Two
seeds differ by 0.07 points.  So the gain is real, and it is small in comparison with the remaining
artifact.  This result agrees with the simulated scans.  The gain is larger at 0.29 mm (section 6).

**Missed and extra metal.**  Shrinking the pockets by one voxel removes nearly the whole benefit of
the MAR.  Growing Otsu's mask by one voxel lowers the RMS difference by 1.3 points.  Growing the
pockets gives the same result.  In the simulated scans, missed metal also costs more than extra
metal.

**Why growth helps.**  The disks are only about 4 voxels thick at 0.58 mm, and the voxels on their
surface hold metal and plastic.  The pockets leave 15% of the metal content outside the mask.
Otsu's mask leaves 15% outside in the first pass and 27% in the third pass.  After growth by one
voxel, less than 1% is outside.

### 3. Low weights on the rays through metal remove most of the artifact in the plastic

The table gives the RMS difference over all plastic voxels at 0.58 mm, for each combination of
weights and correction.

| Weights | No correction | Correction, Otsu's mask | Correction, Otsu's mask grown by one voxel | Correction, pockets |
|---|---|---|---|---|
| Transmission root | 18.25 | 9.46 | 8.20 | 9.19 |
| Transmission | 16.46 | | | |
| MAR, gamma 1 | 12.54 | | | |
| MAR, gamma 3 | 5.40 | 4.60 | 4.29 | 4.55 |
| MAR, gamma 10 | 3.44 | | | |
| MAR, gamma 30 | 3.62 | | | |

**Gamma 10.**  MBIR with gamma 10 and no correction has an RMS difference of 3.44%.  This is close
to the 3.40% of the same arm in the unaffected region.  Near metal, the RMS difference is 3.62%,
against 13.23% for `otsu`.  A small artifact remains in the streak region, with 4.84% against 20.71%
for `otsu`.  At the metal edges, the RMS difference is 26%, against 44% for `otsu`.

**Why gamma 3 is too small here.**  `gen_weights_mar` multiplies the weight of a ray through metal
by exp(-gamma y).  The sinogram values of these rays are small in this scan, with a median of 1.4
and a maximum of 3.1.  With gamma 3, this factor is 0.18 at the 10th percentile of y.  So part of
the metal rays keep much of their weight.  With gamma 10, the factor is 0.003 there.  In the
simulated scans, the metal attenuates more.  The factor with gamma 3 is then at most 0.013 at the
10th percentile, and gamma 10 changes the error by at most 0.08 points.  `results/metal_rays.md`
gives these values for each scan.

**Gamma 30.**  A larger gamma does not lower the RMS difference further.  It raises the RMS
difference at the metal edges from 26% to 39%.

**Metal mask in the weights.**  Transmission weights are the MAR weights without a metal mask, and
they leave 16.46%.  So the weights need a mask.  The table gives the RMS difference for three masks.

| Metal mask | Weights with gamma 10, no correction | Correction, transmission-root weights |
|---|---|---|
| Otsu | 3.44 | 9.46 |
| Pockets | 3.58 | 9.19 |
| Pockets, shrunk by one voxel | 7.16 | 17.38 |

The pockets do no better than Otsu's mask in the weights.  Missed metal doubles the RMS difference
with these weights.  Even then, the weights leave less than the correction with a perfect mask.

**Correction on top of the weights.**  With gamma 3, the correction lowers the RMS difference from
5.40% to 4.60%.  Without a correction but with the same three passes, it is 5.74%.  So the
correction helps in this scan, in contrast to the simulated scans.  Here too, the pockets do no
better than Otsu's mask, with 4.55% against 4.60%.

**Where this method can work.**  A ray through metal gives almost no information with these weights,
so each voxel must be seen by other rays.  In this scan, every plastic voxel of the measures meets
no metal in at least 10% of the views.  Half of these voxels meet no metal in at least 89% of the
views.  A scan with more metal, or with plastic inside a metal part, leaves fewer such rays.

### 4. The metal has the wrong size with the correction and with the low weights

The table gives the volume of the two largest parts divided by the volume of their pockets.  The
Dice coefficient of the part and its pocket is in parentheses.

| Arm | Part 1, 0.58 mm | Part 1, 0.29 mm | Part 2, 0.58 mm | Part 2, 0.29 mm |
|---|---|---|---|---|
| direct reconstruction | 1.00 (0.96) | 1.00 (0.96) | 0.88 (0.92) | 0.91 (0.92) |
| `otsu` | 0.78 (0.86) | 0.84 (0.89) | 0.75 (0.85) | 0.84 (0.89) |
| `pocket` | 0.79 (0.87) | 0.87 (0.91) | 0.80 (0.89) | 0.86 (0.90) |
| `mbir_mar_weights` (gamma 3) | 0.78 (0.87) | 0.86 (0.90) | 0.80 (0.89) | 0.85 (0.90) |
| `mbir_mar_weights_gamma10` | 1.13 (0.93) | 1.06 (0.96) | 1.03 (0.95) | 0.98 (0.95) |

**The correction makes the metal too small.**  With Otsu's mask, the largest disk loses 22% of its
volume at 0.58 mm and 16% at 0.29 mm.  A perfect mask changes this little.

**Gamma 10 makes the largest disk too large.**  The excess is 13% at 0.58 mm and 6% at 0.29 mm.  The
disk bulges at its flat faces.  In a slice at 0.58 mm, its section looks like an ellipse in place of
a rectangle.  The rays through the metal have almost no weight, so only the rays that pass close to
the metal show its outline.  The excess falls with the voxel width.

**The small parts.**  Parts 3 and 4 are 11 to 28% smaller than their pockets in these five arms.
The metal may not fill these pockets, so this record does not show which arm is right.

**The values inside the metal.**  The mean value inside a part differs by up to a factor of 1.6
between these arms.  For the largest disk at 0.58 mm, it is 10.5 times the plastic in the direct
reconstruction, 10.7 times with `otsu`, 16.3 times with gamma 3, and 12.3 times with gamma 10.  The
true value is not known.

### 5. The solver does not change these results

* Another seed changes the RMS difference of `otsu` by 0.07 points.
* The result of `otsu` as the start image changes `mbir_mar_weights` by 0.03 points.
* Without positivity, the RMS difference of `otsu` is 9.45%, against 9.46% with positivity.  That of
  `mbir_mar_weights` is 5.95%, against 5.40%.  One reason may be the number of iterations.  Without
  positivity, `mbir_mar_weights` reaches the stop threshold of 0.2% after 26 to 29 iterations.  With
  positivity, it runs all 45.

**A side result on positivity.**  With positivity, MBIR without MAR never reaches the stop threshold
in this scan.  The image still changes by 5.3% per iteration at iteration 45 in one half of the
volume, and by 1.6% in the other half.  Without positivity, the two halves stop after 16 and 21
iterations.  The solver chooses the step size before it clips the update
(mbirtorch/tomography_model.py:2404 to 2438).  This order may be the cause.  This record did not
test it.

### 6. The order of the methods is the same at half the voxel width

Five arms also ran at 0.29 mm.  The table gives the RMS difference for the plastic voxels farther
than 1.2 mm from metal and from air, and for two ranges of the distance from metal.

| Arm | All, 0.58 mm | All, 0.29 mm | 1.2 to 2.4 mm from metal, 0.58 mm | 1.2 to 2.4 mm from metal, 0.29 mm | 5 to 20 mm from metal, 0.58 mm | 5 to 20 mm from metal, 0.29 mm |
|---|---|---|---|---|---|---|
| direct reconstruction | 20.26 | 20.48 | 47.25 | 44.37 | 10.69 | 11.31 |
| `otsu` | 11.22 | 7.05 | 28.59 | 16.97 | 4.89 | 3.35 |
| `pocket` | 10.92 | 6.01 | 27.92 | 14.36 | 4.78 | 2.94 |
| `mbir_mar_weights` (gamma 3) | 6.71 | 5.73 | 18.07 | 14.70 | 3.30 | 2.32 |
| `mbir_mar_weights_gamma10` | 3.83 | 2.98 | 8.07 | 6.51 | 3.11 | 2.05 |

**Low weights.**  Gamma 10 leaves the lowest RMS difference at both voxel sizes.  At 0.29 mm, it
leaves 2.98%, against 2.30% in the unaffected region.  So a small artifact remains.  It lies within
about 5 mm of the metal.

**The correction.**  The correction does better at the smaller voxels, with 7.05% against 11.22%.
Its masks fit the metal better there.  The pockets leave 8% of the metal content outside the mask at
0.29 mm, against 15% at 0.58 mm.

**A perfect metal mask.**  The pockets lower the RMS difference by 15% at 0.29 mm, against 3% at
0.58 mm.  So the metal mask matters more at the smaller voxels.  This trend may continue at still
smaller voxels.  This record did not test them.

**Lost metal.**  Otsu's mask also loses metal from pass to pass at 0.29 mm.  It misses 7% of the
pocket voxels in the first pass and 17% in the third.

## Limits

* The record uses one phantom, one scanner, and one voltage.  The metal parts are small, 3.2 to 16
  mm wide.
* Three of the four parts are disks, and the plastic is one material.
* The comparison uses 150 of the 450 views.  The voxels of 0.58 and 0.29 mm are 16 and 8 times as
  wide as the voxel at full detector resolution.
* The reference is itself a reconstruction.  It has its own noise and small artifacts, and the
  alignment interpolates it.
* The pockets give the metal mask only if the metal fills them.  In the direct reconstruction at
  0.29 mm, 96% of the pocket voxels exceed 5 times the attenuation of the plastic.
* The arm with gamma 10 was chosen after a comparison of four values on this scan.  Another scan may
  need another value.

## Proposed next steps

Greg has not reviewed these proposals.

1. **Repeat the main comparison at smaller voxels.**  The gain from a perfect mask rose from 3% to
   14% when the voxel width was halved.  So its size at full resolution is an open question.  This
   step needs a GPU.
2. **Test gamma 10 on other scans.**  The horizontal pair of the same phantom is a second measured
   case with a reference.  A part that encloses plastic, such as a spring or a gear, leaves fewer
   rays that miss the metal.
3. **Segment after the first step.**  The image with gamma 10 has almost no streaks in the plastic.
   A segmentation method can then work on this image in place of the direct reconstruction.
4. **Reconstruct the metal in a second step.**  The projection of the plastic can be subtracted from
   the sinogram on the rays through metal.  The rest is the metal, and its size and values can then
   be estimated.

## How to run

Run the scripts from a directory that does not contain a clone named `mbirtorch`, with this folder
on `PYTHONPATH`.  `mar_demo_data` and `demo_data_nsi` are the folders of the two scans.

```
python nsi_scan_pair.py load mar_demo_data demo_data_nsi pair16 16   # both sinograms, blocks of 16 pixels
python nsi_scan_pair.py reconstruct pair16                    # the two volumes for the alignment
python nsi_scan_pair.py align pair16                          # writes pair16/pair.npz
python nsi_arms.py pair16 otsu pocket mbir_mar_weights_gamma10    # chosen arms
python measure_nsi.py pair16                                  # all tables of the finished arms
python metal_rays.py out pair16                               # sinogram values on the rays through metal
```

The last argument of the first call is the size of the detector blocks.  A value of 8 gives voxels
of 0.29 mm.  One arm takes about 8 minutes at 0.58 mm and about 60 minutes at 0.29 mm on one CPU
thread, with four arms running at the same time.
