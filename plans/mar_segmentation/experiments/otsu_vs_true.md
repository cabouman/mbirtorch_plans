# Error of metal artifact reduction from Otsu's segmentation

Status: run on 2026-12-28 on the CPU of a cloud workspace, with mbirtorch 0.2.1 (main, ae82c8f).

## Question

How much of the remaining error of mbirtorch's metal artifact reduction (MAR) comes from the Otsu
segmentation, and how much comes from the other steps?  Greg's hypothesis is that Otsu's method is a
key shortcoming of the recent MAR work.  This record tests the hypothesis on simulated scans.  The
main comparison changes only the segmentation.

## Summary

On these simulated scans, Otsu's segmentation is not the main source of the artifact that MAR
leaves.  The main measure is the artifact RMS.  It is the RMS difference between a reconstruction
and the reconstruction of an ideal sinogram, in percent of the attenuation of the plastic.

* The best of nine other segmentations lowers the artifact RMS by 0 to 29%.  The gain exceeds 10% in
  three of the ten cases (part 1).
* The artifact RMS is 1.4 to 10.0% with Otsu.  With a perfect segmentation and the true metal
  values, it is 1.4 to 10.2% (part 1).
* Missed metal is the costly error.  Shrinking the true metal masks by one voxel makes MAR worse
  than no MAR in every case.  Extra metal voxels usually cost little (part 2).
* Beam hardening adds a few false metal voxels to Otsu's first segmentation, nearly all of them next
  to true metal.  It adds many wrong labels of air and plastic in the streaks (part 3).
* Beam hardening can also make Otsu lose the aluminum class next to a large iron part.  This costs
  0.8 points in one case (part 4).
* With a perfect segmentation, part of the remaining artifact comes from the mismatch between the
  data and the voxel model.  Data without this mismatch lower the artifact RMS by 16 to 56%.  The
  correction step itself causes the rest (part 5).
* The weights of the rays change the error more than the segmentation does.  MBIR with the weights
  of `gen_weights_mar` and no correction has a lower error against the true image than
  `recon_plastic_metal` with any segmentation.  This holds in all ten cases.  The metal values are
  then lower (part 6).
* On top of the MAR weights, the correction changes the error little, by at most 0.41 points.  More
  iterations change it more, by up to 2.1 points (part 7).
* Passes 2 and 3 of `recon_plastic_metal` can stop after one iteration, before the reconstruction
  has converged.  With the transmission-root weights, this changes the artifact RMS by at most 0.3
  points (part 7).

`nsi_arms.md` repeats the comparisons of parts 1, 2, and 6 on a measured scan.  The main results
hold there as well.  A perfect metal mask lowers the error there by 3% with voxels of 0.58 mm and by
14% with voxels of 0.29 mm.

## Where the segmentation enters

The MAR method is `TomographyModel.recon_plastic_metal` (mbirtorch/tomography_model.py:469).  It
starts from a direct reconstruction.  It then runs three passes by default.  Each pass corrects the
sinogram and runs up to 15 iterations of MBIR from the previous reconstruction.

The correction is `correct_sino_plastic_metal` (mbirtorch/preprocess/beam_hardening.py:534).  It
calls `_est_plastic_metal_sinos_from_recon` (line 144), which calls `segment_plastic_metal`
(mbirtorch/preprocess/recon_utils.py:224).  `segment_plastic_metal` masks a cylinder of the
reconstruction and computes `num_metal + 2` classes with multi-threshold Otsu
(`multi_threshold_otsu`, line 123).  The classes are background, plastic, and one class per metal,
in order of increasing value.  The masks are binary.

The masks make two sinograms.  The plastic sinogram is the mean of the reconstruction over the
plastic mask times the projection of the plastic mask.  Each metal sinogram is the projection of the
reconstruction inside that metal's mask.

The sinograms enter the correction in three places:

1. A polynomial model of the measured sinogram is fitted over all rays.  Its terms are the plastic
   sinogram, products of the plastic sinogram with powers of the metal sinograms, and powers of the
   metal sinograms (degree 3 by default).  The fit uses both masks.
2. On each ray, the corrected plastic sinogram depends on the measured value and on the metal
   sinograms of that ray.  The plastic sinogram enters only through the fitted coefficients and
   through a final scale.  The final scale is fitted on the rays that meet plastic and no metal.
3. The metal sinograms are added to the corrected plastic sinogram.

Two conclusions follow from the code.  A metal voxel outside the metal masks counts as plastic on
every ray through it.  A plastic voxel inside a metal mask is added back with its reconstructed
value, which is close to the right value.  So a missed metal voxel should cost more than an extra
one.

Two other places use Otsu's method for MAR:

* `gen_weights_mar` (mbirtorch/vcd_utils.py:362) finds the rays that meet metal with a three-class
  Otsu segmentation of an initial reconstruction.  It lowers the weights of those rays.  The demo
  `nsi/demo_fdk_mar_compare.py` of mbirtorch_applications uses it.
* The mbirtorch branch `4dbhc` (Ziyun Li, 07bf857, 2026-12-08) adds
  `MACE4DModel.recon_plastic_metal`.  Its `segment_plastic_metal_4d`
  (mbirtorch/preprocess/beam_hardening_4d.py:21) applies one set of Otsu thresholds to all time
  frames.

The demo `nsi/demo_plastic_metal.py` of mbirtorch_applications runs `recon_plastic_metal` on the NSI
scan of a plastic phantom with vertical metal parts (`demo_nsi_vert_metal_all_views.tgz` on the data
depot).

## Method

### Simulated scans

`mar_sim.py` simulates parallel-beam scans with beam hardening.  Each scan has 256 views over 180
degrees, 128 detector channels, and 8 slices.  The voxel is 0.75 mm.  Each phantom is a PMMA
cylinder of radius 4 cm with one air hole and metal parts.  The parts move by 0.15 to 0.2 mm from
slice to slice, so that the slices differ.

| Phantom | Metal parts | `num_metal` |
|---|---|---|
| `rods` | iron rods of 7 mm and 5 mm diameter | 1 |
| `wires` | eight iron wires of 1 mm diameter on a circle, and an iron rod of 3 mm diameter | 1 |
| `two_metals` | an aluminum rod of 10 mm and an iron rod of 5 mm diameter | 2 |
| `large_metal` | iron rods of 14 mm and 4 mm diameter | 1 |
| `iron_aluminum` | an iron rod of 14 mm and an aluminum rod of 10 mm diameter | 2 |

The two spectra are 200 kV with a 0.9 mm copper filter and 150 kV with a 1 mm aluminum filter.  The
spectrum model is the one of `surveys/beam_hardening/experiments/bh_physics_sim.py`: a Kramers
spectrum, a 1 mm beryllium window, the filter, and an energy-integrating CsI detector of 0.6 mm.
The attenuation values come from xraydb.

Each detector channel averages the transmitted intensity of four rays across its width.  The log of
this average differs from the average of the logs where a channel covers the edge of a metal part.
This is the nonlinear partial volume effect.  The noise is Poisson with 10^5 photons per ray that
meets nothing.  Four cases also run without noise: the rods, the wires, and the two metals at 200
kV, and the wires at 150 kV.

Each scan also has an ideal sinogram.  The ideal sinogram is what a perfect MAR would produce.  It
keeps the beam hardening of the plastic, because `recon_plastic_metal` does not model it.  The metal
attenuates linearly at its effective attenuation, with no nonlinear partial volume effect.  The
ideal sinogram has the same noise as the measured sinogram.

The simulated path lengths agree with mbirtorch's projector.  For the `rods` phantom, the relative
RMS difference between the mean path length of each channel and the projection of the voxel
fractions is 0.4% for PMMA and 3.1% for iron.  The larger value for iron comes from the voxel
approximation of small disks.

### Arms

Each arm is one run of `recon_plastic_metal` with one change.  The arms replace
`segment_plastic_metal` in the beam hardening module and leave the rest of the code unchanged.  The
replacement always runs Otsu's segmentation and records it.  The true labels assign each voxel to
the material that fills most of it.

| Arm | Plastic mask | Metal masks |
|---|---|---|
| `otsu` | Otsu | Otsu (the default) |
| `otsu_dilated`, `otsu_dilated2` | Otsu, without the metal voxels | Otsu, grown by one or two voxels in each slice |
| `best_thresholds` | global thresholds chosen with the true labels | the same thresholds |
| `true_binary` | true labels | true labels |
| `dilated` | true labels, without the metal voxels | true labels, grown by one voxel |
| `eroded` | true labels, with the removed metal voxels | true labels, shrunk by one voxel |
| `true_soft` | true plastic fraction of each voxel | true metal fraction of each voxel |
| `true_values` | as `true_soft` | as `true_soft`, and each metal sinogram is the projection of the true metal image |
| `otsu_metal_true_plastic` | true labels, without Otsu's metal voxels | Otsu |
| `true_metal_otsu_plastic` | Otsu, without the true metal voxels | true labels |
| `ideal` | none | none: the correction returns the ideal sinogram |

The best global thresholds put the fewest voxels on the wrong side of each threshold.  This arm
shows what any choice of global thresholds on the histogram can do.  The `true_values` arm removes
every error of the segmentation and of the metal values, so its error comes from the other steps.

The arm `otsu_mar_weights` runs `otsu` with the weights of `gen_weights_mar` described below, in
place of the transmission-root weights.  Its artifact RMS is measured against the `ideal` arm with
the same weights.

Every arm uses the same seed for the random voxel partitions of the solver.  The arm `otsu_seed1`
repeats `otsu` with another seed.  It shows how much two runs differ for this reason alone.

The references do not use `recon_plastic_metal`:

* `fbp` is the direct reconstruction.
* `mbir` is MBIR without MAR.
* `transmission` is MBIR with transmission weights, exp(-y) for the sinogram value y.  These are the
  weights of `gen_weights_mar` without a metal mask.
* `weights_otsu` is MBIR with the weights of `gen_weights_mar`, with `beta=1` and `gamma=3` as in
  the demo.  The metal mask is Otsu's segmentation of the direct reconstruction.
* `weights_true` is `weights_otsu` with the true metal mask.
* `weights_otsu_gamma10` and `weights_otsu_gamma30` are `weights_otsu` with gamma 10 and 30.  A
  larger gamma lowers the weights of the rays through metal.

The MBIR references run up to 45 iterations, which is the limit of the three passes together.

All reconstructions use `ParallelBeamModel` with `sharpness=1.0` and positivity on.  The weights are
transmission-root weights, exp(-y/2), if the arm does not name other weights.  `recon_plastic_metal`
runs with its defaults: 3 passes of up to 15 iterations, a stop threshold of 0.2%, degree 3,
`alpha=1`, `beta=0.002`, and `gamma=0.1`.

### Measures

`mar_measures.py` computes the measures.  They use the 4 middle slices, because the default margins
of `segment_plastic_metal` mask 2 slices at the top and 2 at the bottom.  All values are in percent
of the effective attenuation of PMMA.

* **Artifact RMS** is the main measure.  It is the RMS difference between an arm's reconstruction
  and the reconstruction of the ideal sinogram with the same settings.  It covers the voxels of
  plastic and air that lie more than 2 voxels from any metal.  The near region holds the voxels at
  most 10 voxels from metal, and the far region holds the rest.  The two reconstructions share the
  noise and the resolution, so the difference shows the artifacts.  Each MBIR reference has its own
  ideal reconstruction with its own weights.  The FBP reference uses the direct reconstruction of
  the ideal sinogram.
* **Error vs truth** is the RMS difference from the true image over the same voxels.  It also
  contains the errors of the ideal reconstruction, so it is a secondary measure for the
  segmentation.
* **Segmentation errors** count voxels against the true labels inside the segmented cylinder.  False
  metal voxels are split into edge voxels, which touch true metal in the slice, and far voxels.
  Missed metal voxels are split into edge voxels, on the boundary of the true metal, and inner
  voxels.  The Dice coefficient of each mask is also given.
* **Metal content outside the metal masks** is the part of the true metal image that lies in voxels
  without a metal label, in percent of the whole metal image.  The true metal image is the metal
  fraction of each voxel times the effective attenuation of the metal.  This measure counts the
  voxels that hold less than half metal, which the true labels assign to plastic.
* **The streak region** holds the voxels with a strong streak in the first reconstruction of the
  MAR.  The streaks are the direct reconstruction of the measured sinogram minus the ideal sinogram.
  They come from beam hardening and from the nonlinear partial volume effect.  A voxel belongs to
  the region if the magnitude of this difference exceeds 10% of the plastic attenuation.  Wrong
  labels of air and plastic are counted inside and outside this region, for voxels farther than 2
  voxels from metal.

## Results

The full tables are in the folder `results`:

* `otsu_vs_true_summary.md` compares all cases.
* `otsu_vs_true_cases.md` gives each case, with the segmentation of each pass.
* `other_steps.md` holds the results of part 5.
* `early_stops.md` holds the results of part 7.
* `metal_rays.md` gives the sinogram values of the rays through metal in each scan.

The tables below give the noisy cases.  The four noise-free cases agree with them to within 0.13
points of artifact RMS.  The exception is the arm `best_thresholds` of the wires at 200 kV, with
4.83% against 5.51%.

### 1. A better segmentation lowers the artifact little

The table gives the artifact RMS of four reconstructions in each noisy case.  The column "best
segmentation" gives the lowest artifact RMS of all arms that change only the masks, and the arm that
reached it.

| Case | MBIR, no MAR | MAR, Otsu | MAR, true labels | MAR, best segmentation | Best arm | MAR, true fractions and metal values |
|---|---|---|---|---|---|---|
| rods, 200 kV | 6.25 | 3.62 | 3.58 | 3.36 | `dilated` | 3.28 |
| rods, 150 kV | 11.33 | 6.80 | 6.82 | 6.54 | `true_soft` | 6.59 |
| wires, 200 kV | 3.20 | 3.85 | 4.62 | 2.73 | `otsu_dilated` | 2.60 |
| wires, 150 kV | 9.32 | 8.34 | 9.55 | 7.39 | `otsu_dilated2` | 7.47 |
| two metals, 200 kV | 1.85 | 1.38 | 2.02 | 1.39 | none below Otsu | 1.42 |
| two metals, 150 kV | 4.90 | 3.28 | 3.88 | 3.18 | `dilated` | 3.21 |
| large metal, 200 kV | 9.00 | 4.97 | 4.98 | 4.72 | `true_soft` | 4.82 |
| large metal, 150 kV | 15.53 | 9.95 | 10.12 | 9.75 | `true_soft` | 10.24 |
| iron and aluminum, 200 kV | 4.78 | 3.70 | 3.73 | 3.66 | `true_soft` | 3.75 |
| iron and aluminum, 150 kV | 10.55 | 9.22 | 8.46 | 8.15 | `true_soft` | 8.32 |

The best segmentation lowers the artifact RMS by 0 to 1.1 points, or by 0 to 29% of Otsu's value.
The gain is 29% for the wires at 200 kV, 12% for the iron and aluminum at 150 kV, 11% for the wires
at 150 kV, and at most 7% in the other cases.  The best arm was picked after the runs, so these
numbers are above what one fixed method would gain.  These results indicate that Otsu's segmentation
is not the main source of the artifact in these cases.

The true labels beat Otsu clearly in one case, the iron and aluminum at 150 kV, by 0.76 points.  In
that case, Otsu loses the aluminum class (part 4).  The true labels are worse than Otsu by 0.6 to
1.2 points for the wires and the two metals, for the reason given in part 2.  In the other cases
they differ from Otsu by at most 0.17 points.  For comparison, `otsu` and `otsu_seed1` differ by at
most 0.08 points.

The true fractions with the true metal values leave 1.4 to 10.2% artifact RMS.  So most of the
artifact comes from the other steps (part 5).

### 2. Missed metal costs the most, and extra metal usually costs little

The table gives the artifact RMS of five arms, with the metal content outside the metal masks in
parentheses.  Both are in percent, and the content is that of the last pass.

| Case | Otsu | True labels | True labels, metal shrunk | True labels, metal grown | Otsu, metal grown |
|---|---|---|---|---|---|
| rods, 200 kV | 3.62 (7.4) | 3.58 (6.9) | 13.56 (41.7) | 3.36 (0.0) | 3.41 (0.0) |
| rods, 150 kV | 6.80 (7.8) | 6.82 (6.9) | 16.50 (41.7) | 6.55 (0.0) | 6.63 (0.0) |
| wires, 200 kV | 3.85 (10.4) | 4.62 (31.0) | 6.02 (85.3) | 2.85 (4.3) | 2.73 (0.2) |
| wires, 150 kV | 8.34 (10.8) | 9.55 (31.0) | 11.16 (85.3) | 7.56 (4.3) | 7.45 (0.3) |
| two metals, 200 kV | 1.38 (1.7) | 2.02 (6.0) | 14.32 (38.8) | 1.39 (0.0) | 1.39 (0.0) |
| two metals, 150 kV | 3.28 (1.9) | 3.88 (5.9) | 14.80 (38.3) | 3.18 (0.0) | 3.31 (0.0) |
| large metal, 200 kV | 4.97 (3.4) | 4.98 (3.4) | 11.96 (22.3) | 5.22 (0.0) | 5.32 (0.0) |
| large metal, 150 kV | 9.95 (3.6) | 10.12 (3.4) | 16.78 (22.3) | 10.18 (0.0) | 9.98 (0.0) |
| iron and aluminum, 200 kV | 3.70 (0.9) | 3.73 (3.0) | 9.22 (19.9) | 3.70 (0.0) | 4.21 (9.2) |
| iron and aluminum, 150 kV | 9.22 (14.4) | 8.46 (3.0) | 12.59 (20.1) | 8.47 (0.0) | 9.18 (11.6) |

Shrinking the true metal masks by one voxel multiplies the artifact RMS by 1.2 to 7.  In every case,
the result is worse than MBIR without MAR.  These results agree with the code, in which a metal
voxel outside the metal masks counts as plastic on every ray through it.

The metal content outside the masks explains why the true labels lose to Otsu for the wires and the
two metals.  The true labels assign the voxels that hold less than half metal to plastic.  For the
wires, these voxels hold 31% of the metal.  Otsu's threshold between plastic and iron lies at 5.4 to
9.6 times the plastic attenuation in the cases with iron alone, while the iron is at 13.5 to 33
times.  So Otsu's masks include most of the blurred edge of the metal.  The arm `best_thresholds`
minimizes the number of wrong voxels, and it leaves 39 to 44% of the wires' metal outside its masks.
Its artifact RMS is 1.4 to 1.7 points above Otsu's.

Extra metal voxels usually cost little.  In the two metals case, growing Otsu's metal masks by one
or two voxels adds about 300 or 600 metal voxels.  The artifact RMS changes by at most 0.09 points.

Growing Otsu's masks by one voxel is not a reliable improvement.  It lowers the artifact RMS of the
wires by 0.9 to 1.1 points and that of the rods by 0.2 points.  It raises the artifact RMS of the
large metal at 200 kV by 0.35 points.  It raises that of the iron and aluminum at 200 kV by 0.51
points, because Otsu loses the aluminum in passes 2 and 3 of that arm (part 4).  In the other four
cases, the change is at most 0.04 points.

### 3. Beam hardening adds a few false metal voxels and many wrong labels of air and plastic

Greg noted that streaks raise the values of air and plastic above the true values, and that this
confounds the labels, above all at the metal edges.  This part measures that effect.  Otsu segments
two volumes: the direct reconstruction of the measured sinogram and that of the ideal sinogram.  The
first is what the MAR segments in its first pass.  The second has the same noise, but no beam
hardening of the metal and no nonlinear partial volume effect.  The comparison does not separate
these two effects.  So "beam hardening" stands for both of them in this part.

The table gives the counts in voxels.  A pair of numbers gives the count with the measured sinogram
and then the count with the ideal sinogram.  The last two columns count voxels of the streak region.

| Case | True metal | False metal | Missed metal | Wrong air and plastic in streaks | Same, pass 3 of the MAR |
|---|---|---|---|---|---|
| rods, 200 kV | 403 | 12, 6 | 0, 0 | 160, 0 | 17 |
| rods, 150 kV | 403 | 16, 7 | 0, 0 | 767, 61 | 130 |
| wires, 200 kV | 82 | 70, 59 | 0, 0 | 5, 0 | 20 |
| wires, 150 kV | 82 | 77, 59 | 0, 0 | 347, 179 | 543 |
| two metals, 200 kV | 698 | 72, 70 | 11, 10 | 0, 0 | 0 |
| two metals, 150 kV | 698 | 82, 67 | 4, 6 | 19, 2 | 20 |
| large metal, 200 kV | 1175 | 17, 1 | 0, 0 | 471, 38 | 71 |
| large metal, 150 kV | 1175 | 25, 0 | 0, 0 | 988, 141 | 384 |
| iron and aluminum, 200 kV | 1641 | 178, 164 | 21, 27 | 122, 38 | 50 |
| iron and aluminum, 150 kV | 1641 | 193, 148 | 10, 10 | 481, 109 | 380 |

**Metal edges.**  Beam hardening adds 2 to 45 false metal voxels.  It changes the number of missed
metal voxels by at most 6.  So it moves the metal edge outward, which part 2 shows to be the cheaper
error.  False metal voxels farther than 2 voxels from metal occur only in the iron and aluminum: 14
at 150 kV and 3 at 200 kV.  None occur without beam hardening.

**Air and plastic.**  Beam hardening causes most of the wrong labels in the streak region.  With the
measured sinogram, up to 12% of the streak region gets a wrong label in the first pass.  The later
passes reduce these errors for the rods, the large metal, and the iron and aluminum.

**Why few streaks reach a metal class.**  In the voxels farther than 2 voxels from metal, the
largest value of the direct reconstruction is 1.5 to 2.7 times the plastic attenuation.  Otsu's
threshold between plastic and iron lies at 5.4 to 9.6 times.  The threshold between plastic and
aluminum lies at 1.8 to 2.2 times, so the streaks can reach only the aluminum class.  Streaks in
real scans may be stronger, because the simulation has no scatter.

**The wires.**  In pass 3, the wires have 601 wrong labels outside the streak region at 200 kV and
1647 at 150 kV.  Most of them are plastic voxels near metal that Otsu labels as air.  The MBIR
reconstruction of the ideal sinogram has nearly as many, 571 and 1495.  So these errors do not come
from beam hardening.

A better plastic mask helps only the wires.  With the true plastic mask and Otsu's metal masks, the
artifact RMS of the wires falls by 0.85 points at 200 kV and by 0.54 points at 150 kV.  In the other
cases, it falls by at most 0.05 points.

### 4. Beam hardening can make Otsu lose the aluminum class

In the iron and aluminum case, Otsu can fail after the first correction.  Its second threshold then
lies between the aluminum and the iron, and its third threshold splits the iron values.  So the iron
fills both metal classes, and the aluminum gets the plastic label.  This happens in passes 2 and 3
at 150 kV, and in pass 2 at 200 kV.  The part of the metal content outside the metal masks is then
12 to 14%.

Beam hardening causes this failure.  Otsu finds the aluminum in the true image and in both
reconstructions of the ideal sinogram.  Beam hardening lowers the contrast of the aluminum and
spreads the values of the iron.  In the final reconstruction of `otsu` at 150 kV, the aluminum has
76% of its true value.  The standard deviation inside the iron is 1.9 times the plastic attenuation,
against 0.5 times in the ideal reconstruction.  Otsu's method minimizes the variance within the
classes, so a wide range of iron values favors a second iron class.

The failure costs 0.8 points at 150 kV, where the artifact RMS is 9.22% with Otsu and 8.46% with the
true labels.  At 200 kV, Otsu finds the aluminum again in pass 3, and the artifact RMS equals that
of the true labels to within 0.03 points.  The cost is lower than that of missed iron.  Shrinking
the true masks by one voxel raises the artifact RMS to 12.59% at 150 kV.

A method that knows the expected attenuation of each metal, for example from a list of materials,
could avoid this failure.  This record did not test such a method.

### 5. What limits the correction when the segmentation is perfect

`other_steps.py` starts from the `true_values` arm without noise and changes one thing at a time.
Each setting is measured against the reconstruction of its own ideal sinogram.  The settings are
these:

* `base` is the `true_values` arm without noise.
* `no_partial_volume` averages the negative logs of the 4 rays of each channel, in place of their
  intensities.  This removes the nonlinear partial volume effect and nothing else.
* `projector_data` computes the path lengths of each channel with mbirtorch's projector from the
  voxel fractions.  These data have no nonlinear partial volume effect, and they match the voxel
  model of the reconstruction exactly.
* `linear_plastic` removes the beam hardening of the plastic from the data and from the ideal
  sinogram.  `projector_linear_plastic` does the same with the data of `projector_data`.
* `degree_5`, `beta_small`, and `passes_6` change one setting of `recon_plastic_metal`: degree 5 in
  place of 3, `beta=0.0002` in place of 0.002, and 6 passes in place of 3.

The table gives the artifact RMS of each setting, in percent of the plastic attenuation.

| Setting | rods, 200 kV | two metals, 200 kV | large metal, 200 kV | wires, 200 kV | wires, 150 kV | large metal, 150 kV |
|---|---|---|---|---|---|---|
| `base` | 3.26 | 1.36 | 4.75 | 2.61 | 7.46 | 10.21 |
| `no_partial_volume` | 2.86 | 1.36 | 3.84 | 2.09 | 6.13 | 7.44 |
| `projector_data` | 2.75 | 1.05 | 3.30 | 1.14 | 5.41 | 7.12 |
| `linear_plastic` | 3.27 | 1.38 | 4.75 | 2.61 | 7.46 | 10.14 |
| `projector_linear_plastic` | 2.76 | 1.06 | 3.30 | 1.13 | 5.30 | 7.10 |
| `degree_5` | 3.25 | 1.17 | 4.59 | 2.59 | 7.61 | 10.50 |
| `beta_small` | 3.29 | 1.17 | 4.99 | 2.79 | 9.25 | 16.40 |
| `passes_6` | 3.28 | 1.38 | 4.75 | 2.62 | 7.56 | 10.21 |

**Data.**  The mismatch between the data and the voxel model causes a large part of the remaining
artifact.  Removing the nonlinear partial volume effect lowers the artifact RMS by 0 to 2.8 points.
This effect is large only on rays that cross a metal edge.  Data that also match the voxel model
lower the artifact RMS by 0.3 to 3.1 points in all, or by 16 to 56% of `base`.

**Correction step.**  The rest comes from the correction step itself.  With `projector_data`, the
masks and the metal values are exact, and the data match the voxel model.  Still, 1.05 to 7.12%
artifact RMS remains.  This record did not find which part of the correction step causes it.

**Settings.**  Degree 5, the smaller `beta`, and six passes do not lower the artifact RMS of `base`
by more than 0.2 points.  The smaller `beta` raises it by 6.2 points for the large metal at 150 kV.

**Plastic.**  The beam hardening of the plastic does not matter here.  Removing it changes the
artifact RMS by at most 0.11 points.

**Metal values.**  The correction does not restore the metal values.  It adds back the metal values
of the previous reconstruction.  With Otsu, the iron keeps 70 to 94% of its true value.  In the
direct reconstruction, it has 71 to 95%.  With the true fractions of each voxel, it has 75 to 92%,
so the segmentation is not the cause.  This error lies inside the metal, which the artifact RMS
leaves out.

The results file also has the setting `one_ray`, which samples each channel with one ray.  It raises
the artifact RMS in every case.  A point sample differs more from the voxel model than an average
over the channel, so this setting does not isolate the nonlinear partial volume effect.

### 6. The weights change the error more than the segmentation does

The artifact RMS compares each reconstruction with the ideal reconstruction, so it hides the error
that the ideal correction also has.  The error against the true image shows this error.  The table
gives the error vs truth of four reconstructions.

| Case | MAR, Otsu | Ideal correction | MBIR with MAR weights | Ideal sinogram, MAR weights |
|---|---|---|---|---|
| rods, 200 kV | 8.68 | 8.60 | 6.24 | 5.57 |
| rods, 150 kV | 13.17 | 12.13 | 8.52 | 7.32 |
| wires, 200 kV | 17.10 | 16.34 | 5.39 | 5.38 |
| wires, 150 kV | 29.17 | 27.04 | 7.05 | 7.07 |
| two metals, 200 kV | 7.36 | 7.11 | 5.13 | 5.13 |
| two metals, 150 kV | 11.32 | 10.47 | 6.97 | 6.95 |
| large metal, 200 kV | 10.32 | 9.53 | 7.41 | 6.20 |
| large metal, 150 kV | 16.00 | 12.51 | 9.43 | 7.92 |
| iron and aluminum, 200 kV | 9.51 | 9.03 | 6.20 | 6.11 |
| iron and aluminum, 150 kV | 13.82 | 11.86 | 8.19 | 7.98 |

**Transmission-root weights.**  The ideal correction leaves an error of 7.1 to 27.0% against the
true image.  Noise is a small part of this error.  Without noise, the error is 8.2% for the rods and
16.1% for the wires at 200 kV.  With path lengths from mbirtorch's projector in place of the exact
path lengths, these errors fall to 0.9% and 1.2%.  So the error comes from the mismatch between the
data and the voxel model.  More rays per channel do not remove it.  With 16 rays in place of 4, the
error of the wires is still 15.3%.

**MAR weights.**  `gen_weights_mar` gives the rays through metal weights near zero.  On the other
rays, its weights are exp(-y) in place of exp(-y/2), where y is the sinogram value.  With these
weights, MBIR without any beam hardening correction has a lower error than `recon_plastic_metal`
with any segmentation, in every case.  Its error is 5.1 to 9.4%, against 7.4 to 29.2% with Otsu.
Its artifact RMS is also lower in every case, with 0.3 to 5.3% against 1.4 to 10.0%.  The streak
region alone gives a different result in two cases.  There, the artifact RMS is 10.6% against 7.3%
for the rods at 200 kV, and 12.3% against 11.1% for the large metal at 200 kV.

**Segmentation in the weights.**  `gen_weights_mar` finds the rays through metal with Otsu's method.
With the true metal mask in its place, the error changes by at most 0.34 points in eight cases.  For
the wires, it rises by 1.2 points at 200 kV and by 2.5 points at 150 kV.  The true mask leaves out
the voxels that hold less than half metal, as in part 2.

**The metal mask and gamma.**  The low weights of the rays through metal cause most of the gain.
With transmission weights, which have no metal mask, the error is 7.3 to 26.8%.  This is close to
the 7.4 to 29.2% of `recon_plastic_metal` with Otsu.  Gamma sets how low the weights are.  With
gamma 10 in place of 3, the error changes by -0.08 to +0.05 points.  Gamma 30 gives the same errors
as gamma 10.  The reason is that gamma 3 already gives these rays almost no weight.  It multiplies
their weights by exp(-3y), which is at most 0.013 for 90% of the rays through metal
(`results/metal_rays.md`).  The metal of the measured scan in `nsi_arms.md` attenuates less.  There,
gamma 10 leaves a lower error than gamma 3.

**Cost inside the metal.**  The error leaves out the metal and the voxels within 2 voxels of it.
With the MAR weights, the iron has 50 to 89% of its true value.  With `recon_plastic_metal` and
Otsu, it has 70 to 94%.

**Both together.**  `recon_plastic_metal` with the MAR weights (arm `otsu_mar_weights`) has an error
of 5.2 to 11.0%.  In no case is this better than MBIR with the same weights and no correction.  The
two differ in the number of iterations.  Part 7 compares them at equal iterations.

### 7. Passes 2 and 3 of recon_plastic_metal can stop after one iteration

`recon_plastic_metal` calls `recon` once per pass, with the default stop threshold of 0.2%.  Each
call starts the solver's sequence of voxel partitions from its beginning.  The first iterations of
this sequence use partitions with few subsets of many voxels each, and they change the image little.
If the change of the first iteration is below 0.2%, the pass stops.

`early_stops.py` counts the iterations of each pass in the ten noisy cases.  Pass 1 runs 10 to 15
iterations.  The table gives the iterations of passes 2 and 3.

| Arm | Weights | Pass 2 | Pass 3 |
|---|---|---|---|
| `otsu` | transmission root | 5 to 8; 1 in the two metals cases | 5 to 7; 1 in the two metals cases |
| `true_values` | transmission root | 1 | 1 in six cases; 5 or 6 in four cases |
| `ideal` | transmission root | 1 | 1; 6 for the wires at 150 kV |
| `otsu` | MAR weights | 1; 7 and 11 in the iron and aluminum cases | 1; 6 in the iron and aluminum cases |
| `ideal` | MAR weights | 1 | 1 |

**Transmission-root weights.**  The early stops change the artifact RMS little.  With the stop
threshold set to 0, every pass runs 15 iterations.  The artifact RMS of `otsu` then changes by -0.17
to +0.27 points, and that of `true_values` by -0.06 to +0.29 points.  So the early stops do not
change the conclusion of part 1.

**MAR weights.**  The early stops matter for the rods and the large metal.  The table gives the
error vs truth with the MAR weights.  The column "no correction" runs the same three passes on the
measured sinogram (arm `no_correction`), so it differs from the column "Otsu" only in the
correction.

| Case | Otsu, default stops | No correction, default stops | Otsu, 15 iterations per pass | No correction, 15 iterations per pass |
|---|---|---|---|---|
| rods, 200 kV | 6.33 | 6.36 | 5.69 | 5.72 |
| rods, 150 kV | 9.43 | 9.57 | 7.62 | 7.75 |
| wires, 200 kV | 5.41 | 5.39 | 5.38 | 5.45 |
| wires, 150 kV | 7.14 | 7.18 | 7.06 | 7.03 |
| two metals, 200 kV | 5.21 | 5.13 | 5.27 | 5.21 |
| two metals, 150 kV | 6.99 | 6.97 | 7.01 | 6.98 |
| large metal, 200 kV | 7.84 | 7.90 | 6.86 | 6.96 |
| large metal, 150 kV | 10.99 | 11.16 | 8.91 | 9.06 |
| iron and aluminum, 200 kV | 6.31 | 6.21 | 6.33 | 6.30 |
| iron and aluminum, 150 kV | 8.29 | 8.47 | 8.56 | 8.15 |

With 15 iterations per pass, the error of the rods and the large metal falls by 0.6 to 2.1 points.
For these cases, the fall is nearly the same with and without the correction.  In the other cases,
the error changes by at most 0.4 points.  At equal iterations, the correction changes the error by
-0.15 to +0.06 points in nine cases, and by +0.41 points for the iron and aluminum at 150 kV.  So
the correction adds little to the MAR weights in these cases.  The additional iterations add more.

**Continuing the partition sequence.**  The argument `first_iteration` of `recon` lets a pass
continue the partition sequence of the previous pass.  The script tests this with the ideal
sinogram, the MAR weights, and the default stop threshold.  It lowers the error by 0.2 to 1.8 points
for the rods and the large metal, and by 0.5 points for the iron and aluminum at 150 kV.  In the
other cases, the change is at most 0.14 points.

**Start image.**  The start image matters in the same cases.  The script reconstructs the ideal
sinogram with the MAR weights in one call of up to 45 iterations, from two start images.  One start
image is the direct reconstruction of the measured sinogram, which has the streaks of the metal.
The other is the direct reconstruction of the ideal sinogram.  Without the streaks in the start
image, the error is lower by 0.7 to 1.6 points for the rods and the large metal.  For the iron and
aluminum, it is lower by 0.2 points at 200 kV and by 0.5 points at 150 kV.  In the other cases, the
two errors differ by at most 0.1 points.  These results indicate that the solver stops before the
streaks of the start image have disappeared.

## Proposed common test set and error measures

This section proposes a test set and error measures for the threads that compare segmentation
methods.  Greg has not reviewed it.

### Simulated test set

The simulated test set is the ten noisy cases of this record: five phantoms and two spectra, with
10^5 photons per ray.  An arm takes about 30 seconds on two CPU threads, so a cloud workspace can
run the whole set.  A new segmentation method runs as one more arm of `otsu_vs_true.py`.  Each
comparison should include the arms `otsu` (the present method), `true_values` (the present
correction with a perfect segmentation), and `ideal` (the reference).

The set needs three additions before it is fixed:

1. **Cases with stronger streaks.**  In this record, streaks reach a metal class only in the iron
   and aluminum, and only in a few voxels (Results, part 3).  The streaks of the measured scan in
   `nsi_arms.md` are about as strong as the strongest simulated ones.  They reach 2.3 to 2.7 times
   the plastic attenuation, against 1.5 to 2.7 times in the simulation.  Scans of larger metal parts
   may have stronger streaks, because they have more scatter.  Scatter can be added to `mar_sim.py`
   for such cases.
2. **Shapes that a shape prior does not assume.**  The phantoms are disks.  A method that assumes
   simple shapes would fit them exactly.  Such a method needs other shapes or the measured scans.
3. **Moving metal, for the 4D scans.**  Greg said on 2026-12-28 that the metal in these scans is
   often a spring that deforms or a gear that moves.  The 4D correction projects the metal masks of
   one frame onto all views of that frame.  By default, these views span 120 degrees.  So moving
   metal adds an error that even the true masks of each frame do not remove.  The metal in the
   present phantoms does not move.

### Measured test set

Greg named the target scans on 2026-12-28: NSI scans and the 4D scans of the branch `4dbhc`.
Photon-counting scans are left out for now.  He also said that CAD models can be assumed absent, and
that a list of the object's materials may be an optional input.

**The NSI artifact phantom JB-033.**  This phantom was scanned with vertical metal parts and without
them.  The scan without metal gives a reference for the plastic and a metal mask.
`nsi_scan_pair.py` loads, reconstructs, and aligns the two scans, and `nsi_arms.md` gives the first
results.  One arm takes about 8 minutes on one CPU thread with voxels of 0.58 mm.  Both scans are
public on the data depot, as `demo_nsi_vert_metal_all_views.tgz` and
`demo_nsi_vert_no_metal_all_views.tgz`.  `nsi_arms.md` uses smaller exports of both.  The cloud
workspace cannot reach the data depot, so the files must come from Greg's Mac or from gautschi.  The
depot also holds a horizontal pair of the same phantom, with 2300 views, as a second measured case.

**The 4D scan Tella_15cP.**  The branch `4dbhc` was tested on this scan, with 24 frames.  A crop of
the scan would test the 4D segmentation, which applies one set of Otsu thresholds to all frames.

The Lilly autoinjector scans are private, so their results can appear only as tables.

### Error measures

The proposed measures are these:

1. **Artifact RMS** against the ideal reconstruction, in percent of the plastic attenuation.  It is
   the primary measure.  Report it for all voxels farther than 2 voxels from metal, and for the
   near, far, and streak regions.
2. **Metal content outside the metal masks**, in percent of the total metal content.  Report it with
   the number of false metal voxels, next to the metal and more than 2 voxels from it.  The Dice
   coefficient alone misleads.  It is 1 for the true labels, which lose to Otsu in four cases
   (Results, part 1).
3. **Wrong labels of air and plastic** farther than 2 voxels from metal, inside and outside the
   streak region, in the first and the last pass.
4. **The smallest difference that counts.**  Two runs that differ only in the random seed of the
   solver differ by up to 0.08 points of artifact RMS.  So a difference below 0.1 points is not a
   result.
5. **For the measured scans**, the RMS difference between the MAR reconstruction of the scan with
   metal and the MBIR reconstruction of the registered scan without metal.  It covers the plastic
   voxels farther than a set distance from the metal.  The two scans differ in noise and in
   position, so this measure is not zero for a perfect MAR.

## Limits

The results have these limits:

* The scans are small: parallel beam, 256 views, 128 channels, and 8 slices.  The NSI scans are cone
  beam.
* The voxel of 0.75 mm is large in comparison with the metal parts, which are 1 to 14 mm wide.  The
  mismatch at the metal edges depends on the voxel size and on the blur of the scanner.
  `nsi_arms.md` tests part 6 on a measured scan.  Part 5 still needs such a test.
* The simulation has no scatter, no detector blur, no focal spot blur, and no electronic noise.
* All noisy cases use one photon count, 10^5 per ray.
* The phantoms are disks of iron and aluminum in one plastic, PMMA.
* The nine other segmentations are not every possible mask.  A mask that is chosen to minimize the
  artifact could do better than all of them.
* The ideal sinogram assumes that a perfect MAR keeps the beam hardening of the plastic and makes
  the metal attenuate linearly.
* All arms use the reconstruction settings of the NSI demo.  Other settings, such as a lower
  sharpness or positivity off, may change the dark rings around the metal.
* The other steps were tested without noise, in six cases.

## How to run

Run the scripts from a directory that does not contain a clone named `mbirtorch`, with this folder
on `PYTHONPATH`.  The scripts need mbirtorch 0.2.1, xraydb, scipy, and matplotlib.

```
python otsu_vs_true.py rods 200kV_Cu0.9mm 1e5 out        # all arms of one case; about 10 minutes on 2 CPU threads
python otsu_vs_true.py rods 200kV_Cu0.9mm none out otsu ideal   # chosen arms; the file grows
python measure_otsu_vs_true.py out/rods_200kV_Cu0.9mm_1e5.npz   # tables of one case
python summarize_otsu_vs_true.py out artifact_all               # one measure, all cases
python figure_otsu_vs_true.py out/rods_200kV_Cu0.9mm_1e5.npz rods.png 4
python plot_arms.py arms.png                                 # the main arms of all noisy cases
python other_steps.py rods 200kV_Cu0.9mm wires 150kV_Al1mm      # the other steps, without noise
python other_steps.py --settings base,projector_data rods 200kV_Cu0.9mm   # chosen settings
python early_stops.py large_metal 150kV_Al1mm 1e5 out/large_metal_150kV_Al1mm_1e5.npz
python early_stops.py large_metal 150kV_Al1mm 1e5 out/large_metal_150kV_Al1mm_1e5.npz no_correction:mar
python metal_rays.py out                                        # sinogram values on the rays through metal
```
