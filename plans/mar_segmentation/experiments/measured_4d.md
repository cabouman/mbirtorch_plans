# Metal artifact reduction on a measured 4D scan

Status: run on 2026-12-28 and 2026-12-29 on one H100 of gautschi, with the mbirtorch branch `4dbhc`
(07bf857).

## Question

In simulated scans with a moving spring, low weights for the rays through metal gave a lower error
in the plastic than the beam hardening correction (`motion_vs_frame_mask.md`).  This result needed
a mask that finds all of the metal.  This record asks whether the result holds for a measured 4D
scan in which a spring moves.

## Summary

* **The best method combines the correction with moderate weights.**  It uses the correction of the
  branch `4dbhc`, the weights of `gen_weights_mar` with gamma 3, and a mask from a fixed threshold.
  During the motion, it misses the held-out rays without metal by 14.1%.  The correction of the
  branch with Otsu's masks misses them by 16.1%, and a reconstruction without a correction by
  18.8%.
* **The weights matter more than the mask.**  With the correction, the fixed threshold in place of
  Otsu's lowers the error by 0.5 points.  The weights lower it by another 1.5 points.
* **Low weights alone are not clearly better than the correction alone.**  During the motion they
  are better by 0.5 points, and at rest they are worse by 0.6 points.  So the result of the
  simulated scans holds only in part.
* **The low weights cost metal.**  The mean value in the metal is 0.055 per mm with the best
  method, 0.065 with the correction of the branch, and 0.078 without a correction.
* **Gamma 10 is too large for this scan.**  Its result depends on the number of iterations.  After
  30 iterations it has the largest error of all methods during the motion.
* **Positivity should be off with low weights.**  With positivity, the metal values grow with the
  number of iterations.  The cause is at least partly the step size of the solver (section 5).
* **All methods share a large error.**  It is 14 to 19%, and the measured noise is 1.5%.  The
  source of this error is not known.  So differences of less than about one point are weak
  evidence.
* **Full resolution gives the same order after 10 iterations.**  With voxels of 0.15 mm, the errors
  during the motion are 18.5% for the best method, 21.0% for the correction of the branch, and
  24.4% without a correction.  A run with 30 iterations is missing at this resolution.

These results indicate that the ray weights should be added to the correction of the branch, with
gamma 3 and without positivity.  They come from one scan, and nobody has compared the images yet.

## 1. The scan

The scan is `Tella_15cP_Run3_April2024`, a partner's scan of a device with a spring.  No image of
this scan may leave the cluster, so this record holds only numbers.  The scan has 1600 views at 2.5
degrees per view, a tube voltage of 190 kV, and a copper filter.  A time frame of the branch covers
120 degrees, which are 48 views.  Two neighboring frames share half of their views.

The spring rests in the frames 0 to 10, moves in the frames 11 to 53, and rests again after that.
During the motion, the median slice of the metal moves by 1.8 mm in one frame.  This equals 6
voxels at half resolution.  The fastest simulated spring moved by 2 mm in one frame, so the
simulated motion was realistic.  The comparison uses the frames 0 to 23.

### The fixture

Parts of the fixture turn with the device outside the field of view.  They lie between the source
and the detector in some views, and they do not fit into the reconstructed volume.  Without a
correction for them, every method missed the measured rays by about 65%, even at rest.

The script therefore estimates the fixture and subtracts it.  It reconstructs a wider volume from
the first rotation, in which nothing moves.  It then projects only the part outside the field of
view, and it subtracts this projection from every rotation.  The error of the first rotation falls
as the volume gets wider, from 105% without the subtraction to 15% at a width of 8 fields of view.
This was the widest volume tested.  The measures below do not use rays with a fixture attenuation
above 0.05.

The holder below the device is wider than the detector.  The script removes its rows, and it keeps
the first 520 of 728 rows.

## 2. Methods

Every method uses `MACE4DModel` with the settings of the script `Lilly_recon_4d.py`.  Within a run,
only the sinogram or the weights differ.  The runs differ in the voxels, the iterations, and
positivity.

| Name | Sinogram | Weights |
|---|---|---|
| `no_mar` | measured | transmission root |
| `otsu` | corrected as in the branch, with Otsu's masks | transmission root |
| `fixed` | corrected with the masks of the fixed thresholds | transmission root |
| `weights_none` | measured | transmission |
| `weights_otsu_<g>` | measured | `gen_weights_mar` with gamma g and Otsu's masks |
| `weights_fixed_<g>` | measured | `gen_weights_mar` with gamma g and the fixed masks |
| `both_fixed_<g>` | the sinogram of `fixed` | the weights of `weights_fixed_<g>` |

The fixed thresholds are 0.006 per mm for plastic and 0.06 per mm for metal.  They come from the
histogram of this scan, and the metal mask is grown by one voxel.  Otsu's masks hold 76% of the
attenuation in these masks.

### Measures without a true image

A measured scan has no true image.  The script therefore holds out one view in eight.  Each method
predicts these views, and the script compares the prediction with the measurement.  It uses three
groups of frames: at rest (1 to 8), the start of the motion (9 to 13), and the motion (14 to 22).

* **Rays that miss the metal.**  Their error comes from artifacts, motion, and noise.  It is the
  main measure.  It is an RMS value of the difference, averaged over 5 by 5 pixels, in percent of
  the mean attenuation.
* **Rays through the metal.**  The script first fits the beam hardening of each method.  The rest
  of the error shows how well a method describes the metal and the plastic behind it.

`check_measured_4d.py` tests these measures on a simulated spring with a known true image.  Without
a fixture, the main measure orders 43 of 45 pairs of ten methods as the true error in the plastic
does.  With a simulated fixture that is estimated and subtracted, it orders 19 of 21 pairs of seven
methods correctly.  This holds for voxels that some rays reach without metal.  About 10% of the
plastic lies behind metal in more than 90% of the views.  For these voxels the first measure gives
no information, and the second measure orders the methods poorly.

## 3. Results at half resolution

The voxels are 0.30 mm wide.  The table shows the main measure during the motion.  All tables are
in `results/measured_4d.md`.

| Method | 10 iterations, no positivity | 30 iterations, no positivity | 10 iterations, positivity | 30 iterations, positivity |
|---|---|---|---|---|
| `no_mar` | 18.2 | 18.8 | 18.8 | 18.3 |
| `otsu` | 15.6 | 16.1 | 16.1 | 16.0 |
| `fixed` | 15.1 | 15.6 | 15.6 | 15.6 |
| `weights_fixed_3` | 13.4 | 15.1 | 14.8 | 17.9 |
| `weights_fixed_10` | 12.6 | 20.6 | 21.1 | 57.7 |
| `both_fixed_3` | 12.9 | 14.1 | 14.2 | 17.5 |

The column with 30 iterations and no positivity is the best basis for a ranking.  In this run, the
last iteration changed the images of the five methods without gamma 10 by less than 1%.  With
positivity, the last iteration still changed them by 3 to 4%.

In this column, `both_fixed_3` has the smallest error in all three groups of frames.  Next to the
metal, its error during the motion is 13.5%, against 16.3% for `otsu` and 18.8% for `no_mar`.

The rays through the metal show the cost of the weights.  During the motion, their error is 47% for
`both_fixed_3`, 34% for `otsu`, and 29% for `no_mar`.  A larger error is expected for the low
weights, because the reconstruction gives these rays little influence.  It also means that the
shape and the values of the metal are less reliable.

The error of the main measure grows from 10 to 30 iterations for every method without positivity.
The best number of iterations is therefore an open question.

## 4. Results at full resolution

The voxels are 0.15 mm wide, positivity is off, and the runs have 10 iterations.  The table shows
the errors during the motion.

| Method | Rays that miss the metal | The same, next to the metal | Rays through the metal |
|---|---|---|---|
| `no_mar` | 24.4 | 24.2 | 30.7 |
| `otsu` | 21.0 | 20.5 | 37.2 |
| `fixed` | 20.6 | 20.0 | 38.0 |
| `weights_fixed_3` | 19.1 | 18.5 | 46.1 |
| `weights_otsu_10` | 18.8 | 18.2 | 50.5 |
| `weights_fixed_10` | 18.4 | 17.6 | 51.9 |
| `both_fixed_3` | 18.5 | 17.7 | 48.0 |

The order is the same as at half resolution after 10 iterations.  Gamma 10 has a lead of 0.1 points
over `both_fixed_3`.  At half resolution, a similar lead turned into the largest error after 30
iterations.  So this lead is no reason to use gamma 10.

The error levels of the two resolutions do not compare directly, because smaller pixels have more
noise.  The two rotations at rest differ by 2.5% at full resolution and by 1.5% at half resolution.

In this run, the fixture comes from a reconstruction with voxels of 0.15 mm.  An earlier run
estimated it from the scan at half resolution.  That estimate was too small, because the loader
averages intensities when it downsamples.  It raised the errors by about 2 points for every method,
and it did not change the order.

## 5. Positivity

The script `Lilly_recon_4d.py` turns positivity on.  On this scan, positivity and low weights give
wrong metal values.  With gamma 10, the reconstruction predicts 2.6 times the measured attenuation
of the metal rays after 10 iterations, and 4.5 times after 30 iterations.  Without positivity, the
ratio is 0.65 and 0.59.

Two small scripts reproduce the problem with simulated data in mbirtorch 0.2.1 (ae82c8f):

* `positivity_low_weights.py` uses one 120 degree frame with gamma 10.  With positivity, the ratio
  grows from 1.38 after 10 iterations to 1.46 after 60 iterations.  Without positivity, it
  approaches 0.95.
* `positivity_divergence.py` uses a volume that is wider than the field of view.  With positivity,
  the reconstruction diverges at a width of 1.5 fields of view.  Without positivity, it converges.

The solver computes the step size for the update before it sets negative values to zero.  The
update that it then applies has a different direction, so the loss can increase.  A trial change
computes a second step size for the update after the clipping.  With this change, the ratio in the
first script no longer grows, and the divergence in the second script stops.  The ratio stays at
1.27, however.  This suggests that positivity itself also raises the metal values when the weights
are very low.  The trial change is not a complete solution, because it stalls for wide volumes.
The package is unchanged.

## 6. Limits

* The result comes from one scan and one random seed.
* The large shared error is not explained.  Two frames with the same view angles and almost the
  same measurements have different errors, for example 14% in frame 1 and 25% in frame 7 for
  `no_mar`.  So a part of the error comes from the 4D reconstruction and not from the data.
* The estimate of the fixture uses all views of the first rotation, including the held-out ones.
  All methods share this estimate.
* Some settings were changed after the first jobs, before any table with a subtracted fixture
  existed.  These are the thresholds, the width of the unused rows at the ends, and the limit at
  which the script stops.  The limit was raised from 25% to 40%, because the first subtraction left
  an error of 28%.  The runs with 30 iterations and without positivity were added after the first
  tables.
* The main measure uses only rays without metal, and the low weights favor exactly these rays.  In
  the simulated check, this measure still followed the true error of the plastic that some of these
  rays reach.
* The measures say little about plastic behind metal in nearly all views.  In the simulated check
  with a fixture, the true error of these voxels was larger with `both_fixed_3` (87%) than without
  a correction (72%).

## 7. Next steps

1. Compare the images of `otsu` and `both_fixed_3` on the cluster.  They are in the folder
   `results` of the job folder, as one array file for each method.
2. Decide how the solver should handle positivity.  This is a change of an algorithm, so it is
   Greg's and Charlie's decision.
3. Repeat the comparison on a second 4D scan.

## Files

* `run_measured_4d.sh` holds the commands of all jobs.
* `measured_4d.py` compares the methods, and `summarize_measured_4d.py` writes the tables.
* `diagnose_measured_4d.py` checks the geometry and finds the width of the volume for the fixture.
* `check_measured_4d.py` tests the measures on a simulated spring.
* `positivity_low_weights.py` and `positivity_divergence.py` show the problem of section 5.
