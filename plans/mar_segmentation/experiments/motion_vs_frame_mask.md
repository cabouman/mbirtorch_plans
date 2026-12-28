# Error of metal artifact reduction from metal that moves in a 4D scan

Status: run on 2026-12-28 on the CPU of a cloud workspace, with the mbirtorch branch `4dbhc`
(07bf857).

## Question

The metal in the 4D scans is often a gear that turns or a spring that deforms (Greg, 2026-12-28).
The 4D metal artifact reduction (MAR) of the branch `4dbhc` makes one metal mask for each time
frame.  It projects this mask onto all views of the frame.  By default, a frame covers 120 degrees
of the rotation, and the metal moves during these views.  This record asks how much error the
single mask causes.  It also compares this error with the error of Otsu's segmentation.

## Summary

On these simulated scans, the largest error for the spring comes from Otsu's masks.  The error of
the single mask per frame is smaller.  It becomes large only for fast motion.  The main measures are
RMS values in the plastic part, in percent of the plastic attenuation.

* **Otsu's method fails for the spring.**  Its metal mask holds 56% of the metal when the spring is
  at rest, and 20% when the spring moves by 4 voxels per frame.  In the second case, the correction
  with Otsu's masks leaves a larger artifact than no MAR.  The two values are 10.0% and 8.4%
  (section 1).
* **Lower thresholds repair the masks of the spring.**  They leave an artifact of 5.4 to 6.0%.  The
  true metal at each view leaves 4.1 to 5.0% (section 1).
* **The single mask per frame costs little up to 2 voxels per frame.**  With the true metal, it
  adds at most 0.3 points to the artifact in the plastic part.  It adds 0.4 to 0.5 points at 4
  voxels and 1.7 points at 8 voxels per frame.  Next to the metal, the cost is larger (section 2).
* **Motion itself also causes streaks, and the beam hardening correction does not remove them.**
  For the spring, the error against the true image is 6.5% at rest and 10.9% at 4 voxels per frame.
  These two values hold for a scan without any beam hardening of the metal (section 3).
* **Low ray weights with a complete metal mask have the lowest error in the plastic for the
  spring.**  Their error is 5.9 to 7.3%.  This is less than the error of a scan without beam
  hardening of the metal.  The cost is in the metal, which keeps only 53 to 76% of its content
  (section 4).

These results indicate that 4D scans with thin moving metal need a better metal mask than Otsu's.
In the 3D scans of `otsu_vs_true.md`, a better mask helped little.  The results also indicate that
the ray weights should be tested before a fit of the moving parts.

## Method

### Simulated scans

`motion_sim.py` extends the simulator of `otsu_vs_true.md` to moving metal.  Two objects are
available.  Both are a PMMA cylinder of radius 2.7 cm with two air holes, and the metal moves inside
the larger hole.  So the plastic does not move.

| Object | Metal | Motion |
|---|---|---|
| `gear` | an iron gear with ten teeth and a tip radius of 7.5 mm | It turns about its axis. |
| `spring` | the section of an iron spring: ten wires of 1.5 mm diameter in two rows | It compresses.  The first wire of each row is fixed, and the last one moves farthest. |

The voxel is 0.5 mm.  Each scan has 540 views, 360 views per rotation, 128 channels, and 8 slices.
The beam is parallel.  The motion is given in voxels per frame.  It is the distance that the tip of
a tooth, or the last wire of a row, moves during the 120 views of one frame.  The metal moves at a
constant speed, and each view sees the metal at its own time.

The spectra, the partial volume effect at the detector, and the noise are those of
`otsu_vs_true.md`.  Most cases use 150 kV with a 1 mm aluminum filter.  Two cases use 200 kV with a
0.9 mm copper filter.

The ideal sinogram is what a perfect correction would give.  It has the same motion and the same
noise as the measured sinogram, but the metal attenuates linearly.

### Arms

Every arm is a reconstruction by `MACE4DModel` with 6 frames per rotation, a frame overlap factor
of 2, and 10 iterations.  This gives 8 frames of 120 views.  The arms differ only in the sinogram
or in the ray weights.

| Arm | Sinogram | Ray weights |
|---|---|---|
| No MAR | measured | default (`transmission_root`) |
| Otsu | corrected by the branch, with Otsu's masks | default |
| Lower thresholds | corrected by the branch, with the thresholds of Kittler and Illingworth | default |
| True metal, middle of frame | corrected with the true metal at its position in the middle of the frame | default |
| True metal, mean over frame | corrected with the mean of the true metal over the frame | default |
| True metal, each view | corrected with the true metal at its position at each view | default |
| Ray weights | measured | `gen_weights_mar` with `beta=1` and `gamma=3`, and Otsu's masks |
| Ray weights, lower thresholds | measured | the same, with the masks of the lower thresholds |
| Ideal | ideal | default |

The three true arms use the same true plastic and the same metal values.  So they differ only in the
assumed position of the metal.  The difference between the first and the third is the error of a
single mask per frame.

The thresholds of Kittler and Illingworth minimize the classification error of a mixture of normal
distributions.  A class with few voxels keeps its own threshold.  The arm uses them as one example
of thresholds that are lower than Otsu's (`motion_thresholds.py`).  The two arms with these
thresholds ran for the spring.  The first one also ran for two of the gear cases.

### Measures

All measures are averages over the 6 middle frames and the 4 middle slices.

* **Artifact in the plastic part** is the RMS difference from the ideal reconstruction, in percent
  of the plastic attenuation.  It covers the plastic part and the smaller hole.
* **Artifact in the hole** is the same measure in the hole around the metal.  It leaves out the
  voxels within 2 voxels of any metal of the frame.
* **Metal content** is the sum of the reconstruction over the metal voxels and their neighbors, in
  percent of the true sum.

* **Error in the plastic part** is the RMS difference from the true image, in percent of the plastic
  attenuation.

The reference of each ray weights arm is the ideal sinogram with the same ray weights.  So the
artifact leaves out two other errors: the noise and the streaks from motion.  The error includes
them.

## Results

The full tables are in `results/motion_vs_frame_mask.md`.

### 1. Otsu's segmentation

Otsu's method finds the gear and fails for the spring.  The table shows the share of the true metal
inside the metal mask, and Otsu's two thresholds in units of the plastic value.

| Object | Voxels per frame | First threshold | Second threshold | Metal in Otsu's mask | Metal in the mask of the lower thresholds |
|---|---|---|---|---|---|
| gear | 0 | 0.5 | 7.3 | 99% | 100% |
| gear | 4 | 0.5 | 6.3 | 99% | 100% |
| spring | 0 | 1.8 | 11.8 | 56% | 100% |
| spring | 2 | 4.8 | 17.6 | 31% | 99% |
| spring | 4 | 3.9 | 16.5 | 20% | 96% |

For the spring, the first threshold is above the plastic value.  So Otsu's method puts the plastic
into the background class, and it calls part of the wires plastic.  My explanation is the wide
range of the metal values.  Iron attenuates 33 times as much as the plastic at 150 kV in this
object.  The voxels at the edge of a wire hold any value between those of the air and the iron.
Motion adds to the range, because it spreads each wire over more voxels.  At 4 voxels per frame,
the peak values of the wires range from 11 to 36 times the plastic value.  This range dominates the
variance that Otsu's method minimizes, although the wires fill only 0.4% of the voxels of a slice.

The wrong masks raise the artifact of the correction.  The table shows the artifact in the plastic
part.

| Object | Voxels per frame | No MAR | Otsu | Lower thresholds | True metal, each view |
|---|---|---|---|---|---|
| gear | 0 | 3.2 | 3.7 | 3.9 | 3.3 |
| gear | 4 | 2.0 | 2.9 | 3.0 | 2.1 |
| spring | 0 | 9.4 | 8.0 | 5.4 | 5.0 |
| spring | 2 | 8.4 | 5.9 | 5.5 | 4.3 |
| spring | 4 | 8.4 | 10.0 | 6.0 | 4.1 |

For the gear, the correction raises the artifact in the plastic part with every mask.  Up to 4
voxels per frame, this holds even for the true metal at each view.  This record does not explain
it.

The lower thresholds are not better for every object.  For the gear at rest, they label the spaces
between the teeth as metal.  The artifact in the hole is then 135%, against 69% with Otsu's masks.
Such low thresholds may also fail in real scans.  In the measured scan of `nsi_arms.md`, the bright
streaks reach 2.7 times the plastic value, and the lower thresholds are at 1.4 to 1.6 times.  That
record is on the branch `claude/project-thread-vva9zj`.

A fixed threshold above such streaks still finds the spring.  With a metal threshold of 3 times the
plastic value, the mask holds 88 to 100% of the metal of the spring.  After growth by one voxel, it
holds 98 to 100%.  No reconstruction used these masks.

### 2. One mask per frame

The table compares the true metal in the middle of the frame with the true metal at each view.  Both
arms use the same correction.

| Object | Spectrum | Voxels per frame | Plastic part, middle of frame | Plastic part, each view | Hole, middle of frame | Hole, each view |
|---|---|---|---|---|---|---|
| gear | 150 kV | 1 | 3.2 | 3.0 | 28.1 | 27.6 |
| gear | 150 kV | 2 | 2.3 | 2.2 | 10.2 | 7.6 |
| gear | 150 kV | 4 | 2.5 | 2.1 | 9.6 | 4.6 |
| gear | 150 kV | 8 | 4.1 | 2.4 | 30.2 | 6.1 |
| gear | 200 kV | 4 | 2.1 | 1.7 | 10.9 | 3.1 |
| spring | 150 kV | 2 | 4.2 | 4.3 | 5.9 | 5.4 |
| spring | 150 kV | 4 | 4.6 | 4.1 | 11.5 | 5.8 |

The single mask costs little in the plastic up to 2 voxels per frame.  The cost grows with the
motion.  It is largest near the metal, where the true position at each view lowers the artifact by
about half or more from 4 voxels per frame.  The mean of the metal over the frame gives nearly the
same artifact as the metal in the middle of the frame.  The one exception is the gear at 8 voxels
per frame, where the mean lowers the artifact in the plastic from 4.1% to 3.6%.

### 3. Streaks from motion

The ideal sinogram has no beam hardening of the metal, but its metal moves.  So its error shows what
the motion causes in any reconstruction with one image per frame.

| Object | Voxels per frame | Ideal sinogram | True metal, middle of frame | True metal, each view |
|---|---|---|---|---|
| gear | 0 | 5.0 | 6.1 | 6.1 |
| gear | 4 | 6.2 | 5.8 | 6.3 |
| gear | 8 | 7.3 | 6.2 | 7.3 |
| spring | 0 | 6.5 | 8.4 | 8.4 |
| spring | 2 | 9.8 | 10.2 | 10.7 |
| spring | 4 | 10.9 | 10.4 | 11.5 |

The table shows the error in the plastic part against the true image, at 150 kV.  Motion raises the
error of the ideal sinogram from 5.0% to 7.3% for the gear and from 6.5% to 10.9% for the spring.

The true position at each view lowers the artifact, but it does not lower this error.  My
explanation is that the corrected rays then follow the motion, and one image per frame cannot
represent it.  With the metal in the middle of the frame, the correction replaces part of the
moving metal by metal at rest.  This explanation has not been tested.

### 4. Ray weights

The next table shows the error in the plastic part and the metal content for the spring.

| Voxels per frame | Measure | Otsu, correction | Lower thresholds, correction | Ideal sinogram | Ray weights, Otsu | Ray weights, lower thresholds |
|---|---|---|---|---|---|---|
| 0 | error | 11.1 | 8.6 | 6.5 | 6.4 | 5.9 |
| 2 | error | 11.6 | 10.4 | 9.8 | 9.7 | 7.0 |
| 4 | error | 14.3 | 10.8 | 10.9 | 10.9 | 7.3 |
| 0 | metal content | 102 | 95 | 108 | 67 | 76 |
| 2 | metal content | 92 | 86 | 99 | 66 | 58 |
| 4 | metal content | 89 | 84 | 98 | 68 | 53 |

The ray weights with the lower thresholds have the lowest error in all three cases.  They nearly
ignore the rays through the metal.  So they reduce the streaks from beam hardening and the streaks
from motion.  The mask matters for the weights too.  With Otsu's masks, the error at 4 voxels per
frame is 10.9% instead of 7.3%.

The weights have a cost in the metal.  With the lower thresholds, the wires keep 53 to 76% of their
content, and at rest they look square instead of round.  For the gear, the weights keep 98 to 101%
of the content.

For the gear, the ray weights with Otsu's masks also have the lowest artifact in the plastic part in
all seven cases.  It is 0.4 to 1.6%, against 2.6 to 4.2% for the correction with Otsu's masks.

## What the results suggest

1. A metal mask for 4D scans should use a threshold that does not depend on the range of the metal
   values.  A fixed threshold above the streaks, with growth by one voxel, is one option.  It needs
   the value of the plastic, which can come from the list of materials that Greg accepted as an
   optional input.
2. The ray weights with such a mask should be tested on a measured 4D scan.  The metal content then
   needs a separate step, as it does for the 3D scans.
3. A fit of the moving gear or spring matters less for the plastic than these two steps.  It matters
   near the metal, and it could give the metal its shape and value.

## Limits

* The scans are small: parallel beam, 540 views, 128 channels, and 8 equal slices.
* The simulation has no scatter, no detector blur, and no focal spot blur.
* The metal moves in the plane of the slices.  A spring in a real scan also moves between slices.
* The number of voxels that the metal moves during one frame of our scans is not known yet.  Greg
  has been asked.
* The correction ran once, as `MACE4DModel.recon_plastic_metal` does by default.  A second pass
  would segment a different reconstruction.
* The solver ran 10 iterations.  The last iteration changed the reconstructions of the gear by 0.2
  to 0.6%.  It changed those of the spring by 0.5 to 0.8% with the default weights and by 1.1 to
  2.4% with the ray weights.  So the results of the ray weights for the spring have not fully
  converged.
* The true arms use the true plastic.  So their advantage over Otsu includes the plastic mask and
  the metal values, and not only the metal mask.
* Each case ran once, with one noise sample.

## How to run

The scripts need the mbirtorch branch `4dbhc`, xraydb, and scipy.  Run them with this folder on
`PYTHONPATH`.  One case takes about 20 minutes on one CPU thread.

```
python motion_vs_frame_mask.py gear 150kV_Al1mm 4 out           # most arms
python motion_thresholds.py gear 150kV_Al1mm 4 out              # the arms with lower thresholds
python motion_vs_frame_mask.py gear 150kV_Al1mm 4 out measure   # repeat the measures only
python summarize_motion.py out/*.json                           # the tables
```
