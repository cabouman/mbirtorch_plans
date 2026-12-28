"""Error measures for comparing segmentations in metal artifact reduction (MAR).

The measures come in two kinds.  Segmentation measures compare a segmentation with the true
labels of the voxels.  Image measures compare a reconstruction with a reference volume.

A label volume holds 0 for air, 1 for plastic, and 2 + k for metal k, where the metals are in
order of increasing attenuation.  This is the order of the classes of
``segment_plastic_metal``.

Every measure uses only the voxels of the evaluation slices that lie inside the labeled region.
The labeled region is the set of voxels that ``segment_plastic_metal`` can label: the voxels
inside its cylinder, outside its top and bottom margins.
"""
import numpy as np
from scipy import ndimage

# Voxels within this in-plane distance, in voxels, of a voxel that holds metal are left out of
# the image measures.  The resolution of the reconstruction blurs the metal over them.
BOUNDARY_DISTANCE = 2.0

# Voxels within this in-plane distance of metal, and outside the boundary distance, form the
# near region.  The other voxels form the far region.
NEAR_DISTANCE = 10.0

# Voxels where the streaks of the direct reconstruction exceed this percentage of the plastic
# attenuation form the streak region.
STREAK_LEVEL = 10.0

# A voxel and its four neighbors in the slice.  Masks grow and shrink by this shape.
IN_PLANE_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)[:, :, None]


def true_labels(fractions, plastics, metals):
    """This function returns the label of the material that fills most of each voxel."""
    plastic = sum(fractions[m] for m in plastics)
    metal = [fractions[m] for m in metals]
    air = 1.0 - plastic - sum(metal)
    return np.argmax(np.stack([air, plastic] + metal), axis=0).astype(np.int8)


def labels_from_masks(plastic_mask, metal_masks):
    """This function turns binary masks into a label volume.  A voxel in no mask is air."""
    labels = np.zeros(np.shape(plastic_mask), dtype=np.int8)
    labels[np.asarray(plastic_mask) > 0.5] = 1
    for k, mask in enumerate(metal_masks):
        labels[np.asarray(mask) > 0.5] = 2 + k
    return labels


def metal_distance(fractions, metals):
    """This function returns the in-plane distance, in voxels, from each voxel to the nearest
    voxel that holds any metal.  A voxel that holds metal has distance 0."""
    any_metal = sum(fractions[m] for m in metals) > 0
    distance = np.zeros(any_metal.shape)
    for k in range(any_metal.shape[2]):
        distance[:, :, k] = ndimage.distance_transform_edt(~any_metal[:, :, k])
    return distance


def streak_voxels(streak_image, plastic_value):
    """This function returns the voxels where the magnitude of ``streak_image`` exceeds
    STREAK_LEVEL percent of ``plastic_value``.  The streak image is the direct reconstruction of
    the measured sinogram minus the ideal sinogram.  It shows the bright and dark streaks that
    beam hardening and the nonlinear partial volume effect put in the first reconstruction of the
    metal artifact reduction."""
    return np.abs(streak_image) > STREAK_LEVEL / 100.0 * plastic_value


def evaluation_masks(labeled_region, distance, slices, streaks=None):
    """This function returns the masks of the image measures: 'all' (every voxel farther than
    BOUNDARY_DISTANCE from metal), 'near', and 'far'.  The mask 'edge' is not part of 'all'.  It
    holds the voxels without metal that lie at most BOUNDARY_DISTANCE from metal.  ``slices`` is
    the list of evaluation slices.  If ``streaks`` is given, the masks also include 'streaks' and
    'no_streaks', which split 'all' by the streak region."""
    in_slices = np.zeros(labeled_region.shape, dtype=bool)
    in_slices[:, :, slices] = True
    base = labeled_region & in_slices & (distance > BOUNDARY_DISTANCE)
    masks = {'all': base,
             'near': base & (distance <= NEAR_DISTANCE),
             'far': base & (distance > NEAR_DISTANCE),
             'edge': (labeled_region & in_slices & (distance > 0)
                      & (distance <= BOUNDARY_DISTANCE))}
    if streaks is not None:
        masks['streaks'] = base & streaks
        masks['no_streaks'] = base & ~streaks
    return masks


def segmentation_scores(labels, truth, labeled_region, slices, num_metal, masks=None,
                        metal_image=None):
    """This function compares a label volume with the true labels inside the labeled region of
    the evaluation slices.  It returns a dict with:

    dice_plastic and dice_metal_k: the Dice coefficient of each class;
    false_metal_edge and false_metal_far: the number of voxels labeled metal that are not
    metal, within one voxel of true metal and farther away;
    missed_metal_edge and missed_metal_inner: the number of true metal voxels not labeled metal,
    on the edge of the metal and inside it;
    true_metal: the number of true metal voxels;
    wrong_metal: the number of metal voxels given the label of another metal.

    If ``masks`` holds the masks of evaluation_masks with the streak region, the dict also holds
    three counts of voxels farther than BOUNDARY_DISTANCE from metal.  wrong_in_streaks and
    wrong_outside_streaks count the wrong labels inside and outside the streak region.
    false_metal_beyond counts the voxels labeled metal.

    If ``metal_image`` is given, the dict also holds missed_metal_content: the percentage of the
    total of ``metal_image`` that lies in voxels without a metal label.  The metal image is the
    sum over the metals of the fraction times the attenuation.  This measure counts every voxel
    that holds metal, also where metal fills less than half of the voxel.
    """
    in_slices = np.zeros(labels.shape, dtype=bool)
    in_slices[:, :, slices] = True
    region = labeled_region & in_slices
    lab, tru = labels[region], truth[region]

    def dice(a, b):
        total = a.sum() + b.sum()
        return float(2.0 * (a & b).sum() / total) if total > 0 else 1.0

    scores = {'dice_plastic': dice(lab == 1, tru == 1)}
    for k in range(num_metal):
        scores[f'dice_metal_{k}'] = dice(lab == 2 + k, tru == 2 + k)

    true_metal = truth >= 2
    labeled_metal = labels >= 2
    near_metal = ndimage.binary_dilation(true_metal, structure=IN_PLANE_CROSS)
    metal_edge = true_metal & ~ndimage.binary_erosion(true_metal, structure=IN_PLANE_CROSS)
    false_metal = labeled_metal & ~true_metal & region
    missed_metal = true_metal & ~labeled_metal & region
    scores.update(
        false_metal_edge=int((false_metal & near_metal).sum()),
        false_metal_far=int((false_metal & ~near_metal).sum()),
        missed_metal_edge=int((missed_metal & metal_edge).sum()),
        missed_metal_inner=int((missed_metal & ~metal_edge).sum()),
        true_metal=int((true_metal & region).sum()),
        wrong_metal=int((true_metal & labeled_metal & (labels != truth) & region).sum()))
    if metal_image is not None:
        total = float(metal_image[region].sum())
        outside = float(metal_image[region & ~labeled_metal].sum())
        scores['missed_metal_content'] = 100.0 * outside / total if total > 0 else 0.0
    if masks is not None and 'streaks' in masks:
        wrong = labels != truth
        scores.update(wrong_in_streaks=int((wrong & masks['streaks']).sum()),
                      wrong_outside_streaks=int((wrong & masks['no_streaks']).sum()),
                      false_metal_beyond=int((labeled_metal & masks['all']).sum()))
    return scores


def image_scores(recon, reference, true_image, plastic_value, masks):
    """This function compares a reconstruction with a reference volume and with the true image.

    The returned values are percentages of ``plastic_value``, the attenuation of the plastic:
    artifact_X is the RMS of recon - reference over mask X of evaluation_masks;
    bias_X is the mean of recon - reference over mask X;
    error_X is the RMS of recon - true_image over mask X.
    The reference is the reconstruction from the ideal sinogram, so the artifact values measure
    what the metal artifact reduction leaves, without the noise and blur that both volumes share.
    """
    scale = 100.0 / plastic_value
    out = {}
    for name, mask in masks.items():
        difference = (recon - reference)[mask]
        out[f'artifact_{name}'] = float(np.sqrt(np.mean(difference ** 2)) * scale)
        out[f'bias_{name}'] = float(np.mean(difference) * scale)
        out[f'error_{name}'] = float(np.sqrt(np.mean((recon - true_image)[mask] ** 2)) * scale)
    return out
