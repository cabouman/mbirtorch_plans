"""Test whether lower thresholds repair the segmentation of moving metal.

Usage:
    python motion_thresholds.py <object> <spectrum> <voxels_per_frame> <output_dir> [measure]

Run motion_vs_frame_mask.py with the same arguments first.  This script reads its
reconstructions and adds two arms to its json file:

    kittler          the otsu arm, with the thresholds of Kittler and Illingworth in place of
                     Otsu's.
    kittler_weights  the weights arm, with the same thresholds in place of Otsu's.

These thresholds minimize the classification error of a mixture of normal distributions, one for
each class, so a class with few voxels keeps its own threshold.  With the word measure, the script
repeats only the measures, on the saved reconstructions.

The script also writes, for each segmentation, the share of the true metal inside the metal mask
and the thresholds in units of the plastic value.  Two more segmentations appear only here.  Their
metal threshold is FIXED_THRESHOLD times the plastic value, and the second one grows the metal mask
by one voxel.
"""
import json
import sys

import numpy as np
from scipy import ndimage

import mbirtorch.preprocess.beam_hardening_4d as bh4
from mbirtorch.preprocess.recon_utils import apply_cylindrical_mask, multi_threshold_otsu

from motion_vs_frame_mask import MARGIN, MovingMetalCase

RADIAL_MARGIN = 5            # The value that segment_plastic_metal_4d uses for 128 channels.
NUM_BINS = 1024
MIN_CLASS_VOXELS = 10        # A class needs this many voxels to have a variance.
FIXED_THRESHOLD = 3.0        # Above the bright streaks of nsi_arms.md, which reach 2.7.
VARIANCE_FLOOR = 0.02        # The smallest standard deviation of a class, over the plastic value.


def kittler_thresholds(values, num_classes, smallest_std):
    """This function returns the thresholds of Kittler and Illingworth for ``num_classes``
    classes.  It searches all sets of thresholds of a histogram."""
    low, high = float(values.min()), float(values.max())
    counts, edges = np.histogram(values, bins=NUM_BINS, range=(low, high))
    share = counts / counts.sum()
    centers = 0.5 * (edges[1:] + edges[:-1])
    centers = centers - centers.mean()
    sums = [np.concatenate(([0.0], np.cumsum(share * centers ** k))) for k in range(3)]
    # Entry (i, j) of each table describes the class of the bins i to j - 1.
    weight, first, second = [s[None] - s[:, None] for s in sums]
    valid = np.triu(np.ones_like(weight, bool), 1) & (weight * counts.sum() > MIN_CLASS_VOXELS - 0.5)
    safe = np.where(valid, weight, 1.0)
    bin_width = (high - low) / NUM_BINS
    variance = (np.maximum(second / safe - (first / safe) ** 2, 0) + bin_width ** 2 / 12
                + smallest_std ** 2)
    cost = np.where(valid, weight * np.log(variance) - 2 * weight * np.log(safe), np.inf)
    best, choices = cost[0], []
    for _ in range(num_classes - 1):
        total = best[:, None] + cost
        choices.append(np.argmin(total, axis=0))
        best = total.min(axis=0)
    end, thresholds = NUM_BINS, []
    for choice in choices[::-1]:
        end = int(choice[end])
        thresholds.append(float(edges[end]))
    return thresholds[::-1]


def reconstruct_arms(case, no_mar, masked, thresholds):
    """This function returns a dict with the reconstructions of the arms with the given thresholds.
    ``no_mar`` is the reconstruction without MAR, and ``masked`` is the same reconstruction with
    zeros outside the cylinder of the segmentation."""
    # One iteration is enough to repeat the denoiser settings of the no_mar arm.
    _, info = case.reconstruct([case.sim['measured'][s] for s in case.slices], case.root_weights,
                               max_iterations=1)
    case.fix_denoiser(info)
    low, high = thresholds
    metal_mask, plastic_mask = masked > high, (masked > low) & (masked <= high)
    plastic, metals = bh4._frame_material_sinograms(no_mar, case.mace.model_list, plastic_mask,
                                                    [metal_mask], float(no_mar[plastic_mask].mean()))
    corrected = case.correct(plastic, [frame_metals[0] for frame_metals in metals])
    recons = {'kittler': case.reconstruct(corrected, case.root_weights)[0]}
    weights = case.mar_weights(metal_mask)
    for arm, sinogram in (('kittler_weights', 'measured'), ('kittler_weights_ideal', 'ideal')):
        recons[arm] = case.reconstruct([case.sim[sinogram][s] for s in case.slices], weights)[0]
    return recons


def main(name, spectrum_name, voxels_per_frame, output_dir, measure_only=False):
    stem = f'{output_dir}/{name}_{spectrum_name}_{voxels_per_frame:g}'
    saved = np.load(stem + '.npz')
    no_mar, ideal = saved['no_mar'], saved['ideal']
    case = MovingMetalCase(name, spectrum_name, voxels_per_frame)
    sim, slices = case.sim, case.slices
    num_slices = sim['measured'].shape[1]
    masked = np.stack([apply_cylindrical_mask(v, radial_margin=RADIAL_MARGIN, top_margin=MARGIN,
                                              bottom_margin=MARGIN) for v in no_mar])
    inside = apply_cylindrical_mask(np.ones(no_mar.shape[1:], np.float32),
                                    radial_margin=RADIAL_MARGIN, top_margin=MARGIN,
                                    bottom_margin=MARGIN) > 0
    thresholds = {
        'otsu': [float(t) for t in multi_threshold_otsu(masked, classes=3)],
        'kittler': kittler_thresholds(masked[:, inside], 3, VARIANCE_FLOOR * sim['plastic_value'])}

    true_metal = [case.metal_images[s].mean(axis=0) for s in slices]
    fixed = [None, FIXED_THRESHOLD * sim['plastic_value']]
    segmentation = {}
    for method, (low, high) in dict(thresholds, fixed=fixed, fixed_grown=fixed).items():
        metal = masked[..., num_slices // 2] > high
        if method == 'fixed_grown':
            metal = np.stack([ndimage.binary_dilation(m) for m in metal])
        shares = [true_metal[t][metal[t]].sum() / true_metal[t].sum()
                  for t in range(1, len(slices) - 1)]
        segmentation[method] = dict(
            thresholds=[t and t / sim['plastic_value'] for t in (low, high)],
            share_of_metal_in_mask=float(np.mean(shares)))
        print(method, segmentation[method], flush=True)

    if measure_only:
        recons = dict(np.load(stem + '_kittler.npz'))
    else:
        recons = reconstruct_arms(case, no_mar, masked, thresholds['kittler'])
        np.savez_compressed(stem + '_kittler.npz',
                            **{k: v.astype(np.float32) for k, v in recons.items()})

    with open(stem + '.json') as f:
        out = json.load(f)
    references = {'kittler': ideal}
    if 'kittler_weights' in recons:
        references['kittler_weights'] = recons['kittler_weights_ideal']
    for arm, reference in references.items():
        out['measures'][arm] = case.measure(recons[arm], reference)
        print(arm, {k: round(v, 2) for k, v in out['measures'][arm].items()}, flush=True)
    out['segmentation'] = segmentation
    with open(stem + '.json', 'w') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5:] == ['measure'])
