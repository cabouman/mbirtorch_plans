"""Compare Otsu's segmentation with the true segmentation inside recon_plastic_metal.

Usage:
    python otsu_vs_true.py <phantom> <spectrum> <photons> <output_dir> [arm ...]

<photons> is the mean count of a ray that meets nothing, or 'none' for a scan without noise.
The script simulates one scan with mar_sim.py and runs mbirtorch's recon_plastic_metal once for
each arm.  The arms differ only in the segmentation that the beam hardening correction uses,
or in the correction itself:

    otsu         the default: multi-threshold Otsu on the current reconstruction.
    true_binary  the true label of each voxel, which is the material that fills most of it.
    true_soft    the true fraction of plastic and of each metal in each voxel.
    true_values  true_soft, and the metal sinogram is the projection of the true metal image
                 instead of the projection of the reconstruction inside the metal mask.
    dilated      true_binary with each metal mask grown by one voxel in each slice.
    eroded       true_binary with each metal mask shrunk by one voxel in each slice.
    true_metal_otsu_plastic   the true metal masks, and Otsu's plastic mask without the
                 true metal voxels.
    otsu_metal_true_plastic   Otsu's metal masks, and the true plastic mask without the voxels
                 of Otsu's metal masks.
    otsu_dilated, otsu_dilated2   Otsu's segmentation with each metal mask grown by one or two
                 voxels in each slice.
    best_thresholds   global thresholds on the current reconstruction, chosen with the true
                 labels: each threshold gives the fewest voxels on the wrong side of it.  This
                 arm bounds what any choice of global thresholds from the histogram can do.
    ideal        the correction returns the ideal sinogram of mar_sim.py.  This is the
                 reference of the artifact measures.
    no_correction   the correction returns the measured sinogram.  The passes then only restart
                 the solver.  The script early_stops.py uses this arm.
    otsu_seed1   otsu with another seed for the random pixel partitions of the solver.  It
                 shows how much two runs differ for this reason alone.
    otsu_mar_weights   otsu with the weights of gen_weights_mar in place of the transmission
                 root weights.  The arm also runs the ideal arm with these weights
                 (recon_otsu_mar_weights_ideal), which is the reference of its artifact measures.

Every arm except true_soft and true_values passes the masks through the same cylinder and
margins that segment_plastic_metal applies.  All arms use the same seed, except otsu_seed1.

The script also makes five references: the direct (FBP) reconstruction, MBIR without metal
artifact reduction, MBIR with the weights of gen_weights_mar computed from Otsu's metal mask
(weights_otsu) and from the true metal mask (weights_true), and MBIR with transmission weights
(transmission).  Transmission weights are the weights of gen_weights_mar without a metal mask.
Two more arms, weights_otsu_gamma10 and weights_otsu_gamma30, are weights_otsu with gamma 10 and
30 in place of 3.  They lower the weights of the rays through metal further.
The MBIR references run as many iterations in total as the three passes of recon_plastic_metal.
Each MBIR reference also reconstructs the ideal sinogram with the same weights
(recon_<arm>_ideal), which is the reference of its artifact measures.

The output is <output_dir>/<phantom>_<spectrum>_<photons>.npz, with the reconstructions, the
segmentations of each pass, and the simulation.  measure_otsu_vs_true.py computes the error
measures from it.
"""
import os
import sys
import time

import numpy as np
import torch
from scipy import ndimage

import mbirtorch as mt
import mbirtorch.preprocess.beam_hardening as bh
import mbirtorch.preprocess.recon_utils as ru

import mar_measures
import mar_sim

ALL_ARMS = ['otsu', 'true_binary', 'true_soft', 'true_values', 'dilated', 'eroded',
            'true_metal_otsu_plastic', 'otsu_metal_true_plastic', 'best_thresholds',
            'otsu_dilated', 'otsu_dilated2', 'ideal',
            'otsu_seed1', 'fbp', 'mbir', 'weights_otsu', 'weights_true',
            'weights_otsu_gamma10', 'weights_otsu_gamma30', 'transmission', 'otsu_mar_weights']

# The arms whose masks depend on the reconstruction of each pass.
OTSU_ARMS = ('otsu', 'otsu_seed1')
MIXED_ARMS = ('true_metal_otsu_plastic', 'otsu_metal_true_plastic', 'best_thresholds',
              'otsu_dilated', 'otsu_dilated2')

SEED = 0
# The settings of gen_weights_mar in the demo nsi/demo_fdk_mar_compare.py.
MAR_WEIGHTS_BETA = 1.0
MAR_WEIGHTS_GAMMA = 3.0
# The arms that run MBIR with the weights of gen_weights_mar and no correction.  Each entry holds
# the source of the metal mask and gamma.
MAR_WEIGHTS_ARMS = {'weights_otsu': ('otsu', MAR_WEIGHTS_GAMMA),
                    'weights_true': ('true', MAR_WEIGHTS_GAMMA),
                    'weights_otsu_gamma10': ('otsu', 10.0),
                    'weights_otsu_gamma30': ('otsu', 30.0)}
NUM_PASSES = 3          # The default num_BH_iterations of recon_plastic_metal.
ITERATIONS_PER_PASS = 15  # The default max_iterations of recon_plastic_metal.

ORIGINAL_SEGMENT = bh.segment_plastic_metal
ORIGINAL_ESTIMATE = bh._est_plastic_metal_sinos_from_recon
ORIGINAL_CORRECT = bh.correct_sino_plastic_metal


def margins(shape, radial_margin, top_margin, bottom_margin):
    """This function returns the margins that segment_plastic_metal uses when an argument is
    None."""
    num_rows, num_cols, num_slices = shape
    default_radial = max(2, min(10, min(num_rows, num_cols) // 25))
    default_slab = max(2, min(10, num_slices // 25))
    return (default_radial if radial_margin is None else radial_margin,
            default_slab if top_margin is None else top_margin,
            default_slab if bottom_margin is None else bottom_margin)


def labeled_region(shape, radial_margin=None, top_margin=None, bottom_margin=None):
    """This function returns the voxels that segment_plastic_metal can label."""
    r, t, b = margins(shape, radial_margin, top_margin, bottom_margin)
    ones = np.ones(shape, dtype=np.float32)
    return ru.apply_cylindrical_mask(ones, radial_margin=r, top_margin=t, bottom_margin=b) > 0


def best_thresholds(values, labels, num_classes):
    """This function returns the global thresholds that put the fewest voxels on the wrong side.

    Threshold k separates the classes 0 to k from the classes above k.  It is chosen alone, as
    the cut of the sorted values that leaves the fewest voxels of classes above k below it and
    of classes 0 to k above it.  A voxel at most equal to a threshold falls below it.
    """
    order = np.argsort(values, kind='stable')
    sorted_values, sorted_labels = values[order], labels[order]
    thresholds = []
    for k in range(num_classes - 1):
        upper = sorted_labels > k
        # errors[i] counts the voxels on the wrong side when the first i sorted voxels fall below.
        upper_below = np.concatenate(([0], np.cumsum(upper)))
        lower_above = (~upper).sum() - np.concatenate(([0], np.cumsum(~upper)))
        i = int(np.argmin(upper_below + lower_above))
        if i == 0:
            thresholds.append(float(sorted_values[0]) - 1e-6)
        elif i == len(sorted_values):
            thresholds.append(float(sorted_values[-1]))
        else:
            thresholds.append(0.5 * float(sorted_values[i - 1] + sorted_values[i]))
    return sorted(thresholds)


def growth_shape(sim):
    """This function returns the shape by which the metal masks of a scan grow and shrink.  The
    default changes the masks in each slice only, because the simulated metal parts run through
    all slices."""
    return sim.get('growth_shape', mar_measures.IN_PLANE_CROSS)


def grow(metals, steps, shape):
    """This function grows each binary metal mask ``steps`` times by ``shape``.  A voxel that two
    grown masks share goes to the metal with the higher attenuation, which is the later mask."""
    grown = [ndimage.binary_dilation(m, structure=shape, iterations=steps) for m in metals]
    for k in range(len(grown)):
        for j in range(k + 1, len(grown)):
            grown[k] &= ~grown[j]
    return grown


def true_masks(sim, arm):
    """This function returns the plastic mask and the list of metal masks of an arm, as float32
    arrays with the shape of the reconstruction."""
    if arm in ('true_soft', 'true_values'):
        plastic = sum(sim['fractions'][m] for m in sim['plastics'])
        metals = [sim['fractions'][m] for m in sim['metals']]
        return plastic.astype(np.float32), [m.astype(np.float32) for m in metals]
    labels = mar_measures.true_labels(sim['fractions'], sim['plastics'], sim['metals'])
    metals = [labels == 2 + k for k in range(len(sim['metals']))]
    cross = growth_shape(sim)
    if arm == 'dilated':
        grown = []
        for k, metal in enumerate(metals):
            others = np.zeros_like(metal)
            for j, other in enumerate(metals):
                if j != k:
                    others |= other
            grown.append(ndimage.binary_dilation(metal, structure=cross) & ~others)
        metals = grown
    elif arm == 'eroded':
        metals = [ndimage.binary_erosion(metal, structure=cross) for metal in metals]
    any_metal = np.zeros(labels.shape, dtype=bool)
    for metal in metals:
        any_metal |= metal
    # The plastic mask holds the true plastic voxels that are not in a metal mask, and the
    # metal voxels that an eroded mask gave up.
    plastic = ((labels == 1) | ((labels >= 2) & ~any_metal)) & ~any_metal
    return plastic.astype(np.float32), [m.astype(np.float32) for m in metals]


class Segmenter:
    """This class replaces segment_plastic_metal in the beam hardening module.  It always runs
    Otsu's segmentation and records it.  For an arm other than otsu, it then returns the masks
    of that arm instead, with scales computed as segment_plastic_metal computes them."""

    def __init__(self, sim, arm, record):
        self.arm = arm
        self.record = record
        self.shape = growth_shape(sim)
        self.labels = mar_measures.true_labels(sim['fractions'], sim['plastics'], sim['metals'])
        if arm not in OTSU_ARMS + MIXED_ARMS:
            self.plastic, self.metals = true_masks(sim, arm)
        elif arm in MIXED_ARMS:
            self.plastic, self.metals = true_masks(sim, 'true_binary')

    def __call__(self, recon, num_metal, radial_margin=None, top_margin=None,
                 bottom_margin=None):
        plastic, metals, plastic_scale, metal_scales = ORIGINAL_SEGMENT(
            recon, num_metal, radial_margin=radial_margin, top_margin=top_margin,
            bottom_margin=bottom_margin)
        r, t, b = margins(tuple(recon.shape), radial_margin, top_margin, bottom_margin)
        masked = ru.apply_cylindrical_mask(recon, radial_margin=r, top_margin=t,
                                           bottom_margin=b)
        thresholds = ru.multi_threshold_otsu(masked, classes=num_metal + 2)
        self.record.append(dict(
            otsu_labels=mar_measures.labels_from_masks(
                plastic.cpu().numpy(), [m.cpu().numpy() for m in metals]),
            thresholds=np.asarray(thresholds, dtype=np.float64)))
        if self.arm in OTSU_ARMS:
            return plastic, metals, plastic_scale, metal_scales

        region_np = labeled_region(tuple(recon.shape), r, t, b)
        region = torch.as_tensor(region_np, dtype=recon.dtype, device=recon.device)

        def to_device(mask):
            return torch.as_tensor(mask, dtype=recon.dtype, device=recon.device) * region

        if self.arm == 'true_metal_otsu_plastic':
            any_metal = sum(self.metals) > 0
            new_plastic = to_device((plastic.cpu().numpy() > 0.5) & ~any_metal)
            new_metals = [to_device(m) for m in self.metals]
        elif self.arm == 'otsu_metal_true_plastic':
            otsu_metal = sum(m.cpu().numpy() for m in metals) > 0.5
            new_plastic = to_device((self.plastic > 0.5) & ~otsu_metal)
            new_metals = metals
        elif self.arm in ('otsu_dilated', 'otsu_dilated2'):
            steps = 1 if self.arm == 'otsu_dilated' else 2
            grown = grow([m.cpu().numpy() > 0.5 for m in metals], steps, self.shape)
            any_metal = sum(grown) > 0
            new_plastic = to_device((plastic.cpu().numpy() > 0.5) & ~any_metal)
            new_metals = [to_device(m) for m in grown]
        elif self.arm == 'best_thresholds':
            values = masked.cpu().numpy()
            chosen = best_thresholds(values[region_np], self.labels[region_np], num_metal + 2)
            self.record[-1]['arm_thresholds'] = np.asarray(chosen)
            bounds = list(chosen) + [np.inf]
            new_plastic = to_device((values > bounds[0]) & (values <= bounds[1]))
            new_metals = [to_device((values > bounds[k + 1]) & (values <= bounds[k + 2]))
                          for k in range(num_metal)]
        else:
            new_plastic = to_device(self.plastic)
            new_metals = [to_device(m) for m in self.metals]
        self.record[-1]['arm_labels'] = mar_measures.labels_from_masks(
            new_plastic.cpu().numpy(), [m.cpu().numpy() for m in new_metals])
        return (new_plastic, new_metals, ru.compute_scaling_factor(masked, new_plastic),
                [ru.compute_scaling_factor(masked, m) for m in new_metals])


def estimate_with_true_metal(sim, region):
    """This function returns a replacement of _est_plastic_metal_sinos_from_recon whose metal
    sinograms are projections of the true metal image inside the labeled region."""
    true_metal = [(sim['fractions'][m] * sim['attenuation'][m] * region).astype(np.float32)
                  for m in sim['metals']]

    def estimate(recon, num_metal, ct_model, radial_margin=None, top_margin=None,
                 bottom_margin=None):
        recon = ct_model._shard_recon(recon)
        plastic_mask, _, plastic_scale, _ = bh.segment_plastic_metal(
            recon, num_metal, radial_margin=radial_margin, top_margin=top_margin,
            bottom_margin=bottom_margin)
        plastic_sino = plastic_scale * ct_model._forward_project(plastic_mask,
                                                                 output_sharded=True)
        metal_sinos = [ct_model._forward_project(m, output_sharded=True) for m in true_metal]
        return plastic_sino, metal_sinos
    return estimate


def run_mar_arm(model, sim, weights, arm):
    """This function runs recon_plastic_metal for one arm and returns the reconstruction and
    the record of the segmentation of each pass."""
    record = []
    bh.segment_plastic_metal = Segmenter(sim, arm, record)
    if arm == 'true_values':
        region = labeled_region(sim['true_image'].shape)
        bh._est_plastic_metal_sinos_from_recon = estimate_with_true_metal(sim, region)
    if arm in ('ideal', 'no_correction'):
        corrected = sim['ideal'] if arm == 'ideal' else sim['measured']
        bh.correct_sino_plastic_metal = lambda *args, **kwargs: corrected.copy()
    try:
        np.random.seed(SEED + 1 if arm == 'otsu_seed1' else SEED)
        recon, _ = model.recon_plastic_metal(
            sim['measured'], weights, num_BH_iterations=NUM_PASSES,
            max_iterations=ITERATIONS_PER_PASS, num_metal=sim['num_metal'], verbose=0,
            logfile_path=None)
    finally:
        bh.segment_plastic_metal = ORIGINAL_SEGMENT
        bh._est_plastic_metal_sinos_from_recon = ORIGINAL_ESTIMATE
        bh.correct_sino_plastic_metal = ORIGINAL_CORRECT
    return np.asarray(recon, dtype=np.float32), record


def mar_weights(model, sim, source, gamma=MAR_WEIGHTS_GAMMA):
    """This function returns the weights of gen_weights_mar with the settings of the demo
    nsi/demo_fdk_mar_compare.py.  The metal mask comes from Otsu's segmentation of the direct
    reconstruction if ``source`` is 'otsu', or from the true labels if it is 'true'.  The source
    'true_shrunk' is the true metal shrunk by one voxel.  A larger ``gamma`` lowers the weights
    of the rays through metal."""
    sino = sim['measured']
    if source == 'otsu':
        return mt.gen_weights_mar(model, sino, init_recon=model.recon_direct(sino),
                                  beta=MAR_WEIGHTS_BETA, gamma=gamma)
    metal = mar_measures.true_labels(sim['fractions'], sim['plastics'], sim['metals']) >= 2
    if source == 'true_shrunk':
        metal = ndimage.binary_erosion(metal, structure=growth_shape(sim))
    return mt.gen_weights_mar(model, sino, init_recon=metal.astype(np.float32),
                              metal_threshold=0.5, beta=MAR_WEIGHTS_BETA, gamma=gamma)


def run_reference(model, sim, weights, arm):
    """This function makes one of the reference reconstructions.  For an MBIR reference, it
    returns the reconstruction of the measured sinogram and the reconstruction of the ideal
    sinogram with the same weights.  The second is the reference of the artifact measures of the
    first.  For fbp, the second is None."""
    sino = sim['measured']
    if arm == 'fbp':
        return np.asarray(model.recon_direct(sino), dtype=np.float32), None
    if arm in MAR_WEIGHTS_ARMS:
        weights = mar_weights(model, sim, *MAR_WEIGHTS_ARMS[arm])
    elif arm == 'transmission':
        weights = mt.gen_weights(sino, weight_type='transmission')
    recons = []
    for data in (sino, sim['ideal']):
        np.random.seed(SEED)
        recon, _ = model.recon(data, weights=weights,
                               max_iterations=NUM_PASSES * ITERATIONS_PER_PASS,
                               logfile_path=None, print_logs=False)
        recons.append(np.asarray(recon, dtype=np.float32))
    return recons


def main(phantom, spectrum, photons, output_dir, arms):
    sim = mar_sim.simulate(phantom, spectrum, photons=None if photons == 'none' else float(photons))
    model = mt.ParallelBeamModel(sim['measured'].shape, sim['angles'])
    # The settings of the plastic-metal demo of mbirtorch_applications (nsi/demo_plastic_metal.py).
    model.set_params(sharpness=1.0, positivity_flag=True, verbose=0)
    weights = mt.gen_weights(sim['measured'], weight_type='transmission_root')

    results = {}
    for arm in arms:
        start = time.time()
        if arm in ('fbp', 'mbir', 'transmission') or arm in MAR_WEIGHTS_ARMS:
            recon, recon_ideal = run_reference(model, sim, weights, arm)
            results[f'recon_{arm}'] = recon
            if recon_ideal is not None:
                results[f'recon_{arm}_ideal'] = recon_ideal
        elif arm == 'otsu_mar_weights':
            other_weights = mar_weights(model, sim, 'otsu')
            results[f'recon_{arm}'], _ = run_mar_arm(model, sim, other_weights, 'otsu')
            results[f'recon_{arm}_ideal'], _ = run_mar_arm(model, sim, other_weights, 'ideal')
        else:
            recon, record = run_mar_arm(model, sim, weights, arm)
            results[f'recon_{arm}'] = recon
            for i, entry in enumerate(record):
                results[f'otsu_labels_{arm}_pass{i}'] = entry['otsu_labels']
                results[f'thresholds_{arm}_pass{i}'] = entry['thresholds']
                if 'arm_labels' in entry:
                    results[f'arm_labels_{arm}_pass{i}'] = entry['arm_labels']
                if 'arm_thresholds' in entry:
                    results[f'arm_thresholds_{arm}_pass{i}'] = entry['arm_thresholds']
        print(f'{phantom} {spectrum} {arm}: {time.time() - start:.0f} s', flush=True)

    save = {k: v for k, v in sim.items() if isinstance(v, np.ndarray)}
    for m, v in sim['fractions'].items():
        save[f'fraction_{m}'] = v.astype(np.float32)
    save['attenuation'] = np.asarray([sim['attenuation'][m] for m in sim['fractions']])
    save['materials'] = np.asarray(list(sim['fractions']))
    save['plastics'] = np.asarray(sim['plastics'])
    save['metals'] = np.asarray(sim['metals'])
    save['num_metal'] = sim['num_metal']
    save.update(results)
    # A later run with a few arms adds them to the file of an earlier run.
    path = f'{output_dir}/{phantom}_{spectrum}_{photons}.npz'
    if os.path.exists(path):
        earlier = dict(np.load(path, allow_pickle=False))
        earlier.update(save)
        save = earlier
    np.savez_compressed(path, **save)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:] or ALL_ARMS)
